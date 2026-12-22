"""Memory and special registers: LDG/STG, LDS/STS, LDL/STL, generic LD/ST and LDC loads and stores, ULDC
and SM100+'s LDCU, S2R/CS2R/S2UR. Every access first records a memory-ordering event with its encoded controls (the
runtime rejects INVALID ones); an explicit descriptor (desc[URx]) is passed to the runtime, which rejects
range-form ones, and otherwise doesn't change the access (SM89 GPU). Dual registers,
predicate results outside ordinary LDG completion and non-IA address modes are unmodelled;
a load's Pnz input zero-fills."""
from sass.semantics.bitvec import concat, const, extract, ite, load, sext, trunc, zext
from sass.semantics.family import effect, family, unmodelled
from sass.semantics import ordered, primitive

SPACES = {"LDG": "ram", "STG": "ram", "LDS": "shared", "STS": "shared", "LDL": "localmem", "STL": "localmem", "LDC": "cbank", "LDCU": "cbank",
          "LD": "generic", "ST": "generic"}
# A generic address in a window [SR_*WINHI:SR_*WINLO, + SR_*WINSZ) is that offset of its space (SM89 GPU).
WINDOWS = (("shared", "SR_SWINLO", "SR_SWINHI", "SR_SWINSZ"), ("localmem", "SR_LWINLO", "SR_LWINHI", "SR_LWINSZ"))
SIZES = {"U8": (8, False), "S8": (8, True), "U16": (16, False), "S16": (16, True), "32": (32, False), "64": (64, False), "128": (128, False)}
# SM75 LDS's .U sizes read what the plain ones do: ptxas 13.4 gives every sm_75 shared load .U, per-thread
# addresses included.
UNIFORM_SIZES = {"U": SIZES["32"], **{"U." + n: v for n, v in SIZES.items()}}
CONTROLS = ("sem", "sco", "cop", "cop2", "private")


def required(i, name, *labels):
    label = i.select_fork(name)
    if label not in labels: unmodelled(f"{name} {label}")


def ordering(i):
    return effect("sass_memory_order", const(i.k.order, 32), *(i.encoding(n) for n in CONTROLS if i.has_operand(n)))


def size(i):
    """(bits, signed) of the access, from sz."""
    label = i.select_fork("sz")
    if i.arch.name == "SM75" and i.opcode == "LDG" and label == "U.128": return SIZES["128"]
    sizes = SIZES | UNIFORM_SIZES if i.opcode == "LDS" else SIZES
    hit = next((v for n, v in sizes.items() if label == n), None)
    if hit is None: unmodelled(f"sz {label}")
    return hit


def extended(v, w, signed): return v if v.w == w else (sext if signed else zext)(v, w)


def descriptor(i):
    """[the sass_memory_descriptor effect] of a class with a descriptor operand, else []: an L2 cache
    policy that never changes the value accessed (SM89 GPU, docs/hardware-facts.md)."""
    if not i.has_operand("memoryDescriptor"): return []
    i.ignore("memoryDescriptor")
    # SM89 reads the selected UR pair even when noexp_desc hides it in the
    # disassembly. A range descriptor can trap with either value of bit 101.
    if i.has_operand("e_desc"): i.ignore("e_desc")
    descriptor = i.value(i.resolve("Ra_URb|Ra_URc|Ra_URd"), modifiers=False)
    packed_async = i.opcode == "LDGSTS" and descriptor.w == 32
    if descriptor.w == 32: descriptor = zext(descriptor, 64) << 32
    return [effect("sass_memory_descriptor", descriptor, const(1, 1))] if packed_async else [
        effect("sass_memory_descriptor", descriptor)]


def address(i):
    """Ra (zero-extended to 64 bits, scaled by .X4/.X8/.X16) plus the uniform part and the offset (SImm
    sign-extended, UImm zero-extended)."""
    if (i.has_operand("Rd2") and i.cls != "ldg_256_memdesc__Ra64") or (i.has_operand("Rb2") and i.cls != "stg_256_memdesc__Ra64"):
        unmodelled("dual registers")
    # .E and the one-label input_reg_sz_* selectors name Ra's width, which its span already gives.
    for n in ("e", *(n for n in i.k.operand_types if n.startswith("input_reg_sz_"))):
        if i.has_operand(n): i.select_fork(n)
    if i.has_operand("ad"): required(i, "ad", "IA")
    # sp2 (.LTC64B/.LTC128B/.LTC256B) is an L2 prefetch-size hint; it doesn't change the value.
    if i.has_operand("sp2"): i.ignore("sp2")
    base = i.value("Ra|URa", modifiers=False)
    base = zext(base, 64) if base.w < 64 else base
    if i.has_operand("stride"):
        base = base * i.select_lookup_const("stride", {"X1": 1, "X4": 4, "X8": 8, "X16": 16}, 64)
    uniform = next((n for n in ("Ra_URb", "Ra_URc") if i.has_operand(n) and not i.has_operand("memoryDescriptor")), None)
    if uniform: base = base + zext(i.value(uniform, modifiers=False), 64)
    if not i.has_operand("Ra_offset|Sa_offset"): return base
    offset = i.resolve("Ra_offset|Sa_offset")
    return base + (sext if i.atom(offset).type == "SImm" else zext)(i.imm(offset), 64)


@family("CCTL", modifier_roles={"cop": "effect", "cache": "effect"})
def cache_control(i):
    """Record a data-cache request, completed immediately under SC."""
    match i.cls:
        case "cctl__IVALL_WBALL_D_U_noSrc":
            required(i, "cop", "IVALL")
            operation, location = const(4, 32), const(0, 64)
        case "cctl__sImmOffset" | "cctl__sImmOffset_pf2":
            operations = primitive.CACHE_OPERATIONS[:2] if i.arch.name == "SM75" else primitive.CACHE_OPERATIONS[:4]
            if not i.select_in("cop", operations): unmodelled("cache operation unresolved")
            operation = i.select_lookup_const("cop", {name: index for index, name in enumerate(operations)})
            location = address(i)
        case _: unmodelled("cache descriptor, predicate result or whole-cache operation")
    required(i, "cache", "D")
    body = i.body()
    i.emit_effects(body, [effect("sass_cache_control", operation, location)])
    return body.block()


def windows(i, space, addr):
    """[(space, offset, inside)] for the windows a generic address is tried against, in order; then
    (space, address) of an access outside them all."""
    if space != "generic": return [], (space, addr)
    offsets = [(s, addr - concat(i.special_register(hi), i.special_register(lo)), size) for s, lo, hi, size in WINDOWS]
    return [(s, a, a < zext(i.special_register(size), 64)) for s, a, size in offsets], ("ram", addr)


def write_windows(body, tried, fallback, value, qualifiers):
    if not tried:
        space, address = fallback
        body.emit(ordered.WriteMemory(space, address, value, **qualifiers))
        return
    (space, address, inside), *rest = tried
    memo = {}
    captured = body.move(body.capture(address, memo))
    memo[address] = captured
    condition = body.capture(inside, memo)
    yes = ordered.Builder(body.count)
    yes.emit(ordered.WriteMemory(space, captured, value, **qualifiers))
    no = ordered.Builder(yes.count)
    write_windows(no, rest, fallback, value, qualifiers)
    body.count = no.count
    body.emit(ordered.If(condition, yes.block(), no.block()))


@family("LDG", "STG", "LDS", "STS", "LDL", "STL", "LDC", "LDCU", "LD", "ST",
        modifier_roles={"cop": "hint", "cop2": "hint", "sp2": "hint",
                        "sem": "effect", "sco": "effect", "private": "effect"})
def memory(i):
    """Rd = sz bits at the address (sign- or zero-extended), or store Rb's low sz bits there; LDC
    (LDCU into URd) reads constant bank Sa_bank at the low 32 bits of the address. LD/ST route a
    generic address through the shared and local windows."""
    space = SPACES[i.opcode]
    for n in ("Pu", "Pv", "Pq"):   # predicate results are not assumed to mean success
        if i.has_operand(n) and not i.is_zero(n) and not (i.opcode == "LDG" and n == "Pu"):
            unmodelled(f"{n} result")
    effects = [ordering(i), *descriptor(i)]
    addr = address(i)
    if space == "generic" and i.has_operand("e") and i.select_fork("e") == "noe":
        if i.opcode != "LD": unmodelled("32-bit generic address")
        # SM89 LD.noe adds Ra, the uniform input and the offset modulo 2**32,
        # then zero-extends the result before generic window routing.
        addr = zext(trunc(addr, 32), 64)
    if space == "cbank":
        if not i.has_operand("Sa_bank"): unmodelled("bank")
        addr = constant_address(i, addr)
    qualifiers = i.memory_qualifiers()
    if i.cls in ("stg_256_memdesc__Ra64", "ldg_256_memdesc__Ra64"):
        required(i, "sz", "256")
        body = i.body()
        i.emit_effects(body, effects)
        def addresses(name, half):
            for rank in range(i.span(name)):
                offsets = {}
                for mask in range(16):
                    selected = [j for j in range(4) if mask >> j & 1]
                    offsets[mask] = const(16 * half + 4 * (selected[rank] if rank < len(selected) else 0), 64)
                yield addr + i.select_bits("word_mask", 4 * half, 4, offsets)

        i.ignore("word_mask")
        if i.opcode == "LDG":
            enabled = i.pred("Pnz")
            outputs = {}
            for half, name in enumerate(("Rd", "Rd2")):
                words = [load(space, a, 32, **qualifiers) for a in addresses(name, half)]
                if words:
                    outputs[name] = ite(enabled, concat(*reversed(words)), const(0, 32 * len(words)))
            return i.assign_from_inputs(body, **outputs, Pnz=i.pred("Pnz", modifiers=False))

        names = ("Rb", "Rb2")
        addr, *values = body.capture_inputs((addr, *(i.value(n, modifiers=False) if i.span(n) else const(0, 32) for n in names)))
        for half, (name, value) in enumerate(zip(names, values)):
            for j, location in enumerate(addresses(name, half)):
                body.emit(ordered.WriteMemory(space, location, extract(value, 32*j+31, 32*j), **qualifiers))
        return body.block()
    w, signed = size(i)
    if i.opcode.startswith("LD"):
        if w > i.width("Rd"): unmodelled("size")
        tried, (s, a) = windows(i, space, addr)
        loaded = load(s, a, w, **qualifiers)
        for s, a, inside in reversed(tried): loaded = ite(inside, load(s, a, w, **qualifiers), loaded)
        # A false Pnz gives 0 without accessing memory (SM89 GPU: an unmapped address doesn't trap).
        if i.has_operand("Pnz"): loaded = ite(i.pred("Pnz"), loaded, const(0, w))
        # The md also writes Pnz; SM89 hardware leaves its value unchanged.
        kept = {"Pnz": i.pred("Pnz", modifiers=False)} if i.has_operand("Pnz") else {}
        # SM89 ordinary completion clears Pu, including a zero-filled load.
        # Write it after Pnz so aliases retain the load's input but end cleared.
        if i.opcode == "LDG" and i.has_operand("Pu"): kept["Pu"] = const(0, 1)
        body = i.body()
        i.emit_effects(body, effects)
        return i.assign_from_inputs(body, order=("Pu",), Rd=extended(loaded, i.width("Rd"), signed), **kept)
    value = i.value("Rb", modifiers=False)
    if w > value.w: unmodelled("size")
    value = trunc(value, w) if value.w > w else value
    body = i.body()
    i.emit_effects(body, effects)
    addr, value = body.capture_inputs((addr, value))
    tried, fallback = windows(i, space, addr)
    write_windows(body, tried, fallback, value, qualifiers)
    return body.block()


def constant_address(i, offset):
    return (zext(i.imm("Sa_bank"), 64) << 32) | zext(trunc(offset, 32), 64)


@family("ULDC")
def uldc(i):
    """Load from a fixed constant bank at Sa_addr or URa + Sa_offset."""
    match i.cls:
        case "uldc_const__RCR": offset = zext(i.imm("Sa_addr"), 64)
        case "uldc_ur_offset_": offset = address(i)
        case _: unmodelled("operand form")
    w, signed = size(i)
    if w > i.width("URd"): unmodelled("size")
    addr = constant_address(i, offset)
    i.ignore("Sa")
    return i.assign_from_inputs(URd=extended(load("cbank", addr, w), i.width("URd"), signed))


@family("S2R", "CS2R", "S2UR")
def s2r(i):
    """Rd/URd = the special register SRa (CS2R.64: a register pair's view); SRZ reads 0."""
    if i.has_operand("sz"): i.select_fork("sz")   # .32/.64: Rd's span already gives the width
    d = i.resolve("Rd|URd")
    if "USETMAXREG" in i.arch.mnemonics:
        if i.opcode == "CS2R":
            sources = ("SR_GEMASK",) if i.width(d) == 64 else ("SR_GEMASK", "SR_REGALLOC")
            if i.select_in("SRa", sources):
                return i.assign_from_inputs(**{d: const(0, i.width(d))})
        elif i.select_in("SRa", ("SR_REGALLOC",)):
            body = i.body()
            limit, = body.special(ordered.REGISTER_LIMIT)
            return i.assign_from_inputs(body, **{d: limit})
    return i.assign_from_inputs(**{d: i.special("SRa", i.width(d))})
