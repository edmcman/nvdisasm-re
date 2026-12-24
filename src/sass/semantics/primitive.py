"""Numerical approximation constructors and the remaining legacy environment expressions."""
from sass.semantics.bitvec import PRIMITIVE_OP, Expr, const, op, primitive
from sass.semantics.family import effect

MUFU = ("COS", "SIN", "EX2", "LG2", "RCP", "RSQ", "RCP64H", "RSQ64H", "SQRT", "TANH", "EX2_PACKED")
HALVES = {"F16": 0, "BF16": 1}   # the format argument of a 16-bit MUFU


def width(x, *ws):
    if not isinstance(x, Expr) or x.w not in ws: raise TypeError(f"{x!r}: expected {ws} bits")
    return x


def mufu(fn, x, half=None):
    """MUFU.fn: a hardware approximation of x (F32; the 64H forms on a double's high word), or of
    a 16-bit half in format `half` (F16, BF16)."""
    if fn not in MUFU: raise ValueError(f"MUFU.{fn}")
    if half is None: return op("mufu", fn.lower(), width(x, 32), w=32)
    return op("mufu", fn.lower(), width(x, 16), const(HALVES[half], 1), w=16)


# The warp: this lane, its executing and its waiting lanes (alive, not at this instruction). A
# collective's lane argument is this lane's operand as the register holds it: the environment
# supplies the other lanes' the same way, so a transform of it (a predicate's !) comes after.
def lane(): return primitive("lane", 32)
def active(): return primitive("active", 32)
def waiting(): return primitive("waiting", 32)


def read_lane(x, src):
    """x as lane `src` (a 32-bit lane id) holds it; this lane's is x itself."""
    return primitive("read_lane", x.w, x, width(src, 32))


OPERAND_GROUPS = ("Ra", "Rb", "Rc", "Re", "indexURc", "Ra_URb", "Ra_URc", "Rb_URc")
CACHE_OPERATIONS = ("PF1", "PF2", "PML2", "DML2", "IVALL")


def cache_event(operation, address):
    label = CACHE_OPERATIONS[operation]
    return dict(op="CCTL", operation=label) | ({} if label == "IVALL" else dict(address=address))


def operand_lane(group, src, word, current=None):
    return primitive("operand_lane", 32, const(OPERAND_GROUPS.index(group), 32),
                     width(src, 32), const(word, 32) if isinstance(word, int) else width(word, 32),
                     *([] if current is None else [width(current, 32)]))


def ballot(p):
    """The executing lanes whose predicate p is true, as a lane mask."""
    return primitive("ballot", 32, width(p, 1))


def match(x):
    """The executing lanes whose x equals this lane's, as a lane mask."""
    return primitive("match", 32, width(x, 32, 64))


REDUCTIONS = ("and", "or", "xor", "add", "umin", "umax", "smin", "smax")


def redux(op, x):
    """x combined over the executing lanes by `op` (32-bit, wrapping add, unsigned or signed min/max)."""
    if op not in REDUCTIONS: raise ValueError(f"reduction {op}")
    return primitive(f"redux_{op}", 32, width(x, 32))


def address_space(address):
    """The one-hot space of a 64-bit generic address: global 1, shared 2, local 4, shared::cluster 8."""
    return primitive("address_space", 32, width(address, 64))


SYNCHRONIZATION = ("bar", "bssy", "bsync", "break", "warpsync", "bmov")


def cluster_preemption_error(decoded):
    match decoded.klass.name:
        case "ucgabar_arrive_" if decoded.env.get("syncall") == 1: op = "UCGABAR_ARV.SYNCALL"
        case "ucgabar_get_": op = "UCGABARGET"
        case "ucgabar_set_": op = "UCGABARSET"
        case _: return None
    return f"{op} requires unsupported cluster preemption context"


def supported_warp_sync(k):
    return k.name in ("warpsync__RIR", "warpsync__RRR", "warpsync__RUR")


def synchronize(op, *args):
    """The synchronization event `op` (an effect the environment acknowledges), with its inputs."""
    if op not in SYNCHRONIZATION: raise ValueError(f"synchronization {op}")
    return effect(PRIMITIVE_OP + op, *args)


def bmov(*args):
    """BMOV's 32-bit read of convergence-barrier state, with its inputs (the state selector first)."""
    return primitive("bmov", 32, *args)


def bar_result(): return primitive("bar_result", 32)


def bar_state(index): return primitive("bar_state", 32, index)


# Atomic and fence forms with semantics; here because the scheduler must not import the families.
ASYNC_FENCES = {"fence_": 0, "fence_g_": 1}   # to async_proxy_fence's memory space
ATOMIC_REDUCTIONS = ("red__RaNonRZ", "red__RaRZ", "red_uniform__Ra32", "red_uniform__Ra64", "red_uniform__RaRZ",
                     "red_uniform__memdesc", "redg_int_uniform__memdesc", "redg_fp_uniform__memdesc")


def shared_update(k):
    """ATOMS read-modify-writes; CAST, ARRIVE and POPC.INC have other results."""
    return k.mnemonic == "ATOMS" and "Rb" in k.operand_types and "spin" not in k.operand_types


def gpu_add(cls, fields):
    return cls in ATOMIC_REDUCTIONS and all(fields(key) in labels for key, labels in
        (("op", ("ADD",)), ("sz", ("32", "F32.FTZ.RN")), ("sem", ("STRONG",)), ("sco", ("GPU",)), ("e", ("E",))))
