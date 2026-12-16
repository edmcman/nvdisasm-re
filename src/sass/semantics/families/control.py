"""Control flow: BRA, EXIT, CALL, RET, LEPC, NOP. Branch-stack depth changes (CALL's default INC, RET's
DEC), BRA.DIV/.CONV without a lane mask, uniform-register targets are
unmodelled."""
from sass.semantics import ordered
from sass.semantics.bitvec import const, lnot, sext, zext
from sass.semantics.family import family, unmodelled


def required(i, name, *labels):
    label = i.select_fork(name)
    if label not in labels: unmodelled(f"{name} {label}")


def condition(i):
    """The branch predicate Pp (with its !), or None when the class has none."""
    return i.pred("Pp") if i.has_operand("Pp") else None


def address(i, names, offset):
    """A 64-bit register address plus its signed offset operand, if any."""
    base = zext(i.value(names, modifiers=False), 64) if i.width(names) < 64 else i.value(names, modifiers=False)
    return base + sext(i.imm(offset), 64) if i.has_operand(offset) else base


@family("BRA")
def bra(i):
    """goto sImm (relative to the next instruction) if Pp; .U is a uniformity hint. BRA.DIV/.CONV
    [~]URb (SM89 GPU) also need some (DIV) or none (CONV) of URb's lanes to be alive without
    executing the branch: lanes waiting at a convergence barrier count, exited lanes don't."""
    if i.has_operand("UPq"):
        from sass.semantics.families.runtime import predicate_ballot
        required(i, "depth", "nodepth", "nodepth_bra")
        required(i, "cond", "U")
        mode = i.select_fork("usel") if i.has_operand("usel") else "ALL"
        body = i.body()
        if i.is_true("Pp"):
            taken = i.pred("Pp")
        else:
            ballot, active = predicate_ballot(i, body)
            match mode:
                case "ALL": taken = ballot == active
                case "ANY": taken = ballot != 0
                case _: unmodelled("uniform branch selector")
        return i.transfer("goto", i.branch_target("sImm"), taken & i.pred("UPq"), body)
    if not i.has_operand("URb"):
        required(i, "cond", i.default("cond"), "U")
        return i.transfer("goto", i.branch_target("sImm"), condition(i))
    body = i.body()
    predicate = body.capture(condition(i))
    mask = body.capture(i.value("URb"))
    waiting, = body.special(ordered.WAITING)
    diverged = (mask & waiting) != 0
    match i.select_fork("cond"):
        case "DIV": taken = diverged
        case "CONV": taken = lnot(diverged)
        case other: unmodelled(f"cond {other}")
    return i.transfer("goto", i.branch_target("sImm"), predicate & taken, body)


@family("EXIT")
def exit_(i):
    """The thread ends (return to 0) if Pp; .NO_ATEXIT changes no control flow here."""
    if i.has_operand("Ra|URa"): unmodelled("exit with a register operand")
    if i.has_operand("no_atexit"): required(i, "no_atexit", "nono_atexit", "NO_ATEXIT")
    return i.transfer("return", const(0, 64), condition(i))


@family("CALL")
def call_(i):
    """call Sa (absolute UImm, relative RSImm, or an address loaded from c[][]), or the absolute
    register address Ra + offset, if Pp; only .NOINC (no call-stack push) is modelled."""
    required(i, "depth", "NOINC")
    absolute = i.has_operand("abs")
    required(i, "abs" if absolute else "rel", "ABS" if absolute else "REL")   # one-label selectors
    if i.has_operand("Sa"):
        if i.kind("Sa") == "immediate": return i.transfer("call", i.branch_target("Sa"), condition(i))
        return i.transfer("call", zext(i.value("Sa", modifiers=False), 64), condition(i))
    if not absolute: unmodelled("relative register target")
    return i.transfer("call", address(i, "Ra", "Ra_offset|Sa_offset"), condition(i))


@family("RET")
def ret_(i):
    """return to Ra + offset (.ABS), or to the next instruction + Ra + offset (.REL: CALL.REL's
    caller stores the function-relative return address in Ra and the offset leads back from the
    next instruction to the function start), if Pp; only .NODEC is modelled."""
    required(i, "depth", "NODEC")
    target = address(i, "Ra", "Ra_offset|Sa_offset")
    match i.select_fork("addr"):
        case "ABS": pass
        case "REL": target = target + i.addr() + 16
        case other: unmodelled(f"addr {other}")
    return i.transfer("return", target, condition(i))


@family("RPCMOV", classes=lambda k: k.name in ("rpcmov_dstPc_", "rpcmov_srcPc_"))
def rpcmov(i):
    required(i, "sz", "32")
    half = i.encoding("RpcN")
    body = i.body()
    if i.has_operand("Rb"):
        body.special(ordered.RPC_WRITE, half, body.capture(i.value("Rb")))
        return body.block()
    value, = body.special(ordered.RPC_READ, half)
    return i.assign_from_inputs(body, Rd=value)


@family("YIELD")
def yield_hint(i):
    """Every scheduler turn already ends after one instruction."""
    i.ignore("Pp")
    return i.body().block()


@family("NOP")
def nop(i):
    return i.body().block()


@family("BRX")
def brx(i):
    required(i, "depth", "nodepth", "nodepth_bra")
    return i.transfer("goto", i.addr() + 16 + address(i, "Ra", "Ra_offset"), condition(i))


@family("LEPC")
def lepc(i):
    """Rd = this instruction's address, or the next instruction's address + signed sImm58."""
    value = i.addr() + 16 + sext(i.imm("sImm58"), 64) if i.has_operand("sImm58") else i.addr()
    return i.assign_from_inputs(Rd=value)
