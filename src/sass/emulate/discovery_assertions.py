"""Bounded recognition of call setup for ELF-confirmed device assertions."""
from sass.decode import pydecode
from sass.emulate import schedule


def guards(decoded):
    for key in ('Pg', 'Pp'):
        index = decoded.env.get(key, 7)
        invert = bool(decoded.env.get((key, 'not'), 0))
        if index != 7 or invert: yield index, invert


def site(pc, size, direct, pointers, decode, lift):
    written = set()
    for offset in range(pc, min(pc+16*24, size), 16):
        ins = decode(offset)
        if not ins: return
        match ins.klass.mnemonic:
            case 'CALL':
                if offset != pc and any(guards(ins)): return
                if 'Sa_bank' in ins.env:
                    if (ins.env['Sa_bank'] << 32) + ins.env['Sa_addr'] in pointers: return offset, None
                    return
                if 'Ra' not in ins.env:
                    if 'Sa' in ins.env and offset in direct: return offset, None
                    return
                reg = ins.env['Ra']
                if reg >= 254 or ins.env.get('Ra_offset', ins.env.get('Sa_offset', 0)) or written.intersection((reg, reg+1)): return
                return offset, reg
            case 'BRA' | 'BRX' | 'BRXU' | 'JMP' | 'JMX' | 'JMXU' | 'RET' | 'EXIT': return
        semantics = lift(offset)
        if semantics.status == 'opaque': return
        written.update(i+k for f,i,n in semantics.written_locations() if f == 'R' for k in range(n))


def record(trace, arch, code, pc, target, lane, branch, sources):
    instruction = pydecode.decode(arch, code[branch:branch+16], branch) if branch is not None else None
    predicate = f"P{instruction.env['Pg']}" if instruction and 'Pg' in instruction.env else None
    trace.assertions.append(dict(pc=pc, call_pc=target, lane=lane, predicate=predicate,
                                 branch=branch, dependencies=trace.labels(sources), symbol='__assertfail'))
    trace.failure = 'assertion', sources
    return f"confirmed device assertion __assertfail at {target:#x}, branch {branch}, dependencies {trace.labels(sources)}"


def check(lane, decoded):
    if decoded.klass.mnemonic not in ('LEPC', 'CALL'): return
    kernel = lane.kernel
    trace = kernel.trace
    if not trace.has_assertions: return
    if any((i == 7 or bool(lane.read('P', i))) == inv for i, inv in guards(decoded)): return
    pc = lane.pc()-kernel.base
    def decode(i):
        if i == pc: return decoded
        try: return pydecode.decode(kernel.arch, kernel.code[i:i+16], kernel.base+i)
        except pydecode.NoMatch: return None
    call = site(pc, len(kernel.code), trace.direct_assertions, trace.assertion_pointers, decode, lambda i: kernel.lift(kernel.base+i))
    if not call: return
    target, reg = call
    observer = lane.state.observe
    if reg is not None:
        for j in range(8):
            parts = observer.regs.get(('R', reg+j//4), ())
            if len(parts) != 4 or not any(t.kind == 'assert' and t.start == j and t.stop == j+1
                                          for t in observer.pool.resolve(parts[j%4])): return
    branch, sources = observer.decision or (None, frozenset())
    raise schedule.Fault(record(trace, kernel.arch, kernel.code, pc, target, lane.index, branch, sources))
