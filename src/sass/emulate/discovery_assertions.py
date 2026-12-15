"""Bounded recognition of call setup for ELF-confirmed device assertions."""
from sass.decode import pydecode
from sass.emulate import schedule
from sass.emulate.discovery_trace import merged


def assertion_call(lane, decoded):
    if decoded.klass.mnemonic not in ('LEPC', 'CALL'): return None
    kernel = lane.kernel
    pc = lane.pc()-kernel.base
    observer = lane.state.observe
    clobbered = {decoded.env['Rd'], decoded.env['Rd']+1} if decoded.klass.mnemonic == 'LEPC' else set()
    for offset in range(pc, min(pc+16*24, len(kernel.code)), 16):
        instruction = decoded if offset == pc else pydecode.decode(kernel.arch, kernel.code[offset:offset+16], kernel.base+offset)
        mnemonic = instruction.klass.mnemonic
        if offset != pc and mnemonic in ('BRA', 'BRX', 'JMP', 'JMX', 'RET', 'EXIT'): return None
        if mnemonic == 'CALL':
            if offset in kernel.trace.direct_assertions: return offset
            if instruction.env.get('Pg', 7) != 7 or 'Ra' not in instruction.env: return None
            register = instruction.env['Ra']
            if clobbered & {register, register+1}: return None
            tags = merged(frozenset().union(*(tag for k in (register, register+1) for tag in observer.regs.get(('R', k), ()))))
            if any(tag.kind == 'assert' and tag.start == 0 and tag.stop == 8 for tag in tags): return offset
            return None
        if offset != pc:
            semantics = kernel.lift(kernel.base+offset)
            if semantics.status == 'opaque': return None
            # A later assignment makes the actual call target uncertain at this point.
            written = {index+k for file,index,count in semantics.written_locations() if file == 'R' for k in range(count)}
            if any(any(t.kind == 'assert' for tags in observer.regs.get(('R', index), ()) for t in tags) for index in written):
                return None
    return None


def check(lane, decoded):
    if decoded.klass.mnemonic not in ('LEPC', 'CALL'): return
    predicate = decoded.env.get('Pg', 7)
    if predicate != 7 and not (bool(lane.read('P', predicate)) ^ bool(decoded.env.get(('Pg', 'not'), 0))): return
    trace = lane.kernel.trace
    if not trace.direct_assertions and not any(s.kind == 'assert' for tags in lane.state.observe.regs.values() for group in tags for s in group): return
    target = assertion_call(lane, decoded)
    if target is None: return
    decision = trace.decisions.get(lane.index, {})
    sources = decision.get('sources', frozenset())
    branch = decision.get('pc')
    instruction = pydecode.decode(lane.kernel.arch, lane.kernel.code[branch:branch+16], branch) if branch is not None else None
    predicate = f"P{instruction.env['Pg']}" if instruction and 'Pg' in instruction.env else None
    trace.assertions.append(dict(pc=lane.pc()-lane.kernel.base, call_pc=target, lane=lane.index, predicate=predicate,
                                 branch=decision.get('pc'), dependencies=trace.labels(sources), symbol='__assertfail'))
    trace.failure = 'assertion', sources
    raise schedule.Fault(f"confirmed device assertion __assertfail at {target:#x}, branch {decision.get('pc')}, dependencies {trace.labels(sources)}")
