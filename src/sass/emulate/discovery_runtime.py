"""Discovery-only host approximations; ordinary runtimes remain strict."""
import math, struct
from sass.semantics import ordered, runtime
from sass.semantics.runtime import UnsupportedSemantics
from sass.emulate.discovery_trace import APPROXIMATE_MUFU, Source


def fp32(operation, bits):
    x, = struct.unpack('<f', bits.to_bytes(4, 'little'))
    match operation:
        case 'ex2':
            try: y = math.exp2(x)
            except OverflowError: y = math.inf
        case 'lg2': y = -math.inf if x == 0 else math.nan if x < 0 else math.log2(x)
        case 'sqrt': y = math.nan if x < 0 else math.sqrt(x)
        case _: raise ValueError(operation)
    try: return int.from_bytes(struct.pack('<f', y), 'little')
    except OverflowError: return 0xff800000 if y < 0 else 0x7f800000


class Runtime(runtime.Runtime):
    def __init__(self, sm, trace):
        super().__init__(sm)
        self.trace = trace
        self.observer = None

    def primitive(self, name, args, size):
        try: return super().primitive(name, args, size)
        except UnsupportedSemantics as error:
            if not (self.trace.approximate and name.removeprefix('mufu_') in OPERATIONS and size == 4 and
                    len(args) == 1 and 'MUFU approximation is unresolved' in str(error)): raise
        observer = self.observer
        pc = observer.lane.pc() - observer.lane.kernel.base
        operation = name.removeprefix('mufu_')
        key = pc
        self.trace.approximations.setdefault(key, dict(operation='MUFU.'+operation.upper(), pc=pc, affects=set()))
        tags = self.dependencies | {Source('approx', key, 0, 1)}
        for target in self.outputs:
            observer.assign(target, (observer.pool.collect(tags),)*max(1, target.w//8))
        return fp32(operation, args[0])


OPERATIONS = {name: ordered.operation('discovery_mufu_'+name, (32,), (32,),
              runtime='sass_prim_mufu_'+name, description='Discovery-only FP32 MUFU with strict-first fallback.')
              for name in APPROXIMATE_MUFU}


def lower(body):
    from dataclasses import replace
    statements = []
    for statement in body.statements:
        match statement:
            case ordered.Move(target, expr) if expr.op == 'mufu' and expr.w == 32 and expr.args[0] in OPERATIONS:
                statements.append(ordered.Special(OPERATIONS[expr.args[0]], (expr.args[1],), (target,)))
            case ordered.If(_, yes, no): statements.append(replace(statement, yes=lower(yes), no=lower(no)))
            case ordered.Atomic(inner): statements.append(replace(statement, body=lower(inner)))
            case _: statements.append(statement)
    return ordered.Block(tuple(statements), body.results)
