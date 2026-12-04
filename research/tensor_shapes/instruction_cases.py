from dataclasses import dataclass, field

from sass.semantics import evaluate, lifter, ordered


def semantics(arch, cls, text, addr, status, *, writes=(), transfer=None, guard=None):
    prefix = ordered.Builder()
    condition = prefix.capture(guard) if guard is not None else None
    body = ordered.Builder(prefix.count)
    body.assign_from_inputs((location.args, value) for location, value in writes)
    if transfer is not None:
        body.emit(ordered.Transfer(transfer.kind, body.capture(transfer.target)))
    if condition is None: prefix.statements.extend(body.statements)
    else: prefix.emit(ordered.If(condition, body.block()))
    return lifter.Semantics(arch, cls, text, addr, status, body=prefix.block())


@dataclass
class TraceState(evaluate.State):
    accesses: list = field(default_factory=list)

    def load(self, space, address, width):
        if space == 'ram': self.accesses.append(address)
        return super().load(space, address, width)

    def store(self, space, address, width, value):
        if space == 'ram': self.accesses.append(address)
        return super().store(space, address, width, value)
