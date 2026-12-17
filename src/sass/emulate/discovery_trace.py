"""Concrete byte dependencies and global memory accesses in reference lanes."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2s
from weakref import proxy
from sass.decode import ir
from sass.emulate import discovery_dependencies, reference
from sass.semantics import bitvec, ordered


@dataclass(frozen=True, order=True)
class Source:
    kind: str
    index: int
    start: int
    stop: int

    def label(self, sizes):
        match self.kind:
            case "arg":
                name = f"arg{self.index}"
                return name if self.start == 0 and self.stop == sizes[self.index] <= 8 else f"{name}[{self.start}:{self.stop}]"
            case "mem": return f"mem{self.start:#x}[{self.stop-self.start}]"
            case _: return f"{self.kind}{self.index}"


def merged(sources):
    sources = frozenset(sources)
    if len(sources) < 2: return sources
    groups = {}
    for s in sources:
        key = s.kind, s.index
        previous = groups.get(key)
        match previous:
            case None: groups[key] = s
            case list(): previous.append(s)
            case _: groups[key] = [previous, s]
    if len(groups) == len(sources): return sources
    result = []
    for group in groups.values():
        if isinstance(group, Source):
            result.append(group)
            continue
        group.sort(key=lambda s: s.start)
        first = group[0]
        start, stop = first.start, first.stop
        for s in group[1:]:
            if stop < s.start:
                result.append(Source(first.kind, first.index, start, stop))
                start = s.start
            stop = max(stop, s.stop)
        result.append(Source(first.kind, first.index, start, stop))
    return frozenset(result)


@lru_cache(maxsize=8192)
def inputs(expr):
    if isinstance(expr, ordered.Handle): return (expr.index,)
    return tuple(map(ordered.temp_index, bitvec.leaves(expr, "temp")))


@lru_cache(maxsize=8192)
def arithmetic_roles(expr):
    return tuple((role, node) for op, role in (('mul', 'stride'), ('add', 'offset'),
                                         ('ult', 'count'), ('ule', 'count'), ('slt', 'count'), ('sle', 'count'))
                 for node in bitvec.leaves(expr, op))


@lru_cache(maxsize=2048)
def register_keys(location):
    file, index, count = location
    return tuple((file, i) for i in range(index, index + count))


def word(seed, address, pattern):
    n = int.from_bytes(blake2s(f"{seed}/{address}".encode(), digest_size=4).digest(), "little")
    match pattern:
        case "small": return n % 16
        case "random": return n
        case "boundary": return (0, 1, 0x7fffffff, 0x80000000, 0xffffffff)[n % 5]
        case _: raise ValueError(f"unknown pattern {pattern}")


class Trace:
    def __init__(self, image, regions, limit, generate=None, approximate=False, provenance=True):
        self.pool = discovery_dependencies.Pool()
        self.regions, self.limit, self.generate = regions, limit, generate
        self.initial, self.reads, self.writes = {}, set(), set()
        self.used = 0
        self.control, self.addresses, self.stored = set(), set(), set()
        self.accesses, self.branches = 0, Counter()
        self.failure = None
        self.global_tags, self.loads = {}, {}
        self.repair_loads = defaultdict(set)
        self.roles = defaultdict(set)
        self.widths = set()
        self.fields = set()
        self.sizes = [p["size"] for p in image["parameters"]]
        self.parameters = {image["parameter_base"] + p["offset"] + j: frozenset((Source("arg", i, j, j+1),))
                           for i, p in enumerate(image["parameters"]) for j in range(p["size"])}
        self.approximate, self.approximations = approximate, {}
        self.assertions, self.first_decision = [], None
        self.direct_assertions = set()
        self.has_assertions = any(r['symbol'] == '__assertfail' for r in image.get('relocations', ()))
        self.tracking = generate is not None and provenance or approximate or self.has_assertions
        for i, relocation in enumerate(image.get('relocations', ())):
            section = relocation['section']
            if relocation['symbol'] != '__assertfail' or relocation.get('addend', 0): continue
            if section == '.text.'+image['name']:
                self.direct_assertions.add(relocation['offset'] & ~15)
            if relocation['type'] != 2 or not section.startswith('.nv.constant'): continue
            bank, _, owner = section[len('.nv.constant'):].partition('.')
            if owner and owner != image['name']: continue
            address = (int(bank) << 32) + relocation['offset']
            self.parameters.update((address+j, frozenset((Source('assert', i, j, j+1),))) for j in range(8))

        self.parameters = {a: self.pool.collect(tags) for a, tags in self.parameters.items()}

    def fields_in(self, sources):
        result = set()
        for source in merged(sources):
            if source.kind == 'arg' and self.sizes[source.index] <= 8:
                result.add(Source('arg', source.index, 0, self.sizes[source.index]))
                continue
            fields = sorted((s for s in self.fields if s.kind == source.kind and s.index == source.index and
                            source.start <= s.start and s.stop <= source.stop), key=lambda s: (s.start, -s.stop)) if source.kind == 'arg' else []
            end = source.start
            for field in fields:
                if field.start < end: continue
                if end < field.start: result.add(Source(source.kind, source.index, end, field.start))
                result.add(field)
                end = field.stop
            if end < source.stop: result.add(Source(source.kind, source.index, end, source.stop))
        return result

    def labels(self, sources): return sorted(s.label(self.sizes) for s in self.fields_in(sources))

    def use(self, sources, role):
        sources = merged(sources)
        for source in sources:
            self.roles[source].add(role)
            if source.kind == "approx" and role in ("address", "control", "stored"):
                self.approximations[source.index]["affects"].add(role)
        return sources

    def access(self, lane, address, size, write, sources):
        pc = lane.pc() - lane.kernel.base
        self.accesses += 1
        dependencies = self.use(sources, "address")
        self.addresses.update(dependencies)
        self.widths.update((s.start, s.stop-s.start) for s in dependencies if s.kind == "mem")
        span = range(address, address + size)
        if not any(lo <= address and address + size <= hi for lo, hi in self.regions):
            self.failure = ("address", sources)
            raise ValueError(f"access outside allocations at {address:#x} ({size} bytes)")
        self.used += sum(a not in self.reads and a not in self.writes for a in span)
        if self.used > self.limit:
            self.failure = ("budget", sources | self.control)
            raise ValueError("global memory budget exceeded")
        (self.writes if write else self.reads).update(span)
        if write: return
        ram = lane.state.memory["ram"]
        if self.generate is None and not self.tracking:
            missing = next((a for a in span if a not in ram), None)
            if missing is not None: raise ValueError(f"missing initial byte at {missing:#x}")
            return
        group = tuple(sorted(dependencies))
        record = pc, address, size, group
        for a in span:
            if a not in ram:
                if self.generate is None: raise ValueError(f"missing initial byte at {a:#x}")
                ram[a] = self.initial[a] = self.generate(a, pc, address, size, group)
                if self.tracking: self.loads[a] = record
            if self.tracking and a not in self.global_tags: self.global_tags[a] = self.pool.source(Source("mem", address, a, a+1))


class Observer:
    def __init__(self, lane, trace, shared):
        self.lane, self.trace = proxy(lane), trace
        self.pool = trace.pool
        self.tags = dict(ram=trace.global_tags, shared=shared, localmem={}, cbank=trace.parameters)
        self.regs, self.temps, self.compact = {}, {}, {}
        self.frame = self.decision = None
        self.index_regs, self.index_temps, self.flow = set(), set(), frozenset()

    def joined(self, index):
        if index not in self.compact:
            parts = self.temps.get(index, ())
            self.compact[index] = (
                parts[0] if parts and parts.count(parts[0]) == len(parts)
                else self.pool.union(*parts))
        return self.compact[index]

    def assign(self, target, parts):
        index = ordered.temp_index(target)
        self.temps[index] = parts
        self.compact.pop(index, None)

    def sources(self, expr):
        if isinstance(expr, ordered.Handle) or expr.op == 'temp': return self.pool.resolve(self.joined(ordered.temp_index(expr)))
        return self.pool.resolve(self.pool.union(*self.parts(expr)))

    def indexed(self, expr): return not self.index_temps.isdisjoint(inputs(expr))

    def parts(self, expr):
        if isinstance(expr, ordered.Handle): return self.temps.get(expr.index, (0,))
        n = max(1, (expr.w + 7)//8)
        match expr.op, expr.args:
            case "temp", _: return self.temps.get(ordered.temp_index(expr), (0,)*n)
            case "extract", (value, hi, lo) if lo % 8 == 0:
                return self.parts(value)[lo//8:hi//8+1]
            case "concat", args: return tuple(s for a in reversed(args) for s in self.parts(a))
            case "zext", (value,):
                parts = self.parts(value)
                return parts + (0,)*(n-len(parts))
            case "const", _: return (0,)*n
            case _:
                match inputs(expr):
                    case (): return (0,)*n
                    case (i,): tags = self.joined(i)
                    case indices: tags = self.pool.union(*map(self.joined, indices))
                if self.trace.has_assertions:
                    tags = self.pool.collect(s for s in self.pool.resolve(tags) if s.kind != 'assert')
                return (tags,)*n

    def __call__(self, frame, statement, value):
        trace = self.trace
        if not trace.tracking:
            match statement:
                case ordered.Branch(condition):
                    pc = self.lane.pc() - self.lane.kernel.base
                    trace.branches[pc, frame.position, bool(value(condition))] += 1
                case ordered.ReadMemory(expr, 'ram', address) | ordered.WriteMemory('ram', address, expr):
                    trace.access(self.lane, value(address), expr.w//8, isinstance(statement, ordered.WriteMemory), frozenset())
            return
        if frame is not self.frame:
            self.frame = frame
            self.temps.clear()
            self.compact.clear()
            self.index_temps.clear()
        match statement:
            case ordered.Move(target, expr):
                self.assign(target, self.parts(expr))
                if self.indexed(expr): self.index_temps.add(ordered.temp_index(target))
                for role, expression in arithmetic_roles(expr):
                    if role != 'count' or self.indexed(expression): trace.use(self.sources(expression), role)
            case ordered.ReadRegister(target, (file, index, 1)) if target.w != 64:
                key = file, index
                self.assign(target, self.regs.get(key, (0,)*max(1, target.w//8)))
                if key in self.index_regs or file == 'SR' and index in self.lane.kernel.thread_registers:
                    self.index_temps.add(ordered.temp_index(target))
            case ordered.ReadRegister(target, location):
                parts = tuple(s for k in register_keys(location)
                    for s in self.regs.get(k, (0,)*max(1, target.w//8//location[2])))
                self.assign(target, parts)
                if any(k in self.index_regs or k[0] == 'SR' and k[1] in self.lane.kernel.thread_registers for k in register_keys(location)):
                    self.index_temps.add(ordered.temp_index(target))
                if target.w == 64:
                    trace.fields.update(s for s in self.pool.resolve(self.pool.union(*parts)) if s.kind == 'arg' and s.stop-s.start == 8)
            case ordered.WriteRegister(location, expr):
                parts = self.parts(expr)
                count = max(1, len(parts)//location[2])
                if self.flow: parts = tuple(self.pool.union(tags, self.pool.collect(self.flow)) for tags in parts)
                indexed = self.indexed(expr)
                keys = register_keys(location)
                if len(keys) == 1: self.regs[keys[0]] = parts
                else:
                    for j, key in enumerate(keys): self.regs[key] = parts[j*count:(j+1)*count]
                if indexed: self.index_regs.update(keys)
                else: self.index_regs.difference_update(keys)
            case ordered.Special(spec, args, results):
                tags = frozenset().union(*map(self.sources, args))
                runtime = self.lane.kernel.runtime
                runtime.observer = self
                runtime.outputs = results
                runtime.dependencies = tags
                for result in results:
                    self.assign(result, (self.pool.collect(tags),)*max(1, result.w//8) if not isinstance(result, ordered.Handle) else (self.pool.collect(tags),))
            case ordered.Branch(condition):
                sources = self.sources(condition)
                trace.control.update(trace.use(sources, "control"))
                self.flow |= frozenset(s for s in sources if s.kind == 'approx')
                pc = self.lane.pc() - self.lane.kernel.base
                trace.branches[pc, frame.position, bool(value(condition))] += 1
                if sources:
                    self.decision = pc, sources
                    if trace.first_decision is None or self.lane.index <= trace.first_decision[0]:
                        trace.first_decision = self.lane.index, sources
            case ordered.Transfer(_, target):
                trace.control.update(trace.use(self.sources(target), "control"))
            case ordered.ReadMemory(expr, space, address) | ordered.WriteMemory(space, address, expr):
                write = isinstance(statement, ordered.WriteMemory)
                start, size = value(address), expr.w // 8
                if space == "ram": trace.access(self.lane, start, size, write, self.sources(address) | self.flow)
                tags = self.tags[space]
                span = range(start, start + size)
                if write:
                    sources = self.sources(expr) | self.flow
                    if space == "ram": trace.stored.update(trace.use(sources, "stored"))
                    parts = self.parts(expr)
                    tags.update(zip(span, (self.pool.union(dependencies, self.pool.collect(self.flow)) for dependencies in parts) if self.flow else parts))
                else:
                    if space == 'cbank': trace.fields.update(self.pool.resolve(self.pool.union(*(tags.get(a, 0) for a in span))))
                    indirect = frozenset(s for s in self.sources(address) if s.kind == 'approx') | self.flow
                    parts = tuple(tags.get(a, 0) for a in span)
                    self.assign(expr, tuple(self.pool.union(dependencies, self.pool.collect(indirect)) for dependencies in parts) if indirect else parts)


class Kernel(reference.Kernel):
    def __init__(self, request, arch, trace):
        super().__init__(request, arch)
        from sass.emulate import discovery_runtime
        self.trace = trace
        self.thread_registers = {v for k, v in ir.load(arch).enums['SpecialRegister'].items() if k.startswith(('SR_TID.', 'SR_CTAID.'))}
        self.runtime = discovery_runtime.Runtime(int(arch[2:]), trace)

    def lift(self, pc):
        if pc not in self.lifted:
            semantics = super().lift(pc)
            if self.trace.approximate and semantics.body is not None:
                from dataclasses import replace
                from sass.emulate import discovery_runtime
                self.lifted[pc] = replace(semantics, body=discovery_runtime.lower(semantics.body))
        return self.lifted[pc]

    def group(self, threads, scope):
        lanes = super().group(threads, scope)
        if self.trace.tracking:
            previous, pool = self.trace.pool, discovery_dependencies.Pool()
            roots = set(self.trace.global_tags.values()) | set(self.trace.parameters.values())
            remap = {index: pool.collect(previous.resolve(index)) for index in roots}
            self.trace.global_tags = {a: remap[index] for a, index in self.trace.global_tags.items()}
            self.trace.parameters = {a: remap[index] for a, index in self.trace.parameters.items()}
            self.trace.pool = pool
        shared = {}
        for lane in lanes:
            lane.__class__ = Lane
            lane.state.observe = Observer(lane, self.trace, shared)
        return lanes


APPROXIMATE_MUFU = ("ex2", "sqrt", "lg2")


def unresolved_approximation(message):
    return any(f"MUFU approximation is unresolved for {op.upper()}" in message for op in APPROXIMATE_MUFU)


class Lane(reference.Lane):
    def step(self, decoded, context):
        from sass.emulate import discovery_assertions
        discovery_assertions.check(self, decoded)
        try: return super().step(decoded, context)
        finally: self.kernel.runtime.context = {}  # Async state holds a reference to this lane.
