"""Concrete input dependencies and global memory accesses in reference lanes."""
from collections import Counter
from functools import lru_cache
from hashlib import blake2s
from weakref import proxy
from sass.emulate import reference
from sass.semantics import bitvec, ordered


@lru_cache(maxsize=8192)
def inputs(expr):
    if isinstance(expr, ordered.Handle): return (expr.index,)
    return tuple(map(ordered.temp_index, bitvec.leaves(expr, "temp")))


@lru_cache(maxsize=4096)
def memory_source(address): return frozenset((f"mem{address:#x}",))


def elements(file, index, count):
    return ((file, i) for i in range(index, index + count))


def word(seed, address, pattern):
    n = int.from_bytes(blake2s(f"{seed}/{address}".encode(), digest_size=4).digest(), "little")
    match pattern:
        case "small": return n % 16
        case "random": return n
        case "boundary": return (0, 1, 0x7fffffff, 0x80000000, 0xffffffff)[n % 5]
        case _: raise ValueError(f"unknown pattern {pattern}")


class Trace:
    def __init__(self, image, regions, limit, generate=None):
        self.regions, self.limit, self.generate = regions, limit, generate
        self.initial, self.reads, self.writes = {}, set(), set()
        self.used = 0
        self.control, self.addresses, self.stored = set(), set(), set()
        self.accesses, self.branches = Counter(), Counter()
        self.failure = None
        self.global_tags = {}
        self.parameters = {image["parameter_base"] + p["offset"] + j: frozenset((f"arg{i}",))
                           for i, p in enumerate(image["parameters"]) for j in range(p["size"])}

    def access(self, lane, address, size, write, sources):
        pc = lane.pc() - lane.kernel.base
        self.accesses[pc, lane.index, address, size, write] += 1
        self.addresses.update(sources)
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
        for a in span:
            if a not in ram:
                if self.generate is None: raise ValueError(f"missing initial byte at {a:#x}")
                ram[a] = self.initial[a] = self.generate(a)
            if a not in self.global_tags: self.global_tags[a] = memory_source(a & ~3)


class Observer:
    def __init__(self, lane, trace, shared):
        self.lane, self.trace = proxy(lane), trace
        self.tags = dict(ram=trace.global_tags, shared=shared, localmem={}, cbank=trace.parameters)
        self.regs, self.temps = {}, {}
        self.frame = None

    def sources(self, expr):
        return frozenset().union(*(self.temps[i] for i in inputs(expr)))

    def __call__(self, frame, statement, value):
        if frame is not self.frame:
            self.frame = frame
            self.temps.clear()
        trace = self.trace
        match statement:
            case ordered.Move(target, expr):
                self.temps[ordered.temp_index(target)] = self.sources(expr)
            case ordered.ReadRegister(target, location):
                self.temps[ordered.temp_index(target)] = frozenset().union(*(self.regs.get(k, ()) for k in elements(*location)))
            case ordered.WriteRegister(location, expr):
                self.regs.update(dict.fromkeys(elements(*location), self.sources(expr)))
            case ordered.Special(_, args, results):
                tags = frozenset().union(*map(self.sources, args))
                self.temps.update(dict.fromkeys(map(ordered.temp_index, results), tags))
            case ordered.Branch(condition):
                trace.control.update(self.sources(condition))
                trace.branches[self.lane.pc() - self.lane.kernel.base, frame.position, bool(value(condition))] += 1
            case ordered.Transfer(_, target):
                trace.control.update(self.sources(target))
            case ordered.ReadMemory(expr, space, address) | ordered.WriteMemory(space, address, expr):
                write = isinstance(statement, ordered.WriteMemory)
                start, size = value(address), expr.w // 8
                if space == "ram": trace.access(self.lane, start, size, write, self.sources(address))
                tags = self.tags[space]
                span = range(start, start + size)
                if write:
                    sources = self.sources(expr)
                    if space == "ram": trace.stored.update(sources)
                    tags.update(dict.fromkeys(span, sources))
                else:
                    self.temps[ordered.temp_index(expr)] = frozenset().union(*(tags.get(a, ()) for a in span))


class Kernel(reference.Kernel):
    def __init__(self, request, arch, trace):
        super().__init__(request, arch)
        self.trace = trace

    def group(self, threads, scope):
        lanes = super().group(threads, scope)
        shared = {}
        for lane in lanes: lane.state.observe = Observer(lane, self.trace, shared)
        return lanes
