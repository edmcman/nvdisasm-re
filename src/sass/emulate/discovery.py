"""Generate and replay bounded global-memory inputs for a concrete launch."""
from collections import deque
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import groupby
from math import prod
from sass import launch
from sass.emulate import discovery_trace, schedule

MAX_MEMORY = 1 << 20
MAX_STEPS = 10000
MAX_ATTEMPTS = 8
WINDOW = 1 << 30
CODE_BASE = 0x100000


@dataclass
class Case:
    version: int
    kernel: str
    arch: str
    fingerprint: str
    grid: list
    block: list
    arguments: list
    allocations: list
    memory: list
    reads: list
    writes: list
    seed: int
    stats: dict

    def json(self): return asdict(self)

    def request(self, image, output=None):
        if self.version != 1: raise ValueError("unsupported discovery case version")
        if (self.kernel, self.arch, self.fingerprint) != identity(image): raise ValueError("kernel fingerprint mismatch")
        return launch.kernel_request(image, [bytes.fromhex(a) for a in self.arguments], self.memory,
                                     grid=self.grid, block=self.block, output=output)


def identity(image):
    return image["name"], image["arch"], sha256(image["code"]).hexdigest()


def ranges(addresses, memory=None):
    for _, group in groupby(enumerate(sorted(addresses)), lambda pair: pair[1] - pair[0]):
        span = [a for _, a in group]
        if memory is None: yield dict(address=span[0], size=len(span))
        else: yield dict(space="ram", address=span[0], hex=bytes(memory[a] for a in span).hex())


def execute(image, case, trace, steps):
    request = case.request(image, dict(address=0, size=0))
    request["kernel"]["max_steps"] = steps
    kernel = discovery_trace.Kernel(request, image["arch"], trace)
    result = schedule.run_kernel(request, kernel, image["arch"])
    return result, list(ranges(trace.reads)), list(ranges(trace.writes, kernel.global_memory))


def replay(image, case, *, max_steps=None, max_memory=MAX_MEMORY):
    if isinstance(case, dict): case = Case(**case)
    if sum(len(m["hex"]) // 2 for m in case.memory) > max_memory:
        raise ValueError("initial memory exceeds global memory budget")
    trace = discovery_trace.Trace(image, case.allocations, max_memory)
    result, reads, writes = execute(image, case, trace, max_steps or case.stats["max_steps"])
    if reads != case.reads: raise ValueError("replay read ranges differ")
    if writes != case.writes: raise ValueError("replay written ranges or final bytes differ")
    return result


def regions(arguments, pointers, code_size):
    for i in sorted(pointers):
        base = arguments[i]
        if not 0 < base < 1 << 64: raise ValueError(f"invalid pointer argument {i}")
        end = min(1 << 64, base + WINDOW)
        if CODE_BASE <= base < CODE_BASE + code_size: raise ValueError('allocation overlaps kernel code')
        if base < CODE_BASE: end = min(end, CODE_BASE)
        yield [base, end]


def refinements(candidate, failure, fixed, sizes, threads, block):
    values, pointers, reduced = candidate
    kind, sources = failure
    affected = {i for i in range(len(values)) if f"arg{i}" in sources} - fixed
    memory = reduced | frozenset(s for s in sources if s.startswith("mem"))
    if memory != reduced: yield values, pointers, memory
    # Try each ambiguous base separately, preserving the other possible pointers.
    ambiguous = affected & pointers
    if kind not in ("address", "budget") or sum(f"arg{i}" in sources for i in pointers) > 1:
        for i in sorted(ambiguous, reverse=True):
            yield values[:i] + (1,) + values[i+1:], pointers - {i}, reduced
    scalars = affected - pointers
    if not scalars: return
    for n in (1, 0, threads, prod(block), 2, 4, 8):
        yield tuple(n % (1 << (8 * sizes[i])) if i in scalars else v
                    for i, v in enumerate(values)), pointers, reduced


def generator(seed, pattern, reduced):
    @lru_cache(maxsize=4096)
    def word(address):
        if f"mem{address:#x}" in reduced: return 0
        return discovery_trace.word(seed, address, pattern)
    return lambda a: word(a & ~3) >> (8 * (a % 4)) & 255


def generate(image, *, grid, block, seed=0, arguments=None, pointers=(), scalars=(), pattern="small",
             max_steps=MAX_STEPS, max_memory=MAX_MEMORY, max_attempts=MAX_ATTEMPTS, report=None):
    grid, block, threads = launch.geometry(grid=grid, block=block)
    if pattern not in ("small", "random", "boundary"): raise ValueError(f"unknown pattern {pattern}")
    if min(max_steps, max_memory, max_attempts) <= 0: raise ValueError("budgets must be positive")
    sizes = [p["size"] for p in image["parameters"]]
    arguments = dict(arguments or {})
    fixed, scalar = set(pointers), set(scalars)
    if any(type(v) is not int for v in arguments.values()): raise ValueError("argument overrides must be integers")
    if (fixed | scalar | arguments.keys()) - set(range(len(sizes))): raise ValueError("unknown argument index")
    if fixed & scalar: raise ValueError("inconsistent pointer and scalar hints")
    wide = {i for i, size in enumerate(sizes) if size == 8}
    if fixed - wide: raise ValueError("pointer argument must be 8 bytes")
    ptrs = wide - scalar
    values = [arguments.get(i, (i + 1) << 32 if i in ptrs else min(threads, 16, (1 << (8*n)) - 1))
              for i, n in enumerate(sizes)]
    first = tuple(values), frozenset(ptrs), frozenset()
    queue, seen, failures = deque([first]), {first}, []
    while queue and len(failures) < max_attempts:
        candidate = queue.popleft()
        values, ptrs, reduced = candidate
        attempt = len(failures)
        if report: report(f"attempt {attempt + 1} arguments {values}, pointers {sorted(ptrs)}, zeroed words {len(reduced)}")
        payloads = launch.serialize_arguments(sizes, values)
        allocations = list(regions(values, ptrs, len(image["code"])))
        case = Case(1, *identity(image), list(grid), list(block), [p.hex() for p in payloads],
                    allocations, [], [], [], seed, dict(max_steps=max_steps, attempts=attempt + 1, failures=failures))

        trace = discovery_trace.Trace(image, allocations, max_memory, generator(seed, pattern, reduced))
        try:
            result, case.reads, case.writes = execute(image, case, trace, max_steps)
            if not trace.accesses:
                trace.failure = ("inactive", trace.control)
                raise ValueError("no global memory activity")
        except (RuntimeError, ValueError) as error:
            if "instruction limit" in str(error): trace.failure = ("steps", trace.control)
            if trace.failure is None: raise
            kind, sources = trace.failure
            for alternative in refinements(candidate, trace.failure, fixed | arguments.keys(), sizes, threads, block):
                if alternative not in seen:
                    seen.add(alternative)
                    queue.append(alternative)
            message = f"attempt {attempt + 1}: {error}; {kind} dependencies {sorted(sources)}"
            failures.append(message)
            if report: report(message)
            continue
        case.memory = list(ranges(trace.initial, trace.initial))
        case.stats.update(steps=result["steps"], visited=result["visited"], accesses=trace.accesses.total(),
                          branch_outcomes=len(trace.branches), initial_bytes=len(trace.initial), touched_bytes=trace.used,
                          address_inputs=sorted(trace.addresses), control_inputs=sorted(trace.control),
                          stored_inputs=sorted(trace.stored))
        replay(image, case, max_memory=max_memory)
        return case
    raise RuntimeError("discovery failed: " + "\n".join(failures))
