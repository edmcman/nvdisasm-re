"""Generate and replay bounded global-memory inputs for a concrete launch."""
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import count, groupby
from math import prod
from sass import launch
from sass.emulate import callbacks, discovery_trace

MAX_BLOCKS = 8
MAX_MEMORY = 1 << 20
MAX_STEPS = 200000
MAX_TOTAL_STEPS = 1 << 28
MAX_ATTEMPTS = 256
WINDOW = 1 << 30
CODE_BASE = 0x100000


def select_blocks(total, limit):
    if type(limit) is not int or limit <= 0: raise ValueError("max_blocks must be a positive integer")
    if total <= limit: return None
    if limit == 1: return [0]
    return [i * (total - 1) // (limit - 1) for i in range(limit)]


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
    status: str = "verified"
    block_ids: list[int] | None = None

    def __post_init__(self):
        self.blocks()
        if self.status not in ('verified', 'unverified'): raise ValueError('invalid discovery verification status')

    def blocks(self):
        total, ids = prod(self.grid), self.block_ids
        if self.version == 1 and ids is None: return range(total)
        if (self.version != 2 or not isinstance(ids, list) or not 0 < len(ids) < total
                or any(type(i) is not int or not 0 <= i < total for i in ids) or len(set(ids)) != len(ids)):
            raise ValueError("invalid discovery case version or block selection")
        return ids

    def json(self):
        record = asdict(self)
        if self.version == 1: del record["block_ids"]
        return record

    def request(self, image, output=None):
        if self.version != 1 or self.block_ids is not None: raise ValueError("sampled cases require discovery.replay")
        return self._request(image, output)

    def _request(self, image, output):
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


def execute(image, case, trace, steps, total_steps=None):
    request = case._request(image, dict(address=0, size=0))
    request["kernel"]["max_steps"] = steps
    if total_steps: request["kernel"]["max_total_steps"] = total_steps
    if trace.native:
        from sass.emulate import discovery_native
        result, memory = discovery_native.execute(image, request, case, trace)
        return result, list(ranges(trace.reads)), list(ranges(trace.writes, memory))
    kernel = discovery_trace.Kernel(request, image["arch"], trace)
    result = callbacks.run(request, kernel, image["arch"], block_ids=case.blocks())
    return result, list(ranges(trace.reads)), list(ranges(trace.writes, kernel.global_memory))


def replay(image, case, *, max_steps=None, max_memory=MAX_MEMORY, native=False, fusion=True):
    if isinstance(case, dict): case = Case(**case)
    if sum(len(m["hex"]) // 2 for m in case.memory) > max_memory:
        raise ValueError("initial memory exceeds global memory budget")
    trace = discovery_trace.Trace(image, case.allocations, max_memory, native=native)
    trace.fusion = fusion
    steps = max_steps or case.stats["max_steps"]
    try: result, reads, writes = execute(image, case, trace, steps)
    except (RuntimeError, ValueError, NotImplementedError) as error:
        if not trace.native or "confirmed device assertion" in str(error): raise
        trace = discovery_trace.Trace(image, case.allocations, max_memory)
        result, reads, writes = execute(image, case, trace, steps)
    if reads != case.reads: raise ValueError("replay read ranges differ")
    if writes != case.writes: raise ValueError("replay written ranges or final bytes differ")
    return result


Source = discovery_trace.Source


@dataclass(frozen=True)
class Repair:
    pc: int
    offset: int
    width: int
    value: int = 0
    group: tuple = ()
    size: int = 0
    base: int = 0


@dataclass(frozen=True)
class Candidate:
    arguments: tuple
    pointers: frozenset
    repairs: tuple = ()

    def change(self, changes, *, pointers=None, repairs=None):
        values = list(self.arguments)
        for field, value in changes.items():
            data = bytearray(values[field.index])
            data[field.start:field.stop] = (value % (1 << (8*(field.stop-field.start)))).to_bytes(field.stop-field.start, 'little')
            values[field.index] = bytes(data)
        return Candidate(tuple(values), self.pointers if pointers is None else frozenset(pointers),
                         self.repairs if repairs is None else tuple(sorted(set(repairs), key=lambda r: (r.pc, r.offset, r.width, r.value, r.group, r.size, r.base))))


def field_value(candidate, field):
    return int.from_bytes(candidate.arguments[field.index][field.start:field.stop], 'little')


def regions(candidate, code_size):
    for field in sorted(candidate.pointers):
        base = field_value(candidate, field)
        if not 0 < base < 1 << 64: raise ValueError(f"invalid pointer {field}")
        end = min(1 << 64, base + WINDOW)
        if base < CODE_BASE + code_size and CODE_BASE < end:
            if base < CODE_BASE: end = CODE_BASE
            else: raise ValueError('allocation overlaps kernel code')
        yield [base, end]


def overlaps(field, fields):
    return any(s.kind == field.kind and s.index == field.index and s.start < field.stop and field.start < s.stop for s in fields)


def pointer_windows(sources, sizes, fixed, pointers):
    windows = (discovery_trace.Source('arg', s.index, start, start+8)
               for s in sorted(discovery_trace.merged(sources))
               if s.kind == 'arg' and s.index not in fixed and sizes[s.index] > 8
               for start in range(s.start, s.stop-7))
    return sorted((w for w in windows if not overlaps(w, pointers)), key=lambda w: bool(w.start % 8))


def embedded_address(candidate):
    occupied = [field_value(candidate, s) for s in candidate.pointers]
    slots = count((len(candidate.arguments)+len(candidate.pointers)+1) << 32, 1 << 32)
    return next(b for b in slots if all(abs(b-a) >= WINDOW for a in occupied))


def refinements(candidate, trace, fixed, threads, block):
    kind, sources = trace.failure
    if kind in ('address', 'budget'):
        used_addresses = trace.addresses | (sources if kind == 'address' else set())
        address_fields = trace.fields_in(used_addresses)
        counts = {s for s, roles in trace.roles.items() if s.kind == 'arg' and 'count' in roles}
        bounds = {s for s in trace.fields_in(trace.control) if s.kind == 'arg' and
                  s.index not in fixed and overlaps(s, counts) and not overlaps(s, address_fields)
                  and (s in candidate.pointers or kind == 'budget' and not overlaps(s, candidate.pointers))}
        for field in sorted(bounds):
            current = field_value(candidate, field)
            for n in (min(threads, 16), 1):
                if n < current:
                    yield candidate.change({field: n}, pointers=candidate.pointers-{field})
    if kind == 'budget': return
    evidence = sources | (trace.addresses if kind == 'address' else set())
    affected = {s for s in trace.fields_in(evidence) if s.kind == 'arg' and s.index not in fixed}
    repairs = list(candidate.repairs)
    for source in sorted(discovery_trace.merged(sources)):
        if source.kind != 'mem': continue
        records = trace.repair_loads[source] if trace.native else {
            trace.loads[a] for a in range(source.start, source.stop) if a in trace.loads}
        for pc, start, size, group in sorted(records):
            lo, hi = max(start, source.start), min(start+size, source.stop)
            if lo < hi:
                base = next(lo for lo, hi in trace.regions if lo <= start < hi)
                repairs.append(Repair(pc, lo-start, hi-lo, group=group, size=size, base=base))
    repaired = candidate.change({}, repairs=repairs)
    ambiguous = affected & candidate.pointers
    scalar = {s for s in affected if not overlaps(s, candidate.pointers)}
    if kind == 'address':
        for field in pointer_windows(sources, trace.sizes, fixed, candidate.pointers):
            yield repaired.change({field: embedded_address(candidate)}, pointers=candidate.pointers | {field})
    address_fields = trace.fields_in(trace.addresses)
    strides = {s for s in scalar if any('stride' in uses and r.kind == 'arg' and r.index == s.index and
               s.start <= r.start and r.stop <= s.stop for r, uses in trace.roles.items())}
    offsets = sorted((scalar-strides) & address_fields)
    controls = {s for s in trace.fields_in(trace.control) if s.kind == 'arg' and
                s.index not in fixed and not overlaps(s, candidate.pointers) and s not in offsets}
    if kind == 'address' and offsets:
        for count in (2, 1, threads):
            changes = {s: j*4096 for j, s in enumerate(offsets)}
            changes.update(dict.fromkeys(strides, 1))
            changes.update((s, count) for s in controls)
            yield repaired.change(changes)
    if kind == 'address' and strides: yield repaired.change(dict.fromkeys(strides, 1))
    if repaired != candidate: yield repaired
    if kind != 'address' or len(ambiguous) > 1:
        for s in sorted(ambiguous, reverse=True):
            for n in ((0, 4096, 1) if kind == 'address' else (1,)):
                yield repaired.change({s: n}, pointers=candidate.pointers-{s})
    if not scalar: return
    small = min(threads, 16)
    counted = kind == 'inactive' and any('count' in trace.roles[s] for s in scalar)
    yield repaired.change(dict.fromkeys(scalar, small if counted else 1))
    if kind == 'inactive':
        for field in sorted(scalar)[:8]:
            if len(scalar) > 1:
                for n in (0, 1, small):
                    yield repaired.change({field: n})
            if trace.sizes[field.index] > 8 and field.stop - field.start == 8:
                lo = Source('arg', field.index, field.start, field.start+4)
                hi = Source('arg', field.index, field.start+4, field.stop)
                yield repaired.change({lo: 1, hi: 1})
                for half in (lo, hi):
                    for n in (0, 1):
                        yield repaired.change({half: n})
    for n in (1, 0, threads, prod(block), 2, 4, 8):
        yield repaired.change(dict.fromkeys(scalar, n))


def generator(seed, pattern, repairs):
    @lru_cache(maxsize=4096)
    def word(address): return discovery_trace.word(seed, address, pattern)
    def byte(a, pc, start, size, group):
        for repair in repairs:
            offset = a-start-repair.offset
            if (repair.group == group and repair.size == size and repair.base <= a < repair.base+WINDOW and
                0 <= offset < repair.width): return repair.value >> (8*offset) & 255
        # Scalar 64-bit loads are one integer, including unaligned loads.
        if size == 8:
            offset = a-start
            return word(start) >> (8*offset) & 255
        return word(a & ~3) >> (8*(a%4)) & 255
    byte.repairs = repairs
    byte.pattern = pattern
    return byte


def generate(image, *, grid, block, seed=0, arguments=None, pointers=(), scalars=(), pattern="small",
             max_blocks=MAX_BLOCKS, max_steps=MAX_STEPS, max_total_steps=None, max_memory=MAX_MEMORY, max_attempts=MAX_ATTEMPTS, report=None, approximate=False, provenance=False, native=True, fusion=True):
    grid, block, threads = launch.geometry(grid=grid, block=block)
    ids = select_blocks(prod(grid), max_blocks)
    if pattern not in ("small", "random", "boundary"): raise ValueError(f"unknown pattern {pattern}")
    if max_total_steps is None:
        max_total_steps = MAX_TOTAL_STEPS * max(MAX_BLOCKS, len(ids or range(prod(grid)))) // MAX_BLOCKS
    if min(max_steps, max_total_steps, max_memory, max_attempts) <= 0: raise ValueError("budgets must be positive")
    sizes = [p["size"] for p in image["parameters"]]
    arguments = dict(arguments or {})
    fixed, scalar = set(pointers), set(scalars)
    if any(type(v) is not int for v in arguments.values()): raise ValueError("argument overrides must be integers")
    if (fixed | scalar | arguments.keys()) - set(range(len(sizes))): raise ValueError("unknown argument index")
    if fixed & scalar: raise ValueError("inconsistent pointer and scalar hints")
    wide = {i for i, size in enumerate(sizes) if size == 8}
    if fixed - wide: raise ValueError("pointer argument must be 8 bytes")
    ptrs = wide - scalar
    values = [arguments.get(i, (i + 1) << 32 if i in ptrs else
              min(threads, 16, (1 << (8*n)) - 1) if n <= 8 else 0) for i, n in enumerate(sizes)]
    first = Candidate(tuple(launch.serialize_arguments(sizes, values)), frozenset(Source('arg', i, 0, 8) for i in ptrs))
    tracking = provenance or approximate or report is not None
    queue, seen, failures = deque([(first, None)]), {first}, []
    widths, roles, assertions = set(), defaultdict(set), []
    budget_exceeded = False
    def remember(trace):
        widths.update(trace.widths)
        for source, uses in trace.roles.items():
            for field in trace.fields_in({source}): roles[field.label(sizes)].update(uses)
        assertions.extend(trace.assertions)
    while queue and len(failures) < max_attempts:
        candidate, parent_fault = queue.popleft()
        attempt = len(failures)
        if report: report(f"attempt {attempt + 1} arguments {[v.hex() for v in candidate.arguments]}, repairs {candidate.repairs}")
        allocations = list(regions(candidate, len(image["code"])))
        case = Case(2 if ids else 1, *identity(image), list(grid), list(block), [p.hex() for p in candidate.arguments],
                    allocations, [], [], [], seed, dict(max_steps=max_steps, attempts=attempt + 1, failures=list(failures)), block_ids=ids)
        trace = discovery_trace.Trace(image, allocations, max_memory,
                                      generator(seed, pattern, candidate.repairs), approximate=approximate, provenance=tracking, native=native)
        trace.fusion = fusion
        try:
            result, case.reads, case.writes = execute(image, case, trace, max_steps, max_total_steps)
            if not trace.accesses:
                trace.failure = ("inactive", trace.first_decision[1] if trace.first_decision else trace.control)
                raise ValueError("no global memory activity")
        except (RuntimeError, ValueError, NotImplementedError) as error:
            if trace.native and tracking and trace.failure is None and "instruction limit" not in str(error):
                native = False
                queue.appendleft((candidate, parent_fault))
                continue
            tracking = True
            if not trace.tracking:
                queue.appendleft((candidate, parent_fault))
                continue
            if "instruction limit" in str(error): trace.failure = ("steps", trace.control)
            if trace.failure is None: raise
            kind, sources = trace.failure
            budget_exceeded |= kind == 'budget'
            alternatives = [a for a in dict.fromkeys(refinements(candidate, trace, fixed | arguments.keys(), threads, block)) if a not in seen]
            seen.update(alternatives)
            fault = (str(error), frozenset(sources)) if kind == 'address' else None
            siblings = []
            if fault and fault == parent_fault:
                while queue and queue[0][1] == fault:
                    siblings.append(queue.popleft())
            queue.extendleft((a, fault if a.pointers > candidate.pointers else None)
                             for a in reversed(alternatives))
            queue.extendleft(reversed(siblings))
            message = f"attempt {attempt + 1}: {error}; {kind} dependencies {trace.labels(sources)}"
            failures.append(message)
            if report: report(message)
            continue
        finally: remember(trace)
        case.memory = list(ranges(trace.initial, trace.initial))
        case.stats.update(sampled=ids is not None, blocks=len(case.blocks()), total_blocks=prod(grid), threads=result["threads"], total_threads=threads,
                          provenance=trace.tracking, engine="native" if trace.native else "reference", steps=result["steps"], visited=result["visited"], accesses=trace.accesses,
                          branch_outcomes=len(trace.branches), initial_bytes=len(trace.initial), touched_bytes=trace.used,
                          address_inputs=trace.labels(trace.addresses), control_inputs=trace.labels(trace.control),
                          stored_inputs=trace.labels(trace.stored), inferred_widths=[dict(address=a, width=w) for a,w in sorted(widths)],
                          argument_roles={k: sorted(v) for k,v in sorted(roles.items()) if k.startswith('arg')},
                          repairs=[asdict(r) for r in candidate.repairs],
                          argument_repairs=[dict(field=s.label(sizes), before=first.arguments[s.index][s.start:s.stop].hex(),
                                                 after=candidate.arguments[s.index][s.start:s.stop].hex())
                                            for s in sorted(trace.fields_in(trace.addresses | trace.control)) if s.kind == 'arg' and
                                            first.arguments[s.index][s.start:s.stop] != candidate.arguments[s.index][s.start:s.stop]],
                          assertions=assertions,
                          approximations=[dict(r, affects=sorted(r['affects'])) for _, r in sorted(trace.approximations.items())])
        if not trace.tracking:
            for key in ('address_inputs', 'control_inputs', 'stored_inputs', 'inferred_widths', 'argument_roles'):
                del case.stats[key]
        try: replay(image, case, max_memory=max_memory, native=trace.native, fusion=fusion)
        except RuntimeError as error:
            if not case.stats['approximations'] or not discovery_trace.unresolved_approximation(str(error)): raise
            case.status = 'unverified'
            case.stats['verification_error'] = str(error)
        if report:
            report(f"{case.status}: roles {case.stats['argument_roles']}, widths {case.stats['inferred_widths']}")
            report(f"memory repairs {case.stats['repairs']}, argument repairs {case.stats['argument_repairs']}")
            for assertion in case.stats['assertions']: report(f"assertion {assertion}")
        return case
    budget = f" (global memory budget exceeded, limit {max_memory} bytes)" if budget_exceeded else ""
    raise RuntimeError(f"discovery failed{budget}: " + "\n".join(failures))
