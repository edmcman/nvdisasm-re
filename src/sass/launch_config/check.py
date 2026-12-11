"""Block shapes a kernel's global stores allow (`docs/launch-config.md`, Race and hole check).

A launch is taken to be correct when
- no two threads store to one address (no write race; atomics excepted), and
- each output's stored bytes form one contiguous range (no hole).
Stores are evaluated concretely over the threads of candidate blocks, in the first two blocks
along each grid axis the stores read (more along the nearest, to close a hole), at every
iteration of the loops whose counters they read."""
from dataclasses import dataclass, field
from itertools import product
from math import prod
from sass.semantics import bitvec
from sass.semantics.evaluate import expanded
from sass.symbolic import execute
from sass.symbolic.inputs import input_bits, pointer_fields

AXES = "xyz"
LIMIT = 1024          # threads per block on every architecture
SPAN = 2048           # most blocks evaluated along the nearest grid axis to close a hole
BASE = 40             # the k-th pointer argument (sorted by name) is (k + 1) << BASE
BUDGET = 8_000_000    # store evaluations per kernel
# Values a guard's loaded operand takes: a thread stores if its guard holds for any (0, 1.0f,
# infinity, NaN, an arbitrary pattern), so data-dependent guards count every possible writer.
SAMPLES = (0, 0x3F800000, 0x7F800000, 0x7FC00000, 0x12345678)


class Unchecked(Exception): pass


def compiled(e):
    """e as a Python function of {param name: value}, through bitvec.OPS (evaluate's semantics)."""
    e, names, lines, env = expanded(e), {}, [], {"OPS": bitvec.OPS, "mask": bitvec.mask}

    def emit(x):
        if not isinstance(x, bitvec.Expr): return repr(x)
        if id(x) in names: return names[id(x)]
        match x.op:
            case "const": code = repr(x.args[0])
            case "param": code = f"p[{x.args[0]!r}] & {bitvec.mask(x.w)}"
            case "ite":
                c, a, b = (emit(y) for y in x.args)
                code = f"{a} if {c} else {b}"
            case op if op in bitvec.OPS:
                args = ", ".join(emit(y) for y in x.args)
                widths = tuple(y.w if isinstance(y, bitvec.Expr) else None for y in x.args)
                code = f"OPS[{op!r}](({args},), {widths!r}, {x.w})"
            case op: raise Unchecked(f"{op} in a store's address or guard")
        names[id(x)] = name = f"t{len(names)}"
        lines.append(f"    {name} = {code}")
        return name

    result = emit(e)
    exec("def f(p):\n" + "\n".join(lines) + f"\n    return {result}\n", env)
    return env["f"]


@dataclass
class Site:
    """One global store: its compiled address and guard, byte width and loop counters' ranges."""
    pc: int
    address: object
    guard: object
    bytes: int
    loops: tuple   # ((i.<header>, trip count), ...) of the loops whose counter it reads
    data: tuple = ()   # loaded values its guard reads


def leaves(*es): return {p.args[0] for e in es for p in bitvec.leaves(e) if p.op == "param"}


def fields(*es):
    """The input bits (`input_bits`) the expressions read."""
    out, seen, stack = set(), set(), list(es)
    while stack:
        if not isinstance(x := stack.pop(), bitvec.Expr) or id(x) in seen: continue
        seen.add(id(x))
        if f := input_bits(x): out.add(f)
        else: stack.extend(x.args)
    return out


def iterated(t, limit=1 << 16):
    """A loop's trip count by running its back-edge condition, when that reads only its counter:
    the first iteration i whose back edge is not taken ends it, after i + 1 iterations."""
    i = f"i.{t.header:#x}"
    if leaves(t.back) != {i}: return None
    back = compiled(t.back)
    return next((n + 1 for n in range(limit) if not back({i: n})), None)


def sites(kernel, accesses):
    """The kernel's global stores and the inputs they read, or Unchecked. The fixed inputs (pointer
    bases, concrete trip counts) come back with them."""
    counts = {t.header: (t.n.terms.get((), 0) if t.n is not None and t.n.is_constant() else t.n is None and iterated(t)) for t in kernel.trips}
    counted = execute.counted(kernel.trips)
    pointers, bases = pointer_arguments(accesses)
    pointers |= {f"n.{h:#x}": n for h, n in counts.items() if n}
    out, read = [], set()
    for a in accesses:
        if a.kind != "store" or a.space != "ram": continue
        address, guard = counted(a.address), counted(a.condition)
        names = leaves(address, guard)
        loops = []
        for h in a.loops:   # only the loops whose counter the store reads: other iterations repeat its stores
            if (i := f"i.{h:#x}") not in names: continue
            if not counts.get(h): raise Unchecked(f"store {a.pc:#x} in a loop of unsolved count")
            loops.append((i, counts[h]))
        data = tuple(sorted(n for n in leaves(guard) if n.startswith("ld@")))
        for n, lo, hi, w in sorted(fields(address, guard)):
            match n:
                case _ if n.startswith("arg") and any(m == n and b <= lo and hi < b + 64 for m, b in bases): continue   # inside a pointer
                case _ if n.startswith("arg"): raise Unchecked(f"store {a.pc:#x} reads {n}" + (f"[{hi}:{lo}]" if (lo, hi) != (0, w - 1) else ""))
                case _ if n in pointers or n.startswith(("tid.", "ctaid.", "i.")) or n in data and n not in leaves(address): continue
                case _: raise Unchecked(f"store {a.pc:#x} reads {n}")
        if len(data) > 2: raise Unchecked(f"store {a.pc:#x}'s guard reads {len(data)} loaded values")
        read |= names - set(data)
        out.append(Site(a.pc, compiled(address), compiled(guard), a.width // 8, tuple(loops), data))
    if not out: raise Unchecked("no global stores")
    return out, read, pointers


def pointer_arguments(accesses):
    """({argK: value}, {(argK, bit)}): the 64-bit pointers some access adds to its address
    (coefficient 1), an argument or a struct argument's field argK[bit+63:bit], each set to its own
    base at its bit, every other bit 0."""
    found = pointer_fields(accesses)
    values = {}
    for k, (n, bit) in enumerate(sorted(found)): values[n] = values.get(n, 0) | (k + 1) << BASE << bit
    return values, found


@dataclass
class Shapes:
    """The block shapes with no race and no hole in the evaluated blocks."""
    valid: dict    # {(x, y, z): bytes the evaluated blocks store}
    read: tuple    # the block axes the stores read
    note: str = ""
    grids: dict = field(default_factory=dict)   # {shape: {grid axis: blocks}} the race/hole check fixes


def writes(sites, pointers, point, iterations):
    """[(address, bytes)] thread `point` ({tid.*, ctaid.*}) stores."""
    out = []
    for s in sites:
        for values in iterations[s.pc]:
            p = pointers | point | dict(values)
            if any(s.guard(p | dict(zip(s.data, d))) for d in product(SAMPLES, repeat=len(s.data))): out.append((s.address(p), s.bytes))
    return out


class Coverage:
    """Stored bytes so far: the owner of each address (a race is a second owner) and each block's
    span of each output."""

    def __init__(self):
        self.owner, self.span = {}, {}

    def add(self, block, thread, stores):
        """False when a store races another thread's."""
        for address, size in stores:
            if address in self.owner:
                if self.owner[address] != (block, thread): return False
                continue   # the same thread storing again (a later iteration)
            self.owner[address] = block, thread
            spans = self.span.setdefault(block, {})
            lo, hi, total = spans.get(address >> BASE, (address, address + size, 0))
            spans[address >> BASE] = min(lo, address), max(hi, address + size), total + size
        return True

    def spans(self, block): return self.span.get(block, {})

    def contiguous(self, blocks):
        """Whether the blocks' stores leave no hole in any output (blocks share no address)."""
        merged = {}
        for b in blocks:
            for output, (lo, hi, total) in self.spans(b).items():
                l, h, t = merged.get(output, (lo, hi, 0))
                merged[output] = min(l, lo), max(h, hi), t + total
        return all(hi - lo == total for lo, hi, total in merged.values())

    def written(self): return sum(t for spans in self.span.values() for _, _, t in spans.values())


def combos(k, cap):
    """Tuples of k positive sizes whose product is at most cap."""
    if k == 0: yield (); return
    for n in range(1, cap + 1):
        for rest in combos(k - 1, cap // n): yield (n, *rest)


def nearest(coverage, origin, neighbours):
    """The neighbour block whose stores start closest after block 0's: the next block in address
    order along the lowest-order grid axis. Holes are judged along that axis; a farther axis's
    neighbour is adjacent only once the whole grid below it is in place."""
    start = lambda b: min((lo for lo, _, _ in coverage.spans(b).values()), default=None)
    found = [(s, i) for i, b in enumerate(neighbours) if (s := start(b)) is not None]
    return min(found)[1] if found else None


def along(gaxes, axis, k): return tuple((f"ctaid.{b}", k * (b == gaxes[axis])) for b in gaxes)


def shapes(sites, read, pointers, cap=LIMIT):
    """{block shape: bytes written} for the shapes up to `cap` threads whose evaluated launch has
    no race and no hole.

    An axis the stores never read is 1: a second thread along it would repeat every write. Along
    the read axes, growing the block only adds threads (a thread's stores do not depend on the
    block shape when the kernel reads no ntid), so the first race ends each sweep. A hole is
    judged over the first k blocks along the nearest grid axis, for the least k <= SPAN that
    closes it: one block's tile may interleave with its neighbours' (a tiled matmul's rows)."""
    taxes = [a for a in AXES if f"tid.{a}" in read]
    gaxes = [a for a in AXES if f"ctaid.{a}" in read]
    origin = along(gaxes, 0, 0)
    neighbours = [along(gaxes, i, 1) for i in range(len(gaxes))]
    iterations = iterated_loops(sites)
    cost = sum(len(v) for v in iterations.values())
    valid, memo, racing, grids = {}, {}, [], {}

    def stores(b, t):
        if (b, t) not in memo:
            if len(memo) * cost > BUDGET: raise Unchecked(f"over {BUDGET} store evaluations")
            memo[b, t] = writes(sites, pointers, dict(b + t), iterations)
        return memo[b, t]
    try:
        for rest in combos(len(taxes[1:]), cap):
            if any(all(x >= y for x, y in zip(rest, r)) for r in racing): continue   # contains a racing shape's threads
            coverage, threads = Coverage(), []
            blocks = [origin, *neighbours]

            def closed(coverage, axis, threads):
                """False unless the first k <= SPAN blocks along axis store with no hole and no
                race; then k when block k would race with them (the grid along axis is then k:
                fewer blocks leave the hole, more race), else True.
                Only one k can close it: with block 0 storing T bytes over a span W and the next
                block starting s later, k blocks are contiguous when k·T = (k - 1)·s + W, k rounded
                up when a guard cuts the last block short. That k is then evaluated. The blocks
                past the neighbour exist only in a grid that large, so a race among them rules out
                this shape alone."""
                run = [origin, neighbours[axis]]
                if coverage.contiguous(run): return True
                first, second = coverage.spans(origin), coverage.spans(neighbours[axis])
                ks = set()
                for output, (lo, hi, t) in first.items():
                    if output not in second: return False
                    stride = second[output][0] - lo
                    if t <= stride: return False
                    ks.add(-(-(hi - lo - stride) // (t - stride)))   # rounded up: the last block may be cut by a guard
                if len(ks) != 1 or not 2 < (k := ks.pop()) <= SPAN: return False
                extended, run = Coverage(), [along(gaxes, axis, j) for j in range(k)]
                if not (all(extended.add(b, t, stores(b, t)) for b in run for t in threads) and extended.contiguous(run)): return False
                after = along(gaxes, axis, k)
                return k if not all(extended.add(after, t, stores(after, t)) for t in threads) else True

            inner = dict(zip(taxes[1:], rest))
            for n in range(1, (cap // prod(rest)) + 1 if taxes else 2):
                # the threads the step to size n adds: tid.<first> = n - 1, every value of the others
                added = [tuple(zip((f"tid.{a}" for a in taxes), (n - 1, *others))) for others in product(*(range(inner[a]) for a in taxes[1:]))]
                threads += added
                if not all(coverage.add(b, t, stores(b, t)) for b in blocks for t in added):
                    if n == 1: racing.append(rest)
                    break
                if (axis := nearest(coverage, origin, neighbours)) is None:
                    if coverage.contiguous([origin]): valid[shape(taxes, n, inner)] = coverage.written()
                elif ok := closed(coverage, axis, threads):
                    valid[shape(taxes, n, inner)] = coverage.written()
                    if ok is not True: grids[shape(taxes, n, inner)] = {gaxes[axis]: ok}
    except Unchecked as e: return Shapes(valid, tuple(taxes), str(e), grids)
    return Shapes(valid, tuple(taxes), grids=grids)


def shape(taxes, n, inner):
    sizes = dict(zip(taxes[:1], (n,))) | inner
    return tuple(sizes.get(a, 1) for a in AXES)


def iterated_loops(sites):
    """{store pc: [((i.<header>, iteration), ...), ...]}: every iteration of the loops it reads."""
    return {s.pc: [tuple(zip((n for n, _ in s.loops), v)) for v in product(*(range(k) for _, k in s.loops))] for s in sites}


def threads(block_shape): return [dict(zip(("tid.x", "tid.y", "tid.z"), t)) for t in product(*(range(n) for n in block_shape))]


def active(sites, pointers, block_shape, point):
    """Whether any thread of the block at `point` ({ctaid.*}) stores."""
    iterations = iterated_loops(sites)
    return any(writes(sites, pointers, point | t, iterations) for t in threads(block_shape))


def period(sites, pointers, block_shape, axis, limit):
    """The least power of two P <= min(limit, SPAN) whose block along `axis` (others at 0) stores
    exactly block 0's addresses, blocks 0..P-1 racing nowhere; else None. A grid past P races
    (block P with block 0), and the host launches the most blocks that do not (most stores):
    an index the stores read only as ctaid % P or (ctaid / a) % b repeats them with that period."""
    iterations, block = iterated_loops(sites), threads(block_shape)
    at = lambda n: {f"ctaid.{a}": n * (a == axis) for a in AXES}
    stores = lambda n, t: writes(sites, pointers, at(n) | t, iterations)
    first = stores(0, block[0])   # a repeat starts with thread 0's own stores: checked before the whole block
    candidates = (1 << b for b in range(1, min(limit, SPAN).bit_length()))
    n = next((n for n in candidates if first and stores(n, block[0]) == first), None)
    if n and {a for t in block for a, _ in stores(n, t)} != {a for t in block for a, _ in stores(0, t)}: return None
    coverage = Coverage()
    return n if n and all(coverage.add(b, i, stores(b, t)) for b in range(n) for i, t in enumerate(block)) else None


def blocks(sites, pointers, block_shape, axis, limit):
    """The number of blocks along `axis` before the first block that stores nothing (others at 0),
    or None if every block up to `limit` stores. Taken as the grid: a host launches no idle block,
    and once a block is idle every later one is (guards bound the index from above)."""
    idle = lambda n: not active(sites, pointers, block_shape, {f"ctaid.{a}": n * (a == axis) for a in AXES})
    hi = 1
    while not idle(hi):
        if hi >= limit: return None
        hi = min(2 * hi, limit)
    lo = hi // 2   # block lo stores (block 0 always does when a store is reachable), block hi does not
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if idle(mid) else (mid, hi)
    return hi
