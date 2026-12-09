"""Digits to dimensions: each pointer argument's accesses as a row-major tensor.

Each access index is Σ stride · digit + constant in elements (`digits`). Unrolled copies of a
loop are one loop (same known trip count and parent), and the offsets of accesses that differ
only in their offset (constants or sizes, less loop starts `n.*`) are a lattice of unroll digits
(matmul's 8 copies of `k`, nvcc's `0, N, 2N, 3N`, conv's 3x7 window), identified across tensors
by loop, extent and rank. A tensor's digits sorted by
stride then group into dimensions:

- overlapping digits (stride_b < stride_a · extent_a: a convolution's `2*x + kx`) always share one;
- contiguous ones (stride_b = stride_a · extent_a, or extent_a unknown) share one when they are
  *linked*: every tensor using either uses both, with the same stride ratio (transpose's
  `tid.x / 256 + 4*ctaid.x`; matmul's B keeps K apart from N because C uses N alone).

A dimension's extent is the next dimension's stride over its own where they divide, else from a
guard on its coordinate, else from its digits' extents (unknown for the grid)."""
from dataclasses import dataclass, field as dataclass_field
from functools import reduce
from math import gcd
from sass.semantics import bitvec
from sass.shapes import digits, index
from sass.symbolic import normal

Poly = normal.Poly


@dataclass(frozen=True)
class Digit:
    key: tuple                # a field key, or ("unroll", loops, extent, rank)
    name: str
    extent: Poly | None


@dataclass
class Dim:
    coordinate: tuple         # ((digit key, multiplier), ...) in this dimension's stride units
    stride: Poly              # elements
    extent: Poly | None
    offset: int = 0           # the accesses' constant offset along it (padding)
    evidence: str = ""


@dataclass
class Tensor:
    arg: int
    element: int              # bytes
    kinds: set = dataclass_field(default_factory=set)
    strides: dict = dataclass_field(default_factory=dict)   # digit key -> stride Poly
    dims: list = dataclass_field(default_factory=list)      # outermost first
    offsets: set = dataclass_field(default_factory=set)       # elements, of each access pattern's lattice base
    extents: dict = dataclass_field(default_factory=dict)   # digit key -> extent bound by this tensor's guards
    bounds: dict = dataclass_field(default_factory=dict)    # digit key -> each access's guard bound (a window's vary: none holds)
    guards: list = dataclass_field(default_factory=list)    # (Terms, strict) of its accesses' comparisons: Terms >= strict
    widths: set = dataclass_field(default_factory=set)
    values: list = dataclass_field(default_factory=list)


def comparisons(c):
    """c's ordering conjuncts as [(R - L, strict)]: L < R is R - L >= 1, L <= R is R - L >= 0."""
    return [(normal.readable(t.args[1]) - normal.readable(t.args[0]), t.op in ("ult", "slt"))
            for t in normal.conjuncts(normal.tidy(c)) if t.op in ("ult", "ule", "slt", "sle")]


def sizes(m): return all(digits.sized(a) for a in m)


def roles(trips):
    """Each loop header's representative: unrolled copies (same parent role and trip count) are one."""
    role, first = {}, {}
    for t in trips:   # outer loops first
        key = role.get(t.parent), t.header if t.n is None else t.n.key()   # unknown counts are not known equal
        role[t.header] = first.setdefault(key, t.header)
    return role


def renamed(p, role):
    """p with each loop counter i.<h> written as its role's counter."""
    names = {f"i.{h:#x}": f"i.{r:#x}" for h, r in role.items() if h != r}
    rename = lambda a: Poly.atom(bitvec.param(names[a.args[0]], a.w)) if a.op == "param" and a.args[0] in names else None
    return p.substitute(rename) if names else p


def lattice(values):
    """([(stride, extent)], {value key: (j_0, j_1, ...)}) with values (Polys of sizes) = base +
    {Σ j_k stride_k : j_k < extent_k}, or None: matmul's B copies `0, N, 2N, ...` are one digit of
    stride N."""
    values = {v.key(): v for v in values}
    base = next((b for b in values.values() if all(c > 0 for v in values.values() for c in (v - b).terms.values())), None)
    if base is None: return None
    rest = {(v - base).key(): v - base for v in values.values()}
    out, points = [], {Poly({}).key(): ((), Poly({}))}
    while len(points) < len(rest):
        s = min((v for k, v in rest.items() if k not in points), key=order)
        e = 1
        while all((p + s.scale(e)).key() in rest for _, p in points.values()): e += 1
        if e == 1: return None   # s does not repeat from every point: not a lattice
        points = {(p + s.scale(j)).key(): (c + (j,), p + s.scale(j)) for c, p in points.values() for j in range(e)}
        out.append((s, e))
    if points.keys() != rest.keys(): return None
    return out, {(base + p).key(): c for c, p in points.values()}


TRANSPARENT = ("ite", "nanresult", "extract", "zext", "sext", "concat")


def pairs(values, loaded):
    """Pairs of loaded values (ids in `loaded`) that one operation combines (an ffma's factors),
    looking through selections, NaN canonicalization and resizing."""
    leaves, out, seen = {}, set(), set()
    def reach(e):
        if not isinstance(e, bitvec.Expr): return frozenset()
        if id(e) not in leaves:
            leaves[id(e)] = frozenset({id(e)}) if id(e) in loaded else frozenset().union(*map(reach, e.args)) if e.op in TRANSPARENT else frozenset()
        return leaves[id(e)]
    stack = [v for v in values if isinstance(v, bitvec.Expr)]
    while stack:
        e = stack.pop()
        if id(e) in seen or not isinstance(e, bitvec.Expr): continue
        seen.add(id(e))
        if e.op not in TRANSPARENT:
            sets = [reach(a) for a in e.args]
            out |= {(a, b) for x, y in zip(sets, sets[1:]) for a in x for b in y if a != b}
        stack += e.args
    return out


def element(widths):
    """Element bytes: the narrowest access (vector accesses are later split by dtype)."""
    return min(widths) // 8


def build(k):
    """{arg: Tensor} for kernel k (an `index.Kernel`)."""
    role = roles(k.trips)
    trips = {f"i.{t.header:#x}": t.n for t in k.trips}
    polys, lanes = digits.laned([((i.arg, i.kind, i.loops), renamed(i.offset, role)) for i in k.indices])
    offsets = list(zip(k.indices, polys))
    trips |= {n: Poly.constant(e) for n, e in lanes.items()}
    conditions = {i: [(renamed(d, role), strict) for d, strict in comparisons(i.condition)] for i in k.indices}
    guarded_indices = [digits.Digit(f.index, 1, None) for c in conditions.values() for d, _ in c if (w := -(d - Poly.constant(d.terms.get((), 0)))).terms
                       and (f := digits.quotient(w, 1)) is not None and len(f.index.terms) > 1]
    split = digits.Digits([p for _, p in offsets], [d for c in conditions.values() for d, _ in c], guarded_indices)
    tensors = {}
    for i, _ in offsets: tensors.setdefault(i.arg, Tensor(i.arg, 0)).widths.add(i.width)
    for t in tensors.values(): t.element = element(t.widths)
    groups = {}
    for i, p in offsets:
        t = tensors[i.arg]
        t.kinds.add(i.kind)
        t.values.append((i.kind, i.value))
        terms = split.terms(p)
        bounds, indices_bound = {}, {}
        for d, strict in conditions[i]:
            g = split.terms(d)
            t.guards.append((g, strict))
            whole = -(d - Poly.constant(d.terms.get((), 0)))   # k - S >= strict: S < k - strict + 1
            f = digits.quotient(whole, 1) if whole.terms else None
            if f is not None and f.hi is None: indices_bound[f.index.key()] = (d.terms.get((), 0) - strict + 1) * f.lo   # ⌊S / lo⌋ < m: S < m lo
            if len(g.digits) == 1 and g.digits[0][0].key() == Poly.constant(-1).key() and all(map(sizes, g.rest.terms)):
                bounds[g.digits[0][1].key] = g.rest + Poly.constant(g.constant - strict + 1)   # k - x >= strict: x < k - strict + 1
        for _, d in terms.digits:
            if d.hi is None and d.index.key() in indices_bound and d.key not in bounds:   # the top digit of a guarded index
                bounds[d.key] = Poly.constant(-(-indices_bound[d.index.key()] // d.lo))
        for _, d in terms.digits: t.bounds.setdefault(d.key, set()).add(None if (b := bounds.get(d.key)) is None else b.key())
        for _, d in terms.digits: t.extents[d.key] = bounds.get(d.key) if len(t.bounds[d.key]) == 1 else None
        started = lambda m: any(a.args[0].startswith("n.") for a in m)   # where an earlier loop left the counter: a start, not a stride
        base = Poly({m: c for m, c in terms.rest.terms.items() if sizes(m) and not started(m)}) + Poly.constant(terms.constant)   # an unrolled copy's offset
        if not all(sizes(m) for m in terms.rest.terms) or any(x.map(lambda c: c % t.element).terms for x in [base] + [s for s, _ in terms.digits]):
            t.kinds.add("irregular")
            continue
        pattern = tuple(sorted(((d.key, str(s.map(lambda c: c // t.element))) for s, d in terms.digits), key=str))
        g = groups.setdefault((i.arg, pattern, tuple(role.get(h, h) for h in i.loops)), [terms, []])
        g[1].append((base.map(lambda c: c // t.element), i.value))
    named, unrolled, of = {}, {}, {}
    for g, (terms, members) in groups.items():
        t = tensors[g[0]]
        for s, d in terms.digits:
            named[d.key] = Digit(d.key, name(d), extent(d, trips, k.threads))
            t.strides[d.key] = s.map(lambda c: c // t.element)
        found = lattice([c for c, _ in members]) or ([], {c.key(): () for c, _ in members})
        unrolled[g] = [(("unroll", g[2], e, rank), s, e) for rank, (s, e) in enumerate(found[0])], found[1]
        of.update({id(v): (g, c.key()) for c, v in members if v is not None})
        t.offsets.add(min(c.terms.get((), 0) for c, _ in members))
    combined = {}
    for x, y in pairs([v for _, ms in groups.values() for _, v in ms], of):
        (ga, ca), (gb, cb) = of[x], of[y]
        if ga != gb:
            combined.setdefault((ga, gb), set()).add((ca, cb))
            combined.setdefault((gb, ga), set()).add((cb, ca))
    for (ga, gb), matched in sorted(combined.items(), key=lambda kv: -len(unrolled[kv[0][0]][0])):
        refined(unrolled, ga, gb, matched)
    for g, (digits_, _) in unrolled.items():
        for key, s, e in digits_:
            named[key] = Digit(key, f"u{key[3]}", Poly.constant(e))
            tensors[g[0]].strides[key] = s
    return tensors, named


def refined(unrolled, ga, gb, matched):
    """Re-express gb's unroll digits in ga's finer ones when the pairs (a's constant, b's) of their
    accesses agree: b's constant = b0 + Σ j_k w_k over a's coordinates j (Conv3d's weights
    9 kz + 3 ky + kx against the input's three window digits)."""
    (da, ca), (db, _) = unrolled[ga], unrolled[gb]
    if len(da) <= len(db): return
    by = {}
    for x, y in matched: by.setdefault(ca[x], set()).add(y)
    if any(len(v) != 1 for v in by.values()): return
    at = {c: next(iter(v)) for c, v in by.items()}
    unit = lambda k: tuple(int(j == k) for j in range(len(da)))
    zero = tuple(0 for _ in da)
    if zero not in at or any(unit(k) not in at for k in range(len(da))): return
    poly = lambda key: Poly(dict(key))
    w = [poly(at[unit(k)]) - poly(at[zero]) for k in range(len(da))]
    if any(poly(y).key() != sum((x.scale(j) for j, x in zip(c, w)), poly(at[zero])).key() for c, y in at.items()): return
    unrolled[gb] = [(key, wk, e) for (key, _, e), wk in zip(da, w) if wk.terms], unrolled[gb][1]


def name(d):
    return str(d.index) if d.lo == 1 and d.hi is None else f"[{d.index}]{d.lo}..{d.hi or ''}"


def extent(d, trips, threads):
    """A digit's extent: its place values, else its index's bound (threads, a trip count, a
    flattened index's terms' bounds), else None."""
    if d.hi is not None: return Poly.constant(d.hi // d.lo)
    tops = [(c, top(m[0], trips)) for m, c in d.index.terms.items()]
    if any(t is None for _, t in tops): return None
    if len(tops) == 1 and tops[0][0] == 1 and not tops[0][1].is_constant(): return tops[0][1] if d.lo == 1 else None
    if not all(t.is_constant() for _, t in tops): return None
    return Poly.constant(-(-(1 + sum(c * (t.terms.get((), 0) - 1) for c, t in tops)) // d.lo))


def top(a, trips):
    """An exclusive bound of atom a, a coordinate or a bounded digit, or None."""
    if (g := digits.digit(a)) is not None and g.hi is not None and not digits.is_coordinate(a): return Poly.constant(g.hi // g.lo)
    if a.op != "param": return None
    match a.args[0]:
        case n if n.startswith("tid."): return None   # the block size, ntid, which the launch bound only caps
        case n if n.startswith(("i.", "lane.")): return trips.get(n)
        case "laneid": return Poly.constant(32)
    return None


def constant(p): return p.terms.get((), 0) if p is not None and p.is_constant() else None


def quotient(b, a):
    """b / a when a is one term dividing each of b's, else None."""
    if len(a.terms) != 1: return None
    (am, ac), = a.terms.items()
    out = {}
    for m, c in b.terms.items():
        rest = list(m)
        for x in am:
            if (j := next((j for j, y in enumerate(rest) if y is x), None)) is None: return None
            del rest[j]
        if c % ac: return None
        out[tuple(rest)] = c // ac
    return Poly(out)


def order(p):
    """Sort key of a stride: constants by value, then symbolic ones by degree, multiples of one
    polynomial by their factor (`arg4` < `4*arg4`)."""
    if p.is_constant(): return (0, constant(p), 0, "", 0)
    g = reduce(gcd, p.terms.values())
    return (1, 0, max(map(len, p.terms)), str(p.map(lambda c: c // g)), g)


def ordered(strides, spans):
    """Strides smallest first; among symbolic ones of equal rank, one continuing the current dim's
    span first (transpose's `ntid.x` after `tid.x`, before the row stride `arg3`)."""
    left = dict(strides)
    while left:
        least = order(min(left.values(), key=order))[:3]
        tied = [k for k, s in left.items() if order(s)[:3] == least]
        reached = {x.key() for x in spans() if x is not None}
        key = next((k for k in tied if left[k].key() in reached), min(tied, key=lambda k: order(left[k])))
        yield key, left.pop(key)


def span(key, s, e):
    """A digit's reach in elements, stride · extent; a whole thread index spans its block size."""
    if e is None and key[0] != "unroll" and key[1:] == (1, None) and len(m := dict(key[0])) == 1:
        (a,), = m
        if a.op == "param" and a.args[0].startswith("tid."): e = Poly.atom(bitvec.param("n" + a.args[0], 32))
    return None if e is None else s * e


def layout(tensors, named):
    """Each tensor's dims, outermost first. Digits that some tensor keeps in different dims are
    never merged by contiguity elsewhere (Conv3d's window splits the input's rows from its
    columns, so the output's do not merge either); repeated until no new pair is split."""
    signature = {}
    for t in tensors.values():
        for key, s in t.strides.items(): signature.setdefault(key, {})[t.arg] = s
    def linked(a, b):
        sa, sb = signature[a], signature[b]
        x, *rest = sa
        return sa.keys() == sb.keys() and all((sa[x] * sb[y]).key() == (sb[x] * sa[y]).key() for y in rest)
    apart = set()
    while True:
        for t in tensors.values(): t.dims = list(reversed(grouped(t, named, lambda a, b: (a, b) not in apart and linked(a, b))))
        split = {(a, b) for t in tensors.values() for d in t.dims for e in t.dims if d is not e
                 for a, _ in d.coordinate for b, _ in e.coordinate}
        if split <= apart: break
        apart |= split
    for t in tensors.values():
        split_offset(t, min(t.offsets) if t.offsets else 0)
        for d in t.dims: guarded(t, d)
    return tensors


def grouped(t, named, joinable):
    """t's digits sorted by stride, grouped into dims, innermost first: a digit whose stride lies
    inside a digit's span or at a digit's stride joins it (a window), one at the end of the span
    joins when `joinable` with one of the dim's digits and no guard bounds the dim's coordinate
    without it (Conv3d's `1 <= tid.x % 16 + kx < 17` closes a column)."""
    ext = lambda key: smallest(t.extents.get(key), named[key].extent)
    bounded = [{x.key for _, x in g.digits} for g, _ in t.guards if g.digits and all(map(sizes, g.rest.terms))]
    closed = lambda keys, key: any(b <= keys and key not in b for b in bounded)
    dims, cur = [], None
    for key, s in ordered(t.strides, lambda: cur["spans"] if cur else []):
        e = ext(key)
        if cur is not None:
            r = quotient(s, cur["stride"])
            spans = cur["spans"]   # each digit's own reach, stride · extent, in elements
            overlap = constant(s) is not None and any(constant(x) is not None and constant(s) < constant(x) for x in spans) \
                or any(d is not None and d.key() == s.key() for d in cur["strides"])   # one stride: one coordinate
            contiguous = any(x is not None and x.key() == s.key() for x in spans) or constant(s) is not None and any(constant(x) is None for x in spans)
            joins = contiguous and any(joinable(key, k2) for k2, _ in cur["coordinate"]) and not closed({k for k, _ in cur["coordinate"]}, key)
            if r is not None and (overlap or joins):
                cur["coordinate"].append((key, r))
                cur["reach"] = None if cur["reach"] is None or e is None else cur["reach"] + r * (e - Poly.constant(1))
                spans.append(span(key, s, e))
                cur["strides"].append(s)
                continue
            dims.append(close(cur, s))
        cur = dict(coordinate=[(key, Poly.constant(1))], stride=s, reach=e, spans=[span(key, s, e)], strides=[s])
    if cur is not None: dims.append(close(cur, None))
    return dims


def smallest(a, b):
    if a is None: return b
    if b is None: return a
    if a.is_constant() and b.is_constant(): return a if constant(a) <= constant(b) else b
    return a


def close(cur, following):
    """cur as a Dim, its extent the next stride over its own where that divides."""
    coordinate = tuple((k, r) for k, r in cur["coordinate"])
    if following is not None and (q := quotient(following, cur["stride"])) is not None:
        return Dim(coordinate, cur["stride"], q, evidence="stride")
    return Dim(coordinate, cur["stride"], cur["reach"], evidence="digits" if cur["reach"] is not None else "")


def split_offset(t, offset):
    """The constant offset spread over the dims, outermost first, each part rounded to nearest."""
    for d in t.dims:
        if (s := constant(d.stride)) is None or s == 0: continue
        d.offset = round(offset / s)
        offset -= d.offset * s
    if t.dims: t.dims[-1].offset += offset


def guarded(t, d):
    """Tighten d's extent by a guard on its coordinate: lo <= C + offset, C + offset < hi."""
    mult = dict(d.coordinate)
    for g, strict in t.guards:
        if not g.digits or {x.key for _, x in g.digits} != mult.keys() or not all(map(sizes, g.rest.terms)): continue
        c = quotient(g.digits[0][0], mult[g.digits[0][1].key])
        if c is None or constant(c) is None or not all((q := quotient(s, mult[x.key])) is not None and q.key() == c.key() for s, x in g.digits): continue
        c = constant(c)
        if c < 0 and not g.rest.terms:   # k - |c| C >= strict: C <= (k - strict) / |c|
            hi = (g.constant - strict) // -c + d.offset + 1
            if d.evidence != "stride": d.extent, d.evidence = Poly.constant(hi), "guard"
        elif c < 0 and -c == 1:
            if d.evidence != "stride": d.extent, d.evidence = g.rest + Poly.constant(g.constant - strict + d.offset + 1), "guard"
