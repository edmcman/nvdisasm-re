"""Access indices as sums of digits: each coordinate written in a mixed radix, one digit per
tensor dimension, as `numpy.unravel_index` splits a flat index.

A digit (S, lo, hi) is ⌊S / lo⌋ mod (hi / lo), hi None for no modulus: lo and hi are place
values, hi / lo the dimension size. `tid.x % 16` is (tid.x, 1, 16), `(tid.x / 16) % 16` is
(tid.x, 16, 256), `tid.x / 256` is (tid.x, 256, None). The index S is a coordinate (a launch index
or loop counter) or a polynomial of them, canonical after folding
⌊(a + ⌊b / D⌋) / E⌋ = ⌊(D a + b) / (D E)⌋, so resnet18's `(64*ctaid.x + (tid.x / 16)) % 784` and
`(1024*ctaid.x + tid.x) % 112` are both digits of g = 1024*ctaid.x + tid.x. A kernel's digits of
one index are refined at all their place values into non-overlapping digits, and each access index
written as Σ stride · digit + constant."""
from dataclasses import dataclass
from functools import reduce
from sass.semantics import bitvec
from sass.symbolic import normal

COORDINATES = ("tid.", "ctaid.", "i.", "laneid", "lane.")


def is_coordinate(a): return a.op == "param" and a.args[0].startswith(COORDINATES)


@dataclass(frozen=True)
class Digit:
    index: normal.Poly
    lo: int
    hi: int | None

    @property
    def key(self): return self.index.key(), self.lo, self.hi


def poly(e):
    """The polynomial a WIDE-bit `Poly.expr` spelled, its coefficients signed."""
    match e.op:
        case "add": return poly(e.args[0]) + poly(e.args[1])
        case "mul": return poly(e.args[0]) * poly(e.args[1])
        case "const": return normal.Poly.constant(bitvec.signed(bitvec.value(e), e.w))
        case "zext": return poly(e.args[0])
        case _: return normal.Poly.atom(e)


def digit(a):
    """Atom a as a digit, or None when it is not one (a loaded value, a size)."""
    if is_coordinate(a): return Digit(normal.Poly.atom(a), 1, None)
    if (f := normal.divisor(a)) is not None: return quotient(canonical(f[0]), f[1])
    match a.op:
        case "and" if bitvec.is_const(a.args[1]) and not (m := bitvec.value(a.args[1])) & (m + 1):
            return remainder(poly(a.args[0]), m + 1)
        case "urem" if bitvec.is_const(a.args[1]): return remainder(canonical(poly(a.args[0])), bitvec.value(a.args[1]))
        case "shr" if bitvec.is_const(a.args[1]): return quotient(poly(a.args[0]), 1 << bitvec.value(a.args[1]))
    return None


def canonical(q):
    """A dividend with its remainders and masks as the readable form writes them (`tid.x % 4`)."""
    return normal.sugared(normal.remainders(q))


def single(p):
    """The digit p is, when p is one digit atom with coefficient 1."""
    return digit(m[0]) if len(p.terms) == 1 and len(m := next(iter(p.terms))) == 1 and p.terms[m] == 1 else None


def quotient(s, d):
    """⌊s / d⌋ as a digit."""
    if (f := single(s)) is not None:
        if f.hi is None: return Digit(f.index, f.lo * d, None)
        if (f.hi // f.lo) % d == 0: return Digit(f.index, f.lo * d, f.hi)
        return None
    for m, c in s.terms.items():   # s = a + ⌊b / D⌋: ⌊s / d⌋ = ⌊(D a + b) / (D d)⌋
        if c == 1 and len(m) == 1 and (g := digit(m[0])) is not None and g.hi is None and g.lo > 1:
            return quotient((s - normal.Poly.atom(m[0])).scale(g.lo) + g.index, g.lo * d)
    return Digit(s, d, None) if is_index(s, d) else None


def remainder(s, n):
    """s mod n as a digit."""
    if (f := single(s)) is not None:
        if f.hi is None or (f.hi // f.lo) % n == 0: return Digit(f.index, f.lo, f.lo * n)
        return None
    for m, c in s.terms.items():
        if c == 1 and len(m) == 1 and (g := digit(m[0])) is not None and g.hi is None and g.lo > 1:
            inner = quotient((s - normal.Poly.atom(m[0])).scale(g.lo) + g.index, g.lo)
            return inner and Digit(inner.index, inner.lo, inner.lo * n)
    return Digit(s, 1, n) if is_index(s, n) else None


def flattened(p):
    """p with each division's and remainder's index at the mixed-radix coefficients the kernel
    computed, which `normal.division`'s reduced dividends hide: resnet18's
    4 ctaid.x + 4 ⌊(24 ctaid.x + tid.x) / 1000⌋ is 4 ⌊(1024 ctaid.x + tid.x) / 1000⌋, tid.x < 1024.
    k ⌊S / D⌋ = k ⌊(S + D Δ) / D⌋ - k Δ, and S % D = (S + D Δ) % D."""
    out = p
    for m, k in p.terms.items():
        if len(m) != 1: continue
        a = m[0]
        if (f := normal.division_of(a)) is not None:
            s, d = f
            if (t := place_values(s, d)) is not None:
                out += (normal.quotient(t, d) - normal.Poly.atom(a) - (t - s).map(lambda c: c // d)).scale(k)
        elif a.op == "urem" and bitvec.is_const(a.args[1]):
            d = bitvec.value(a.args[1])
            if (t := place_values(s := poly(a.args[0]), d)) is not None:
                out += (normal.Poly.atom(bitvec.op("urem", t.expr(normal.WIDE), a.args[1])) - normal.Poly.atom(a)).scale(k)
    return out


def place_values(s, d):
    """s with its terms, from the lowest coefficient up, at their mixed-radix coefficients R (each
    the one below times its range) where R ≡ the coefficient (mod d), until one is not; None
    when nothing changes."""
    if any(len(m) != 1 for m in s.terms if m): return None
    out, r = dict(s.terms), None
    for m, c in sorted(((m, c) for m, c in s.terms.items() if m), key=lambda t: t[1]):
        if r is not None and r != c:
            if r < c or (r - c) % d: break
            out[m] = r
        r = out[m] * (normal.atom_bounds(m[0])[1] + 1)
    return normal.Poly(out) if out != s.terms else None


def is_index(s, d):
    """Whether s can be an index split by d: coordinates and bounded digits with positive
    coefficients, a digit only where d does not divide its coefficient. Conv1d's input splits
    16 i + 4 (tid.x % 4) + u by 3, a new index; ⌊(tid.x + 1024 (ctaid.x % 4)) / 256⌋ is already
    ⌊tid.x / 256⌋ + 4 (ctaid.x % 4), digits of tid.x and ctaid.x."""
    return all(c > 0 and len(m) == 1 and (is_coordinate(m[0]) or (c % d and bounded(m[0]))) for m, c in s.terms.items() if m) and not s.terms.get((), 0)


def bounded(a): return (d := digit(a)) is not None and d.hi is not None


def dividend(a):
    """The dividend of atom a when it is a floor, a division or a remainder by a constant."""
    if normal.divisor(a) is not None or (a.op == "urem" and bitvec.is_const(a.args[1])): return normal.polynomial(a.args[0])
    return None


def redivided(p, f):
    """p with each division's and remainder's dividend q written f(a, q)."""
    return p.substitute(lambda a: None if (q := dividend(a)) is None else
                        normal.Poly.atom(bitvec.op(a.op, f(a, q).expr(a.args[0].w), a.args[1])))


def stripped(a, q): return q - normal.Poly.constant(q.terms.get((), 0))


def laned(keyed):
    """Polys of one key that differ only in their dividends' constants, all shifted by one c, and
    by a·c in their own constant, as one poly over a lane coordinate u < n: an unrolled copy's
    offset inside a division. Conv1d's input loads ⌊(16 i + 4 (tid.x % 4) + c) / 3⌋ for c < 4 are
    ⌊(16 i + 4 (tid.x % 4) + u) / 3⌋. Returns the polys in order and {lane name: n}."""
    groups, out, lanes = {}, [p for _, p in keyed], {}
    for j, (key, p) in enumerate(keyed):
        groups.setdefault((key, stripped(None, redivided(p, stripped)).key()), []).append(j)
    for members in groups.values():
        if len(members) < 2: continue
        polys = [keyed[j][1] for j in members]
        consts = [{stripped(None, q).key(): q.terms.get((), 0) for a in p.atoms() if (q := dividend(a)) is not None} for p in polys]
        varying = {k for k in consts[0] if len({c[k] for c in consts}) > 1}
        if not varying or any(len(c) != len(consts[0]) or c.keys() != consts[0].keys() for c in consts): continue
        k0 = next(iter(varying))
        low = min(c[k0] for c in consts)
        shift = [c[k0] - low for c in consts]
        ref = shift.index(0)
        if sorted(shift) != list(range(len(polys))) or any(c[k] - consts[ref][k] != sh for c, sh in zip(consts, shift) for k in varying): continue
        base = [p.terms.get((), 0) - polys[ref].terms.get((), 0) for p in polys]
        step = base[shift.index(1)]
        if any(b != step * sh for b, sh in zip(base, shift)): continue
        name = f"lane.{len(lanes)}"
        u = normal.Poly.atom(bitvec.param(name, (len(polys) - 1).bit_length()))   # narrow, as `inputs` makes tid.x, so bounds see u < 2^w
        laned_poly = redivided(polys[ref], lambda a, q: q + u if stripped(a, q).key() in varying else q) + u.scale(step)
        for j in members: out[j] = laned_poly
        lanes[name] = len(polys)
    return out, lanes


@dataclass(frozen=True)
class Terms:
    """An index as Σ stride · digit + constant + rest: strides are polynomials of sizes
    (arguments, launch dimensions), rest what is not linear in digits (loaded values)."""
    digits: tuple             # ((stride, Digit), ...), each digit once
    constant: int
    rest: normal.Poly


class Digits:
    """A kernel's digits: each index's digits refined at all their place values."""

    def __init__(self, polys, guards=(), extra=()):
        """The digit atoms of `polys` (access indices) and `guards`, and the `extra` digits (indices a guard
        bounds). A guard's cut refines its source only where the places still divide one another
        (a bound ⌊g / 512⌋ < 49 must not undo g's place values at 28 and 784)."""
        polys, guards = [flattened(p) for p in polys], [flattened(p) for p in guards]
        self.seen = {f.key: f for p in polys for f in self.found(p)} | {f.key: f for f in extra}
        places = {}
        for f in self.seen.values(): places.setdefault(f.index.key(), (f.index, {1}))[1].update({f.lo, f.hi} - {None})
        for f in (f for p in guards for f in self.found(p)):
            s, c = places.setdefault(f.index.key(), (f.index, {1}))
            if nested(c | {f.lo, f.hi} - {None}): c.update({f.lo, f.hi} - {None})
        self.places = {key: sorted(c) + [None] for key, (s, c) in places.items() if nested(c)}
        self.indices = sorted((s for s, _ in places.values() if len(s.terms) > 1), key=lambda s: -len(s.terms))

    @staticmethod
    def found(p):
        return [f for m in p.terms for a in m if (f := digit(a)) is not None]

    def expand(self, f):
        """f as [(multiplier, digit)]: the refined digits between its place values."""
        places = self.places.get(f.index.key())
        if places is None: return [(1, f)]
        inside = [c for c in places if (c is None or c >= f.lo) and (f.hi is None or (c is not None and c <= f.hi))]
        return [(a // f.lo, Digit(f.index, a, b)) for a, b in zip(inside, inside[1:])]

    def terms(self, p):
        p, found = self.fused(flattened(p))
        digits, rest = {}, normal.Poly({})
        def add(stride, f):
            for k, d in self.expand(f): digits[d.key] = (digits.get(d.key, (normal.Poly({}), d))[0] + stride.scale(k), d)
        for k, f in found: add(normal.Poly.constant(k), f)
        for m, c in p.terms.items():
            if not m: continue
            coords = [(a, f) for a in m if (f := digit(a)) is not None]
            if len(coords) != 1 or not all(sized(a) for a in m if a is not coords[0][0]):
                rest += normal.Poly({m: c})
                continue
            (a, f), = coords
            add(normal.Poly({tuple(x for x in m if x is not a): c}), f)
        return Terms(tuple((s, d) for s, d in digits.values() if s.terms), p.terms.get((), 0), rest)

    def fused(self, p):
        """(p less each multiple k s of an index s of several terms, [(k, s's whole digit)])."""
        found = []
        for s in self.indices:
            m0, c0 = next(iter(s.terms.items()))
            if p.terms.get(m0, 0) % c0 or not (k := p.terms.get(m0, 0) // c0): continue
            if all(p.terms.get(m) == k * c for m, c in s.terms.items()):
                p, found = p - s.scale(k), found + [(k, Digit(s, 1, None))]
        return p, found


def nested(places):
    """Whether the place values divide one another in order (mixed-radix digits)."""
    c = sorted(places)
    return all(b % a == 0 for a, b in zip(c, c[1:]))


def sized(a):
    """Whether atom a is a size: a scalar argument, a launch dimension or a trip count."""
    return a.op == "param" and a.args[0].startswith(("arg", "ntid.", "nctaid.", "n."))
