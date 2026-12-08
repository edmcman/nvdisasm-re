"""Index polynomials as sums of digits: mixed-radix fields of a kernel's coordinates.

A field (S, lo, hi) is ⌊S / lo⌋ mod (hi / lo), hi None for no modulus: `tid.x % 16` is
(tid.x, 1, 16), `(tid.x / 16) % 16` is (tid.x, 16, 256), `tid.x / 256` is (tid.x, 256, None).
S is a coordinate (a launch index or loop counter) or a polynomial of them, canonical after
folding ⌊(a + ⌊b / D⌋) / E⌋ = ⌊(D a + b) / (D E)⌋, so resnet18's `(64*ctaid.x + (tid.x / 16)) % 784`
and `(1024*ctaid.x + tid.x) % 112` are both cuts of g = 1024*ctaid.x + tid.x. A kernel's fields of
one source are refined at all their cuts into digits, non-overlapping fields, and each index
written as Σ stride · digit + constant."""
from dataclasses import dataclass
from functools import reduce
from sass.semantics import bitvec
from sass.symbolic import normal

COORDINATES = ("tid.", "ctaid.", "i.", "laneid")


def is_coordinate(a): return a.op == "param" and a.args[0].startswith(COORDINATES)


@dataclass(frozen=True)
class Field:
    source: normal.Poly
    lo: int
    hi: int | None

    @property
    def key(self): return self.source.key(), self.lo, self.hi


def poly(e):
    """The polynomial a WIDE-bit `Poly.expr` spelled, its coefficients signed."""
    match e.op:
        case "add": return poly(e.args[0]) + poly(e.args[1])
        case "mul": return poly(e.args[0]) * poly(e.args[1])
        case "const": return normal.Poly.constant(bitvec.signed(bitvec.value(e), e.w))
        case "zext": return poly(e.args[0])
        case _: return normal.Poly.atom(e)


def field(a):
    """Atom a as a field, or None when it is not one (a loaded value, a size)."""
    if is_coordinate(a): return Field(normal.Poly.atom(a), 1, None)
    if (f := normal.divisor(a)) is not None: return cut(normal.remainders(f[0]), f[1])
    match a.op:
        case "and" if bitvec.is_const(a.args[1]) and not (m := bitvec.value(a.args[1])) & (m + 1):
            return modulo(poly(a.args[0]), m + 1)
        case "urem" if bitvec.is_const(a.args[1]): return modulo(poly(a.args[0]), bitvec.value(a.args[1]))
        case "shr" if bitvec.is_const(a.args[1]): return cut(poly(a.args[0]), 1 << bitvec.value(a.args[1]))
    return None


def single(p):
    """The field p is, when p is one field atom with coefficient 1."""
    return field(m[0]) if len(p.terms) == 1 and len(m := next(iter(p.terms))) == 1 and p.terms[m] == 1 else None


def cut(s, d):
    """⌊s / d⌋ as a field."""
    if (f := single(s)) is not None:
        if f.hi is None: return Field(f.source, f.lo * d, None)
        if (f.hi // f.lo) % d == 0: return Field(f.source, f.lo * d, f.hi)
        return None
    for m, c in s.terms.items():   # s = a + ⌊b / D⌋: ⌊s / d⌋ = ⌊(D a + b) / (D d)⌋
        if c == 1 and len(m) == 1 and (g := field(m[0])) is not None and g.hi is None and g.lo > 1:
            return cut((s - normal.Poly.atom(m[0])).scale(g.lo) + g.source, g.lo * d)
    return Field(s, d, None) if source(s) else None


def modulo(s, n):
    """s mod n as a field."""
    if (f := single(s)) is not None:
        if f.hi is None or (f.hi // f.lo) % n == 0: return Field(f.source, f.lo, f.lo * n)
        return None
    for m, c in s.terms.items():
        if c == 1 and len(m) == 1 and (g := field(m[0])) is not None and g.hi is None and g.lo > 1:
            inner = cut((s - normal.Poly.atom(m[0])).scale(g.lo) + g.source, g.lo)
            return inner and Field(inner.source, inner.lo, inner.lo * n)
    return Field(s, 1, n) if source(s) else None


def source(s):
    """Whether s can be a source: a polynomial of coordinates with nonnegative integer coefficients."""
    return all(c > 0 and len(m) == 1 and is_coordinate(m[0]) for m, c in s.terms.items() if m) and not s.terms.get((), 0)


@dataclass(frozen=True)
class Terms:
    """An index as Σ stride · digit + constant + rest: strides are polynomials of sizes
    (arguments, launch dimensions), rest what is not linear in digits (loaded values)."""
    digits: tuple             # ((stride, Field), ...), each digit once
    constant: int
    rest: normal.Poly


class Digits:
    """A kernel's digits: each source's fields refined at all their cuts."""

    def __init__(self, polys, guards=(), extra=()):
        """The field atoms of `polys` (indices) and `guards`, and the `extra` fields (sources a guard
        bounds). A guard's cut refines its source only where the cuts still divide one another
        (a bound ⌊g / 512⌋ < 49 must not undo g's cuts at 28 and 784)."""
        self.fields = {f.key: f for p in polys for f in self.found(p)} | {f.key: f for f in extra}
        cuts = {}
        for f in self.fields.values(): cuts.setdefault(f.source.key(), (f.source, {1}))[1].update({f.lo, f.hi} - {None})
        for f in (f for p in guards for f in self.found(p)):
            s, c = cuts.setdefault(f.source.key(), (f.source, {1}))
            if chain(c | {f.lo, f.hi} - {None}): c.update({f.lo, f.hi} - {None})
        self.cuts = {key: sorted(c) + [None] for key, (s, c) in cuts.items() if chain(c)}
        self.sources = sorted((s for s, _ in cuts.values() if len(s.terms) > 1), key=lambda s: -len(s.terms))

    @staticmethod
    def found(p):
        return [f for m in p.terms for a in m if (f := field(a)) is not None]

    def expand(self, f):
        """f as [(multiplier, digit)]: the refined fields between its cuts."""
        cuts = self.cuts.get(f.source.key())
        if cuts is None: return [(1, f)]
        inside = [c for c in cuts if (c is None or c >= f.lo) and (f.hi is None or (c is not None and c <= f.hi))]
        return [(a // f.lo, Field(f.source, a, b)) for a, b in zip(inside, inside[1:])]

    def terms(self, p):
        p, found = self.fused(p)
        digits, rest = {}, normal.Poly({})
        def add(stride, f):
            for k, d in self.expand(f): digits[d.key] = (digits.get(d.key, (normal.Poly({}), d))[0] + stride.scale(k), d)
        for k, f in found: add(normal.Poly.constant(k), f)
        for m, c in p.terms.items():
            if not m: continue
            coords = [(a, f) for a in m if (f := field(a)) is not None]
            if len(coords) != 1 or not all(sized(a) for a in m if a is not coords[0][0]):
                rest += normal.Poly({m: c})
                continue
            (a, f), = coords
            add(normal.Poly({tuple(x for x in m if x is not a): c}), f)
        return Terms(tuple((s, d) for s, d in digits.values() if s.terms), p.terms.get((), 0), rest)

    def fused(self, p):
        """(p less each multiple k s of a fused source s, [(k, s's whole field)])."""
        found = []
        for s in self.sources:
            m0, c0 = next(iter(s.terms.items()))
            if p.terms.get(m0, 0) % c0 or not (k := p.terms.get(m0, 0) // c0): continue
            if all(p.terms.get(m) == k * c for m, c in s.terms.items()):
                p, found = p - s.scale(k), found + [(k, Field(s, 1, None))]
        return p, found


def chain(cuts):
    """Whether the cuts divide one another in order (mixed-radix digits)."""
    c = sorted(cuts)
    return all(b % a == 0 for a, b in zip(c, c[1:]))


def sized(a):
    """Whether atom a is a size: a scalar argument, a launch dimension or a trip count."""
    return a.op == "param" and a.args[0].startswith(("arg", "ntid.", "nctaid.", "n."))
