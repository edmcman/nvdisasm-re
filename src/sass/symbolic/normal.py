"""Integer normal forms of bitvec expressions.

`value(e)` is e's unsigned value as a polynomial with integer coefficients over atoms, built from
integer identities only. A w-bit add, sub, mul or shift left is its operands' polynomial P minus
2^w ⌊P / 2^w⌋, its truncation spelled out. Concat, extract, right shifts, masks, extensions and carry
predicates are sums of floors ⌊P / 2^k⌋. Anything else is an opaque atom. A floor's polynomial is
kept canonical (`floor`), so values equal by these identities share atoms and cancel.

`exact(e)` is that polynomial modulo 2^e.w. `readable(e)` makes the assumptions a reader makes:
no w-bit operation overflows its signed range, and no value's sign bit is set. Each truncation's
floor is then the one that turns its operands' sum into their signed sum, each sign bit 0: an
equation per operation of the expression, solved by substitution (`Reading`). It writes
a + d ⌊a / 2^k⌋ back as masks (`sugared`).
"""
import operator
import re
from hashlib import blake2b
from functools import cache, reduce
from fractions import Fraction
from math import ceil, gcd
from itertools import product
from sass.semantics import bitvec

WIDE = 128   # floor atoms are built at this width: exact modulo 2^w for w + k <= WIDE
WORDS = (8, 16, 32, 64)   # machine value widths; an input of another width is a range (`inputs`: tid.x is 10 bits)


class Poly:
    """Sum of integer coefficient * monomial; a monomial is a sorted tuple of atom expressions."""
    __slots__ = ("terms",)

    def __init__(self, terms): self.terms = {m: c for m, c in terms.items() if c}

    @classmethod
    def constant(cls, c): return cls({(): c})

    @classmethod
    def atom(cls, e): return cls({(e,): 1})

    def __add__(self, o):
        terms = dict(self.terms)
        for m, c in o.terms.items(): terms[m] = terms.get(m, 0) + c
        return Poly(terms)

    def scale(self, k): return Poly({m: c * k for m, c in self.terms.items()})

    def __neg__(self): return self.scale(-1)

    def __sub__(self, o): return self + -o

    def __mul__(self, o):
        terms = {}
        for (m, c), (n, d) in product(self.terms.items(), o.terms.items()):
            k = tuple(sorted(m + n, key=order_key))
            terms[k] = terms.get(k, 0) + c * d
        return Poly(terms)

    def map(self, f): return Poly({m: f(c) for m, c in self.terms.items()})

    def modulo(self, w): return self.map(lambda c: c % (1 << w))

    def signed(self, w): return self.map(lambda c: bitvec.signed(c % (1 << w), w)) if w > 1 else self

    def substitute(self, f):
        """The polynomial with atoms a replaced by f(a) where that is not None."""
        out = {}
        for m, c in self.terms.items():
            found = [f(a) for a in m]
            if all(r is None for r in found):
                out[m] = out.get(m, 0) + c
                continue
            if len(m) == 1:   # scaling, not a product: a product orders atoms by their text, which may need this very substitution
                for n, d in found[0].terms.items(): out[n] = out.get(n, 0) + c * d
                continue
            for n, d in reduce(lambda p, ar: p * (Poly.atom(ar[0]) if ar[1] is None else ar[1]), zip(m, found), Poly.constant(c)).terms.items():
                out[n] = out.get(n, 0) + d
        return Poly(out)

    def key(self): return frozenset(self.terms.items())

    def atoms(self): return {a for m in self.terms for a in m}

    def is_constant(self): return set(self.terms) <= {()}

    def twos(self):
        """The largest k with 2^k dividing every coefficient (None for 0)."""
        return min((twos(c) for c in self.terms.values()), default=None)

    def expr(self, w):
        """The polynomial as a w-bit bitvec expression, exact modulo 2^w."""
        term = lambda m, c: reduce(lambda x, a: x * bitvec.resize(a, w), m, bitvec.const(c % (1 << w), w))
        order = sorted(self.terms.items(), key=lambda t: [order_key(a) for a in t[0]])
        return reduce(lambda x, y: x + y, (term(m, c) for m, c in order), bitvec.const(0, w))

    def __str__(self): return PLAIN.poly(self)


ZERO = Poly({})


SYMBOL = bitvec.INFIX | {"xor": "⊕"}   # ^ is a power in the readable form (number)


def number(v, factor=False):
    """v as printed: powers of two from 2^16 as 2^n, and one less than them as 2^n - 1
    (parenthesized as a factor)."""
    if v >= 1 << 16 and not v & (v - 1): return f"2^{v.bit_length() - 1}"
    if v >= (1 << 16) - 1 and not v & (v + 1): return f"(2^{v.bit_length()} - 1)" if factor else f"2^{v.bit_length()} - 1"
    return str(v)


def inverted(e):
    """y when e is ~y, written not(y) or y ⊕ (2^w - 1)."""
    if e.op == "not": return e.args[0]
    if e.op == "xor" and bitvec.is_const(e.args[1], -1): return e.args[0]
    if e.op == "xor" and bitvec.is_const(e.args[0], -1): return e.args[1]
    return None


def complemented(e):
    """(y, m) when e is y ⊕ m with m = 2^n - 1 and y < 2^n, which is m - y: ~y of y's low n bits
    (a zero-extended NOT, x ⊕ 0xffffffff at 64 bits)."""
    if (y := inverted(e)) is not None: return y, bitvec.mask(e.w)
    if e.op != "xor" or not (c := [x for x in e.args if bitvec.is_const(x)]): return None
    m, y = bitvec.value(c[0]), next(x for x in e.args if x is not c[0])
    return (y, m) if not m & (m + 1) and span(y)[1] <= m else None


def twos(c): return (c & -c).bit_length() - 1


def atom_key(e):
    """Atoms' display order: inputs first, then by text."""
    return (e.op != "param", PLAIN.text(e))


def order_key(e):
    """Atoms' internal order, for canonical monomials and expressions: inputs first, then by a
    hash of the expression's structure, which needs no text (a floor's spells its whole dividend)."""
    return (e.op != "param", e.args[0] if e.op == "param" else structure(e))


@cache
def structure(e):
    h = blake2b(f"{e.op}|{e.w}".encode(), digest_size=16)
    for a in e.args: h.update(structure(a) if isinstance(a, bitvec.Expr) else repr(a).encode())
    return h.digest()


@cache
def exact(e):
    """e as a polynomial modulo 2^e.w."""
    return value(lowered(e)).modulo(e.w)


@cache
def readable(e):
    """e as an integer polynomial under the reader's assumptions (module docstring)."""
    low = bitvec.lowered(e, SHOWN, preserve=kept())
    return sugared(Reading(low).read(value(low)).signed(e.w))


LOWERED = {}


def lowered(e): return bitvec.lowered(e, LOWERED)   # one memo: loop resolution lowers overlapping expressions


SHOWN, KEPT = {}, [None, frozenset()]


def kept():
    """The float conversions readable keeps as calls: their integer expansions (cvt.rn.f32.u32's
    leading-zero count, rounding and exponent bias) are unreadable and repeat at every use."""
    if KEPT[0] != len(bitvec.DEFINED):
        KEPT[:] = len(bitvec.DEFINED), frozenset(n for n in bitvec.DEFINED if n.startswith("cvt.") and re.search(r"\.b?f\d+\b", n))
    return KEPT[1]


MEMO = {}
# Ranges: `ranges`, (atom, (lo, hi)) pairs, are what a `Reading`'s assumed floors give atoms
# (⌊a / 2^k⌋ = t puts a in [t 2^k, (t+1) 2^k)); bounds and the floors built from them use them.
# The exact form has none.


@cache
def polynomial(x):
    """The polynomial whose WIDE-bit expression x is (`Poly.expr`, after bitvec's rewrites)."""
    match x.op, x.args:
        case "add", (y, z): return polynomial(y) + polynomial(z)
        case "mul", (y, z): return polynomial(y) * polynomial(z)
        case "neg", (y,): return -polynomial(y)
        case "const", (c,): return Poly.constant(bitvec.signed(c, x.w))
        case "zext", (y,): return Poly.atom(y)
        case _: return Poly.atom(x)


def floor_of(a):
    """(P, k) when atom a is the floor ⌊P / 2^k⌋, the WIDE-bit expression P >> k, else None."""
    if a.op == "sar" and a.w == WIDE and bitvec.is_const(a.args[1]): return polynomial(a.args[0]), bitvec.value(a.args[1])
    return None


def division_of(a):
    """(Q, d) when atom a is the division ⌊Q / d⌋, d not a power of two, the WIDE-bit `udiv`, else None."""
    if a.op == "udiv" and a.w == WIDE and bitvec.is_const(a.args[1]): return polynomial(a.args[0]), bitvec.value(a.args[1])
    return None


def divisor(a):
    """(P, D) when atom a is ⌊P / D⌋, a floor (D = 2^k) or a division, else None."""
    if (f := floor_of(a)) is not None: return f[0], 1 << f[1]
    return division_of(a)


def floor(p, k, hint=None, ranges=(), count=False):
    """⌊p / 2^k⌋ as a polynomial (hint: bounds on p known from its expression, `span`)."""
    return sum(whole_multiples(p, k, hint, ranges=ranges, count=count), ZERO)


def whole_multiples(p, k, hint=None, ranges=(), count=False):
    """(q, r) with ⌊p / 2^k⌋ = q + r: q the terms whose coefficients are multiples of 2^k, divided,
    and r the floor of the others as written: 0, a constant, or one floor atom. No remainder is
    chosen for the others (17 is not rewritten 32 - 15): a step that needs one picks it. A
    `count` (an overflow count, a carry) is never a division by a constant, so none is sought."""
    if k == 0: return p, ZERO
    lo, hi = bounds(p, ranges=ranges)
    if hint: lo, hi = max(lo, hint[0]), min(hi, hint[1])
    if lo >> k == hi >> k: return Poly.constant(lo >> k), ZERO
    whole = Poly({m: c for m, c in p.terms.items() if not c % (1 << k)})
    return whole.map(lambda c: c >> k), rest(p - whole, k, ranges=ranges, count=count)


def rest(r, k, ranges=(), count=False):
    """⌊r / 2^k⌋, no coefficient of r a multiple of 2^k."""
    if not r.terms: return ZERO
    key = r.key(), k, ranges, count
    if key in MEMO: return MEMO[key]
    lo, hi = bounds(r, ranges=ranges)
    out = None
    if lo >> k == hi >> k: out = Poly.constant(lo >> k)
    else:
        for j in sorted({twos(c) for c in r.terms.values()} - {0}, reverse=True):   # r = 2^j a + b, 0 <= b < 2^j
            b = Poly({m: c for m, c in r.terms.items() if c % (1 << j)})
            blo, bhi = bounds(b, ranges=ranges)
            if 0 <= blo and bhi < 1 << j:
                out = floor(Poly({m: c >> j for m, c in r.terms.items() if not c % (1 << j)}), k - j, ranges=ranges, count=count)
                break
        else:
            (m, c), = r.terms.items() if len(r.terms) == 1 else ((((), 0),))
            if c == 1 and len(m) == 1 and floor_of(m[0]) is not None:   # ⌊⌊a / 2^j⌋ / 2^k⌋ = ⌊a / 2^(j+k)⌋
                a, j = floor_of(m[0])
                out = floor(a, j + k, ranges=ranges, count=count)
            elif c == 1 and len(m) == 1 and division_of(m[0]) is not None:
                q, d = division_of(m[0])
                out = division(q, d << k, ranges=ranges)
            elif not count and (q := divided(r, k, ranges=ranges)) is not None: out = q
            elif not count and (f := divided_folded(r, k, ranges=ranges)) is not None: out = division(f[0], f[1] << k, ranges=ranges)
            elif not count and (q := divided(r, k, reciprocal, ranges=ranges)) is not None: out = q   # last: its roundings may hold only on r's ranges
            else:
                atom = bitvec.op("sar", r.expr(WIDE), bitvec.const(k, WIDE))   # r may be negative
                out = Poly.atom(atom)
    MEMO[key] = out
    return out


def folded(r):
    """(2^j a + P, j) when r = a + ⌊P / 2^j⌋, one floor atom with coefficient 1: then
    ⌊r / 2^k⌋ = ⌊(2^j a + P) / 2^(j+k)⌋, the form a division's multiply-high and shift take."""
    for m, c in r.terms.items():
        if c == 1 and len(m) == 1 and floor_of(m[0]) is not None:
            p, j = floor_of(m[0])
            return (r - Poly.atom(m[0])).scale(1 << j) + p, j
    return None


def divided_folded(r, k, ranges=()):
    """(D a + P, D) when ⌊r / 2^k⌋ = ⌊(D a + P) / (D 2^k)⌋, r = a + ⌊P / D⌋ with one division atom
    of coefficient 1 and D a + P >= 0, as `folded` is for a floor (Conv-BN-ReLU's
    ⌊(i + ⌊(5 i + 8 tid.x + …) / 9⌋) / 2⌋)."""
    for m, c in r.terms.items():
        if c == 1 and len(m) == 1 and division_of(m[0]) is not None:
            p, d = division_of(m[0])
            if linear(q := (r - Poly.atom(m[0])).scale(d) + p, ranges=ranges)[0] >= 0: return q, d
    return None


def magic(r, k, ranges=()):
    """⌊(M·Q + c) / 2^k + A⌋ = ⌊Q / d⌋ + A, d = ⌈2^k / M⌉, when that is exact over Q's range [0, X]:
    with e = M·d - 2^k, (M·q + c) / 2^k = q / d + (e·q / d + c) / 2^k, which stays below the next
    multiple of 1/d while e·X + c·d < 2^k (Granlund and Montgomery's condition). The compiler's
    division by a constant d, x·M >> k. r's coefficients need only be M·Q's modulo 2^k, the
    integer polynomial A taking the rest: whole multiples pulled out of a floor or a 32-bit product keep them only
    modulo a power of two. M is their gcd, one of them or the
    constant, or the odd part of one, and the constant is tried as part of M·Q too: ConvTranspose2d's
    ⌊M (16 i + … - 9 v + 1) / 2^33⌋ is ⌊Q / 3⌋ only with the 1 in Q, Q - 1 reaching -1."""
    c = r.terms.get((), 0)
    body = r - Poly.constant(c)
    if not body.terms or not 0 <= c < 1 << k: return None
    guesses = [reduce(gcd, body.terms.values())] + sorted(set(body.terms.values())) + [c] * bool(c)
    for m in unique(guesses + [m >> twos(m) for m in guesses if m]):
        for b, c0 in ((body, c), (r, 0)):   # the constant a rounding offset, or a multiple of M in Q
            if (found := multiplier(b, c0, m, k, ranges=ranges)) is not None: return found
    return None


def multiplier(body, c, m, k, ranges=()):
    """magic with multiplier m: ⌊Q / d⌋ + A, or None."""
    s = twos(m)
    m, k2 = m >> s, k - s
    if m < 3 or any(v % (1 << s) for v in body.terms.values()) or k2 <= 0 or c % (1 << s): return None
    inverse, full = pow(m, -1, 1 << k2), 1 << k2
    q = body.map(lambda v: bitvec.signed(((v >> s) * inverse) % full, k2))
    a = (body.map(lambda v: v >> s) - q.scale(m)).map(lambda v: v >> k2)
    lo, x = bounds(q, ranges=ranges)
    d = -(-full // m)
    e = m * d - full
    if lo < 0 or e < 0 or e * x + (c >> s) * d >= full: return None
    return division(q, d, ranges=ranges) + a


def divided(r, k, rule=None, ranges=()):
    """⌊r / 2^k⌋ as a division by a constant the compiler wrote as a multiply-high, else None:
    `rule` (`magic`) on r and on r with a floor folded in (`folded`)."""
    forms = [(r, k)] + ([(f[0], k + f[1])] if (f := folded(r)) is not None else [])
    return next((q for x, j in forms if (q := (rule or magic)(x, j, ranges=ranges)) is not None), None)


def memo(f):
    """f of a polynomial and more arguments, memoized in MEMO under the polynomial's key and the ranges."""
    def g(p, *args, ranges=()):
        key = f.__name__, p.key(), args, ranges
        if key not in MEMO: MEMO[key] = f(p, *args, ranges=ranges)
        return MEMO[key]
    return g


@memo
def reciprocal(r, k, ranges=()):
    """⌊r / 2^k⌋ = ⌊Q / d⌋ + A when r's coefficients are Q's, each multiplied by 2^k / d and
    rounded on its own: the compiler's multiply-high of a sum whose terms it scaled separately,
    which `magic`'s one multiplier misses. sm_90_opt's convolutions have
    ⌊(1193046472 i + 1908874354 tid.x + 954437176 ⌊tid.x / 4⌋ + 954437177) / 2^31⌋
    = ⌊(5 i + 8 tid.x + 4 ⌊tid.x / 4⌋ + 4) / 9⌋. A takes the multiples of 2^k, a coefficient
    c >= 2^(k-1) reading c - 2^k inside when the plain coefficients fail (a remainder's
    x - d·⌊x / d⌋). Exact when E = d·r - 2^k·Q has 0 <= E < 2^k (`linear`): then r / 2^k lies in
    [Q / d, (Q + 1) / d). Coefficients are tried as written, then modulo 2^k, then signed. d is tried at 2^k·j / c for r's large coefficients c and j <= 16,
    smallest first; a power of two that passes is a plain floor, left to `whole_multiples`."""
    full = 1 << k
    for body in unique([r, r.map(lambda c: c % full), r.map(lambda c: bitvec.signed(c % full, k))]):   # as written first, as `magic` keeps them
        a, c0 = (r - body).map(lambda c: c >> k), body.terms.get((), 0)
        body -= Poly.constant(c0)
        large = [abs(c) for c in body.terms.values() if abs(c) >> (k // 2)]
        sizes = {m: max(map(abs, reduce(lambda x, a: product_bounds(x, atom_bounds(a, ranges=ranges)), m, (1, 1)))) for m in body.terms}
        for d in sorted({(full * j + c // 2) // c for c in large for j in range(1, 17)} - {0, 1, 2}):
            rounded = {m: (c * d + full // 2) >> k for m, c in body.terms.items()}
            if not all(rounded.values()): continue   # a term outside Q: a sign test of wrapped coefficients, not a scaled sum
            if any(abs(c * d - rounded[m] * full) << 6 >= full for m, c in body.terms.items()): continue   # a reciprocal's rounding, not a fit to small ranges
            if sum(abs(c * d - rounded[m] * full) * sizes[m] for m, c in body.terms.items()) >= full << 4: continue   # cheap: the box bound, before `linear`
            q = Poly(rounded)
            error = body.scale(d) - q.scale(full)
            lo, hi = linear(error, ranges=ranges)
            if hi - lo < full and (c0 * d + lo) >> k != (c0 * d + hi) >> k and (b := enumerated(error, ranges=ranges)): lo, hi = b
            q0 = (c0 * d + lo) >> k
            if c0 * d - q0 * full + hi < full and bounds(q := q + Poly.constant(q0), ranges=ranges)[0] >= 0:
                return None if not d & (d - 1) else division(q, d, ranges=ranges) + a
    return None


@memo
def linear(p, ranges=()):
    """Bounds on p with each floor or division ⌊P / D⌋ in it written (P - ρ) / D, 0 <= ρ < D,
    down to atoms of neither kind, then `bounds`' where tighter: p's floors share atoms with p."""
    lo = hi = Fraction(0)
    terms = {}
    def add(p, scale):
        nonlocal lo, hi
        for m, c in p.terms.items():
            c *= scale
            if len(m) == 1 and (f := divisor(m[0])) is not None:
                add(f[0], c / f[1])
                slack = -c * (f[1] - 1) / f[1]
                lo, hi = lo + min(0, slack), hi + max(0, slack)
            else: terms[m] = terms.get(m, 0) + c
    add(p, Fraction(1))
    for m, c in terms.items():
        l, h = reduce(lambda x, a: product_bounds(x, atom_bounds(a, ranges=ranges)), m, (1, 1))
        lo, hi = lo + min(c * l, c * h), hi + max(c * l, c * h)
    b = bounds(p, ranges=ranges)
    return max(ceil(lo), b[0]), min(int(hi // 1), b[1])


@memo
def enumerated(p, limit=1 << 14, ranges=()):
    """p's exact bounds over every value of its base atoms (those under its floors and divisions),
    each over its own range, when there are at most `limit` combinations, else None."""
    base = {}
    def collect(p):
        for m in p.terms:
            for a in m:
                if (f := divisor(a)) is not None: collect(f[0])
                else: base.setdefault(a, atom_bounds(a, ranges=ranges))
    collect(p)
    if reduce(lambda n, b: n * (b[1] - b[0] + 1), base.values(), 1) > limit: return None
    points = list(product(*(range(lo, hi + 1) for lo, hi in base.values())))
    env = {a: [x[i] for x in points] for i, a in enumerate(base)}   # each atom's value at every point
    def value(p):
        total = [0] * len(points)
        for m, c in p.terms.items():
            total = list(map(int.__add__, total, reduce(lambda x, a: list(map(int.__mul__, x, atom(a))), m, [c] * len(points))))
        return total
    def atom(a):
        if a not in env: env[a] = [v // divisor(a)[1] for v in value(divisor(a)[0])]
        return env[a]
    v = value(p)
    return min(v), max(v)


def division(q, d, ranges=()):
    """⌊q / d⌋ as a polynomial, q >= 0: a floor when d is a power of two, nested divisions and
    floors merged (⌊⌊P / D⌋ / d⌋ = ⌊P / (D·d)⌋), a constant when q's bounds decide it. Otherwise
    one division atom of a reduced dividend, each coefficient in [0, d), the whole multiples
    outside: ⌊(Σ (d w + r) m) / d⌋ = Σ w m + ⌊(Σ r m) / d⌋, so equal divisions read alike
    whichever rule built them (⌊(128 c + x) / 125⌋ is c + ⌊(3 c + x) / 125⌋)."""
    if (g := reduce(gcd, q.terms.values(), d)) > 1: return division(q.map(lambda c: c // g), d // g, ranges=ranges)
    if not d & (d - 1): return floor(q, d.bit_length() - 1, ranges=ranges)
    lo, hi = bounds(q, ranges=ranges)
    if lo // d == hi // d: return Poly.constant(lo // d)
    (m, c), = q.terms.items() if len(q.terms) == 1 else ((((), 0),))
    if c == 1 and len(m) == 1 and (f := divisor(m[0])) is not None: return division(f[0], f[1] * d, ranges=ranges)
    return quotient(q, d)


def quotient(q, d):
    """The division atom ⌊q / d⌋ as a polynomial, q as given (`division` reduces it first)."""
    atom = bitvec.op("udiv", q.expr(WIDE), bitvec.const(d, WIDE))
    return Poly.atom(atom)


def bounds(p, ranges=()):
    """(lo, hi) with lo <= p <= hi. A truncation c (a - 2^k ⌊a / 2^k⌋) lies in c [0, 2^k)."""
    key = p.key(), ranges
    if key in MEMO: return MEMO[key]
    terms, lo, hi = dict(p.terms), 0, 0
    for m, d in p.terms.items():
        if m not in terms or len(m) != 1 or (f := divisor(m[0])) is None: continue
        a, k = f
        if d % k or not (c := -(d // k)) or any(terms.get(n) != c * e for n, e in a.terms.items()): continue
        for n in list(a.terms) + [m]: del terms[n]
        lo, hi = lo + min(0, c * (k - 1)), hi + max(0, c * (k - 1))
    for m, c in terms.items():
        l, h = reduce(lambda x, a: product_bounds(x, atom_bounds(a, ranges=ranges)), m, (1, 1))
        lo, hi = lo + min(c * l, c * h), hi + max(c * l, c * h)
    MEMO[key] = lo, hi
    return lo, hi


def product_bounds(x, y):
    ends = [a * b for a in x for b in y]
    return min(ends), max(ends)


def atom_bounds(a, ranges=()):
    if (f := divisor(a)) is not None:
        lo, hi = bounds(f[0], ranges=ranges)
        lo, hi = lo // f[1], hi // f[1]
    else: lo, hi = span(a)
    if ranges and (r := dict(ranges).get(a)): lo, hi = max(lo, r[0]), min(hi, r[1])
    return lo, hi


class Reading:
    """The reader's assumptions about one expression (module docstring), as equations on the
    overflow counts of its casts (`overflow_count`), innermost first, each with the earlier
    solutions substituted: one that bounds fix is that value (known, not assumed); one that can be
    0 is assumed 0, the source's arithmetic not overflowing; one that cannot stays. The signed
    cast of a machine-width input x, ⌊(x + 2^(w-1)) / 2^w⌋ = 0, also where loop resolution has
    rebuilt x from a polynomial. Each is solved for its own floor atom (`whole_multiples`' rest), so
    casts sharing it agree (a low add's and its carry out's). A solved floor ⌊b / 2^k⌋ = t bounds
    each input in b, given the bounds of b's other terms (`ranges`)."""

    def __init__(self, e):
        self.solved, self.rebuilt, self.keyed, ranges = {}, {}, {}, {}
        for a in floor_atoms(value(e)):
            b, k = floor_of(a)
            x = next((m[0] for m in b.terms if len(m) == 1), None)   # b = x + 2^(k-1), x a k-bit input
            if x is not None and b.key() == (Poly.atom(x) + Poly.constant(1 << (k - 1))).key() and x.w == k and k in WORDS and divisor(x) is None:
                self.solve((ZERO, Poly.atom(a)), ZERO)
        for x in postorder(e):
            for d, w, parts in casts(x):
                lo, hi = linear(self.settled(d))
                if lo >> w == hi >> w: self.solve(parts, Poly.constant(lo >> w))   # known, not assumed
                elif lo < 1 << w and 0 <= hi: self.solve(parts, ZERO)
        for a, t in self.solved.items():   # D t <= b < D (t + 1) narrows each input y in b = c y + R
            b, d = divisor(a)
            if not t.is_constant(): continue
            t = t.terms.get((), 0)
            for m, c in b.terms.items():
                if len(m) != 1 or divisor(y := m[0]) is not None: continue
                lo, hi = bounds(b - Poly({m: c}))
                top, bottom = (t + 1) * d - 1 - lo, t * d - hi
                if c < 0: top, bottom = -bottom, -top
                old = ranges.get(y, span(y))
                ranges[y] = max(old[0], -(-bottom // abs(c))), min(old[1], top // abs(c))
        self.ranges = tuple(sorted(ranges.items(), key=lambda kv: order_key(kv[0])))   # for its rebuilt floors

    def known(self, a):
        """a's solution, also when a floor of the same value spelled otherwise was solved:
        ⌊(s + 2^k j) / 2^k⌋ = ⌊s / 2^k⌋ + j."""
        if a in self.solved: return self.solved[a]
        if floor_of(a) is not None and (b := self.keyed.get(same(a))) is not None and floor_of(b) is not None:
            return self.solved[b] + (floor_of(a)[0] - floor_of(b)[0]).map(lambda c: c >> floor_of(a)[1])
        return None

    def settled(self, p): return p.substitute(self.known) if self.solved and any(self.known(a) is not None for a in p.atoms()) else p

    def solve(self, parts, target):
        """Solve q + r = target for the floor or division atom r, the operation's own (`whole_multiples`)."""
        q, r = parts
        if not is_atom(r) or divisor(a := next(iter(r.atoms()))) is None or self.known(a) is not None: return
        d = target - self.settled(q + r)   # c a + R = 0: a = -c R
        if abs(c := d.terms.get((a,), 0)) == 1:
            t = (Poly.atom(a).scale(c) - d).scale(c)
            self.solved = {b: s.substitute({a: t}.get) for b, s in self.solved.items()} | {a: t}
            if floor_of(a) is not None: self.keyed.setdefault(same(a), a)

    def read(self, p):
        """p under the assumptions: solved atoms replaced, and floors and divisions rebuilt from
        their assumed operands with the ranges the solutions give, so a division whose dividend
        is only bounded by the no-overflow assumption reads as one."""
        return p.substitute(self.under)

    def under(self, a):
        if a not in self.rebuilt:
            self.rebuilt[a] = None
            if (t := self.known(a)) is not None: out = self.read(t)
            elif (f := floor_of(a)) is not None: out = floor(self.read(f[0]), f[1], ranges=self.ranges)
            elif (f := division_of(a)) is not None: out = division(self.read(f[0]), f[1], ranges=self.ranges)
            else: out = None
            self.rebuilt[a] = None if out is not None and out.key() == Poly.atom(a).key() else out
        return self.rebuilt[a]


def same(a):
    """Floor atom a's identity: its divisor and its dividend's coefficients modulo it, equal for
    the floors of one value however their dividends were written."""
    r, k = floor_of(a)
    return r.map(lambda c: c % (1 << k)).key(), k


def floor_atoms(p):
    """The floor atoms in p and in the dividends under them."""
    seen, todo = {}, list(p.atoms())
    while todo:
        if (a := todo.pop()) not in seen and (f := divisor(a)) is not None:
            seen[a] = None
            todo += f[0].atoms()
    return [a for a in seen if floor_of(a) is not None]


def postorder(e):
    """e's operations, each after its operands."""
    out, seen, stack = [], set(), [(e, False)]
    while stack:
        x, done = stack.pop()
        if done: out.append(x)
        elif isinstance(x, bitvec.Expr) and x not in seen and x.op not in ("const", "param"):
            seen.add(x)
            stack += [(x, True)] + [(y, False) for y in reversed(x.args)]
    return out


def overflow_count(p, w, signed, ranges=()):
    """(p - low, w, `whole_multiples` of q = ⌊(p - low) / 2^w⌋), low 0, or -2^(w-1) signed: the w-bit
    register holding p, cast to an integer in [low, low + 2^w), is p - 2^w q, q the number of
    times p overflowed. The only floors values get from their width."""
    d = p + Poly.constant(1 << (w - 1) if signed else 0)
    return d, w, whole_multiples(d, w, ranges=ranges, count=True)


def sliced(p, w, counts):
    """p's low w bits as the source wrote them, equal modulo 2^w: without the terms 2^w·c·q of
    the casts' overflow counts q in `counts` (zext64(a)'s), each operand at its own w bits, and
    the constant, which folding may have widened (zext64(-1) is 2^32 - 1), read as a signed w-bit
    number. Other multiples of 2^w stay: x - 2^32 ⌊x / 2^32⌋ is x's low word, not x."""
    m = 1 << w
    return Poly({t: bitvec.signed(c % m, w) if not t else c for t, c in p.terms.items() if not (len(t) == 1 and t[0] in counts and c % m == 0)})


@cache
def counted(e, w):
    """The overflow-count atoms of the casts of width >= w in e, through its operands."""
    own = {next(iter(r.atoms())) for _, n, (_, r) in casts(e) if n >= w and is_atom(r)}
    return frozenset(own.union(*(counted(x, w) for x in e.args if isinstance(x, bitvec.Expr))))


def value(e):
    """e's value modulo 2^e.w as a polynomial over atoms (module docstring)."""
    return valued(e)[0]


def casts(e):
    """The casts of its operands e's own operation makes, as `overflow_count`s: what Reading decides."""
    return valued(e)[1]


@cache
def valued(e):
    """(e's value, its operation's casts). Arithmetic is exact on the source's integers; an
    operation that needs its operand as an integer (an extension, shift right, high slice, mask,
    comparison) casts it (`overflow_count`)."""
    w, a, casts = e.w, e.args, []
    v = lambda i: value(a[i])
    sp = lambda i: span(a[i])
    def u(x, signed=False, n=None, p=None):
        n, p = n or x.w, value(x) if p is None else p
        casts.append(c := overflow_count(p, n, signed))
        return p - sum(c[2], ZERO).scale(1 << n)
    def index(x):   # a signed operand: the reader takes it as a non-negative index, its sign bit 0
        p = u(x, True)
        casts.append((p, x.w - 1, whole_multiples(p, x.w - 1, count=True)))
        return p
    k = bitvec.value(a[1]) if len(a) > 1 and isinstance(a[1], bitvec.Expr) and bitvec.is_const(a[1]) else None
    match e.op:
        case "const": out = Poly.constant(bitvec.signed(a[0], w))
        case "add": out = v(0) + v(1)
        case "sub": out = v(0) - v(1)
        case "neg": out = -v(0)
        case "mul": out = v(0) * v(1)
        case "shl" if k is not None: out = v(0).scale(1 << k) if k < w else ZERO
        case "not" | "xor" if (f := complemented(e)) is not None: out = Poly.constant(f[1]) - u(f[0])
        case "shr" if k is not None:
            base, j = shifted(a[0])
            out = floor(u(base), k + j, span(base)) if j else floor(u(a[0]), k, sp(0))
        case "sar" if k is not None: out = floor(index(a[0]), min(k, w - 1))
        case "zext": out = u(a[0])
        case "sext": out = index(a[0])
        case "extract" if a[0].op == "param": return Poly.atom(e), ()   # a field of an input (a struct's): its own value, not a cast
        case "extract" if a[2] == 0: out = u(a[0], True, w, sliced(v(0), w, counted(a[0], w)))   # as C casts to a signed int
        case "extract": out = floor(u(a[0]), a[2], sp(0))
        case "concat":
            out, offset = ZERO, 0
            for part in reversed(a): out, offset = out + u(part).scale(1 << offset), offset + part.w
        case "ule" if bitvec.is_const(a[0]) and (p := carry(bitvec.value(a[0]), u(a[1]), sp(1))) is not None: out = p
        case "or" if disjoint(x := u(a[0]), y := u(a[1]), sp(0), sp(1)): out = x + y
        case "and" if k is not None and w > 1:
            p = u(a[0])
            out = sum((floor(p, lo, sp(0)).scale(1 << lo) - floor(p, hi + 1, sp(0)).scale(1 << (hi + 1)) for lo, hi in runs(k)), ZERO)
        case "and" if (passed := selected(a[0], a[1])) is not None: out = value(passed)
        case _: return Poly.atom(e), ()
    return joined(out), tuple(casts)


def joined(p):
    """p with adjacent fields of one input merged, c x[a:b] + c 2^(a-b+1) x[d:a+1] = c x[d:b], and
    a whole one read as the input: a pointer loaded in halves is the pointer."""
    def field(a): return (a.args[0], a.args[2], a.args[1]) if a.op == "extract" and a.args[0].op == "param" else None
    def without(m, i): return m[:i] + m[i + 1:]
    def identical(m, n): return len(m) == len(n) and all(map(operator.is_, m, n))   # `==` on atoms builds IR
    if sum(1 for m in p.terms for a in m if field(a)) < 2: return p
    for (m, c), (n, d) in product(p.terms.items(), repeat=2):
        for i, j in product(range(len(m)), range(len(n))):
            low, high = field(m[i]), field(n[j])
            if low and high and high[0] is low[0] and high[1] == low[2] + 1 and d == c << (low[2] + 1 - low[1]) and identical(without(m, i), without(n, j)):
                return joined(p - Poly({m: c, n: d}) + Poly({without(m, i): c}) * Poly.atom(bitvec.extract(low[0], high[2], low[1])))
    return p

def shifted(e):
    """(x, j) with e = ⌊x / 2^j⌋ through shifts, zero extensions and low extracts that keep the
    value: mul.hi then a shift, (P >> 32) >> 8, is one floor ⌊P / 2^40⌋, so magic division sees
    the whole multiplier."""
    j = 0
    while True:
        match e.op, e.args:
            case "shr", (x, c) if bitvec.is_const(c): e, j = x, j + bitvec.value(c)
            case "zext", (x,): e = x
            case "extract", (x, hi, 0) if span(x)[1] <= bitvec.mask(hi + 1): e = x
            case _: return e, j


def plus(x, y): return x[0] + y[0], x[1] + y[1]


def negated(x): return -x[1], -x[0]


@cache
def span(e):
    """(lo, hi) bounds on e's unsigned value, from its structure."""
    full, a = (0, bitvec.mask(e.w)), e.args
    fit = lambda b: b if 0 <= b[0] and b[1] <= full[1] else full
    k = bitvec.value(a[1]) if len(a) > 1 and isinstance(a[1], bitvec.Expr) and bitvec.is_const(a[1]) else None
    match e.op:
        case "const": return a[0], a[0]
        case "zext": return span(a[0])
        case "sext" if span(a[0])[1] >> (a[0].w - 1) == 0: return span(a[0])
        case "not" | "xor" if (f := complemented(e)) is not None: return f[1] - span(f[0])[1], f[1] - span(f[0])[0]
        case "add": return fit(plus(span(a[0]), span(a[1])))
        case "sub": return fit(plus(span(a[0]), negated(span(a[1]))))
        case "mul": return fit(product_bounds(span(a[0]), span(a[1])))
        case "shl" if k is not None and k < e.w: return fit((span(a[0])[0] << k, span(a[0])[1] << k))
        case "shr" if k is not None: return span(a[0])[0] >> k, span(a[0])[1] >> k
        case "udiv" if k: return span(a[0])[0] // k, span(a[0])[1] // k
        case "urem" if k: return 0, min(span(a[0])[1], k - 1)
        case "and" if k is not None: return 0, min(span(a[0])[1], k)
        case "or": return 0, (1 << max(span(a[0])[1], span(a[1])[1]).bit_length()) - 1
        case "extract":
            lo, hi = span(a[0])
            return (lo >> a[2], hi >> a[2]) if hi >> (a[1] + 1) == 0 else (0, full[1])
        case "concat":
            lo = hi = 0
            for part in a: l, h = span(part); lo, hi = lo << part.w | l, hi << part.w | h
            return lo, hi
        case "ite": return min(span(a[1])[0], span(a[2])[0]), max(span(a[1])[1], span(a[2])[1])
        case op if op in bitvec.DEFINED and (low := lowered(e)) is not e: return span(low)
    return full


def is_atom(p): return len(p.terms) == 1 and p.terms.get(m := next(iter(p.terms))) == 1 and len(m) == 1


def carry(c, s, hint, ranges=()):
    """[c <= s] as a polynomial when s's bounds decide it: a carry out of bit j is ⌊s / 2^j⌋ when
    s < 2^(j+1), and ⌊s / 2^j⌋ - ⌊s / 2^(j+1)⌋ when s < 3 * 2^j (IADD3's Pu beside Pv)."""
    lo, hi = bounds(s, ranges=ranges)
    lo, hi = max(lo, hint[0]), min(hi, hint[1])
    if hi < c: return ZERO
    if lo >= c: return Poly.constant(1)
    j = c.bit_length() - 1
    if c != 1 << j: return None
    if hi < 2 << j: return floor(s, j, hint, ranges=ranges, count=True)
    if hi < 3 << j: return floor(s, j, hint, ranges=ranges, count=True) - floor(s, j + 1, hint, ranges=ranges, count=True)
    return None


def low_zeros(e, ranges=()):
    """Bits of e known zero from bit 0 up (its polynomial's common power of two)."""
    t = value(e).twos()
    return e.w if t is None else min(t, e.w)


def high_ones(e):
    """The lowest bit from which every bit of e up to its width is known one, or None."""
    match e.op:
        case "or" if bitvec.is_const(e.args[1]) and (c := bitvec.value(e.args[1])) >> (e.w - 1):
            return (bitvec.mask(e.w) ^ c).bit_length()   # above c's highest zero
        case "not": return span(e.args[0])[1].bit_length()
    return None


def low_ones(e, ranges=()):
    """Bits of e known one from bit 0 up."""
    match e.op:
        case "not": return low_zeros(e.args[0], ranges=ranges)
        case "or" if bitvec.is_const(e.args[1]): return twos(~bitvec.value(e.args[1]))
    return 0


def selected(x, y, ranges=()):
    """x & y as one operand when the other's known bits pass it through: x when x's set bits all
    lie where y is known one (`(64*k) & (t | ~63)`), y when y fits in x's known low ones
    (`~(64*k) & (t % 64)`). The two halves of LOP3's bit select (a & b) | (~a & c)."""
    for p, q in ((x, y), (y, x)):
        if (h := high_ones(q)) is not None and low_zeros(p, ranges=ranges) >= h: return p
        if span(q)[1] < 1 << low_ones(p, ranges=ranges): return q
    return None


def disjoint(x, y, sx, sy, ranges=()):
    """Whether x and y share no set bit, x | y being x + y: one's low zeros cover the other."""
    covers = lambda p, q, sq: (t := p.twos()) is None or min(bounds(q, ranges=ranges)[1], sq[1]) < 1 << t
    return covers(x, y, sy) or covers(y, x, sx)


def runs(mask):
    """The (lo, hi) bit ranges of mask's runs of ones."""
    out, i = [], 0
    while mask >> i:
        if mask >> i & 1:
            j = i
            while mask >> (j + 1) & 1: j += 1
            out.append((i, j))
            i = j + 1
        else: i += 1
    return out


def sugared(p):
    """p with c b + d ⌊a / 2^k⌋, b being a or ⌊a / 2^j⌋ (j < k), written c (b & (2^n - 1)) +
    (d + c 2^n) ⌊a / 2^k⌋ where that shrinks the floor's coefficient, n = k - j, so masks and
    extracts read as written: b = (b & (2^n - 1)) + 2^n ⌊b / 2^n⌋ and ⌊b / 2^n⌋ = ⌊a / 2^k⌋."""
    for m, d in p.terms.items():
        if len(m) != 1 or floor_of(m[0]) is None: continue
        a, k = floor_of(m[0])
        bases = [(a, 0)] + [(Poly.atom(g), floor_of(g)[1]) for g in p.atoms()
                            if floor_of(g) is not None and floor_of(g)[1] < k and floor_of(g)[0].key() == a.key()]
        for base, j in bases:
            n, x = k - j, next((x for x in base.terms if x), None)
            if x is None or p.terms.get(x, 0) % base.terms[x]: continue
            c = p.terms.get(x, 0) // base.terms[x]
            if not c or any(p.terms.get(y, 0) != c * e for y, e in base.terms.items() if y) or abs(d + (c << n)) >= abs(d): continue
            masked = bitvec.op("and", base.expr(WIDE), bitvec.const(bitvec.mask(n), WIDE))
            return sugared(p - base.scale(c) + Poly.atom(masked).scale(c) + Poly({m: c << n}))
    return remainders(p)


def remainders(p):
    """p with c Q + d ⌊Q / D⌋, D not a power of two, written c (Q % D) + (d + c D) ⌊Q / D⌋ where
    that shrinks d, as sugared does for masks: Q = (Q % D) + D ⌊Q / D⌋. With d = -c D, p's
    terms of Q need only shrink, the rest staying outside: 2048 tid.x + 49156 ctaid.x -
    2048000 ⌊(24 ctaid.x + tid.x) / 1000⌋ is 2048 ((24 ctaid.x + tid.x) % 1000) + 4 ctaid.x."""
    for m, d in p.terms.items():
        if len(m) != 1 or division_of(m[0]) is None: continue
        q, k = division_of(m[0])
        x = next((x for x in q.terms if x), None)
        if x is None: continue
        exact = p.terms.get(x, 0) // q.terms[x] if not p.terms.get(x, 0) % q.terms[x] else 0
        whole = -d // k if not d % k else 0   # c Q - c D ⌊Q / D⌋ with leftovers outside, as a reduced dividend leaves
        if exact and not any(p.terms.get(y, 0) != exact * e for y, e in q.terms.items() if y) and abs(d + exact * k) < abs(d): c = exact
        elif whole and all(abs(p.terms.get(y, 0) - whole * e) < abs(p.terms.get(y, 0)) for y, e in q.terms.items() if y): c = whole
        else: continue
        rem = bitvec.op("urem", q.expr(WIDE), bitvec.const(k, WIDE))
        return sugared(p - q.scale(c) + Poly.atom(rem).scale(c) + Poly({m: c * k}))
    return regrouped(p)


def regrouped(p):
    """p with c ⌊(a + r) / 2^j⌋ + d ⌊a / 2^k⌋ (j <= k) written c ⌊((a & (2^k - 1)) + r) / 2^j⌋ +
    (d + c 2^(k-j)) ⌊a / 2^k⌋ where that shrinks d: the mask that pulling out whole multiples moved out of a
    shift, put back, since a = (a & (2^k - 1)) + 2^k ⌊a / 2^k⌋."""
    floors = [(m[0], p.terms[m]) for m in p.terms if len(m) == 1 and floor_of(m[0]) is not None]
    for (g, c), (f, d) in product(floors, floors):
        (big, j), (a, k) = floor_of(g), floor_of(f)
        if g is f or j > k or abs(d + (c << (k - j))) >= abs(d): continue
        if any(big.terms.get(n) != e for n, e in a.terms.items() if n): continue
        r = big - a
        inner = bitvec.op("and", a.expr(WIDE), bitvec.const(bitvec.mask(k), WIDE)) + r.expr(WIDE)
        shifted = bitvec.op("sar", inner, bitvec.const(j, WIDE))
        return sugared(p - Poly({(g,): c, (f,): d}) + Poly({(shifted,): c, (f,): d + (c << (k - j))}))
    return p


class Printer:
    """Readable text of expressions, with polynomial subterms normalized."""
    def __init__(self): self.texts, self.conditions = {}, {}

    def text(self, e):
        if e not in self.texts: self.texts[e] = self.spelled(e)
        return self.texts[e]

    def group(self, s):
        """s, the text of an infix atom, as a factor or operand."""
        return f"({s})"

    def poly(self, p):
        if not p.terms: return "0"
        out = ""
        for m in sorted(p.terms, key=lambda m: (not m, [atom_key(a) for a in m])):
            c = p.terms[m]
            body = "" if not m else "*".join(map(self.factor, sorted(m, key=atom_key))) if len(m) > 1 or c != 1 or len(p.terms) > 1 else self.text(m[0])
            magnitude = number(abs(c), c < 0) if not body else body if abs(c) == 1 else f"{number(abs(c), True)}*{body}"
            out += (" - " if c < 0 else " + ") + magnitude if out else ("-" if c < 0 else "") + magnitude
        return out

    def spelled(self, e):
        a, show = e.args, lambda x: self.poly(readable(x))
        match e.op:
            case "param": return a[0]
            case "const": return str(a[0]) if a[0] < 10 else hex(a[0])
            case "load": return f"{a[0]}[{show(a[1])}]"
            case "ite": return f"({self.condition(a[0])} ? {show(a[1])} : {show(a[2])})"
            case "extract": return f"{self.operand(a[0])}[{a[1]}:{a[2]}]"
            case "concat": return "{" + ", ".join(map(show, a)) + "}"
            case "not" | "xor" if (y := inverted(e)) is not None: return f"~{self.operand(y)}"
            case "shr" | "sar" if bitvec.is_const(a[1]): return f"{self.operand(a[0])} / {number(1 << bitvec.value(a[1]))}"
            case "and" if bitvec.is_const(a[1]) and (m := bitvec.value(a[1])) and not m & (m + 1): return f"{self.operand(a[0])} % {number(m + 1)}"
            case "and" | "or" if bitvec.is_const(a[1]) and (v := bitvec.signed(bitvec.value(a[1]), e.w)) < 0:
                return f"{self.operand(a[0])} {SYMBOL[e.op]} ~{~v}"
            case op if op in bitvec.INFIX: return f"{self.operand(a[0])} {SYMBOL[op]} {self.operand(a[1])}"
            case op:
                label = a[0] if op == "primitive" else op
                args = [x for x in (a[1:] if op == "primitive" else a) if isinstance(x, bitvec.Expr)]
                return f"{label}({', '.join(map(show, args))})"

    def operand(self, e):
        """e as an operand of an operator the normal forms keep opaque: ~y stays ~y, since nothing
        cancels across the operator, where readable(~y) would be -y - 1."""
        if e.w > 1 and (y := inverted(e)) is not None: return f"~{self.operand(y)}"
        p = readable(e)
        s = self.poly(p)
        (m, c), = p.terms.items() if len(p.terms) == 1 else (((None, None),))
        if c == 1 and len(m) == 1 and m[0].op in bitvec.INFIX: return self.group(s)
        return s if (not p.terms or m == () or c == 1 and len(m) == 1) and not s.startswith("-") else f"({s})"

    def factor(self, a): return self.group(self.text(a)) if a.op in bitvec.INFIX else self.text(a)

    def condition(self, c):
        """Readable text of a 1-bit condition."""
        if c not in self.conditions: self.conditions[c] = self.spelled_condition(c)
        return self.conditions[c]

    def spelled_condition(self, c):
        if (t := tidy(c)) is not c: return self.condition(t)
        match c.op:
            case "const": return "true" if c.args[0] else "false"
            case "and" if c.w == 1: return " && ".join(map(self.conjunct, conjuncts(c)))
            case "or" if c.w == 1: return " || ".join(map(self.conjunct, disjuncts(c)))
            case "not" if c.w == 1: return f"!{self.conjunct(c.args[0])}"
            case "ult" | "ule" if (r := ranged(c)) is not None: return self.condition(r)
            case "eq" | "ne" if (f := masked(c)) and len(runs(f[1])) == 1 and runs(f[1])[0][0]:
                y, m, v = f
                (lo, hi), = runs(m)
                field = bitvec.op("shr", y, bitvec.const(lo, y.w))
                if hi < y.w - 1: field = bitvec.op("and", field, bitvec.const(bitvec.mask(hi - lo + 1), y.w))
                return f"{self.poly(readable(field))} {SYMBOL[c.op]} {number(v >> lo)}"
            case op if op in ("eq", "ne", "ult", "ule", "slt", "sle"):
                x, y = moved(readable(c.args[0]), readable(c.args[1]))
                return f"{self.poly(x)} {SYMBOL[op]} {self.poly(y)}"
        return self.poly(readable(c))

    def conjunct(self, c): return f"({self.condition(c)})" if c.op == "or" else self.condition(c)


PLAIN = Printer()
condition = PLAIN.condition


class Tokens(Printer):
    """A printer for `shared`: an atom prints as a token "\\x00k\\x01" for node k, one node per
    distinct full text, whose body is the atom's text with its own atoms as tokens; `group` marks
    an infix atom "\\x02...\\x03", parenthesized when spelled out and bare when named. A node's
    atoms are numbered before it."""
    TOKEN = re.compile("(\x02)?\x00(\\d+)\x01\x03?")

    def __init__(self):
        super().__init__()
        self.token, self.body, self.size = {}, [], []

    def text(self, e):
        if (key := PLAIN.text(e)) not in self.token:
            body = self.spelled(e)
            self.token[key] = f"\x00{len(self.body)}\x01"
            self.body.append(body)
            self.size.append(len(key))
        return self.token[key]

    def group(self, s): return f"\x02{s}\x03"

    def uses(self, roots, named):
        """How often each node prints: in the roots, in spelled-out nodes and once in each used
        name's definition."""
        weight = [0] * len(self.body)
        for t in roots:
            for _, k in self.TOKEN.findall(t): weight[int(k)] += 1
        for k in reversed(range(len(self.body))):
            times = min(weight[k], 1) if k in named else weight[k]
            for _, c in self.TOKEN.findall(self.body[k]) if times else (): weight[int(c)] += times
        return weight

    def spell(self, t, names):
        return self.TOKEN.sub(lambda m: names[k] if (k := int(m[2])) in names else
                              f"({self.spell(self.body[k], names)})" if m[1] else self.spell(self.body[k], names), t)


def shared(render, least=20):
    """render(printer)'s texts with each subexpression printed twice or more, at least `least`
    characters long, named once: (texts, [(name, definition)]), definitions in order of use, each
    after the names it uses. A name used once is spelled out again (repeated until none is)."""
    printer = Tokens()
    roots = list(render(printer))
    named = {k for k, n in enumerate(printer.uses(roots, set())) if n > 1 and printer.size[k] >= least}
    while (kept := {k for k in named if printer.uses(roots, named)[k] > 1}) != named: named = kept
    names = {k: f"v{i}" for i, k in enumerate(sorted(named, key=lambda k: (printer.size[k], k)), 1)}
    return [printer.spell(t, names) for t in roots], [(v, printer.spell(printer.body[k], names)) for k, v in names.items()]


def tidy(c):
    """c as printed: negations moved inward, a comparison of masked bits with a constant split into
    one per run of the mask, and a conjunct that other conjuncts' fixed bits imply dropped."""
    if c.w != 1: return c
    match c.op, c.args[0] if c.args else None:
        case "not", x if x.op == "not": return tidy(x.args[0])
        case "not", x if x.op == "and": return tidy(bitvec.any_of(*map(negate, conjuncts(x))))
        case "not", x if x.op == "or": return tidy(bitvec.all_of(*map(negate, disjuncts(x))))
        case "not", x if x.op in COMPLEMENT: return tidy(bitvec.op(COMPLEMENT[x.op], *x.args, w=1))
        case "not", x if x.op in FLIPPED: return tidy(bitvec.op(FLIPPED[x.op], x.args[1], x.args[0], w=1))
        case "and", _: return pruned(unique(y for x in conjuncts(c) for y in conjuncts(tidy(x))))
        case "or", _: return bitvec.any_of(*unique(y for x in disjuncts(c) for y in disjuncts(tidy(x))))
        case "eq" | "ne", _: return split(c)
    return c


def masked(c):
    """(y, m, v) when c compares y & m (m, v constants) with v, else None."""
    a, b = c.args
    x, v = (b, a) if bitvec.is_const(a) else (a, b)
    if not bitvec.is_const(v) or (x := lowered(x)).op != "and" or not bitvec.is_const(x.args[1]): return None
    return x.args[0], bitvec.value(x.args[1]), bitvec.value(v)


def split(c):
    """y & m == v as one comparison per run of m, y & run == v & run, exact
    since the runs share no bits (!= is the disjunction of the runs' !=)."""
    if (f := masked(c)) is None: return c
    y, m, v = f
    if v & ~m: return FALSE if c.op == "eq" else TRUE
    rs = runs(m)
    if len(rs) == 1 and rs[0][0] == 0: return c
    run = lambda lo, hi: bitvec.mask(hi - lo + 1) << lo
    parts = [bitvec.op(c.op, bitvec.op("and", y, bitvec.const(run(lo, hi), y.w)), bitvec.const(v & run(lo, hi), y.w), w=1) for lo, hi in rs]
    return (bitvec.all_of if c.op == "eq" else bitvec.any_of)(*parts)


def fixed(c):
    """(y, bits, values) of y's bits that c, y & m == v or (y >> s) & m == v, fixes."""
    if c.op not in ("eq", "ne") or (f := masked(c)) is None: return None
    y, m, v = f
    if y.op == "shr" and bitvec.is_const(y.args[1]): return y.args[0], m << bitvec.value(y.args[1]), v << bitvec.value(y.args[1])
    return y, m, v


def pruned(terms):
    """The conjunction of terms without a != that the == terms' fixed bits already decide."""
    known = {}
    for t in terms:
        if t.op == "eq" and (f := fixed(t)):
            m, v = known.get(id(f[0]), (0, 0))
            known[id(f[0])] = m | f[1], v | f[2]
    def implied(t):
        if t.op != "ne" or not (f := fixed(t)): return False
        m, v = known.get(id(f[0]), (0, 0))
        return bool((v ^ f[2]) & m & f[1])
    return all_of(tuple(t for t in terms if not implied(t)))


def moved(x, y):
    """x op y with a constant side's offset moved onto it: x + 2 <= 16 reads x <= 14, exact for ==
    and != modulo 2^w and, for orderings, under readable's no-overflow assumption."""
    if y.is_constant() and not x.is_constant(): return x - Poly.constant(x.terms.get((), 0)), y - Poly.constant(x.terms.get((), 0))
    if x.is_constant() and not y.is_constant(): return x - Poly.constant(y.terms.get((), 0)), y - Poly.constant(y.terms.get((), 0))
    return x, y


def ranged(c, ranges=()):
    """An unsigned test of y = x - s against a constant k, as the range test it is:
    (x - s) mod 2^w <u k ⇔ s <= x < s + k, exact for 0 < s and s + k <= 2^w."""
    a, b = c.args
    if bitvec.is_const(b): y, k, inside = a, bitvec.value(b) + (c.op == "ule"), True
    elif bitvec.is_const(a): y, k, inside = b, bitvec.value(a) + (c.op == "ult"), False
    else: return None
    w = y.w
    s = -bitvec.signed(exact(y).terms.get((), 0) % (1 << w), w)
    if not (0 < s < 1 << (w - 1) and 0 < k and s + k <= 1 << w): return None
    x, lo = y + bitvec.const(s, w), bitvec.const(s, w)
    reach = min(span(x)[1], bounds(readable(x), ranges=ranges)[1])   # display only, so readable's assumptions apply
    below, above = bitvec.op("ult", x, lo, w=1), (bitvec.op("ule", bitvec.const(s + k, w), x, w=1) if s + k <= reach else FALSE)
    return bitvec.op("and", negate(below), negate(above)) if inside else bitvec.op("or", below, above)


def conjuncts(c): return [x for y in c.args for x in conjuncts(y)] if c.op == "and" and c.w == 1 else [c]


def disjuncts(c): return [x for y in c.args for x in disjuncts(y)] if c.op == "or" and c.w == 1 else [c]


TRUE, FALSE = bitvec.const(1, 1), bitvec.const(0, 1)


def unique(xs): return tuple(dict.fromkeys(xs))   # ordered sets keep results deterministic


def conj(a, b):
    """a ∧ b, false when it holds both a conjunction's conjuncts and the conjunction's negation."""
    terms = unique(x for x in conjuncts(a) + conjuncts(b) if x is not TRUE)
    present = set(terms)
    if FALSE in present or any(x.op == "not" and set(conjuncts(x.args[0])) <= present for x in terms): return FALSE
    return all_of(terms)


def given(c, context):
    """c where `context` holds: without the conjuncts it shares with the context, which hold there."""
    known = set(conjuncts(context))
    return all_of(unique(x for x in conjuncts(c) if x not in known))


COMPLEMENT = {"eq": "ne", "ne": "eq"}


FLIPPED = {"ult": "ule", "ule": "ult", "slt": "sle", "sle": "slt"}


def negate(c): return bitvec.op("not", c)


def disj(conds):
    """The disjunction of conjunctions, merging a∧x with a∧¬x into a and dropping absorbed terms."""
    terms = unique(unique(x for x in conjuncts(d) if x is not TRUE) for c in conds for d in disjuncts(c) if not bitvec.is_const(d, 0))
    changed = True
    while changed:
        changed = False
        for s, t in ((s, t) for s in terms for t in terms if s is not t):
            ts = set(t)
            extra = [x for x in s if x not in ts]
            if not extra or (len(extra) == 1 and len(t) == len(s) and negate(extra[0]) in ts):   # absorption; a∧x ∨ a∧¬x = a
                merged = tuple(x for x in s if x in ts)
                terms = unique(merged if u is s else u for u in terms if u is not t)
            elif len(extra) == 1 and negate(extra[0]) in ts:   # a∧x ∨ a∧¬x∧y = a∧x ∨ a∧y
                terms = unique(tuple(x for x in t if x is not negate(extra[0])) if u is t else u for u in terms)
            else: continue
            changed = True
            break
    if not terms: return FALSE
    return bitvec.any_of(*map(all_of, terms))


def all_of(terms): return bitvec.all_of(*terms) if terms else TRUE


def simplified(e):
    """e as the executor and case splitting build it: one-bit definitions as sums of products,
    comparisons that bounds decide as constants."""
    return decided(boolean(e))


def settled(e, memo):
    """e rebuilt bottom-up through `simplified`: what loop resolution substituted is decided again."""
    if not isinstance(e, bitvec.Expr) or e.op in ("const", "param", "sel"): return e
    if e not in memo:
        args = [settled(a, memo) for a in e.args]
        memo[e] = simplified(e if all(x is y for x, y in zip(args, e.args)) else bitvec.rebuilt(e, args))
    return memo[e]


def decided(e):
    """x == c (or !=) as a constant when c is outside x's range. Negations, constant offsets and
    low slices move from x to c modulo 2^w: the compiler's lower-bound check of R13 + 2,
    R13 == -2 for R13 = tid.x & 15, is false, since tid.x & 15 is in [0, 15]."""
    if e.op in ("ult", "ule", "slt", "sle"): return ordered(e)
    if e.op not in ("eq", "ne") or not any(bitvec.is_const(x) for x in e.args): return e
    x, c = (e.args[1], e.args[0]) if bitvec.is_const(e.args[0]) else e.args
    w, c = x.w, bitvec.value(c)
    while True:
        y = x.args
        match x.op:
            case "neg": x, c = y[0], -c
            case "add" | "sub" if bitvec.is_const(y[1]): x, c = y[0], c - bitvec.value(y[1]) if x.op == "add" else c + bitvec.value(y[1])
            case "add" if bitvec.is_const(y[0]): x, c = y[1], c - bitvec.value(y[0])
            case "extract" if y[2] == 0 and y[1] == w - 1: x = y[0]
            case "zext" if y[0].w <= w: x = y[0]
            case _: break
    lo, hi = span(x)
    if x.w > w and hi > bitvec.mask(w) or lo <= c % (1 << w) <= hi: return e
    return FALSE if e.op == "eq" else TRUE


def ordered(e):
    """x < y or x <= y as a constant when x's and y's ranges decide it; signed, when both are
    below 2^(w-1), as unsigned: Conv3d's h + 1 <= 16 for h = (tid.x / 16) % 16."""
    (a, b), (c, d) = map(span, e.args)
    if e.op in ("slt", "sle") and max(b, d) >> (e.args[0].w - 1): return e
    strict = e.op in ("ult", "slt")
    if b < c or not strict and b <= c: return TRUE
    if a > d or strict and a >= d: return FALSE
    return e


def boolean(e, limit=4):
    """A one-bit defined operator on one-bit inputs (PLOP3's lut3) as a simplified sum of products of
    its non-constant inputs, from its own expansion's truth table; anything else unchanged."""
    if e.w != 1 or e.op not in bitvec.DEFINED: return e
    inputs = [x for x in e.args if isinstance(x, bitvec.Expr) and not bitvec.is_const(x)]
    if any(x.w != 1 for x in inputs) or len(inputs) > limit: return e
    products = []
    for values in product((0, 1), repeat=len(inputs)):
        env = dict(zip(map(id, inputs), values))
        args = [bitvec.const(env[id(x)], 1) if id(x) in env else x for x in e.args]
        if bitvec.value(bitvec.lowered(bitvec.Expr(e.op, tuple(args), e.w))):
            products.append(reduce(conj, (x if v else negate(x) for x, v in zip(inputs, values)), TRUE))
    return disj(products)


def cases(e, context=TRUE, cap=16):
    """[(condition, ite-free e)]: e's ites lifted out into alternatives under `context`, each
    condition implying it. Arms contradicting the condition so far are pruned as they are
    reached, so they don't count toward the `cap` alternatives (beyond it, e under `context`)."""
    memo = {}

    def split(x, known):
        if not isinstance(x, bitvec.Expr) or x.op in ("const", "param", "sel"): return [(known, x)]
        if (x, known) in memo: return memo[x, known]
        if x.op == "ite":
            c, yes, no = x.args
            out = [alternative for arm, taken in ((yes, c), (no, negate(c)))
                   if (k := conj(known, taken)) is not FALSE for alternative in split(arm, k)]
        else:
            partial = [(known, ())]
            for y in x.args:
                partial = [(k2, values + (v,)) for k, values in partial
                           for k2, v in (split(y, k) if isinstance(y, bitvec.Expr) else [(k, y)])]
                if len(partial) > cap: raise Overflow
            out = [(k, simplified(bitvec.rebuilt(x, list(values)))) for k, values in partial]
        if len(out) > cap: raise Overflow
        memo[x, known] = out
        return out

    try: return split(e, context)
    except Overflow: return [(context, e)]


class Overflow(Exception): pass



