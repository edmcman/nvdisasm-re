"""Integer normal forms of bitvec expressions.

`value(e)` is e's unsigned value as a polynomial with integer coefficients over atoms, built from
integer identities only. A w-bit add, sub, mul or shift left is its operands' polynomial P minus
2^w ⌊P / 2^w⌋, its truncation spelled out. Concat, extract, right shifts, masks, extensions and carry
predicates are sums of floors ⌊P / 2^k⌋. Anything else is an opaque atom. A floor's polynomial is
kept canonical (`floor`), so values equal by these identities share atoms and cancel.

`exact(e)` is that polynomial modulo 2^e.w. `readable(e)` makes the assumptions a reader makes:
no w-bit operation overflows its signed range, and no value's sign bit is set. Each truncation's
floor is then the one that turns its operands' sum into their signed sum, each sign bit 0
(`ASSUMED`, first recorded value per atom). It writes a + d ⌊a / 2^k⌋ back as masks (`sugared`).
"""
import re
from functools import cache, reduce
from math import gcd
from itertools import product
from sass.semantics import bitvec

WIDE = 128   # floor atoms are built at this width: exact modulo 2^w for w + k <= WIDE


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
            k = tuple(sorted(m + n, key=atom_key))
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
        order = sorted(self.terms.items(), key=lambda t: [atom_key(a) for a in t[0]])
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


def atom_key(e): return (e.op != "param", PLAIN.text(e))


@cache
def exact(e):
    """e as a polynomial modulo 2^e.w."""
    return value(lowered(e)).modulo(e.w)


@cache
def readable(e):
    """e as an integer polynomial under the reader's assumptions (module docstring)."""
    low = bitvec.lowered(e, SHOWN, preserve=kept())
    return sugared(assumed(value(low), ranges(low)).signed(e.w))


LOWERED = {}


def lowered(e): return bitvec.lowered(e, LOWERED)   # one memo: loop resolution lowers overlapping expressions


SHOWN, KEPT = {}, [None, frozenset()]


def kept():
    """The float conversions readable keeps as calls: their integer expansions (cvt.rn.f32.u32's
    leading-zero count, rounding and exponent bias) are unreadable and repeat at every use."""
    if KEPT[0] != len(bitvec.DEFINED):
        KEPT[:] = len(bitvec.DEFINED), frozenset(n for n in bitvec.DEFINED if n.startswith("cvt.") and re.search(r"\.b?f\d+\b", n))
    return KEPT[1]


# Floors. FLOORS maps each floor atom, the WIDE-bit expression P >> k, to (P, k); ASSUMED maps a
# floor atom to its value under readable's assumptions.
FLOORS, ASSUMED, MEMO = {}, {}, {}
# Readable's ranges: while `assumed` rebuilds a polynomial's floors, MODE holds the ranges its
# assumed floors give atoms (⌊a / 2^k⌋ = t puts a in [t 2^k, (t+1) 2^k)), which bounds then use;
# MODE is None for the exact form.
MODE, REBUILT = [None], {}
# Divisions: DIVISIONS maps each atom ⌊Q / d⌋, d not a power of two, the WIDE-bit `udiv`
# expression, to (Q, d).
DIVISIONS = {}


def divisor(a):
    """(P, D) when atom a is ⌊P / D⌋, a floor (D = 2^k) or a division, else None."""
    if a in FLOORS: return FLOORS[a][0], 1 << FLOORS[a][1]
    return DIVISIONS.get(a)


def floor(p, k, hint=None):
    """⌊p / 2^k⌋ as a polynomial (hint: bounds on p known from its expression, `span`)."""
    return sum(floor_parts(p, k, hint), ZERO)


def floor_parts(p, k, hint=None):
    """(q, r) with ⌊p / 2^k⌋ = q + r: q = Σ ⌊c / 2^k⌋ m, and r the floor of what is left, whose
    coefficients are below 2^k: 0, a constant, or one canonical floor atom."""
    if k == 0: return p, ZERO
    lo, hi = bounds(p)
    if hint: lo, hi = max(lo, hint[0]), min(hi, hint[1])
    if lo >> k == hi >> k: return Poly.constant(lo >> k), ZERO
    for f in (p, 0), folded(p) or (None, 0):   # before the split, which hides the multiplier
        if f[0] is not None and (d := magic(f[0], k + f[1])) is not None: return d, ZERO
    q = Poly({m: c >> k for m, c in p.terms.items()})
    return q, rest(p.map(lambda c: c & ((1 << k) - 1)), k)


def rest(r, k):
    """⌊r / 2^k⌋, r's coefficients below 2^k."""
    if not r.terms: return ZERO
    key = r.key(), k, MODE[0]
    if key in MEMO: return MEMO[key]
    lo, hi = bounds(r)
    out = None
    if lo >> k == hi >> k: out = Poly.constant(lo >> k)
    else:
        for j in sorted({twos(c) for c in r.terms.values()} - {0}, reverse=True):   # r = 2^j a + b, 0 <= b < 2^j
            b = Poly({m: c for m, c in r.terms.items() if c % (1 << j)})
            blo, bhi = bounds(b)
            if 0 <= blo and bhi < 1 << j:
                out = floor(Poly({m: c >> j for m, c in r.terms.items() if not c % (1 << j)}), k - j)
                break
        else:
            (m, c), = r.terms.items() if len(r.terms) == 1 else ((((), 0),))
            if c == 1 and len(m) == 1 and m[0] in FLOORS:   # ⌊⌊a / 2^j⌋ / 2^k⌋ = ⌊a / 2^(j+k)⌋
                a, j = FLOORS[m[0]]
                out = floor(a, j + k)
            elif c == 1 and len(m) == 1 and m[0] in DIVISIONS:
                q, d = DIVISIONS[m[0]]
                out = division(q, d << k)
            elif (q := magic(r, k)) is not None: out = q
            elif (f := folded(r)) is not None and (q := magic(*f[0:1], k + f[1])) is not None: out = q
            else:
                atom = bitvec.op("shr", r.expr(WIDE), bitvec.const(k, WIDE))
                FLOORS.setdefault(atom, (r, k))
                out = Poly.atom(atom)
    MEMO[key] = out
    return out


def folded(r):
    """(2^j a + P, j) when r = a + ⌊P / 2^j⌋, one floor atom with coefficient 1: then
    ⌊r / 2^k⌋ = ⌊(2^j a + P) / 2^(j+k)⌋, the form a division's multiply-high and shift take."""
    for m, c in r.terms.items():
        if c == 1 and len(m) == 1 and m[0] in FLOORS:
            p, j = FLOORS[m[0]]
            return (r - Poly.atom(m[0])).scale(1 << j) + p, j
    return None


def magic(r, k):
    """⌊(M·Q + c) / 2^k + A⌋ = ⌊Q / d⌋ + A, d = ⌈2^k / M⌉, when that is exact over Q's range [0, X]:
    with e = M·d - 2^k, (M·q + c) / 2^k = q / d + (e·q / d + c) / 2^k, which stays below the next
    multiple of 1/d while e·X + c·d < 2^k (Granlund and Montgomery's condition). The compiler's
    division by a constant d, x·M >> k. r's coefficients need only be M·Q's modulo 2^k, the
    integer polynomial A taking the rest: a split floor or a 32-bit product keeps them only
    modulo a power of two. M is r's coefficients' gcd or one of them."""
    c = r.terms.get((), 0)
    body = r - Poly.constant(c)
    if not body.terms or not 0 <= c < 1 << k: return None
    for m in unique([reduce(gcd, body.terms.values())] + sorted(set(body.terms.values()))):
        if (found := multiplier(body, c, m, k)) is not None: return found
    return None


def multiplier(body, c, m, k):
    """magic with multiplier m: ⌊Q / d⌋ + A, or None."""
    s = twos(m)
    m, k2 = m >> s, k - s
    if m < 3 or any(v % (1 << s) for v in body.terms.values()) or k2 <= 0 or c % (1 << s): return None
    inverse, full = pow(m, -1, 1 << k2), 1 << k2
    q = body.map(lambda v: bitvec.signed(((v >> s) * inverse) % full, k2))
    a = (body.map(lambda v: v >> s) - q.scale(m)).map(lambda v: v >> k2)
    lo, x = bounds(q)
    d = -(-full // m)
    e = m * d - full
    if lo < 0 or e < 0 or e * x + (c >> s) * d >= full: return None
    return division(q, d) + a


def division(q, d):
    """⌊q / d⌋ as a polynomial, q >= 0: a floor when d is a power of two, nested divisions and
    floors merged (⌊⌊P / D⌋ / d⌋ = ⌊P / (D·d)⌋), a constant when q's bounds decide it."""
    if not d & (d - 1): return floor(q, d.bit_length() - 1)
    lo, hi = bounds(q)
    if lo // d == hi // d: return Poly.constant(lo // d)
    (m, c), = q.terms.items() if len(q.terms) == 1 else ((((), 0),))
    if c == 1 and len(m) == 1 and (f := divisor(m[0])) is not None: return division(f[0], f[1] * d)
    atom = bitvec.op("udiv", q.expr(WIDE), bitvec.const(d, WIDE))
    DIVISIONS.setdefault(atom, (q, d))
    return Poly.atom(atom)


def bounds(p):
    """(lo, hi) with lo <= p <= hi. A truncation c (a - 2^k ⌊a / 2^k⌋) lies in c [0, 2^k)."""
    key = p.key(), MODE[0]
    if key in MEMO: return MEMO[key]
    terms, lo, hi = dict(p.terms), 0, 0
    for m, d in p.terms.items():
        if m not in terms or len(m) != 1 or (f := divisor(m[0])) is None: continue
        a, k = f
        if d % k or not (c := -(d // k)) or any(terms.get(n) != c * e for n, e in a.terms.items()): continue
        for n in list(a.terms) + [m]: del terms[n]
        lo, hi = lo + min(0, c * (k - 1)), hi + max(0, c * (k - 1))
    for m, c in terms.items():
        l, h = reduce(lambda x, a: product_bounds(x, atom_bounds(a)), m, (1, 1))
        lo, hi = lo + min(c * l, c * h), hi + max(c * l, c * h)
    MEMO[key] = lo, hi
    return lo, hi


def product_bounds(x, y):
    ends = [a * b for a in x for b in y]
    return min(ends), max(ends)


def atom_bounds(a):
    if (f := divisor(a)) is not None:
        lo, hi = bounds(f[0])
        lo, hi = lo // f[1], hi // f[1]
    else: lo, hi = span(a)
    if MODE[0] is not None and (r := dict(MODE[0]).get(a)): lo, hi = max(lo, r[0]), min(hi, r[1])
    return lo, hi


def assume(parts, target):
    """Record that the floor (q, r) equals `target` under readable's assumptions."""
    q, r = parts
    if len(r.terms) == 1 and (m := next(iter(r.terms))) and len(m) == 1 and r.terms[m] == 1 and m[0] in FLOORS:
        ASSUMED.setdefault(m[0], target - q)


def assumed(p, scope=()):
    """p under readable's assumptions: ASSUMED floor atoms replaced by their values, and floors
    and divisions rebuilt from their assumed operands with readable's ranges, so a division
    whose dividend is only bounded by the no-overflow assumption reads as one."""
    outer = MODE[0]
    if outer is None: MODE[0] = scope
    try: return p.substitute(under)
    finally: MODE[0] = outer


def ranges(e):
    """The ranges the assumed floors of single atoms in e's subterms' values give those atoms
    (readable assumes no subterm overflows), as a hashable memo key."""
    out, seen, todo = {}, set(), [a for x in subterms(e) for a in value(x).atoms()]
    while todo:
        if (a := todo.pop()) in seen or (f := divisor(a)) is None: continue
        seen.add(a)
        todo += f[0].atoms()
        b, k = FLOORS.get(a, (None, 0))
        if a in ASSUMED and len(b.terms) == 1 and len(x := next(iter(b.terms))) == 1 and b.terms[x] == 1 and (t := settled_floors(ASSUMED[a])).is_constant():
            t = t.terms.get((), 0)
            lo, hi = out.get(x[0], (t << k, ((t + 1) << k) - 1))
            out[x[0]] = max(lo, t << k), min(hi, ((t + 1) << k) - 1)
    return tuple(sorted(out.items(), key=lambda kv: atom_key(kv[0])))


def settled_floors(p):
    """p with ASSUMED atoms substituted until none is left (an assumed floor's value may name others)."""
    for _ in range(64):
        if not any(a in ASSUMED for a in p.atoms()): break
        p = p.substitute(ASSUMED.get)
    return p


def subterms(e):
    seen, stack = set(), [e]
    while stack:
        if not isinstance(x := stack.pop(), bitvec.Expr) or x in seen or x.op in ("const", "param"): continue
        seen.add(x)
        yield x
        stack += x.args


def under(a):
    key = a, MODE[0]
    if key not in REBUILT:
        REBUILT[key] = None
        if a in ASSUMED: out = assumed(ASSUMED[a])
        elif a in FLOORS: out = floor(assumed(FLOORS[a][0]), FLOORS[a][1])
        elif a in DIVISIONS: out = division(assumed(DIVISIONS[a][0]), DIVISIONS[a][1])
        else: out = None
        REBUILT[key] = None if out is not None and out.key() == Poly.atom(a).key() else out
    return REBUILT[key]


def trunc(p, w, hint=None):
    """p modulo 2^w: p - 2^w ⌊p / 2^w⌋. Without signed overflow the floor is (p - p's signed
    reading) / 2^w, p's signed reading being p with coefficients read in two's complement at w
    bits. The floors readable has already assumed are substituted first: an assumed-zero sign bit
    relates floors whose coefficients are 2^(w-1), which two's complement alone reads as negative
    though they cancel (`(sext(a - 1) << 31) >> 32`, an arithmetic shift by 1)."""
    parts = floor_parts(p, w, hint)
    settled = settled_floors(p)
    assume(parts, Poly({m: (c - s) >> w for m, c in settled.terms.items() if (s := bitvec.signed(c % (1 << w), w)) != c}))
    return p - sum(parts, ZERO).scale(1 << w)


def msb(p, w, hint=None):
    """The sign bit of p, a w-bit value: 0 under readable's assumptions."""
    parts = floor_parts(p, w - 1, hint)
    assume(parts, ZERO)
    return sum(parts, ZERO)


@cache
def value(e):
    """e's unsigned value as an integer polynomial (module docstring)."""
    w, a = e.w, e.args
    v = lambda i: value(a[i])
    sp = lambda i: span(a[i])
    k = bitvec.value(a[1]) if len(a) > 1 and isinstance(a[1], bitvec.Expr) and bitvec.is_const(a[1]) else None
    match e.op:
        case "const": return Poly.constant(a[0])
        case "add": return trunc(v(0) + v(1), w, plus(sp(0), sp(1)))
        case "sub": return trunc(v(0) - v(1), w, plus(sp(0), negated(sp(1))))
        case "neg": return trunc(-v(0), w, negated(sp(0)))
        case "mul": return trunc(v(0) * v(1), w, product_bounds(sp(0), sp(1)))
        case "not" | "xor" if (f := complemented(e)) is not None: return Poly.constant(f[1]) - value(f[0])
        case "shl" if k is not None: return trunc(v(0).scale(1 << k), w, (sp(0)[0] << k, sp(0)[1] << k)) if k < w else ZERO
        case "shr" if k is not None:
            base, j = shifted(a[0])
            return floor(value(base), k + j, span(base)) if j else floor(v(0), k, sp(0))
        case "sar" if k is not None:
            k = min(k, w - 1)
            return floor(v(0), k, sp(0)) + msb(v(0), w, sp(0)).scale((1 << w) - (1 << (w - k)))
        case "zext": return v(0)
        case "sext": return v(0) + msb(v(0), a[0].w, sp(0)).scale((1 << w) - (1 << a[0].w))
        case "extract" if a[2] == 0 and a[1] + 1 < a[0].w and not is_atom(value(a[0])):
            return trunc(value(a[0]), a[1] + 1, sp(0))   # a low slice of a result truncates it
        case "extract":
            x, hi, lo = a
            return floor(value(x), lo, sp(0)) - floor(value(x), hi + 1, sp(0)).scale(1 << (hi - lo + 1))
        case "concat":
            p, offset = ZERO, 0
            for part in reversed(a): p, offset = p + value(part).scale(1 << offset), offset + part.w
            return p
        case "ule" if bitvec.is_const(a[0]) and (p := carry(bitvec.value(a[0]), v(1), sp(1))) is not None: return p
        case "or" if disjoint(v(0), v(1), sp(0), sp(1)): return v(0) + v(1)
        case "and" if k is not None and w > 1:
            p = value(a[0])
            return sum((floor(p, lo, sp(0)).scale(1 << lo) - floor(p, hi + 1, sp(0)).scale(1 << (hi + 1)) for lo, hi in runs(k)), ZERO)
        case "and" if (passed := selected(a[0], a[1])) is not None: return value(passed)
    return Poly.atom(e)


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


def carry(c, s, hint):
    """[c <= s] as a polynomial when s's bounds decide it: a carry out of bit j is ⌊s / 2^j⌋ when
    s < 2^(j+1), and ⌊s / 2^j⌋ - ⌊s / 2^(j+1)⌋ when s < 3 * 2^j (IADD3's Pu beside Pv)."""
    lo, hi = bounds(s)
    lo, hi = max(lo, hint[0]), min(hi, hint[1])
    if hi < c: return ZERO
    if lo >= c: return Poly.constant(1)
    j = c.bit_length() - 1
    if c != 1 << j: return None
    if hi < 2 << j: return floor(s, j, hint)
    if hi < 3 << j: return floor(s, j, hint) - floor(s, j + 1, hint)
    return None


def low_zeros(e):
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


def low_ones(e):
    """Bits of e known one from bit 0 up."""
    match e.op:
        case "not": return low_zeros(e.args[0])
        case "or" if bitvec.is_const(e.args[1]): return twos(~bitvec.value(e.args[1]))
    return 0


def selected(x, y):
    """x & y as one operand when the other's known bits pass it through: x when x's set bits all
    lie where y is known one (`(64*k) & (t | ~63)`), y when y fits in x's known low ones
    (`~(64*k) & (t % 64)`). The two halves of LOP3's bit select (a & b) | (~a & c)."""
    for p, q in ((x, y), (y, x)):
        if (h := high_ones(q)) is not None and low_zeros(p) >= h: return p
        if span(q)[1] < 1 << low_ones(p): return q
    return None


def disjoint(x, y, sx, sy):
    """Whether x and y share no set bit, x | y being x + y: one's low zeros cover the other."""
    covers = lambda p, q, sq: (t := p.twos()) is None or min(bounds(q)[1], sq[1]) < 1 << t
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
        if len(m) != 1 or m[0] not in FLOORS: continue
        a, k = FLOORS[m[0]]
        bases = [(a, 0)] + [(Poly.atom(g), FLOORS[g][1]) for g in p.atoms()
                            if g in FLOORS and FLOORS[g][1] < k and FLOORS[g][0].key() == a.key()]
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
    that shrinks d, as sugared does for masks: Q = (Q % D) + D ⌊Q / D⌋."""
    for m, d in p.terms.items():
        if len(m) != 1 or m[0] not in DIVISIONS: continue
        q, k = DIVISIONS[m[0]]
        x = next((x for x in q.terms if x), None)
        if x is None or p.terms.get(x, 0) % q.terms[x]: continue
        c = p.terms.get(x, 0) // q.terms[x]
        if not c or any(p.terms.get(y, 0) != c * e for y, e in q.terms.items() if y) or abs(d + c * k) >= abs(d): continue
        rem = bitvec.op("urem", q.expr(WIDE), bitvec.const(k, WIDE))
        return sugared(p - q.scale(c) + Poly.atom(rem).scale(c) + Poly({m: c * k}))
    return regrouped(p)


def regrouped(p):
    """p with c ⌊(a + r) / 2^j⌋ + d ⌊a / 2^k⌋ (j <= k) written c ⌊((a & (2^k - 1)) + r) / 2^j⌋ +
    (d + c 2^(k-j)) ⌊a / 2^k⌋ where that shrinks d: the mask that floor splitting moved out of a
    shift, put back, since a = (a & (2^k - 1)) + 2^k ⌊a / 2^k⌋."""
    floors = [(m[0], p.terms[m]) for m in p.terms if len(m) == 1 and m[0] in FLOORS]
    for (g, c), (f, d) in product(floors, floors):
        (big, j), (a, k) = FLOORS[g], FLOORS[f]
        if g is f or j > k or abs(d + (c << (k - j))) >= abs(d): continue
        if any(big.terms.get(n) != e for n, e in a.terms.items() if n): continue
        r = big - a
        inner = bitvec.op("and", a.expr(WIDE), bitvec.const(bitvec.mask(k), WIDE)) + r.expr(WIDE)
        shifted = bitvec.op("shr", inner, bitvec.const(j, WIDE))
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
            body = "" if not m else "*".join(map(self.factor, m)) if len(m) > 1 or c != 1 or len(p.terms) > 1 else self.text(m[0])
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
            case "shr" if bitvec.is_const(a[1]): return f"{self.operand(a[0])} / {number(1 << bitvec.value(a[1]))}"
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


def ranged(c):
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
    reach = min(span(x)[1], bounds(readable(x))[1])   # display only, so readable's assumptions apply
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



