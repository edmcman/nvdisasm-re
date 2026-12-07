"""Polynomial normal forms of bitvec expressions.

`exact(e)` is a polynomial modulo 2^e.w over the atoms of e (add, sub, neg, not, mul and shifts
by constants are exact in modular arithmetic; concat and zero extensions are rewritten exactly
with carry atoms, below; anything else is an atom). `readable(e)` also
reads through zext, sext and low extracts and lowers defined operators: it is the integer value
of e assuming no intermediate result wraps around or changes sign.
"""
from functools import cache, reduce
from itertools import product
from sass.semantics import bitvec

TRANSPARENT = ("zext", "sext")


class Poly:
    """Sum of coefficient * monomial; a monomial is a sorted tuple of atom expressions."""
    __slots__ = ("terms", "modulus")

    def __init__(self, terms, modulus=None):
        reduce_ = (lambda c: c % modulus) if modulus else (lambda c: c)
        self.terms = {m: c for m, c in ((m, reduce_(c)) for m, c in terms.items()) if c}
        self.modulus = modulus

    @classmethod
    def constant(cls, c, modulus=None): return cls({(): c}, modulus)

    @classmethod
    def atom(cls, e, modulus=None): return cls({(e,): 1}, modulus)

    def __add__(self, o):
        terms = dict(self.terms)
        for m, c in o.terms.items(): terms[m] = terms.get(m, 0) + c
        return Poly(terms, self.modulus)

    def scale(self, k): return Poly({m: c * k for m, c in self.terms.items()}, self.modulus)

    def __neg__(self): return self.scale(-1)

    def __sub__(self, o): return self + -o

    def __mul__(self, o):
        terms = {}
        for (m, c), (n, d) in product(self.terms.items(), o.terms.items()):
            k = tuple(sorted(m + n, key=atom_key))
            terms[k] = terms.get(k, 0) + c * d
        return Poly(terms, self.modulus)

    def atoms(self): return {a for m in self.terms for a in m}

    def is_constant(self): return set(self.terms) <= {()}

    def twos(self):
        """The largest k with 2^k dividing every coefficient (None for 0)."""
        return min(((c & -c).bit_length() - 1 for c in self.terms.values()), default=None)

    def expr(self, w):
        """The polynomial as a w-bit bitvec expression (exact modulo 2^w if its atoms are w bits)."""
        term = lambda m, c: reduce(lambda x, a: x * bitvec.resize(a, w), m, bitvec.const(c, w))
        return reduce(lambda x, y: x + y, (term(m, c) for m, c in self.terms.items()), bitvec.const(0, w))

    def __str__(self):
        if not self.terms: return "0"
        signed = lambda c: c - self.modulus if self.modulus and c > self.modulus // 2 else c
        order = sorted(self.terms, key=lambda m: (not m, [atom_key(a) for a in m]))
        out = ""
        for m in order:
            c = signed(self.terms[m])
            body = "" if not m else "*".join(map(factor, m)) if len(m) > 1 or abs(c) != 1 or len(self.terms) > 1 else text(m[0])
            magnitude = str(abs(c)) if not body else body if abs(c) == 1 else f"{abs(c)}*{body}"
            out += (" - " if c < 0 else " + ") + magnitude if out else ("-" if c < 0 else "") + magnitude
        return out


def atom_key(e): return (e.op != "param", text(e))


def exact(e):
    """e as a polynomial modulo 2^e.w."""
    return normal(e, False, {})


@cache
def readable(e):
    """e as an integer polynomial, assuming no wraparound."""
    return normal(bitvec.lowered(e), True, {})


def normal(e, through, memo):
    if e in memo: return memo[e]
    m = None if through else 1 << e.w
    sub = lambda x: normal(x, through, memo)
    a = e.args
    constant = lambda x: bitvec.is_const(x) and bitvec.value(x) < e.w
    match e.op:
        case "const": p = Poly.constant(bitvec.signed(a[0], e.w) if through else a[0], m)
        case "add": p = sub(a[0]) + sub(a[1])
        case "sub": p = sub(a[0]) - sub(a[1])
        case "neg": p = -sub(a[0])
        case "not" if not through and e.w > 1: p = -sub(a[0]) - Poly.constant(1, m)
        case "mul": p = sub(a[0]) * sub(a[1])
        case "shl" if constant(a[1]): p = sub(a[0]).scale(1 << bitvec.value(a[1]))
        case "extract" if a[2] == 0 and (n := bitvec.narrowed(a[0], e.w)) is not e: p = sub(n)
        case op if through and op in TRANSPARENT: p = sub(a[0])
        case "extract" if through and a[2] == 0: p = sub(a[0])
        case "concat" if not through:
            p, offset = Poly.constant(0, m), 0
            for part in reversed(a): p, offset = p + sub(bitvec.zext(part, e.w)).scale(1 << offset), offset + part.w
        case "zext" if not through: p = widened(e, sub)
        case "concat" if through and (q := carry_free(e)) is not None:
            p = sum((reduce(lambda x, y: x * y, map(readable, mono), Poly.constant(bitvec.signed(c, e.w)))
                     for mono, c in q.terms.items()), Poly.constant(0))
        case "concat" if through:
            p, offset = Poly.constant(0), 0
            for part in reversed(a): p, offset = p + sub(part).scale(1 << offset), offset + part.w
        case "shr" | "sar" if through and constant(a[1]): p = shifted(e, sub(a[0]), bitvec.value(a[1]))
        case "and" if through and bitvec.is_const(a[1]): p = masked(e, sub(a[0]), bitvec.value(a[1]))
        case _: p = Poly.atom(e, m)
    memo[e] = p
    return p


# Carries. A value S splits into its bits and the carries above them:
# zext(S[hi:lo]) = (S >> lo) - 2^(hi-lo+1) (S >> hi+1) exactly, so zext(S[k-1:0]) = S - 2^k (S >> k). A carry-out predicate S >= 2^j is the carry S >> j
# when S < 2^(j+1), and (S >> j) - (S >> j+1) when S < 3 * 2^j (IADD3's Pu beside Pv). With
# both rewritten to the same atoms, a 64-bit pointer stepped by an IADD3 / IADD3.X pair is a
# 64-bit addition: {hi + c, S[31:0]} = 2^32 hi + S.

def carry_free(e):
    """e's exact polynomial when its carries cancel, else None."""
    q = exact(e)
    return None if any(carry(x) for x in q.atoms()) else q


def carry(e): return e.op == "shr" and bitvec.is_const(e.args[1]) and e.args[0].op == "add"


def carry_atom(s, j, m): return Poly.atom(bitvec.op("shr", s, bitvec.const(j, s.w)), m)


def widened(e, sub):
    """zext(x) to e.w as a polynomial modulo 2^e.w."""
    x, m = e.args[0], 1 << e.w
    match x.op:
        case "add" if x.w < e.w:   # zext(a + b) = zext(a) + zext(b) - 2^k ((zext(a) + zext(b)) >> k), as IMAD.X's high half
            s = bitvec.zext(x.args[0], e.w) + bitvec.zext(x.args[1], e.w)
            return sub(s) - carry_atom(s, x.w, m).scale(1 << x.w)
        case "extract" if x.args[0].w == e.w:   # zext(s[hi:lo]) = (s >> lo) - 2^(hi-lo+1) (s >> hi+1)
            s, hi, lo = x.args
            above = lambda j: Poly.constant(0, m) if j >= s.w else sub(s) if j == 0 else carry_atom(s, j, m)
            return above(lo) - above(hi + 1).scale(1 << (hi + 1 - lo))
        case "ule" if bitvec.is_const(x.args[0]) and x.args[1].w == e.w and x.args[1].op == "add":
            bound, s = bitvec.value(x.args[0]), x.args[1]
            j = bound.bit_length() - 1
            if bound == 1 << j and j > 0:
                if upper(s) < 2 << j: return carry_atom(s, j, m)
                if upper(s) < 3 << j: return carry_atom(s, j, m) - carry_atom(s, j + 1, m)
    return Poly.atom(e, m)


def upper(e):
    """An upper bound on e's unsigned value."""
    match e.op:
        case "const": return e.args[0]
        case "zext": return bitvec.mask(e.args[0].w)
        case "add": return min(upper(e.args[0]) + upper(e.args[1]), bitvec.mask(e.w))
    return bitvec.mask(e.w)


def shifted(e, p, k):
    """p >> k where p = 2^j q: floor(2^j q / 2^k) is q >> (k - j), exactly."""
    j = min(p.twos() or 0, k)
    if j == 0: return Poly.atom(e)
    q = Poly({m: c >> j for m, c in p.terms.items()})
    return q if j == k else Poly.atom(bitvec.op(e.op, q.expr(e.w), bitvec.const(k - j, e.args[1].w)))


def masked(e, p, mask):
    """p & mask where p = 2^j q and 2^j divides mask: 2^j (q & mask >> j), since p's low j bits are 0."""
    j = (p.twos() or 0)
    j = min(j, (mask & -mask).bit_length() - 1) if mask else j
    if j == 0: return Poly.atom(e)
    if mask >> j == 0 or mask % (1 << j): return Poly.atom(e)
    q = Poly({m: c >> j for m, c in p.terms.items()})
    return Poly.atom(bitvec.op("and", q.expr(e.w), bitvec.const(mask >> j, e.w))).scale(1 << j)


@cache
def text(e):
    """Readable text of an expression, with polynomial subterms normalized."""
    a = e.args
    match e.op:
        case "param": return a[0]
        case "const": return str(a[0]) if a[0] < 10 else hex(a[0])
        case "load": return f"{a[0]}[{readable(a[1])}]"
        case "ite": return f"({condition(a[0])} ? {readable(a[1])} : {readable(a[2])})"
        case "extract": return f"{operand(a[0])}[{a[1]}:{a[2]}]"
        case "concat": return "{" + ", ".join(str(readable(x)) for x in a) + "}"
        case "not": return f"~{operand(a[0])}"
        case op if op in bitvec.INFIX: return f"{operand(a[0])} {bitvec.INFIX[op]} {operand(a[1])}"
        case op:
            label = a[0] if op == "primitive" else op
            args = [x for x in (a[1:] if op == "primitive" else a) if isinstance(x, bitvec.Expr)]
            return f"{label}({', '.join(str(readable(x)) for x in args)})"


def operand(e):
    p = readable(e)
    s = str(p)
    (m, c), = p.terms.items() if len(p.terms) == 1 else (((None, None),))
    simple = not p.terms or m == () or (c == 1 and len(m) == 1 and m[0].op not in bitvec.INFIX)
    return s if simple and not s.startswith("-") else f"({s})"


def factor(a): return f"({text(a)})" if a.op in bitvec.INFIX else text(a)


@cache
def condition(c):
    """Readable text of a 1-bit condition."""
    match c.op:
        case "const": return "true" if c.args[0] else "false"
        case "and" if c.w == 1: return " && ".join(map(conjunct, conjuncts(c)))
        case "or" if c.w == 1: return " || ".join(map(conjunct, disjuncts(c)))
        case "not" if c.w == 1 and c.args[0].op in COMPLEMENT:
            return condition(bitvec.op(COMPLEMENT[c.args[0].op], *c.args[0].args, w=1))
        case "not" if c.w == 1 and c.args[0].op in FLIPPED:
            x, y = c.args[0].args
            return condition(bitvec.op(FLIPPED[c.args[0].op], y, x, w=1))
        case "not" if c.w == 1: return f"!{conjunct(c.args[0])}"
        case op if op in ("eq", "ne", "ult", "ule", "slt", "sle"):
            return f"{readable(c.args[0])} {bitvec.INFIX[op]} {readable(c.args[1])}"
    return str(readable(c))


def conjunct(c): return f"({condition(c)})" if c.op == "or" else condition(c)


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
    terms = unique(unique(x for x in conjuncts(c) if x is not TRUE) for c in conds if not bitvec.is_const(c, 0))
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
            out = [(k, bitvec.rebuilt(x, list(values))) for k, values in partial]
        if len(out) > cap: raise Overflow
        memo[x, known] = out
        return out

    try: return split(e, context)
    except Overflow: return [(context, e)]


class Overflow(Exception): pass



