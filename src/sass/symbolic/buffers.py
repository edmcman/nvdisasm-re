"""Per-pointer memory requirements under normal.readable's integer assumptions."""
from collections import Counter
from dataclasses import dataclass
from functools import reduce
from itertools import product
from math import gcd, prod
from sass.decode import cubin
from sass.semantics import bitvec
from sass.symbolic import bounds, execute, normal
from sass.symbolic.inputs import LIMITS, input_bits, pointer_fields

ASSUMPTIONS = ("readable integer arithmetic: no signed overflow and nonnegative input/index values",
               "positive launch dimensions within cubin and hardware limits; valid loop summaries")


class Unknown(Exception): pass


@dataclass(frozen=True)
class Buffer:
    pointer: str
    min_offset: bounds.Expr | None
    end_offset: bounds.Expr | None
    status: str
    sites: tuple
    reasons: tuple = ()
    partial: tuple = ()

    @property
    def bytes(self): return None if self.end_offset is None else bounds.maximum(0, self.end_offset)

    @property
    def preceding_bytes(self): return None if self.min_offset is None else bounds.maximum(0, -self.min_offset)

    def json(self):
        return dict(pointer=self.pointer, min_offset=None if self.min_offset is None else str(self.min_offset),
                    end_offset=None if self.end_offset is None else str(self.end_offset),
                    bytes=None if self.bytes is None else str(self.bytes),
                    preceding_bytes=None if self.preceding_bytes is None else str(self.preceding_bytes),
                    status=self.status, sites=list(self.sites), reasons=list(self.reasons),
                    partial=None if not self.partial else dict(min_offset=str(self.partial[0]), end_offset=str(self.partial[1])))


@dataclass(frozen=True)
class Analysis:
    kernel: str
    buffers: tuple
    assumptions: tuple = ASSUMPTIONS
    unresolved: tuple = ()
    loops: tuple = ()

    def json(self):
        return dict(kernel=self.kernel, buffers=[b.json() for b in self.buffers], assumptions=list(self.assumptions),
                    unresolved=list(self.unresolved), loops=list(self.loops))


def quantified(e):
    return {p.args[0] for p in bitvec.leaves(e) if p.op == "param" and p.args[0].startswith(("tid.", "ctaid.", "i."))}


def poly_variables(p): return set().union(*(quantified(a) for a in p.atoms())) if p.terms else set()


def scalar(e):
    if (f := input_bits(e)) and f[0].startswith(("arg", "ntid.", "nctaid.", "n.")):
        return bounds.symbol(normal.PLAIN.text(e))
    return None


def divided_terms(p, q):
    """Extract complete multiples of a guarded index, retaining the rest unchanged."""
    lead = max(q.terms, key=lambda m: (len(m), tuple(normal.order_key(a) for a in m)))
    rest, quotient = dict(p.terms), normal.ZERO
    for m in list(p.terms):
        remaining = Counter(m) - Counter(lead)
        if Counter(lead) - Counter(m): continue
        c = rest.get(m, 0)
        if not c or c % q.terms[lead]: continue
        factor = normal.Poly({tuple(sorted(remaining.elements(), key=normal.order_key)): c // q.terms[lead]})
        part = q * factor
        if any(rest.get(n, 0) * d <= 0 or abs(rest.get(n, 0)) < abs(d) for n, d in part.terms.items()): continue
        quotient += factor
        rest = (normal.Poly(rest) - part).terms
    return quotient, normal.Poly(rest)


def alternatives(c, cap=16):
    c = normal.tidy(c)
    if c.op in ("ult", "ule") and (r := normal.ranged(c)) is not None: return alternatives(r, cap)
    match c.op:
        case "or":
            out = [p for a in c.args for p in alternatives(a, cap)]
        case "and":
            parts = [alternatives(a, cap) for a in c.args]
            if prod(map(len, parts)) > cap: return [(c,)]
            out = [tuple(x for group in parts for x in group) for parts in product(*parts)]
        case _: return [(c,)]
    return out if len(out) <= cap else [(c,)]


def coordinate(e):
    width = None
    if e.op == "and" and bitvec.is_const(e.args[1]):
        mask = bitvec.value(e.args[1])
        if not mask or mask & (mask + 1): return None
        e, width = e.args[0], mask.bit_length()
    p, lo = normal.floor_of(e) or (normal.polynomial(e), 0)
    if len(p.terms) != 1: return None
    (m, c), = p.terms.items()
    if c != 1 or len(m) != 1 or m[0].op != "param" or not quantified(m[0]): return None
    return m[0], lo, None if width is None else lo + width


class Coordinates:
    def __init__(self, polynomials):
        self.expanded = {}
        self.atoms = {field: a for p in polynomials for a in p.atoms() if (field := coordinate(a))}
        self.cuts = {}
        for root, lo, hi in self.atoms:
            self.cuts.setdefault(root, {0}).update(x for x in (lo, hi) if x is not None)
        self.cuts = {root: sorted(cuts) for root, cuts in self.cuts.items() if len(cuts) > 1}

    def atom(self, root, lo, hi):
        if (a := self.atoms.get((root, lo, hi))) is not None: return a
        e = normal.Poly.atom(root).expr(normal.WIDE)
        if lo: e = bitvec.op("sar", e, bitvec.const(lo, normal.WIDE))
        return e if hi is None else bitvec.op("and", e, bitvec.const(bitvec.mask(hi - lo), normal.WIDE))

    def expand(self, p):
        if not self.cuts: return p
        key = p.key()
        if key in self.expanded: return self.expanded[key]
        def replace(a):
            field = coordinate(a)
            if field is None: return None
            root, lo, hi = field
            cuts = [lo, *(k for k in self.cuts.get(root, ()) if k > lo and (hi is None or k < hi)), hi]
            if len(cuts) == 2: return None
            return sum((normal.Poly.atom(self.atom(root, l, h)).scale(1 << (l - lo))
                        for l, h in zip(cuts, cuts[1:])), normal.ZERO)
        self.expanded[key] = result = p.substitute(replace)
        return result


class Domain:
    def __init__(self, dimensions, trips, loops, guards):
        self.dimensions, self.trips, self.loops = dimensions, trips, loops
        self.constraints, self.conditions, self.reasons = [], [], set()
        self.exact, self.active = True, bounds.expr(1)
        self.cache = {}
        self.coordinates = Coordinates(())
        for c in guards: self.restrict(c)
        self.coordinates = Coordinates(q for q, _, _ in self.constraints)
        if self.coordinates.cuts:
            self.constraints = [(self.coordinates.expand(q), lo, hi) for q, lo, hi in self.constraints]
            self.cache.clear()
            self.conservative("coordinate digits may have correlated ranges")

    def conservative(self, reason):
        self.exact = False
        self.reasons.add(reason)

    def restrict(self, c):
        if c is normal.TRUE: return
        if c is normal.FALSE:
            self.active = bounds.expr(0)
            return
        if c.op not in ("ult", "ule", "slt", "sle", "eq", "ne"):
            self.conservative("guard not fully resolved")
            return
        p = normal.readable(c.args[0]) - normal.readable(c.args[1])
        op = c.op
        if op == "ne":
            try: r = self.polynomial(p, ())
            except Unknown:
                self.conservative("data-dependent guard")
                return
            if bounds.nonnegative(r.lo): p = -p
            elif not bounds.nonnegative(-r.hi):
                self.conservative("inequality guard may leave holes")
                return
            op = "slt"
        dynamic = normal.Poly({m: v for m, v in p.terms.items() if any(quantified(a) for a in m)})
        fixed = p - dynamic
        if not dynamic.terms:
            try:
                x = self.polynomial(fixed, ()).lo
                cond = bounds.compare("lt" if op in ("ult", "slt") else "le", x, 0)
                if op == "eq": cond = bounds.boolean("and", cond, bounds.compare("le", -x, 0))
                self.conditions.append(cond)
            except Unknown: self.conservative("data-dependent guard")
            return
        sign = next(iter(sorted(dynamic.terms.items(), key=lambda t: tuple(normal.order_key(a) for a in t[0]))))[1]
        d = reduce(gcd, map(abs, dynamic.terms.values()))
        direction = 1 if sign > 0 else -1
        q = dynamic.map(lambda v: v // (direction * d))
        try: rhs = self.polynomial(-fixed, ()).lo - int(op in ("ult", "slt"))
        except Unknown:
            self.conservative("guard bound depends on an unknown value")
            return
        if direction > 0: lo, hi = None, bounds.floor(rhs, d)
        else: lo, hi = -bounds.floor(rhs, d), None
        if op == "eq":
            self.conservative("equality guard may impose divisibility")
            if direction > 0: lo = -bounds.floor(-rhs, d)
            else: hi = bounds.floor(-rhs, d)
        self.constraints.append((q, lo, hi))
        if len(q.terms) != 1 or any(len(m) != 1 or v != 1 or next(iter(m)).op != "param" for m, v in q.terms.items()):
            self.conservative("guarded tiled indices may have correlated or sparse ranges")

    def variable(self, e):
        n = e.args[0]
        match n:
            case _ if n.startswith("tid."):
                hi = self.dimensions["ntid." + n[-1]] - 1
            case _ if n.startswith("ctaid."):
                hi = self.dimensions["nctaid." + n[-1]] - 1
            case _ if n.startswith("i."):
                h = int(n[2:], 16)
                if h not in self.loops: raise Unknown(f"iteration {n} outside recorded loop domain")
                t = self.trips[h]
                if t.n is not None and poly_variables(t.n): self.conservative("loop trip count depends on indices")
                hi = self.polynomial(t.n, ()).hi - 1 if t.n is not None else bounds.symbol(f"n.{h:#x}") - 1
                if t.n is None: self.conservative(f"unsolved trip count n.{h:#x}")
            case _: raise Unknown(f"unresolved address input {n}")
        return bounds.Interval(bounds.expr(0), hi)

    def atom(self, e, constraints):
        if e.op == "param" and e.args[0] in self.dimensions: return bounds.Interval.point(self.dimensions[e.args[0]])
        if (s := scalar(e)) is not None: return bounds.Interval.point(s)
        if e.op == "param": return self.variable(e)
        if e.op == "const": return bounds.Interval.point(bitvec.value(e))
        if self.coordinates.cuts and (field := coordinate(e)) is not None:
            root, lo, hi = field
            r = self.variable(root)
            r = bounds.Interval(bounds.floor(r.lo, 1 << lo), bounds.floor(r.hi, 1 << lo))
            return r if hi is None else self.remainder(r, bitvec.mask(hi - lo))
        if (f := normal.divisor(e)) is not None:
            p, d = f
            r = self.polynomial(p, constraints)
            return bounds.Interval(bounds.floor(r.lo, d), bounds.floor(r.hi, d))
        match e.op:
            case "zext" | "sext": return self.atom(e.args[0], constraints)
            case "and" if bitvec.is_const(e.args[1]) and not (bitvec.value(e.args[1]) & (bitvec.value(e.args[1]) + 1)):
                return self.remainder(self.polynomial(normal.readable(e.args[0]), constraints), bitvec.value(e.args[1]))
            case "udiv" if bitvec.is_const(e.args[1]) and bitvec.value(e.args[1]):
                d = bitvec.value(e.args[1])
                r = self.polynomial(normal.readable(e.args[0]), constraints)
                return bounds.Interval(bounds.floor(r.lo, d), bounds.floor(r.hi, d))
        raise Unknown(f"unsupported address term {normal.PLAIN.text(e)}")

    def remainder(self, r, mask):
        lo, hi = bounds.constant(r.lo), bounds.constant(r.hi)
        if lo is not None and hi is not None and lo // (mask + 1) == hi // (mask + 1):
            return bounds.Interval(bounds.expr(lo % (mask + 1)), bounds.expr(hi % (mask + 1)))
        self.conservative("remainder extrema may be correlated")
        return bounds.Interval(bounds.expr(0), bounds.minimum(mask, r.hi))

    def polynomial(self, p, constraints=None):
        p = self.coordinates.expand(p)
        constraints = tuple(self.constraints) if constraints is None else constraints
        cache_key = p.key(), tuple((q.key(), lo, hi) for q, lo, hi in constraints)
        if cache_key in self.cache: return self.cache[cache_key]
        result = self.range_polynomial(p, constraints)
        self.cache[cache_key] = result
        return result

    def range_polynomial(self, p, constraints):
        for k, (q, lo, hi) in enumerate(constraints):
            quotient, rest = divided_terms(p, q)
            if not quotient.terms: continue
            others = constraints[:k] + constraints[k + 1:]
            r = self.polynomial(q, others)
            r = bounds.Interval(r.lo if lo is None else bounds.maximum(r.lo, lo), r.hi if hi is None else bounds.minimum(r.hi, hi))
            self.conditions.append(bounds.compare("le", r.lo, r.hi))
            factors = [poly_variables(q), poly_variables(quotient), poly_variables(rest)]
            if any(a & b for a, b in ((factors[0], factors[1]), (factors[0] | factors[1], factors[2]))):
                self.conservative("correlated index extrema")
            return r * self.polynomial(quotient, others) + self.polynomial(rest, others)
        seen, parts = set(), []
        for m, c in p.terms.items():
            deps = [quantified(a) for a in m]
            current = set().union(*deps) if deps else set()
            if seen & current or sum(map(len, deps)) != len(current): self.conservative("correlated index extrema")
            seen |= current
            r = reduce(lambda a, b: a * b, (self.atom(a, constraints) for a in m), bounds.Interval.point(1))
            parts.append(r.scale(c))
        return bounds.summed(parts)

    def finish(self):
        for q, lo, hi in self.constraints:
            r = self.polynomial(q, ())
            self.conditions.append(bounds.compare("le", r.lo if lo is None else bounds.maximum(r.lo, lo),
                                                  r.hi if hi is None else bounds.minimum(r.hi, hi)))
        for n in self.loops:
            t = self.trips[n]
            count = self.polynomial(t.n, ()).hi if t.n is not None else bounds.symbol(f"n.{n:#x}")
            self.conditions.append(bounds.compare("lt", 0, count))
        return bounds.boolean("and", self.active, *self.conditions)


def dimensions(image, block, grid):
    required = image.get("required_threads")
    for label, values, limits in (("block", block, (1024,) * 3), ("grid", grid, (LIMITS["ctaid." + a] for a in "xyz"))):
        if values is not None and (len(values) != 3 or any(type(v) is not int or not 1 <= v <= limit for v, limit in zip(values, limits))):
            raise ValueError(f"invalid {label} dimensions")
    if block is not None:
        if prod(block) > min(1024, prod(image.get("max_threads") or (1024,))): raise ValueError("block exceeds thread limit")
        if required is not None and tuple(block) != tuple(required): raise ValueError("block differs from required dimensions")
    block = required if block is None else block
    return {f"{prefix}.{a}": bounds.symbol(f"{prefix}.{a}") if values is None else bounds.expr(values[i])
            for prefix, values in (("ntid", block), ("nctaid", grid)) for i, a in enumerate("xyz")}


def analyze(data, name, *, block=None, grid=None):
    image = cubin.kernel_image(data, name)
    dims = dimensions(image, block, grid)
    try: accesses, trips = execute.analysis(data, name)
    except execute.Unsupported as e: return Analysis(name, (), unresolved=(str(e),))
    roots = pointer_fields(accesses)
    grouped, unresolved = {}, []
    solve = execute.counted(trips)
    trip_map = {t.header: t for t in trips}
    for a in accesses:
        if a.space != "ram": continue
        for c, address in normal.cases(a.address, a.condition):
            p = normal.readable(solve(address))
            candidates = [m[0] for m, v in p.terms.items() if v == 1 and len(m) == 1
                          and (f := input_bits(m[0])) and f[:2] in roots and f[2] - f[1] == 63]
            if len(candidates) != 1:
                unresolved.append(f"{a.pc:#x}: ambiguous or unrecognized pointer base")
                continue
            root, = candidates
            label = normal.PLAIN.text(root)
            group = grouped.setdefault(label, dict(sites=set(), ranges=[], reasons=set(), exact=True, unknown=False))
            group["sites"].add(a.pc)
            offset = p - normal.Poly.atom(root)
            if any((f := input_bits(atom)) and f[:2] in roots and f[2] - f[1] == 63 for atom in offset.atoms()):
                group["unknown"] = True
                group["reasons"].add("address combines pointer bases")
                continue
            for guards in alternatives(solve(c)):
                domain = Domain(dims, trip_map, a.loops, guards)
                try:
                    r = domain.polynomial(offset)
                    active = domain.finish()
                    group["ranges"].append((active, r.lo, r.hi + (a.width + 7) // 8))
                    group["exact"] &= domain.exact
                    group["reasons"] |= domain.reasons
                except Unknown as e:
                    group["unknown"] = True
                    group["reasons"].add(f"{a.pc:#x}: {e}")
    out = []
    for label, g in sorted(grouped.items()):
        if unresolved:
            g["unknown"] = True
            g["reasons"].add("unattributed global accesses may reference this buffer")
        ranges = [(c, lo, hi) for c, lo, hi in g["ranges"] if bounds.constant(c) != 0]
        if not ranges: lo = hi = bounds.expr(0)
        else:
            # Inactive alternatives contribute no bytes; zero in the minimum is conservative
            # unless an unconditional access already establishes the minimum.
            lo = bounds.minimum(*(bounds.when(c, l) for c, l, _ in ranges))
            hi = bounds.maximum(*(bounds.when(c, h) for c, _, h in ranges))
            if len(ranges) > 1 and any(bounds.constant(c) is None for c, _, _ in ranges):
                g["exact"] = False
                g["reasons"].add("conditional access union bounded conservatively")
        out.append(Buffer(label, None if g["unknown"] else lo, None if g["unknown"] else hi,
                          "unknown" if g["unknown"] else "exact" if g["exact"] else "upper_bound",
                          tuple(sorted(g["sites"])), tuple(sorted(g["reasons"])),
                          (lo, hi) if g["unknown"] and ranges else ()))
    loops = tuple(dict(header=t.header, trips=str(t.n) if t.n is not None else f"n.{t.header:#x}",
                       condition=normal.condition(t.back)) for t in trips)
    return Analysis(name, tuple(out), unresolved=tuple(unresolved), loops=loops)
