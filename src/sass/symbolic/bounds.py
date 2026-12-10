"""Unbounded integer formulas for memory extents (not wrapping machine values)."""
from dataclasses import dataclass
from functools import reduce
from itertools import product
from math import prod


@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple

    def __add__(self, other): return add(self, expr(other))
    def __radd__(self, other): return add(expr(other), self)
    def __neg__(self): return mul(expr(-1), self)
    def __sub__(self, other): return self + -expr(other)
    def __rsub__(self, other): return expr(other) + -self
    def __mul__(self, other): return mul(self, expr(other))
    def __rmul__(self, other): return mul(expr(other), self)

    def evaluate(self, values):
        match self.op:
            case "const": return self.args[0]
            case "symbol": return values[self.args[0]]
            case "if":
                c, yes, no = self.args
                return (yes if c.evaluate(values) else no).evaluate(values)
        a = [x.evaluate(values) for x in self.args]
        match self.op:
            case "add": return sum(a)
            case "mul": return prod(a)
            case "min": return min(a)
            case "max": return max(a)
            case "floor": return a[0] // a[1]
            case "le": return int(a[0] <= a[1])
            case "lt": return int(a[0] < a[1])
            case "and": return int(all(a))
            case "or": return int(any(a))
        raise ValueError(self.op)

    def __str__(self):
        match self.op:
            case "const" | "symbol": return str(self.args[0])
            case "add": return " + ".join(map(str, self.args)).replace("+ -", "- ")
            case "mul":
                parts = [f"({x})" if x.op == "add" else str(x) for x in self.args]
                return "-" + "*".join(parts[1:]) if parts[0] == "-1" else "*".join(parts)
            case "floor": return f"floor(({self.args[0]}) / {self.args[1]})"
            case "if": return f"({self.args[0]} ? {self.args[1]} : {self.args[2]})"
            case "le" | "lt": return f"({self.args[0]} {'<=' if self.op == 'le' else '<'} {self.args[1]})"
            case "and" | "or": return "(" + (" && " if self.op == "and" else " || ").join(map(str, self.args)) + ")"
            case _: return f"{self.op}({', '.join(map(str, self.args))})"


def expr(x): return x if isinstance(x, Expr) else Expr("const", (int(x),))
def symbol(name): return Expr("symbol", (name,))
def constant(x): return x.args[0] if x.op == "const" else None
def key(x): return x.op, tuple(key(a) if isinstance(a, Expr) else str(a) for a in x.args)


def add(*xs):
    terms = {}
    for x in xs:
        for y in x.args if x.op == "add" else (x,):
            c, factors = (y.args[0].args[0], y.args[1:]) if y.op == "mul" and y.args[0].op == "const" else (1, (y,))
            if y.op == "const": c, factors = y.args[0], ()
            terms[factors] = terms.get(factors, 0) + c
    out = sorted((mul(expr(c), *f) for f, c in terms.items() if c), key=key)
    return expr(0) if not out else out[0] if len(out) == 1 else Expr("add", tuple(out))


def mul(*xs):
    if any(x.op == "add" for x in xs):
        return add(*(mul(*ys) for ys in product(*(x.args if x.op == "add" else (x,) for x in xs))))
    c, out = 1, []
    for x in xs:
        for y in x.args if x.op == "mul" else (x,):
            if y.op == "const": c *= y.args[0]
            else: out.append(y)
    if not c: return expr(0)
    out.sort(key=key)
    if c != 1 or not out: out.insert(0, expr(c))
    return out[0] if len(out) == 1 else Expr("mul", tuple(out))


def lower(x):
    match x.op:
        case "const": return x.args[0]
        case "symbol": return int(x.args[0].startswith(("ntid.", "nctaid.")))
        case "if":
            a, b = lower(x.args[1]), lower(x.args[2])
            return None if a is None or b is None else min(a, b)
        case "floor":
            a, d = lower(x.args[0]), constant(x.args[1])
            return a // d if a is not None and d is not None and d > 0 else None
    values = [lower(a) for a in x.args]
    match x.op:
        case "max": return max((a for a in values if a is not None), default=None)
        case "add" if all(a is not None for a in values): return sum(values)
        case "mul" if all(a is not None and a >= 0 for a in values): return prod(values)
        case "min" if all(a is not None for a in values): return min(values)
    return None


def nonnegative(x): return (v := lower(x)) is not None and v >= 0


def extremum(op, *xs):
    out = list(dict.fromkeys(y for x in xs for y in (x.args if x.op == op else (x,))))
    keep = []
    for x in out:
        if any(y != x and nonnegative((x - y) if op == "min" else (y - x)) for y in out): continue
        keep.append(x)
    out = sorted(keep, key=key)
    return out[0] if len(out) == 1 else Expr(op, tuple(out))


def minimum(*xs): return extremum("min", *map(expr, xs))
def maximum(*xs): return extremum("max", *map(expr, xs))


def floor(x, d):
    if (v := constant(x)) is not None: return expr(v // d)
    if d == 1: return x
    return Expr("floor", (x, expr(d)))


def compare(op, a, b):
    a, b = expr(a), expr(b)
    if a == b: return expr(op == "le")
    if (x := constant(a)) is not None and (y := constant(b)) is not None: return expr(x <= y if op == "le" else x < y)
    if nonnegative(b - a - int(op == "lt")): return expr(1)
    if nonnegative(a - b - int(op == "le")): return expr(0)
    if b.op in ("min", "max"): return boolean("and" if b.op == "min" else "or", *(compare(op, a, x) for x in b.args))
    if a.op in ("min", "max"): return boolean("or" if a.op == "min" else "and", *(compare(op, x, b) for x in a.args))
    return Expr(op, (a, b))


def boolean(op, *xs):
    neutral = int(op == "and")
    xs = tuple(dict.fromkeys(y for x in xs for y in (x.args if x.op == op else (x,))))
    if any(constant(x) == 1 - neutral for x in xs): return expr(1 - neutral)
    xs = tuple(x for x in xs if constant(x) != neutral)
    return expr(neutral) if not xs else xs[0] if len(xs) == 1 else Expr(op, xs)


def when(c, yes, no=0):
    yes, no = expr(yes), expr(no)
    if yes == no: return yes
    if (v := constant(c)) is not None: return yes if v else no
    return Expr("if", (c, yes, no))


@dataclass(frozen=True)
class Interval:
    lo: Expr
    hi: Expr

    @classmethod
    def point(cls, x): return cls(expr(x), expr(x))

    def __add__(self, other): return Interval(self.lo + other.lo, self.hi + other.hi)

    def scale(self, c):
        return Interval(c * self.lo, c * self.hi) if c >= 0 else Interval(c * self.hi, c * self.lo)

    def __mul__(self, other):
        if nonnegative(self.lo) and nonnegative(other.lo): return Interval(self.lo * other.lo, self.hi * other.hi)
        ends = [a * b for a in (self.lo, self.hi) for b in (other.lo, other.hi)]
        return Interval(minimum(*ends), maximum(*ends))


def summed(xs): return reduce(lambda x, y: x + y, xs, Interval.point(0))
