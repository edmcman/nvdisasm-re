from dataclasses import dataclass
from math import gcd, lcm

from access_relations import Atom, Polynomial, signed


@dataclass(frozen=True)
class Interval:
    lower: int
    upper: int

    def __post_init__(self):
        if self.lower > self.upper: raise ValueError(f"empty interval [{self.lower}, {self.upper}]")

    def __add__(self, other): return Interval(self.lower + other.lower, self.upper + other.upper)

    def __mul__(self, other):
        values = [a * b for a in (self.lower, self.upper) for b in (other.lower, other.upper)]
        return Interval(min(values), max(values))

    def intersect(self, other): return Interval(max(self.lower, other.lower), min(self.upper, other.upper))
    def report(self): return [self.lower, self.upper]

    def modulo(self, width):
        modulus = 1 << width
        if self.lower // modulus != self.upper // modulus: return Interval(0, modulus - 1)
        return Interval(self.lower % modulus, self.upper % modulus)

    def signed(self, width):
        midpoint, modulus = 1 << (width - 1), 1 << width
        if self.upper < midpoint: return self
        if self.lower >= midpoint: return self + Interval(-modulus, -modulus)
        return Interval(-midpoint, midpoint - 1)


def input_view(term):
    match term:
        case Atom("input", width, (name,)): return f"{name}:{width}"
        case Atom("extract", width, (Polynomial(_, (((Atom("input", _, (name,)),), 1),)), _, lo)) if name.startswith("cb") and lo % 8 == 0:
            return f"cb{int(name[2:], 16) + lo // 8:x}:{width}"
        case _: return None


class Infeasible(Exception):
    pass


@dataclass(frozen=True)
class WordRange:
    interval: Interval
    modulus: int = 1
    residue: int = 0
    zero: int = 0
    one: int = 0

    @staticmethod
    def full(width): return WordRange(Interval(0, (1 << width) - 1))

    @staticmethod
    def constant(value, width):
        value %= 1 << width
        return WordRange(Interval(value, value), 0, value, ((1 << width) - 1) ^ value, value)

    def normalize(self, width):
        mask = (1 << width) - 1
        zero, one = self.zero & mask, self.one & mask
        changing = (1 << (self.interval.lower ^ self.interval.upper).bit_length()) - 1
        fixed = mask ^ changing
        zero |= fixed & ~self.interval.lower
        one |= fixed & self.interval.lower
        alignment = ((self.modulus & -self.modulus) - 1) & mask if self.modulus else mask
        zero |= alignment & ~self.residue
        one |= alignment & self.residue
        if zero & one: return None
        fixed = zero | one
        modulus = (fixed + 1) & ~fixed
        return WordRange(self.interval, self.modulus, self.residue, zero, one).meet(
            WordRange(Interval(one, mask ^ zero), modulus, one % modulus, zero, one))

    def join(self, other):
        return WordRange(Interval(min(self.interval.lower, other.interval.lower), max(self.interval.upper, other.interval.upper)),
                         gcd(self.modulus, other.modulus, self.residue - other.residue), self.residue,
                         self.zero & other.zero, self.one & other.one)

    def restrict(self, interval):
        lower, upper = max(self.interval.lower, interval.lower), min(self.interval.upper, interval.upper)
        if self.modulus:
            lower += (self.residue - lower) % self.modulus
            upper -= (upper - self.residue) % self.modulus
        elif not lower <= self.residue <= upper: return None
        if lower > upper: return None
        if lower == upper and (lower & self.zero or lower & self.one != self.one): return None
        return WordRange(Interval(lower, upper), self.modulus, self.residue, self.zero, self.one)

    def meet(self, other):
        modulus, residue = self.modulus, self.residue
        match modulus, other.modulus:
            case 0, 0:
                if residue != other.residue: return None
            case 0, _:
                if (residue - other.residue) % other.modulus: return None
            case _, 0: return other.meet(self)
            case _:
                divisor = gcd(modulus, other.modulus)
                if (other.residue - residue) % divisor: return None
                multiple = other.modulus // divisor
                step = ((other.residue - residue) // divisor * pow(modulus // divisor, -1, multiple)) % multiple if multiple > 1 else 0
                residue += modulus * step
                modulus = lcm(modulus, other.modulus)
                residue %= modulus
        zero, one = self.zero | other.zero, self.one | other.one
        if zero & one: return None
        return WordRange(self.interval, modulus, residue, zero, one).restrict(other.interval)

    def contains(self, other):
        if other.interval.lower == other.interval.upper:
            value = other.interval.lower
            return (self.interval.lower <= value <= self.interval.upper
                    and (value == self.residue if not self.modulus else (value - self.residue) % self.modulus == 0)
                    and not value & self.zero and value & self.one == self.one)
        return (self.interval.lower <= other.interval.lower <= other.interval.upper <= self.interval.upper
                and (other.modulus == 0 and other.residue == self.residue if not self.modulus else
                     other.modulus % self.modulus == 0 and (other.residue - self.residue) % self.modulus == 0)
                and self.zero & other.zero == self.zero and self.one & other.one == self.one)

    def add(self, other, width):
        modulus = gcd(self.modulus, other.modulus, 1 << width)
        return WordRange((self.interval + other.interval).modulo(width), modulus,
                         (self.residue + other.residue) % (modulus or (1 << width))).normalize(width)

    def multiply(self, other, width):
        modulus = gcd(self.modulus * other.modulus, self.modulus * other.residue,
                      other.modulus * self.residue, 1 << width)
        return WordRange((self.interval * other.interval).modulo(width), modulus,
                         (self.residue * other.residue) % (modulus or (1 << width))).normalize(width)

    def scale(self, coefficient, width):
        modulus = gcd(abs(coefficient) * self.modulus, 1 << width)
        return WordRange((self.interval * Interval(coefficient, coefficient)).modulo(width), modulus,
                         self.residue * coefficient % (modulus or (1 << width))).normalize(width)


def transfer(term, word):
    width, mask = term.width, (1 << term.width) - 1
    match term:
        case Polynomial(_, terms):
            if len(terms) == 1 and len(terms[0][0]) == 1 and terms[0][1] == 1:
                return word(terms[0][0][0])
            for factors, coefficient in terms:
                if len(factors) != 1 or signed(coefficient, width) != -1 or factors[0].operation != "and": continue
                for source, bits in (factors[0].arguments, factors[0].arguments[::-1]):
                    constant = bits.constant_value()
                    if constant is None or constant & (constant + 1) or term != source - Polynomial.atom(factors[0]): continue
                    original = word(source)
                    return WordRange(Interval(original.interval.lower & ~constant, original.interval.upper & ~constant),
                                     constant + 1, 0).normalize(width)
            result, interval = WordRange.constant(0, width), Interval(0, 0)
            for factors, coefficient in terms:
                product = WordRange.constant(1, width)
                bounds = Interval(signed(coefficient, width), signed(coefficient, width))
                for atom in factors:
                    domain = word(atom)
                    product = product.multiply(domain, width)
                    bounds = bounds * domain.interval
                result = result.add(product.scale(signed(coefficient, width), width), width)
                interval = interval + bounds
            return WordRange(interval.modulo(width), result.modulus, result.residue).normalize(width)
        case Atom("and" | "or" | "xor" as op, _, (left, right)):
            a, b = word(left), word(right)
            match op:
                case "and": zero, one = a.zero | b.zero, a.one & b.one
                case "or": zero, one = a.zero & b.zero, a.one | b.one
                case "xor": zero, one = (a.zero & b.zero) | (a.one & b.one), (a.zero & b.one) | (a.one & b.zero)
            upper = min(a.interval.upper, b.interval.upper, mask ^ zero) if op == "and" else mask ^ zero
            return WordRange(Interval(one, upper), zero=zero, one=one).normalize(width)
        case Atom("not", _, (source,)):
            a = word(source)
            return WordRange(Interval(mask - a.interval.upper, mask - a.interval.lower), zero=a.one, one=a.zero).normalize(width)
        case Atom("shl" | "shr" | "sar" as op, _, (source, amount)):
            a, shifts = word(source), word(amount).interval
            values = []
            for shift in range(shifts.lower, min(shifts.upper, width - 1) + 1):
                match op:
                    case "shl":
                        result = a.scale(1 << shift, width)
                        result = WordRange(result.interval, result.modulus, result.residue,
                                           ((a.zero << shift) | ((1 << shift) - 1)) & mask, (a.one << shift) & mask)
                    case "shr":
                        result = WordRange(Interval(a.interval.lower >> shift, a.interval.upper >> shift),
                                           zero=(a.zero >> shift) | (mask ^ (mask >> shift)), one=a.one >> shift)
                    case "sar":
                        interval = a.interval.signed(width)
                        result = WordRange(Interval(interval.lower >> shift, interval.upper >> shift).modulo(width))
                values.append(result.normalize(width))
            if shifts.upper >= width:
                values.append(WordRange.constant(0, width) if op != "sar" else
                              WordRange(Interval(-1, 0).modulo(width)) if a.interval.lower < 1 << (width - 1) <= a.interval.upper else
                              WordRange.constant(mask if a.interval.lower >= 1 << (width - 1) else 0, width))
            result = values[0]
            for other in values[1:]: result = result.join(other)
            return result.normalize(width)
        case Atom("extract", _, (source, _, lo)):
            a = word(source)
            return WordRange(Interval(a.interval.lower >> lo, a.interval.upper >> lo).modulo(width),
                             zero=(a.zero >> lo) & mask, one=(a.one >> lo) & mask).normalize(width)
        case Atom("zext", _, (source,)):
            a = word(source)
            return WordRange(a.interval, a.modulus, a.residue,
                             a.zero | (mask ^ ((1 << source.width) - 1)), a.one).normalize(width)
        case Atom("sext", _, (source,)):
            a = word(source)
            return WordRange(a.interval.signed(source.width).modulo(width)).normalize(width)
        case Atom("concat", _, parts):
            lower = upper = zero = one = 0
            for part in parts:
                a = word(part)
                lower, upper = (lower << part.width) + a.interval.lower, (upper << part.width) + a.interval.upper
                zero, one = (zero << part.width) | a.zero, (one << part.width) | a.one
            return WordRange(Interval(lower, upper), zero=zero, one=one).normalize(width)
        case _: return WordRange.full(width)


class Ranges:
    def __init__(self, inputs=None):
        self.inputs, self.memo = {}, {}
        for key, (lower, upper) in (inputs or {}).items():
            width = int(key.rsplit(":", 1)[1])
            if not 0 <= lower <= upper < 1 << width: raise ValueError(f"invalid unsigned input range {key}: {[lower, upper]}")
            self.inputs[key] = Interval(lower, upper)

    def abstract(self, term, state=None, projection=None):
        memo, active = (self.memo if not state else {}), set()
        def word(term):
            if term in memo: return memo[term]
            if term in active: return WordRange.full(term.width)
            active.add(term)
            stored = (state or {}).get(term)
            result = transfer(term, word)
            if stored is not None and projection is not None and isinstance(term, Atom) and projection(term) is not None:
                result = stored
            if stored is not None: result = result.meet(stored)
            key = input_view(term)
            if result is not None and key in self.inputs: result = result.restrict(self.inputs[key])
            result = result.normalize(term.width) if result is not None else None
            active.remove(term)
            if result is None: raise Infeasible()
            memo[term] = result
            return result
        return word(term)

    def word(self, term): return self.abstract(term).interval

    def integer(self, term, signed_interpretation):
        result = self.word(term)
        return result.signed(term.width) if signed_interpretation else result
