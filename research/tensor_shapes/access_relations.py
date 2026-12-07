from dataclasses import dataclass
from functools import cached_property
from collections import defaultdict, deque

from infer_types import Value, phi_aliases
from sass.semantics import bitvec


class PrecisionLimit(Exception):
    pass


@dataclass(frozen=True)
class Atom:
    operation: str
    width: int
    arguments: tuple

    @cached_property
    def _hash(self): return hash((self.operation, self.width, self.arguments))

    def __hash__(self): return self._hash

    @cached_property
    def _repr(self): return f"Atom(operation={self.operation!r}, width={self.width!r}, arguments={self.arguments!r})"

    def __repr__(self): return self._repr


@dataclass(frozen=True)
class Polynomial:
    width: int
    terms: tuple

    @cached_property
    def _hash(self): return hash((self.width, self.terms))

    def __hash__(self): return self._hash

    @cached_property
    def _repr(self): return f"Polynomial(width={self.width!r}, terms={self.terms!r})"

    def __repr__(self): return self._repr

    @staticmethod
    def make(width, terms):
        coefficients = {}
        for factors, coefficient in terms:
            factors = tuple(sorted(factors, key=repr))
            coefficients[factors] = (coefficients.get(factors, 0) + coefficient) % (1 << width)
        return Polynomial(width, tuple(sorted(((m, c) for m, c in coefficients.items() if c), key=repr)))

    @staticmethod
    def constant(width, value): return Polynomial.make(width, [((), value)])

    @staticmethod
    def atom(atom): return Polynomial.make(atom.width, [((atom,), 1)])

    def __add__(self, other):
        if self.width != other.width: raise PrecisionLimit("mixed-width addition")
        return Polynomial.make(self.width, self.terms + other.terms)

    def scale(self, coefficient): return Polynomial.make(self.width, [(m, c * coefficient) for m, c in self.terms])
    def __sub__(self, other): return self + other.scale(-1)

    def __mul__(self, other):
        if self.width != other.width: raise PrecisionLimit("mixed-width multiplication")
        if len(self.terms) * len(other.terms) > 256: raise PrecisionLimit("polynomial expansion exceeds 256 products")
        return Polynomial.make(self.width, [(a + b, x * y) for a, x in self.terms for b, y in other.terms])

    def constant_value(self):
        return 0 if not self.terms else self.terms[0][1] if len(self.terms) == 1 and not self.terms[0][0] else None

    def single_atom(self):
        return self.terms[0][0][0] if len(self.terms) == 1 and len(self.terms[0][0]) == 1 and self.terms[0][1] == 1 else None


class Normal:
    def __init__(self, graph, discovery=None, bit_slices=False):
        self.graph, self.aliases, self.memo = graph, phi_aliases(graph.values), {}
        self.projections = {}
        self.sources = {}
        self.discovery = discovery
        self.bit_slices = bit_slices
        self.replacements, self.users = {}, defaultdict(set)
        for value in graph.values:
            for arg in value.args:
                if isinstance(arg, Value): self.users[arg].add(value)

    def replace(self, value, expression):
        if self.replacements.get(value) == expression: return set()
        self.replacements[value] = expression
        pending, affected = deque([value]), set()
        while pending:
            current = pending.popleft()
            if current in affected: continue
            affected.add(current)
            self.memo.pop(current, None)
            pending.extend(self.users[current])
        self.projections = {k: v for k, v in self.projections.items() if k[0] not in affected}
        self.sources = {k: v for k, v in self.sources.items() if v not in affected}
        return affected

    def atom(self, operation, width, *arguments):
        if self.bit_slices and operation == 'concat' and len(arguments) == 2 and arguments[0].constant_value() == 0:
            return self.extend(arguments[1], width, 'zext')
        if operation in bitvec.OPS and all(isinstance(a, Polynomial) and a.constant_value() is not None for a in arguments):
            value = bitvec.op(operation, *(bitvec.const(a.constant_value(), a.width) for a in arguments), w=width)
            return Polynomial.constant(width, bitvec.value(value))
        return Polynomial.atom(Atom(operation, width, arguments))

    def __call__(self, v):
        if v in self.replacements: return self.replacements[v]
        if v in self.memo: return self.memo[v]
        if v in self.aliases: return self(self.aliases[v])
        args = v.args
        match v.op:
            case "const": result = Polynomial.constant(v.width, args[0])
            case "input": result = self.atom("input", v.width, args[0])
            case "phi": result = self.atom("phi", v.width, v.index)
            case "add": result = self(args[0]) + self(args[1])
            case "sub": result = self(args[0]) - self(args[1])
            case "neg": result = self(args[0]).scale(-1)
            case "not" if v.width > 1: result = Polynomial.constant(v.width, -1) - self(args[0])
            case "mul": result = self(args[0]) * self(args[1])
            case "xor" if v.width > 1:
                result = None
                for source, mask in (args, args[::-1]):
                    if mask.op != "const": continue
                    inverted = mask.args[0]
                    bounded = source.op == "zext" and inverted == (1 << source.args[0].width) - 1
                    if inverted == (1 << v.width) - 1 or bounded:
                        result = Polynomial.constant(v.width, inverted) - self(source)
                        break
                if result is None: result = self.atom("xor", v.width, *(self(a) for a in args))
            case "and" | "or" | "shr" | "sar" | "udiv" | "urem": result = self.atom(v.op, v.width, *(self(a) for a in args))
            case "shl" if args[1].op == "const":
                result = self(args[0]).scale(1 << args[1].args[0]) if args[1].args[0] < v.width else Polynomial.constant(v.width, 0)
            case "shl": result = self.atom("shl", v.width, *(self(a) for a in args))
            case "extract": result = self.slice(args[0], *args[1:])
            case "concat": result = self.atom("concat", v.width, *(self(a) for a in args))
            case "zext" | "sext": result = self.extend(self(args[0]), v.width, v.op)
            case _:
                result = self.atom("opaque", v.width, v.index)
        result = self.remainders(result)
        if self.discovery is not None: result = self.discovery.rewrite(v, result)
        self.memo[v] = result
        if (atom := result.single_atom()) is not None and atom.operation == v.op:
            self.sources.setdefault(atom, v)
        return result

    @staticmethod
    def remainders(expression):
        result = expression
        for factors, coefficient in expression.terms:
            if len(factors) != 1: continue
            atom = factors[0]
            if atom.operation != 'udiv': continue
            source, denominator = atom.arguments
            divisor = denominator.constant_value()
            coefficient = signed(coefficient, expression.width)
            if divisor is None or divisor == 0 or coefficient >= 0 or coefficient % divisor: continue
            multiple = -coefficient // divisor
            remainder = Polynomial.atom(Atom('urem', expression.width, (source, denominator)))
            result = result + source.scale(-multiple) + Polynomial.atom(atom).scale(-coefficient) + remainder.scale(multiple)
        return result

    def slice(self, value, hi, lo):
        key = value, hi, lo
        if key in self.projections: return self.projections[key]
        pending, visited, leaves = [key], set(), set()
        while pending:
            current = pending.pop()
            if current in visited: continue
            visited.add(current)
            v, top, bottom = current
            match v.op:
                case "phi": pending.extend((a, top, bottom) for a in v.args)
                case "extract": pending.append((v.args[0], top + v.args[2], bottom + v.args[2]))
                case "concat":
                    part = bitvec.concat_slice(tuple(a.width for a in v.args), top, bottom)
                    if part is None: leaves.add(current)
                    else:
                        index, hi, lo = part
                        pending.append((v.args[index], hi, lo))
                case _: leaves.add(current)
        if len(leaves) == 1:
            source, top, bottom = next(iter(leaves))
            result = self.extract(self(source), top, bottom)
        else:
            result = self.extract(self(value), hi, lo)
        self.projections[key] = result
        return result

    def extract(self, source, hi, lo):
        width = hi - lo + 1
        if width == source.width and lo == 0: return source
        constant = source.constant_value()
        if constant is not None: return Polynomial.constant(width, constant >> lo)
        atom = source.single_atom()
        if self.bit_slices and len(source.terms) == 1:
            (factors, coefficient), = source.terms
            if len(factors) == 1 and coefficient > 1 and not coefficient & (coefficient - 1):
                shift = coefficient.bit_length() - 1
                if lo >= shift:
                    return self.extract(Polynomial.atom(factors[0]), hi - shift, lo - shift)
        if atom is not None and atom.operation == "concat":
            if (part := bitvec.concat_slice(tuple(a.width for a in atom.arguments), hi, lo)) is not None:
                index, top, bottom = part
                return self.extract(atom.arguments[index], top, bottom)
        if atom is not None and atom.operation == "extract":
            parent, _, offset = atom.arguments
            return self.extract(parent, hi + offset, lo + offset)
        if self.bit_slices and atom is not None and atom.operation == "shr":
            parent, amount = atom.arguments
            shift = amount.constant_value()
            if shift is not None:
                if lo + shift >= parent.width: return Polynomial.constant(width, 0)
                part = self.extract(parent, min(hi + shift, parent.width - 1), lo + shift)
                return self.extend(part, width, "zext")
        if atom is not None and atom.operation in ("zext", "sext"):
            child = atom.arguments[0]
            if hi < child.width: return self.extract(child, hi, lo)
            if self.bit_slices and atom.operation == "zext":
                if lo >= child.width: return Polynomial.constant(width, 0)
                return self.extend(self.extract(child, min(hi, child.width - 1), lo), width, "zext")
        if lo == 0 and atom is None:
            result = Polynomial.constant(width, 0)
            for factors, coefficient in source.terms:
                term = Polynomial.constant(width, coefficient)
                for factor in factors: term = term * self.extract(Polynomial.atom(factor), hi, 0)
                result = result + term
            return result
        return self.atom("extract", width, source, hi, lo)

    def extend(self, source, width, operation):
        if source.width == width: return source
        constant = source.constant_value()
        if constant is not None:
            if operation == "sext" and constant >= 1 << (source.width - 1): constant -= 1 << source.width
            return Polynomial.constant(width, constant)
        return self.atom(operation, width, source)


def signed(value, width): return value if value < 1 << (width - 1) else value - (1 << width)


def render(term):
    match term:
        case Atom("pure", _, (index, *_)): return f"%{index}"
        case Atom("iteration", _, (header,)): return f"iteration({header:#x})"
        case Atom("udiv" | "urem" as op, _, (source, divisor)):
            return f"({render(source)} {'/' if op == 'udiv' else '%'} {render(divisor)})"
        case Atom("shl" | "shr" | "sar" as op, _, (source, shift)):
            return f"({render(source)} {'<<' if op == 'shl' else '>>s' if op == 'sar' else '>>'} {render(shift)})"
        case Atom("input", width, (name,)): return f"{name}:{width}"
        case Atom("coordinate", width, (name,)): return f"{name}:{width}"
        case Atom("word", _, (source,)): return f"int32({render(source)})"
        case Atom("phi", _, (index,)) | Atom("opaque", _, (index,)): return f"%{index}"
        case Atom("extract", _, (source, hi, lo)): return f"bits({render(source)}, {hi}:{lo})"
        case Atom("concat", _, parts): return "concat(" + ", ".join(map(render, parts)) + ")"
        case Atom("and" | "or" | "xor" as op, _, (a, b)):
            symbol = {'and': '&', 'or': '|', 'xor': '^'}[op]
            return f"({render(a)} {symbol} {render(b)})"
        case Atom(op, width, (source,)): return f"{op}{width}({render(source)})"
        case Polynomial(width, terms):
            pieces = []
            for factors, coefficient in terms:
                coefficient = signed(coefficient, width)
                product = " * ".join(render(a) for a in factors)
                pieces.append(str(coefficient) if not factors else product if coefficient == 1 else f"{coefficient} * {product}")
            return " + ".join(pieces) if pieces else "0"
        case _: raise TypeError(term)


def invariant(term):
    match term:
        case Atom("input"): return True
        case Atom("pure"): return True
        case Atom("extract" | "zext" | "sext" | "concat" | "and" | "or" | "xor" | "not" | "shl" | "shr" | "sar" | "udiv" | "urem"):
            return all(invariant(a) for a in term.arguments if isinstance(a, (Atom, Polynomial)))
        case Polynomial(): return all(invariant(a) for factors, _ in term.terms for a in factors)
        case _: return False


def execution_dependent(term):
    match term:
        case Atom("input", _, (name,)): return name.startswith("SR")
        case Atom("phi" | "opaque" | "iteration"): return True
        case Atom(): return any(execution_dependent(a) for a in term.arguments)
        case Polynomial(): return any(execution_dependent(a) for factors, _ in term.terms for a in factors)
        case _: return False


def dominators(blocks):
    if not blocks: return {}
    entry = min(blocks)
    result = {b: {b} if b == entry else set(blocks) for b in blocks}
    changed = True
    while changed:
        changed = False
        for b, block in blocks.items():
            if b == entry: continue
            parents = block["predecessors"]
            current = {b} | (set.intersection(*(result[p] for p in parents)) if parents else set())
            if current != result[b]: result[b], changed = current, True
    return result
