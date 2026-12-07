from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from math import lcm
from time import monotonic

import z3

from access_relations import Atom, Polynomial


class Unsupported(Exception):
    pass


@dataclass(frozen=True)
class ProofLimits:
    milliseconds: int = 250
    queries: int = 64
    seconds: float = 5
    nodes: int = 256


class Words:
    def __init__(self, analysis, limit=256):
        self.analysis, self.graph, self.limit = analysis, analysis.graph, limit
        self.memo, self.nodes, self.inputs, self.integers = {}, set(), {}, {}
        self.dependencies, self.stack = {}, []

    def cached(self, key, compute):
        self.nodes.update(self.dependencies.get(key, {key}))
        if len(self.nodes) > self.limit: raise Unsupported('expression slice exceeds node limit')
        if key not in self.memo:
            self.stack.append({key})
            try: result = compute()
            finally: dependencies = self.stack.pop()
            self.memo[key], self.dependencies[key] = result, dependencies
        if self.stack: self.stack[-1].update(self.dependencies[key])
        return self.memo[key]

    def word(self, term):
        return self.cached(term, lambda: self.compute_word(term))

    def compute_word(self, term):
        match term:
            case Polynomial(width, terms):
                result = z3.BitVecVal(0, width)
                for factors, coefficient in terms:
                    product = z3.BitVecVal(coefficient, width)
                    for atom in factors: product *= self.word(atom)
                    result += product
            case Atom("input", width, (name,)):
                result = self.input(name, width)
            case Atom("phi", _, (index,)) | Atom("opaque" | "pure", _, (index, *_)):
                result = self.value(self.graph.values[index])
            case Atom(op, width, arguments):
                result = self.operation(op, width, arguments, self.word)
            case _: raise Unsupported(f'unsupported term {term}')
        return result

    def input(self, name, width):
        key = name, width
        if key in self.inputs: return self.inputs[key]
        if name.startswith('cb'):
            address = int(name[2:], 16)
            candidates = [(other, size) for other, size in self.graph.inputs
                          if other.startswith('cb') and int(other[2:], 16) <= address
                          and address * 8 + width <= int(other[2:], 16) * 8 + size]
            if candidates:
                parent, size = max(candidates, key=lambda item: item[1])
                if (parent, size) != key:
                    offset = (address - int(parent[2:], 16)) * 8
                    result = z3.Extract(offset + width - 1, offset, self.input(parent, size))
                    self.inputs[key] = result
                    return result
        self.inputs[key] = z3.BitVec(f'input_{name}_{width}', width)
        return self.inputs[key]

    def value(self, value):
        value = self.analysis.normal.aliases.get(value, value)
        return self.cached(('value', value.index), lambda: self.compute_value(value))

    def compute_value(self, value):
        match value.op:
            case 'input': result = self.input(value.args[0], value.width)
            case 'const': result = z3.BitVecVal(value.args[0], value.width)
            case 'phi': result = z3.BitVec(f'phi_{value.index}', value.width)
            case _: result = self.operation(value.op, value.width, value.args, self.value)
        return result

    @staticmethod
    def operation(op, width, args, translate):
        match op:
            case 'extract':
                source, hi, lo = args
                return z3.Extract(hi, lo, translate(source))
            case 'concat': return z3.Concat(*(translate(a) for a in args))
            case 'zext' | 'sext':
                source, = args
                extend = z3.ZeroExt if op == 'zext' else z3.SignExt
                return extend(width - source.width, translate(source))
            case 'ite':
                condition, yes, no = (translate(a) for a in args)
                return z3.If(condition != 0, yes, no)
            case 'not' | 'neg':
                value = translate(args[0])
                return ~value if op == 'not' else -value
            case 'udiv' | 'urem':
                a, b = (translate(v) for v in args)
                return z3.UDiv(a, b) if op == 'udiv' else z3.URem(a, b)
            case 'add' | 'sub' | 'mul' | 'and' | 'or' | 'xor' | 'shl' | 'shr' | 'sar' | 'eq' | 'ne' | 'ult' | 'ule' | 'slt' | 'sle':
                a, b = (translate(v) for v in args)
                match op:
                    case 'add': return a + b
                    case 'sub': return a - b
                    case 'mul': return a * b
                    case 'and': return a & b
                    case 'or': return a | b
                    case 'xor': return a ^ b
                    case 'shl' | 'shr' | 'sar':
                        size = max(a.size(), b.size())
                        signed = op == 'sar'
                        left = z3.SignExt(size - a.size(), a) if signed else z3.ZeroExt(size - a.size(), a)
                        right = z3.ZeroExt(size - b.size(), b)
                        shifted = left << right if op == 'shl' else left >> right if signed else z3.LShR(left, right)
                        return z3.Extract(width - 1, 0, shifted)
                    case 'eq': condition = a == b
                    case 'ne': condition = a != b
                    case 'ult': condition = z3.ULT(a, b)
                    case 'ule': condition = z3.ULE(a, b)
                    case 'slt': condition = a < b
                    case 'sle': condition = a <= b
                return z3.If(condition, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            case _: raise Unsupported(f'unsupported operation {op}')

    def integer(self, atom):
        match atom:
            case Atom('iteration', _, (header,)):
                return self.integers.setdefault(atom, z3.Int(f'iteration_{header}'))
            case _:
                value, signed = self.integer_word(atom)
                return z3.BV2Int(value, is_signed=signed)

    def integer_word(self, atom):
        match atom:
            case Atom('input', width, (name,)): return self.input(name, width), False
            case Atom('word', _, (source,)):
                return self.word(source), source.width > 1 and atom not in self.analysis.unsigned
            case Atom('variable', _, (index, hi, lo)):
                return z3.Extract(hi, lo, self.value(self.graph.values[index])), hi > lo
            case _: raise Unsupported('unbounded integer')

    def predicate(self, expression, upper, equality=False):
        fractions = [Fraction(c) for c in expression.values()] + [Fraction(upper)]
        denominator = lcm(*(c.denominator for c in fractions))
        terms = []
        try:
            for factors, coefficient in expression.items():
                terms.append((int(Fraction(coefficient) * denominator), [self.integer_word(a) for a in factors]))
        except Unsupported:
            value, limit = self.row(expression), z3.RealVal(str(Fraction(upper)))
            return value == limit if equality else value <= limit
        bound = int(Fraction(upper) * denominator)
        width = max([abs(bound).bit_length() + 2, *(
            abs(c).bit_length() + sum(value.size() for value, _ in factors) + 2 for c, factors in terms)])
        width += len(terms).bit_length()
        result = z3.BitVecVal(0, width)
        for coefficient, factors in terms:
            product = z3.BitVecVal(coefficient, width)
            for value, signed in factors:
                product *= z3.SignExt(width - value.size(), value) if signed else z3.ZeroExt(width - value.size(), value)
            result += product
        limit = z3.BitVecVal(bound, width)
        return result == limit if equality else result <= limit

    def row(self, expression):
        result = z3.RealVal(0)
        for factors, coefficient in expression.items():
            value = z3.RealVal(str(Fraction(coefficient)))
            for atom in factors: value *= self.integer(atom)
            result += value
        return result


class ExactProofs:
    def __init__(self, analysis, limits=None):
        self.analysis, self.limits = analysis, limits or ProofLimits()
        self.cache, self.models = {}, {}
        self.words = Words(analysis, self.limits.nodes)
        self.counts, self.seconds = Counter(queries=0, proved=0, timeouts=0), 0.
        self.equivalences, self.counterexamples = {}, {}
        self.equivalence_solver, self.equivalence_context = None, None

    def equivalent(self, source, replacement):
        inputs = getattr(getattr(self.analysis, 'range_context', None), 'inputs', {})
        context = tuple(sorted(inputs.items()))
        key = context, source, replacement
        if key in self.equivalences: return self.equivalences[key]
        try:
            self.words.nodes.clear()
            left, right = self.words.word(source), self.words.word(replacement)
            if self.equivalence_context != context or self.equivalence_solver is None:
                self.equivalence_solver, self.equivalence_context = z3.Solver(), context
                for name, interval in context:
                    name, width = name.rsplit(':', 1)
                    value = self.words.input(name, int(width))
                    self.equivalence_solver.add(z3.UGE(value, interval.lower), z3.ULE(value, interval.upper))
            solver = self.equivalence_solver
            solver.push()
            try:
                solver.add(left != right)
                result = self.check(solver)
                outcome = 'proved' if result == 'unsat' else 'disproved' if result == 'sat' else result
                if result == 'sat':
                    model = solver.model()
                    self.counterexamples[source, replacement] = {str(v): model.eval(v, model_completion=True).as_long()
                                                                for v in z3.z3util.get_vars(z3.And(*solver.assertions()))}
            finally: solver.pop()
        except (Unsupported, z3.Z3Exception, RecursionError): outcome = 'unsupported'
        self.equivalences[key] = outcome
        self.counts[f'rewrite_{outcome}'] += 1
        return outcome

    def word_state(self, block):
        return getattr(self.analysis, 'numeric_domains', {}).get(block, {})

    def context(self, state, block=None):
        return (state, frozenset(self.analysis.unsigned), tuple(sorted(self.analysis.range_context.inputs.items())),
                block, frozenset(self.word_state(block).items()))

    def check(self, solver):
        if self.counts['queries'] >= self.limits.queries or self.seconds >= self.limits.seconds:
            return 'budget_exhausted'
        solver.set(timeout=max(1, min(self.limits.milliseconds, int(1000 * (self.limits.seconds - self.seconds)))))
        start = monotonic()
        result = solver.check()
        self.seconds += monotonic() - start
        self.counts['queries'] += 1
        if result == z3.unknown and 'timeout' in solver.reason_unknown().lower():
            self.counts['timeouts'] += 1
        return str(result)

    def model(self, state, block=None):
        context = self.context(state, block)
        if context in self.models: return self.models[context]
        words, solver = self.words, z3.Solver()
        for row in state.rows:
            words.nodes.clear()
            try: constraint = words.predicate(dict(row), 0, equality=True)
            except Unsupported: continue
            solver.add(constraint)
        for row, upper in state.bounds:
            words.nodes.clear()
            try: constraint = words.predicate(dict(row), upper)
            except Unsupported: continue
            solver.add(constraint)
        for key, interval in self.analysis.range_context.inputs.items():
            name, width = key.rsplit(':', 1)
            source = words.input(name, int(width))
            solver.add(z3.UGE(source, interval.lower), z3.ULE(source, interval.upper))
        for term, domain in self.word_state(block).items():
            words.nodes.clear()
            try: source = words.word(term)
            except Unsupported: continue
            solver.add(z3.UGE(source, domain.interval.lower), z3.ULE(source, domain.interval.upper),
                       source & domain.zero == 0, source & domain.one == domain.one)
            match domain.modulus:
                case 0: solver.add(source == domain.residue)
                case modulus if modulus >= 1 << source.size(): solver.add(source == domain.residue % modulus)
                case modulus if modulus > 1: solver.add(z3.URem(source, modulus) == domain.residue % modulus)
        self.models[context] = words, solver
        return words, solver

    def entails(self, state, expression, upper=0, equality=False, block=None):
        key = self.context(state, block), tuple(sorted(expression.items(), key=repr)), Fraction(upper), equality
        if key in self.cache: return self.cache[key]
        if not self.limits.queries: return False
        if self.counts['queries'] >= self.limits.queries or self.seconds >= self.limits.seconds:
            self.counts['budget_exhausted'] += 1
            self.cache[key] = False
            return False
        try:
            words, solver = self.model(state, block)
            words.nodes.clear()
            valid = words.predicate(expression, upper, equality)
            context = self.check(solver)
            if context != 'sat':
                result = 'unreachable' if context == 'unsat' else context
            else:
                solver.push()
                try:
                    solver.add(z3.Not(valid))
                    result = self.check(solver)
                finally: solver.pop()
                result = 'proved' if result == 'unsat' else 'disproved' if result == 'sat' else result
        except (Unsupported, z3.Z3Exception, RecursionError):
            result = 'unsupported'
        self.counts[result] += 1
        self.cache[key] = result == 'proved'
        return self.cache[key]

    def report(self):
        return {**self.counts, 'seconds': self.seconds}
