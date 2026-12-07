from collections import Counter
from dataclasses import dataclass
from random import Random
from time import monotonic

from access_relations import Atom, Normal, Polynomial, PrecisionLimit, render
from sass.semantics import bitvec
from word_ranges import Interval, Ranges


@dataclass(frozen=True)
class DiscoverySettings:
    enabled: bool = True
    seed: int = 0
    samples: int = 256
    validation_samples: int = 256

    def __post_init__(self):
        if self.samples < 1 or self.validation_samples < 1:
            raise ValueError("discovery requires positive discovery and validation sample counts")


class Unsupported(Exception):
    pass


class Concrete:
    def __init__(self, settings=None, ranges=None, normal=None, state=None):
        self.settings = settings or DiscoverySettings()
        self.ranges, self.memo, self.leaves = ranges or Ranges(), {}, {}
        self.normal, self.state, self.launch = normal, state, {}
        self.seconds, self.depth, self.counterexamples = 0., 0, []

    def add_counterexample(self, values):
        if values not in self.counterexamples:
            self.counterexamples.append(values)
            self.memo.clear()
            self.leaves.clear()

    def configure_launch(self, analysis):
        for constraint in analysis.environment:
            if constraint.relation != '<': continue
            left, right = dict(constraint.left), dict(constraint.right)
            if len(left) != 1 or len(right) != 1: continue
            (a, ac), = left.items()
            (b, bc), = right.items()
            if ac != 1 or bc != 1 or len(a) != 1 or len(b) != 1: continue
            coordinate = a[0].arguments[0].single_atom() if a[0].operation == 'word' else a[0]
            name, = coordinate.arguments if coordinate is not None and coordinate.operation == 'input' else (None,)
            if name is None or b[0].operation != 'word': continue
            bank = b[0].arguments[0].single_atom()
            if bank is None or bank.operation != 'input': continue
            self.launch[name] = bank
            key = f'{bank.arguments[0]}:{bank.width}'
            maximum = analysis.thread_limit if name in ('SR33', 'SR34', 'SR35') else (1 << bank.width) - 1
            allowed = Interval(1, maximum or (1 << bank.width) - 1)
            self.ranges.inputs[key] = self.ranges.inputs[key].intersect(allowed) if key in self.ranges.inputs else allowed

    def leaf(self, atom):
        if atom in self.leaves: return self.leaves[atom]
        interval = self.ranges.abstract(atom, self.state).interval
        lo, hi, width = interval.lower, interval.upper, atom.width
        edges = {lo, hi, (lo + hi) // 2}
        for power in range(width + 1):
            edges.update(x for x in ((1 << power) - 1, 1 << power, (1 << power) + 1) if lo <= x <= hi)
        edges = sorted(edges)
        for divisor in range(2, 65):
            for center in (hi, (lo + hi) // 2):
                multiple = center // divisor * divisor
                for point in (multiple - 1, multiple, multiple + 1):
                    if lo <= point <= hi and point not in edges: edges.append(point)
        values = []
        for stage, count in enumerate((self.settings.samples, self.settings.validation_samples)):
            rng = Random(f"{self.settings.seed}:{stage}:{render(atom)}")
            values.extend((edges[:count] if stage == 0 else []) +
                          [rng.randint(lo, hi) for _ in range(count - min(count, len(edges)) if stage == 0 else count)])
        if atom.operation == 'input' and atom.arguments[0] in self.launch:
            sizes = self.leaf(self.launch[atom.arguments[0]])
            values = [lo + (v - lo) % (min(hi, size - 1) - lo + 1)
                      if lo < size else v for v, size in zip(values, sizes)]
        if atom.operation == 'phi':
            for projection in (self.state or {}):
                match projection:
                    case Atom('extract', width, (source, hi, lo)) if source == Polynomial.atom(atom):
                        part = self.leaf(projection)
                        mask = ((1 << width) - 1) << lo
                        values = [(a & ~mask) | (b << lo) for a, b in zip(values, part)]
        name = f"input_{atom.arguments[0]}_{width}" if atom.operation == 'input' else f"phi_{atom.arguments[0]}"
        values.extend(point.get(name, 0) & ((1 << width) - 1) for point in self.counterexamples)
        self.leaves[atom] = tuple(values)
        return self.leaves[atom]

    def value(self, value):
        term = self.normal(value) if self.normal is not None else None
        if term is not None and term.single_atom() != Atom('opaque', value.width, (value.index,)):
            return self.evaluate(term)
        if value.op not in bitvec.OPS or any(not hasattr(a, 'op') for a in value.args):
            raise Unsupported(f"unsupported SSA operation {value.op}")
        columns = [self.value(a) for a in value.args]
        return tuple(bitvec.value(bitvec.op(value.op, *(bitvec.const(v, a.width) for a, v in zip(value.args, row)), w=value.width))
                     for row in zip(*columns))

    def evaluate(self, term):
        if term in self.memo: return self.memo[term]
        started = monotonic()
        self.depth += 1
        try: return self.compute(term)
        finally:
            self.depth -= 1
            if self.depth == 0: self.seconds += monotonic() - started

    def compute(self, term):
        count = self.settings.samples + self.settings.validation_samples + len(self.counterexamples)
        mask = (1 << term.width) - 1
        match term:
            case Polynomial(_, terms):
                values = [0] * count
                for factors, coefficient in terms:
                    product = [coefficient] * count
                    for atom in factors:
                        product = [a * b & mask for a, b in zip(product, self.evaluate(atom))]
                    values = [a + b & mask for a, b in zip(values, product)]
                result = tuple(values)
            case Atom('input' | 'phi', _, _): result = self.leaf(term)
            case Atom('pure' | 'opaque', _, (index, *_)) if self.normal is not None:
                result = self.value(self.normal.graph.values[index])
            case Atom('extract', _, (source, _, lo)):
                result = tuple((v >> lo) & mask for v in self.evaluate(source))
            case Atom('concat', _, parts):
                values = [0] * count
                for part in parts:
                    values = [(a << part.width) | b for a, b in zip(values, self.evaluate(part))]
                result = tuple(values)
            case Atom('zext' | 'sext' as op, _, (source,)):
                sign = 1 << (source.width - 1)
                result = tuple((v - 2 * sign if op == 'sext' and v & sign else v) & mask
                               for v in self.evaluate(source))
            case Atom('udiv' | 'urem' as op, _, (left, right)):
                pairs = list(zip(self.evaluate(left), self.evaluate(right)))
                if any(b == 0 for _, b in pairs): raise Unsupported("zero divisor")
                result = tuple(a // b if op == 'udiv' else a % b for a, b in pairs)
            case Atom(op, width, args) if op in bitvec.OPS:
                columns = [self.evaluate(a) for a in args]
                result = tuple(bitvec.value(bitvec.op(op, *(bitvec.const(v, a.width) for a, v in zip(args, row)), w=width))
                               for row in zip(*columns))
            case _: raise Unsupported(f"cannot concretely evaluate {term}")
        self.memo[term] = result
        return result


class Discovery:
    def __init__(self, graph, settings=None, ranges=None, proofs=None, normal=None):
        self.graph, self.settings = graph, settings or DiscoverySettings()
        self.original, self.proofs = Normal(graph, bit_slices=True), proofs
        self.normal = normal or self.original
        self.concrete = Concrete(self.settings, Ranges(ranges))
        self.rewrites, self.hypotheses, self.records = {}, {}, []
        self.counts, self.seconds = Counter(), 0.
        self.tested = set()

    def prepare(self, roots):
        pending, reachable = list(roots), set()
        while pending:
            value = pending.pop()
            if value in reachable: continue
            reachable.add(value)
            if value.op != 'load':
                pending.extend(a for a in value.args if hasattr(a, 'op'))
        previous = -1
        while previous != len(self.rewrites):
            previous = len(self.rewrites)
            for value in sorted(reachable, key=lambda v: v.index):
                self.normal(value)
        self.normal.discovery = None

    @staticmethod
    def reciprocal(term, numerator):
        match term.single_atom():
            case Atom('zext', _, (source,)): return Discovery.reciprocal(source, numerator)
            case Atom('extract', _, (source, hi, lo)) if hi == source.width - 1:
                for factors, coefficient in source.terms:
                    if len(source.terms) != 1 or len(factors) != 1: break
                    child = factors[0]
                    if child.operation == 'zext' and child.arguments[0] == numerator:
                        if coefficient * ((1 << numerator.width) - 1) < 1 << source.width:
                            return coefficient, lo
        return None

    @staticmethod
    def shifted(term):
        match term.single_atom():
            case Atom('zext', _, (source,)): return Discovery.shifted(source)
            case Atom('extract', _, (source, hi, lo)) if hi == source.width - 1: return source, lo
            case Atom('shr', _, (source, amount)) if amount.constant_value() is not None:
                return source, amount.constant_value()
        return None

    @staticmethod
    def corrected_reciprocal(term, numerator):
        outer = Discovery.shifted(term)
        if outer is None: return None
        total, shift = outer
        for factors, coefficient in total.terms:
            if len(factors) != 1 or coefficient != 1: continue
            quotient = Polynomial.atom(factors[0])
            reciprocal = Discovery.reciprocal(quotient, numerator)
            if reciprocal is None: continue
            remainder = total - quotient
            half = Discovery.shifted(remainder)
            if half is None or half != (numerator - quotient, 1): continue
            multiplier, high = reciprocal
            if high != numerator.width or not 0 < multiplier < 1 << high: continue
            return (1 << high) + multiplier, high + shift + 1
        return None

    def validate(self, original, replacement):
        atom = replacement.single_atom()
        if atom is not None and atom.operation == 'udiv':
            numerator, denominator = atom.arguments
            divisor = denominator.constant_value()
            if (reciprocal := self.reciprocal(original, numerator) or self.corrected_reciprocal(original, numerator)) is not None:
                multiplier, shift = reciprocal
                error = multiplier * divisor - (1 << shift)
                maximum = (1 << numerator.width) - 1
                if error >= 0 and error * (maximum // divisor) + (divisor - 1) * multiplier < 1 << shift:
                    return 'proved'
        return self.proofs.equivalent(original, replacement) if self.proofs is not None else 'unsupported'

    def affine(self, value):
        if value.op not in ('or', 'xor', 'and'): return
        target = self.original(value)
        try: outputs = self.concrete.evaluate(target)
        except Unsupported: return
        if len(set(outputs)) == 1:
            yield Polynomial.constant(value.width, outputs[0])
            return
        for arg in value.args:
            if arg.width != value.width or arg.op == 'const': continue
            source = self.original(arg)
            try: inputs = self.concrete.evaluate(source)
            except Unsupported: continue
            pair = next(((x, y) for x, y in zip(inputs, outputs) if (x - inputs[0]) & 1), None)
            if pair is None: continue
            modulus = 1 << value.width
            scale = (pair[1] - outputs[0]) * pow(pair[0] - inputs[0], -1, modulus) % modulus
            offset = (outputs[0] - scale * inputs[0]) % modulus
            replacement = source.scale(scale) + Polynomial.constant(value.width, offset)
            if replacement != target and all((scale * x + offset) % modulus == y for x, y in zip(inputs, outputs)):
                yield replacement

    def numerators(self, value):
        pending, seen, result = [(value, 0)], set(), set()
        while pending:
            node, depth = pending.pop()
            if node in seen or depth > 12: continue
            seen.add(node)
            if node.op == 'mul' and node.width == 2 * value.width:
                for constant, source in (node.args, node.args[::-1]):
                    if constant.op == 'const' and source.op == 'zext' and source.args[0].width == value.width:
                        result.add(source.args[0])
            if node.op not in ('phi', 'load'):
                pending.extend((a, depth + 1) for a in node.args if hasattr(a, 'op'))
        return sorted(result, key=lambda v: v.index)

    def candidate(self, value):
        if value.width not in (8, 16, 32, 64) or value.op not in ('extract', 'shr'): return
        for numerator in self.numerators(value):
            source, target = self.original(numerator), self.original(value)
            if (target, source) in self.tested: continue
            self.tested.add((target, source))
            try: expected, inputs = self.concrete.evaluate(target), self.concrete.evaluate(source)
            except (Unsupported, PrecisionLimit): continue
            divisors = set(range(2, 65))
            divisors.update(n // q for n, q in zip(inputs, expected) if q and 1 < n // q <= 65536)
            for divisor in sorted(divisors):
                if all(q == n // divisor for n, q in zip(inputs, expected)):
                    yield numerator, divisor
                    break

    def consider(self, value, replacement, canonical=None, outcome=None):
        original = self.original(value)
        if original == replacement: return None
        outcome = outcome or self.validate(original, replacement)
        self.counts[outcome] += 1
        evidence = {'proved': 'verified', 'disproved': 'rejected'}.get(outcome, 'sampled')
        record = {"id": len(self.records), "value": value.index, "origin": value.origin,
                  "expression": render(original), "replacement": render(replacement),
                  "outcome": outcome, "evidence": evidence,
                  "samples": self.settings.samples, "validation_samples": self.settings.validation_samples,
                  "input_ranges": {k: [v.lower, v.upper] for k, v in self.concrete.ranges.inputs.items()}}
        self.records.append(record)
        match outcome:
            case 'proved':
                result = canonical if canonical is not None else replacement
                self.rewrites[value] = result
                self.normal.replace(value, result)
                return result
            case 'disproved':
                counterexample = self.proofs.counterexamples.get((original, replacement), {}) if self.proofs is not None else {}
                record['counterexample'] = counterexample
                if counterexample: self.concrete.add_counterexample(counterexample)
            case _: self.hypotheses[value] = replacement
        return None

    def has_select(self, expression):
        match expression:
            case Polynomial(_, terms): return any(self.has_select(a) for m, _ in terms for a in m)
            case Atom('opaque', _, (index,)): return self.graph.values[index].op == 'ite'
            case Atom(_, _, args):
                return any(self.has_select(a) for a in args if isinstance(a, (Atom, Polynomial)))

    def rewrite(self, value, expression):
        if value in self.rewrites: return self.rewrites[value]
        if not self.settings.enabled: return expression
        started = monotonic()
        try:
            for source, divisor in self.candidate(value):
                numerator = self.original(source)
                replacement = Polynomial.atom(Atom('udiv', value.width,
                                                   (numerator, Polynomial.constant(value.width, divisor))))
                canonical = Polynomial.atom(Atom('udiv', value.width,
                                                 (self.normal(source), Polynomial.constant(value.width, divisor))))
                if (result := self.consider(value, replacement, canonical)) is not None: return result
            if value.op in ('and', 'or', 'xor') and not self.has_select(expression):
                simplified = self.concrete.ranges.simplify(expression)
                candidates = [(simplified, 'proved')] if simplified != expression else [
                    (candidate, self.validate(self.original(value), candidate)) for candidate in self.affine(value)]
                for replacement, outcome in candidates:
                    if (result := self.consider(value, replacement, outcome=outcome)) is not None: return result
            return expression
        finally: self.seconds += monotonic() - started

    def report(self, roots=()):
        def nodes(terms):
            seen, pending = set(), list(terms)
            while pending:
                term = pending.pop()
                if term in seen: continue
                seen.add(term)
                match term:
                    case Polynomial(_, terms): pending.extend(a for m, _ in terms for a in m)
                    case Atom(_, _, args): pending.extend(a for a in args if isinstance(a, (Atom, Polynomial)))
            return len(seen)
        before = Normal(self.graph) if roots else None
        sizes = {"expression_nodes_before": nodes(before(v) for v in roots),
                 "expression_nodes_after": nodes(self.normal(v) for v in roots)} if roots else {}
        return {**sizes, "enabled": self.settings.enabled, "seed": self.settings.seed,
                "samples": self.settings.samples, "validation_samples": self.settings.validation_samples,
                "seconds": self.seconds, "evaluation_seconds": self.concrete.seconds,
                "counterexamples": len(self.concrete.counterexamples),
                "candidates": dict(self.counts), "relationships": self.records,
                "verified_rewrites": len(self.rewrites), "sampled_rewrites": len(self.hypotheses)}


class SampledBounds:
    def __init__(self, analysis, access):
        self.analysis, self.access, self.memo, self.certificates = analysis, access, {}, {}
        state = analysis.numeric.states.get(access.record['block'], {}) if analysis.numeric is not None else {}
        self.concrete = Concrete(analysis.discovery.settings, Ranges(
            {k: (v.lower, v.upper) for k, v in analysis.range_context.inputs.items()}),
            analysis.discovery.original, state)
        self.concrete.configure_launch(analysis)
        count = self.concrete.settings.samples + self.concrete.settings.validation_samples
        self.valid = list(range(count))
        if access.record['guard'] is not None:
            guard = self.concrete.value(analysis.graph.values[access.record['guard']])
            self.valid = [i for i in self.valid if guard[i]]

    def atom(self, atom):
        match atom:
            case Atom('input', _, _): return self.concrete.evaluate(atom)
            case Atom('word', _, (source,)):
                values = self.concrete.evaluate(source)
                width, unsigned = source.width, source.width == 1 or atom in self.analysis.unsigned
            case Atom('variable', _, (index, hi, lo)):
                term = self.analysis.discovery.original.slice(self.analysis.graph.values[index], hi, lo)
                values, width, unsigned = self.concrete.evaluate(term), hi - lo + 1, hi == lo
            case _: raise Unsupported(f"cannot sample arithmetic feature {atom.operation}")
        return values if unsigned else tuple(v - (1 << width) if v >= 1 << (width - 1) else v for v in values)

    def row(self, expression):
        key = frozenset(expression.items())
        if key in self.memo: return self.memo[key]
        count = self.concrete.settings.samples + self.concrete.settings.validation_samples
        values = [0] * count
        for factors, coefficient in expression.items():
            product = [coefficient] * count
            for atom in factors: product = [a * b for a, b in zip(product, self.atom(atom))]
            values = [a + b for a, b in zip(values, product)]
        self.memo[key] = tuple(values)
        return self.memo[key]

    def upper(self, expression, limit=None):
        try:
            values = self.row(expression)
            split = self.concrete.settings.samples
            if sum(i < split for i in self.valid) < min(32, split): return None
            if sum(i >= split for i in self.valid) < min(32, self.concrete.settings.validation_samples): return None
            maximum = max(values[i] for i in self.valid)
            if limit is not None and maximum <= limit: self.certificates[frozenset(expression.items())] = limit
            return maximum
        except Unsupported: return None

    def validate(self):
        results = Counter()
        for frozen, upper in self.certificates.items():
            proved = self.analysis.exact.entails(self.access.state, dict(frozen), upper,
                                                block=self.access.record['block'])
            results['proved' if proved else 'unverified'] += 1
        return dict(results)
