import unittest
import random
from itertools import product

from access_relations import Atom, Polynomial
from test_access_relations import interpret
from word_ranges import Infeasible, Interval, Ranges, WordRange


def covers(domain, value):
    return (domain.interval.lower <= value <= domain.interval.upper
            and (value == domain.residue if not domain.modulus else (value - domain.residue) % domain.modulus == 0)
            and not value & domain.zero and value & domain.one == domain.one)


class SharedRangesTests(unittest.TestCase):
    def test_resolved_definitions_respect_each_context_and_cycles(self):
        x = Atom('input', 8, ('x',))
        pure = Atom('pure', 8, (0, x))
        definition = Polynomial.atom(x).scale(2)
        ranges = Ranges(resolve=lambda term: definition if term == pure else None)
        for lower, upper in ((0, 3), (100, 127), (0, 255), (0, 3)):
            domain = ranges.abstract(pure, {x: WordRange(Interval(lower, upper))})
            for value in range(lower, upper + 1): self.assertTrue(covers(domain, value * 2 % 256))
        cycle = Atom('pure', 8, (1,))
        cyclic = Ranges(resolve=lambda term: Polynomial.atom(cycle) if term == cycle else None)
        self.assertEqual(cyclic.abstract(cycle), WordRange.full(8).normalize(8))

    def test_contextual_rewrites_preserve_random_and_boundary_values(self):
        rng = random.Random(20261207)
        for width in (4, 8, 32, 64):
            x, y = (Polynomial.atom(Atom('input', width, (name,))) for name in ('x', 'y'))
            mask = (1 << width) - 1
            for _ in range(60):
                intervals = [sorted((rng.getrandbits(width), rng.getrandbits(width))) for _ in range(2)]
                ranges = Ranges({f'{name}:{width}': interval for name, interval in zip(('x', 'y'), intervals)})
                term = rng.choice((x, y, x + y, x - y, x.scale(mask)))
                for _ in range(3):
                    op = rng.choice(('and', 'or', 'xor', 'shl', 'shr', 'sar'))
                    right = Polynomial.constant(width, rng.randrange(width + 2)) if op in ('shl', 'shr', 'sar') else rng.choice((x, y, Polynomial.constant(width, rng.getrandbits(width))))
                    term = Polynomial.atom(Atom(op, width, (term, right)))
                simplified, domain = ranges.simplify(term), ranges.abstract(term)
                samples = [set((lo, hi, (lo + hi) // 2, rng.randint(lo, hi))) for lo, hi in intervals]
                for a, b in product(*samples):
                    inputs = {'x': a, 'y': b}
                    value = interpret(term, inputs)
                    self.assertTrue(covers(domain, value), (term, domain, inputs))
                    self.assertEqual(interpret(simplified, inputs), value, (term, simplified, inputs))

    def test_disjoint_packing_simplifies_only_under_its_bounds(self):
        x = Polynomial.atom(Atom('input', 4, ('x',)))
        y = Polynomial.atom(Atom('input', 4, ('y',)))
        packed = Polynomial.atom(Atom('or', 4, (x, y)))
        ranges = Ranges({'x:4': [0, 3], 'y:4': [0, 12]})
        state = {y.single_atom(): WordRange(Interval(0, 12), 4, 0)}
        self.assertEqual(ranges.simplify(packed, state), x + y)
        self.assertNotEqual(ranges.simplify(packed), x + y)
        for a, b in product(range(4), range(0, 13, 4)):
            self.assertEqual(interpret(packed, {'x': a, 'y': b}), interpret(x + y, {'x': a, 'y': b}))

    def test_small_width_bit_operations_cover_concrete_values(self):
        for width in (2, 4):
            limit = 1 << width
            x, y = (Polynomial.atom(Atom('input', width, (name,))) for name in ('x', 'y'))
            domains = [WordRange.full(width), WordRange(Interval(0, limit // 2 - 1)),
                       WordRange(Interval(limit // 2, limit - 1)), WordRange(Interval(0, limit - 1), 2, 0)]
            domains += [WordRange.constant(n, width) for n in range(limit)]
            for a in domains:
                for b in domains:
                    state = {x.single_atom(): a, y.single_atom(): b}
                    for op in ('and', 'or', 'xor', 'shl', 'shr', 'sar'):
                        expression = Polynomial.atom(Atom(op, width, (x, y)))
                        actual = Ranges().abstract(expression, state)
                        for left in range(limit):
                            if not covers(a, left): continue
                            for right in range(limit):
                                if not covers(b, right): continue
                                signed = left if left < limit // 2 else left - limit
                                match op:
                                    case 'and': expected = left & right
                                    case 'or': expected = left | right
                                    case 'xor': expected = left ^ right
                                    case 'shl': expected = left << right
                                    case 'shr': expected = left >> right
                                    case 'sar': expected = signed >> right
                                self.assertTrue(covers(actual, expected % limit), (op, width, a, b, actual, left, right))

    def test_extract_concat_and_extensions(self):
        x = Polynomial.atom(Atom('input', 4, ('x',)))
        for value in range(16):
            state = {x.single_atom(): WordRange.constant(value, 4)}
            terms = [
                (Atom('extract', 2, (x, 2, 1)), (value >> 1) & 3),
                (Atom('concat', 8, (x, x)), value * 17),
                (Atom('extract', 4, (Polynomial.atom(Atom('concat', 8, (x, x))), 5, 2)), (value * 17 >> 2) & 15),
                (Atom('zext', 8, (x,)), value),
                (Atom('sext', 8, (x,)), value if value < 8 else value + 240),
                (Atom('not', 4, (x,)), value ^ 15),
            ]
            for term, expected in terms:
                self.assertTrue(covers(Ranges().abstract(term, state), expected), (term, value))

    def test_known_bits_join_restriction_and_contradictions(self):
        a = WordRange.constant(4, 4)
        b = WordRange.constant(6, 4)
        joined = a.join(b).normalize(4)
        self.assertTrue(joined.zero & 1)
        self.assertTrue(joined.one & 4)
        self.assertTrue(joined.contains(a))
        self.assertTrue(joined.contains(b))
        self.assertIsNone(joined.restrict(Interval(5, 5)))
        self.assertIsNone(a.meet(b))
        self.assertIsNone(WordRange(Interval(0, 15), zero=1, one=1).normalize(4))
        self.assertTrue(WordRange.constant(4, 4).contains(WordRange(Interval(4, 4))))
        self.assertTrue(WordRange(Interval(0, 12), 4, 0).contains(WordRange(Interval(4, 4))))
        x = Atom('input', 4, ('x',))
        with self.assertRaises(Infeasible):
            Ranges({'x:4': [1, 1]}).abstract(x, {x: WordRange(Interval(0, 15), 2, 0)})

    def test_callers_share_the_transfer_and_interval_interface(self):
        x = Polynomial.atom(Atom('input', 32, ('x',)))
        term = Polynomial.atom(Atom('and', 32, (x.scale(64), Polynomial.constant(32, 16320))))
        ranges = Ranges({'x:32': [0, 1023]})
        domain = ranges.abstract(term)
        self.assertEqual(ranges.word(term), domain.interval)
        self.assertLessEqual(domain.interval.upper, 16320)
        self.assertEqual(domain.zero & 63, 63)
        offset = ranges.abstract(term + Polynomial.constant(32, 4))
        self.assertEqual((offset.modulus, offset.residue), (64, 4))
        self.assertEqual(offset.restrict(Interval(13, 127)).interval, Interval(68, 68))


if __name__ == '__main__': unittest.main()
