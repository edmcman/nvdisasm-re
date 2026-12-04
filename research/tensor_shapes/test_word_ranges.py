import unittest

from access_relations import Atom, Polynomial
from word_ranges import Infeasible, Interval, Ranges, WordRange


def covers(domain, value):
    return (domain.interval.lower <= value <= domain.interval.upper
            and (value == domain.residue if not domain.modulus else (value - domain.residue) % domain.modulus == 0)
            and not value & domain.zero and value & domain.one == domain.one)


class SharedRangesTests(unittest.TestCase):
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
