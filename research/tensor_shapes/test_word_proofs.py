import unittest
from types import SimpleNamespace
from unittest.mock import patch

import z3

from access_relations import Atom, Normal, Polynomial
from constraint_state import ConstraintState
from infer_types import Graph
from word_proofs import ExactProofs, ProofLimits, Unsupported, Words
from word_ranges import Interval, Ranges, WordRange


def analysis(graph):
    return SimpleNamespace(graph=graph, normal=Normal(graph), unsigned={},
                           range_context=Ranges())


def word(value, normal):
    return (Atom('word', 64, (normal(value),)),)


class ExactWordTests(unittest.TestCase):
    def test_translation_covers_small_width_operations(self):
        g = Graph()
        x, y = g.input('x', 4), g.input('y', 4)
        words = Words(analysis(g), 1024)
        a, b = words.value(x), words.value(y)
        for op in ('add', 'sub', 'mul', 'and', 'or', 'xor', 'shl', 'shr', 'sar',
                   'eq', 'ne', 'ult', 'ule', 'slt', 'sle'):
            expression = words.value(g.node(op, 1 if op in ('eq', 'ne', 'ult', 'ule', 'slt', 'sle') else 4, x, y))
            for left in range(16):
                for right in range(16):
                    sx, sy = left if left < 8 else left - 16, right if right < 8 else right - 16
                    match op:
                        case 'add': result = left + right
                        case 'sub': result = left - right
                        case 'mul': result = left * right
                        case 'and': result = left & right
                        case 'or': result = left | right
                        case 'xor': result = left ^ right
                        case 'shl': result = left << right
                        case 'shr': result = left >> right
                        case 'sar': result = sx >> right
                        case 'eq': result = left == right
                        case 'ne': result = left != right
                        case 'ult': result = left < right
                        case 'ule': result = left <= right
                        case 'slt': result = sx < sy
                        case 'sle': result = sx <= sy
                    actual = z3.simplify(z3.substitute(expression, (a, z3.BitVecVal(left, 4)), (b, z3.BitVecVal(right, 4)))).as_long()
                    self.assertEqual(actual, int(result) % (1 << expression.size()), (op, left, right))

    def test_structural_operations_and_unsigned_constant_bank_alias(self):
        g = Graph()
        x = g.input('cb160', 8)
        words = Words(analysis(g))
        source = words.value(x)
        expressions = [
            (g.node('extract', 4, x, 5, 2), lambda v: (v >> 2) & 15),
            (g.node('concat', 16, x, x), lambda v: v * 257),
            (g.node('zext', 16, x), lambda v: v),
            (g.node('sext', 16, x), lambda v: v if v < 128 else v + 65280),
            (g.node('not', 8, x), lambda v: v ^ 255),
            (g.node('neg', 8, x), lambda v: -v % 256),
        ]
        for node, expected in expressions:
            for value in (0, 1, 127, 128, 255):
                actual = z3.simplify(z3.substitute(words.value(node), (source, z3.BitVecVal(value, 8)))).as_long()
                self.assertEqual(actual, expected(value))
        self.assertEqual(z3.simplify(words.word(Atom('input', 4, ('cb160',))) == z3.Extract(3, 0, source)), True)

    def test_disjoint_or_needs_the_input_bound_and_cache_keeps_context(self):
        g = Graph()
        x, y = g.input('x', 8), g.input('y', 8)
        shifted = g.node('shl', 8, x, g.node('const', 8, 3))
        packed = g.node('or', 8, shifted, y)
        a = analysis(g)
        p, sx, ty = (word(v, a.normal) for v in (packed, shifted, y))
        expression = {p: 1, sx: -1, ty: -1}
        state = ConstraintState().assume(inequalities=[({ty: -1}, 0), ({ty: 1}, 7), ({sx: -1}, 0)])
        proofs = ExactProofs(a, ProofLimits(milliseconds=1000))
        self.assertTrue(proofs.entails(state, expression, equality=True))
        count = proofs.counts['queries']
        self.assertTrue(proofs.entails(state, expression, equality=True))
        self.assertEqual(proofs.counts['queries'], count)
        self.assertFalse(proofs.entails(ConstraintState(), expression, equality=True))

    def test_overflow_cannot_be_used_as_an_integer_equality(self):
        g = Graph()
        x, y = g.input('x', 8), g.input('y', 8)
        summed = g.node('add', 8, x, y)
        a = analysis(g)
        # Keep the exact modular sum as a word rather than expanding its integer interpretation.
        summed_word = (Atom('word', 64, (a.normal(summed),)),)
        expression = {summed_word: 1, word(x, a.normal): -1, word(y, a.normal): -1}
        self.assertFalse(ExactProofs(a).entails(ConstraintState(), expression, equality=True))

    def test_unknown_unsupported_infeasible_and_budget_do_not_prove(self):
        g = Graph()
        x = g.input('x', 8)
        a = analysis(g)
        row = {word(x, a.normal): 1}
        for result in ('unknown', 'budget_exhausted', 'unsat'):
            proofs = ExactProofs(a)
            with patch.object(proofs, 'check', return_value=result):
                self.assertFalse(proofs.entails(ConstraintState(), row))
        self.assertFalse(ExactProofs(a, ProofLimits(queries=0)).entails(ConstraintState(), row))
        unknown = g.node('unimplemented', 8, x)
        row = {(Atom('word', 64, (a.normal(unknown),)),): 1}
        self.assertFalse(ExactProofs(a).entails(ConstraintState(), row))
        with self.assertRaises(Unsupported):
            Words(a, 1).value(g.node('add', 8, x, x))

    def test_loop_values_remain_symbolic(self):
        g = Graph()
        phi = g.node('phi', 8)
        phi.args = (g.node('const', 8, 0), g.node('add', 8, phi, g.node('const', 8, 1)))
        a = analysis(g)
        row = {(Atom('variable', 64, (phi.index, 7, 0)),): 1}
        self.assertFalse(ExactProofs(a).entails(ConstraintState(), row, equality=True))

    def test_cached_translations_still_respect_slice_limits(self):
        g = Graph()
        x = g.input('x', 8)
        value = g.node('add', 8, x, g.node('const', 8, 1))
        words = Words(analysis(g))
        words.value(value)
        words.limit = 1
        words.nodes.clear()
        with self.assertRaises(Unsupported): words.value(value)

    def test_interpretation_is_part_of_the_proof_context(self):
        g = Graph()
        x = g.input('x', 8)
        a = analysis(g)
        atom, = word(x, a.normal)
        proofs = ExactProofs(a)
        self.assertTrue(proofs.entails(ConstraintState(), {(atom,): 1}, 127))
        a.unsigned[atom] = 8
        self.assertFalse(proofs.entails(ConstraintState(), {(atom,): 1}, 127))

    def test_context_cache_includes_explicit_input_ranges(self):
        g = Graph()
        x = g.input('x', 8)
        a = analysis(g)
        a.range_context = Ranges({'x:8': [0, 7]})
        proofs = ExactProofs(a)
        state = ConstraintState()
        first, second = proofs.model(state), proofs.model(state)
        self.assertIs(first[0], second[0])
        self.assertIs(first[1], second[1])
        self.assertEqual(len(proofs.models), 1)
        self.assertTrue(proofs.entails(state, {word(x, a.normal): 1}, 7))
        a.range_context.inputs['x:8'] = Interval(0, 15)
        self.assertFalse(proofs.entails(state, {word(x, a.normal): 1}, 7))

    def test_query_and_time_budgets_are_conservative(self):
        g = Graph()
        x = g.input('x', 8)
        a = analysis(g)
        expression = {word(x, a.normal): 1}
        for limits in (ProofLimits(queries=1), ProofLimits(seconds=0)):
            proofs = ExactProofs(a, limits)
            self.assertFalse(proofs.entails(ConstraintState(), expression, 127))
            self.assertLessEqual(proofs.counts['queries'], limits.queries)
            self.assertEqual(proofs.counts['proved'], 0)
        proofs = ExactProofs(a)
        solver = SimpleNamespace(set=lambda **_: None, check=lambda: z3.unknown, reason_unknown=lambda: 'timeout')
        self.assertEqual(proofs.check(solver), 'unknown')
        self.assertEqual(proofs.report()['timeouts'], 1)

    def test_verified_alignment_is_scoped_to_its_block(self):
        g = Graph()
        phi = g.node('phi', 8)
        a = analysis(g)
        term = a.normal(phi)
        a.numeric_domains = {1: {term: WordRange(Interval(0, 63), 4, 0)}}
        low = Polynomial.atom(Atom('and', 8, (term, Polynomial.constant(8, 3))))
        expression = {(Atom('word', 64, (low,)),): 1}
        proofs = ExactProofs(a)
        self.assertTrue(proofs.entails(ConstraintState(), expression, equality=True, block=1))
        self.assertFalse(proofs.entails(ConstraintState(), expression, equality=True, block=2))
        a.numeric_domains[1][term] = WordRange(Interval(0, 63))
        self.assertFalse(proofs.entails(ConstraintState(), expression, equality=True, block=1))


if __name__ == '__main__': unittest.main()
