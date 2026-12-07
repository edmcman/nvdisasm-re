import unittest
from fractions import Fraction
from unittest.mock import patch
import z3

from access_relations import Atom, Normal, Polynomial
from common_constraints import CommonConstraints
from common_shapes import CommonShapes
from constraint_domain import add
from constraint_state import ConstraintState
from infer_types import Graph, Inference
from word_proofs import ProofLimits
from word_ranges import Infeasible
from test_access_relations import interpret
from test_common_constraints import loop


def store_graph(index, guard=None):
    g = index[0]
    base = g.input('data', 64)
    address = g.node('add', 64, base, g.node('mul', 64, g.node('zext', 64, index[1]), g.node('const', 64, 4)))
    zero = g.node('const', 32, 0)
    value = g.node('fadd', 32, zero, zero, 'RN')
    g.accesses.append(('write', 'ram', address, value, guard, 'store'))
    g.blocks = {0: {'successors': [], 'predecessors': []}}
    g.source_blocks['store'] = 0
    return Inference(g).generate().solve()


def high_word_shift(g, width, shift, offset):
    x, low = g.input('x', width), g.input('low', width)
    wide = g.node('concat', 2 * width, x, low)
    shifted = g.node('sar', 2 * width, wide, g.node('const', 2 * width, shift))
    high = g.node('shr', 2 * width, shifted, g.node('const', 2 * width, offset))
    return x, g.node('extract', width, high, width - 1, 0)


class WordConstraintTests(unittest.TestCase):
    def test_unsigned_rewrite_keeps_a_constant_with_the_sign_bit_set(self):
        for value in (1 << 31, (1 << 32) - 1):
            g = Graph()
            x = g.input('x', 32)
            index = g.node('shr', 32, x, g.node('const', 32, 0))
            analysis = CommonConstraints(store_graph((g, index)), {'x:32': [value, value]}).solve()
            self.assertEqual(analysis.states[0].query(analysis.value(index)), value)
            self.assertTrue(analysis.verify())

    def test_range_rewriting_does_not_discover_hidden_conditional_cases(self):
        g = Graph()
        x = g.input('SR33', 32)
        condition = g.node('ult', 1, x, g.node('const', 32, 8))
        selected = g.node('ite', 32, condition, x, g.node('const', 32, 8))
        index = g.node('or', 32, selected, g.node('const', 32, 0))
        analysis = CommonConstraints(store_graph((g, index)))
        self.assertEqual(analysis.selects, {})
        analysis.solve()
        self.assertEqual(analysis.selects, {})
        self.assertTrue(analysis.verify())

    def test_guarded_split_offset_recovers_without_exact_queries(self):
        g = Graph()
        g.arch, g.max_threads = 'SM90', (1024, 1, 1)
        thread = g.input('SR33', 32)
        extended = g.node('sext', 64, thread)
        shifted = g.node('shl', 64, extended, g.node('const', 64, 1))
        high = g.extract(g.node('shr', 64, shifted, g.node('const', 64, 32)), 31, 0)
        offset = g.node('or', 64,
                        g.node('shl', 64, g.node('zext', 64, high), g.node('const', 64, 32)),
                        g.node('zext', 64, thread))
        guard = g.node('sle', 1, thread, g.node('const', 32, 63))
        inference = store_graph((g, offset), guard)
        shapes = CommonShapes(inference, proof_limits=ProofLimits(queries=0))
        with patch.object(shapes.analysis.exact, 'entails', side_effect=AssertionError('unnecessary fallback')):
            tensor, = shapes.report()['tensors']
        self.assertEqual(tensor['dimensions'], ['64'])
        self.assertTrue(tensor['dimensions_recovered'])
        source = shapes.analysis.pure_term(shapes.analysis.normal(offset))
        self.assertEqual(shapes.analysis.word_domain(source, ConstraintState()).interval.upper, (1 << 64) - 1)

    def test_constant_bit_operations_do_not_become_parameters(self):
        g = Graph()
        packed = g.node('concat', 64, g.node('const', 32, 1068827891), g.node('const', 32, 0))
        shifted = g.node('shr', 64, packed, g.node('const', 64, 23))
        high = g.node('shr', 64, shifted, g.node('const', 64, 32))
        exponent = g.node('and', 32, g.extract(high, 31, 0), g.node('const', 32, 255))
        index = g.node('add', 32, g.input('SR33', 32), exponent)
        analysis = CommonConstraints(store_graph((g, index)))
        self.assertEqual(analysis.value(exponent), {(): 127})
        self.assertEqual(analysis.parameter_factors, set())

    def test_exact_fallback_proves_a_shifted_launch_coordinate(self):
        g = Graph()
        g.arch = 'SM75'
        block = g.input('SR37', 32)
        index = g.node('shr', 32, block, g.node('const', 32, 2))
        inference = store_graph((g, index))
        without = CommonShapes(inference, proof_limits=ProofLimits(queries=0))
        self.assertFalse(without.report()['tensors'][0]['dimensions_recovered'])
        with_proofs = CommonShapes(inference)
        tensor, = with_proofs.report()['tensors']
        self.assertTrue(tensor['dimensions_recovered'])
        self.assertEqual(tensor['dimensions'], ['cbc:32'])
        self.assertGreater(with_proofs.analysis.exact.counts['proved'], 0)

    def test_fractional_input_interval_is_infeasible_for_a_word(self):
        g = Graph()
        x = g.input('x', 32)
        analysis = CommonConstraints(store_graph((g, x)))
        source = analysis.value(x)
        state = ConstraintState().assume(inequalities=[
            (source, Fraction(1, 2)), ({m: -c for m, c in source.items()}, Fraction(-1, 2))])
        with self.assertRaises(Infeasible): analysis.word_domain(analysis.normal(x), state)

    def test_or_packed_grid_reuses_existing_coordinate_decomposition(self):
        g = Graph()
        g.arch, g.max_threads = 'SM75', (32, 1, 1)
        thread, block = g.input('SR33', 32), g.input('SR37', 32)
        shifted = g.node('shl', 32, block, g.node('const', 32, 5))
        inference = store_graph((g, g.node('or', 32, thread, shifted)))
        without = CommonShapes(inference, proof_limits=ProofLimits(queries=0)).report()
        self.assertFalse(without['tensors'][0]['dimensions_recovered'])
        tensor, = CommonShapes(inference).report()['tensors']
        self.assertEqual(tensor['dimensions'], ['32', 'cbc:32'])
        self.assertTrue(tensor['dimensions_recovered'])

    def test_completed_arithmetic_buffer_does_not_query_exact_solver(self):
        from test_common_shapes import flat_grid
        shapes = CommonShapes(flat_grid((64, 1, 1)))
        with patch.object(shapes.analysis.exact, 'entails', side_effect=AssertionError('unnecessary fallback')):
            self.assertTrue(shapes.report()['tensors'][0]['dimensions_recovered'])

    def test_dynamic_bit_operation_is_preserved_and_invalidated_at_loop_entry(self):
        g, (_, _, _, counter, _, _) = loop()
        inference = Inference(g).generate().solve()
        analysis = CommonConstraints(inference)
        masked = g.node('and', 32, counter, g.node('const', 32, 0x3fc0))
        expression = analysis.value(masked)
        (feature, coefficient), = expression.items()
        atom, = feature
        self.assertEqual(atom.operation, 'word')
        self.assertEqual(coefficient, 1)
        self.assertTrue(analysis.word_changes(atom.arguments[0], 1))

    def test_unsigned_extract_does_not_acquire_a_signed_initial_bound(self):
        g = Graph()
        x = g.input('index', 64)
        index = g.extract(x, 31, 0)
        analysis = CommonConstraints(store_graph((g, index)))
        state = analysis.initial_state()
        self.assertEqual(state.query(analysis.value(index)), (1 << 32) - 1)
        self.assertEqual(state.query({m: -c for m, c in analysis.value(index).items()}), 0)

    def test_boolean_word_ranges_keep_zero_and_one(self):
        g = Graph()
        left, right = g.input('left', 1), g.input('right', 1)
        bit = g.node('or', 1, left, right)
        index = g.node('sext', 32, bit)
        analysis = CommonConstraints(store_graph((g, index)))
        state = analysis.initial_state()
        self.assertEqual(state.query(analysis.value(bit)), 1)
        self.assertEqual(state.query({m: -c for m, c in analysis.value(bit).items()}), 0)

    def test_high_word_shift_identity_requires_nonnegative_source(self):
        for width in (8, 16, 32):
            for shift in (1, 5, width - 1):
                with self.subTest(width=width, shift=shift):
                    x, low = z3.BitVecs('x low', width)
                    compiled = z3.Extract(width - 1, 0, z3.LShR(z3.Concat(x, low) >> shift, width))
                    logical = z3.LShR(x, shift)
                    solver = z3.Solver()
                    solver.add(x >= 0, compiled != logical)
                    self.assertEqual(solver.check(), z3.unsat)
                    solver = z3.Solver()
                    solver.add(x < 0, compiled != logical)
                    self.assertEqual(solver.check(), z3.sat)

    def test_high_word_shift_connects_only_with_a_proved_clear_sign_bit(self):
        for width in (8, 16, 32):
            g = Graph()
            x, row = high_word_shift(g, width, 5, width)
            analysis = CommonConstraints(store_graph((g, row)))
            logical = analysis.expression(Polynomial.atom(
                Atom('shr', width, (analysis.normal(x), Polynomial.constant(width, 5)))))
            equality = add(analysis.value(row), logical, -1)
            source = analysis.value(x)
            half = 1 << (width - 1)
            for interval, connected in (((0, half - 1), True), ((-half, -1), False),
                                        ((0, (1 << width) - 1), False), (None, False)):
                with self.subTest(width=width, interval=interval):
                    bounds = [(source, interval[1]), ({m: -c for m, c in source.items()}, -interval[0])] if interval else []
                    state = analysis.numeric_reduce(ConstraintState().assume(inequalities=bounds), 0)
                    self.assertIsNotNone(state)
                    self.assertEqual(not state.reduce(equality), connected)

    def test_different_word_extraction_does_not_acquire_the_shift_equality(self):
        for offset in (31, 33):
            with self.subTest(offset=offset):
                g = Graph()
                x, row = high_word_shift(g, 32, 5, offset)
                analysis = CommonConstraints(store_graph((g, row)))
                source = analysis.value(x)
                state = ConstraintState().assume(inequalities=[(source, 1023), ({m: -c for m, c in source.items()}, 0)])
                logical = analysis.expression(Polynomial.atom(
                    Atom('shr', 32, (analysis.normal(x), Polynomial.constant(32, 5)))))
                state = analysis.numeric_reduce(state, 0)
                self.assertTrue(state.reduce(add(analysis.value(row), logical, -1)))

    def test_polynomial_subsumption_uses_the_meaning_of_products(self):
        atom = Atom('input', 32, ('x',))
        x, square = (atom,), (atom, atom)
        incoming = ConstraintState().assume(inequalities=[({x: -1}, 0), ({x: 1}, 3)])
        target = ConstraintState().assume(inequalities=[({square: 1, x: -3}, 0)])
        self.assertTrue(target.contains(incoming))
        wider = ConstraintState().assume(inequalities=[({x: -1}, 0), ({x: 1}, 4)])
        self.assertFalse(target.contains(wider))

    def test_bitwise_complement_is_exact_modulo_word_width(self):
        for width in (2, 4, 8):
            g = Graph()
            x = g.input('x', width)
            source = g.node('add', width, g.node('mul', width, x, g.node('const', width, 3)), g.node('const', width, 5))
            complement = Normal(g)(g.node('not', width, source))
            for value in range(1 << width):
                self.assertEqual(interpret(complement, {'x': value}), ~(3 * value + 5) & ((1 << width) - 1))

    def test_predicates_zero_extension_and_sign_extension_are_distinct(self):
        g = Graph()
        flag = g.input('flag', 1)
        yes = g.node('const', 1, 1)
        zero = g.node('zext', 32, flag)
        signed = g.node('sext', 32, flag)
        inverse = g.node('not', 1, flag)
        g.blocks = {0: {'successors': [], 'predecessors': []}}
        a = CommonConstraints(Inference(g).generate().solve())
        self.assertEqual(a.value(yes), {(): 1})
        self.assertEqual(a.value(zero), a.value(flag))
        self.assertEqual(a.value(signed), {m: -c for m, c in a.value(flag).items()})
        self.assertEqual(a.value(inverse), add({(): 1}, a.value(flag), -1))

    def test_low_bits_reduce_to_affine_expression_inside_one_period(self):
        g = Graph()
        x = g.input('SR33', 32)
        masked = g.node('and', 32, x, g.node('const', 32, 3))
        a = CommonConstraints(store_graph((g, masked)))
        source, remainder = a.value(x), a.value(masked)
        before = ConstraintState().assume(inequalities=[(source, 7), ({m: -c for m, c in source.items()}, -4)])
        after = a.numeric_reduce(before, 0)
        self.assertFalse(after.reduce(add(add(remainder, source, -1), {(): 4})))
        self.assertEqual(after, a.numeric_reduce(after, 0))

    def test_integer_quotient_rounding_preserves_low_bit_relationship(self):
        g = Graph()
        x = g.input('SR33', 32)
        masked = g.node('and', 32, x, g.node('const', 32, 3))
        a = CommonConstraints(store_graph((g, masked)))
        source, remainder = a.value(x), a.value(masked)
        before = ConstraintState().assume(inequalities=[(source, 100), ({m: -c for m, c in source.items()}, -4)])
        after = a.numeric_reduce(before, 0)
        self.assertLessEqual(after.query(add(remainder, source, -1)), -4)

    def test_bitwise_expression_survives_only_while_its_ssa_inputs_survive(self):
        g, (_, _, _, progress, _, _) = loop()
        g.blocks[1]['successors'] = [1, 3]
        g.blocks[2]['predecessors'] = [0, 3]
        g.blocks[3] = {'successors': [2], 'predecessors': [1]}
        g.control[1]['fallthrough'] = 3
        masked = g.node('and', 32, progress, g.node('const', 32, 3))
        a = CommonConstraints(Inference(g).generate().solve())
        expression = a.value(masked)
        feature, = expression
        self.assertEqual(a.substitute_edge(feature, 1, 3), expression)
        self.assertEqual(next(iter(a.substitute_edge(feature, 1, 1)))[0].operation, 'havoc')
        self.assertEqual(next(iter(a.substitute_edge(next(iter(a.value(progress))), 0, 2)))[0].operation, 'havoc')

    def test_inclusive_program_bound_is_preferred_to_launch_extent(self):
        for arch in ('SM75', 'SM80', 'SM90', 'SM100'):
            with self.subTest(arch=arch):
                g = Graph()
                g.arch = arch
                index = g.input('SR33', 32)
                guard = g.node('ule', 1, index, g.node('const', 32, 7))
                report = CommonShapes(store_graph((g, index), guard)).report()
                tensor, = report['tensors']
                self.assertEqual(tensor['dimensions'], ['8'])
                self.assertTrue(tensor['dimensions_recovered'])
                self.assertFalse(tensor['integer_interpretation_proven'])

    def test_shared_condition_preserves_relationship_between_two_assignments(self):
        g = Graph()
        x = g.input('SR33', 32)
        condition = g.node('slt', 1, x, g.node('const', 32, 8))
        y = g.node('ite', 32, condition, g.node('add', 32, x, g.node('const', 32, 1)), x, origin='select_y')
        z = g.node('ite', 32, condition, g.node('sub', 32, g.node('const', 32, 11), x), g.node('sub', 32, g.node('const', 32, 12), x), origin='select_z')
        inference = store_graph((g, g.node('add', 32, y, z)))
        g.blocks = {0: {'successors': [1], 'predecessors': []}, 1: {'successors': [], 'predecessors': [0]}}
        g.source_blocks.update(select_y=0, select_z=0, store=1)
        a = CommonConstraints(inference).solve()
        self.assertFalse(a.states[1].reduce(add(add(a.value(y), a.value(z)), {(): -12})))
        self.assertTrue(a.verify())


if __name__ == '__main__': unittest.main()
