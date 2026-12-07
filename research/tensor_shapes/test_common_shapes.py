import json
import unittest
from unittest import mock
from functools import lru_cache
from pathlib import Path

from access_relations import Atom
from common_shapes import Access, CommonShapes, decompose
from constraint_domain import multiply
from constraint_state import ConstraintState
from infer_types import Graph, Inference, kernel
import memory_types
from test_infer_types import CORPUS


def guarded_vector(negative=False, names=('data', 'index', 'length')):
    g = Graph()
    base, index, extent = (g.input(name, width) for name, width in zip(names, (64, 32, 32)))
    zero = g.node('const', 32, 0)
    bound = g.node('slt', 1, index, extent)
    sign = g.node('slt', 1, index, zero) if negative else g.node('sle', 1, zero, index)
    guard = g.node('or' if negative else 'and', 1, bound, sign)
    offset = g.node('mul', 64, g.node('sext', 64, index), g.node('const', 64, 4))
    value = g.node('fadd', 32, zero, zero, 'RN')
    g.accesses.append(('write', 'ram', g.node('add', 64, base, offset), value, guard, 'store'))
    g.blocks = {0: {'successors': [], 'predecessors': []}}
    g.source_blocks['store'] = 0
    return Inference(g).generate().solve()


def flat_grid(max_threads=None):
    g = Graph()
    g.arch, g.max_threads = 'SM75', max_threads
    base, thread, block = g.input('data', 64), g.input('SR33', 32), g.input('SR37', 32)
    index = g.node('add', 64, g.node('zext', 64, thread),
                   g.node('mul', 64, g.node('zext', 64, block), g.node('const', 64, 64)))
    offset = g.node('mul', 64, index, g.node('const', 64, 4))
    zero = g.node('const', 32, 0)
    value = g.node('fadd', 32, zero, zero, 'RN')
    g.accesses.append(('write', 'ram', g.node('add', 64, base, offset), value, None, 'store'))
    g.blocks = {0: {'successors': [], 'predecessors': []}}
    g.source_blocks['store'] = 0
    return Inference(g).generate().solve()


class DimensionTests(unittest.TestCase):
    def test_bounded_whole_remainder_preserves_correlations(self):
        x, quotient = (Atom('variable', 64, (name,)) for name in ('x', 'quotient'))
        expression = {(x,): 1, (quotient,): -32}
        negative = {m: -c for m, c in expression.items()}
        for low, high in ((0, 31), (-1, 31), (0, 32)):
            state = ConstraintState().assume(inequalities=[(expression, high), (negative, -low)])
            proofs = mock.Mock()
            access = Access({}, state, expression, [], expression, proofs=proofs, retain_whole=True)
            divided = decompose(access, expression, {(): 32})
            self.assertEqual(divided == ({}, expression), (low, high) == (0, 31))
            proofs.entails.assert_not_called()

    def test_same_buffer_joins_recover_offsets_without_merging_distinct_buffers(self):
        for same in (False, True):
            g = Graph()
            left, right = g.input('p', 64), g.input('q', 64)
            address = g.node('phi', 64, g.node('add', 64, left, g.node('const', 64, 4)),
                             g.node('add', 64, left if same else right, g.node('const', 64, 8)))
            g.blocks = {0: {'successors': [1, 2], 'predecessors': []},
                        1: {'successors': [3], 'predecessors': [0]},
                        2: {'successors': [3], 'predecessors': [0]},
                        3: {'successors': [], 'predecessors': [1, 2]}}
            g.phi_blocks[address], g.phi_predecessors[address] = 3, [1, 2]
            g.accesses.append(('write', 'ram', address, g.node('const', 32, 0), None, 'joined access'))
            g.source_blocks['joined access'] = 3
            result = CommonShapes(Inference(g).generate().solve()).report()
            self.assertEqual(bool(result['residuals']), not same)
            if same:
                tensor, = result['tensors']
                self.assertEqual(tensor['buffer'], 'p')
                self.assertFalse(tensor['integer_interpretation_proven'])

    def test_reachable_unresolved_access_is_retained_but_false_guard_is_not(self):
        for reachable in (False, True):
            inference = guarded_vector()
            g = inference.graph
            address = g.node('add', 64, g.input('a', 64), g.input('b', 64))
            value = g.node('load', 32, 'ram', address, origin='unresolved load')
            g.load_guards[value] = g.node('const', 1, int(reachable))
            g.source_blocks['unresolved load'] = 0
            result = CommonShapes(Inference(g).generate().solve()).report()
            self.assertTrue(all(t['dimensions_recovered'] for t in result['tensors']))
            self.assertEqual(len(result['residuals']), int(reachable))
            if reachable:
                self.assertEqual(result['residuals'][0]['origin'], 'unresolved load')

    def test_unrolled_row_stride_beats_a_loose_whole_index_bound(self):
        g = Graph()
        g.arch, g.max_threads = 'SM75', (1024, 1, 1)
        base, row = g.input('data', 64), g.input('SR33', 32)
        guard = g.node('ult', 1, row, g.node('const', 32, 2))
        zero = g.node('const', 32, 0)
        value = g.node('fadd', 32, zero, zero, 'RN')
        g.blocks = {0: {'successors': [], 'predecessors': []}}
        for column in range(32):
            index = g.node('add', 64, g.node('mul', 64, g.node('zext', 64, row),
                           g.node('const', 64, 32)), g.node('const', 64, column))
            offset = g.node('mul', 64, index, g.node('const', 64, 4))
            origin = f'column {column}'
            g.accesses.append(('write', 'ram', g.node('add', 64, base, offset), value, guard, origin))
            g.source_blocks[origin] = 0
        tensor, = CommonShapes(Inference(g).generate().solve()).report()['tensors']
        self.assertEqual(tensor['dimensions'], ['32', '2'])
        self.assertTrue(tensor['dimensions_recovered'])

    def test_coordinate_extent_is_not_replaced_by_a_loose_whole_index_bound(self):
        g = Graph()
        g.arch, g.max_threads = 'SM75', (1024, 1, 1)
        base, row = g.input('data', 64), g.input('SR33', 32)
        shifted = g.node('slt', 1, g.node('sub', 32, row, g.node('const', 32, 1)), g.node('const', 32, 31))
        guard = g.node('and', 1, shifted, g.node('ult', 1, row, g.node('const', 32, 32)))
        zero = g.node('const', 32, 0)
        value = g.node('fadd', 32, zero, zero, 'RN')
        g.blocks = {0: {'successors': [], 'predecessors': []}}
        for plane in range(3):
            index = g.node('add', 64, g.node('zext', 64, row), g.node('const', 64, plane * 32))
            offset = g.node('mul', 64, index, g.node('const', 64, 4))
            origin = f'plane {plane}'
            g.accesses.append(('write', 'ram', g.node('add', 64, base, offset), value, guard, origin))
            g.source_blocks[origin] = 0
        tensor, = CommonShapes(Inference(g).generate().solve()).report()['tensors']
        self.assertEqual(tensor['dimensions'], ['32', '3'])
        self.assertTrue(tensor['dimensions_recovered'])

    def test_flat_grid_uses_metadata_limit_without_assuming_exact_block_size(self):
        tensor, = CommonShapes(flat_grid((64, 1, 1))).report()['tensors']
        self.assertEqual(tensor['dimensions'], ['64', 'cbc:32'])
        self.assertTrue(tensor['dimensions_recovered'])

    def test_flat_grid_stride_alone_does_not_prove_thread_bound(self):
        for limit in (None, (128, 1, 1)):
            with self.subTest(limit=limit):
                tensor, = CommonShapes(flat_grid(limit)).report()['tensors']
                self.assertNotEqual(tensor['dimensions'], ['64', 'cbc:32'])
                self.assertEqual(tensor['dimensions'], ['cb0:32 + 64 * cbc:32 + -64'])
                self.assertTrue(tensor['dimensions_recovered'])

    def test_dimension_candidates_use_proved_equalities(self):
        tensor, = CommonShapes(flat_grid(), {'cb0:32': [64, 64]}).report()['tensors']
        self.assertEqual(tensor['dimensions'], ['64', 'cbc:32'])
        self.assertTrue(tensor['dimensions_recovered'])

    def test_positive_euclidean_remainder_carries_into_quotient(self):
        column, row = ((Atom('input', 64, (name,)),) for name in ('column', 'row'))
        state = ConstraintState().assume(inequalities=[({column: -1}, -1), ({column: 1}, 31)])
        access = Access({}, state, {}, [], {})
        quotient, remainder = decompose(access, {row: 32, column: 1, (): -33}, {(): 32})
        self.assertEqual(quotient, {row: 1, (): -1})
        self.assertEqual(remainder, {column: 1, (): -1})

    def test_remainder_crossing_dimension_boundary_is_not_adjusted(self):
        column = (Atom('input', 64, ('column',)),)
        state = ConstraintState().assume(inequalities=[({column: -1}, 0), ({column: 1}, 31)])
        quotient, remainder = decompose(Access({}, state, {}, [], {}), {column: 1, (): -33}, {(): 32})
        self.assertEqual(quotient, {(): -2})
        self.assertEqual(remainder, {column: 1, (): 31})

    def test_unrolled_stride_and_launch_coordinate_recover_conditional_extent(self):
        for taps, overrun in ((7, False), (27, False), (7, True), (27, True)):
            with self.subTest(taps=taps, overrun=overrun):
                g = Graph()
                g.arch = 'SM75'
                base, block = g.input('data', 64), g.input('SR37', 32)
                index = g.node('mul', 64, g.node('zext', 64, block), g.node('const', 64, taps))
                value = g.node('fadd', 32, g.node('const', 32, 0), g.node('const', 32, 0), 'RN')
                g.blocks = {0: {'successors': [], 'predecessors': []}}
                for tap in range(taps + int(overrun)):
                    offset = g.node('mul', 64, g.node('add', 64, index, g.node('const', 64, tap)),
                                    g.node('const', 64, 4))
                    origin = f'tap {tap}'
                    g.accesses.append(('write', 'ram', g.node('add', 64, base, offset), value, None, origin))
                    g.source_blocks[origin] = 0
                tensor, = CommonShapes(Inference(g).generate().solve()).report()['tensors']
                self.assertEqual(tensor['dimensions'], [str(taps), 'cbc:32 + 1' if overrun else 'cbc:32'])
                self.assertTrue(tensor['dimensions_recovered'])
                self.assertEqual(tensor['remaining_index'], [])
                self.assertTrue(all(c['upper_bound_proven'] and c['nonnegative_proven']
                                    for c in tensor['coordinate_checks']))

    def test_symbolic_euclidean_remainder_borrows_from_quotient(self):
        n, remaining, column = ((Atom('input', 64, (name,)),) for name in ('N', 'remaining', 'column'))
        state = ConstraintState().assume(inequalities=[({remaining: -1}, -1), ({remaining: 1, n: -1}, 0)])
        access = Access({}, state, {}, [], {})
        index = {**multiply({column: 1}, {n: 1}), n: 1, remaining: -1}
        quotient, remainder = decompose(access, index, {n: 1})
        self.assertEqual(quotient, {column: 1})
        self.assertEqual(remainder, {n: 1, remaining: -1})

    def test_bounds_give_extent_independent_of_names(self):
        for names in (('data', 'index', 'length'), ('x', 'j', 'Q')):
            report = CommonShapes(guarded_vector(names=names)).report()
            tensor, = report['tensors']
            self.assertEqual(tensor['dimensions'], [f'{names[2]}:32'])
            self.assertTrue(tensor['dimensions_recovered'])
            self.assertFalse(tensor['integer_interpretation_proven'])

    def test_negative_disjunct_is_not_silently_certified(self):
        report = CommonShapes(guarded_vector(negative=True)).report()
        self.assertFalse(any(t['dimensions_recovered'] for t in report['tensors']))

    def test_absent_bounds_remain_unresolved(self):
        i = guarded_vector()
        for access in i.accesses: access['guard'] = None
        report = CommonShapes(i).report()
        self.assertFalse(any(t['dimensions_recovered'] for t in report['tensors']))


@lru_cache(maxsize=None)
def corpus(folder, entry):
    context = json.loads(Path(__file__).with_name('experiment_contexts.json').read_text())[entry]
    path = CORPUS / folder / f'{folder}_sm90.elf'
    inference, _ = memory_types.infer(kernel(path, entry), context)
    return CommonShapes(inference, context)


@unittest.skipUnless(CORPUS.exists(), 'set SHAPE_CORPUS to the handwritten cubin corpus')
class CorpusDimensionTests(unittest.TestCase):
    def test_dot_both_vectors_and_grid_output(self):
        report = corpus('KC_dot_2pass', 'kc_dot_partial').report()
        self.assertEqual({t['buffer']: t['dimensions'] for t in report['tensors']},
                         {'cb210': ['cb228:32'], 'cb218': ['cb228:32'], 'cb220': ['cbc:32']})
        self.assertTrue(all(t['dimensions_recovered'] for t in report['tensors']))
        self.assertTrue(all(c['upper_bound_proven'] and c['nonnegative_proven']
                            for t in report['tensors'] for c in t['coordinate_checks']))
        self.assertTrue(report['fixed_point_verified'])
        self.assertFalse(report['integer_interpretation_proven'])

    def test_triangular_solve_both_matrix_arguments(self):
        report = corpus('KC_strsm_lower_8x8', 'kc_strsm_lower_8x8').report()
        self.assertEqual({t['buffer']: t['dimensions'] for t in report['tensors']},
                         {'cb210': ['8', '8'], 'cb218': ['8', '8']})
        self.assertTrue(all(t['dimensions_recovered'] for t in report['tensors']))
        self.assertTrue(all(c['upper_bound_proven'] and c['nonnegative_proven']
                            for t in report['tensors'] for c in t['coordinate_checks']))
        self.assertEqual(report['residuals'], [])
        self.assertTrue(report['fixed_point_verified'])
        self.assertFalse(report['integer_interpretation_proven'])

    def test_recorded_dimensions_and_proofs_are_unchanged(self):
        def without_iterations(report):
            return {key: value for key, value in report.items() if key not in ('iterations', 'discovery', 'hypotheses')}
        manifest = json.loads(Path(__file__).with_name('common_results').joinpath('manifest.json').read_text())
        for entry in manifest['entries']:
            with self.subTest(entry=entry['entry']):
                self.assertEqual(without_iterations(corpus(entry['kernel'], entry['entry']).report()),
                                 without_iterations(entry['shapes']))

    def test_reduction_and_grid_output_use_same_domain(self):
        report = corpus('KC_nrm2_simple', 'kc_nrm2_partial').report()
        self.assertEqual({t['buffer']: t['dimensions'] for t in report['tensors']},
                         {'cb210': ['cb220:32'], 'cb218': ['cbc:32']})
        self.assertTrue(all(t['dimensions_recovered'] for t in report['tensors']))

    def test_naive_gemm_all_three_argument_dimensions(self):
        report = corpus('KC_sgemm_naive', 'kc_sgemm_naive').report()
        self.assertEqual({t['buffer']: t['dimensions'] for t in report['tensors']},
                         {'cb210': ['cb230:32', 'cb234:32'],
                          'cb218': ['cb230:32', 'cb238:32'],
                          'cb220': ['cb238:32', 'cb234:32']})
        self.assertTrue(all(t['dimensions_recovered'] for t in report['tensors']))

    def test_tiled_gemm_all_three_arguments_without_tile_handlers(self):
        report = corpus('KC_sgemm_tiled_smem', 'kc_sgemm_tiled').report()
        self.assertEqual({t['buffer']: t['dimensions'] for t in report['tensors']},
                         {'cb210': ['cb230:32', 'cb234:32'],
                          'cb218': ['cb230:32', 'cb238:32'],
                          'cb220': ['cb238:32', 'cb234:32']})
        self.assertEqual(report['residuals'], [])
        self.assertTrue(all(t['dimensions_recovered'] for t in report['tensors']))
        self.assertTrue(report['fixed_point_verified'])
        self.assertFalse(report['integer_interpretation_proven'])


if __name__ == '__main__': unittest.main()
