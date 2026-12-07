from types import SimpleNamespace
from unittest import TestCase, mock

from access_relations import Atom, Normal, Polynomial
from common_shapes import CommonShapes
from discovery import Concrete, Discovery, DiscoverySettings, SampledBounds, Unsupported
from infer_types import Graph, Inference
from test_common_shapes import flat_grid
from word_proofs import ExactProofs, ProofLimits
from word_ranges import Interval, Ranges, WordRange


def reciprocal_graph(width, divisor, corrected=False):
    graph = Graph()
    x = graph.input('x', width)
    shift = width if corrected else width + 1
    multiplier = ((1 << (width + 1 if corrected else shift)) + divisor - 1) // divisor
    if corrected:
        shift = (divisor.bit_length() - 1)
        multiplier = ((1 << (width + shift + 1)) + divisor - 1) // divisor - (1 << width)
    else:
        while (multiplier * divisor - (1 << shift)) * (((1 << width) - 1) // divisor) + (divisor - 1) * multiplier >= 1 << shift:
            shift += 1
            multiplier = ((1 << shift) + divisor - 1) // divisor
    product = graph.node('mul', 2 * width, graph.node('zext', 2 * width, x),
                         graph.node('const', 2 * width, multiplier))
    quotient = graph.node('extract', width, product, 2 * width - 1, width)
    if corrected:
        half = graph.node('shr', width, graph.node('sub', width, x, quotient), graph.node('const', width, 1))
        quotient = graph.node('add', width, quotient, half)
        quotient = graph.node('shr', width, quotient, graph.node('const', width, shift))
    else:
        quotient = graph.node('extract', width,
                              graph.node('shr', 2 * width, product, graph.node('const', 2 * width, shift)), width - 1, 0)
    return graph, x, quotient


def concrete_value(value, inputs):
    mask = (1 << value.width) - 1
    match value.op:
        case 'input': result = inputs[value.args[0]]
        case 'const': result = value.args[0]
        case 'extract':
            source, _, lo = value.args
            result = concrete_value(source, inputs) >> lo
        case 'zext': result = concrete_value(value.args[0], inputs)
        case 'add': result = sum(concrete_value(a, inputs) for a in value.args)
        case 'sub': result = concrete_value(value.args[0], inputs) - concrete_value(value.args[1], inputs)
        case 'mul': result = concrete_value(value.args[0], inputs) * concrete_value(value.args[1], inputs)
        case 'shr': result = concrete_value(value.args[0], inputs) >> concrete_value(value.args[1], inputs)
        case _: raise AssertionError(value.op)
    return result & mask


class DiscoveryTests(TestCase):
    def discover(self, graph, value, settings=None, limits=None):
        normal = Normal(graph)
        proofs = ExactProofs(SimpleNamespace(graph=graph, normal=normal), limits)
        discovery = Discovery(graph, settings, proofs=proofs, normal=normal)
        normal.discovery = discovery
        return normal(value), discovery, proofs

    def test_reciprocal_division_is_discovered_and_certified_without_solver(self):
        for width in (8, 16, 32):
            for divisor in (3, 9):
                with self.subTest(width=width, divisor=divisor):
                    graph, x, quotient = reciprocal_graph(width, divisor)
                    before = [(v.op, v.width, v.args) for v in graph.values]
                    result, discovery, proofs = self.discover(graph, quotient)
                    expected = Polynomial.atom(Atom('udiv', width, (Normal(graph)(x), Polynomial.constant(width, divisor))))
                    self.assertEqual(result, expected)
                    self.assertEqual(discovery.report()['verified_rewrites'], 1)
                    self.assertEqual(proofs.report()['queries'], 0)
                    self.assertEqual(before, [(v.op, v.width, v.args) for v in graph.values])

    def test_corrected_reciprocal_matches_independent_exhaustive_execution(self):
        for divisor in (7, 27):
            graph, x, quotient = reciprocal_graph(8, divisor, True)
            for n in range(256):
                self.assertEqual(concrete_value(quotient, {'x': n}), n // divisor)
            result, discovery, proofs = self.discover(graph, quotient)
            self.assertEqual(result.single_atom().operation, 'udiv')
            self.assertEqual(result.single_atom().arguments[1].constant_value(), divisor)
            self.assertTrue(discovery.rewrites)

    def test_remainder_relationship_survives_wrapping_coefficients(self):
        graph, x, quotient = reciprocal_graph(32, 3)
        remainder = graph.node('sub', 32, x, graph.node('mul', 32, quotient, graph.node('const', 32, 3)))
        result, _, _ = self.discover(graph, remainder)
        self.assertEqual(result.single_atom().operation, 'urem')
        self.assertEqual(Ranges().word(result), Interval(0, 2))

    def test_timeout_candidate_is_separate_from_verified_rewrites(self):
        graph, _, quotient = reciprocal_graph(32, 3)
        with mock.patch.object(Discovery, 'validate', return_value='unknown'):
            result, discovery, _ = self.discover(graph, quotient)
        self.assertEqual(result, Normal(graph)(quotient))
        self.assertEqual(discovery.rewrites, {})
        self.assertIn(quotient, discovery.hypotheses)
        self.assertEqual(discovery.records[0]['evidence'], 'sampled')

    def test_disabled_discovery_does_not_sample_or_query(self):
        graph, _, quotient = reciprocal_graph(32, 3)
        with mock.patch.object(Concrete, 'evaluate', side_effect=AssertionError('sampled')):
            _, discovery, proofs = self.discover(graph, quotient, DiscoverySettings(enabled=False))
        self.assertEqual(discovery.records, [])
        self.assertEqual(proofs.report()['queries'], 0)

    def test_held_out_counterexample_rejects_a_candidate(self):
        graph, x, quotient = reciprocal_graph(8, 3)
        discovery = Discovery(graph, DiscoverySettings(samples=4, validation_samples=4))
        original = discovery.concrete.evaluate
        def altered(term):
            values = original(term)
            return values[:-1] + ((values[-1] + 1) % 256,) if term == discovery.original(quotient) else values
        with mock.patch.object(discovery.concrete, 'evaluate', side_effect=altered):
            self.assertEqual(list(discovery.candidate(quotient)), [])

    def test_exact_counterexample_rejects_a_bad_identity(self):
        graph = Graph()
        x = graph.input('x', 8)
        normal = Normal(graph)
        proofs = ExactProofs(SimpleNamespace(graph=graph, normal=normal))
        source = normal(x)
        replacement = Polynomial.atom(Atom('and', 8, (source, Polynomial.constant(8, 127))))
        self.assertEqual(proofs.equivalent(source, replacement), 'disproved')
        self.assertTrue(proofs.counterexamples[(source, replacement)])

    def test_unknown_load_is_never_sampled_as_a_free_value(self):
        graph = Graph()
        load = graph.node('load', 32, 'ram', graph.input('p', 64))
        with self.assertRaises(Unsupported):
            Concrete(normal=Normal(graph)).value(load)

    def test_primitive_metadata_is_not_treated_as_an_ssa_operand(self):
        graph = Graph()
        primitive = graph.node('primitive', 32, 'unknown_runtime_operation', graph.input('x', 32))
        with self.assertRaises(Unsupported):
            Concrete(normal=Normal(graph)).value(primitive)

    def test_discovery_finishes_before_arithmetic_propagation(self):
        shapes = CommonShapes(flat_grid((128, 1, 1)))
        self.assertIsNone(shapes.analysis.normal.discovery)
        with mock.patch.object(shapes.analysis.discovery, 'rewrite', side_effect=AssertionError('late rewrite')):
            self.assertTrue(shapes.analysis.verify())
            shapes.report()

    def test_scalar_phi_projections_constrain_samples(self):
        phi = Atom('phi', 64, (1,))
        low = Atom('extract', 32, (Polynomial.atom(phi), 31, 0))
        samples = Concrete(state={low: WordRange(Interval(2, 4))})
        self.assertTrue(all(2 <= n & 0xffffffff <= 4 for n in samples.evaluate(phi)))

    def test_samples_are_deterministic_and_stages_are_separate(self):
        x = Atom('input', 32, ('x',))
        settings = DiscoverySettings(samples=256, validation_samples=256)
        first, second = Concrete(settings).evaluate(x), Concrete(settings).evaluate(x)
        self.assertEqual(first, second)
        self.assertNotEqual(first[:256], first[256:])
        self.assertIn(1 << 31, first[:256])

    def test_launch_sampling_respects_coordinate_and_extent_relations(self):
        shapes = CommonShapes(flat_grid((128, 1, 1)))
        concrete = Concrete(normal=shapes.analysis.discovery.original)
        concrete.configure_launch(shapes.analysis)
        self.assertTrue(concrete.launch)
        for name, size in concrete.launch.items():
            coordinates = concrete.evaluate(Atom('input', 32, (name,)))
            extents = concrete.evaluate(size)
            self.assertTrue(all(0 <= x < n for x, n in zip(coordinates, extents)))

    def test_verified_reports_keep_sampled_evidence_separate(self):
        report = CommonShapes(flat_grid((128, 1, 1))).report()
        self.assertIn('hypotheses', report)
        self.assertIn('discovery', report)
        self.assertTrue(all(t['dimensions_recovered'] for t in report['tensors']))
        self.assertEqual(report['hypotheses'], [])

    def test_sampled_shape_does_not_set_verified_coordinate_flags(self):
        graph, x, quotient = reciprocal_graph(32, 3)
        remainder = graph.node('sub', 32, x, graph.node('mul', 32, quotient, graph.node('const', 32, 3)))
        guard = graph.node('ult', 1, graph.input('thread', 32), graph.node('const', 32, 3))
        address = graph.node('add', 64, graph.input('data', 64),
                             graph.node('mul', 64, graph.node('zext', 64, remainder), graph.node('const', 64, 4)))
        graph.blocks = {0: {'successors': [], 'predecessors': []}}
        graph.source_blocks['store'] = 0
        graph.accesses.append(('write', 'ram', address, graph.node('const', 32, 0), guard, 'store'))
        with mock.patch.object(Discovery, 'validate', return_value='unknown'):
            report = CommonShapes(Inference(graph).generate().solve(),
                                  {'x:32': [0, (1 << 31) - 1], 'thread:32': [0, 2]},
                                  proof_limits=ProofLimits(queries=0)).report()
        self.assertFalse(report['tensors'][0]['dimensions_recovered'])
        self.assertTrue(report['hypotheses'])
        hypothesis = report['hypotheses'][0]
        self.assertEqual(hypothesis['dimensions'], ['3'])
        self.assertTrue(hypothesis['decomposition_complete'])
        self.assertFalse(hypothesis['dimensions_recovered'])
        self.assertTrue(all('upper_bound_proven' not in c for c in hypothesis['coordinate_checks']))

    def test_replacing_an_ssa_definition_invalidates_transitive_users(self):
        graph = Graph()
        x = graph.input('x', 32)
        y = graph.node('add', 32, x, graph.node('const', 32, 1))
        z = graph.node('mul', 32, y, graph.node('const', 32, 2))
        normal = Normal(graph)
        normal(z)
        affected = normal.replace(x, Polynomial.constant(32, 3))
        self.assertTrue({x, y, z} <= affected)
        self.assertEqual(normal(z).constant_value(), 8)
        self.assertEqual(x.op, 'input')

    def test_contextual_affine_packing_is_installed_before_feature_construction(self):
        graph = Graph()
        x = graph.input('x', 8)
        packed = graph.node('or', 8, x, graph.node('const', 8, 8))
        normal = Normal(graph)
        discovery = Discovery(graph, ranges={'x:8': [0, 7]}, normal=normal)
        normal.discovery = discovery
        self.assertEqual(normal(packed), normal(x) + Polynomial.constant(8, 8))
        self.assertEqual(discovery.records[0]['evidence'], 'verified')
        self.assertEqual(discovery.records[0]['input_ranges'], {'x:8': [0, 7]})

    def test_counterexamples_are_retained_in_future_concrete_batches(self):
        graph = Graph()
        x = graph.input('x', 8)
        normal = Normal(graph)
        proofs = ExactProofs(SimpleNamespace(graph=graph, normal=normal))
        discovery = Discovery(graph, proofs=proofs, normal=normal)
        source = normal(x)
        replacement = Polynomial.atom(Atom('and', 8, (source, Polynomial.constant(8, 127))))
        self.assertIsNone(discovery.consider(x, replacement))
        values = discovery.concrete.evaluate(source)
        self.assertEqual(len(values), 513)
        self.assertGreaterEqual(values[-1], 128)
        self.assertEqual(discovery.records[0]['evidence'], 'rejected')

    def test_division_ranges_contain_every_small_width_result(self):
        source = Polynomial.atom(Atom('input', 8, ('x',)))
        for divisor in range(1, 32):
            for low, high in ((0, 255), (3, 31), (128, 255)):
                ranges = Ranges({'x:8': [low, high]})
                for op in ('udiv', 'urem'):
                    term = Polynomial.atom(Atom(op, 8, (source, Polynomial.constant(8, divisor))))
                    interval = ranges.word(term)
                    for n in range(low, high + 1):
                        result = n // divisor if op == 'udiv' else n % divisor
                        self.assertLessEqual(interval.lower, result)
                        self.assertGreaterEqual(interval.upper, result)
