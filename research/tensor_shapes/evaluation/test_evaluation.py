import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark
import completeness
import failures
import report
import webpage
from oracle_audit import membership_key
from oracle import constant, grid_compatible, input_oracle, model_inputs, polynomial, score, signatures


class WebpageTests(unittest.TestCase):
    def test_shapes_keep_buffer_identity_missing_results_and_reference_order(self):
        record = {
            'row': {'tensors': [
                {'offset': 0, 'dimensions': ['32', '2'], 'numel': 64, 'dtype': 'f32', 'complete': True},
                {'offset': 8, 'dimensions': [], 'complete': False, 'remaining_index': ['unknown(index)']},
            ]},
            'scores': [
                {'offset': 0, 'parameter': '<input>', 'expected_shape': [2, 32],
                 'expected_numel': 64, 'expected_dtype': 'f32'},
                {'offset': 16, 'parameter': 'missing', 'expected_numel': 8, 'expected_dtype': 'f32'},
            ],
        }
        details = webpage.shape_details(record)
        self.assertIn('Recovered access bounds: [32, 2]; elements: 64', details)
        self.assertIn('Reference allocation: [2, 32] (source order); elements: 64', details)
        self.assertIn('cb0 — &lt;input&gt;', details)
        self.assertIn('Shape unresolved', details)
        self.assertIn('unresolved index remainders: unknown(index)', details)
        self.assertIn('Reference allocation: No ground truth', details)
        self.assertIn('cb10 — missing', details)
        self.assertIn('Recovered access bounds: Not recovered', details)
        self.assertIn('Shape unavailable; elements: 8', details)

    def test_accuracy_and_proof_completeness_are_independent(self):
        record = {
            'arch': 'SM75', 'entry': 'kernel', 'case': 'case', 'track': 'binary',
            'membership': {'directory': 'sm_75', 'corpus': 'test', 'model': 'test', 'toolkit': 'original'},
            'measurement': 'Refreshed', 'issues': ['input: under'],
            'row': {'status': 'ok', 'tensors': [{'offset': 0, 'complete': True}], 'unresolved_accesses': []},
            'scores': [{'parameter': 'input', 'size': 'under', 'dtype': 'unknown',
                        'expected_numel': 64, 'numel': 32, 'expected_dtype': 'f32'}],
        }
        page = webpage.kernel_row(record)
        self.assertIn('outcome-pass">COMPLETE', page)
        self.assertEqual(page.count('>0 / 1 match</td>'), 2)
        self.assertIn('expected 64 / inferred 32', page)
        record.update(scores=[], issues=['1 incomplete buffer bounds'])
        record['row']['tensors'][0]['complete'] = False
        page = webpage.kernel_row(record)
        self.assertIn('outcome-fail">INCOMPLETE', page)
        self.assertEqual(page.count('>No ground truth</td>'), 2)

    def test_all_kernels_and_tracks_keep_the_latest_matching_measurement(self):
        member = {'corpus': 'test', 'directory': 'sm_75', 'model': 'Sum', 'toolkit': 'original'}
        cases = [{'id': name, 'entry': '<kernel>' if name == 'b' else name, 'arch': arch,
                  'memberships': [{**member, 'directory': 'sm_121_iree'} if name == 'b' else member],
                  'oracle': [], 'ranges': None}
                 for name, arch in (('a', 'SM75'), ('b', 'SM120'))]
        rows = [{'case': name, 'analyzer': 'current', 'track': track, 'status': status,
                 'tensors': [{'offset': 0, 'complete': False}] if status == 'ok' else []}
                for name, track, status in (('a', 'binary', 'ok'), ('a', 'context', 'ok'),
                                            ('b', 'binary', 'unsupported'))]
        scores = [{**{key: row[key] for key in ('case', 'analyzer', 'track', 'status')},
                   'entry': next(case['entry'] for case in cases if case['id'] == row['case']),
                   'membership': next(case['memberships'][0] for case in cases if case['id'] == row['case']),
                   'scores': []} for row in rows]
        rerun = {'cases': [{'id': 'a', 'memberships': [member], 'results': {'before': {}, 'after': {
            'status': 'ok', 'tensors': [{'offset': 0, 'complete': True}], 'unresolved_accesses': []}}}]}
        records = webpage.measurements({'cases': cases}, rows, scores, [rerun])
        self.assertEqual(len(records), 3)
        indexed = {(record['case'], record['track']): record for record in records}
        self.assertFalse(indexed['a', 'binary']['issues'])
        self.assertTrue(indexed['a', 'context']['issues'])
        self.assertEqual(indexed['b', 'binary']['issues'], ['unsupported'])
        page = webpage.render(records)
        self.assertEqual(page.count('<table>'), 1)
        self.assertEqual(page.count('<tr class="incomplete"'), 2)
        self.assertEqual(page.count('colspan="12"'), 3)
        self.assertIn('aria-controls="shapes-2"', page)
        self.assertIn('<tr id="shapes-2" hidden>', page)
        self.assertNotIn('Shapes</th>', page)
        self.assertIn('&lt;kernel&gt;', page)
        self.assertIn('>SM121</td>', page)
        self.assertIn('Decoder family: SM120', page)
        self.assertNotIn('Measurement</th>', page)
        self.assertNotIn('Rerun</td>', page)
        self.assertNotIn('<h2', page)
        refreshed = webpage.measurements({'cases': cases, 'provenance': {'baseline_manifest_sha256': 'prior'}},
                                         rows, scores)
        self.assertEqual({record['measurement'] for record in refreshed}, {'Refreshed'})

    def test_unresolved_accesses_override_complete_buffer_bounds(self):
        row = {'status': 'ok', 'tensors': [{'offset': 0, 'complete': True}],
               'unresolved_accesses': [{'origin': '0x10: LDG <unknown>', 'reason': 'ambiguous base'}]}
        self.assertEqual(completeness.classify(row), 'INCOMPLETE')
        self.assertEqual(failures.issues(row, []), ['1 unresolved global-memory accesses'])
        details = webpage.shape_details({'row': row, 'scores': []})
        self.assertIn('0x10: LDG &lt;unknown&gt;: ambiguous base', details)

    def test_legacy_coverage_uses_raw_evidence_or_stays_unknown(self):
        row = {'status': 'ok', 'tensors': [{'complete': True}]}
        self.assertEqual(completeness.classify(row), 'UNKNOWN')
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / 'raw.json'
            raw.write_text(json.dumps({'shapes': {'residuals': []}}))
            self.assertEqual(completeness.classify({**row, 'raw': str(raw)}), 'COMPLETE')
            other = Path(directory) / 'unresolved.json'
            other.write_text(json.dumps({'shapes': {'residuals': [{'origin': 'load', 'reason': 'unknown'}]}}))
            self.assertEqual(completeness.classify({**row, 'raw': str(other)}), 'INCOMPLETE')
        self.assertEqual(completeness.classify({**row, 'raw': '/missing'}), 'UNKNOWN')

    def test_glu_access_extent_and_allocation_remain_distinct(self):
        details = webpage.shape_details({
            'row': {'unresolved_accesses': [], 'tensors': [
                {'offset': 0, 'dimensions': ['320'], 'numel': 320, 'dtype': 'f32', 'complete': True}]},
            'scores': [{'offset': 0, 'parameter': 'input', 'expected_numel': 640, 'size': 'under'}]})
        self.assertIn('Recovered access bounds: [320]; elements: 320', details)
        self.assertIn('Reference allocation: Shape unavailable; elements: 640', details)
        self.assertIn('full allocation size is not established', details)
        self.assertNotIn('partial coverage', details)


class OracleTests(unittest.TestCase):
    def test_model_inputs_keep_identity_and_dtype(self):
        source = "INPUTS = [torch.randn(2, 32), torch.randint(0, 8, (3, 4), dtype=torch.int32)]"
        self.assertEqual(model_inputs(source), [
            {"input": 0, "shape": [2, 32], "numel": 64, "dtype": "f32"},
            {"input": 1, "shape": [3, 4], "numel": 12, "dtype": "i32"},
        ])

    def test_parameter_ordinal_counts_scalars_and_all_inputs(self):
        source = 'void __launch_bounds__(128) k(int n, float* out, const float* input1_ptr, float* input0_ptr);'
        self.assertEqual([p["ordinal"] for p in signatures(source)["k"]], [0, 1, 2, 3])
        result = input_oracle("INPUTS = [torch.randn(2), torch.randn(3)]", source, "k",
                              [{"offset": n} for n in (0, 8, 16, 24)], 0x160)
        self.assertEqual([(r["input"], r["offset"]) for r in result], [(1, 0x170), (0, 0x178)])

    def test_unknown_shapes_do_not_shift_input_indices(self):
        self.assertEqual(model_inputs("INPUTS = [x, torch.randn(3)]")[1]["input"], 1)

    def test_grid_compatibility_is_not_exact(self):
        self.assertTrue(grid_compatible("32*gridDim.x + -1", 63))
        self.assertFalse(grid_compatible("32*gridDim.x", 63))
        self.assertFalse(grid_compatible("32*gridDim.x", 0))
        self.assertEqual(score({"numel_expr": "32*gridDim.x"}, {"numel": 64})["size"], "grid_compatible")

    def test_size_categories(self):
        for got, expected in ((64, "exact"), (65, "over"), (63, "under"), (None, "unresolved")):
            self.assertEqual(score({"numel": got}, {"numel": 64})["size"], expected)
        self.assertEqual(score(None, {"numel": 64})["size"], "missing")
        self.assertEqual(score({"numel_expr": "N"}, {"numel": 64})["size"], "symbolic")

    def test_constant_expression_never_executes(self):
        self.assertEqual(constant("2 * (3 + -1)"), 4)
        self.assertIsNone(constant("__import__('os').system('false')"))
        self.assertIsNone(constant("cb210:32"))

    def test_symbolic_products_preserve_width_qualified_inputs(self):
        self.assertEqual(polynomial("(cb234:32) * (cb238:32)"), polynomial("cb238 * cb234"))
        self.assertNotEqual(polynomial("cb234:32 + cb238:32"), polynomial("cb238 * cb234"))
        self.assertEqual(score({"numel_expr": "(cb234:32)*(cb238:32)"},
                               {"numel_expr": "cb238:32*cb234:32"})["size"], "conditional_exact")

    def test_compiler_suffix_keeps_model_identity(self):
        self.assertEqual(benchmark.variant("Abs.13-4"), ("Abs", "13.4"))
        self.assertEqual(benchmark.variant("Abs"), ("Abs", "original"))

    def test_context_track_does_not_leak_into_primary(self):
        manifest = {"provenance": {"vine_analyzer": "/frozen"}, "cases": [{
            "id": "x", "ranges": {"SR33:32": [0, 7]}, "entry": "k",
            "cubin": "k.cubin", "sass": "k.sass", "memberships": [],
        }]}
        jobs = list(benchmark.jobs(manifest))
        self.assertEqual(len(jobs), 4)
        self.assertTrue(all(j["ranges"] is None for j in jobs if j["track"] == "binary"))
        self.assertTrue(all("oracle" not in j and "model_inputs" not in j for j in jobs))
        contextual_vine, = [j for j in jobs if j["track"] == "context" and j["analyzer"] == "vine"]
        self.assertEqual(contextual_vine["context_unused"], ["SR33:32"])
        current = list(benchmark.jobs(manifest, analyzers=('current',)))
        self.assertEqual({job['analyzer'] for job in current}, {'current'})
        self.assertEqual({job['track'] for job in current}, {'binary', 'context'})


class ProcessTests(unittest.TestCase):
    def test_resume_and_timeout_have_durable_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "worker.py").write_text(
                "import json,sys,time\n"
                "from pathlib import Path\n"
                "job=json.loads(Path(sys.argv[1]).read_text())\n"
                "time.sleep(job.get('delay',0))\n"
                "Path(sys.argv[2]).write_text(json.dumps({'status':'ok','elapsed':0,"
                "'unresolved_accesses':[{'origin':'load','reason':'unknown base'}],"
                "'tensors':[{'offset':0,'remaining_index':['unknown(index)'],'coordinate_checks':[]}]}))\n"
            )
            job = {"case": "case", "analyzer": "vine", "track": "binary", "context_unused": []}
            with patch.object(benchmark, "DIRECTORY", root):
                first = benchmark.run_job(job, root, root, 2, "source-hash")
                resumed = benchmark.run_job(job, root, root, 2, "source-hash")
                self.assertEqual(first, resumed)
                self.assertEqual(first['tensors'][0]['remaining_index'], ['unknown(index)'])
                self.assertNotIn('coordinate_checks', first['tensors'][0])
                self.assertEqual(first['unresolved_accesses'], [{'origin': 'load', 'reason': 'unknown base'}])
                timed = benchmark.run_job({**job, "delay": 5}, root, root, .1, "source-hash")
                self.assertEqual(timed["status"], "timeout")
                self.assertEqual(json.loads(Path(timed["raw"]).read_text())["status"], "timeout")
                changed = benchmark.run_job(job, root, root, 2, "changed-source-hash")
                self.assertNotEqual(first["raw"], changed["raw"])


class ScoringTests(unittest.TestCase):
    def test_grid_compatibility_normalizes_only_the_established_launch_abi(self):
        tensor, truth = {"numel_expr": "(32) * (cbc:32)"}, {"numel": 64}
        self.assertEqual(report.argument_score(tensor, truth, "SM90")["size"], "grid_compatible")
        self.assertEqual(report.argument_score(tensor, truth, "SM75")["size"], "symbolic")
        self.assertEqual(report.argument_score({"numel_expr": "cb0:32 * cbc:32"}, truth, "SM90")["size"], "symbolic")
        self.assertEqual(report.argument_score(tensor, {"numel_expr": "32*cbc:32"}, "SM90")["size"], "conditional_exact")

    def test_shared_binary_keeps_each_models_oracle(self):
        members = [{"corpus": "test", "directory": "sm_80", "toolkit": "original",
                    "model": name, "artifact": f"{name}.cubin"} for name in ("a", "b")]
        case = {"id": "shared", "entry": "k", "memberships": members, "oracle": []}
        truths = {membership_key("shared", member): [
            {"offset": 352, "numel": count, "parameter": "x", "shape": [count]}]
            for member, count in zip(members, (64, 32))}
        row = {"case": "shared", "analyzer": "vine", "track": "binary", "elapsed": 1,
               "status": "ok", "tensors": [{"offset": 352, "numel": 64}]}
        groups, scores = report.summarize({"cases": [case]}, [row], truths)
        group, = groups.values()
        self.assertEqual(group["jobs"], 2)
        self.assertEqual(group["sizes"], {"exact": 1, "over": 1})
        self.assertEqual(group["runtime"]["unique_runs"], 1)
        self.assertEqual(group["runtime"]["unique_sum_seconds"], 1)
        self.assertEqual(group["runtime"]["membership_sum_seconds"], 2)
        self.assertEqual([s["scores"][0]["expected_numel"] for s in scores], [64, 32])

    def test_listing_normalization_resolves_targets_but_preserves_predicates(self):
        numeric = "/*0000*/ @!P0 BRA 0x10;\n/*0010*/ EXIT;"
        symbolic = "/*0000*/ @!P0 BRA `(.L_x_0);\n.L_x_0:\n/*0010*/ EXIT;"
        self.assertEqual(report.normalized_listing(numeric), report.normalized_listing(symbolic))
        self.assertNotEqual(report.normalized_listing(numeric.replace("@!P0 ", "")),
                            report.normalized_listing(symbolic))
        numeric_call = "kernel:\n/*0000*/ CALL.REL.NOINC 0x10;\n/*0010*/ RET.REL.NODEC R2 0x0;"
        symbolic_call = ("kernel:\n/*0000*/ CALL.REL.NOINC `($slowpath);\n"
                         "$slowpath:\n/*0010*/ RET.REL.NODEC R2 `(kernel);")
        self.assertEqual(report.normalized_listing(numeric_call), report.normalized_listing(symbolic_call))

    def test_failures_and_each_kernel_input_remain_in_denominator(self):
        membership = {"corpus": "test", "directory": "sm_80", "toolkit": "13.4"}
        cases = [{"id": name, "entry": name, "oracle": [
                    {"offset": 352, "numel": 64, "dtype": "f32", "parameter": "input0_ptr"}],
                  "memberships": [membership, membership]}
                 for name in ("good", "bad")]
        rows = [{"case": name, "analyzer": "vine", "track": "binary", "elapsed": 1,
                 "status": status, "tensors": tensors}
                for name, status, tensors in (
                    ("good", "ok", [{"offset": 352, "numel": 64, "dtype": "f32"}]),
                    ("bad", "timeout", []))]
        groups, scores = report.summarize({"cases": cases}, rows)
        group, = groups.values()
        self.assertEqual(group["mapped_arguments"], 2)
        self.assertEqual(group["sizes"], {"exact": 1, "missing": 1})
        self.assertEqual(group["jobs"], 2)
        self.assertEqual(len(scores), 2)


class FailureInventoryTests(unittest.TestCase):
    def test_exact_count_does_not_hide_incomplete_bounds(self):
        row = {'status': 'ok', 'tensors': [{'offset': 352, 'complete': False}], 'unresolved_accesses': []}
        scores = [{'parameter': 'input0_ptr', 'size': 'exact', 'dtype': 'correct'}]
        self.assertEqual(failures.issues(row, scores), ['1 incomplete buffer bounds'])

    def test_unavailable_reference_alone_is_not_failure(self):
        row = {'status': 'ok', 'tensors': [{'offset': 352, 'complete': True}], 'unresolved_accesses': []}
        scores = [{'parameter': 'x', 'size': 'no_oracle', 'dtype': 'unknown'}]
        self.assertEqual(failures.issues(row, scores), [])

    def test_timeout_and_weak_count_are_visible(self):
        self.assertEqual(failures.issues({'status': 'timeout', 'tensors': []}, []), ['timeout'])
        row = {'status': 'ok', 'tensors': [{'offset': 352, 'complete': True}], 'unresolved_accesses': []}
        scores = [{'parameter': 'x', 'size': 'grid_compatible', 'dtype': 'incorrect'}]
        self.assertEqual(failures.issues(row, scores), ['x: grid_compatible', 'x: incorrect dtype'])

    def test_latest_keeps_membership_oracles_and_context_track(self):
        members = [{'corpus': 'test', 'artifact': f'{name}.cubin'} for name in ('a', 'b')]
        case = {'id': 'c', 'arch': 'SM90', 'entry': 'k', 'ranges': {'n': [1, 1]}, 'oracle': []}
        result = {'status': 'ok', 'tensors': [{'offset': 352, 'numel': 64, 'complete': True}], 'unresolved_accesses': []}
        update = {'cases': [{'id': 'c', 'memberships': members, 'results': {'after': result},
                             'raw': '/tmp/followup.after.json'}]}
        oracles = {membership_key('c', member): [{'offset': 352, 'numel': count, 'parameter': 'x'}]
                   for member, count in zip(members, (64, 32))}
        records = failures.latest({'cases': [case]}, update, oracles, report.argument_score)
        self.assertEqual([r['track'] for r in records], ['context', 'context'])
        self.assertEqual([r['scores'][0]['size'] for r in records], ['exact', 'over'])
        self.assertFalse(records[0]['issues'])
        self.assertEqual(records[1]['issues'], ['x: over'])
        self.assertTrue(all(r['row']['raw'] == '/tmp/followup.after.json' for r in records))


if __name__ == "__main__":
    unittest.main()
