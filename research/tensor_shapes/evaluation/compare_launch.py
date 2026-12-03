# /// script
# requires-python = ">=3.13"
# dependencies = ["lz4", "z3-solver==5.3.3"]
# ///
import argparse
import ast
import concurrent.futures
import time
from pathlib import Path

import benchmark


def analyze(job, baseline):
    import worker
    import common_constraints

    if baseline:
        tree = ast.parse(baseline)
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'CommonConstraints')
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'launch_constraints')
        namespace = dict(vars(common_constraints))
        exec(compile(ast.Module(body=[method], type_ignores=[]), '<baseline launch_constraints>', 'exec'), namespace)
        common_constraints.CommonConstraints.launch_constraints = namespace['launch_constraints']
    start = time.monotonic()
    result = worker.current(Path(job['cubin']), job['entry'], job.get('ranges'))
    return {**result, 'elapsed': time.monotonic() - start}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', default='HEAD')
    parser.add_argument('--output', type=Path, default=benchmark.DIRECTORY / 'launch-comparison')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    baseline = benchmark.git(benchmark.ROOT, 'show', f'{args.baseline}:research/tensor_shapes/common_constraints.py').decode()
    manifest = benchmark.read_json(benchmark.DIRECTORY / 'results/manifest.json')
    selected = [case for case in manifest['cases'] if any(
        m['corpus'] == 'vine_main' and m['toolkit'] == 'original'
        and m['directory'] in ('sm_75', 'sm_80', 'sm_90')
        and m['model'] in ('Abs', 'Sum-dim1', 'Conv2d-3x3', 'ReflectionPad2d')
        for m in case['memberships'])]
    recorded = benchmark.read_json(benchmark.ROOT / 'research/tensor_shapes/common_results/manifest.json')
    handwritten = [case for case in manifest['cases'] if any(m['corpus'] == 'handwritten' for m in case['memberships'])]
    if len(selected) != 18 or len(handwritten) != 12:
        raise RuntimeError(f'expected 18 TVM and 12 handwritten entries, got {len(selected)} and {len(handwritten)}')
    start = time.monotonic()
    rows = []
    # A fresh process for each job keeps the baseline method isolated.
    for case in selected + handwritten:
        variants = (('before', baseline), ('after', None)) if case in selected else (('after', None),)
        results = {}
        for variant, source in variants:
            with concurrent.futures.ProcessPoolExecutor(max_workers=1) as pool:
                results[variant] = pool.submit(analyze, case, source).result(timeout=600)
            benchmark.write_json(args.output / f"{case['id']}.{variant}.json", results[variant])
        row = {k: case[k] for k in ('id', 'arch', 'entry', 'memberships', 'sha256')}
        row['results'] = {variant: {k: result[k] for k in ('status', 'elapsed', 'phases', 'tensors')}
                          for variant, result in results.items()}
        if case in handwritten:
            original = next(r for r in recorded['entries'] if r['entry'] == case['entry'])
            row['recorded_sm90_shapes_unchanged'] = original['shapes'] == results['after']['shapes']
        else:
            row['shapes_unchanged'] = results['before']['shapes'] == results['after']['shapes']
        rows.append(row)
        benchmark.write_json(args.output / 'comparison.json', {
            'baseline_revision': benchmark.git(benchmark.ROOT, 'rev-parse', args.baseline).decode().strip(),
            'baseline_source_sha256': benchmark.digest(baseline.encode()),
            'source_sha256': {str(p.relative_to(benchmark.ROOT)): benchmark.digest(p.read_bytes())
                              for p in [*sorted(benchmark.DIRECTORY.parent.glob('*.py')),
                                        benchmark.ROOT / 'src/sass/launch.py', Path(__file__)]},
            'wall_seconds': time.monotonic() - start, 'cases': rows})
        print(case['arch'], case['entry'], {v: round(r['elapsed'], 2) for v, r in results.items()}, flush=True)
    assert all(r.get('recorded_sm90_shapes_unchanged', True) for r in rows)
    assert all(r['shapes_unchanged'] for r in rows if r['arch'] == 'SM90' and 'shapes_unchanged' in r)


if __name__ == '__main__': main()
