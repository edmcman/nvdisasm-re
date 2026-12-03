# /// script
# requires-python = ">=3.13"
# dependencies = ["lz4", "z3-solver==5.3.3"]
# ///
import time
from pathlib import Path

import benchmark
import worker


def main():
    output = benchmark.DIRECTORY / 'bounds-comparison'
    output.mkdir(exist_ok=True)
    manifest = benchmark.read_json(benchmark.DIRECTORY / 'results/manifest.json')
    cases = {case['id']: case for case in manifest['cases']}
    prior = benchmark.DIRECTORY / 'launch-comparison/comparison.json'
    selected = [row for row in benchmark.read_json(prior)['cases'] if 'before' in row['results']]
    start, rows = time.monotonic(), []
    for previous in selected:
        case = cases[previous['id']]
        result = worker.current(Path(case['cubin']), case['entry'], None)
        raw = output / f"{case['id']}.after.json"
        benchmark.write_json(raw, result)
        rows.append({**{k: case[k] for k in ('id', 'arch', 'entry', 'memberships', 'sha256')},
                     'raw': str(raw),
                     'results': {'before': previous['results']['after'],
                                 'after': {k: result[k] for k in ('status', 'phases', 'tensors')}},
                     'shapes_unchanged': result['shapes'] == benchmark.read_json(
                         prior.parent / f"{case['id']}.after.json")['shapes']})
        print(case['arch'], case['entry'], sum(t['complete'] for t in result['tensors']),
              '/', len(result['tensors']), flush=True)
    benchmark.write_json(output / 'comparison.json', {
        'baseline': str(prior.relative_to(benchmark.ROOT)),
        'baseline_sha256': benchmark.digest(prior.read_bytes()),
        'revision': benchmark.git(benchmark.ROOT, 'rev-parse', 'HEAD').decode().strip(),
        'source_sha256': {str(p.relative_to(benchmark.ROOT)): benchmark.digest(p.read_bytes())
                          for p in [*sorted(benchmark.DIRECTORY.parent.glob('*.py')), Path(__file__).resolve()]},
        'wall_seconds': time.monotonic() - start, 'cases': rows})


if __name__ == '__main__': main()
