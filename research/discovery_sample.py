"""Evaluate a retained discovery sample with its original geometry and seed."""
import argparse, importlib.util, json, multiprocessing, resource, sys, time
from collections import Counter
from pathlib import Path
from sass.decode import cubin
from sass.emulate import discovery


def run(job):
    row, output, approximate, baseline = job
    if baseline:
        def module(name):
            spec = importlib.util.spec_from_file_location(name, Path(baseline)/(name+'.py'))
            value = importlib.util.module_from_spec(spec)
            sys.modules[name] = value
            spec.loader.exec_module(value)
            return value
        engine = module('discovery')
        engine.discovery_trace = module('discovery_trace')
    else: engine = discovery
    started = time.monotonic()
    result = dict(id=row['id'], backend=row['backend'], sm=row['sm'])
    try:
        image = cubin.kernel_image(Path(row['path']).read_bytes(), row['name'], base=None)
        options = {} if baseline else dict(approximate=approximate)
        case = engine.generate(image, grid=row['grid'], block=row['block'], seed=row.get('seed', 0), **options)
        result.update(status=getattr(case, 'status', 'verified'), stats=case.stats)
        (Path(output)/f"{row['id']}.json").write_text(json.dumps(case.json()))
    except (RuntimeError, ValueError) as error:
        result.update(status='failed', error=str(error))
    return dict(result, seconds=round(time.monotonic()-started, 4), rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--approximate', action='store_true')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(args.jobs.read_text())
    start = time.monotonic()
    counts = Counter()
    with multiprocessing.get_context('spawn').Pool(args.workers) as pool, (args.output/'results.jsonl').open('w') as dest:
        for result in pool.imap_unordered(run, ((row, str(args.output), args.approximate, str(args.baseline or '')) for row in jobs)):
            dest.write(json.dumps(result)+'\n'); dest.flush()
            counts[result['status']] += 1
            print(sum(counts.values()), dict(counts), flush=True)
    (args.output/'summary.json').write_text(json.dumps(dict(counts=counts, seconds=time.monotonic()-start), indent=2)+'\n')


if __name__ == '__main__': main()
