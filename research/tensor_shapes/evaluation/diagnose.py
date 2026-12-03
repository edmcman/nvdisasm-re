import argparse
import cProfile
import json
import signal
import time
from pathlib import Path

import benchmark
import worker


class SampleFinished(BaseException):
    # Inference fallbacks must not absorb the sampling deadline.
    pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--warmup", type=float, default=0)
    parser.add_argument("--name", default="timeout-profile")
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.output / "results.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["analyzer"] == "current" and r["status"] == "timeout")
    job = benchmark.read_json(Path(row["raw"]).with_name("job.json"))
    profile = cProfile.Profile()
    status = "completed"

    def finish(*_):
        raise SampleFinished

    def start(*_):
        signal.signal(signal.SIGALRM, finish)
        profile.enable()
        signal.setitimer(signal.ITIMER_REAL, args.seconds)

    started = time.monotonic()
    if args.warmup:
        signal.signal(signal.SIGALRM, start)
        signal.setitimer(signal.ITIMER_REAL, args.warmup)
    else:
        start()
    try:
        worker.current(Path(job["cubin"]), job["entry"], job.get("ranges"))
    except SampleFinished:
        status = "sampled"
    finally:
        profile.disable()
        signal.setitimer(signal.ITIMER_REAL, 0)
    elapsed = time.monotonic() - started
    profile.create_stats()
    functions = [{
        "file": str(Path(filename).relative_to(benchmark.ROOT)) if filename.startswith(str(benchmark.ROOT)) else Path(filename).name,
        "line": line, "function": name, "primitive_calls": values[0],
        "calls": values[1], "self_seconds": values[2], "cumulative_seconds": values[3],
    } for (filename, line, name), values in profile.stats.items()]
    result = {"case": row["case"], "entry": job["entry"], "cubin": job["cubin"],
              "status": status, "seconds": elapsed, "sample_limit_seconds": args.seconds,
              "warmup_seconds": args.warmup,
              "verification_credit": False,
              "top_functions": sorted(functions, key=lambda r: r["cumulative_seconds"], reverse=True)[:25]}
    benchmark.write_json(args.output / f"{args.name}.json", result)
    profile.dump_stats(benchmark.ROOT / f".cache/shape-evaluation/{args.name}.pstats")
    print(f'{job["entry"]}: {status} after {elapsed:.1f}s; no verification credit')


if __name__ == "__main__":
    main()
