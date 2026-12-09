"""Compare the frozen shape prototypes across complete VINE corpora, including regressions."""
import argparse
import json
import multiprocessing
import re
import signal
import sys
import time
import traceback
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from math import prod
from pathlib import Path
from unittest.mock import patch

from research import shape_mechanisms
from sass.check import shapes, vine
from sass.decode import cubin
from sass.semantics import bitvec, evaluate
from sass.shapes import index, types
from sass.symbolic import execute, normal

MODES = ("baseline", "launch_only", "guarded", "shared", "combined")
INVALID_GEOMETRY = {"overlapping shared writers"}


@contextmanager
def budget(seconds):
    def expired(signum, frame): raise shape_mechanisms.Refused("time budget exceeded")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try: yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def measure(f, *args, seconds=10, **kwargs):
    start = time.perf_counter()
    try:
        with budget(seconds): result = f(*args, **kwargs)
    except shape_mechanisms.Refused as e: result = dict(refused=str(e))
    except evaluate.Unknown as e: result = dict(refused=f"unbound input: {e}")
    except Exception:
        result = dict(error=traceback.format_exc())
    return result | dict(seconds=time.perf_counter() - start)


def concrete(launch): return {prefix + d: launch.get(prefix + d, 1) for prefix in ("tid.", "ctaid.") for d in "xyz"}


def inputs(expressions, allowed):
    if any(bitvec.leaves(e, "load") for e in expressions): raise shape_mechanisms.Refused("memory-dependent index or condition")
    unknown = {p.args[0] for e in expressions for p in bitvec.leaves(e) if p.args[0] not in allowed}
    if unknown: raise shape_mechanisms.Refused("unbound inputs: " + ", ".join(sorted(unknown)))


def enumerate_view(k, launch):
    if k.trips: raise shape_mechanisms.Refused("enumeration requires a loop-free kernel")
    limits = concrete(launch)
    if prod(limits.values()) > 100_000: raise shape_mechanisms.Refused("finite domain exceeds budget")
    constants = {"n" + d: n for d, n in limits.items()}
    inputs([e for i in k.indices for e in (i.offset.expr(normal.WIDE), i.condition)], limits.keys() | constants.keys())
    return shape_mechanisms.guarded(k, limits, constants)


def shared_view(kernel, accesses, launch):
    limits = concrete(launch)
    pointers = {f"arg{i}" for i, p in enumerate(kernel.image["parameters"]) if p["size"] == 8}
    solve = execute.counted(kernel.trips)
    expressions = [solve(e) for a in accesses for e in (a.address, a.condition)]
    special = {p.args[0] for e in expressions for p in bitvec.leaves(e) if p.args[0].startswith("SR_CgaCtaId@")}
    loops = {f"i.{t.header:#x}" for t in kernel.trips}
    inputs(expressions, limits.keys() | {"n" + d for d in limits} | pointers | special | loops)
    if any(p.args[0] in pointers for a in accesses for p in bitvec.leaves(solve(a.condition))):
        raise shape_mechanisms.Refused("pointer-dependent condition")
    return shape_mechanisms.shared(kernel, accesses, limits)


def consensus(reports, discard_invalid=False):
    usable = [r for r in reports if not (discard_invalid and r.get("refused") in INVALID_GEOMETRY)]
    if not usable or any("arguments" not in r for r in usable): return None
    predicted = [{arg: (a["dims"], a.get("dtype")) for arg, a in r["arguments"].items()} for r in usable]
    return usable[0]["arguments"] if all(p == predicted[0] for p in predicted) else None


def predictions(before, guarded, shared):
    return {"baseline": before, "guarded": before | (guarded or {}), "shared": before | (shared or {}),
            "combined": before | (shared if shared is not None else guarded or {})}


def baseline(signature, launch):
    env = {"n" + d: n for d, n in launch.items()}
    return {a.arg: dict(dims=[types.value(e, env) for _, e in a.dims], dtype=a.dtype) for a in signature.arguments}


def task(job):
    path, name, seconds = job
    path = Path(path)
    model = vine.model(path)
    host, cu = ((path.parent / f"{model}{suffix}").read_text() for suffix in (".host.c", ".cu"))
    data = path.read_bytes()
    start = time.perf_counter()
    record = dict(corpus=path.parent.name, file=path.name, model=model, kernel=name, cubin_sha256=sha256(data).hexdigest())
    try:
        kernel = execute.Kernel(cubin.kernel_image(data, name))
        accesses = kernel.run()
        with patch.object(execute, "analysis", return_value=(accesses, kernel.trips)):
            k = index.kernel(data, name)
        signature = types.signature(k)
    except execute.Unsupported as e:
        return record | dict(unsupported=str(e), analysis_seconds=time.perf_counter() - start)
    except Exception:
        return record | dict(error=traceback.format_exc(), analysis_seconds=time.perf_counter() - start)
    record["analysis_seconds"] = time.perf_counter() - start
    pointer_count = sum(size == 8 for size in k.parameters)
    known = vine.launch(host, cu, name, pointer_count)
    before = baseline(signature, known)
    try: launches = shape_mechanisms.candidates(host, cu, name, pointer_count)
    except shape_mechanisms.Refused: launches = []
    reports = {"guarded": [], "shared": []}
    for launch in launches:
        reports["guarded"].append(measure(enumerate_view, k, launch, seconds=seconds) | dict(launch=launch))
        reports["shared"].append(measure(shared_view, kernel, accesses, launch, seconds=seconds) | dict(launch=launch))
    accepted = {method: consensus(rs, discard_invalid=method == "shared") for method, rs in reports.items()}
    predicted = predictions(before, accepted["guarded"], accepted["shared"])
    viable = [r for r in reports["shared"] if r.get("refused") not in INVALID_GEOMETRY]
    resolved = viable[0]["launch"] if accepted["shared"] is not None and len(viable) == 1 else known
    predicted["launch_only"] = baseline(signature, resolved)
    for method in ("guarded", "shared", "combined"):
        predicted[method] = {arg: a | dict(dtype=a.get("dtype", before.get(arg, {}).get("dtype", "b32"))) for arg, a in predicted[method].items()}
    record |= dict(launch=known, resolved_launch=resolved, attempts=reports,
                   accepted={method: a is not None for method, a in accepted.items()}, arguments=[])
    truth = shapes.signatures(host).get(re.sub(r"_kernel(_\d+)?$", "", name), {})
    names = shapes.parameters(cu).get(name, [])
    for arg in before:
        argument = names[arg] if arg < len(names) else None
        r = dict(arg=arg, name=argument)
        match truth.get(argument):
            case None: r["excluded"] = "no_oracle"
            case (None, _): r["excluded"] = "symbolic oracle"
            case (dims, dtype):
                r |= dict(truth=dims, dtype=dtype, modes={mode: dict(dims=predicted[mode][arg]["dims"],
                          dtype=predicted[mode][arg]["dtype"], score=shapes.score(predicted[mode][arg]["dims"], dims)) for mode in MODES})
        record["arguments"].append(r)
    return record


def summary(records):
    totals = {corpus: {mode: Counter() for mode in MODES} for corpus in sorted({r["corpus"] for r in records})}
    transitions = {mode: Counter() for mode in MODES if mode != "baseline"}
    errors, outcomes = [], {method: Counter() for method in ("guarded", "shared")}
    accepted = {method: Counter() for method in outcomes}
    for k in records:
        match k:
            case {"unsupported": _}:
                for c in totals[k["corpus"]].values(): c["unsupported kernels"] += 1
            case {"error": _}: errors.append(k)
            case _:
                for method, attempts in k["attempts"].items():
                    accepted[method]["accepted" if k["accepted"][method] else "fallback"] += 1
                    if not attempts: outcomes[method]["launch unavailable"] += 1
                    for a in attempts:
                        outcomes[method][a.get("refused", "error" if "error" in a else "success")] += 1
                        if "error" in a: errors.append(dict(corpus=k["corpus"], file=k["file"], kernel=k["kernel"], method=method, error=a["error"]))
                for a in k["arguments"]:
                    if "excluded" in a:
                        for c in totals[k["corpus"]].values(): c[a["excluded"]] += 1
                        continue
                    old = a["modes"]["baseline"]["score"]
                    for mode, prediction in a["modes"].items():
                        verdict = prediction["score"]
                        totals[k["corpus"]][mode][verdict] += 1
                        if mode != "baseline": transitions[mode][old + " -> " + verdict] += 1
    changed = [dict(corpus=k["corpus"], file=k["file"], kernel=k["kernel"], **a) for k in records for a in k.get("arguments", [])
               if "modes" in a and any(p != a["modes"]["baseline"] for p in a["modes"].values())]
    return dict(totals=totals, transitions=transitions, accepted_kernels=accepted, outcomes=outcomes, errors=errors, changed=changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--model")
    parser.add_argument("--resume", type=Path, help="retry timed-out kernels in an earlier report")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_hashes, start = shape_mechanisms.sources(), time.perf_counter()
    previous = json.loads(args.resume.read_text()) if args.resume else None
    if previous:
        if previous["source_sha256"] != source_hashes or previous["experiment_sha256"] != sha256(Path(shape_mechanisms.__file__).read_bytes()).hexdigest():
            raise RuntimeError("resume requires unchanged analysis and prototype sources")
        jobs = [(str(args.artifacts / r["corpus"] / r["file"]), r["kernel"], args.seconds) for r in previous["records"]
                if any(a.get("refused") == "time budget exceeded" for rs in r.get("attempts", {}).values() for a in rs)]
    else:
        jobs = [(str(path), name, args.seconds) for corpus in ("sm_90", "sm_90_opt")
                for path in sorted((args.artifacts / corpus).glob("*.cubin")) if args.model is None or vine.model(path) == args.model
                for name in execute.kernels(path.read_bytes())]
    records = []
    print(f"kernels={len(jobs)} workers={args.workers} budget={args.seconds}s per method and launch", flush=True)
    with multiprocessing.get_context("spawn").Pool(args.workers, maxtasksperchild=16) as pool:
        for record in pool.imap_unordered(task, jobs):
            records.append(record)
            if previous or len(records) % 25 == 0 or len(records) == len(jobs):
                print(f"{len(records)}/{len(jobs)} elapsed={time.perf_counter() - start:.1f}s last={record['corpus']}/{record['file']}:{record['kernel']}", flush=True)
    if shape_mechanisms.sources() != source_hashes: raise RuntimeError("analysis sources changed during the run")
    resume = None
    if previous:
        key = lambda r: (r["corpus"], r["file"], r["kernel"])
        resume = dict(report=str(args.resume), report_sha256=sha256(args.resume.read_bytes()).hexdigest(),
                      retried_kernels=len(jobs), previous_wall_seconds=previous["wall_seconds"])
        records = list(({key(r): r for r in previous["records"]} | {key(r): r for r in records}).values())
    records.sort(key=lambda r: (r["corpus"], r["file"], r["kernel"]))
    result = dict(source_sha256=source_hashes, experiment_sha256=sha256(Path(shape_mechanisms.__file__).read_bytes()).hexdigest(),
                  evaluator_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), workers=args.workers,
                  seconds_per_method_launch=args.seconds, wall_seconds=time.perf_counter() - start, kernels=len(records),
                  resume=resume, **summary(records), records=records)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("wall_seconds", "totals", "accepted_kernels")}, indent=2), flush=True)
    if result["errors"]:
        print(f"unexpected errors={len(result['errors'])}; see report", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__": main()
