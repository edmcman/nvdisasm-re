import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path


RESEARCH = Path(__file__).resolve().parents[1]
ROOT = RESEARCH.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(RESEARCH)]

from oracle import constant


def current(path, entry, ranges, proof_limits=None, discovery_settings=None):
    from infer_types import kernel
    import memory_types
    from common_shapes import CommonShapes
    from type_system import InferenceError

    try:
        start = time.monotonic()
        graph = kernel(path, entry)
        lifted = time.monotonic()
        inference, memory = memory_types.infer(graph, ranges)
        typed = time.monotonic()
        report = inference.report()
        analysis = CommonShapes(inference, ranges, proof_limits=proof_limits, discovery_settings=discovery_settings)
        shapes = analysis.report()
        tensors = []
        for tensor in shapes["tensors"]:
            match = re.fullmatch(r"cb([0-9a-f]+)", tensor["buffer"])
            if not match:
                continue
            typ = report["inputs"].get(f'{tensor["buffer"]}:64', "")
            dtype = re.search(r"ptr\d+<global, ([^,>]+)", typ)
            dimensions = [constant(d) for d in tensor["dimensions"]]
            complete = tensor["dimensions_recovered"]
            import math
            tensors.append({
                "offset": int(match[1], 16),
                "dtype": dtype[1] if dtype and re.fullmatch(r"[fi]\d+|bool", dtype[1]) else None,
                "dimensions": tensor["dimensions"], "complete": complete,
                "numel": math.prod(dimensions) if complete and all(d is not None for d in dimensions) else None,
                "numel_expr": " * ".join(f"({d})" for d in tensor["dimensions"]) if complete and any(d is None for d in dimensions) else None,
                "coordinate_checks": tensor["coordinate_checks"],
                "remaining_index": tensor["remaining_index"],
            })
        offsets = {t["offset"] for t in tensors}
        for name, typ in report["inputs"].items():
            match = re.fullmatch(r"cb([0-9a-f]+):64", name)
            dtype = re.search(r"ptr\d+<global, ([^,>]+)", typ)
            if match and dtype and int(match[1], 16) not in offsets:
                tensors.append({
                    "offset": int(match[1], 16),
                    "dtype": dtype[1] if re.fullmatch(r"[fi]\d+|bool", dtype[1]) else None,
                    "dimensions": [], "complete": False, "numel": None, "numel_expr": None,
                })
        return {
            "status": "ok", "tensors": tensors, "shapes": shapes, "types": report,
            "unresolved_accesses": shapes["residuals"],
            "memory": memory.report(),
            "word_proofs": analysis.analysis.exact.report(),
            "hypotheses": shapes["hypotheses"], "discovery": shapes["discovery"],
            "phases": {"lift": lifted - start, "types": typed - lifted, "bounds": time.monotonic() - typed},
        }
    except InferenceError as error:
        return {"status": "unsupported", "diagnostic": str(error), "tensors": []}


def vine(path, entry, analyzer, metadata=True, grid=None):
    sys.path.insert(0, str(analyzer))
    import sassparse
    import tensors

    kernels = sassparse.load(str(path), ignore_nvinfo=not metadata)
    selected = [k for k in kernels if k.name == entry]
    if len(selected) != 1:
        return {"status": "parse_error", "diagnostic": f"expected one {entry!r}, found {len(selected)}", "tensors": []}
    interpreter, recovered = tensors.analyse_kernel(selected[0], grid)
    return {
        "status": "ok", "unresolved": interpreter.partial,
        "tensors": [{**t.describe(), "offset": t.off, "complete": False,
                     "patterns": t.patterns} for t in recovered],
        "context_used": {"grid": grid, "metadata": metadata},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    start = time.monotonic()
    try:
        match job["analyzer"]:
            case "current":
                from discovery import DiscoverySettings
                result = current(Path(job["cubin"]), job["entry"], job.get("ranges"),
                                 discovery_settings=DiscoverySettings(**job.get("discovery", {})))
            case "vine":
                result = vine(Path(job["sass"]), job["entry"], Path(job["vine_analyzer"]),
                              job.get("metadata", True), job.get("grid"))
            case _:
                raise ValueError(job["analyzer"])
    except Exception as error:
        result = {"status": "error", "diagnostic": f"{type(error).__name__}: {error}",
                  "traceback": traceback.format_exc(), "tensors": []}
    result["elapsed"] = time.monotonic() - start
    args.output.write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
