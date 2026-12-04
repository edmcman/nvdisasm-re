import argparse
import contextlib
import sys
import time
from collections import Counter
from pathlib import Path

import benchmark


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--vine", type=Path, default=Path.home() / "Projects/vine")
    parser.add_argument("--cache", type=Path, default=benchmark.ROOT / ".cache/shape-evaluation")
    args = parser.parse_args()
    manifest = benchmark.read_json(args.output / "manifest.json")
    revision, source = benchmark.snapshot(
        args.vine, manifest["provenance"]["main_revision"], args.cache / "policy-snapshots",
        ["src", "launch", "pyproject.toml"])
    sys.path.insert(0, str(source / "src"))
    from vine.parser import sass_facts, toolchains

    started = time.monotonic()
    binaries = {}
    for case in manifest["cases"]:
        binaries.setdefault(case["sha256"], []).append(case)
    measured, records, counts = {}, [], Counter()
    with (args.cache / "policy-debug.txt").open("w") as log, contextlib.redirect_stdout(log):
        for artifact in manifest["artifacts"]:
            sha = artifact["sha256"]
            case = binaries[sha][0]
            if sha not in measured:
                facts = sass_facts.collect_facts(Path(case["sass"]).read_text())
                adapter = toolchains.select(facts)
                keys = []
                for entry_case in binaries[sha]:
                    for parameter in entry_case["metadata"].get("parameters", []):
                        offset = entry_case["metadata"]["parameter_base"] + parameter["offset"]
                        keys.append(adapter.buffer_keys(entry_case["entry"], offset,
                                                         facts.param_region_sizes.get(entry_case["entry"])))
                measured[sha] = {
                    "selected_adapter": adapter.name,
                    "metadata_order": adapter.metadata_order(facts),
                    "parameter_identity_claim": any(keys),
                    "detector_scores": {cls.name: cls.detect(facts) for cls in toolchains.TOOLCHAINS},
                }
            directory = Path(artifact["path"]).parts[-2]
            origin = ("nvcc-source" if artifact["corpus"] == "handwritten"
                      else "iree" if directory.endswith("_iree") else "tvm-cuda")
            result = {"corpus": artifact["corpus"], "artifact": artifact["path"],
                      "actual_producer": origin, "sha256": sha, **measured[sha]}
            records.append(result)
            counts[artifact["corpus"], directory, origin, result["selected_adapter"],
                   bool(result["metadata_order"]), result["parameter_identity_claim"]] += 1
    benchmark.write_json(args.output / "policy.json", {
        "revision": revision, "seconds": time.monotonic() - started,
        "source_sha256": {name: benchmark.digest((source / name).read_bytes()) for name in (
            "src/vine/parser/toolchains.py", "src/vine/parser/sass_facts.py")},
        "scope": "Compiler detection and policy claims; does not infer shapes or verify host launch/alias truth",
        "groups": [{"corpus": c, "directory": d, "actual_producer": p, "selected_adapter": a,
                    "metadata_order_claim": m, "parameter_identity_claim": b, "artifacts": n}
                   for (c, d, p, a, m, b), n in sorted(counts.items())],
        "artifacts": records,
    })
    print(f"Audited {len(records)} artifact memberships, {len(measured)} distinct binaries "
          f"in {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
