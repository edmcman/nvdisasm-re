# /// script
# requires-python = ">=3.13"
# dependencies = ["lz4", "z3-solver==5.3.3"]
# ///
import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sass.decode import cubin
from sass import paths
from oracle import input_oracle, model_inputs


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, default=str) + "\n")
    temporary.replace(path)


def git(repository, *args):
    return subprocess.check_output(["git", "-C", str(repository), *args])


def snapshot(repository, revision, destination, members):
    commit = git(repository, "rev-parse", revision).decode().strip()
    target = destination / commit
    if not (target / ".complete").exists():
        target.mkdir(parents=True, exist_ok=True)
        archive = git(repository, "archive", commit, *members)
        with tarfile.open(fileobj=io.BytesIO(archive)) as stream:
            stream.extractall(target, filter="data")
        (target / ".complete").write_text(commit + "\n")
    return commit, target


def instructions(text):
    return [(int(m[1], 16), " ".join(m[2].split())) for m in re.finditer(
        r"^\s*/\*([0-9a-fA-F]+)\*/\s*([^;\n]+);", text, re.M)]


def variant(stem):
    return (stem.removesuffix(".13-4"), "13.4" if stem.endswith(".13-4") else "original")


HANDWRITTEN = {
    "kc_asum_simple": ("KCAsumParams", {"x": "n", "result": "1"}),
    "kc_axpy": ("KCAxpyParams", {"y": "n", "x": "n"}),
    "kc_dot_partial": ("KCDotPartialParams", {"x": "n", "y": "n", "partial": "gridDim.x"}),
    "kc_dot_reduce": ("KCDotReduceParams", {"partial": "n_partials", "result": "1"}),
    "kc_gemv_n_simple": ("KCGemvParams", {"A": "M*N", "x": "N", "y": "M"}),
    "kc_nrm2_partial": ("KCNrm2PartialParams", {"x": "n", "partial": "gridDim.x"}),
    "kc_nrm2_final": ("KCNrm2FinalParams", {"partial": "n_partials", "result": "1"}),
    "kc_nrm2_unrolled": ("KCNrm2UnrolledParams", {"x": "n", "partial": "gridDim.x"}),
    "kc_nrm2_with_imnmx": ("KCNrm2ImnmxParams", {"x": "n", "partial": "gridDim.x"}),
    "kc_sgemm_naive": ("KCSgemmParams", {"C": "M*N", "A": "M*K", "B": "K*N"}),
    "kc_sgemm_tiled": ("KCSgemmTiledParams", {"C": "M*N", "A": "M*K", "B": "K*N"}),
    "kc_strsm_lower_8x8": ("KCTrsmParams", {"L": "64", "X": "64"}),
}


def handwritten_oracle(source, entry, image):
    struct, shapes = HANDWRITTEN[entry]
    body = re.search(r"\bstruct\s+" + struct + r"\s*\{([^}]+)\}", source)[1]
    body = re.sub(r"//[^\n]*", "", body)
    fields, position = {}, image["parameter_base"] + image["parameters"][0]["offset"]
    for declaration in body.split(";"):
        names = re.findall(r"\b\w+\b", declaration)
        if not names:
            continue
        size = 8 if "*" in declaration else 4
        position = (position + size - 1) // size * size
        fields[names[-1]] = position
        position += size
    records = []
    for name, expression in shapes.items():
        for field, offset in fields.items():
            expression = re.sub(r"\b" + field + r"\b", f"cb{offset:x}:32", expression)
        expression = expression.replace("gridDim.x", "cbc:32")
        records.append({
            "parameter": name, "offset": fields[name], "dtype": "f32",
            "numel": int(expression) if expression.isdecimal() else None,
            "numel_expr": None if expression.isdecimal() else expression,
            "evidence": f"kernel.cu: {struct}.{name}; source indexing and declared matrix layout",
        })
    return records


def prepare(args):
    started = time.monotonic()
    output = args.output.resolve()
    cache = args.cache.resolve()
    bundled = ROOT / ".venv/lib/python3.13/site-packages/nvidia/cu13/bin/nvdisasm"
    disassembler = Path(args.nvdisasm or (bundled if bundled.exists() else shutil.which(str(paths.NVDISASM)))).resolve()
    disassembler_hash = digest(disassembler.read_bytes())
    current_revision = git(ROOT, "rev-parse", "HEAD").decode().strip()
    vine_revision, analyzer = snapshot(args.vine, args.vine_ref, cache / "snapshots", ["find_tensors"])
    main_revision, main = snapshot(args.vine, args.main_ref, cache / "snapshots", ["artifacts"])
    historical_revision, historical = snapshot(args.vine, args.vine_ref, cache / "historical", ["artifacts"])
    manifest = read_json(ROOT / "research/tensor_shapes/common_results/manifest.json")
    candidates = [(p, root, label) for root, label in ((main, "vine_main"), (historical, "vine_historical"))
                  for p in sorted((root / "artifacts").glob("*/*.cubin"))]
    candidates += [(args.handwritten / r["kernel"] / f'{r["kernel"]}_sm90.elf', args.handwritten, "handwritten")
                   for r in manifest["entries"]]
    # A handwritten cubin can contain both recorded entries.
    candidates = list(dict.fromkeys(candidates))
    cases, artifacts = {}, []
    for number, (path, root, corpus_name) in enumerate(candidates, 1):
        data = path.read_bytes()
        sha = digest(data)
        canonical = cache / "disassembly" / disassembler_hash / f"{sha}.sass"
        preparation_error = None
        preparation_started = time.monotonic()
        if not canonical.exists():
            canonical.parent.mkdir(parents=True, exist_ok=True)
            disassembly = subprocess.run([str(disassembler), str(path)], capture_output=True, timeout=60)
            if disassembly.returncode:
                preparation_error = disassembly.stderr.decode(errors="replace")
            else:
                canonical.write_bytes(disassembly.stdout)
        provided = path.with_suffix(".sass")
        artifact = {
            "corpus": corpus_name, "path": str(path.relative_to(root)), "sha256": sha,
            "sass_sha256": digest(provided.read_bytes()) if provided.exists() else None,
            "canonical_sass_sha256": digest(canonical.read_bytes()) if canonical.exists() else None,
            "listing_instructions_match": instructions(provided.read_text()) == instructions(canonical.read_text())
            if provided.exists() and canonical.exists() else None,
            "preparation_seconds": time.monotonic() - preparation_started,
            "preparation_error": preparation_error,
        }
        artifacts.append(artifact)
        stem, toolkit = variant(path.stem)
        directory = path.parent.name
        source = path.with_name(stem + ".cu")
        python = path.with_name(stem + ".py")
        entries = [n.removeprefix(".text.") for n in cubin.text_sections(data)]
        for entry in entries:
            if corpus_name == "handwritten" and entry not in HANDWRITTEN:
                continue
            key = sha + ":" + entry
            membership = {"corpus": corpus_name, "directory": directory, "model": stem,
                          "toolkit": toolkit, "artifact": artifact["path"]}
            if key in cases:
                cases[key]["memberships"].append(membership)
                continue
            try:
                image = cubin.kernel_image(data, entry)
                truth = (handwritten_oracle((path.parent / "kernel.cu").read_text(), entry, image)
                         if corpus_name == "handwritten" else
                         input_oracle(python.read_text(), source.read_text(), entry, image["parameters"], image["parameter_base"])
                         if python.exists() and source.exists() else [])
                metadata = {k: image[k] for k in ("parameter_base", "parameters")}
                metadata_error = None
            except (ValueError, KeyError) as error:
                truth, metadata = [], {}
                metadata_error = str(error)
            cases[key] = {
                "id": digest(key.encode())[:24], "sha256": sha, "entry": entry,
                "arch": cubin.elf_arch(data), "cubin": str(path), "sass": str(canonical),
                "memberships": [membership], "oracle": truth, "metadata": metadata,
                "oracle_reason": "mapped" if truth else "no independent parameter-to-model-input mapping",
                "model_inputs": model_inputs(python.read_text()) if python.exists() else [],
                "metadata_error": metadata_error, "preparation_error": preparation_error,
                "oracle_source_sha256": {
                    str(p.relative_to(root)): digest(p.read_bytes())
                    for p in ([python, source, path.with_name(stem + ".host.c"), path.with_name(stem + ".meta")]
                              if corpus_name != "handwritten" else [path.parent / "kernel.cu", path.parent / "host_cpu.cpp"])
                    if p.exists()
                },
                "ranges": manifest["contexts"].get(entry) if corpus_name == "handwritten" else None,
            }
        if number % 100 == 0:
            print(f"Prepared {number}/{len(candidates)} artifacts, {len(cases)} distinct entries", flush=True)
    provenance = {
        "current_revision": current_revision, "vine_revision": vine_revision,
        "main_revision": main_revision, "historical_revision": historical_revision,
        "python": sys.version, "platform": platform.platform(), "command": sys.argv,
        "nvdisasm": str(disassembler), "nvdisasm_sha256": disassembler_hash,
        "nvdisasm_version": subprocess.check_output([str(disassembler), "--version"]).decode(),
        "source_sha256": {str(p.relative_to(ROOT)): digest(p.read_bytes())
                          for p in sorted((ROOT / "research/tensor_shapes").glob("*.py"))},
        "dependencies": json.loads(subprocess.check_output([sys.executable, "-c",
                         "import importlib.metadata as m,json; print(json.dumps({n:m.version(n) for n in ['lz4','z3-solver']}))"])),
        "vine_analyzer": str(analyzer / "find_tensors"),
        "preparation_seconds": time.monotonic() - started,
    }
    write_json(output / "manifest.json", {"provenance": provenance, "artifacts": artifacts, "cases": list(cases.values())})
    print(f"Prepared {len(artifacts)} artifacts, {len(cases)} distinct entries in {time.monotonic() - started:.1f}s", flush=True)


def jobs(manifest, selection=None, analyzers=("current", "vine")):
    for case in manifest["cases"]:
        if selection and not any(re.search(selection, m["model"]) or re.search(selection, m["directory"])
                                 for m in case["memberships"]):
            continue
        for analyzer in analyzers:
            for track in (("binary", "context") if case["ranges"] else ("binary",)):
                yield {
                    "case": case["id"], "analyzer": analyzer, "track": track,
                    "entry": case["entry"], "cubin": case["cubin"], "sass": case["sass"],
                    "vine_analyzer": manifest["provenance"]["vine_analyzer"],
                    "ranges": case["ranges"] if track == "context" else None,
                    "grid": None,
                    "preparation_error": case.get("preparation_error"),
                    "context_unused": sorted(case["ranges"]) if track == "context" and analyzer == "vine" else [],
                }


def run_job(job, output, cache, timeout, fingerprint):
    identity = {**job, "timeout": timeout, "fingerprint": fingerprint}
    key = digest(json.dumps(identity, sort_keys=True).encode())
    directory = cache / "runs" / key
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    record = {k: job[k] for k in ("case", "analyzer", "track", "context_unused")}
    if job.get("preparation_error"):
        result = {"status": "preparation_error", "elapsed": 0, "tensors": [],
                  "diagnostic": job["preparation_error"]}
    elif result_path.exists():
        result = read_json(result_path)
    else:
        write_json(directory / "job.json", job)
        start = time.monotonic()
        with (directory / "stdout.txt").open("w") as stdout, (directory / "stderr.txt").open("w") as stderr:
            process = subprocess.Popen(["nice", sys.executable, str(DIRECTORY / "worker.py"),
                                        str(directory / "job.json"), str(result_path)],
                                       stdout=stdout, stderr=stderr, start_new_session=True,
                                       env={**os.environ, "PYTHONHASHSEED": "0"})
            try:
                code = process.wait(timeout=timeout)
                if code or not result_path.exists():
                    write_json(result_path, {"status": "error", "exit_code": code, "tensors": [],
                                            "diagnostic": (directory / "stderr.txt").read_text()[-4000:],
                                            "elapsed": time.monotonic() - start})
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                write_json(result_path, {"status": "timeout", "elapsed": time.monotonic() - start, "tensors": []})
        result = read_json(result_path)
    return {**record, "status": result["status"], "elapsed": result["elapsed"],
            "diagnostic": result.get("diagnostic"), "tensors": [
                {k: v for k, v in tensor.items() if k not in ("patterns", "coordinate_checks")}
                for tensor in result.get("tensors", [])],
            "raw": str(result_path), "fingerprint": fingerprint,
            "phases": result.get("phases"), "unresolved": result.get("unresolved"),
            "unresolved_accesses": result.get("unresolved_accesses", result.get("shapes", {}).get("residuals")),
            "context_used": result.get("context_used"), "timeout_seconds": timeout}


def run(args):
    manifest = read_json(args.output / "manifest.json")
    changed = [name for name, sha in manifest["provenance"]["source_sha256"].items()
               if digest((ROOT / name).read_bytes()) != sha]
    if changed:
        raise RuntimeError(f"frozen analyzer sources changed: {changed}")
    harness_hashes = {name: digest((DIRECTORY / name).read_bytes())
                      for name in ("benchmark.py", "worker.py", "oracle.py")}
    fingerprint = digest(json.dumps({"provenance": manifest["provenance"], "harness": harness_hashes}, sort_keys=True).encode())
    selected = list(jobs(manifest, args.select, args.analyzer or ("current", "vine")))
    if args.limit:
        selected = selected[:args.limit]
    destination = args.output / (args.results or "results.jsonl")
    started = time.monotonic()
    completed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool, destination.open("w") as stream:
        pending = [pool.submit(run_job, job, args.output, args.cache.resolve(), args.timeout, fingerprint) for job in selected]
        for future in concurrent.futures.as_completed(pending):
            result = future.result()
            completed.append(result)
            stream.write(json.dumps(result) + "\n")
            stream.flush()
            if len(completed) % 10 == 0 or len(completed) == len(selected):
                print(f'{len(completed)}/{len(selected)} in {time.monotonic() - started:.0f}s: '
                      f'{dict(Counter(r["status"] for r in completed))}', flush=True)
    write_json(destination.with_suffix(".run.json"), {
        "jobs": len(selected), "workers": args.workers, "timeout": args.timeout,
        "wall_seconds": time.monotonic() - started, "harness_sha256": harness_hashes,
        "fingerprint": fingerprint, "command": sys.argv,
    })


def reproduce(args):
    manifest = read_json(args.output / "manifest.json")
    analyzer = Path(manifest["provenance"]["vine_analyzer"])
    historical = args.cache.resolve() / "historical" / manifest["provenance"]["historical_revision"]
    records = []
    for architecture in ("sm_75", "sm_80"):
        for metadata in (True, False):
            command = ["nice", sys.executable, str(analyzer / "eval_corpus.py"),
                       str(historical / "artifacts" / architecture)]
            if not metadata:
                command.append("--no-metadata")
            start = time.monotonic()
            process = subprocess.run(command, capture_output=True, timeout=600)
            name = f'historical-{architecture}-{"metadata" if metadata else "no-metadata"}'
            (args.output / f"{name}.txt").write_bytes(process.stdout + process.stderr)
            records.append({
                "name": name, "command": command, "returncode": process.returncode,
                "seconds": time.monotonic() - start,
                "counts": {m[1]: int(m[2]) for m in re.finditer(
                    r"^(exact|grid|approx|non-affine|miss|no-input-kernel|parse-err)\s+(\d+)", process.stdout.decode(), re.M)},
            })
            print(records[-1], flush=True)
    write_json(args.output / "historical-reproduction.json", records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run", "reproduce"))
    parser.add_argument("--vine", type=Path, default=Path.home() / "Projects/vine")
    parser.add_argument("--vine-ref", default="origin/find-tensors")
    parser.add_argument("--main-ref", default="main")
    parser.add_argument("--handwritten", type=Path, default=ROOT / "third_party/culifter/test/cuda_handwritten")
    parser.add_argument("--nvdisasm")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "results")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/shape-evaluation")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--select")
    parser.add_argument("--analyzer", nargs="+", choices=("current", "vine"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    {"prepare": prepare, "run": run, "reproduce": reproduce}[args.action](args)


if __name__ == "__main__":
    main()
