import argparse
import functools
import json
from pathlib import Path

import benchmark
import oracle


def membership_key(case, membership):
    return case, membership["corpus"], membership.get("artifact")


def manifest_hash(manifest):
    return benchmark.digest(json.dumps(manifest, sort_keys=True).encode())


def audit(manifest):
    provenance = manifest["provenance"]
    cache = Path(provenance["vine_analyzer"]).parents[2]
    roots = {
        "vine_main": cache / "snapshots" / provenance["main_revision"],
        "vine_historical": cache / "historical" / provenance["historical_revision"],
    }
    hashes, entries, differences = {}, [], []

    @functools.cache
    def source(path):
        data = path.read_bytes()
        hashes[str(path)] = benchmark.digest(data)
        return data.decode()

    for case in manifest["cases"]:
        for membership in case["memberships"]:
            match membership["corpus"]:
                case "handwritten":
                    truth = case["oracle"]
                case corpus:
                    path = roots[corpus] / membership["artifact"]
                    stem = path.stem.removesuffix(".13-4")
                    python, cuda = (path.with_name(stem + suffix) for suffix in (".py", ".cu"))
                    truth = oracle.input_oracle(
                        source(python), source(cuda), case["entry"],
                        case["metadata"]["parameters"], case["metadata"]["parameter_base"]
                    ) if python.exists() and cuda.exists() and not case["metadata_error"] else []
            record = {"case": case["id"], "membership": membership, "oracle": truth}
            entries.append(record)
            if truth != case["oracle"]:
                differences.append({**record, "first_oracle": case["oracle"]})
    return {"manifest_sha256": manifest_hash(manifest), "source_sha256": hashes,
            "entries": entries, "shared_binary_differences": differences}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    result = audit(benchmark.read_json(args.output / "manifest.json"))
    benchmark.write_json(args.output / "oracles.json", result)
    print(f'{len(result["entries"])} kernel memberships; '
          f'{len(result["shared_binary_differences"])} have a different oracle from the shared binary’s first membership')


if __name__ == "__main__":
    main()
