import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=8192)
def raw_accesses(path):
    try:
        return unresolved(json.loads(Path(path).read_text()), read_raw=False)
    except (OSError, ValueError):
        return None


def unresolved(row, read_raw=True):
    if row.get("unresolved_accesses") is not None:
        return row["unresolved_accesses"]
    if "residuals" in row.get("shapes", {}):
        return row["shapes"]["residuals"]
    return raw_accesses(row["raw"]) if read_raw and row.get("raw") else None


def classify(row):
    if row["status"] != "ok": return row["status"].upper()
    tensors, accesses = row["tensors"], unresolved(row)
    if not tensors or any(not t.get("complete", False) for t in tensors) or accesses:
        return "INCOMPLETE"
    return "UNKNOWN" if accesses is None else "COMPLETE"


def issues(row):
    if row["status"] != "ok": return [row["status"]]
    result = []
    if not row["tensors"]: result.append("no buffers recovered")
    incomplete = sum(not t.get("complete", False) for t in row["tensors"])
    if incomplete: result.append(f"{incomplete} incomplete buffer bounds")
    accesses = unresolved(row)
    if accesses is None: result.append("global-memory access coverage unknown")
    elif accesses: result.append(f"{len(accesses)} unresolved global-memory accesses")
    return result
