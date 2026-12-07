"""sass-symbolic: the symbolic memory addresses of a kernel's loads, stores and atomics."""
import argparse
import json
from pathlib import Path
from sass.assemble import assemble_cubin
from sass.decode import cubin
from sass.semantics import bitvec
from sass.symbolic import execute, normal

NOTE = ("readable forms assume no wraparound; i.<pc> counts iterations of the loop at <pc> and "
        "n.<pc> is its trip count; h./loop. symbols are unsummarized loop values")


def load(path):
    data = Path(path).read_bytes()
    return data if cubin.is_elf(data) else assemble_cubin(data.decode())


def records(access):
    return [dict(pc=access.pc, text=access.text, kind=access.kind, space=access.space, width=access.width,
                 address=str(normal.readable(address)), condition=normal.condition(execute.conj(access.condition, condition)),
                 exact_address=repr(address), exact_condition=repr(execute.conj(access.condition, condition)))
            for condition, address in normal.cases(access.address)
            if not bitvec.is_const(execute.conj(access.condition, condition), 0)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="a cubin or .sass source")
    parser.add_argument("--kernel", action="append", help="kernel name (default: every kernel)")
    parser.add_argument("--json", action="store_true", help="JSON lines with exact expressions")
    args = parser.parse_args(argv)
    data = load(args.file)
    if not args.json: print(f"# {NOTE}")
    for name in args.kernel or execute.kernels(data):
        rows = [r for a in execute.accesses(data, name) for r in records(a)]
        if args.json:
            print(json.dumps(dict(kernel=name, accesses=rows)))
            continue
        print(f"{name}:")
        for r in rows:
            guard = "" if r["condition"] == "true" else f"  if {r['condition']}"
            print(f"  {r['pc']:#06x} {r['kind']:<6} {r['space']:<8} {r['width']:>3}  [{r['address']}]{guard}    // {r['text']}")


if __name__ == "__main__": main()
