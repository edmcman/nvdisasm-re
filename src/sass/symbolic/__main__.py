"""sass-symbolic: the symbolic memory addresses of a kernel's loads, stores and atomics."""
import argparse
import json
from pathlib import Path
from sass.assemble import assemble_cubin
from sass.decode import cubin
from sass.semantics import bitvec
from sass.symbolic import execute, normal

NOTE = ("readable forms assume no signed overflow and no negative values; i.<pc> counts iterations of the loop at <pc> and "
        "n.<pc> is its trip count, substituted where solved; h./loop. symbols are unsummarized loop values")


def load(path):
    data = Path(path).read_bytes()
    return data if cubin.is_elf(data) else assemble_cubin(data.decode())


def records(access, solve):
    return [dict(pc=access.pc, text=access.text, kind=access.kind, space=access.space, width=access.width,
                 address=str(normal.readable(solve(address))), condition=normal.condition(solve(condition)),
                 exact_address=repr(address), exact_condition=repr(condition), value=repr(access.value))
            for condition, address in normal.cases(access.address, access.condition)]


def loop(t):
    return dict(header=t.header, parent=t.parent, trips=None if t.n is None else str(t.n),
                exact_trips=None if t.n is None else repr(t.n.expr(32)), back=normal.condition(t.back))


def solver(trips):
    """Readable forms' substitution of each solved trip count n.<pc>."""
    counts = {f"n.{t.header:#x}": t.n.expr(32) for t in trips if t.n is not None}
    return lambda e: bitvec.substitute(e, lambda x: counts.get(x.args[0]) if x.op == "param" and x.w == 32 else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="a cubin or .sass source")
    parser.add_argument("--kernel", action="append", help="kernel name (default: every kernel)")
    parser.add_argument("--json", action="store_true", help="JSON lines with exact expressions")
    args = parser.parse_args(argv)
    data = load(args.file)
    if not args.json: print(f"# {NOTE}")
    for name in args.kernel or execute.kernels(data):
        accesses, trips = execute.analysis(data, name)
        solve = solver(trips)
        rows = [r for a in accesses for r in records(a, solve)]
        if args.json:
            print(json.dumps(dict(kernel=name, loops=[loop(t) for t in trips], accesses=rows)))
            continue
        print(f"{name}:")
        for t in trips:
            nest = f" in {t.parent:#x}" if t.parent is not None else ""
            count = f"= {t.n}" if t.n is not None else f"free: back edge while {normal.condition(t.back)}"
            print(f"  loop {t.header:#06x}{nest}  n.{t.header:#x} {count}")
        for r in rows:
            guard = "" if r["condition"] == "true" else f"  if {r['condition']}"
            print(f"  {r['pc']:#06x} {r['kind']:<6} {r['space']:<8} {r['width']:>3}  [{r['address']}]{guard}    // {r['text']}")


if __name__ == "__main__": main()
