"""sass-symbolic: symbolic memory addresses and buffer requirements of a kernel."""
import argparse
import json
from pathlib import Path
from sass.assemble import assemble_cubin
from sass.decode import cubin
from sass.symbolic import buffers, execute, normal

NOTE = ("readable forms assume no signed overflow and no negative values; i.<pc> counts iterations of the loop at <pc> and "
        "n.<pc> is its trip count, substituted where solved; h./loop. symbols are unsummarized loop values; "
        "let v<k> names a subexpression the next access repeats (JSON spells them out)")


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


def dimensions(text):
    try: values = tuple(int(x) for x in text.split(","))
    except ValueError: raise argparse.ArgumentTypeError("expected three positive integers: X,Y,Z") from None
    if len(values) != 3 or any(x <= 0 for x in values): raise argparse.ArgumentTypeError("expected three positive integers: X,Y,Z")
    return values


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="a cubin or .sass source")
    parser.add_argument("--kernel", action="append", help="kernel name (default: every kernel)")
    parser.add_argument("--json", action="store_true", help="JSON lines with exact expressions")
    parser.add_argument("--buffers", action="store_true", help="symbolic global buffer requirements in bytes")
    parser.add_argument("--block", type=dimensions, metavar="X,Y,Z", help="block dimensions for --buffers")
    parser.add_argument("--grid", type=dimensions, metavar="X,Y,Z", help="grid dimensions for --buffers")
    args = parser.parse_args(argv)
    if not args.buffers and (args.block is not None or args.grid is not None): parser.error("--block and --grid require --buffers")
    data = load(args.file)
    if not args.json and not args.buffers: print(f"# {NOTE}")
    for name in args.kernel or execute.kernels(data):
        if args.buffers:
            try: result = buffers.analyze(data, name, block=args.block, grid=args.grid)
            except ValueError as e: parser.error(str(e))
            if args.json:
                print(json.dumps(result.json()))
                continue
            print(f"{name}:")
            for assumption in result.assumptions: print(f"  assumes: {assumption}")
            for t in result.loops: print(f"  loop {t['header']:#x}: {t['trips']} trips; back edge {t['condition']}")
            for b in result.buffers:
                size = "?" if b.bytes is None else str(b.bytes)
                span = "?" if b.min_offset is None else f"[{b.min_offset}, {b.end_offset})"
                preceding = "?" if b.preceding_bytes is None else str(b.preceding_bytes)
                print(f"  {b.pointer}: {size} bytes ({b.status}); offsets {span}; preceding bytes {preceding}")
                if b.partial: print(f"    understood accesses: offsets [{b.partial[0]}, {b.partial[1]})")
                for reason in b.reasons: print(f"    {reason}")
            for reason in result.unresolved: print(f"  unresolved: {reason}")
            continue
        accesses, trips = execute.analysis(data, name)
        solve = execute.counted(trips)
        if args.json:
            print(json.dumps(dict(kernel=name, loops=[loop(t) for t in trips], accesses=[r for a in accesses for r in records(a, solve)])))
            continue
        print(f"{name}:")
        for t in trips:
            nest = f" in {t.parent:#x}" if t.parent is not None else ""
            count = f"= {t.n}" if t.n is not None else f"free: back edge while {normal.condition(t.back)}"
            print(f"  loop {t.header:#06x}{nest}  n.{t.header:#x} {count}")
        for a in accesses:
            for c, x in normal.cases(a.address, a.condition):
                (address, guard), names = normal.shared(lambda p: [p.poly(normal.readable(solve(x))), p.condition(solve(c))])
                guard = "" if guard == "true" else f"  if {guard}"
                for v, d in names: print(f"  let {v} = {d}")
                print(f"  {a.pc:#06x} {a.kind:<6} {a.space:<8} {a.width:>3}  [{address}]{guard}    // {a.text}")


if __name__ == "__main__": main()
