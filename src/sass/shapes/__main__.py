"""sass-shapes: each kernel's pointer arguments as tensor types, dimensions shared across arguments."""
import argparse
import json
from sass.shapes import index, types
from sass.symbolic import execute
from sass.symbolic.__main__ import load


def record(k):
    s = types.signature(k)
    return dict(kernel=k.name, signature=types.show(s, k.parameters), where={v: None if e is None else str(e) for v, e in s.where.items()},
                scalars=s.scalars, irregular=s.irregular,
                arguments=[dict(arg=a.arg, dtype=a.dtype, dims=[text for text, _ in a.dims], kinds=a.kinds) for a in s.arguments],
                unbased=len(k.unbased))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="a cubin or .sass source")
    parser.add_argument("--kernel", action="append", help="kernel name (default: every kernel)")
    parser.add_argument("--json", action="store_true", help="JSON lines")
    args = parser.parse_args(argv)
    data = load(args.file)
    for name in args.kernel or execute.kernels(data):
        try: r = record(index.kernel(data, name))
        except execute.Unsupported as e: r = dict(kernel=name, unsupported=str(e))
        if args.json: print(json.dumps(r))
        else: print(r.get("signature") or f"{name}: unsupported ({r['unsupported']})")


if __name__ == "__main__":
    main()
