"""sass-launch-config: each kernel's predicted launch configuration (block and grid sizes) with the evidence for each size."""
import argparse
import json
from sass.launch_config import infer
from sass.symbolic import execute
from sass.symbolic.__main__ import load


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="a cubin or .sass source")
    parser.add_argument("--kernel", action="append", help="kernel name (default: every kernel)")
    parser.add_argument("--json", action="store_true", help="JSON lines")
    args = parser.parse_args(argv)
    data = load(args.file)
    for name in args.kernel or execute.kernels(data):
        launch = infer.infer(data, name)
        if args.json: print(json.dumps(launch.json())); continue
        print(launch)
        for kind, dims in (("block", launch.block), ("grid", launch.grid)):
            for axis, d in zip(infer.AXES, dims): print(f"  {kind}.{axis} = {d}  ({d.evidence})")


if __name__ == "__main__": main()
