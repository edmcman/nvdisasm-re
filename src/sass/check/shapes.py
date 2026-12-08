"""sass-compare-shapes: sass-shapes' tensor types against TVM's signatures in a VINE artifact directory.

Ground truth per kernel: the packed function's signature string in `<model>.host.c`
(`conv2d(input0: Tensor([T.int64(1), ...], float32), ...)`, the kernel's name less `_kernel` and a
copy suffix), joined by name with the kernel's `X_ptr` parameters in `<model>.cu`; the launch (grid
and block size, the integers after the tensors in the host's call) evaluates launch-defined extents.
Each pointer argument with a signature entry is scored after dropping size-1 dims: `exact`;
`variable` (equal with unknown extents matching any run of true dims); `coarser` (each predicted dim
a product of adjacent true dims, Conv3d weights' flat 27); `finer` (the reverse: a pooling input's
rows split by its window, `[16, 2, 16, 2]` for 32x32); `numel` (same element count); `wrong`.
Arguments without one (intermediates) are `no_oracle`."""
import argparse
import re
from collections import Counter
from math import prod
from pathlib import Path
from sass.check import vine
from sass.shapes import index, types
from sass.symbolic import execute

DTYPES = {"float32": "f32", "float16": "f16", "float64": "f64", "int32": "i32", "int64": "i64", "bool": "b8"}


def signatures(host):
    """{function: {argument: (dims, dtype)}}."""
    out = {}
    for name, body in re.findall(r'"(\w+)\(((?:\w+: Tensor\(\[[^\]]*\], \w+\)(?:, )?)+)\)', host):
        out[name] = {a: ([int(x) for x in sizes] if all(sizes := [re.fullmatch(r"T\.int64\((\d+)\)", d.strip()) and d.strip()[8:-1] for d in dims.split(",")]) else None, ty)
                     for a, dims, ty in re.findall(r"(\w+): Tensor\(\[([^\]]*)\], (\w+)\)", body)}
    return out


def parameters(cu):
    """{kernel: [parameter name less `_ptr`]}."""
    return {k: [re.sub(r"_ptr$", "", p.split()[-1]) for p in ps.split(",")]
            for k, ps in re.findall(r'extern "C" __global__ void __launch_bounds__\(\d+\) (\w+)\(([^)]*)\)\s*\{', cu)}


def merges(pred, truth):
    """Whether pred is truth with runs of adjacent dims multiplied together (None: any run)."""
    if not pred: return not truth
    return any((pred[0] is None or pred[0] == prod(truth[:j])) and merges(pred[1:], truth[j:]) for j in range(1, len(truth) + 1))


def score(pred, truth):
    p, t = [x for x in pred if x != 1], [x for x in truth if x != 1]
    if p == t: return "exact"
    if None in p: return "variable" if merges(p, t) else "wrong"
    if len(p) <= len(t) and merges(p, t): return "coarser"
    if len(p) > len(t) and None not in p and merges(t, p): return "finer"
    return "numel" if prod(p) == prod(t) else "wrong"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="VINE artifacts for one architecture (…/artifacts/sm_90)")
    parser.add_argument("--worst", type=int, default=20, help="wrong arguments to list")
    parser.add_argument("--all", action="store_true", help="print every scored argument")
    args = parser.parse_args(argv)
    counts, dtypes, wrong = Counter(), Counter(), []
    for path in sorted(args.directory.glob("*.cubin")):
        model = vine.model(path)
        host, cu = (args.directory / f"{model}.host.c").read_text(), (args.directory / f"{model}.cu").read_text()
        truth, names, data = signatures(host), parameters(cu), path.read_bytes()
        for kernel in execute.kernels(data):
            try: k = index.kernel(data, kernel)
            except execute.Unsupported:
                counts["unsupported kernels"] += 1
                continue
            s = types.signature(k)
            function = truth.get(re.sub(r"_kernel(_\d+)?$", "", kernel), {})
            env = {"n" + d: n for d, n in vine.launch(host, cu, kernel, sum(size == 8 for size in k.parameters)).items()}   # ntid.x, nctaid.x: the extents' symbols
            for a in s.arguments:
                name = names.get(kernel, [])[a.arg] if a.arg < len(names.get(kernel, [])) else None
                if name not in function:
                    counts["no_oracle"] += 1
                    continue
                dims, ty = function[name]
                if dims is None:
                    counts["symbolic oracle"] += 1
                    continue
                verdict = score([types.value(e, env) for _, e in a.dims], dims)
                counts[verdict] += 1
                dtypes["unknown" if a.dtype.startswith("b") else "correct" if a.dtype == DTYPES.get(ty) else "wrong"] += 1
                line = f"{path.stem} {kernel} {name}: {[text for text, _ in a.dims]} vs {dims}"
                if args.all: print(verdict, line)
                if verdict == "wrong": wrong.append(line)
    print("shapes:", dict(counts.most_common()))
    print("dtypes:", dict(dtypes.most_common()))
    for line in wrong[:args.worst]: print(" ", line)


if __name__ == "__main__":
    main()
