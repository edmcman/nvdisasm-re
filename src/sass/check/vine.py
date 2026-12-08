"""VINE artifact helpers: a TVM model's kernels as built for one architecture (`<model>.cu`,
`<model>.host.c`, `<model>[.13-4].cubin` in one directory)."""
import re
from itertools import permutations
from math import prod


def model(cubin):
    """The model a cubin belongs to: `resnet18.13-4.cubin` is resnet18's."""
    return cubin.name.split(".")[0]


def launch(host, cu, kernel, pointers):
    """{ctaid.<d> or tid.<d>: size} of the host's first call of `kernel`, else {}. TVM passes its
    launch sizes after the `pointers` tensors (assigned since the previous call), in its IR's order
    of thread bindings, which the CUDA source does not show; dimensions the source never uses have
    size 1 (cumsum's 1024, 1, 64: threadIdx.x, an unused blockIdx.x, blockIdx.y). The thread sizes
    multiply to exactly `__launch_bounds__`. Only a launch with one assignment that fits is read:
    the order is not blocks then threads (resnet18's matmul passes 100, 16, 10 for blockIdx.x,
    threadIdx.y, threadIdx.x), so two thread sizes that differ cannot be told apart."""
    call = re.search(rf"TVMFFIFunctionCall\({kernel}_packed, \(TVMFFIAny\*\) stack_ffi_any, (\d+),", host)
    body = re.search(rf"__launch_bounds__\((\d+)\) {kernel}\([^)]*\)\s*\{{(.*?)\n\}}", cu, re.S)
    if not call or not body: return {}
    region = host[host.rfind("TVMFFIFunctionCall(", 0, call.start()) + 1:call.start()]
    sizes = {int(i): int(v) for i, v in re.findall(r"stack_ffi_any\)\[(\d+)\]\.v_int64\) = \(?\(int64_t\)(\d+)\)?;", region)}
    found = [sizes[i] for i in range(pointers, int(call.group(1))) if i in sizes]
    tags = [("ctaid." if b == "blockIdx" else "tid.") + d for b, d in
            sorted(set(re.findall(r"\b(blockIdx|threadIdx)\.([xyz])", body.group(2))), key=lambda t: (t[0] == "threadIdx", t[1]))]
    fits = lambda chosen: sorted(found) == sorted(list(chosen) + [1] * (len(found) - len(tags))) and \
        prod(n for t, n in zip(tags, chosen) if t.startswith("tid.")) == int(body.group(1))
    choices = {chosen for chosen in permutations(found, len(tags)) if fits(chosen)} if len(found) >= len(tags) else set()
    return dict(zip(tags, choices.pop())) if len(choices) == 1 else {}
