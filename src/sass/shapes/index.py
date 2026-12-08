"""A kernel's global accesses as byte offsets from its pointer arguments."""
from dataclasses import dataclass
from math import prod
from sass.decode import cubin
from sass.semantics import bitvec
from sass.symbolic import execute, inputs, normal


@dataclass(frozen=True)
class Index:
    pc: int
    kind: str                 # load | store | atomic
    width: int                # bits
    arg: int                  # the pointer argument's ordinal
    offset: normal.Poly       # bytes from the argument, readable
    condition: bitvec.Expr    # the case's condition, readable trip counts substituted
    value: bitvec.Expr | None
    loops: tuple


@dataclass(frozen=True)
class Kernel:
    name: str
    parameters: tuple         # each parameter's size in bytes
    indices: tuple            # Index per access case based on one pointer argument
    unbased: tuple            # accesses whose address has no single pointer argument
    trips: tuple
    threads: int              # the launch bound on threads per block


def kernel(data, name):
    image = cubin.kernel_image(data, name)
    sizes = tuple(p["size"] for p in image["parameters"])
    pointers = {f"arg{i}": i for i, size in enumerate(sizes) if size == 8}
    accesses, trips = execute.analysis(data, name)
    solve = execute.counted(trips)
    indices, unbased = [], []
    for a in accesses:
        if a.space != "ram": continue
        for c, x in normal.cases(a.address, a.condition):
            r = normal.readable(solve(x))
            bases = [m[0] for m, k in r.terms.items() if k == 1 and len(m) == 1 and m[0].op == "param" and m[0].args[0] in pointers]
            if len(bases) != 1:
                unbased.append(a)
                continue
            indices.append(Index(a.pc, a.kind, a.width, pointers[bases[0].args[0]], r - normal.Poly.atom(bases[0]),
                                 solve(c), a.value, a.loops))
    threads = min(inputs.LIMITS["tid"], prod(image.get("max_threads") or (inputs.LIMITS["tid"],)))
    return Kernel(name, sizes, tuple(indices), tuple(unbased), tuple(trips), threads)
