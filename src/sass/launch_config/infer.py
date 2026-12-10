"""A kernel's launch configuration (block and grid sizes) predicted from its cubin (`docs/launch-config.md`).

Facts: the cubin's required block size, and its __launch_bounds__ as a limit on the threads.
Assumptions, each named in the evidence it decides:
- race/hole: no two threads store one address, and each output's stored bytes are contiguous
  (`check.shapes`);
- most stores: of the shapes that pass, the host launches one that stores the most;
- __launch_bounds__ count: still tied, one with exactly that many threads (TVM's convention);
- no idle block: the grid ends before the first block that stores nothing (`check.blocks`)."""
from dataclasses import dataclass
from math import prod
from sass.decode import cubin
from sass.launch_config import check
from sass.symbolic import execute

AXES = check.AXES
GRID = ((1 << 31) - 1, 65535, 65535)


@dataclass(frozen=True)
class Dim:
    """One launch dimension: its size (None if unknown) and why."""
    size: int | None
    evidence: str

    def __str__(self): return "?" if self.size is None else str(self.size)


@dataclass(frozen=True)
class Launch:
    kernel: str
    block: tuple
    grid: tuple
    candidates: tuple = ()   # block shapes that pass the race/hole check, when not decided

    def __str__(self):
        show = lambda dims: "(" + ", ".join(map(str, dims)) + ")"
        return f"{self.kernel}: block {show(self.block)} grid {show(self.grid)}"

    def json(self):
        dims = lambda ds: [dict(size=d.size, evidence=d.evidence) for d in ds]
        return dict(kernel=self.kernel, block=dims(self.block), grid=dims(self.grid), candidates=[list(c) for c in self.candidates])


def unknown(why): return (Dim(None, why),) * 3


def summary(shapes):
    """The candidates as text: their count and per-axis size ranges."""
    ranges = [f"{min(s[i] for s in shapes)}..{max(s[i] for s in shapes)}" for i in range(3)]
    return f"{len(shapes)} shapes fit, sizes {' × '.join(ranges)}"


def block(image, shapes):
    """(block dims, undecided candidates) from the race/hole check's passing shapes."""
    if (required := image.get("required_threads")) is not None:
        return tuple(Dim(n, "EIATTR_REQNTID") for n in required), ()
    total = prod(image["max_threads"]) if image.get("max_threads") else None
    valid = {s: w for s, w in shapes.valid.items() if total is None or prod(s) <= total}
    if not valid: return unknown("no shape passes the race/hole check" + (f" ({shapes.note})" if shapes.note else "")), ()
    most = max(valid.values())
    best = sorted(s for s, w in valid.items() if w == most)
    reason = "race/hole" + ("" if len(valid) == 1 else ", most stores")
    if len(best) > 1 and total and len(exact := [s for s in best if prod(s) == total]) == 1:
        best, reason = exact, reason + ", __launch_bounds__ count"
    if len(best) > 1: return unknown(summary(best)), tuple(best)
    return tuple(Dim(n, reason if a in shapes.read else "race (a repeat along an unread axis)") for a, n in zip(AXES, best[0])), ()


def grid(sites, read, pointers, sizes, fixed):
    """Grid sizes: 1 along an axis the stores never read, the race/hole check's when it fixes one
    (`fixed`), else the blocks before the first idle one."""
    def axis(a, limit):
        if f"ctaid.{a}" not in read: return Dim(1, "race (a repeat along an unread axis)")
        if a in fixed: return Dim(fixed[a], "race/hole")
        if None in sizes: return Dim(None, "block unknown")
        n = check.blocks(sites, pointers, sizes, a, limit)
        return Dim(n, "no idle block") if n is not None else Dim(None, f"no block up to {limit} is idle")
    return tuple(axis(a, limit) for a, limit in zip(AXES, GRID))


def infer(data, name):
    """The launch configuration kernel `name` of cubin `data` most likely runs with."""
    image = cubin.kernel_image(data, name)
    try:
        k = execute.Kernel(image)
        sites, read, pointers = check.sites(k, k.run())
    except (execute.Unsupported, check.Unchecked) as e:
        why = f"unsupported: {e}" if isinstance(e, execute.Unsupported) else str(e)
        b = tuple(Dim(n, "EIATTR_REQNTID") for n in image["required_threads"]) if image.get("required_threads") else unknown(why)
        return Launch(name, b, unknown(why))
    cap = min(check.LIMIT, prod(image["max_threads"])) if image.get("max_threads") else check.LIMIT   # a larger launch fails
    shapes = check.shapes(sites, read, pointers, cap)
    b, candidates = block(image, shapes)
    sizes = tuple(d.size for d in b)
    return Launch(name, b, grid(sites, read, pointers, sizes, shapes.grids.get(sizes, {})), candidates)
