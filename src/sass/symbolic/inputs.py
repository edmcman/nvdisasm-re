"""Kernel inputs as free symbols: special registers, kernel arguments and launch constants."""
from math import prod
from sass import launch
from sass.decode import ir
from sass.semantics import bitvec

STABLE = {f"SR_{r}.{a}": f"{s}.{a.lower()}" for r, s in (("TID", "tid"), ("CTAID", "ctaid")) for a in "XYZ"} | {
    "SR_LANEID": "laneid", "SR_SWINHI": "swinhi", "SR_SWINLO": "swinlo", "SR_SWINSZ": "swinsz",
    "SR_LWINHI": "lwinhi", "SR_LWINLO": "lwinlo", "SR_LWINSZ": "lwinsz"}

# Exclusive bounds every launch respects: at most 1024 threads per block, grids of at most
# 2^31 - 1 by 65535 by 65535 blocks, 32 lanes.
LIMITS = {"tid": 1024, "ctaid.x": (1 << 31) - 1, "ctaid.y": 65535, "ctaid.z": 65535, "laneid": 32}


def input_bits(x):
    match x.op, x.args:
        case "param", (n,): return n, 0, x.w - 1, x.w
        case "extract", (y, hi, lo) if y.op == "param": return y.args[0], lo, hi, y.w
    return None


def pointer_fields(accesses):
    from sass.symbolic import normal
    return {f[:2] for a in accesses if a.space == "ram"
            for _, address in normal.cases(a.address, a.condition)
            for m, c in normal.readable(address).terms.items()
            if c == 1 and len(m) == 1 and (f := input_bits(m[0])) and f[0].startswith("arg") and f[2] - f[1] == 63}


class Inputs:
    """Names the inputs of one kernel image (`cubin.kernel_image`)."""

    def __init__(self, image):
        self.arch = image["arch"]
        self.threads = min(LIMITS["tid"], prod(image.get("max_threads") or (LIMITS["tid"],)))   # EIATTR_MAX_THREADS: only the product is a limit
        self.required = dict(zip(("tid.x", "tid.y", "tid.z"), image.get("required_threads") or ()))   # EIATTR_REQNTID: exact per axis
        self.used = set()   # the special registers and launch constants the kernel reads
        enums = ir.load(self.arch).enums["SpecialRegister"]
        self.specials = {index: name for name, index in reversed(enums.items())}
        base = image["parameter_base"]
        regions = [(base + p["offset"], p["size"], f"arg{i}") for i, p in enumerate(image["parameters"])]
        if (layout := launch.LAUNCH_LAYOUT.get(self.arch)) is not None:
            dims, stack, shared, local = layout
            regions += [(dims + 4 * k, 4, f"ntid.{a}") for k, a in enumerate("xyz")]
            regions += [(launch.GRID_LAYOUT[self.arch] + 4 * k, 4, f"nctaid.{a}") for k, a in enumerate("xyz")]
            regions += [(stack, 4, "stack")]
            regions += [(o, 8, n) for o, n in ((shared, "shared_window"), (local, "local_window")) if o is not None]
        if (desc := launch.GLOBAL_DESCRIPTOR.get(self.arch)) is not None: regions.append((desc, 8, "desc"))
        self.regions = sorted(regions)

    def special(self, index, pc):
        name = self.specials.get(index, f"SR{index}")
        self.used.add(STABLE.get(name, name))
        if name not in STABLE: return bitvec.param(f"{name}@{pc:#x}", 32)
        symbol = STABLE[name]
        bound = self.required.get(symbol, self.threads) if symbol.startswith("tid.") else LIMITS.get(symbol)
        if bound is None: return bitvec.param(symbol, 32)
        if bound == 1: return bitvec.const(0, 32)
        return bitvec.zext(bitvec.param(symbol, (bound - 1).bit_length()), 32)   # its value is below bound

    def cbank(self, address, w):
        """A w-bit constant-bank read: named argument/launch bytes when the address is constant."""
        if not bitvec.is_const(address): return bitvec.load("cbank", address, w)
        bank, offset = divmod(bitvec.value(address), 1 << 32)
        pieces = self.pieces(offset, w // 8) if bank == 0 else None
        if pieces is None: return bitvec.param(f"c[{bank:#x}][{offset:#x}]", w)
        self.used.update(name for name, *_ in pieces)
        return bitvec.concat(*reversed([bitvec.extract(bitvec.param(name, 8 * size), 8 * hi - 1, 8 * lo)
                                        for name, size, lo, hi in pieces]))

    def pieces(self, offset, count):
        """(region, size, first byte, end byte) runs covering bank-0 bytes [offset, offset+count), low first."""
        out, at, end = [], offset, offset + count
        for start, size, name in self.regions:
            if at < end and start <= at < start + size:
                hi = min(end, start + size)
                out.append((name, size, at - start, hi - start))
                at = hi
        return out if at == end else None
