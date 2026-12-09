"""Tensor shape types (sass.shapes), checked against kernels' CUDA sources: tests/shapes/dynamic.cu
(sizes as arguments, nvcc -O3 for SM90: unrolled and remainder loops), TVM's Linear-64-256 and
Conv3d (tests/symbolic/)."""
from pathlib import Path
import pytest
from sass.semantics import bitvec
from sass.check import vine
from sass.shapes import digits, index, layout, types
from sass.symbolic import normal

HERE = Path(__file__).parent
Poly = normal.Poly


def signature(cubin, name):
    k = index.kernel((HERE / cubin).read_bytes(), name)
    return types.show(types.signature(k), k.parameters)


@pytest.mark.parametrize("cubin, name, expected", [
    ("shapes/dynamic.cubin", "vecadd", "vecadd(arg0: f32['a], arg1: f32['a], arg2: f32['a], arg3: i32 = 'a)  where 'a = arg3"),
    ("shapes/dynamic.cubin", "matmul",   # A[M, K] B[K, N] C[M, N] with M, N, K = arg3, arg4, arg5
     "matmul(arg0: f32['c, 'a], arg1: f32['a, 'b], arg2: f32['c, 'b], arg3: i32 = 'c, arg4: i32 = 'b, arg5: i32 = 'a)"
     "  where 'a = arg5, 'b = arg4, 'c = arg3"),
    ("shapes/dynamic.cubin", "transpose",   # a copy: no element type evidence
     "transpose(arg0: b32['a, 'b], arg1: b32['b, 'a], arg2: i32 = 'a, arg3: i32 = 'b)  where 'a = arg2, 'b = arg3"),
    ("shapes/dynamic.cubin", "rowsum", "rowsum(arg0: f32['a, 'b], arg1: f32['a], arg2: i32 = 'a, arg3: i32 = 'b)  where 'a = arg2, 'b = arg3"),
    ("shapes/dynamic.cubin", "scale3d",
     "scale3d(arg0: f32['a, 'b, 'c], arg1: f32['a, 'b, 'c], arg2: i32 = 'a, arg3: i32 = 'b, arg4: i32 = 'c)  where 'a = arg2, 'b = arg3, 'c = arg4"),
    ("shapes/Linear-64-256.cubin", "matmul_kernel", "matmul_kernel(arg0: f32['b], arg1: f32['b, 'a], arg2: f32['a])  where 'a = 256, 'b = 64"),
    ("shapes/Linear-64-256.cubin", "transpose_kernel", "transpose_kernel(arg0: b32['a, 'b], arg1: b32['b, 'a])  where 'a = 256, 'b = 64"),
    ("symbolic/Conv3d-3x3x3.cubin", "conv3d_kernel",   # weights [8, 1, 3, 3, 3], input [1, 1, 16, 16, 16] less size-1 dims
     "conv3d_kernel(arg0: f32['a, 'b, 3, 3, 3], arg1: f32['a, 16, 16, 16], arg2: f32['b, 16, 16, 16])  where 'a = ceil((nctaid.x) / 4), 'b = 8"),
])
def test_signatures(cubin, name, expected):
    assert signature(cubin, name) == expected


def test_launch_extent():
    """The grid-defined batch of Conv3d is 1 for its launch of 4 blocks."""
    k = index.kernel((HERE / "symbolic/Conv3d-3x3x3.cubin").read_bytes(), "conv3d_kernel")
    a = types.signature(k).arguments[1]
    assert [types.value(e, {"nctaid.x": 4}) for _, e in a.dims] == [1, 16, 16, 16]


x, g = Poly.atom(bitvec.param("tid.x", 32)), Poly.atom(bitvec.param("ctaid.x", 32))


shr4 = Poly.atom(bitvec.op("shr", bitvec.param("tid.x", 32), bitvec.const(4, 32), w=32))


@pytest.mark.parametrize("found, expected", [
    (digits.remainder(x, 16), (x, 1, 16)),
    (digits.quotient(x, 256), (x, 256, None)),
    (digits.remainder(shr4, 16), (x, 16, 256)),
    (digits.quotient(g.scale(64) + shr4, 7), (g.scale(1024) + x, 112, None)),   # ⌊(64 g + ⌊x / 16⌋) / 7⌋ = ⌊(1024 g + x) / 112⌋
])
def test_digit_forms(found, expected):
    assert found.key == digits.Digit(*expected).key


def test_digits():
    """tid.x % 16 and tid.x / 256 refine tid.x into digits at 1, 16 and 256."""
    d = digits.Digits([Poly.atom(bitvec.param("tid.x", 32) & 15) + Poly.atom(bitvec.param("tid.x", 32) >> 8)])
    assert [(str(s), f.lo, f.hi) for s, f in d.terms(x).digits] == [("1", 1, 16), ("16", 16, 256), ("256", 256, None)]


def conv1d_load(c):
    """Conv1d-s1's input load c of 4 unrolled ones: 4 (64 (f / 3) + f % 3) bytes, f = 16 i + 4 (tid.x % 4) + c,
    as the readable form writes it, 244 (f / 3) + 4 f."""
    f = Poly.atom(bitvec.param("i.0x230", 32)).scale(16) + Poly.atom(bitvec.param("tid.x", 32) & 3).scale(4)
    third = bitvec.op("udiv", (f + Poly.constant(c)).expr(normal.WIDE), bitvec.const(3, normal.WIDE))
    return Poly.atom(third).scale(244) + f.scale(4) + Poly.constant(4 * c)


def test_lanes():
    """The 4 loads are one over a lane u < 4, whose flattened index f splits into channel f / 3 (stride
    256 bytes) and tap f % 3 (4 bytes); lanes 0 and 2 alone are not a lane."""
    polys, lanes = digits.laned([("input0", conv1d_load(c)) for c in (0, 1, 3, 2)])
    assert lanes == {"lane.0": 4} and len({p.key() for p in polys}) == 1
    assert sorted((str(s), d.lo, d.hi) for s, d in digits.Digits(polys).terms(polys[0]).digits) == [("256", 3, None), ("4", 1, 3)]
    assert digits.laned([("input0", conv1d_load(c)) for c in (0, 2)])[1] == {}


@pytest.mark.parametrize("values, expected", [
    ([0, 1, 2, 9, 10, 11], [("1", 3), ("9", 2)]),   # a 2x3 window of a 9-wide row
    ([0, 2, 1], [("1", 3)]),
    ([0, 1, 3], None),
])
def test_lattice(values, expected):
    found = layout.lattice([Poly.constant(v) for v in values])
    assert (found and [(str(s), e) for s, e in found[0]]) == expected


def test_symbolic_lattice():
    """matmul's B copies of an unrolled k at 0, N, 2N, 3N: one digit of stride N."""
    n = Poly.atom(bitvec.param("arg4", 32))
    (stride, extent), = layout.lattice([n.scale(j) for j in range(4)])[0]
    assert (str(stride), extent) == ("arg4", 4)


def test_symbolic_stride_order():
    """Within a degree, multiples of one polynomial sort by factor, and a dim's span comes first:
    transpose's ctaid.x (stride ntid.x) continues tid.x before the row (stride arg3)."""
    n, rows, nt = (Poly.atom(bitvec.param(a, 32)) for a in ("arg4", "arg3", "ntid.x"))
    assert [str(p) for p in sorted([n.scale(4), n, n.scale(8)], key=layout.order)] == ["arg4", "4*arg4", "8*arg4"]
    strides = {"x": Poly.constant(1), "row": rows, "c": nt}
    assert [k for k, _ in layout.ordered(strides, lambda: [nt])] == ["x", "c", "row"]


def host_call(kernel, pointers, sizes):
    lines = [f"(((TVMFFIAny*)stack_ffi_any)[{i}].v_int64) = {f'((int64_t){n})' if n != 1 else '(int64_t)1'};" for i, n in enumerate(sizes, pointers)]
    return "\n".join(["TVMFFIFunctionCall(previous_packed, x);"] + lines + [f"TVMFFIFunctionCall({kernel}_packed, (TVMFFIAny*) stack_ffi_any, {pointers + len(sizes)}, &r)"])


@pytest.mark.parametrize("sizes, uses, bound, expected", [
    ([1024, 1, 64], "blockIdx.y threadIdx.x", 1024, {"ctaid.y": 64, "tid.x": 1024}),   # cumsum: an unused blockIdx.x of 1
    ([100, 16, 10], "blockIdx.x threadIdx.x threadIdx.y", 160, {}),   # which thread size is x is not in the artifacts
    ([32, 256], "blockIdx.x threadIdx.x", 256, {"ctaid.x": 32, "tid.x": 256}),
    ([32, 128], "blockIdx.x threadIdx.x", 256, {}),   # thread sizes must multiply to __launch_bounds__
])
def test_vine_launch(sizes, uses, bound, expected):
    cu = f"extern \"C\" __global__ void __launch_bounds__({bound}) k(float* a) {{\n  a[0] = {' + '.join(uses.split())};\n}}\n"
    assert vine.launch(host_call("k", 1, sizes), cu, "k", 1) == expected
