"""Symbolic memory addresses (sass.symbolic), checked against kernels' CUDA sources."""
import json
from collections import Counter
from itertools import product
from pathlib import Path
import pytest
from sass.assemble import assemble_cubin
from sass.semantics import bitvec, evaluate
from sass.decode import cubin
from sass.symbolic import execute, inputs, normal
from sass.symbolic.__main__ import main

HERE = Path(__file__).parent
CONV3D = (HERE / "symbolic/Conv3d-3x3x3.cubin").read_bytes()
ROOT = Path(__file__).parents[1]


def kernel(body, params=".param data, 8, 8\n.param count, 4, 4"):
    return assemble_cubin(f".target SM89\n.kernel k\n{params}\n.registers 16, 8\nMOV R9, 0x4;{body}\n.endkernel\n")


def show(data, name="k"):
    """[(pc, kind, space, readable address, readable condition)] of each access case."""
    return [(a.pc, a.kind, a.space, str(normal.readable(address)), normal.condition(c))
            for a in execute.accesses(data, name) for c, address in normal.cases(a.address, a.condition)]


def value(e, env, memo):
    leaves = {p.args[0] for p in bitvec.leaves(e)}
    assert leaves <= env.keys(), f"unbound {leaves - env.keys()}"
    return evaluate.evaluate(e, evaluate.State(), env, memo)


def test_times3():
    data = assemble_cubin((ROOT / "examples/emulator/times3.sass").read_text())
    assert show(data, "times3") == [(0x70, "load", "ram", "arg0 + 4*ctaid.x*ntid.x + 4*tid.x", "true"),
                                    (0xa0, "store", "ram", "arg1 + 4*ctaid.x*ntid.x + 4*tid.x", "true")]


# conv3d_kernel (tests/symbolic/Conv3d-3x3x3.cu, TVM for SM90): one ax4 loop of 8 iterations around
# an unrolled 3x3x3 window over a zero-padded 16x16x16 input; 64 blocks of 1024 threads.
BASES = dict(arg0=0x1000_0000, arg1=0x2000_0000, arg2=0x3000_0000)


def conv3d_reference(bx, tx, ax4):
    """The global loads of one ax4 iteration, as (base, element index), from the CUDA source."""
    out = []
    for ax5, ax6, ax7 in product(range(3), repeat=3):
        d, h, w = (bx & 3) * 4 + (tx >> 8) + ax5, ((tx & 255) >> 4) + ax6, ax7 + (tx & 15)
        if 1 <= d < 17 and 1 <= h < 17 and 1 <= w < 17:
            out.append(("arg2", ax4 * 4096 + (bx & 3) * 1024 + ax5 * 256 + ax6 * 16 + tx + ax7 - 273))
        out.append(("arg0", (bx >> 2) * 216 + ax4 * 27 + ax5 * 9 + ax6 * 3 + ax7))
    return Counter(out)


def test_conv3d_structure():
    accesses = execute.accesses(CONV3D, "conv3d_kernel")
    kinds = Counter((a.kind, a.space) for a in accesses)
    assert kinds == {("load", "ram"): 54, ("store", "ram"): 2}
    rows = show(CONV3D, "conv3d_kernel")
    assert rows[0][3] == rows[-1][3] == "arg1 + 4096*ctaid.x + 4*tid.x"
    assert rows[0][4] == "true" and rows[-1][4] == "8 <= n.0x190"
    assert rows[2][3] == "arg0 + 108*i.0x190 + 864*(ctaid.x / 4)"
    assert rows[1][3] == "arg2 + 16384*i.0x190 + 4*tid.x + 4096*(ctaid.x % 4) - 1092"
    assert not any("loop." in r[3] or "h." in r[3] or "loop." in r[4] for r in rows)
    guards = {r[0]: r[4] for r in rows if r[3].startswith("arg2")}
    assert guards[0x6b0] == "true"   # the window's center is never padding
    assert guards[0xb10] == "(tid.x / 16) % 16 <= 14 && 4*(ctaid.x % 4) + (tid.x / 256) <= 14 && tid.x % 16 <= 14"


def test_launch_bound():
    """EIATTR_MAX_THREADS (__launch_bounds__(1024)) and the hardware limits bound the indices."""
    assert cubin.kernel_image(CONV3D, "conv3d_kernel")["max_threads"] == (1024, 1, 1)
    image = cubin.kernel_image(CONV3D, "conv3d_kernel") | dict(max_threads=(64, 2, 1))
    tid, ctaid = (inputs.Inputs(image).special(i, 0) for i in (33, 37))
    assert normal.span(tid) == (0, 127) and normal.span(ctaid) == (0, (1 << 31) - 1)   # as a bit width


@pytest.mark.parametrize("bx", [0, 1, 2, 3, 6, 63])
def test_conv3d_against_source(bx):
    """Every thread's loads in each iteration, from the exact expressions, are the source's.
    Threads cover each padding edge: tx & 15 and (tx >> 4) & 15 in {0, 1, 14, 15}, each tx >> 8."""
    accesses = execute.accesses(CONV3D, "conv3d_kernel")
    loads = [a for a in accesses if a.kind == "load"]
    stores = [a for a in accesses if a.kind == "store"]
    edges = (0, 1, 14, 15)
    for tx in (z << 8 | y << 4 | x for z in range(4) for y in edges for x in edges):
        for ax4 in (0, 1, 7):
            env = dict(BASES, **{"tid.x": tx, "ctaid.x": bx, "i.0x190": ax4, "n.0x190": 8})
            memo = {}
            seen = Counter()
            for a in loads:
                if not value(a.condition, env, memo): continue
                address = value(a.address, env, memo)
                base = max((n for n, b in BASES.items() if b <= address), key=BASES.get)
                assert (address - BASES[base]) % 4 == 0 and a.width == 32
                seen[base, (address - BASES[base]) // 4] += 1
            assert seen == conv3d_reference(bx, tx, ax4), (tx, ax4)
            assert [value(a.address, env, memo) for a in stores if value(a.condition, env, memo)] == \
                   [BASES["arg1"] + 4 * (bx * 1024 + tx)] * 2


def test_reshape_kernels():
    rows = show(CONV3D, "fused_reshape_add_kernel_1")
    assert [r[3] for r in rows] == ["arg1 + 4*(ctaid.x / 4)", "arg2 + 4096*ctaid.x + 4*tid.x", "arg0 + 4096*ctaid.x + 4*tid.x"]


def test_bounds_check():
    data = kernel("""
S2R R0, SR_TID.X;
ISETP.GE.AND P0, PT, R0, c[0][$count], PT;
@P0 EXIT;
ULDC.64 UR4, c[0][0x118];
IMAD.WIDE R2, R0, R9, c[0][$data];
STG.E [R2.64], RZ;
EXIT;""")
    assert show(data) == [(0x60, "store", "ram", "arg0 + 4*tid.x", "tid.x s< arg1")]


def test_grid_stride_loop():
    data = kernel("""
S2R R0, SR_TID.X;
S2R R1, SR_CTAID.X;
IMAD R0, R1, c[0][0x0], R0;
ULDC.64 UR4, c[0][0x118];
MOV R7, c[0][0x0];
IMAD R7, R7, c[0][0xc], RZ;
loop:
IMAD.WIDE R2, R0, R9, c[0][$data];
LDG.E R5, [R2.64];
IADD3 R5, R5, 0x1, RZ;
STG.E [R2.64], R5;
IADD3 R0, R0, R7, RZ;
ISETP.GE.AND P0, PT, R0, c[0][$count], PT;
@!P0 BRA loop;
EXIT;""")
    rows = show(data)
    address = "arg0 + 4*ctaid.x*ntid.x + 4*i.0x70*nctaid.x*ntid.x + 4*tid.x"
    assert [r[:4] for r in rows] == [(0x80, "load", "ram", address), (0xa0, "store", "ram", address)]


# A function in the kernel's .text, returning through R10:R11 (docs/assembling.md).
CALL = """
S2R R0, SR_TID.X;
ULDC.64 UR4, c[0][0x118];
ISETP.GE.AND P0, PT, R0, c[0][$count], PT;
@P0 EXIT;
{before}
MOV R10, $back;
MOV R11, RZ;
{guard} CALL.REL.NOINC `(index);
back:
IMAD.WIDE R2, R4, R9, c[0][$data];
STG.E [R2.64], RZ;
EXIT;
.function index
ISETP.GE.AND P1, PT, R0, 0x10, PT;
@P1 BRA big;
IADD3 R4, R0, 0x1, RZ;
RET.REL.NODEC R10 `(k);
big:
IADD3 R4, R0, 0x2, RZ;
RET.REL.NODEC R10 `(k);"""

# A loop whose every iteration calls `step`, which alone advances R7.
CALL_IN_LOOP = """
S2R R0, SR_TID.X;
ULDC.64 UR4, c[0][0x118];
MOV R5, RZ;
MOV R7, R0;
loop:
MOV R10, $back;
MOV R11, RZ;
CALL.REL.NOINC `(step);
back:
IMAD.WIDE R2, R7, R9, c[0][$data];
STG.E [R2.64], RZ;
IADD3 R5, R5, 0x1, RZ;
ISETP.LT.AND P0, PT, R5, 0x4, PT;
@P0 BRA loop;
EXIT;
.function step
IADD3 R7, R7, 0x20, RZ;
RET.REL.NODEC R10 `(k);"""


def test_call():
    """The function runs inline; its two returns join at the return address, under the call's guard."""
    assert [r[3:] for r in show(kernel(CALL.format(before="", guard="")))] == [
        ("arg0 + 4*tid.x + 8", "tid.x s< arg1 && 16 s<= tid.x"),
        ("arg0 + 4*tid.x + 4", "tid.x s< arg1 && (arg1 s<= tid.x || tid.x s< 16)")]


EXIT_32 = "ISETP.GE.AND P2, PT, R0, 0x20, PT;\n@P2 EXIT;\n"


@pytest.mark.parametrize("function", [
    EXIT_32,
    "MOV R12, $inner_back;\nMOV R13, RZ;\nCALL.REL.NOINC `(inner);\ninner_back:\n",   # in a nested call
])
def test_exit_in_call(function):
    """After the call: the call's condition, less the paths that ended inside the function."""
    body = CALL.format(before="", guard="").replace(".function index\n", ".function index\n" + function)
    data = kernel(body + "\n.function inner\n" + EXIT_32 + "RET.REL.NODEC R12 `(k);")
    assert [r[3:] for r in show(data)] == [
        ("arg0 + 4*tid.x + 8", "tid.x s< arg1 && tid.x s< 32 && 16 s<= tid.x"),
        ("arg0 + 4*tid.x + 4", "tid.x s< arg1 && tid.x s< 32 && (arg1 s<= tid.x || 32 s<= tid.x || tid.x s< 16)")]


def test_exit_in_function_loop():
    """A path ended in the function's loop has a per-iteration condition: the returns' own
    conditions, resolved after the loop, are kept. Threads below 4 exit at iteration tid.x."""
    data = kernel(CALL.format(before="", guard="").replace(".function index\n", """.function index
MOV R12, RZ;
again:
ISETP.GE.AND P2, PT, R12, R0, PT;
@P2 EXIT;
IADD3 R12, R12, 0x1, RZ;
ISETP.LT.AND P3, PT, R12, 0x4, PT;
@P3 BRA again;
"""))
    assert [r[4] for r in show(data)][0] == "tid.x s< arg1 && n.0xc0 - 1 s< tid.x && 4 s<= n.0xc0 && 16 s<= tid.x"


def test_predicated_call():
    data = kernel(CALL.format(before="MOV R4, R0;\nISETP.LT.AND P2, PT, R0, 0x8, PT;", guard="@P2"))
    assert [r[3] for r in show(data)] == ["arg0 + 4*tid.x + 8", "arg0 + 4*tid.x + 4", "arg0 + 4*tid.x"]


def test_call_that_never_returns():
    """ptxas's loop exit through a call (sm_80 conv2d_kernel): a branch, so the store follows the loop."""
    data = kernel("""
S2R R0, SR_TID.X;
ULDC.64 UR4, c[0][0x118];
MOV R5, RZ;
loop:
IADD3 R5, R5, 0x1, RZ;
ISETP.GE.AND P0, PT, R5, 0x8, PT;
@P0 CALL.REL.NOINC `(done);
BRA loop;
done:
IADD3 R6, R0, R5, RZ;
IMAD.WIDE R2, R6, R9, c[0][$data];
STG.E [R2.64], RZ;
EXIT;""")
    accesses, trips = execute.analysis(data, "k")
    assert [(t.n.expr(32), accesses[0].loops) for t in trips] == [(bitvec.const(8, 32), ())]
    assert [r[3:] for r in show(data)] == [("arg0 + 4*n.0x40 + 4*tid.x", "8 s<= n.0x40")]


def test_call_in_loop():
    """Registers only the function writes are loop-carried."""
    assert [r[3:] for r in show(kernel(CALL_IN_LOOP))] == [("arg0 + 128*i.0x50 + 4*tid.x + 128", "true")]


@pytest.mark.parametrize("body,reason", [
    (CALL_IN_LOOP.replace("IADD3 R7, R7, 0x20, RZ;", "IADD3 R7, R7, 0x20, RZ;\nCALL.REL.NOINC `(step);"), "recursive call"),
    (CALL.format(before="", guard="").replace("MOV R10, $back;", "MOV R10, 0x10;"), "return to 0x10 from call"),
    (CALL_IN_LOOP.replace("IADD3 R7, R7, 0x20, RZ;", "MOV R12, 0x3;\nagain:\nIADD3 R12, R12, -0x1, RZ;\n"
                          "ISETP.NE.AND P3, PT, R12, RZ, PT;\n@P3 BRA again;"), "inside a loop to a function with a loop"),
    (CALL_IN_LOOP.replace("@P0 BRA loop;", "MOV R10, $twice;\nCALL.REL.NOINC `(step);\ntwice:").replace(
        "IADD3 R7, R7, 0x20, RZ;", "MOV R12, 0x3;\nagain:\nIADD3 R12, R12, -0x1, RZ;\nISETP.NE.AND P3, PT, R12, RZ, PT;\n@P3 BRA again;").replace(
        "MOV R5, RZ;\nMOV R7, R0;\nloop:", "MOV R5, RZ;\nMOV R7, R0;"), "runs in more than one call"),
])
def test_unsupported_calls(body, reason):
    with pytest.raises(execute.Unsupported, match=reason):
        execute.accesses(kernel(body), "k")


def test_predication_and_join():
    data = kernel("""
S2R R0, SR_TID.X;
ULDC.64 UR4, c[0][0x118];
ISETP.GE.AND P0, PT, R0, c[0][$count], PT;
@P0 BRA other;
IADD3 R4, R0, 0x10, RZ;
BRA join;
other:
IADD3 R4, R0, 0x20, RZ;
join:
IMAD.WIDE R2, R4, R9, c[0][$data];
@P0 LDG.E R5, [R2.64];
EXIT;""")
    assert show(data) == [(0x90, "load", "ram", "arg0 + 4*tid.x + 128", "arg1 s<= tid.x")]


def test_join_cases():
    data = kernel("""
S2R R0, SR_TID.X;
ULDC.64 UR4, c[0][0x118];
ISETP.GE.AND P0, PT, R0, c[0][$count], PT;
@P0 BRA other;
IADD3 R4, R0, 0x10, RZ;
BRA join;
other:
IADD3 R4, R0, 0x20, RZ;
join:
IMAD.WIDE R2, R4, R9, c[0][$data];
LDG.E R5, [R2.64];
EXIT;""")
    assert sorted(show(data)) == [(0x90, "load", "ram", "arg0 + 4*tid.x + 128", "arg1 s<= tid.x"),
                                  (0x90, "load", "ram", "arg0 + 4*tid.x + 64", "tid.x s< arg1")]


def test_shared_tile():
    data = kernel("""
S2R R0, SR_TID.X;
ULDC.64 UR4, c[0][0x118];
IMAD.WIDE R2, R0, R9, c[0][$data];
LDG.E R5, [R2.64];
IMAD.SHL.U32 R6, R0, 0x4, RZ;
STS [R6], R5;
BAR.SYNC.DEFER_BLOCKING 0x0;
LDS R7, [R6+0x4];
STG.E [R2.64], R7;
EXIT;""")
    rows = show(data)
    assert [r[1:4] for r in rows] == [("load", "ram", "arg0 + 4*tid.x"), ("store", "shared", "4*tid.x"),
                                      ("load", "shared", "4*tid.x + 4"), ("store", "ram", "arg0 + 4*tid.x")]


def test_loaded_values():
    """A load from memory the kernel never stores is the entry value; others are fresh symbols."""
    data = kernel("""
S2R R0, SR_TID.X;
ULDC.64 UR4, c[0][0x118];
IMAD.WIDE R2, R0, R9, c[0][$data];
LDG.E R5, [R2.64];
IMAD.WIDE R2, R5, R9, c[0][$data];
LDG.E R6, [R2.64];
EXIT;""")
    assert show(data)[1][3] == "arg0 + 4*ram[arg0 + 4*tid.x]"


@pytest.mark.parametrize("e, text", [
    (bitvec.param("x", 32) << 2, "4*x"),
    (bitvec.param("x", 32) - bitvec.param("y", 32) + bitvec.param("y", 32) * 3, "x + 2*y"),
    (bitvec.zext(bitvec.param("x", 32), 64) * 4 + bitvec.const(-8, 64), "4*x - 8"),
    ((bitvec.param("x", 32) << 4) >> 6, "x / 4"),
    ((bitvec.param("x", 32) << 4) & 0x30, "16*(x % 4)"),
    ((bitvec.param("x", 32) & 255) >> 4, "(x / 16) % 16"),
    ((((bitvec.param("x", 32) & 31) + 1) >> 1) * 4, "4*(((x % 32) + 1) / 2)"),
    (bitvec.param("y", 32) & ~(bitvec.param("x", 32) << 4), "y & ~(16*x)"),
    ((bitvec.param("x", 32) >> 6) << 6, "64*(x / 64)"),
    ((bitvec.param("x", 32) ^ bitvec.const(-1, 32)) + 1, "-x"),   # an XOR with all ones is a NOT
    (bitvec.zext(bitvec.param("x", 32), 64) ^ bitvec.const(0xffffffff, 64), "-x + 2^32 - 1"),   # the low 32 bits' NOT
    (bitvec.param("y", 32) & (bitvec.param("x", 32) ^ bitvec.const(-1, 32)), "y & ~x"),
    (bitvec.concat(bitvec.param("x", 32), bitvec.const(0, 32)), "2^32*x"),
    ((bitvec.param("x", 32) << 4) & bitvec.const(-16, 32), "16*x"),   # known bits: x's low zeros cover the mask's zeros
    ((bitvec.param("x", 32) & 15) & bitvec.const(255, 32), "x % 16"),   # x fits in the mask's low ones
    ((bitvec.param("x", 32) & 7) & ~(bitvec.param("y", 32) << 3), "x % 8"),   # a LOP3 bit select's half
    (bitvec.op("shr", bitvec.op("shl", bitvec.sext(bitvec.extract(bitvec.zext(bitvec.param("x", 32), 64) + bitvec.const(0xffffffff, 64), 31, 0), 64),
                                bitvec.const(31, 64), w=64), bitvec.const(32, 64), w=64), "(x - 1) / 2"),   # nvcc's (x - 1) >> 1 (ConvTranspose2d)
    (bitvec.shift("shr", bitvec.binary("mul", bitvec.zext(bitvec.param("y", 32), 64), bitvec.param("p", 64)), bitvec.const(32, 64)),
     "(p*y) / 2^32"),   # a floor of a product: no lone input to cast
    (bitvec.zext(bitvec.binary("mul", bitvec.param("y", 32), bitvec.extract(bitvec.param("p", 64), 63, 32)), 64) + bitvec.param("p", 64),
     "p + y*p[63:32]"),
    (bitvec.extract(bitvec.param("s", 384), 287, 256), "s[287:256]"),   # a field of a struct argument
    (bitvec.extract(bitvec.param("s", 384), 287, 256) + bitvec.extract(bitvec.param("s", 384), 319, 288), "s[287:256] + s[319:288]"),
    (bitvec.zext(bitvec.extract(bitvec.param("w", 64), 31, 0), 64) + bitvec.zext(bitvec.extract(bitvec.param("w", 64), 63, 32), 64),
     "w[31:0] + w[63:32]"),   # two fields of one input word: neither assumed 0
    (bitvec.concat(bitvec.extract(bitvec.param("p", 64), 63, 32), bitvec.extract(bitvec.param("p", 64), 31, 0)), "p"),   # a pointer read in halves
])
def test_readable(e, text):
    assert str(normal.readable(e)) == text


@pytest.mark.parametrize("c, text", [
    (bitvec.op("ult", bitvec.const(15, 32), bitvec.param("x", 32) - 1, w=1), "x < 1 || 17 <= x"),
    (bitvec.op("ult", bitvec.param("x", 32) - 1, bitvec.const(16, 32), w=1), "1 <= x && x < 17"),
    (bitvec.op("ule", bitvec.param("x", 32) + 5, bitvec.const(9, 32), w=1), "x <= 4"),   # no offset below x: a moved constant
    (bitvec.op("eq", -(bitvec.param("x", 32) & 15), bitvec.const(1, 32), w=1), "-(x % 16) == 1"),
])
def test_range_conditions(c, text):
    """Conv3d's padding check: the compiler's unsigned test of x - 1 is the range 1 <= x < 17."""
    assert normal.condition(c) == text


@pytest.mark.parametrize("c, decided", [
    (bitvec.op("eq", bitvec.param("x", 32) & 15, bitvec.const(0xfffffffe, 32), w=1), normal.FALSE),
    (bitvec.op("eq", -(bitvec.param("x", 32) & 15), bitvec.const(1, 32), w=1), normal.FALSE),
    (bitvec.op("ne", (bitvec.param("x", 32) & 15) + 2, bitvec.const(0, 32), w=1), normal.TRUE),
    (bitvec.op("eq", -(bitvec.param("x", 32) & 15), bitvec.const(0xfffffff1, 32), w=1), None),   # x & 15 == 15
    (bitvec.op("ult", bitvec.const(16, 32), (bitvec.param("x", 32) & 15) + 1, w=1), normal.FALSE),   # h + 1 < 17
    (bitvec.op("ule", bitvec.param("x", 32) & 15, bitvec.const(15, 32), w=1), normal.TRUE),
    (bitvec.op("slt", bitvec.param("x", 32) & 15, bitvec.const(16, 32), w=1), normal.TRUE),
    (bitvec.op("ult", bitvec.const(14, 32), bitvec.param("x", 32) & 15, w=1), None),
])
def test_comparisons_decided_by_range(c, decided):
    """Conv3d's dead lower-bound checks of ax7 + (tid.x & 15): tid.x & 15 is never -1 or -2."""
    assert normal.decided(c) is (c if decided is None else decided)


def test_condition_reads_as_source():
    """ConvTranspose2d's guard: row <= 30, col != 0, and both parities in one compare, tid.x & 0x21 == 1."""
    x = bitvec.param("x", 32)
    skip = bitvec.any_of(bitvec.op("ne", x & 0x21, bitvec.const(1, 32), w=1),
                         bitvec.op("ult", bitvec.const(30, 32), x >> 5, w=1),
                         bitvec.op("eq", x & 31, bitvec.const(0, 32), w=1))
    assert normal.condition(normal.negate(skip)) == "x % 2 == 1 && (x / 32) % 2 == 0 && x / 32 <= 30"


def test_join_of_joins_collapses():
    """argmax_kernel's unrolled data-dependent branches: a join whose incoming condition is an
    earlier join's disjunction still merges back to the dominating condition."""
    a, p, n, g = (bitvec.param(s, 1) for s in "apng")
    first = normal.disj([normal.all_of((a, p, normal.negate(n), normal.negate(g))), normal.all_of((a, normal.negate(p)))])
    assert normal.disj([normal.all_of((a, p, n)), normal.all_of((a, p, normal.negate(n), g)), first]) is a


def multiply_high(x, m, k):
    """The compiler's division by a constant: (x·m) >> 32 in 64 bits, its low word, then >> k."""
    product = bitvec.op("shr", x * bitvec.const(m, 64), bitvec.const(32, 64))
    return bitvec.op("shr", bitvec.extract(product, 31, 0), bitvec.const(k, 32))


def test_magic_division():
    """⌊x·M / 2^34⌋ is x / 7 where Granlund and Montgomery's condition holds (x < 2^10), and the
    remainder x - 7 (x / 7) reads x % 7; over all of 32 bits the same multiply is not x / 7."""
    x = bitvec.zext(bitvec.param("x", 10), 64)
    q = multiply_high(x, 0x92492493, 2)
    assert str(normal.readable(q)) == "x / 7" and str(normal.exact(q)) == "x / 7"
    assert str(normal.readable(bitvec.extract(x, 31, 0) - q * bitvec.const(7, 32))) == "x % 7"
    assert "/ 7" not in str(normal.readable(multiply_high(bitvec.zext(bitvec.param("x", 32), 64), 0x92492493, 2)))
    for v in range(1 << 10):
        assert value(q, {"x": v}, {}) == v // 7


def test_division_under_readable_ranges():
    """resnet18's conv2d: a sign-extended 32-bit dividend divides by 784 only without signed
    overflow (64 c + t < 2^31), so the exact form keeps the multiply and the readable one divides."""
    c, t = bitvec.zext(bitvec.param("c", 31), 32), bitvec.zext(bitvec.param("t", 6), 32)
    q = multiply_high(bitvec.sext(c * bitvec.const(64, 32) + t, 64), 0x5397829d, 8)
    assert str(normal.readable(q)) == "(64*c + t) / 784" and "784" not in str(normal.exact(q))


def test_struct_argument_fields():
    """A struct argument is one input whose fields are its bit slices, each read as exactly its
    bits: a low slice read as a C cast would assume the fields above it 0. Here C + 4*tid.x*M, C at
    byte 0 and M at byte 32."""
    k = kernel("\nS2R R0, SR_TID.X;\nIMAD R0, R0, c[0][$s+0x20], RZ;\nULDC.64 UR4, c[0][0x118];\nIMAD.WIDE R2, R0, R9, c[0][$s];\nSTG.E [R2.64], RZ;\nEXIT;",
               ".param s, 48, 8")
    assert show(k) == [(0x50, "store", "ram", "4*tid.x*arg0[287:256] + arg0[63:0]", "true")]


def test_trip_counts():
    """Conv3d's ax4 loop runs 8 times; the pointer loop runs until its counter reaches `count`."""
    trips = lambda data, name: {t.header: str(t.n) for t in execute.analysis(data, name)[1]}
    assert trips(CONV3D, "conv3d_kernel") == {0x190: "8"}
    assert trips(kernel(POINTER_LOOP), "k") == {0x50: "arg1"}


def test_access_values():
    """A vector add: each load's value is its symbol, and the store's value is their fadd."""
    data = kernel("""
S2R R0, SR_TID.X;
ULDC.64 UR4, c[0][0x118];
IMAD.WIDE.U32 R2, R0, R9, c[0][$a];
IMAD.WIDE.U32 R4, R0, R9, c[0][$b];
LDG.E R6, [R2.64];
LDG.E R7, [R4.64];
IMAD.WIDE.U32 R2, R0, R9, c[0][$c];
FADD R6, R6, R7;
STG.E [R2.64], R6;
EXIT;""", ".param a, 8, 8\n.param b, 8, 8\n.param c, 8, 8")
    x, y, out = execute.accesses(data, "k")
    assert (x.value.op, y.value.op) == ("param", "param")
    assert out.kind == "store" and out.value.op == "nanresult" and out.value.args[0].op == "fadd"
    assert [a for a in out.value.args[0].args if isinstance(a, bitvec.Expr)] == [x.value, y.value]


def test_exact_is_modular():
    x = bitvec.param("x", 32)
    step = normal.exact(bitvec.extract(bitvec.zext(x, 64) + 1, 31, 0)) - normal.exact(x)
    assert step.is_constant() and str(step) == "1"


def test_cli_json(capsys):
    main([str(HERE / "symbolic/Conv3d-3x3x3.cubin"), "--kernel", "conv3d_kernel", "--json"])
    record = json.loads(capsys.readouterr().out)
    assert record["kernel"] == "conv3d_kernel" and len(record["accesses"]) == 56
    assert {"exact_address", "exact_condition", "address", "condition"} <= record["accesses"][0].keys()


POINTER_LOOP = """
S2R R0, SR_TID.X;
ULDC.64 UR4, c[0][0x118];
IMAD.WIDE.U32 R2, R0, R9, c[0][$data];
MOV R6, RZ;
loop:
LDG.E R5, [R2.64];
IADD3 R2, P1, PT, R2, 0x80, RZ;
IADD3.X R3, RZ, R3, RZ, P1, !PT;
IADD3 R6, R6, 0x1, RZ;
ISETP.NE.AND P0, PT, R6, c[0][$count], PT;
@P0 BRA loop;
EXIT;"""


def test_pointer_carry_loop():
    """A 64-bit pointer stepped by an IADD3 / IADD3.X carry pair is one 64-bit induction variable."""
    data = kernel(POINTER_LOOP)
    assert show(data) == [(0x50, "load", "ram", "arg0 + 128*i.0x50 + 4*tid.x", "true")]
    load, = execute.accesses(data, "k")
    base = (1 << 32) - 0x100   # the carry fires during the loop
    for tid, i in product((0, 1, 63), range(4)):
        env = {"arg0": base, "tid.x": tid, "i.0x50": i}
        assert value(load.address, env, {}) == base + 4 * tid + 128 * i


def test_software_pipelined_pointer():
    """AdaptiveAvgPool's mean_kernel pattern: the low half runs ahead in another register (R0),
    copied into the address register (MOV R4, R0) before the loads, the carry applied after."""
    data = kernel("""
S2R R7, SR_TID.X;
ULDC.64 UR4, c[0][0x118];
IMAD.WIDE.U32 R4, R7, R9, c[0][$data];
IADD3 R0, P1, PT, R4, 0x40, RZ;
IADD3.X R5, RZ, R5, RZ, P1, !PT;
MOV R6, RZ;
loop:
MOV R4, R0;
IADD3 R0, P1, PT, R4, 0x80, RZ;
LDG.E R8, [R4.64+-0x40];
IADD3.X R5, RZ, R5, RZ, P1, !PT;
IADD3 R6, R6, 0x1, RZ;
ISETP.NE.AND P0, PT, R6, c[0][$count], PT;
@P0 BRA loop;
EXIT;""")
    assert [r[3] for r in show(data)] == ["arg0 + 128*i.0x70 + 4*tid.x"]


def test_predicated_address_register():
    """resnet18's conv2d8_kernel pattern: @P0 IMAD.WIDE writes the address register only when P0
    (a conjunction) holds, so it is ite(P0, new, stale); the @P0 load sees only the new arm."""
    data = kernel("""
S2R R7, SR_TID.X;
ULDC.64 UR4, c[0][0x118];
ISETP.GT.AND P3, PT, R7, 0x3, PT;
ISETP.LT.AND P0, PT, R7, 0x40, P3;
LDC.64 R4, c[0][$data];
MOV R6, RZ;
loop:
@P0 IMAD.WIDE R2, R7, R9, R4;
@P0 LDG.E R8, [R2.64];
IADD3 R4, P1, PT, R4, 0x80, RZ;
IADD3.X R5, RZ, R5, RZ, P1, !PT;
IADD3 R6, R6, 0x1, RZ;
ISETP.NE.AND P2, PT, R6, c[0][$count], PT;
@P2 BRA loop;
EXIT;""")
    assert [r[3:] for r in show(data)] == [("arg0 + 128*i.0x70 + 4*tid.x", "tid.x s< 64 && 3 s< tid.x")]


def carries():
    a, b, c, h = (bitvec.param(n, 32) for n in "abch")
    x = bitvec.param("x", 64)
    z = lambda v: bitvec.zext(v, 64)
    two = z(a) + 0x80
    three = z(a) + z(b) + z(c)
    pu, pv = three >= bitvec.const(1 << 32, 64), three >= bitvec.const(1 << 33, 64)
    return [bitvec.concat(bitvec.extract(z(h) + z(two >= bitvec.const(1 << 32, 64)), 31, 0), bitvec.extract(two, 31, 0)),
            bitvec.concat(bitvec.extract(z(h) + z(pu) + z(pv), 31, 0), bitvec.extract(three, 31, 0)),
            z(bitvec.extract(x, 63, 32)), z(bitvec.extract(x, 47, 16)), z(bitvec.extract(x + 5, 31, 0)),
            bitvec.concat(h + bitvec.zext(two >= bitvec.const(1 << 32, 64), 32), bitvec.extract(two, 31, 0)),   # IMAD.X
            lea_sext(),
            bitvec.sext(a + b, 64) * 3,
            bitvec.op("shr", z(a) + (z(b) << 32), bitvec.const(32, 64)) + z(c)]   # unscaled: left alone


def lea_sext():
    """LEA / LEA.HI.X of a sign-extended index: {c, h} + 4*sext64(a), the sign from SHF.R.S32.HI."""
    a, c, h = (bitvec.param(n, 32) for n in "ach")
    z = lambda v: bitvec.zext(v, 64)
    sign = bitvec.op("shf.r.clamp.hi.s32", bitvec.const(0, 32), a, bitvec.const(31, 32))
    low = z(bitvec.extract(z(a) << 2, 31, 0)) + z(h)
    high = bitvec.extract((bitvec.concat(sign, a) << 2) >> 32, 31, 0)
    return bitvec.concat(bitvec.extract(z(high) + z(c) + z(low >= bitvec.const(1 << 32, 64)), 31, 0), bitvec.extract(low, 31, 0))


def test_sign_extended_index_reads_as_sum():
    assert str(normal.readable(lea_sext())) == "4*a + 2^32*c + h"


@pytest.mark.parametrize("e", carries(), ids=range(9))
def test_carry_rewrites_are_exact(e):
    import random
    rng = random.Random(1)
    p = normal.exact(e).expr(64)
    edges = (0, 1, 0x7f, 0x80, 0xffffff80, 0xfffffffe, 0xffffffff)
    for _ in range(300):
        env = {n: rng.choice(edges + (rng.getrandbits(32),)) for n in "abch"} | {"x": rng.getrandbits(64)}
        assert value(e, env, {}) == value(p, env, {})


def test_three_input_carry_cancels():
    a, b, c, h = (bitvec.param(n, 32) for n in "abch")
    z = lambda v: bitvec.zext(v, 64)
    three = z(a) + z(b) + z(c)
    pu, pv = three >= bitvec.const(1 << 32, 64), three >= bitvec.const(1 << 33, 64)
    e = bitvec.concat(bitvec.extract(z(h) + z(pu) + z(pv), 31, 0), bitvec.extract(three, 31, 0))
    assert str(normal.readable(e)) == "a + b + c + 2^32*h"


def test_shared_subexpressions():
    """sass-symbolic's `let`: a subexpression printed more than once is named once; the plain
    printer spells it out."""
    x, y, z = (bitvec.param(n, 32) for n in "xyz")
    f = (x * 3 + y * 5 + z * 7) >> 4
    address, condition = f * 4 + ((f + x) >> 2), bitvec.op("ult", f, bitvec.const(9, 32), w=1)
    render = lambda p: [p.poly(normal.readable(address)), p.condition(condition)]
    assert normal.shared(render) == (["4*v1 + ((x + v1) / 4)", "v1 < 9"], [("v1", "(3*x + 5*y + 7*z) / 16")])
    assert render(normal.PLAIN) == ["4*((3*x + 5*y + 7*z) / 16) + ((x + ((3*x + 5*y + 7*z) / 16)) / 4)", "(3*x + 5*y + 7*z) / 16 < 9"]
    assert normal.shared(lambda p: [p.poly(normal.readable(x + 1))]) == (["x + 1"], [])


def test_slice_drops_only_operand_overflow():
    """IADD3 adds zero-extended operands at 64 bits; the 32-bit slice of zext64(x) + zext64(-y) is
    x - y, the 2^32 of -y's cast dropped. A low word x - 2^32 ⌊x / 2^32⌋ keeps its floor: that
    multiple of 2^32 is the truncation itself, not an operand's overflow count."""
    x, y = bitvec.param("x", 32), bitvec.param("y", 32)
    assert str(normal.readable(bitvec.extract(bitvec.zext(x, 64) + bitvec.zext(-y, 64), 31, 0))) == "x - y"
    big = normal.Poly.atom(bitvec.param("z", 64))
    low = big - normal.floor(big, 32).scale(1 << 32)
    assert normal.sliced(low, 32, frozenset()).key() == low.key()


def test_floor_atoms_read_back():
    """A floor atom is the WIDE-bit expression of its dividend shifted, and reading that expression
    back (`polynomial`) gives the dividend, negative coefficients and products included."""
    x, y = (normal.Poly.atom(bitvec.param(n, 32)) for n in "xy")
    p = x.scale(-3) + x * y + normal.Poly.constant(-5)
    (a,), = normal.floor(p, 4).terms
    dividend, k = normal.floor_of(a)
    assert k == 4 and dividend.key() == p.key()


def test_floor_identity_is_by_remainder():
    """⌊(x + 2^32 + 1) / 2^32⌋ and ⌊(x + 1) / 2^32⌋ are spelled apart, as written, but are one value
    plus 1: they share `same`, which the reader uses to carry one's solution to the other."""
    x = normal.Poly.atom(bitvec.param("x", 64))
    a, b = (next(iter(normal.floor(x + normal.Poly.constant(c), 32).atoms())) for c in ((1 << 32) + 1, 1))
    assert a is not b and normal.same(a) == normal.same(b)


def test_magic_with_constant_in_quotient():
    """⌊M (x + 1) / 2^33⌋, M = 0xaaaaaaab, is (x + 1) / 3 for x < 8: the constant is M times Q's 1,
    not a rounding offset (as one it breaks Granlund and Montgomery's bound)."""
    x = normal.Poly.atom(bitvec.zext(bitvec.param("x", 3), 64))
    assert str(normal.magic(x.scale(0xaaaaaaab) + normal.Poly.constant(0xaaaaaaab), 33)) == "(x + 1) / 3"


def test_counts_are_not_divisions():
    """The same multiply-high read as an overflow count or carry stays a floor: compilers write a
    division by a constant as a high slice, never as a cast's overflow."""
    x = normal.Poly.atom(bitvec.zext(bitvec.param("x", 10), 64)).scale(0x92492493)
    assert str(normal.floor(x, 34)) == "x / 7" and "/ 7" not in str(normal.floor(x, 34, count=True))


@pytest.mark.parametrize("arch", ["SM75", "SM89", "SM90", "SM100", "SM120"])
def test_stack_constant_width(arch):
    from sass import launch
    dims, stack, shared, local = launch.LAUNCH_LAYOUT[arch]
    base = 0x380 if arch in ("SM100", "SM120") else 0x160
    image = dict(arch=arch, parameter_base=base, parameters=[dict(offset=0, size=8), dict(offset=8, size=8)])
    constants = inputs.Inputs(image)
    assert constants.cbank(bitvec.const(stack, 64), 32) is bitvec.param("stack", 32)
    for i in range(2):
        assert constants.cbank(bitvec.const(base + 8*i, 64), 64) is bitvec.param(f"arg{i}", 64)
    for offset, name in ((shared, "shared_window"), (local, "local_window")):
        if offset is not None:
            assert constants.cbank(bitvec.const(offset, 64), 64) is bitvec.param(name, 64)


def test_sm121_first_pointer():
    data = assemble_cubin(""".target SM120
.kernel k
.param input, 8, 8
.param output, 8, 8
.registers 10, 10
LDC R1, c[0x0][0x37c];
LDC.64 R2, c[0x0][0x380];
LDC.64 R4, c[0x0][0x388];
LDG.E R6, desc[UR6][R2.64];
STG.E desc[UR6][R4.64], R6;
EXIT;
.endkernel
""")
    # SM121 cubins use the SM120 instruction descriptions and launch layout.
    import struct
    patched = bytearray(data)
    flags = struct.unpack_from("<I", patched, 48)[0]
    struct.pack_into("<I", patched, 48, (flags & ~0xff) | 121)
    image = cubin.kernel_image(bytes(patched), "k")
    assert image["arch"] == "SM120"
    rows = show(bytes(patched))
    assert [(row[1], row[3]) for row in rows] == [("load", "arg0"), ("store", "arg1")]
