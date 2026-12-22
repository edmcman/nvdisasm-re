from sass.assemble import assemble_cubin
from tests.harness import gpu
from tests.refs import regalloc


def fixture(name, donors, decrease, increase, initial=64, warps=8, uniform=False, discard=False, retry=False):
    split = donors * 32
    released = [(w, decrease) for w in range(donors)]
    requests = [(w, increase) for w in range(donors, warps)]
    limits, outcomes = regalloc.allocate(initial, warps, released + requests)
    expected = []
    for w, limit in enumerate(limits):
        before = decrease if w < donors else initial
        success = w >= donors and outcomes[w] and not discard
        expected.extend([initial | before << 32 | success << 64 | limit << 96] * 32)
    attempt = f"USETMAXREG.TRY_ALLOC.CTAPOOL {'UPT' if discard else 'UP0'}, {'UR7' if uniform else increase} @sched(dst_wr_sb=0);"
    first = f"""@!UP1 {attempt}
PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x0;
@P0 EXIT;
BAR.SYNC 0;""" if retry else ""
    source = f"""
.target SM90
.kernel probe
.param input, 8, 8
.param output, 8, 8
.registers {initial}, 16
.schedule usched_info=WAIT15_END_GROUP, req_bit_set=63
MOV R1, c[0][0x28];
MOV R2, c[0][$output];
MOV R3, c[0][$output+4];
ULDC.64 UR4, c[0][0x118];
S2R R0, SR_TID.X @sched(dst_wr_sb=0);
IMAD.WIDE.U32 R2, R0, 0x10, R2;
R2UR UR6, R0;
UISETP.LT.AND UP1, UPT, UR6, {split}, UPT;
UISETP.NE.AND UP0, UPT, URZ, URZ, UPT;
UMOV UR6, {decrease};
UMOV UR7, {increase};
{first}
S2R R4, SR_REGALLOC @sched(dst_wr_sb=0);
@UP1 USETMAXREG.DEALLOC.CTAPOOL {'UR6' if uniform else decrease};
S2R R5, SR_REGALLOC @sched(dst_wr_sb=0);
BAR.SYNC 0x0;
@!UP1 {attempt}
PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x0;
SEL R6, RZ, 0x1, !P0;
S2R R7, SR_REGALLOC @sched(dst_wr_sb=0);
STG.E.128 desc[UR4][R2.64], R4;
EXIT;
.endkernel
"""
    return gpu.Fixture("regalloc_" + name, assemble_cubin(source), "probe", bytes(12 * len(expected)), expected,
                       output_size=16, block=len(expected), scope="block", exit=True,
                       targets=("USETMAXREG.DEALLOC", "USETMAXREG.TRY_ALLOC"), modes=("exact", "readable"))


def fixtures(arch):
    if arch != "SM90": return []
    return [fixture("pools", 1, 39, 88), fixture("rounded", 4, 41, 81), fixture("uniform", 4, 41, 80, uniform=True),
            fixture("discard", 4, 40, 88, discard=True), fixture("equal", 4, 64, 64),
            fixture("retry", 4, 40, 88, retry=True), fixture("unaligned", 4, 61, 64, initial=61),
            fixture("maximum", 4, 24, 256, initial=255), fixture("donors", 8, 40, 112, warps=12), fixture("cudnn", 4, 40, 232, initial=168, warps=12)]
