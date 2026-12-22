from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from sass import launch, paths
from sass.assemble import assemble_cubin
from sass.decode import cubin, pydecode
from tests.harness import gpu
from tests.refs import warp


def fixture(arch, opcode, diverge=False):
    threads, block = 128, 64
    guard = 0xaaaaaaaa
    address = 'desc[UR4][R20.64]' if arch == 'SM90' else '[R20.64]'
    match opcode:
        case 'R2UR':
            schedule = ' @sched(dst_wr_sb=0)' if arch == 'SM89' else ''
            instruction = f'R2UR P0, UR6, R0{schedule};'
            expected = []
            for start in range(0, threads, 32):
                uniform, flags = warp.r2ur(range(start, start + 32), guard)
                expected.extend(uniform | (flags[lane] if guard >> lane & 1 else 1) << 32 for lane in range(32))
        case 'ELECT' | 'ELECT_EMPTY':
            empty = opcode == 'ELECT_EMPTY'
            instruction = f"ELECT P0, UR6, {'!PT' if empty else 'P2'};"
            uniform, flags = warp.elect_predicate([0 if empty else lane & 2 for lane in range(32)], guard, False)
            expected = [uniform | (flags[lane % 32] if guard >> (lane % 32) & 1 else 1) << 32 for lane in range(threads)]
    body = f'BSSY B0, joined;\n@!P1 BRA sync;\n{instruction}\nsync:\nBSYNC B0;\njoined:' if diverge else f'@P1 {instruction}'
    name = opcode.lower() + ('_reconverged' if diverge else '_guarded')
    source = f""".target {arch}
.kernel probe
.param input, 8, 8
.param output, 8, 8
.registers 32, 8
.schedule usched_info=WAIT15_END_GROUP, req_bit_set=63
MOV R1, c[0][0x28];
MOV R20, c[0][$output];
MOV R21, c[0][$output+4];
ULDC.64 UR4, c[0][{launch.GLOBAL_DESCRIPTOR[arch]}];
S2R R0, SR_TID.X @sched(dst_wr_sb=0);
S2R R10, SR_CTAID.X @sched(dst_wr_sb=0);
IMAD R0, R10, {block}, R0;
IMAD.WIDE.U32 R20, R0, 8, R20;
LOP3.LUT R3, R0, 1, RZ, 0xc0, !PT;
ISETP.NE.U32.AND P1, PT, R3, RZ, PT;
LOP3.LUT R3, R0, 2, RZ, 0xc0, !PT;
ISETP.NE.U32.AND P2, PT, R3, RZ, PT;
ISETP.EQ.U32.AND P0, PT, RZ, RZ, PT;
UMOV UR6, 0x76543210;
{body}
MOV R8, UR6;
SEL R9, RZ, 1, !P0;
STG.E.64 {address}, R8 @sched(src_rel_sb=0);
EXIT;
.endkernel
"""
    return gpu.Fixture(name, assemble_cubin(source), 'probe', bytes(12 * threads), expected,
                       output_size=8, block=block, scope='block', exit=True,
                       targets=(opcode.split('_')[0],), modes=('exact', 'readable'))


def compiler_elect():
    source = Path(__file__).parents[1] / 'ptx/elect/elect_predicate.ptx'
    with TemporaryDirectory() as directory:
        image = Path(directory) / 'elect.cubin'
        subprocess.run([paths.PTXAS, '-arch=sm_90', str(source), '-o', str(image)], check=True)
        binary = image.read_bytes()
    instructions = [pydecode.decode('SM90', word) for word in cubin.text_words(binary)]
    if not any(d.klass.name == 'elect_Pp_' and d.env['Pp'] == 7 for d in instructions):
        raise ValueError('compiler fixture must execute the literal-PT predicate form of ELECT')
    return gpu.Fixture('elect_compiler_pt', binary, 'elect_predicate', bytes(32 * 12),
                       [1 << 32, *([0] * 31)], output_size=8, scope='block', exit=True,
                       targets=('ELECT',), modes=('exact', 'readable'))


def fixtures(arch):
    fixtures = [fixture(arch, 'R2UR'), fixture(arch, 'R2UR', diverge=True)]
    if arch == 'SM90':
        fixtures.extend((fixture(arch, 'ELECT'), fixture(arch, 'ELECT', diverge=True),
                         fixture(arch, 'ELECT_EMPTY'), compiler_elect()))
    return fixtures
