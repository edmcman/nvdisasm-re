import pytest
from sass.assemble import assemble_raw
from sass.decode import pydecode
from sass.emulate import kernel, reference
from sass.sleigh import modifiers
from tests.harness import autocases, lifted


@pytest.mark.parametrize('arch,word', [
    ('SM120', '7f79ff12ff0400f80618120f00e88500'),
    ('SM120', '4775c400fdffffffffff830b00ea0f00'),
    ('SM120', '307208080d0000000000200000e40f02'),
    ('SM120', '2372000305000000ff001a0000c84f00'),
    ('SM120', '2172070cff0000000000020000e24f00'),
    ('SM120', '0c780002ffffffff7042f10300dc8f00'),
    ('SM120', '358802020300000000028e0700ca0f00'),
    ('SM120', '357812021000000000028e0700e44f00'),
    ('SM120', '7e790820060104fe0499120800280f00'),
    ('SM90', '44780008040000000002000000e20300'),
    ('SM86', '46790000000000000000800300e20f00'),
    ('SM89', '8e79000e1100000086e7100c00e81100'),
    ('SM90', 'a679000e1100000084f3100c00e81100'),
])
@pytest.mark.parametrize('fp', ['exact', 'readable'])
def test_discovery_form(arch, word, fp):
    d = pydecode.decode(arch, bytes.fromhex(word))
    form = modifiers.settings(arch, d)
    cases = autocases.generate(arch, d.klass.name, form, fp, native=d.klass.mnemonic != 'STSM')
    assert cases
    for case in cases:
        status, problems = lifted.run(arch, fp, case)
        assert status in ('native', 'primitive') and not problems, (case.id, problems)


def test_lane_return_pc():
    code = assemble_raw('SM120', """
S2R R0, SR_TID.X;
RPCMOV.32 Rpc.LO, R0;
RPCMOV.32 Rpc.HI, R2;
MOV R0, 0;
YIELD;
RPCMOV.32 R4, Rpc.LO;
RPCMOV.32 R5, Rpc.HI;
IMAD R6, R4, 4, R5;
STG [R6], R4;
EXIT;
""")
    request = dict(kernel=dict(code=code.hex(), threads=32, scope='launch',
                               registers=dict(R2=0x200000)), output=dict(address=0x200000))
    expected = reference.run_kernel(request, 'SM120')
    assert expected.get('outputs') == [i.to_bytes(4, 'little').hex() for i in range(32)], expected
    assert kernel.run_kernel(request, 'SM120') == expected


def test_uniform_wide_immediate_carry():
    code = assemble_raw('SM120', """
UIADD3.64 UR4, UPT, UPT, UR4, 0x10, URZ;
MOV R8, UR5;
STG [R2], R8;
EXIT;
""")
    request = dict(kernel=dict(code=code.hex(), threads=1, scope='launch',
                               registers=dict(R2=0x200000, UR4=0xfffffff0, UR5=1)),
                   output=dict(address=0x200000))
    expected = reference.run_kernel(request, 'SM120')
    assert expected.get('outputs') == ['02000000'], expected
    assert kernel.run_kernel(request, 'SM120') == expected


@pytest.mark.parametrize('arch, selector, expected', [
    ('SM89', '', 3), ('SM120', '', 3), ('SM120', '.ANY', 7),
])
def test_uniform_branch_vote(arch, selector, expected):
    code = assemble_raw(arch, f"""
S2R R0, SR_TID.X;
ISETP.EQ.U32.AND P0, PT, R0, RZ, PT;
MOV R8, 7;
BRA.U{selector} P0, UPT, done;
MOV R8, 3;
done:
IMAD R4, R0, 4, R2;
STG [R4], R8;
EXIT;
""")
    request = dict(kernel=dict(code=code.hex(), threads=32, scope='launch',
                               registers=dict(R2=0x200000)), output=dict(address=0x200000))
    result = reference.run_kernel(request, arch)
    assert result.get('outputs') == [expected.to_bytes(4, 'little').hex()] * 32, result
    assert kernel.run_kernel(request, arch) == result
