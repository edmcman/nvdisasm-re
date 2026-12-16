import pytest
from sass import ghidra_bridge
from sass.assemble import assemble_instruction, encoding
from sass.decode import pydecode
from sass.emulate import reference
from sass.semantics import lifter
from sass.sleigh import modifiers
from tests.harness import autocases, lifted
from tests.harness.checks import problems
from tests.harness.selection import arches, require_languages
from tests.refs import integer


@pytest.mark.parametrize('a,b,result', [(0xffffffff,1,0x100000000),
    (0xffffffffffffffff,1,0), (0x12345678ffffffff,0x100000001,0x1234567a00000000)])
def test_wide_reference_boundaries(a,b,result):
    assert integer.iadd64(a,b) == result


def test_unresolved_wide_forms_stay_opaque():
    word = encoding.encode('SM120', 'iadd_64_x_imm__RIR_RIR', Sb=1)
    assert lifter.lift('SM120', bytes.fromhex(word)).status == 'opaque'


def test_wide_carry_output_stays_opaque():
    word = encoding.encode('SM120', 'iadd_64_noimm__RRR_RRR', Pu=0)
    assert lifter.lift('SM120', bytes.fromhex(word)).status == 'opaque'


@pytest.mark.parametrize('fp', ['exact', 'readable'])
@pytest.mark.parametrize('uniform', [False, True])
@pytest.mark.parametrize('negate', [None, 'Ra', 'Rb'])
def test_wide_add_pairs(fp, uniform, negate):
    cls = 'iadd_64_noimm__RUR_RUR' if uniform else 'iadd_64_noimm__RRR_RRR'
    name = 'URb' if uniform and negate == 'Rb' else negate
    fields = {name+'@negate': 1} if name else {}
    word = encoding.encode('SM120', cls, **fields)
    form = modifiers.settings('SM120', pydecode.decode('SM120', bytes.fromhex(word)))
    cases = autocases.generate('SM120', cls, form)
    assert len(cases) == 21
    for case in cases:
        assert lifted.run('SM120', fp, case) == ('native', [])


@pytest.mark.ghidra
@pytest.mark.parametrize('fp', ['exact', 'readable'])
def test_wide_add_pcode(fp, request):
    if 'SM120' not in arches(request.config): pytest.skip('SM120 not selected')
    require_languages([('SM120', fp)])
    cases = []
    for cls in ('iadd_64_noimm__RRR_RRR', 'iadd_64_noimm__RUR_RUR', 'iadd_64_imm__RsIR_RIR'):
        for name in (None, 'Ra') if 'RsIR' in cls else (None, 'Ra', 'URb' if 'RUR' in cls else 'Rb'):
            word = encoding.encode('SM120', cls, **({'Sb': 1} if 'RsIR' in cls else {}), **({name+'@negate':1} if name else {}))
            form = modifiers.settings('SM120', pydecode.decode('SM120', bytes.fromhex(word)))
            cases.extend(autocases.generate('SM120', cls, form, fp))
    for case, result in zip(cases, ghidra_bridge.emulate('SM120', fp, [case.request for case in cases])):
        assert not problems(case.expected, result), (case, result)


@pytest.mark.parametrize('uniform', [False, True])
def test_wide_add_address_feeds_global_load(uniform):
    source = 'UR6' if uniform else 'R6'
    code = b''.join(assemble_instruction('SM120', text) for text in (
        f'IADD.64 R4, PT, R4, {source}', 'LDG.E R8, [R4]', 'EXIT'))
    registers = dict(R4=0xfffffffc, R5=1, **{source:8, ('UR7' if uniform else 'R7'):0})
    request = dict(kernel=dict(code=code.hex(), address=0x1000, threads=1, block_size=1,
                               registers=registers, trace=True, trace_threads=1),
                   memory=[dict(space='ram', address=0x200000004, hex='78563412')],
                   output=dict(address=0x3000))
    result = reference.run_kernel(request, 'SM120')
    assert any(entry['writes'].get('R8') == 0x12345678 for entry in result['trace'])
