import pytest
import struct

from sass.decode import cubin, pydecode
from sass.emulate import reference
from tests.harness import autocases, code_address, device_cases, device_evidence, gpu, hardware, lepc


@pytest.mark.parametrize('arch,cls', [('SM89','lepc_'), ('SM90','lepc__RRR'), ('SM90','lepc__R_I_R')])
def test_lepc_probes_keep_target_and_absolute_anchor(arch, cls):
    cases = autocases.generate(arch, cls, {}, discovery=True)
    scenarios = [device_cases.Scenario('probe', case, 'code_address', arch=arch) for case in cases[:4]]
    probe, = device_cases.kernels(scenarios, raw=True)
    image = device_cases.image([probe])
    relocation, = [r for r in cubin.relocation_metadata(image) if r['type'] == 2]
    assert relocation['symbol'] == probe.name
    assert relocation['symbol_section'] == '.text.' + probe.name
    assert relocation['section'] == '.nv.constant2.' + probe.name
    assert relocation['offset'] == relocation['value'] == relocation['addend'] == 0
    body = cubin.kernel_image(image, probe.name)['code']
    for at, word in probe.code.targets:
        assert int.from_bytes(body[at:at + 16], 'little') & gpu.ENCODING == int.from_bytes(bytes.fromhex(word), 'little') & gpu.ENCODING


def test_code_address_translation_preserves_raw_values_and_disabled_guard():
    case = next(c for c in autocases.generate('SM90', 'lepc__R_I_R', {})
                if c.request['registers']['P0'] == 1 and pydecode.decode('SM90', bytes.fromhex(c.request['word'])).env.get(('Pg', 'not'), 0) == 0)
    case = case._replace(expected={'R8':0, 'R9':0})
    names = ['R8', 'R9', '__code_base_low', '__code_base_high']
    base, target = 0x1234ffffff00, 0x180
    value = base + target + 16
    values = [value & 0xffffffff, value >> 32, base & 0xffffffff, base >> 32]
    raw = code_address.captures(case, names, values, target, True, 'SM90')
    assert raw['values'] == values[:2]
    assert raw['code_address'] == dict(base=base, instruction=base + target, logical=case.request['address'])
    translated = code_address.captures(case, names, values, target, False, 'SM90')
    assert translated['values'] == [0x1040, 0]
    disabled = case._replace(request=case.request | {'registers':{'P0':0}})
    assert code_address.captures(disabled, names, values, target, False, 'SM90')['values'] == values[:2]


@pytest.mark.parametrize('arch', ['SM89', 'SM90'])
def test_lepc_anchored_calls_match_independent_reference(arch):
    for fixture in lepc.fixtures(arch):
        result = reference.run_kernel(gpu.request(fixture), arch)
        assert not hardware.emulated_problems(fixture, result), (fixture.name, result)


@pytest.mark.parametrize('arch,immediate', [('SM89',None), ('SM90',None), ('SM90',0)])
def test_lepc_return_address_crosses_low_word_boundary(arch, immediate):
    fixture = lepc.fixture(arch, 64, immediate, returns=True)
    base = 0xfffffff0 - fixture.visited[-1]
    image = cubin.kernel_image(lepc.emulator_image(fixture.image, base), fixture.kernel)
    request = gpu.request(fixture)
    request['kernel'].update(address=base, code=image['code'].hex())
    result = reference.run_kernel(request, arch)
    assert not hardware.emulated_problems(fixture, result), result


@pytest.mark.parametrize('operand,expected', [('0x2000',0x2000), ('-0x20.REL',0xff0)])
def test_lepc_immediate_assembly_uses_target_or_explicit_displacement(operand, expected):
    from sass.assemble import assemble_raw
    from sass.semantics import evaluate, lifter
    code = assemble_raw('SM90', f'LEPC R8, {operand};', base=0x1000)
    state = evaluate.execute(lifter.lift('SM90', code, 0x1000), evaluate.State())
    assert state.read('R', 8, 2) == expected


@pytest.mark.parametrize('arch', ['SM89','SM90'])
def test_lepc_return_wrapper_preserves_exit_metadata(arch):
    fixture = lepc.fixture(arch, 64, returns=True)
    body = cubin.sections(fixture.image)['.nv.info.lepc_anchor']
    code = cubin.kernel_image(fixture.image, fixture.kernel)['code']
    exits = [i * 16 for i,w in enumerate(cubin.words(code)) if pydecode.decode(arch,w).klass.mnemonic == 'EXIT']
    recorded = [offset for attribute,payload in cubin.info_records(body) if attribute == 0x1c
                for offset, in struct.iter_unpack('<I',payload)]
    assert recorded == exits


def test_lepc_evidence_distinguishes_logical_code_addresses():
    case = autocases.generate('SM89', 'lepc_', {})[0]
    moved = case._replace(request=case.request | {'address':case.request['address'] + 16})
    original, relocated = [device_evidence.probed(device_cases.Scenario('control', c, 'code_address'))[0]
                           for c in (case, moved)]
    assert original != relocated
