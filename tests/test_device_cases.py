"""GPU probe construction, accounting and evidence validity without requiring a GPU."""
import dataclasses
import json
import pickle
import subprocess
from types import SimpleNamespace
import pytest
from sass.decode import cubin, pydecode
from tests.harness import device_cases, device_evidence, sharded
from tests.harness.case import Cases, cbank, ram, source


def scenario(value=19, expected=None, **kwargs):
    c = Cases('SM89')
    c.add('mov__RI', dict(Rd=8, Sb=value, PixMaskU04=15), {}, dict(R8=value if expected is None else expected), **kwargs)
    case = c.complete()[0]
    return device_cases.Scenario('unit', case, *device_cases.classify(case))


def reciprocal_scenarios(arch, precision, op, destination=8):
    from sass.decode import ir
    from tests.harness import autocases
    from tests.harness.autocase_half_requests import Inputs
    cls = 'mufu_fp16__RR' if precision == 'F16' else 'mufu__RRR_RR'
    k = next(k for k in ir.load(arch).classes if k.name == cls)
    fields = dict(mufuop=op)
    if precision == 'F16': fields.update({source(k, 'width', 'fmt'): 'F16'}, extract='H1')
    form = autocases.encoded_form(arch, k, fields)
    cases = autocases.generate(arch, cls, form, discovery=True,
                              input_profile=Inputs(values=tuple(range(0, 65536, 509)), destination=destination))
    return [device_cases.Scenario('probe', c, 'scalar', arch=arch) for c in cases]


@pytest.mark.parametrize('arch', ['SM89', 'SM90'])
def test_parallel_discovery_preserves_target_and_padding(arch):
    scenarios = reciprocal_scenarios(arch, 'F16', 'RSQ', 2)
    probe, = device_cases.kernels(scenarios, raw=True)
    assert probe.grid == 2 and probe.threads == 128
    assert len(probe.observations) == len(scenarios) == 129
    offset, target = probe.code.targets[0]
    image = device_cases.image([probe])
    actual = int.from_bytes(cubin.kernel_image(image, 'probe_0')['code'][offset:offset + 16], 'little')
    assert actual & device_cases.ENCODING == int.from_bytes(bytes.fromhex(target), 'little') & device_cases.ENCODING
    assert len(device_cases.kernels(scenarios)) == 3
    guarded = scenarios[0].case._replace(request=dict(scenarios[0].case.request, registers={'P0': 0}))
    assert device_cases.parallel_word(device_cases.Scenario('probe', guarded, 'scalar')) is None


@pytest.mark.gpu
def test_parallel_discovery_matches_serial_gpu(request):
    from tests.harness import gpu
    arch = gpu.target(request.config)
    if arch is None: pytest.skip(request.config._gpu_unavailable)
    driver = gpu.Driver(arch)
    try:
        for precision, ops in [('F32', ('RCP', 'RSQ')), ('64H', ('RCP64H', 'RSQ64H')), ('F16', ('RCP', 'RSQ'))]:
            for op in ops:
                for destination in (2, 8):
                    scenarios = reciprocal_scenarios(arch, precision, op, destination)
                    parallel = device_cases.execute(driver, device_cases.kernels(scenarios, raw=True))
                    serial = device_cases.execute(driver, [device_cases.scalar_probe(scenarios[i:i + 64], f'serial_{i}', raw=True)
                                                           for i in range(0, len(scenarios), 64)])
                    assert parallel == serial, (precision, op, destination)
    finally: driver.close()


def test_target_encoding_and_scratch_preserve_aliases():
    c = Cases('SM89')
    c.add('imad_wide__RRR_RRR', dict(Rd=2, Ra=2, Rb=4, Rc=6, fmt='U32'), dict(R2=3, R4=4, R6=5), dict(R2=17, R3=0))
    s = device_cases.Scenario('unit', c.complete()[0], 'scalar')
    p = device_cases.scalar_probe([s], 'probe')
    image = device_cases.image([p]); kernel = cubin.kernel_image(image, 'probe')
    offset, target = p.code.targets[0]
    actual = int.from_bytes(kernel['code'][offset:offset + 16], 'little')
    assert actual & device_cases.ENCODING == int.from_bytes(bytes.fromhex(target), 'little') & device_cases.ENCODING
    assert not {f'R{i}' for i in range(device_cases.scratch(c[0]), device_cases.scratch(c[0]) + 8)} & device_cases.resources(target)
    assert device_cases.resources(target) >= {'R2', 'R3', 'R4', 'R6', 'R7'}


@pytest.mark.parametrize("cls", ["ld__sImmOffset", "ld_uniform__Ra32"])
def test_memory_binding_preserves_single_register_addresses(cls):
    from tests.harness import device_setup
    c = Cases("SM89")
    fields = dict(Rd=8, Ra=2, e="noe", sz="32", Ra_offset=0)
    registers = dict(R2=0x100, R3=0xdeadbeef)
    if "uniform" in cls:
        fields["Ra_URb"] = 4
        registers.update(UR4=0x40, UR5=0xabcdef01)
    address = 0x140 if "uniform" in cls else 0x100
    c.add(cls, fields, registers, dict(R8=19, R3=0xdeadbeef),
          memory=[ram(address, 19)], hardware=dict(adapter="memory"))
    case = c.complete()[0]
    assert device_setup.memory_binding(case)[:2] == ("ram", address)
    assert device_cases.classify(case) == ("memory", "")
    probe = device_cases.scalar_probe([device_cases.Scenario("unit", case, "memory")], "probe")
    target, _ = probe.code.targets[0]
    before = [pydecode.decode("SM89", w.to_bytes(16, "little")) for w in probe.code.words[:target // 16]]
    writes = [d for d in before if d.env.get("Rd") == 3]
    assert len(writes) == 1 and writes[0].klass.name == "mov__RI"
    if "uniform" in cls:
        assert not any(d.klass.name == "r2ur__noOR" and d.env["URd"] == 5 for d in before)
    device_cases.image([probe])


@pytest.mark.parametrize("operation", ["PF1", "DML2"])
def test_memory_probe_relocates_wrapped_address(operation):
    c = Cases("SM89")
    address = 0xffffffff80000180
    c.add("cctl__sImmOffset", dict(cop=operation, cache="D", e="E", Ra=2, Ra_offset=-0x80000000),
          dict(R2=0x180, R3=0), dict(__memory="13" * 128),
          memory=[dict(space="ram", address=address, hex="13" * 128)],
          observe_memory=[dict(space="ram", address=address, size=128)],
          hardware=dict(adapter="memory"))
    case = c.complete()[0]
    probe = device_cases.scalar_probe([device_cases.Scenario("unit", case, "memory")], "probe")
    assert len(probe.arena) < 1024
    device_cases.image([probe])


@pytest.mark.parametrize("arch", ["SM89", "SM90"])
@pytest.mark.parametrize("offset", [-0x80000000, -128, -1, 0, 128, 0x7fffffff, 0xffffffff])
def test_pointer_relocation_keeps_signed_offset(arch, offset):
    from sass.assemble import elf
    from sass.semantics import evaluate, lifter
    from sass.semantics.runtime import Runtime
    from tests.harness import device_setup
    code, state = device_cases.Code(arch), evaluate.State()
    pointer = 0x0000123400000040
    state.store("cbank", elf.PROFILES[arch].parameter_base + 72, 64, pointer)
    device_setup.add_pointer(code, 2, 4, offset)
    for value in code.words:
        state = evaluate.execute(lifter.lift(arch, value.to_bytes(16, "little")), state, runtime=Runtime(arch[2:]))
    assert state.read("R", 2, 2) == (pointer + offset) % (1 << 64)


def test_async_uniform_source_binding():
    from sass.decode import ir
    from tests.harness import autocases, device_setup
    k = next(k for k in ir.load("SM89").classes if k.name == "ldgsts__RR32U")
    form = autocases.encoded_form("SM89", k, dict(sz="32"))
    case = autocases.generate("SM89", k.name, form, sample=100)[0]
    case = case._replace(request=dict(case.request, registers=dict(case.request["registers"], UR6=0x40)))
    assert device_setup.memory_binding(case) == ("ram", 0x140, 4, "Ra_URc")
    probe = device_cases.scalar_probe([device_cases.Scenario("unit", case, "async")], "probe")
    target, _ = probe.code.targets[0]
    before = [pydecode.decode("SM89", w.to_bytes(16, "little")) for w in probe.code.words[:target // 16]]
    assert {d.env["URd"] for d in before if d.klass.name == "r2ur__noOR"} >= {6, 7}
    device_cases.image([probe])


def test_global_uniform_only_base_is_relocatable():
    from sass.decode import ir
    from tests.harness import autocases, device_setup

    arch = 'SM89'
    klass = next(k for k in ir.load(arch).classes if k.name == 'ldg_uniform__RaRZ')
    form = autocases.encoded_form(arch, klass, dict(e='E', sz='32', sem='STRONG', sco='SYS'))
    case = autocases.generate(arch, klass.name, form)[0]
    assert device_setup.memory_binding(case, arch)[2:] == (255, 'Ra_URb')
    assert device_cases.classify(case, arch=arch) == ('memory', '')


@pytest.mark.parametrize("matching", [True, False])
def test_low_arena_requires_matching_device_address_and_releases_mapping(monkeypatch, matching):
    from tests.harness import gpu
    calls = []
    class Function:
        def __init__(self, fn): self.fn = fn
        def __call__(self, *args): return self.fn(*args)
    libc = SimpleNamespace(mmap=Function(lambda *args: 0x40000000),
                           munmap=lambda *args: calls.append("munmap"))
    monkeypatch.setattr(gpu.C, "CDLL", lambda *args, **kwargs: libc)
    monkeypatch.setattr(gpu.C, "memmove", lambda *args: calls.append("copy"))
    monkeypatch.setattr(gpu.sys, "platform", "linux")  # the mocked libc stands in for MAP_32BIT
    driver = object.__new__(gpu.Driver)
    def call(name, *args):
        calls.append(name)
        if name == "cuMemHostGetDevicePointer_v2":
            args[0]._obj.value = 0x40000000 if matching else 0x100000000
    driver.call = call
    if matching:
        with driver.arena(b"abcd", low=True) as pointer:
            assert pointer.value == 0x40000000
    else:
        with pytest.raises(RuntimeError, match="no matching 32-bit device address"):
            with driver.arena(b"abcd", low=True):
                pytest.fail("a high device alias was truncated")
    assert calls[-2:] == ["cuMemHostUnregister", "munmap"]
    assert ("copy" in calls) == matching


def test_constant_and_uniform_predicate_outputs():
    c = Cases('SM89')
    c.add('mov__RC', dict(Rd=8, Sb_bank=2, Sb_addr=16, PixMaskU04=15), {}, dict(R8=19), memory=[cbank(2, 16, 19)])
    c.add('up2ur__Imm', dict(URd=4, UPR='UPR', URa=4, Sb=0x7f, insert='B0'), dict(UR4=1, UP0=1), dict(UR4=1, UP0=1))
    for case in c.complete():
        p = device_cases.scalar_probe([device_cases.Scenario('unit', case, 'scalar')], 'probe')
        kernel = cubin.kernel_image(device_cases.image([p]), 'probe')
        if case is c[0]: assert kernel['constants'][2][16:20] == b'\x13\0\0\0'
        assert p.output_size == 4 * len(p.observations[0][1])


def test_unknown_state_is_an_error_and_backend_checks_are_explicit():
    s = scenario()
    with pytest.raises(ValueError, match='unclassified request'):
        device_cases.classify(s.case._replace(request=dict(s.case.request, surprise=True)))
    with pytest.raises(ValueError, match='context requires'):
        device_cases.classify(s.case._replace(request=dict(s.case.request, context={'future': True})))
    with pytest.raises(ValueError, match='unclassified expectations'):
        device_cases.classify(s.case._replace(expected={'__future': True}))
    assert device_cases.classify(s.case._replace(expected={'error': 'runtime context missing'}))[0] == 'emulator'
    assert device_cases.classify(s.case._replace(hardware={'skip': 'deliberately synthetic'})) == ('emulator', 'deliberately synthetic')


def test_probe_key_is_what_runs_not_how_it_is_judged(monkeypatch):
    """An observation is tied to the probe alone: not to its expectation, companions, families or harness sources."""
    first, changed, other = scenario(), scenario(expected=20), scenario(value=20)
    assert first.id == changed.id != other.id
    key = lambda s: device_evidence.probed(s)[0]
    assert key(first) == key(scenario()) == key(changed) == key(device_cases.Scenario('elsewhere', first.case, 'scalar'))
    assert len({key(first), key(other), key(dataclasses.replace(first, arch='SM90'))}) == 3
    assert device_evidence.probed(first)[1] == ['R8']
    both = [device_evidence.summary(s) for s in ([first], [other])]
    assert device_evidence.merge(*both) == device_evidence.summary([other, first]) == device_evidence.merge(*both[::-1])
    before, capture = key(first), device_cases.capture
    monkeypatch.setattr(device_cases, 'capture', lambda code, *a, **k: (code.emit('nop_'), capture(code, *a, **k))[1])
    assert key(first) != before


def test_cx_backing_and_bounds_survive_relocation():
    from tests.harness.case import cx_header
    c = Cases('SM89')
    c.add('bmsk__RCxR_RCxR', dict(Rd=8, Ra=2, URb=4, Sb_offset=16, cw='C'),
          dict(R2=1, **cx_header('SM89', 4, 0x1000, units=1)), dict(R8=0), memory=[ram(0x1010, 5)])
    case = c.complete()[0]; assert device_cases.classify(case) == ('cx', '')
    p = device_cases.kernels([device_cases.Scenario('unit', case, 'cx')])[0]
    assert int.from_bytes(p.arena[16:20], 'little') == 5
    offset, _ = p.code.targets[0]
    target = pydecode.decode('SM89', p.code.words[offset // 16].to_bytes(16, 'little'))
    assert target.env['Sb_offset'] == 16


def test_sweep_policy_and_all_cases_classified():
    """Classifies minimal shared cases shard by shard, retaining manual regressions."""
    from tests.cases import FAMILIES
    sampled = device_evidence.summaries(FAMILIES, 0, arch='SM89')
    manual = [device_evidence.summaries(FAMILIES, e, sharded.manual) for e in (0, 100)]
    assert all(manual[0][f]['ids'] == sampled[f]['ids'] <= manual[1][f]['ids'] for f in FAMILIES)
    assert sum(m['cases'] for m in manual[1].values()) > sum(m['cases'] for m in manual[0].values())
    assert set().union(*(s['kinds'] for s in sampled.values())) >= {'scalar', 'cx', 'memory', 'warp', 'branch', 'qspc', 'emulator'}
    assert not any(s['reasons'][''] for s in sampled.values())


def test_variable_latency_alu_uses_scoreboard():
    from tests.harness.case import word
    for cls in ('dsetp__RRR_RR', 'fchk__RRR_RR', 'brev__RCR_RCR'):
        scheduled = device_cases.scheduled(word('SM89', cls))
        assert scheduled >> 110 & 7 == 0
        assert scheduled >> 116 & 63 == 63


def test_fault_bisection_preserves_healthy_results(monkeypatch):
    good, bad = scenario(19), scenario(20)
    calls = []
    def run(argv, input, **kwargs):
        probes = pickle.loads(input); ss = [s for p in probes for s in p.scenarios]
        calls.append(len(ss))
        result = dict(error='device fault') if any(s.id == bad.id for s in ss) else dict(results={s.id: [] for s in ss}, device='SM89', kernels=['hash'])
        return SimpleNamespace(returncode=0, stdout=pickle.dumps(result), stderr=b'')
    monkeypatch.setattr(subprocess, 'run', run)
    result = device_cases.isolated(device_cases.kernels([good, bad]))
    assert result['results'] == {good.id: [], bad.id: ['device fault']}
    assert calls == [2, 1, 1]


def test_worker_timeout_is_a_failure(monkeypatch):
    def run(*args, **kwargs): raise subprocess.TimeoutExpired('worker', 1)
    monkeypatch.setattr(subprocess, 'run', run)
    s = scenario()
    assert device_cases.isolated(device_cases.kernels([s]), timeout=1)['results'][s.id] == ['GPU worker exceeded 1s']


def test_nan_results_compare_bitwise():
    c = Cases('SM89')
    c.add('f2fp_merge_c__RRR', dict(Rd=8, Rb=2, Rc=4, dstfmt='F16', srcfmt='F32', merge='MERGE_C'),
          dict(R2=0x7fc00000, R4=0xbeef), dict(R8=0xbeef7fff))
    assert device_cases.compare(c.complete()[0], ['R8'], [0xbeef7fff]) == []
    assert device_cases.compare(c[0], ['R8'], [0xbeef7e00])
    assert device_cases.compare(c[0], ['R8'], [0xdead7fff])


def test_raw_probe_has_no_expected_values_and_cannot_enter_regression_suite(monkeypatch):
    from tests import cases
    c = Cases('SM89')
    probe = c.probe('mov__RI', dict(Rd=8, Sb=19, PixMaskU04=15), {}, observe=['R8'])
    assert probe.expected == {}
    assert probe.request['observe'] == ['R8']
    with pytest.raises(ValueError, match='needs registers or memory'):
        c.probe('mov__RI', {}, {})
    monkeypatch.setattr(cases, 'module', lambda family: SimpleNamespace(emulator_cases=lambda collection: collection.extend(c)))
    with pytest.raises(ValueError, match='draft probes need reference'):
        cases.emulator_cases('SM89', 'exact', ('draft',))


def test_raw_memory_capture_reassembles_multiple_regions():
    s = scenario()
    case = s.case._replace(request=dict(s.case.request, observe_memory=[dict(space='ram', address=0x100, size=8), dict(space='shared', address=0x20, size=1)]))
    result = device_cases.observation(case, ['R8', '__memory:0:0:4', '__memory:0:4:4', '__memory:1:0:1'], [19, 0x12345678, 0x90abcdef, 0x55])
    assert result == dict(registers={'R8':19}, memory=[dict(space='ram', address=0x100, size=8, hex='78563412efcdab90'), dict(space='shared', address=0x20, size=1, hex='55')])


def test_memory_capture_preserves_initialized_bytes():
    from tests.harness import device_setup
    c = Cases('SM89')
    c.add('ldg__sImmOffset', dict(Rd=8, Ra=4, e='E'), dict(R4=0x100), dict(R8=19),
          memory=[ram(0x100, 19)], observe_memory=[dict(space='ram', address=0x100, size=8)],
          hardware=dict(adapter='memory'))
    c.complete()
    arena = bytearray()
    code = device_cases.Code()
    _, _, base, start = device_setup.memory(code, c[0], 16, arena)
    offset = start + 0x100 - base
    assert arena[offset:offset + 8] == b'\x13\0\0\0\0\0\0\0'


def test_observations_are_judged_by_current_expectations(tmp_path, monkeypatch):
    monkeypatch.setattr(device_evidence, 'OBSERVATIONS', tmp_path)
    a, b, new = scenario(), scenario(value=20), scenario(value=21)
    ka, kb = (device_evidence.probed(s)[0] for s in (a, b))
    ran = lambda *pairs: {s.id: dict(names=['R8'], values=[v]) for s, v in pairs}
    device_evidence.record([a, b], ran((a, 19), (b, 20)), 'SM89 test')
    assert device_evidence.stored('SM89') == {ka: [('SM89 test', 'observed', (19,))], kb: [('SM89 test', 'observed', (20,))]}
    word = lambda s: s.case.request['word']
    found = lambda *ss: lambda families, sample, arch: {'unit': device_evidence.summary(ss)}
    # An unobserved scenario leaves the other words verified; a word with one is not.
    monkeypatch.setattr(device_evidence, 'summaries', found(a, b, new))
    assert device_evidence.verified_words() == sorted([('unit', word(a)), ('unit', word(b))])
    assert device_evidence.verdicts() == {'unit': {'pass': 2, 'unobserved': 1}}
    # A changed expectation re-judges the same observation without a GPU.
    wrong = scenario(value=20, expected=0)
    monkeypatch.setattr(device_evidence, 'summaries', found(a, b, wrong))
    assert device_evidence.verified_words() == [('unit', word(a))]
    assert device_evidence.verdicts() == {'unit': {'fail': 1, 'pass': 2}}
    assert device_evidence.summary([wrong])['failures'] == [(wrong.id, wrong.case.request, ['SM89 test: R8: GPU 0x14, reference 0x0'])]
    # Errors, missing results and runs without a device keep what was recorded; a new run replaces its device's observation.
    before = device_evidence.stored('SM89')
    device_evidence.record([a, b], {b.id: ['device fault']}, 'SM89 test')
    device_evidence.record([a], ran((a, 7)), None)
    assert device_evidence.stored('SM89') == before
    device_evidence.record([a], ran((a, 7)), 'other')
    assert device_evidence.judge(a, ['R8'], device_evidence.stored('SM89')[ka])[0] == 'fail'
    # An unknown capture is neither evidence nor a disagreement; a known agreeing observation still is.
    assert device_evidence.judge(a, ['R8'], [('x', 'inferred', (None,))]) == ('unknown', [])
    assert device_evidence.judge(a, ['R8'], [('x', 'inferred', (None,)), ('y', 'observed', (19,))]) == ('pass', [])
    device_evidence.path('SM89').write_text(json.dumps(dict(version=0, devices=[])) + '\n')
    device_evidence.load.cache_clear()
    with pytest.raises(ValueError, match='version 0'): device_evidence.stored('SM89')


@pytest.mark.parametrize("arch", ["SM89", "SM90"])
@pytest.mark.parametrize("bits,original", [(32, 0x100), (32, 0xfffffff0), (64, 0x12345678fffffff0)])
def test_uniform_pointer_relocation_preserves_carries(arch, bits, original):
    from sass.assemble import elf
    from sass.semantics import evaluate, lifter
    from sass.semantics.runtime import Runtime
    from tests.harness import device_setup, lifted
    from tests.refs import memory
    c = Cases(arch)
    address = memory.uniform_address(original, bits, 0x100000040, -16)
    c.add(f"ldg_uniform__Ra{bits}", dict(Rd=8, Ra=2, Ra_URb=4, Ra_offset=-16, sz="32", e="E"),
          dict(R2=original & 0xffffffff, R3=original >> 32 if bits == 64 else 0xdeadbeef, UR4=0x40, UR5=1),
          dict(R8=19), memory=[ram(address, 19)], hardware=dict(adapter="memory"))
    case = c.complete()[0]
    code = device_cases.Code(arch)
    _, _, base, start = device_setup.memory(code, case, 16, bytearray())
    state = lifted.state(arch, case.request)
    pointer = 0x123400000040
    state.store("cbank", elf.PROFILES[arch].parameter_base + 72, 64, pointer)
    for word in code.words:
        state = evaluate.execute(lifter.lift(arch, word.to_bytes(16, "little")), state, runtime=Runtime(arch[2:]))
    assert state.read("R", 2, 1) == original & 0xffffffff
    assert state.read("R", 3, 1) == (original >> 32 if bits == 64 else 0xdeadbeef)
    assert (original + state.read("UR", 4, 2) - 16) % (1 << 64) == pointer + start + address - base


def test_batches_bound_instructions(monkeypatch):
    monkeypatch.setattr(device_cases, 'BATCH_WORDS', 10)
    probe = lambda size, constants=(): device_cases.Probe('p', [], SimpleNamespace(words=[0] * size), constants, [], 0)
    probes = [probe(n) for n in (4, 6, 1, 25, 3)] + [probe(2, ((3 << 32, '00'),))]
    assert [[len(p.code.words) for p in b] for b in device_cases.batches(probes)] == [[4, 6], [1], [25], [3], [2]]
