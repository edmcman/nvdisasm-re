import json
import pytest
from sass.assemble import assemble_cubin
from sass.decode import cubin
from sass.emulate import discover_cli, discovery, discovery_native
from tests.test_discovery import SOURCE, program, structured_image

pytestmark = pytest.mark.native


def comparable(case):
    record = case.json()
    record['stats'] = {k: v for k, v in case.stats.items()
                       if k not in ('provenance', 'engine', 'address_inputs', 'control_inputs', 'stored_inputs',
                                    'inferred_widths', 'argument_roles')}
    return record


@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('pattern', ['small', 'random', 'boundary'])
@pytest.mark.parametrize('seed', [0, -17, 10**100])
def test_lazy_inputs(native, pattern, seed):
    image = cubin.kernel_image(assemble_cubin(program('''MOV R5, 0x7f;
STG.E.U8 [R2.64], R5;
LDG.E.U16 R6, [R2.64];
LDG.E.64 R4, [R2.64];
LDG.E.128 R4, [R2.64];
STG.E [R8.64], R5;''')), 'k')
    options = dict(grid=100, block=2, seed=seed, pattern=pattern, native=native)
    full = discovery.generate(image, **dict(options, native=False), provenance=True)
    lazy = discovery.generate(image, **options)
    assert comparable(full) == comparable(lazy)
    assert lazy.stats['provenance'] is False
    assert lazy.stats['engine'] == ('native' if native else 'reference')
    assert 'address_inputs' not in lazy.stats
    discovery.replay(image, lazy)


@pytest.mark.parametrize('native', [False, True])
def test_repair_attempt_budget(native):
    image = structured_image()
    full = discovery.generate(image, grid=1, block=2, provenance=True, native=False)
    lazy = discovery.generate(image, grid=1, block=2, max_attempts=full.stats['attempts'], native=native)
    assert comparable(lazy) == comparable(full)
    assert lazy.stats['provenance'] is True
    discovery.replay(image, lazy)
    with pytest.raises(RuntimeError) as expected:
        discovery.generate(image, grid=1, block=2, max_attempts=1, provenance=True)
    with pytest.raises(RuntimeError) as actual:
        discovery.generate(image, grid=1, block=2, max_attempts=1, native=native)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize('body,shared', [
    ('LDG.E R5, [R2.64]; STG.E [R8.64], R5;', ''),
    ('''LDG.E R5, [R2.64];
IADD3 R5, R5, 1, RZ;
STG.E [R2.64], R5;
SHFL.IDX PT, R6, R5, 0x1, 0x1f;
STS [RZ], R6;
BAR.SYNC 0;
LDS R7, [RZ];
STG.E [R8.64], R7;''', '.shared 4'),
    ('''MOV R5, 3;
again: IADD3 R5, R5, -1, RZ;
ISETP.NE.U32.AND P0, PT, R5, 0, PT;
@P0 BRA again;
STG.E [R8.64], R5;''', ''),
])
def test_native_schedule(body, shared):
    image = cubin.kernel_image(assemble_cubin(program(body, shared=shared)), 'k')
    options = dict(grid=100, block=2, max_blocks=3)
    full = discovery.generate(image, **dict(options, native=False), provenance=True)
    native = discovery.generate(image, **options)
    assert native.stats['engine'] == 'native'
    assert comparable(native) == comparable(full)
    discovery.replay(image, native)
    discovery.replay(image, native, native=True)
    with pytest.raises(RuntimeError, match='instruction limit'):
        discovery.replay(image, native, native=True, max_steps=2)
    if native.memory:
        with pytest.raises(RuntimeError, match='missing initial byte'):
            discovery.replay(image, dict(native.json(), memory=[]), native=True)


def test_native_fallback(monkeypatch):
    def unsupported(*args): raise ValueError('unsupported native form')
    monkeypatch.setattr(discovery_native, 'execute', unsupported)
    image = cubin.kernel_image(assemble_cubin(SOURCE.read_text()), 'times3')
    full = discovery.generate(image, grid=1, block=2, provenance=True, native=False)
    assert comparable(discovery.generate(image, grid=1, block=2)) == comparable(full)


def test_provenance_cli(capsys):
    args = [str(SOURCE), '--kernel', 'times3', '--grid', '1', '--block', '2']
    for options in ([], ['--provenance'], ['--verbose'], ['--approximate']):
        discover_cli.main(args + options)
        case = json.loads(capsys.readouterr().out)
        assert case['stats']['provenance'] == bool(options)


@pytest.mark.parametrize('body,extra,shared,pattern', [
    ('LDG.E R5, [R2.64]; STG.E [R8.64], R5;', '', '', 'small'),
    ('LDG.E R5, [R2.64]; IMAD.WIDE.U32 R6, R5, R11, c[0][$output]; LDG.E R10, [R6.64]; STG.E [R8.64], R10;', '', '', 'random'),
    ('MOV R4, c[0][$offset]; MOV R5, c[0][$offset+4]; IADD3 R2, P0, R2, R4, RZ; IADD3.X R3, R3, R5, RZ, P0, !PT; LDG.E R6, [R2.64]; STG.E [R8.64], R6;', '.param offset, 8, 8', '', 'small'),
    ('LDG.E R5, [R2.64]; IMAD R6, R0, 4, RZ; STS [R6], R5; BAR.SYNC 0; LDS R6, [RZ]; LDS R7, [RZ+0x4]; IADD3 R5, R6, R7, RZ; STG.E [R8.64], R5;', '', '.shared 8', 'small'),
])
def test_native_provenance(body, extra, shared, pattern):
    image = cubin.kernel_image(assemble_cubin(program(body, extra, shared)), 'k')
    options = dict(grid=10, block=2, pattern=pattern, provenance=True)
    expected = discovery.generate(image, **options, native=False)
    actual = discovery.generate(image, **options)
    assert actual.stats['engine'] == 'native'
    a, b = actual.json(), expected.json()
    del a['stats']['engine'], b['stats']['engine']
    assert a == b
    discovery.replay(image, actual)


@pytest.fixture
def dependency_reports(monkeypatch):
    reports = []
    decode = discovery_native.dependencies

    def capture(data, trace, base):
        reports.append(json.loads(data))
        decode(data, trace, base)

    monkeypatch.setattr(discovery_native, 'dependencies', capture)
    return reports


def test_budget_report_excludes_unrelated_loads(dependency_reports):
    image = cubin.kernel_image(assemble_cubin(program('LDG.E R5, [R2.64]; STG.E [R8.64], R5;')), 'k')
    with pytest.raises(RuntimeError, match="budget dependencies .*arg1"):
        discovery.generate(image, grid=1, block=32, max_memory=128, max_attempts=1)
    report, = dependency_reports
    assert 'nodes' not in report and 'loads' not in report
    assert report['repairs'] == []


def test_control_load_only_exported_for_repair(dependency_reports):
    image = cubin.kernel_image(assemble_cubin(program('''LDG.E R5, [R2.64];
ISETP.NE.U32.AND P0, PT, R5, 0, PT;
again: @P0 BRA again;
STG.E [R8.64], R5;''')), 'k')
    options = dict(grid=1, block=1, max_steps=20, pattern='random', provenance=True)
    expected = discovery.generate(image, **options, native=False)
    actual = discovery.generate(image, **options)
    assert actual.stats['engine'] == 'native'
    assert comparable(actual) == comparable(expected)
    failed, succeeded = dependency_reports
    assert len(failed['repairs']) == 1
    assert succeeded['repairs'] == []


def test_native_structured_provenance():
    image = structured_image()
    expected = discovery.generate(image, grid=10, block=2, provenance=True, native=False)
    actual = discovery.generate(image, grid=10, block=2, provenance=True)
    assert actual.stats['engine'] == 'native'
    a, b = actual.json(), expected.json()
    del a['stats']['engine'], b['stats']['engine']
    assert a == b


@pytest.mark.parametrize('block', [2, 32, 64])
@pytest.mark.parametrize('provenance', [False, True])
def test_fusion_schedule_and_limits(block, provenance):
    body = '''MOV R5, c[0][$n];
again:
IADD3 R6, R0, 1, RZ;
IADD3 R6, R6, 2, RZ;
IADD3 R6, R6, 3, RZ;
IADD3 R5, R5, -1, RZ;
ISETP.NE.U32.AND P0, PT, R5, 0, PT;
@P0 BRA again;
STG.E [R8.64], R6;'''
    image = cubin.kernel_image(assemble_cubin(program(body, '.param n, 4, 4')), 'k')
    options = dict(grid=10, block=block, max_blocks=2, provenance=provenance)
    expected = discovery.generate(image, **options, fusion=False)
    actual = discovery.generate(image, **options, fusion=True)
    assert actual == expected
    discovery.replay(image, actual)
    for limit in (1, 7, 9, expected.stats['steps']//expected.stats['threads']-1):
        errors = []
        for fusion in (False, True):
            with pytest.raises(RuntimeError) as error:
                discovery.replay(image, actual, native=True, fusion=fusion, max_steps=limit)
            errors.append(str(error.value))
        assert errors[0] == errors[1]


def test_interned_dependencies():
    from sass.emulate import discovery_dependencies, discovery_trace
    pool = discovery_dependencies.Pool()
    ids = [pool.source(discovery_trace.Source('mem', i, i, i+1)) for i in range(2000)]
    root = pool.union(*ids)
    assert pool.union(root, root, 0) == root
    assert pool.resolve(root) == {discovery_trace.Source('mem', i, i, i+1) for i in range(2000)}


def test_fusion_preserves_multiwarp_memory_order():
    body = '''MOV R2, c[0][$input];
MOV R3, c[0][$input+4];
ISETP.LT.U32.AND P0, PT, R0, 32, PT;
@P0 BRA writer;
MOV R5, RZ;
IADD3 R5, R5, 1, RZ;
IADD3 R5, R5, 1, RZ;
LDG.E R5, [R2.64];
STG.E [R8.64], R5;
EXIT;
writer:
''' + '\n'.join('IADD3 R5, R0, 1, RZ;' for _ in range(16)) + '''
MOV R5, 99;
STG.E [R2.64], R5;'''
    image = cubin.kernel_image(assemble_cubin(program(body)), 'k')
    expected = discovery.generate(image, grid=1, block=64, fusion=False)
    assert expected.memory
    assert discovery.generate(image, grid=1, block=64, fusion=True) == expected
    discovery.replay(image, expected)


def test_large_sampled_native_launch():
    image = cubin.kernel_image(assemble_cubin(SOURCE.read_text()), 'times3')
    options = dict(grid=(65536, 2, 2), block=(8, 4, 1), pattern='random', arguments={0: (1<<32)+1})
    expected = discovery.generate(image, **options, native=False)
    actual = discovery.generate(image, **options)
    assert comparable(expected) == comparable(actual)
    assert len(actual.block_ids) == 8
    discovery.replay(image, actual)


def test_native_replay_falls_back_for_unsupported_allocations():
    image = cubin.kernel_image(assemble_cubin(SOURCE.read_text()), 'times3')
    case = discovery.generate(image, grid=1, block=2, arguments={0: (1<<64)-16})
    assert case.stats['engine'] == 'reference'
    discovery.replay(image, case, native=True)
