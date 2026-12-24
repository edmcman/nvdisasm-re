import pytest
from sass import launch
from sass.assemble import assemble_cubin
from sass.decode import cubin
from sass.emulate import kernel, reference


def request(arch, scope='launch', order='round_robin'):
    image = cubin.kernel_image(assemble_cubin(f'''.target {arch}
.kernel publish
.registers 8, 0
S2R R0, SR_CTAID.X;
ISETP.EQ.U32.AND P0, PT, R0, RZ, PT;
MOV R2, 0x200000;
MOV R3, 7;
@!P0 STG [R2], R3;
@P0 LDG R4, [R2];
EXIT;
.endkernel
'''), 'publish')
    return launch.kernel_request(image, (), [], 2, 1, dict(address=0x200000, stride=0), scope=scope, schedule=order)


@pytest.mark.parametrize('arch', ['SM89', 'SM90'])
@pytest.mark.parametrize('order', ['round_robin', 'reverse'])
def test_launch_global(arch, order):
    r = request(arch, order=order)
    expected = reference.run_kernel(r, arch)
    assert expected.get('outputs') == ['07000000'] * 2, expected
    assert reference.run_kernel(r, arch) == expected
    assert kernel.compiled(*kernel.key(r, arch, 'exact')).run(r, workers=1) == expected
    assert kernel.compiled(*kernel.key(r, arch, 'exact')).run(r, workers=4) == expected


def test_isolated_blocks():
    r = request('SM89', scope='block')
    expected = reference.run_kernel(r, 'SM89')
    assert expected.get('outputs') == ['00000000', '07000000'], expected
    assert kernel.run_kernel(r, 'SM89') == expected


@pytest.mark.parametrize('options', [dict(cooperative=True), dict(scope='bad'), dict(schedule='bad')])
def test_invalid_scope(options):
    r = request('SM89')
    r['kernel'].update(options)
    assert 'error' in reference.run_kernel(r, 'SM89')
    assert kernel.run_kernel(r, 'SM89') == reference.run_kernel(r, 'SM89')


@pytest.mark.parametrize('order', ['round_robin', 'reverse'])
def test_polling_consumer(order):
    image = cubin.kernel_image(assemble_cubin('''.target SM89
.kernel communicate
.registers 8, 0
S2R R0, SR_CTAID.X;
ISETP.EQ.U32.AND P0, PT, R0, RZ, PT;
MOV R2, 0x200000;
MOV R3, 7;
@!P0 BRA producer;
poll:
LDG R4, [R2];
ISETP.EQ.U32.AND P1, PT, R4, RZ, PT;
@P1 BRA poll;
EXIT;
producer:
STG [R2], R3;
EXIT;
.endkernel
'''), 'communicate')
    r = launch.kernel_request(image, (), [], 2, 1, dict(address=0x200000, stride=0), schedule=order)
    expected = reference.run_kernel(r, 'SM89')
    assert expected.get('outputs') == ['07000000'] * 2, expected
    assert kernel.run_kernel(r, 'SM89') == expected
    r['kernel']['max_steps'] = 1
    assert 'instruction limit' in reference.run_kernel(r, 'SM89')['error']
    assert kernel.run_kernel(r, 'SM89') == reference.run_kernel(r, 'SM89')


def storage_request(space, block):
    image = cubin.kernel_image(assemble_cubin(f'''.target SM89
.kernel isolation
.registers 8, 0
S2R R0, SR_{'CTAID' if block == 1 else 'TID'}.X;
ISETP.EQ.U32.AND P0, PT, R0, RZ, PT;
MOV R2, 0x200000;
MOV R3, 7;
@!P0 ST{space} [RZ], R3;
LD{space} R4, [RZ];
@P0 STG [R2], R4;
@!P0 STG [R2+0x4], R4;
EXIT;
.endkernel
'''), 'isolation')
    return launch.kernel_request(image, (), [], 2, block, dict(address=0x200000))


@pytest.mark.parametrize('space,block,want', [('S', 1, ['00000000', '07000000']), ('S', 2, ['07000000'] * 2), ('L', 2, ['00000000', '07000000'])])
def test_storage_isolation(space, block, want):
    r = storage_request(space, block)
    expected = reference.run_kernel(r, 'SM89')
    assert expected.get('outputs') == want, expected
    assert kernel.run_kernel(r, 'SM89') == expected


@pytest.mark.ghidra
def test_ghidra_launch_storage(pytestconfig):
    from sass import ghidra_bridge
    from tests.harness import selection
    if 'SM89' not in selection.arches(pytestconfig): pytest.skip('SM89 not selected')
    modes = selection.modes(pytestconfig)
    selection.require_languages([('SM89', mode) for mode in modes])
    requests = [request('SM89', order=order) for order in ('round_robin', 'reverse', 'seeded')]
    requests += [storage_request(space, block) for space, block in (('S', 1), ('S', 2), ('L', 2))]
    requests += [strong_store_request('SM89', 0, order) for order in ('round_robin', 'reverse', 'seeded')]
    expected = [reference.run_kernel(r, 'SM89') for r in requests]
    results = ghidra_bridge.emulate_sharded({mode: ('SM89', mode, requests) for mode in modes}, workers=len(modes))
    assert all(found == expected for found in results.values())


def test_launch_fence():
    image = cubin.kernel_image(assemble_cubin('''.target SM89
.kernel ordering
.registers 4, 0
MEMBAR.SC.GPU;
EXIT;
.endkernel
'''), 'ordering')
    r = launch.kernel_request(image, (), [], 1, 1, dict(address=0x200000))
    expected = reference.run_kernel(r, 'SM89')
    assert 'error' not in expected
    assert kernel.run_kernel(r, 'SM89') == expected


def test_launch_workers_and_concurrent_reset():
    from concurrent.futures import ThreadPoolExecutor
    r = request('SM89')
    r['kernel'].update(threads=2048, trace=True, trace_threads=2)
    program = kernel.compiled(*kernel.key(r, 'SM89', 'exact'))
    expected = program.run(r, workers=1)
    assert expected['outputs'] == ['07000000'] * 2048
    assert program.run(r, workers=4) == expected
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(lambda _: program.run(r, workers=2), range(2))) == [expected] * 2
    small = request('SM89')
    small['kernel'].update(trace=True, trace_threads=2)
    assert kernel.run_kernel(small, 'SM89') == reference.run_kernel(small, 'SM89')


def test_block_barrier():
    image = cubin.kernel_image(assemble_cubin('''.target SM89
.kernel barrier
.registers 8, 0
S2R R0, SR_TID.X;
ISETP.EQ.U32.AND P0, PT, R0, RZ, PT;
MOV R2, 0x200000;
MOV R3, 7;
@!P0 STS [RZ], R3;
BAR.SYNC 0;
LDS R4, [RZ];
S2R R5, SR_CTAID.X;
IMAD R2, R5, 4, R2;
@P0 STG [R2], R4;
EXIT;
.endkernel
'''), 'barrier')
    r = launch.kernel_request(image, (), [], 128, 64, dict(address=0x200000, stride=0),
                              context=dict(synchronization=dict(bar=True)))
    for order in ('round_robin', 'reverse'):
        r['kernel']['schedule'] = order
        expected = reference.run_kernel(r, 'SM89')
        assert expected.get('outputs') == ['07000000'] * 128, expected
        assert kernel.run_kernel(r, 'SM89') == expected


def test_blocked_synchronization():
    image = cubin.kernel_image(assemble_cubin('''.target SM89
.kernel blocked
.registers 4, 0
S2R R0, SR_TID.X;
ISETP.EQ.U32.AND P0, PT, R0, RZ, PT;
@P0 BRA barrier;
WARPSYNC 0x3;
EXIT;
barrier:
BAR.SYNC 0;
EXIT;
.endkernel
'''), 'blocked')
    r = launch.kernel_request(image, (), [], 2, 2, dict(address=0x200000),
                              context=dict(synchronization=dict(bar=True, warpsync=True)))
    expected = reference.run_kernel(r, 'SM89')
    assert 'no thread can proceed' in expected['error'], expected
    assert kernel.run_kernel(r, 'SM89') == expected


def sm75_request(body):
    image = cubin.kernel_image(assemble_cubin(f'''.target SM75
.kernel transfer
.registers 12, 0
MOV R2, 0x200000;
MOV R3, RZ;
{body}
EXIT;
.endkernel
'''), 'transfer')
    memory = [dict(space='ram', address=0x200000, hex=bytes(range(1, 17)).hex())]
    return launch.kernel_request(image, (), memory, 1, 1, dict(address=0x200010, size=24))


def test_sm75_sys_transfer():
    r = sm75_request('''
LDG.E.128.CONSTANT.SYS R4, [R2];
LDG.E.CONSTANT.SYS R8, [R2+0x4];
LDG.E.SYS R9, [R2+0x8];
STG.E.64.SYS [R2+0x10], R4;
STG.E.64.SYS [R2+0x18], R6;
STG.E.SYS [R2+0x20], R8;
STG.E.SYS [R2+0x24], R9;
''')
    expected = reference.run_kernel(r, 'SM75')
    assert expected.get('outputs') == ['0102030405060708090a0b0c0d0e0f1005060708090a0b0c'], expected
    assert kernel.run_kernel(r, 'SM75') == expected


def test_sm75_strong_sys_transfer():
    r = sm75_request('''
LDG.E.128.STRONG.SYS R4, [R2];
LDG.E.STRONG.SYS R8, [R2+0x4];
@!PT LDG.E.STRONG.SYS R8, [RZ+0x1000];
STG.E.64.SYS [R2+0x10], R4;
STG.E.64.SYS [R2+0x18], R6;
STG.E.SYS [R2+0x20], R8;
''')
    expected = reference.run_kernel(r, 'SM75')
    assert expected.get('outputs') == ['0102030405060708090a0b0c0d0e0f100506070800000000'], expected
    assert kernel.run_kernel(r, 'SM75') == expected


@pytest.mark.parametrize('instruction', [
    'STG.E.MMIO.SYS [R2], R4',
    'LDG.E.MMIO.SYS R4, [R2]',
    'RED.E.ADD.STRONG.SYS [R2], R4',
])
def test_sm75_unsupported_ordering(instruction):
    r = sm75_request(instruction + ';')
    result = reference.run_kernel(r, 'SM75')
    assert 'unsupported ordering in launch scope' in result.get('error', ''), result
    assert kernel.run_kernel(r, 'SM75') == result


@pytest.mark.parametrize('order', ['round_robin', 'reverse', 'seeded'])
def test_strong_sys_publication(order):
    from tests.cases.memory import strong_sys_fixtures
    from tests.harness import gpu, hardware
    for fixture in strong_sys_fixtures('SM89'):
        request = gpu.request(fixture)
        request['kernel']['schedule'] = order
        result = reference.run_kernel(request, 'SM89')
        assert not hardware.emulated_problems(fixture, result)
        assert kernel.run_kernel(request, 'SM89') == result


def global_address(arch, offset=''):
    match arch:
        case 'SM75': return f'[R2{offset}]'
        case 'SM80' | 'SM86' | 'SM89': return f'[R2.64{offset}]'
        case _: return f'desc[UR4][R2.64{offset}]'


STRONG_STORE_ARCHES = ['SM75', 'SM80', 'SM89', 'SM90']


@pytest.mark.parametrize('arch', STRONG_STORE_ARCHES)
@pytest.mark.parametrize('size,width', [('.U8', 1), ('.U16', 2), ('', 4), ('.64', 8), ('.128', 16)])
def test_strong_sys_store_widths(arch, size, width):
    image = cubin.kernel_image(assemble_cubin(f'''.target {arch}
.kernel store
.registers 12, 8
MOV R2, 0x200000;
MOV R3, RZ;
MOV R4, 0x04030201;
MOV R5, 0x08070605;
MOV R6, 0x0c0b0a09;
MOV R7, 0x100f0e0d;
STG.E{size}.STRONG.SYS {global_address(arch)}, R4;
@!PT STG.E{size}.STRONG.SYS {global_address(arch, '+0x10')}, R4;
EXIT;
.endkernel
'''), 'store')
    memory = [dict(space='ram', address=0x200000, hex='ff' * 32)]
    r = launch.kernel_request(image, (), memory, 1, 1, dict(address=0x200000, size=32))
    expected = reference.run_kernel(r, arch)
    assert expected.get('outputs') == [(bytes(range(1, width + 1)) + b'\xff' * (32 - width)).hex()], expected
    assert kernel.run_kernel(r, arch) == expected


def strong_store_request(arch, producer, order):
    image = cubin.kernel_image(assemble_cubin(f'''.target {arch}
.kernel publish
.registers 16, 8
S2R R0, SR_CTAID.X;
ISETP.EQ.U32.AND P0, PT, R0, {producer}, PT;
MOV R2, 0x200000;
MOV R3, RZ;
MOV R4, 0x12345678;
MOV R6, 0x1;
MOV R7, 0x9;
@P0 BRA producer;
poll:
LDG.E.64.STRONG.SYS R8, {global_address(arch)};
ISETP.EQ.U32.AND P1, PT, R8, RZ, PT;
@P1 BRA poll;
CCTL.IVALL;
LDG.E R10, {global_address(arch, '+0x8')};
STG.E {global_address(arch, '+0x10')}, R10;
STG.E {global_address(arch, '+0x14')}, R9;
EXIT;
producer:
STG.E {global_address(arch, '+0x8')}, R4;
MEMBAR.ALL.SYS;
STG.E.64.STRONG.SYS {global_address(arch)}, R6;
EXIT;
.endkernel
'''), 'publish')
    return launch.kernel_request(image, (), [], 2, 1, dict(address=0x200010, stride=0, size=8), schedule=order)


@pytest.mark.parametrize('arch', STRONG_STORE_ARCHES)
@pytest.mark.parametrize('producer', [0, 1])
@pytest.mark.parametrize('order', ['round_robin', 'reverse', 'seeded'])
def test_strong_sys_store_publication(arch, producer, order):
    r = strong_store_request(arch, producer, order)
    expected = reference.run_kernel(r, arch)
    assert expected.get('outputs') == ['7856341209000000'] * 2, expected
    assert kernel.run_kernel(r, arch) == expected


REDUCTIONS = [(arch, 'F32.FTZ.RN', '0x3f800000', '0x40000000', '0000803f', '00004040') for arch in ('SM89', 'SM90')]
REDUCTIONS += [(arch, '', '0x1', '0xffffffff', '01000000', '00000000') for arch in ('SM75', 'SM80', 'SM86', 'SM89', 'SM90', 'SM100', 'SM120')]


@pytest.mark.parametrize('arch,kind,first,second,published,total', REDUCTIONS)
@pytest.mark.parametrize('order', ['round_robin', 'reverse', 'seeded'])
@pytest.mark.parametrize('publish', [False, True], ids=['sum', 'publication'])
def test_gpu_reduction(arch, kind, first, second, published, total, order, publish):
    op, address = 'REDG' if int(arch[2:]) >= 90 else 'RED', global_address(arch)
    add = '.'.join(filter(None, (op, 'E.ADD', kind, 'STRONG.GPU'))) + f' {address}, R4;'
    body = f"""
@P0 BRA consumer;
STG [R2+0x4], R4;
{add}
EXIT;
consumer:
LDG R5, [R2];
ISETP.EQ.U32.AND P1, PT, R5, RZ, PT;
@P1 BRA consumer;
LDG R6, [R2+0x4];
STG [R2+0x8], R6;
""" if publish else add
    image = cubin.kernel_image(assemble_cubin(f""".target {arch}
.kernel reduce
.registers 8, 8
S2R R0, SR_CTAID.X;
ISETP.EQ.U32.AND P0, PT, R0, RZ, PT;
MOV R2, 0x200000;
MOV R3, 0;
MOV R4, {first};
@P0 MOV R4, {second};
{body}
EXIT;
.endkernel
"""), 'reduce')
    output = dict(address=0x200008 if publish else 0x200000, stride=0)
    r = launch.kernel_request(image, (), [], 2, 1, output, scope='launch', schedule=order)
    expected = reference.run_kernel(r, arch)
    assert expected.get('outputs') == [published if publish else total] * 2, expected
    assert kernel.run_kernel(r, arch) == expected


def assert_engines_agree(r, arch, outputs):
    expected = reference.run_kernel(r, arch)
    assert expected.get('outputs') == outputs, expected
    assert kernel.run_kernel(r, arch) == expected


@pytest.mark.parametrize('arch', ['SM75', 'SM80', 'SM89', 'SM90', 'SM100', 'SM120'])
@pytest.mark.parametrize('order', ['round_robin', 'reverse', 'seeded'])
def test_shared_atomic_contention(arch, order):
    """Each old value selects an output slot, so every block must see 0..63 once, in any order."""
    image = cubin.kernel_image(assemble_cubin(f'''.target {arch}
.kernel contend
.registers 16, 8
S2R R0, SR_CTAID.X;
MOV R2, 0x200000;
MOV R3, RZ;
MOV R4, 0x1;
ATOMS.ADD R6, [RZ+0x10], R4;
IMAD R5, R0, 0x40, R6;
IMAD R6, R6, 0x1, R4;
IMAD.WIDE.U32 R2, R5, 0x4, R2;
STG.E {global_address(arch)}, R6;
EXIT;
.endkernel
'''), 'contend')
    r = launch.kernel_request(image, (), [], 128, 64, dict(address=0x200000), schedule=order)
    assert_engines_agree(r, arch, [(i % 64 + 1).to_bytes(4, 'little').hex() for i in range(128)])


ASYNC_FENCE_ARCHES = ['SM90', 'SM100', 'SM120']


@pytest.mark.parametrize('arch', ASYNC_FENCE_ARCHES)
@pytest.mark.parametrize('space', ['S', 'G'])
def test_async_proxy_fence_leaves_copies_pending(arch, space):
    image = cubin.kernel_image(assemble_cubin(f'''.target {arch}
.kernel fence
.registers 16, 8
MOV R2, 0x200000;
MOV R3, RZ;
MOV R6, 0x10;
UMOV UR4, 0x0;
UMOV UR5, 0x10000000;
LDGSTS.E [R6], {global_address(arch)};
LDGDEPBAR @sched(dst_wr_sb=0);
MEMBAR.ALL.GPU;
FENCE.VIEW.ASYNC.{space};
LDS R8, [R6];
DEPBAR.LE SB0, 0x0;
LDS R9, [R6];
STG.E.64 {global_address(arch, '+0x10')}, R8;
EXIT;
.endkernel
'''), 'fence')
    memory = [dict(space='ram', address=0x200000, hex='01020304')]
    r = launch.kernel_request(image, (), memory, 1, 1, dict(address=0x200010, size=8))
    assert_engines_agree(r, arch, ['0000000001020304'])


@pytest.mark.parametrize('arch,instruction', [
    ('SM89', 'ATOMS.POPC.INC.32 R6, [UR4]'),
    ('SM89', 'ATOMS.CAST.SPIN.64 R6, [RZ], R4, R6'),
    ('SM89', 'RED.E.ADD.64.STRONG.GPU [R2.64], R4'),
    ('SM90', 'REDG.E.MAX.S32.STRONG.GPU desc[UR4][R2.64], R4'),
    ('SM100', 'FENCE.VIEW.ASYNC.T'),
])
def test_unsupported_ordering(arch, instruction):
    image = cubin.kernel_image(assemble_cubin(f'''.target {arch}
.kernel rejected
.registers 16, 8
{instruction};
EXIT;
.endkernel
'''), 'rejected')
    r = launch.kernel_request(image, (), [], 1, 1, dict(address=0x200000))
    result = reference.run_kernel(r, arch)
    assert 'unsupported ordering in launch scope' in result.get('error', ''), result
    assert kernel.run_kernel(r, arch) == result
