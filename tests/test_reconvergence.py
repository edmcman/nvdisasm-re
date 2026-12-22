import pytest
from sass.assemble import assemble_raw
from sass.emulate import kernel, reference
from tests.harness import synchronization

request = synchronization.request
INVALID = (
    ('BSYNC B0;', 'no matching BSSY'),
    ('BSSY B0, joined; BSSY B0, joined; BSYNC B0; joined:', 'active convergence ID'),
    ('ISETP.LT.U32.AND P2, PT, R0, 32, PT; @P2 BAR.SYNC 1, 64; @!P2 BAR.SYNC 1, 32;', 'incompatible barrier'),
    ('ISETP.LT.U32.AND P2, PT, R0, 32, PT; @P2 BAR.SYNC 1; @!P2 BAR.SYNC 2;', 'no thread can proceed'),
    ('BAR.SYNC R0, R0;', 'unresolved packed-register barrier'),
)
PARTIAL_COLLECTIVES = (
    ("SHFL.BFLY PT, R8, R0, 0, 31;", list(range(32))),
    ("MATCH.ANY R8, R0;", [1 << lane for lane in range(32)]),
    ("REDUX.SUM UR0, R0; MOV R8, UR0;", [120] * 16 + [376] * 16),
)


def partial_deferred_body(collective):
    return "\n".join(("ISETP.LT.U32.AND P2, PT, R0, 16, PT;",
                      "@P2 BAR.SYNC.DEFER_BLOCKING 0, 32;", collective,
                      "@!P2 BAR.ARV 0, 32;"))

def compare(r, expected, arch):
    python = reference.run_kernel(r, arch)
    assert python.get('outputs') == [x.to_bytes(4, 'little').hex() for x in expected], python
    native = kernel.run_kernel(r, arch)
    assert native == python
    return python


@pytest.mark.parametrize('arch', ['SM89', 'SM90'])
@pytest.mark.parametrize('order', ['round_robin', 'reverse', 'seeded'])
@pytest.mark.parametrize('threads', [7, 32, 37])
def test_nested_reused_convergence(arch, order, threads):
    r = request(synchronization.NESTED, threads, 64, order, arch)
    expected = synchronization.nested_expected(threads)
    compare(r, expected, arch)


@pytest.mark.parametrize('order', ['round_robin', 'reverse', 'seeded'])
def test_exited_convergence_members(order):
    r = request(synchronization.EXITED, order=order)
    compare(r, [0 if i & 1 else 0x55555555 for i in range(32)], 'SM89')


@pytest.mark.parametrize('order', ['round_robin', 'reverse', 'seeded'])
def test_predicated_convergence(order):
    r = request(synchronization.PREDICATED, order=order)
    compare(r, [0xaaaaaaaa if i & 1 else 3 for i in range(32)], 'SM89')


@pytest.mark.parametrize('order', ['round_robin', 'reverse', 'seeded'])
@pytest.mark.parametrize('body', [synchronization.COUNTED, synchronization.COUNTED_REGISTERS,
                                 synchronization.COUNTED_DEFERRED])
def test_independent_counted_barriers(order, body):
    r = request(body, threads=64, block=64, order=order)
    compare(r, [7] * 32 + [9] * 32, 'SM89')


@pytest.mark.parametrize('order', ['round_robin', 'reverse', 'seeded'])
def test_combined_replay_blockers(order):
    expected = synchronization.nested_expected(64)
    compare(request(synchronization.COMBINED, 64, 64, order),
            [expected[(i + 1) % 64] + 0x3f000000 & 0xffffffff for i in range(64)], 'SM89')


@pytest.mark.parametrize("arch", ["SM89", "SM90"])
@pytest.mark.parametrize("order", ["round_robin", "reverse", "seeded"])
def test_deferred_barrier_before_convergence(arch, order):
    body = "BAR.SYNC.DEFER_BLOCKING 0;\n" + synchronization.NESTED
    compare(request(body, 64, 64, order, arch), synchronization.nested_expected(64), arch)


@pytest.mark.parametrize("arch", ["SM89", "SM90"])
@pytest.mark.parametrize("order", ["round_robin", "reverse", "seeded"])
@pytest.mark.parametrize("collective,expected", PARTIAL_COLLECTIVES)
def test_partial_deferred_barrier_excludes_blocked_collective_members(arch, order, collective, expected):
    compare(request(partial_deferred_body(collective), 32, 32, order, arch), expected, arch)


@pytest.mark.parametrize("arch", ["SM89", "SM90"])
@pytest.mark.parametrize("order", ["round_robin", "reverse", "seeded"])
@pytest.mark.parametrize("cond", ["DIV", "CONV"])
def test_deferred_arrivals_do_not_park_divergence_branches(arch, order, cond):
    from tests.refs.control import deferred_branch_outputs
    compare(request(synchronization.deferred_branch(cond), 32, 32, order, arch),
            deferred_branch_outputs(cond), arch)


@pytest.mark.parametrize('order', ['round_robin', 'reverse', 'seeded'])
def test_exited_block_barrier_members(order):
    compare(request(synchronization.BAR_EXITED, order=order),
            [0 if i & 1 else 7 for i in range(32)], 'SM89')


@pytest.mark.parametrize('body, error', INVALID)
def test_invalid_synchronization(body, error):
    r = request(body, threads=64, block=64)
    python = reference.run_kernel(r, 'SM89')
    assert error in python.get('error', ''), python
    assert kernel.run_kernel(r, 'SM89') == python


@pytest.mark.ghidra
@pytest.mark.parametrize('arch', ['SM89', 'SM90'])
def test_ghidra_synchronization_orders(arch, pytestconfig):
    from sass import ghidra_bridge
    from tests.harness import gpu, hardware, selection
    if arch not in selection.arches(pytestconfig): pytest.skip(f'{arch} not selected')
    modes = selection.modes(pytestconfig)
    selection.require_languages([(arch, mode) for mode in modes])
    fixtures = synchronization.fixtures(arch)
    requests = [dict(r, kernel=dict(r['kernel'], schedule=order))
                for order in ('round_robin', 'reverse', 'seeded') for r in map(gpu.request, fixtures)]
    for order in ('round_robin', 'reverse', 'seeded'):
        requests.extend(synchronization.request(synchronization.NESTED, n, 64, order, arch) for n in (7, 37))
    partial = [(synchronization.request(partial_deferred_body(body), 32, 32, order, arch), outputs)
               for order in ('round_robin', 'reverse', 'seeded') for body, outputs in PARTIAL_COLLECTIVES]
    partial_start = len(requests)
    requests.extend(r for r, _ in partial)
    requests.extend(synchronization.request(body, 64, 64, arch=arch) for body, _ in INVALID)
    expected = [reference.run_kernel(r, arch) for r in requests]
    for f, result in zip(fixtures * 3, expected): assert not hardware.emulated_problems(f, result)
    for n, result in zip((7, 37) * 3, expected[len(fixtures) * 3:]):
        assert result.get('outputs') == [x.to_bytes(4, 'little').hex() for x in synchronization.nested_expected(n)]
    for (_, outputs), result in zip(partial, expected[partial_start:]):
        assert result.get('outputs') == [x.to_bytes(4, 'little').hex() for x in outputs]
    for (_, error), result in zip(INVALID, expected[-len(INVALID):]): assert error in result.get('error', '')
    results = ghidra_bridge.emulate_sharded({mode: (arch, mode, requests) for mode in modes}, workers=len(modes))
    assert all(found == expected for found in results.values())


@pytest.mark.parametrize('order', ['round_robin', 'reverse', 'seeded'])
@pytest.mark.parametrize('arch', ['SM89', 'SM90'])
def test_disjoint_convergence(order, arch):
    compare(request(synchronization.DISJOINT, order=order, arch=arch), [5, 7] * 16, arch)


@pytest.mark.parametrize('order', ['round_robin', 'reverse', 'seeded'])
@pytest.mark.parametrize('mode', ['', '.RELIABLE'])
def test_break_membership(order, mode):
    body = f"""
BSSY B0, joined;
@P0 BREAK{mode} B0;
@P0 BRA departed;
BSYNC B0;
joined:
VOTE.ANY R8, PT, PT;
BRA done;
departed:
MOV R8, 7;
done:
"""
    arch = 'SM120' if mode else 'SM89'
    code = assemble_raw(arch, f"""
S2R R0, SR_TID.X;
LOP3.LUT R3, R0, 1, RZ, 0xc0, !PT;
ISETP.NE.U32.AND P0, PT, R3, RZ, PT;
{body}
IMAD R4, R0, 4, R2;
STG [R4], R8;
EXIT;
""")
    r = dict(kernel=dict(code=code.hex(), threads=32, scope='launch', schedule=order,
                         registers=dict(R2=0x200000)), output=dict(address=0x200000))
    compare(r, [0x55555555, 7] * 16, arch)


@pytest.mark.parametrize('order', ['round_robin', 'reverse', 'seeded'])
def test_move_clear(order):
    body = """
BMOV.32 B0, 0xffffffff;
BMOV.32.CLEAR B1, B0;
BMOV.32.CLEAR R8, B1;
BSSY B1, joined;
BSYNC B1;
joined:
"""
    compare(request(body, order=order), [0xffffffff] * 32, 'SM89')


@pytest.mark.parametrize('body, expected', [
    ('BMOV.32 B0, 0x55555555; BMOV.32.CLEAR R8, B0;', 0x55555555),
    ('BSSY B0, joined; @P0 BREAK B0; BMOV.32.CLEAR R8, B0; joined:', 0x55555555),
    ('BSSY B0, joined; @P0 BMOV.32.CLEAR RZ, B0; BMOV.32.CLEAR R8, B0; joined:', 0),
])
def test_warp_barrier_mask(body, expected):
    compare(request(body), [expected] * 32, 'SM89')


@pytest.mark.parametrize('arch', ['SM89', 'SM90'])
@pytest.mark.parametrize('order', ['round_robin', 'reverse', 'seeded'])
@pytest.mark.parametrize('name,body,pattern', synchronization.bmov_cases(),
                         ids=[name for name, _, _ in synchronization.bmov_cases()])
def test_register_barrier_write(arch, order, name, body, pattern):
    threads = 16 if name == 'full_mask' else 32
    compare(request(body, threads, threads, order, arch),
            [pattern[i % len(pattern)] for i in range(threads)], arch)
