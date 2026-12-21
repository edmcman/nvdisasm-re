import pytest
from sass.decode import pydecode
from sass.emulate import kernel, machine, reference
from sass.semantics import evaluate, lifter, runtime
from tests.harness import device_cases, synchronization

ARCH = 'SM89'


def program(code, mode='cuda', threads=2, order='reverse'):
    request = synchronization.request('NOP;', threads, 64, order)
    request['context']['api_call_depth_mode'] = mode
    image = request['kernel']
    raw = bytes.fromhex(image['code'])
    start = next(i for i in range(0, len(raw), 16) if pydecode.decode(ARCH, raw[i:i+16]).klass.mnemonic == 'NOP')
    body = b''.join(word.to_bytes(16, 'little') for word in code.words)
    image['code'] = (raw[:start] + body + raw[start+16:]).hex()
    return request


def read(code, rd=8):
    code.emit('bmov_clear__Rd', Rd=rd, cbu_state='API_CALL_DEPTH', clear=0)


def seed(code, value):
    code.emit('bmov_pquad__RIR', cbu_state='API_CALL_DEPTH', Sb=value)


def nested(call, ret):
    code = device_cases.Code(ARCH)
    code.emit('lepc_', Rd=6)
    code.mov('R5', 0)

    def count(delta):
        code.emit('iadd3_imm__RsIR_RIR', Rd=5, Ra=5, Sb=delta & 0xffffffff, Rc='RZ')
        code.emit('isetp__RsIR_RIR_noEX', Pu=0, Pv='PT', Ra=5, Sb=64 if delta > 0 else 1,
                  Pp='PT', icmp='LT', fmt='U32', bop='AND')

    # The first 63 recursive calls share a return site. Only the innermost pair varies.
    count(1)
    code.emit('call_rel__RIR', Pg=0, Sa=-48, depth='INC')
    code.emit('call_rel__RIR', Sa=16, depth=call)
    code.emit('bra_', sImm=32)
    read(code, 4)
    code.emit('ret__ABS', Ra=6, Ra_offset=96, depth=ret)
    count(-1)
    code.emit('ret__ABS', Ra=6, Ra_offset=144, depth='DEC', **{'Pg': 0, 'Pg@not': 1})
    read(code, 5)
    code.emit('imad__RsIR_RIR', Rd=8, Ra=5, Sb=256, Rc=4)
    return code


def scenarios():
    for mode, call, ret, deepest, final in (
        ('cuda', 'INC', 'DEC', 0, 0),
        ('fragment', 'INC', 'DEC', 64, 0),
        ('fragment', 'NOINC', 'NODEC', 63, 0),
        ('fragment', 'INC', 'NODEC', 64, 1),
    ):
        yield program(nested(call, ret), mode), deepest + 256 * final
    code = device_cases.Code(ARCH)
    code.mov('R6', 0)
    code.mov('R7', 0)
    code.emit('ret__REL', Ra=6, Ra_offset=0, depth='DEC')
    read(code)
    yield program(code), 0
    yield program(code, 'fragment'), 'underflow'
    seed(code, 33)
    code.emit('call_rel__RIR', Sa=0, depth='INC')
    read(code)
    yield program(code), 33
    code = device_cases.Code(ARCH)
    code.mov('R8', 99)
    for predicate in ('Pg', 'Pp'):
        code.emit('call_rel__RIR', Sa=16, depth='INC', **{predicate + '@not': 1})
        read(code)
        yield program(code, 'fragment'), 0
        code.mov('R8', 99)
    code.emit('call_rel__RIR', Sa=0, depth='INC')
    read(code)
    yield program(code, 'fragment', 37, 'seeded'), 1
    code.emit('call_rel__RIR', Sa=0, depth='INC', Pg=0)
    yield program(code, 'fragment'), 'divergent'

    code = device_cases.Code(ARCH)
    code.mov('R6', 0)
    code.mov('R7', 0)
    seed(code, 1)
    code.emit('ret__ABS', Ra=6, Ra_offset=0, depth='DEC')
    yield program(code, 'fragment'), 'kernel terminated without EXIT'

    code = device_cases.Code(ARCH)
    code.emit('bmov_pquad__RRR', cbu_state='API_CALL_DEPTH', Rb=0)
    yield program(code), 'inconsistent'
    code = device_cases.Code(ARCH)
    code.mov('R2', 0xffffffff)
    code.emit('bmov_pquad__RRR', cbu_state='API_CALL_DEPTH', Rb=2)
    code.emit('call_rel__RIR', Sa=0, depth='INC')
    yield program(code, 'fragment'), 'overflow'
    for kind, fields in [('bra_', dict(sImm=0)), ('brx_', dict(Ra=6, Ra_offset=0))]:
        code = device_cases.Code(ARCH)
        code.mov('R6', 0)
        code.mov('R7', 0)
        seed(code, 33)
        code.emit(kind, depth='DEC', **fields)
        read(code)
        yield program(code), 33
        yield program(code, 'fragment'), 'unsupported fragment'


def checked():
    for request, expected in scenarios():
        result = reference.run_kernel(request, ARCH)
        if isinstance(expected, str):
            assert expected in result.get('error', ''), result
        else:
            assert result.get('outputs') == [expected.to_bytes(4, 'little').hex()] * request['kernel']['threads'], result
        yield request, result


def test_depth():
    for request, result in checked():
        assert kernel.run_kernel(request, ARCH) == result


@pytest.mark.ghidra
def test_depth_ghidra(pytestconfig):
    from sass import ghidra_bridge
    from tests.harness import selection
    if ARCH not in selection.arches(pytestconfig) or 'exact' not in selection.modes(pytestconfig):
        pytest.skip('SM89 exact probe')
    selection.require_languages([(ARCH, 'exact')])
    requests, results = zip(*checked())
    assert ghidra_bridge.emulate_sharded({0: (ARCH, 'exact', list(requests))}, workers=1)[0] == list(results)


@pytest.mark.gpu
def test_cuda_depth(pytestconfig):
    from research import call_depth
    from tests.harness import gpu
    if gpu.target(pytestconfig) != ARCH: pytest.skip('SM89 probe')
    driver = gpu.Driver(ARCH)
    try: call_depth.verify(driver)
    finally: driver.close()


def test_standalone_depth():
    code = device_cases.Code(ARCH)
    seed(code, 33)
    code.emit('call_rel__RIR', Sa=0, depth='INC')
    read(code)
    instructions = [(ARCH, w.to_bytes(16, 'little'), 16*i) for i, w in enumerate(code.words)]
    fragments = machine.Fragments(instructions)
    for mode, expected in [('cuda', 33), ('fragment', 34)]:
        context = dict(api_call_depth_mode=mode)
        python = native = evaluate.State()
        for i, instruction in enumerate(instructions):
            python = evaluate.execute(lifter.lift(*instruction), python, runtime=runtime.Runtime(89, context))
            native = fragments.execute(i, native, context)
        assert python.read('R', 8, 1) == native.read('R', 8, 1) == expected
