import pytest
from sass import launch
from sass.assemble import assemble_raw
from sass.emulate import kernel

pytestmark = pytest.mark.native


@pytest.mark.parametrize('setup,call,fires', [
    ('', 'CALL.ABS.NOINC 0x0', True),
    ('', 'CALL.ABS 0x0', True),
    ('', 'CALL.ABS.NOINC c[4][0x0]', True),
    ('BAR.SYNC.DEFER_BLOCKING 0; LDC.64 R6, c[4][RZ];', 'CALL.ABS.NOINC R6', True),
    ('', '@!P0 CALL.ABS.NOINC 0x0', False),
    ('MOV R6, R2; MOV R7, R3;', 'CALL.ABS.NOINC R6', True),
    ('IADD3 R2, R2, 1, RZ;', 'CALL.ABS.NOINC R2', False),
    ('MOV R3, R2;', 'CALL.ABS.NOINC R2', False),
])
def test_native_assertion_calls(setup, call, fires):
    code = assemble_raw('SM89', f'''
LDC.64 R2, c[4][RZ];
ISETP.EQ.U32.AND P0, PT, RZ, RZ, PT;
{setup}
{call};
EXIT;''')
    pc = len(code) - 32
    image = dict(name='k', arch='SM89', code=code, constants={4: bytes(8)},
                 parameters=[], parameter_base=0, parameter_size=0)
    location = dict(section='.text.k', offset=pc, type=58) if call.endswith(' 0x0') else dict(section='.nv.constant4', offset=0, type=2)
    image['relocations'] = [dict(location, symbol='__assertfail')]
    request = launch.kernel_request(image, [], [], grid=1, block=1, output=dict(address=0, size=0))
    result = kernel.run_kernel(request, 'SM89')
    request['kernel'].pop('assertions')
    ordinary = kernel.run_kernel(request, 'SM89')
    assert '__assertfail' not in ordinary.get('error', '')
    if fires:
        assert f'thread 0 at {pc:#x}: confirmed device assertion __assertfail' in result['error']
    else: assert result == ordinary
