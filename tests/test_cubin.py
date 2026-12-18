"""CUDA parameter metadata and whole-kernel launch setup regressions."""
import struct
import pytest
from sass.decode import cubin


def record(attribute,payload):
    return struct.pack('<BBH',4,attribute,len(payload))+payload


def parameter(ordinal,offset,size):
    return record(0x17,struct.pack('<IHHI',0,ordinal,offset,size<<18))


def image(monkeypatch,metadata):
    monkeypatch.setattr(cubin,'sections',lambda _: {
        '.text.kernel':b'code', '.nv.info.kernel':metadata,
        '.nv.constant0.kernel':bytes(0x180), '.nv.constant2':b'global',
        '.nv.constant0.other':b'wrong kernel'})
    monkeypatch.setattr(cubin,'elf_arch',lambda _:'SM89')
    monkeypatch.setattr(cubin,'relocation_metadata',lambda _:[])
    return cubin.kernel_image(b'', 'kernel')


def test_parameter_metadata(monkeypatch):
    # Records arrive in reverse ordinal order; offsets come from the cubin.
    metadata=record(0x0a,struct.pack('<IHH',7,0x160,24))
    metadata+=parameter(1,16,8)+parameter(0,0,8)
    result=image(monkeypatch,metadata)
    assert result['parameter_base']==0x160
    assert result['parameters']==[dict(offset=0,size=8),dict(offset=16,size=8)]
    assert result['constants']=={0:bytes(0x180),2:b'global'}


@pytest.mark.parametrize('body',[b'\x04',b'\x04\x17\x0c\x00\x00',b'\x05\x00\x00\x00'])
def test_bad_attribute_records(body):
    with pytest.raises(ValueError):list(cubin.info_records(body))


@pytest.mark.parametrize('params',[parameter(1,0,8),parameter(0,12,8)])
def test_bad_parameter_layout(monkeypatch,params):
    with pytest.raises(ValueError):
        image(monkeypatch,record(0x0a,struct.pack('<IHH',7,0x160,16))+params)


def test_inline_attribute_does_not_consume_following_record():
    assert list(cubin.info_records(struct.pack('<BBH',3,0x19,16)+record(0x37,b'abcd')))==[
        (0x19,b'\x10\x00'),(0x37,b'abcd')]


@pytest.mark.parametrize('sm,arch',[(89,'SM89'),(87,'SM86'),(110,'SM101'),(121,'SM120')])
def test_elf_arch_aliases(sm,arch):
    header=bytearray(0x40);header[8]=8;struct.pack_into('<I',header,0x30,sm<<8)
    assert cubin.elf_arch(bytes(header))==arch


@pytest.mark.parametrize('arch,dims,stack',[('SM89',0x0,0x28),('SM90',0x0,0x28),('SM100',0x360,0x37c)])
def test_launch_layout(arch,dims,stack):
    from sass import launch
    image=dict(name='k',arch=arch,code=b'',constants={0:bytes(0x400)},parameter_base=0x380,parameter_size=8,parameters=[dict(offset=0,size=8)])
    bank=bytes.fromhex(launch.kernel_request(image,[0x1234],[],64,64,{})['memory'][0]['hex'])
    assert struct.unpack_from('<III',bank,dims)==(64,1,1) and struct.unpack_from('<I',bank,stack)==(0x1000,)
    assert struct.unpack_from('<Q',bank,0x380)==(0x1234,)


def test_launch_layout_unknown():
    from sass import launch
    with pytest.raises(ValueError,match='SM107'):
        launch.kernel_request(dict(name='k',arch='SM107',code=b'',constants={},parameter_base=0,parameter_size=0,parameters=[]),[],[],1,1,{})


@pytest.mark.parametrize("sm,relocation,base", [(89, 58, 0x123400100000), (100, 75, 0x123456789abc00)])
def test_direct_device_call(tmp_path, sm, relocation, base):
    import subprocess
    from sass import launch, paths
    from sass.emulate import reference
    from tests.harness.selection import missing

    if reason := missing(paths.PTXAS): pytest.skip(reason)
    source = (paths.ROOT / 'tests/kernels/lepc.ptx').read_text()
    ptx, obj = tmp_path / 'direct.ptx', tmp_path / 'direct.o'
    source = source.replace('ptr, (), proto', 'anchor, ()')
    if relocation == 75:
        # Taking the helper address on SM100 requires separate relocations.
        source = source.replace('sub.u64 delta, value, ptr;', 'mov.u64 delta, value;')
    ptx.write_text(source)
    subprocess.run([paths.PTXAS, f'-arch=sm_{sm}', '-c', '-pic=false', ptx, '-o', obj], check=True)
    data = obj.read_bytes()
    image = cubin.kernel_image(data, 'lepc_anchor', base=base)
    call, = [r for r in image['relocations'] if r['type'] == relocation]
    helper = len(cubin.text_sections(data)['.text.lepc_anchor'])
    output = dict(address=0x200000000, size=8, stride=8)
    request = launch.kernel_request(image, [0, output['address']], [], 1, 1, output)
    result = reference.run_kernel(request, image['arch'])
    assert result.get('exit') == 'EXIT', result
    assert {helper, call['offset'] + 16} <= set(result['visited'])
    expected = 0x1122334455667788 - (base + helper if relocation == 58 else 0)
    assert result['outputs'] == [expected.to_bytes(8, 'little').hex()]


def test_transitive_code_relocations():
    sections = {'.text.' + name: bytes(16) for name in 'abcd'}
    def call(src, dst):
        return dict(section='.text.' + src, offset=0, type=58, symbol=dst,
                    symbol_section='.text.' + dst, undefined=False, value=0, addend=0)
    links = [call('b', 'c'), call('a', 'b'), call('c', 'b'), call('d', 'missing')]
    code = cubin.linked_code(sections, '.text.a', links, 0x1000)
    assert [struct.unpack_from('<Q', w, 4)[0] for w in cubin.words(code)] == [0x1010, 0x1020, 0x1010]
    for change, reason in [(dict(undefined=True), 'unresolved'), (dict(type=99), 'unsupported')]:
        with pytest.raises(ValueError, match=rf'\.text.b\+0x0: .*for c: {reason}'):
            cubin.linked_code(sections, '.text.a', [links[1], links[0] | change], 0x1000)


def test_linked_assertion_offsets():
    sections = {'.text.a': bytes(32), '.text.b': bytes(16)}
    link = dict(section='.text.a', offset=0, type=58, symbol='b', symbol_section='.text.b',
                undefined=False, value=0, addend=0)
    call = dict(link, section='.text.b', symbol='__assertfail', symbol_section='', undefined=True)
    links = [link, call]
    code = cubin.linked_code(sections, '.text.a', links, 0x1000)
    assert cubin.assertions(dict(name='a', code=code, relocations=links)) == ((32,), ())


def test_invalid_assertion_relocations():
    valid = dict(symbol='__assertfail', type=2, section='.nv.constant4', offset=0)
    relocations = [dict(valid, **change) for change in (
        dict(offset=-1), dict(offset=1), dict(section='.nv.constant4.other'), dict(addend=1),
        dict(type=56, section='.text.k'), dict(type=58, section='.text.k', offset=3))]
    image = dict(name='k', code=bytes(32), constants={4: bytes(8)}, relocations=relocations)
    assert cubin.assertions(image) == ((), ())


def relocation_image(*, debug_link=9, debug_index=1, link=3, string_link=2, index=1, label=1,
                     strings=b'\0helper\0', stride=24, symbol_stride=24, target=4, symbol_type=2):
    data = bytearray(64)
    data[:6] = b'\x7fELF\x02\x01'
    data[0x30] = 89
    names = bytearray(b'\0')
    headers = [bytes(64), None]

    def add(name, kind, body, link=0, info=0, entry=0, flags=0):
        headers.append(struct.pack('<IIQQQQIIQQ', len(names), kind, flags, 0, len(data),
                                   len(body), link, info, 1, entry))
        names.extend(name.encode() + b'\0')
        data.extend(body)

    add('.strtab', 3, strings)
    add('.symtab', symbol_type, bytes(24) + struct.pack('<IBBHQQ', label, 0x12, 0, 5, 0, 16),
        string_link, 1, symbol_stride)
    add('.text.kernel', 1, bytes(16), flags=6)
    add('.text.helper', 1, bytes(16), flags=6)
    add('.nv.info.kernel', 0x70000000, record(0x0a, struct.pack('<IHH', 0, 0x160, 0)))
    add('.debug_info', 1, bytes(16))
    add('.rel.debug_info', 9, struct.pack('<QQ', 0, debug_index << 32 | 2), debug_link, 7, 16)
    add('.nv.info', 0x70000000, b'\xff' * 48)
    add('.rela.text.kernel', 4, struct.pack('<QQq', 0, index << 32 | 58, 0), link, target, stride)
    headers[1] = struct.pack('<IIQQQQIIQQ', len(names), 3, 0, 0, len(data), len(names)+10, 0, 0, 1, 0)
    data.extend(names + b'.shstrtab\0')
    struct.pack_into('<Q', data, 0x28, len(data))
    struct.pack_into('<HHH', data, 0x3a, 64, len(headers), 1)
    return bytes(data) + b''.join(headers)


@pytest.mark.parametrize('link', [0, 3, 7, 9, 99])
def test_file_wide_relocation_symbols(link):
    result = cubin.kernel_image(relocation_image(debug_link=link, link=link), 'kernel')
    assert len(result['code']) == 32
    assert struct.unpack_from('<Q', result['code'], 4)[0] == 0x100010
    debug, code = result['relocations']
    assert debug['section'] == '.debug_info' and debug['symbol'] == 'helper'
    assert code['section'] == '.text.kernel'


def test_unrecoverable_debug_relocation():
    result = cubin.kernel_image(relocation_image(debug_index=99), 'kernel')
    assert [r['section'] for r in result['relocations']] == ['.text.kernel']


@pytest.mark.parametrize('changes,reason', [
    (dict(symbol_type=1), 'missing symbol table'),
    (dict(string_link=9), 'string table'), (dict(index=2), 'symbol index'),
    (dict(label=8), 'string offset'), (dict(strings=b'\0helper'), 'terminator'),
    (dict(strings=b'\0\xff\0'), 'UTF-8'), (dict(stride=16), 'entry size'),
    (dict(symbol_stride=0), 'entry size'), (dict(target=99), 'sh_info')])
def test_bad_code_relocation(changes, reason):
    with pytest.raises(ValueError, match=rf'\.rela\.text\.kernel.*{reason}'):
        cubin.kernel_image(relocation_image(**changes), 'kernel')
