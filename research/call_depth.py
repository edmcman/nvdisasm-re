"""SM89 nested calls in the relocated LEPC kernel. Run with nice uv run python -m research.call_depth."""
from dataclasses import replace
from itertools import product

from sass.decode import cubin, pydecode
from tests.harness import device_cases, gpu, lepc


def roundtrip(value):
    f = lepc.fixture('SM89', 64)
    name = '.text.lepc_anchor'
    body = bytearray(cubin.text_sections(f.image)[name])
    code = device_cases.Code('SM89')
    for seed, rd in ((value, 4), (0, 5)):
        code.emit('bmov_pquad__RIR', cbu_state='API_CALL_DEPTH', Sb=seed)
        code.emit('bmov_clear__Rd', Rd=rd, cbu_state='API_CALL_DEPTH', clear=0)
    code.emit('nop_')
    # Replace the address copies, call and subtraction. Keep relocated words intact.
    for i, word in zip((3, 5, 8, 11, 12), code.words, strict=True):
        body[16*i:16*i+16] = word.to_bytes(16, 'little')
    return replace(f, image=lepc.patch(f.image, name, body))


def payload(code):
    f = lepc.fixture('SM89', 64)
    body = b''.join(w.to_bytes(16, 'little') for w in code.words)
    assert len(body) <= 224
    image = lepc.patch(f.image, '.text.anchor', body)
    caller = bytearray(cubin.text_sections(image)['.text.lepc_anchor'])
    nop = device_cases.Code('SM89')
    nop.emit('nop_')
    caller[0xb0:0xd0] = nop.words[0].to_bytes(16, 'little') * 2
    return replace(f, image=lepc.patch(image, '.text.lepc_anchor', caller))


def relative_pair(call, ret, seed):
    code = device_cases.Code('SM89')
    code.mov('R6', 0x40)
    code.mov('R7', 0)
    if seed is None:
        code.emit('nop_')
    else:
        code.emit('bmov_pquad__RIR', cbu_state='API_CALL_DEPTH', Sb=seed)
    code.emit('call_rel__RIR', Sa=0x30, depth=call)
    code.emit('bmov_clear__Rd', Rd=5, cbu_state='API_CALL_DEPTH', clear=0)
    code.emit('bmov_pquad__RIR', cbu_state='API_CALL_DEPTH', Sb=0)
    code.emit('bra_', sImm=0x20)
    code.emit('bmov_clear__Rd', Rd=4, cbu_state='API_CALL_DEPTH', clear=0)
    code.emit('ret__REL', Ra=6, Ra_offset=-0x90, depth=ret)
    return payload(code)


def recursion(count, change):
    code = device_cases.Code('SM89')
    code.emit('lepc_', Rd=6)
    code.mov('R5', 0)
    code.mov('R8', 0)

    def add(rd, value):
        code.emit('iadd3_imm__RsIR_RIR', Rd=rd, Ra=rd, Sb=value & 0xffffffff, Rc='RZ')

    def compare(rd, value):
        code.emit('isetp__RsIR_RIR_noEX', Pu=0, Pv='PT', Ra=rd, Sb=value, Pp='PT', icmp='LT', fmt='U32', bop='AND')

    add(5, 1)
    add(8, 1)
    compare(5, count + 1)
    code.emit('call_rel__RIR', Pg=0, Sa=-64, depth='INC' if change else 'NOINC')
    code.emit('bmov_clear__Rd', Rd=4, cbu_state='API_CALL_DEPTH', clear=0)
    # Each nested return resumes at the same decrement, preserving the deepest read.
    add(8, -1)
    compare(8, 1)
    code.emit('ret__ABS', Ra=6, Ra_offset=128, depth='DEC' if change else 'NODEC', **{'Pg': 0, 'Pg@not': 1})
    return payload(code)


def branch(kind, depth, seed, taken):
    code = device_cases.Code('SM89')
    code.mov('R5', 1)
    code.mov('R6', 32)
    code.mov('R7', 0)
    code.emit('bmov_pquad__RIR', cbu_state='API_CALL_DEPTH', Sb=seed)
    fields = dict(sImm=16) if kind == 'bra_' else dict(Ra=6, Ra_offset=-16)
    code.emit(kind, depth=depth, **fields, **{'Pg@not': int(not taken)})
    code.mov('R5', 2)
    code.emit('bmov_clear__Rd', Rd=4, cbu_state='API_CALL_DEPTH', clear=0)
    code.emit('bmov_pquad__RIR', cbu_state='API_CALL_DEPTH', Sb=0)
    return payload(code)


def probe(change, lanes, skip, state, seed=None, guard=0, relative=False):
    f = lepc.fixture('SM89', 64)
    sections = cubin.text_sections(f.image)

    def words(name):
        return [int.from_bytes(w, 'little') for w in cubin.words(sections[name])]

    a, k = map(words, ('.text.anchor', '.text.lepc_anchor'))
    depth = 1 << 86 if change else 0
    assert gpu.mnemonic(pydecode.decode('SM89', k[8].to_bytes(16, 'little'))).startswith('CALL')
    k[8] ^= depth
    code = device_cases.Code('SM89')
    code.emit('lepc_', Rd=6)
    code.raw(k[9])
    code.emit('isetp__RsIR_RIR_noEX', Pu=0, Pv='PT', Ra=2, Sb=lanes, Pp='PT', icmp='LT', fmt='U32', bop='AND')
    if seed is None:
        code.mov('R8', 0)
    else:
        assert lanes == 32
        code.emit('bmov_pquad__RIR', cbu_state='API_CALL_DEPTH', Sb=seed)
    code.mov('R9', 0)
    call = 'INC' if change else 'NOINC'
    if relative:
        code.emit('call_rel__RIR', Pg=guard, Sa=0xa0 - 0x60, depth=call)
    else:
        code.emit('call_abs__RRR', Pg=guard, Ra=4, Ra_offset=160, depth=call)
    code.mov('R9', 1)
    if seed is not None:
        code.emit('bmov_pquad__RIR', cbu_state='API_CALL_DEPTH', Sb=0)
    code.raw(a[14] ^ depth)
    while len(code.words) < 10:
        code.emit('nop_')
    code.emit('bmov_clear__Rd', Rd=8, cbu_state=state, clear=0)
    ret = 'DEC' if change else 'NODEC'
    if skip == 'split':
        code.emit('isetp__RsIR_RIR_noEX', Pu=1, Pv='PT', Ra=2, Sb=8, Pp='PT', icmp='LT', fmt='U32', bop='AND')
        code.emit('ret__ABS', Pg=1, Ra=6, Ra_offset=112, depth=ret)
    code.emit('ret__ABS', Ra=6, Ra_offset=112 if skip == 'all' else 96, depth=ret)
    a[:len(code.words)] = code.words
    out = device_cases.Code('SM89')
    out.copy(4, 'R8')
    out.copy(5, 'R9')
    k[11:13] = out.words
    image = f.image
    for name, body in [('.text.anchor', a), ('.text.lepc_anchor', k)]:
        image = lepc.patch(image, name, b''.join(w.to_bytes(16, 'little') for w in body))
    return replace(f, image=image)


def verify(driver):
    for value in (3, 31, 32, 33):
        assert driver.run(roundtrip(value)) == [value] * 32
    for call, ret, seed in product(('INC', 'NOINC'), ('DEC', 'NODEC'), (None, 3)):
        result = driver.run(relative_pair(call, ret, seed))
        assert result == [(seed or 0) * 0x100000001] * 32, (call, ret, seed, result)
    for count, change in product((1, 31, 32, 33, 256, 4096, 65536), (False, True)):
        result = driver.run(recursion(count, change))
        assert result == [(count + 1) << 32] * 32, (count, change, result)
    for args in product(('bra_', 'brx_'), ('nodepth', 'INC', 'DEC'), (0, 3, 31, 32, 33), (False, True)):
        _, _, seed, taken = args
        result = driver.run(branch(*args))
        assert result == [seed | ((1 if taken else 2) << 32)] * 32, (args, result)
    for change, relative in product((False, True), repeat=2):
        for lanes in (32, 0, 16):
            for skip in ('none', 'all', 'split'):
                for state in ('MACTIVE', 'API_CALL_DEPTH'):
                    result = driver.run(probe(change, lanes, skip, state, relative=relative))
                    mask = (1 << lanes) - 1 if state == 'MACTIVE' else 0
                    skipped = min(lanes, {'none': 0, 'all': 32, 'split': 8}[skip])
                    expected = [(mask if i < lanes else 0) | ((i >= skipped) << 32) for i in range(32)]
                    assert result == expected, (change, lanes, skip, state, result)
        for guard in (0, 'PT'):
            for seed in (3, 31, 32, 33):
                seeded = driver.run(probe(change, 32, 'all', 'API_CALL_DEPTH', seed, guard, relative))
                assert seeded == [seed] * 32, (guard, change, seed, seeded)


if __name__ == '__main__':
    driver = gpu.Driver('SM89')
    try: verify(driver)
    finally: driver.close()
