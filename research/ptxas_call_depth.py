"""Run with nice uv run python -m research.ptxas_call_depth on SM89."""
import hashlib
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

from sass import paths
from sass.decode import cubin, pydecode
from tests.harness import device_cases, gpu, lepc

BIN = Path('/usr/local/cuda-13.0/bin')
PTXAS = BIN / 'ptxas'
SHA256 = 'daba837a68265cae38c832d13399b61dab811891de9b8914defddef143b849f2'


def compile_pair(folder):
    if hashlib.sha256(PTXAS.read_bytes()).hexdigest() != SHA256:
        raise ValueError('Debugger breakpoint requires ptxas 13.0.88 with the recorded hash')
    script = folder / 'depth.gdb'
    script.write_text("""break *0x7f8ffe
commands
silent
set *(int*)($rbx+0x8c)=1
continue
end
run
""")
    images = []
    for mode, prefix in [('default', []), ('forced', ['gdb', '-nx', '-batch', '-x', script, '--args'])]:
        obj = folder / f'{mode}.o'
        target = obj.with_suffix('.cubin')
        subprocess.run([*prefix, PTXAS, '-arch=sm_89', '-c', '-pic=false',
                        paths.ROOT / 'tests/kernels/lepc.ptx', '-o', obj], check=True)
        subprocess.run([BIN / 'nvlink', '-arch=sm_89', '-preserve-relocs', obj, '-o', target], check=True)
        images.append(target.read_bytes())
    return images


def instrument(image, seed):
    def patch(image, name, offset, *ops):
        code = device_cases.Code('SM89')
        for cls, fields in ops:
            code.emit(cls, **fields)
        start = gpu.section_offset(image, '.text.' + name) + offset
        body = b''.join(w.to_bytes(16, 'little') for w in code.words)
        return image[:start] + body + image[start + len(body):]

    def read(rd):
        return 'bmov_clear__Rd', dict(Rd=rd, cbu_state='API_CALL_DEPTH', clear=0)

    def write(value):
        return 'bmov_pquad__RIR', dict(cbu_state='API_CALL_DEPTH', Sb=value)

    # This leaf pair never uses the stack pointer, so its initialization is a free slot.
    if seed is not None:
        image = patch(image, 'lepc_anchor', 0, write(seed))
    image = patch(image, 'anchor', 0, read(4), ('nop_', {}))
    return patch(image, 'lepc_anchor', 0xb0, read(5), write(0))


def check_pair(base, forced):
    expected = bytearray(base)
    for name, offset, op in [('anchor', 0x20, 'RET'), ('lepc_anchor', 0x80, 'CALL')]:
        section = '.text.' + name
        word = cubin.text_sections(base)[section][offset:offset + 16]
        assert pydecode.decode('SM89', word).klass.mnemonic == op
        assert word[10] & 0x40
        expected[gpu.section_offset(base, section) + offset + 10] ^= 0x40
    assert expected == forced


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        pair = compile_pair(Path(directory))
    check_pair(*pair)
    fixture = lepc.fixture('SM89', 64)
    driver = gpu.Driver('SM89')
    try:
        for seed in (None, 3, 31, 32, 33):
            images = [instrument(image, seed) for image in pair]
            check_pair(*images)
            for mode, image in zip(('NOINC', 'INC'), images):
                result = driver.run(replace(fixture, image=image))
                print(mode, seed, {(v & 0xffffffff, v >> 32) for v in result})
                assert result == [(seed or 0) * 0x100000001] * 32
        for seed in (0, 3):
            # NOINC leaves the seeded depth untouched before the unmatched DEC.
            image = bytearray(instrument(pair[0], seed))
            image[gpu.section_offset(image, '.text.anchor') + 0x2a] ^= 0x40
            result = driver.run(replace(fixture, image=bytes(image)))
            print('NOINC/DEC', seed, {(v & 0xffffffff, v >> 32) for v in result})
            assert result == [seed * 0x100000001] * 32
    finally:
        driver.close()
