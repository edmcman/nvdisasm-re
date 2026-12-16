"""LEPC against compiler-relocated absolute code symbols and indirect calls."""
import hashlib
import struct
import subprocess
from functools import cache
from pathlib import Path

from sass import paths
from sass.decode import cubin, pydecode
from tests.harness import code_address, device_cases, gpu
from tests.harness.case import word
from tests.harness.selection import missing
from tests.refs import control

BASE = 0x100000


@cache
def compiled(arch):
    import pytest
    nvlink = paths.tool('nvlink', Path(paths.NVCC).with_name('nvlink'))
    for tool in (paths.PTXAS, nvlink):
        if reason := missing(tool): pytest.skip(reason)
    source = paths.ROOT / 'tests/kernels/lepc.ptx'
    key = hashlib.sha256(source.read_bytes() + repr((arch, paths.PTXAS, nvlink)).encode()).hexdigest()[:16]
    target = paths.CACHE / 'kernels' / f'lepc-{key}.cubin'
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        obj = target.with_suffix('.o')
        subprocess.run([paths.PTXAS, '-arch=sm_' + arch[2:], '-c', '-pic=false', str(source), '-o', str(obj)], check=True)
        subprocess.run([nvlink, '-arch=sm_' + arch[2:], '-preserve-relocs', str(obj), '-o', str(target)], check=True)
    return target.read_bytes()


def patch(image, section, code):
    result = bytearray(image)
    start = gpu.section_offset(image, section)
    result[start:start + len(code)] = code
    return bytes(result)


def without_relocations(image, section, offsets):
    rows, _, names = code_address.headers(image)
    shoff, = struct.unpack_from('<Q', image, 0x28)
    result = bytearray(image)
    for index, row in enumerate(rows):
        if row[1] != 4 or names[rows[row[7]][0]:].split(b'\0', 1)[0].decode() != section: continue
        kept = [image[at:at + 24] for at in range(row[4], row[4] + row[5], 24)
                if struct.unpack_from('<Q', image, at)[0] not in offsets]
        body = b''.join(kept)
        result[row[4]:row[4] + len(body)] = body
        struct.pack_into('<Q', result, shoff + index * 64 + 32, len(body))
    return bytes(result)


def shift_exits(image, start):
    result = bytearray(image)
    base = gpu.section_offset(image, '.nv.info.lepc_anchor')
    body = cubin.sections(image)['.nv.info.lepc_anchor']
    pos = 0
    while pos < len(body):
        fmt, attribute, size = struct.unpack_from('<BBH', body, pos)
        pos += 4
        if fmt != 4: continue
        if attribute == 0x1c:
            for at in range(pos, pos + size, 4):
                offset, = struct.unpack_from('<I', body, at)
                struct.pack_into('<I', result, base + at, offset + (16 if offset >= start else 0))
        pos += size
    return bytes(result)


def emulator_image(image, base=BASE):
    sections = cubin.text_sections(image)
    caller = sections['.text.lepc_anchor']
    positions = {'.text.lepc_anchor': 0, '.text.anchor': len(caller)}
    code = bytearray(caller + sections['.text.anchor'])
    arch = cubin.elf_arch(image)
    for r in cubin.relocation_metadata(image):
        if r['section'] not in positions: continue
        if r['type'] not in (56, 57) or r['symbol_section'] not in positions:
            raise ValueError(f'unsupported LEPC fixture relocation {r}')
        at = positions[r['section']] + r['offset']
        value = base + positions[r['symbol_section']] + r['value'] + r['addend']
        d = pydecode.decode(arch, code[at:at + 16])
        fields = {n:v for n,v in d.env.items() if isinstance(n, str) and (n in d.klass.operand_types or '@' in n)}
        fields['Sb'] = (value >> (32 if r['type'] == 57 else 0)) & 0xffffffff
        replacement = word(arch, d.klass.name, **fields)
        old = int.from_bytes(code[at:at + 16], 'little')
        code[at:at + 16] = ((replacement & gpu.ENCODING) | (old & ~gpu.ENCODING)).to_bytes(16, 'little')
    rows, _, names = code_address.headers(image)
    index = next(i for i, row in enumerate(rows) if names[row[0]:].split(b'\0', 1)[0] == b'.text.lepc_anchor')
    result = bytearray(image)
    shoff, = struct.unpack_from('<Q', image, 0x28)
    struct.pack_into('<QQ', result, shoff + index * 64 + 24, len(result), len(code))
    result.extend(code)
    return bytes(result)


def fixture(arch, offset, immediate=None, returns=False):
    image = compiled(arch)
    sections = cubin.text_sections(image)
    callee = sections['.text.anchor']
    ret = next(w for w in cubin.words(callee) if pydecode.decode(arch, w).klass.mnemonic == 'RET')
    cls = 'lepc__R_I_R' if immediate is not None else {'SM89':'lepc_', 'SM90':'lepc__RRR'}[arch]
    fields = {} if immediate is None else {'sImm58': immediate}
    code = device_cases.Code(arch)
    for at in range(0, len(callee), 16):
        match at:
            case _ if at == offset: code.emit(cls, Rd=4, **fields)
            case 224: code.raw(int.from_bytes(ret, 'little'))
            case _: code.emit('nop_')
    image = patch(image, '.text.anchor', b''.join(w.to_bytes(16, 'little') for w in code.words))
    visited = [len(sections['.text.lepc_anchor']) + offset]
    if returns:
        relocs = [r for r in cubin.relocation_metadata(image)
                  if r['section'] == '.text.lepc_anchor' and r['symbol'] == 'lepc_anchor']
        lo, hi = sorted(r['offset'] for r in relocs)
        if hi != lo + 16: raise ValueError('unexpected compiler return-address construction')
        caller = bytearray(sections['.text.lepc_anchor'])
        code = device_cases.Code(arch)
        if immediate is None:
            code.emit(cls, Rd=20)
            code.emit('iadd3_imm__RsIR_RIR', Rd=20, Pu=0, Ra=20, Sb=64, Rc='RZ')
            code.emit('iadd3_x_noimm__RRR_RRR', Rd=21, Ra=21, Rb='RZ', Rc='RZ', Pp=0, Pq='PT', **{'Pq@not':1})
            caller[hi + 32:] = caller[hi + 16:-16]
        else:
            code.emit('lepc__R_I_R', Rd=20, sImm58=32)
            code.emit('nop_')
        body = b''.join(w.to_bytes(16, 'little') for w in code.words)
        caller[lo:lo + len(body)] = body
        image = patch(image, '.text.lepc_anchor', caller)
        if immediate is None: image = shift_exits(image, hi + 16)
        image = without_relocations(image, '.text.lepc_anchor', {lo, hi})
        visited.append(lo)
    mode = 'plain' if immediate is None else f'immediate_{immediate}'
    name = f'lepc_{mode}_{offset}' + ('_return' if returns else '')
    return gpu.Fixture(name, image, 'lepc_anchor', bytes(12 * 32),
                       [control.lepc(offset, immediate)] * 32, output_size=8,
                       emulator_image=emulator_image(image), visited=tuple(visited),
                       targets=('LEPC', 'CALL.ABS.NOINC', 'RET.ABS.NODEC'), exit=True,
                       modes=('exact', 'readable'))


def fixtures(arch):
    ordinary = [fixture(arch, at) for at in (0, 16, 64, 128)]
    if arch == 'SM90': ordinary += [fixture(arch, 64, immediate) for immediate in (0, -32, 32)]
    return [*ordinary, fixture(arch, 64, returns=True),
            *([fixture(arch, 64, 0, returns=True)] if arch == 'SM90' else [])]
