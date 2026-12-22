"""Minimal CUDA ELF (cubin) reader: sections, target SM, and the code of each kernel."""
import struct
from enum import IntEnum

class Relocation(IntEnum):
    ABS32_LO_32 = 56
    ABS32_HI_32 = 57
    ABS47_34 = 58
    ABS55_16_34 = 75

def is_elf(data): return data[:4] == b"\x7fELF"

def string(table, offset, where):
    end = table.find(b'\0', offset)
    if end < 0:
        raise ValueError(f'{where}: invalid string offset or missing terminator at {offset}')
    try:
        return table[offset:end].decode()
    except UnicodeDecodeError as error:
        raise ValueError(f'{where}: invalid UTF-8 at string offset {offset}') from error


def headers(data):
    if len(data) < 64: raise ValueError('truncated ELF header')
    shoff, = struct.unpack_from('<Q', data, 0x28)
    stride, count, index = struct.unpack_from('<HHH', data, 0x3a)
    if stride < 64 or shoff + count * stride > len(data) or index >= count:
        raise ValueError('invalid ELF section header table')
    rows = [struct.unpack_from('<IIQQQQIIQQ', data, shoff + i * stride) for i in range(count)]
    names = rows[index]
    if names[1] != 3 or names[4] + names[5] > len(data):
        raise ValueError('invalid section name string table')
    table = data[names[4]:names[4]+names[5]]
    return [(string(table, row[0], f'section {i}'), row) for i, row in enumerate(rows)]


def is_debug_section(name):
    return name.startswith(('.debug_', '.nv_debug_', '.zdebug_'))


def sections(data):
    return {name: data[h[4]:h[4]+h[5]] for name, h in headers(data) if h[1] != 8}

# Targets nvdisasm decodes with another architecture's md (arch_family_name; docs/nvdisasm-binary.md).
ALIASES = {"SM87": "SM86", "SM88": "SM86", "SM110": "SM101", "SM121": "SM120"}

def elf_arch(data):
    """The md architecture for the target in e_flags (low byte in ELF ABI v7, bits 8-15 from v8)."""
    flags, = struct.unpack_from("<I", data, 0x30)
    sm = f"SM{(flags >> 8 if data[8] >= 8 else flags) & 0xff}"
    return ALIASES.get(sm, sm)

def text_sections(data):
    return {name: body for name, body in sections(data).items() if name.startswith(".text.")}

def words(body):
    return [body[i:i + 16] for i in range(0, len(body) - 15, 16)]

def text_words(data):
    for body in text_sections(data).values(): yield from words(body)

def info_records(body):
    """CUDA ELF attribute records (inline byte/halfword or length-prefixed data)."""
    pos=0
    while pos<len(body):
        if pos+4>len(body):raise ValueError('truncated CUDA attribute header')
        fmt,attribute,value=struct.unpack_from('<BBH',body,pos);pos+=4
        if fmt==4:
            if pos+value>len(body):raise ValueError('truncated CUDA attribute payload')
            payload=body[pos:pos+value];pos+=value
        elif fmt in (1,2,3):payload=value.to_bytes(2,'little')
        else:raise ValueError(f'unknown CUDA attribute format {fmt}')
        yield attribute,payload

def linked_code(image, entry, relocations, base):
    pending = [entry]
    offsets = {entry: 0}
    code = bytearray(image[entry])
    for section in pending:
        for r in relocations:
            if r['section'] != section: continue
            offset, kind, target = r['offset'], r['type'], r['symbol_section']
            where = f"{section}+{offset:#x}: relocation {kind} for {r['symbol'] or target}"
            if offset % 16 or offset + 16 > len(image[section]):
                raise ValueError(f"{where}: invalid instruction offset")
            if kind not in tuple(Relocation):
                raise ValueError(f"{where}: unsupported code relocation")
            if r['symbol'] == '__assertfail' and kind in (Relocation.ABS47_34, Relocation.ABS55_16_34) and not r['addend']:
                if r['undefined']: continue
            if r['undefined'] or not target.startswith('.text.') or not image.get(target):
                raise ValueError(f"{where}: unresolved code symbol")
            if target not in offsets:
                offsets[target] = len(code)
                pending.append(target)
                code.extend(image[target])
            value = base + offsets[target] + r['value'] + r['addend']
            at = offsets[section] + offset + 4
            match kind:
                case Relocation.ABS32_LO_32: struct.pack_into('<I', code, at, value & 0xffffffff)
                case Relocation.ABS32_HI_32: struct.pack_into('<I', code, at, (value >> 32) & 0xffffffff)
                case Relocation.ABS47_34 | Relocation.ABS55_16_34:
                    fields = ((34, 47),) if kind == Relocation.ABS47_34 else ((16, 8), (34, 47))
                    if value % 16 or not 0 <= value < 1 << (2 + sum(width for _, width in fields)):
                        raise ValueError(f"{where}: invalid call address {value:#x}")
                    start = at - 4
                    word = int.from_bytes(code[start:start + 16], 'little')
                    value >>= 2
                    for bit, width in fields:
                        mask = (1 << width) - 1
                        word = (word & ~(mask << bit)) | ((value & mask) << bit)
                        value >>= width
                    code[start:start + 16] = word.to_bytes(16, 'little')
    for r in relocations:
        if r['section'] in offsets and r['section'] != entry:
            r['code_offset'] = offsets[r['section']] + r['offset']
    return bytes(code)


def assertions(image):
    calls, pointers = set(), set()
    for r in image.get('relocations', ()):
        if r.get('symbol') != '__assertfail' or r.get('addend', 0): continue
        section, offset = r['section'], r['offset']
        if offset < 0: continue
        if r['type'] in (Relocation.ABS47_34, Relocation.ABS55_16_34):
            pc = offset if section == '.text.' + image['name'] else r.get('code_offset', -1)
            if 0 <= pc <= len(image['code'])-16 and pc % 16 == 0: calls.add(pc)
        if r['type'] == 2 and section.startswith('.nv.constant'):
            bank, _, owner = section.removeprefix('.nv.constant').partition('.')
            if not bank.isdecimal() or owner and owner != image['name']: continue
            if offset+8 <= len(image['constants'].get(int(bank), b'')):
                pointers.add((int(bank) << 32) + offset)
    return tuple(sorted(calls)), tuple(sorted(pointers))


def kernel_image(data,name,*,base=0x100000):
    """Kernel text, constants, and parameter layout from its actual cubin metadata."""
    image=sections(data);text=image['.text.'+name];params={};parameter_base=None;size=None
    cluster = None
    for attribute,payload in info_records(image['.nv.info.'+name]):
        if attribute==0x0a:_,parameter_base,size=struct.unpack('<IHH',payload)
        elif attribute==0x3d:cluster=struct.unpack('<III',payload)  # EIATTR_CTA_PER_CLUSTER
        elif attribute==0x17:
            _,ordinal,offset,flags=struct.unpack('<IHHI',payload)
            params[ordinal]=dict(offset=offset,size=flags>>18)
    if parameter_base is None or size is None:raise ValueError('kernel has no parameter-bank metadata')
    if set(params)!=set(range(len(params))):raise ValueError('noncontiguous parameter ordinals')
    if any(p['offset']+p['size']>size for p in params.values()):raise ValueError('parameter outside declared bank range')
    constants={}
    for section,body in image.items():
        if not section.startswith('.nv.constant'):continue
        suffix=section[len('.nv.constant'):];bank,_,owner=suffix.partition('.')
        if not owner or owner==name:constants[int(bank)]=body
    relocations = relocation_metadata(data)
    if base is not None and relocations:
        text = linked_code(image, '.text.' + name, relocations, base)
    register_count = None
    if '.nv.info' in image:
        symbol = next(h[7] & 0xffffff for section, h in headers(data) if section == '.text.' + name)
        if symbol:
            counts = (struct.unpack('<II', payload) for attr, payload in info_records(image['.nv.info']) if attr == 0x2f)
            register_count = next((count for index, count in counts if index == symbol), None)
    return dict(name=name,arch=elf_arch(data),code=text,constants=constants,
                **(dict(cluster=cluster) if cluster is not None else {}),
                **(dict(register_count=register_count) if register_count is not None else {}),
                parameter_base=parameter_base,parameter_size=size,parameters=[params[i] for i in range(len(params))],
                relocations=relocations, **(dict(address=base) if base not in (None, 0x100000) else {}))


def relocation_metadata(data):
    """Read ELF64 symbol references without applying relocations or linking code."""
    rows = headers(data)
    # nvdisasm uses one file-wide table. nvcc -G can link relocations to .debug_line.
    symbols = next((h for _, h in reversed(rows) if h[1] in (2, 11) and h[5]), None)
    result = []
    for name, h in rows:
        if h[1] not in (4, 9): continue
        if not 0 < h[7] < len(rows):
            raise ValueError(f'{name}: invalid relocation target sh_info {h[7]}')
        target, section = rows[h[7]]
        debug = is_debug_section(target) and not section[2] & 6
        try:
            records = list(relocation_entries(data, rows, h, target, symbols))
        except ValueError as error:
            if debug:
                continue
            raise ValueError(f'{name} for {target}: {error}') from error
        result.extend(records)
    return result


def relocation_entries(data, rows, h, target, symbols):
    def entries(header, size):
        start, length = header[4:6]
        if header[9] != size or length % size or start + length > len(data):
            raise ValueError(f'invalid table extent or entry size (expected {size})')
        return range(start, start + length, size)

    if symbols is None: raise ValueError('missing symbol table')
    link = symbols[6]
    if link >= len(rows) or rows[link][1][1] != 3:
        raise ValueError(f'symbol table sh_link {link} does not identify a string table')
    strings = rows[link][1]
    if strings[4] + strings[5] > len(data): raise ValueError('truncated symbol string table')
    table = data[strings[4]:strings[4]+strings[5]]
    positions = entries(symbols, 24)
    for pos in entries(h, 24 if h[1] == 4 else 16):
        offset, info = struct.unpack_from('<QQ', data, pos)
        index = info >> 32
        if index >= len(positions): raise ValueError(f'invalid symbol index {index}')
        name, _, _, section, value, size = struct.unpack_from('<IBBHQQ', data, positions[index])
        if len(rows) <= section < 0xff00: raise ValueError(f'invalid symbol section {section}')
        yield dict(section=target, offset=offset, type=info & 0xffffffff,
                   symbol=string(table, name, f'symbol {index}'),
                   symbol_section=rows[section][0] if section < len(rows) else '',
                   value=value, size=size, undefined=section == 0,
                   addend=struct.unpack_from('<q', data, pos+16)[0] if h[1] == 4 else 0)
