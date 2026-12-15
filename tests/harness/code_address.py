"""Absolute kernel-symbol relocations for address-sensitive GPU probes."""
import struct


def headers(image):
    offset, = struct.unpack_from('<Q', image, 0x28)
    size, count, strings = struct.unpack_from('<HHH', image, 0x3a)
    rows = [list(struct.unpack_from('<IIQQQQIIQQ', image, offset + i * size)) for i in range(count)]
    names = image[rows[strings][4]:rows[strings][4] + rows[strings][5]]
    return rows, strings, names


def relocate(image, kernels):
    rows, strings, names = headers(image)
    names = bytearray(names)
    sections = {names[r[0]:].split(b'\0', 1)[0].decode(): i for i, r in enumerate(rows)}
    symtab = next(i for i, r in enumerate(rows) if r[1] == 2)
    symbols = rows[symtab]
    strtab = rows[symbols[6]]
    labels = image[strtab[4]:strtab[4] + strtab[5]]
    symbols_by_name = {labels[name:].split(b'\0', 1)[0].decode(): i
                       for i, at in enumerate(range(symbols[4], symbols[4] + symbols[5], symbols[9]))
                       for name, in [struct.unpack_from('<I', image, at)]}
    result = bytearray(image)
    for kernel in kernels:
        name = len(names)
        names.extend(f'.rela.nv.constant2.{kernel}'.encode() + b'\0')
        result.extend(bytes(-len(result) % 8))
        offset = len(result)
        result.extend(struct.pack('<QQq', 0, symbols_by_name[kernel] << 32 | 2, 0))
        rows.append([name, 4, 0, 0, offset, 24, symtab, sections[f'.nv.constant2.{kernel}'], 8, 24])
    rows[strings][4:6] = len(result), len(names)
    result.extend(names)
    result.extend(bytes(-len(result) % 8))
    struct.pack_into('<Q', result, 0x28, len(result))
    struct.pack_into('<H', result, 0x3c, len(rows))
    for row in rows: result.extend(struct.pack('<IIQQQQIIQQ', *row))
    return bytes(result)


def captures(case, names, values, target, raw, arch):
    base = values[-2] | values[-1] << 32
    names, values = names[:-2], values[:-2]
    logical = case.request.get('address', 0x1000)
    anchor = dict(base=base, instruction=base + target, logical=logical)
    if raw: return dict(names=names, values=values, code_address=anchor)
    from tests.harness.device_cases import decoded
    d = decoded(case.request['word'], arch)
    guard = case.request.get('registers', {}).get(f"P{d.env.get('Pg', 7)}", 1 if d.env.get('Pg', 7) == 7 else 0)
    enabled = guard ^ d.env.get(('Pg', 'not'), 0)
    destination = d.env['Rd']
    if enabled and destination != 255:
        low, high = (names.index(f'R{r}') for r in (destination, destination + 1))
        value = ((values[low] | values[high] << 32) - base + logical - target) % (1 << 64)
        values[low], values[high] = value & 0xffffffff, value >> 32
    return dict(names=names, values=values)
