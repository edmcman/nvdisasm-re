"""Generic addressing, from SM89 GPU observation (docs/hardware-facts.md): the shared and local
windows are [base, base + size) with base SR_*WINHI:SR_*WINLO and size SR_*WINSZ; a generic
address inside one is that space's byte at its distance from the base, any other is global."""


def generic(address, shared, local):
    """(space, address) a generic byte address names; shared and local are (base, size) windows."""
    for space, (base, size) in (("shared", shared), ("localmem", local)):
        if base <= address < base + size: return space, address - base
    return "ram", address


def generic32(base, offset=0, uniform=0):
    """LD.noe's generic address: unsigned 32-bit sum, from SM89 GPU probes.

    Adjacent registers are not inputs. Apply the ordinary full-width window
    comparison to this zero-extended address, not to the windows' low words.
    """
    return (base + uniform + offset) % (1 << 32)


def generic_kernel(a, b, c):
    """sem_generic: little-endian bytes of a with byte 1 replaced by b's low byte (ST, ST.U8), read
    back as the word w (LD) and the sign-extended high half h (LD.S16); w ^ h + 3 * w, any space."""
    cell = bytearray(a.to_bytes(4, "little")); cell[1] = b & 0xff
    w = int.from_bytes(cell, "little"); h = int.from_bytes(cell[2:], "little", signed=True) & 0xffffffff
    return ((w ^ h) + 3 * w) & 0xffffffff


def descriptor_neutral(descriptor):
    """Whether an access through 64-bit L2 policy descriptor `descriptor` behaves exactly as without
    one (SM89 GPU: every descriptor with bit 59 clear did). Bit 59 marks the range form, which traps
    for some values; which is unknown, so those are not judged (None)."""
    return None if descriptor >> 59 & 1 else True


def desc_kernel(a, b, c):
    """sem_desc: every access as without its descriptor; w = back = a ^ b, (w ^ c) + 3 * back."""
    v = a ^ b
    return ((v ^ c) + 3 * v) & 0xffffffff


def desc_param_kernel(a, b, c):
    """sem_desc_param, whose descriptor never changes a value: 3a + 1."""
    return (3 * a + 1) & 0xffffffff


def pnz_kernel(a, b, c):
    """sem_pnz with LD's Pnz from c's low bit: a for odd c, else 0."""
    return zero_filled(a, c & 1)


def zero_filled(value, pnz):
    """A load with predicate input Pnz (after its `!`): the value when Pnz is true, else 0 (SM89 GPU:
    nothing is read, so an unmapped address doesn't trap)."""
    return value if pnz else 0


def load_predicate(previous, executes=True):
    """Completed ordinary LDG clears Pu; a predicated-off instruction preserves it.

    SM89 synthetic probes, 2026-10-25, including Pu/Pnz aliases, zero-fill,
    signed narrow and wide loads, and every L2-prefetch hint. This describes
    ordinary completion, not an unknown condition that might set Pu to one.
    """
    return 0 if executes else previous


def constant_address(bank, base, displacement):
    return (bank << 32) + (base + displacement) % (1 << 32)


def constant(data, signed=False):
    """Little-endian constant load, extended to a 32-bit register (or a full 64-bit pair)."""
    return int.from_bytes(data, 'little', signed=signed) & ((1 << max(32,8*len(data))) - 1)


def query(address, ranges, space):
    """Whether a half-open mapped interval contains the address, and its provenance bits (shared and cluster-shared may overlap)."""
    tags = {'global':1,'shared':2,'local':4,'shared_cluster':8}
    found = [name for name, intervals in ranges.items() if any(lo <= address < hi for lo,hi in intervals)]
    if len(found) != 1 and set(found) != {'shared', 'shared_cluster'}:
        raise ValueError('query fixture has ambiguous provenance')
    return int(space in found), sum(tags[name] for name in found)


def uniform_address(base, bits, uniform, offset=0, stride=1):
    return ((base % (1 << bits)) * stride + uniform + offset) % (1 << 64)


def packed_store(data, mask, halves):
    result = bytearray(data)
    for half, words in enumerate(halves):
        source = iter(words)
        for j in range(4 * half, 4 * half + 4):
            if mask & (1 << j):
                result[4*j:4*j+4] = next(source).to_bytes(4, 'little')
    return result.hex()


def packed_load(data, mask, destinations):
    result = {}
    for half, base in enumerate(destinations):
        for j in range(4 * half, 4 * half + 4):
            if mask & (1 << j):
                result[f'R{base}'] = int.from_bytes(data[4*j:4*j+4], 'little')
                base += 1
    return result
