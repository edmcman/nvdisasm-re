"""Run with nice uv run python -m research.vine_call_depth ../vine-corpus/artifacts."""
import hashlib
import sys
from collections import Counter
from pathlib import Path

from sass.decode import cubin


def inspect(body):
    sites = {0x343, 0x943, 0xb43, 0x344, 0x944, 0x950}
    offsets = [i for i in range(0, len(body) - 15, 16)
               if body[i] in (0x43, 0x44, 0x50) and not body[i + 10] & 0x40
               and int.from_bytes(body[i:i+2], 'little') & 0xfff in sites]
    if not offsets:
        return 0
    # SM80/89 BMOV state selectors occupy bits 24..29. API_CALL_DEPTH is 29.
    assert not any(body[i] in (0x55, 0x56) and body[i+3] & 63 == 29
                   for i in range(0, len(body) - 15, 16))
    *calls, ret = offsets
    assert body[ret:ret+2] == b'\x50\x79'
    assert int.from_bytes(body[ret+4:ret+10], 'little') == 32
    targets = set()
    for pc in calls:
        assert body[pc:pc+2] == b'\x44\x79'
        assert body[pc-16:pc-14] == b'\x4e\x73' and body[pc-14] == body[ret+3]
        targets.add(pc + 16 + int.from_bytes(body[pc+4:pc+10], 'little', signed=True))
    assert len(targets) == 1 and calls[-1] < targets.pop() < ret
    return len(calls)


def scan(root):
    seen = set()
    counts = Counter()
    for path in root.rglob('*.cubin'):
        data = path.read_bytes()
        key = hashlib.sha256(data).digest()
        if key in seen:
            continue
        seen.add(key)
        for name, body in cubin.text_sections(data).items():
            if calls := inspect(body):
                print(path, name, calls)
                counts[cubin.elf_arch(data), calls] += 1
    print(len(seen), counts)


if __name__ == '__main__':
    scan(Path(sys.argv[1]))
