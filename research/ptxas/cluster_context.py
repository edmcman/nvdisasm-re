"""Check the cluster-barrier save/restore protocol in CUDA ELF images inside libcuda."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import sys

from sass.decode import cubin, pydecode


def images(data):
    starts = [m.start() for m in re.finditer(rb"\x7fELF\x02\x01\x01A\x08.{9}\xbe\x00", data, re.S)]
    for start, end in zip(starts, starts[1:] + [len(data)]):
        image = data[start:end]
        if image[49] >= 90: yield start, image


def protocol(image):
    arch = cubin.elf_arch(image)
    for name, code in cubin.text_sections(image).items():
        for pc in range(0, len(code) - 15, 16):
            # Opcode bits 91 and 11:0, independent of guard and register.
            if code[pc] != 0xc7 or code[pc+1] & 15 not in (3, 5, 9, 13) or not code[pc+11] & 8:
                continue
            def at(delta):
                offset = pc + 16 * delta
                return pydecode.decode(arch, code[offset:offset + 16]).text
            op = at(0)
            if op.startswith("UCGABAR_"):
                guard = {
                    ("save", "UCGABAR_ARV.SYNCALL"): -3, ("save", "UCGABAR_WAIT"): -4,
                    ("restore", "UCGABAR_ARV.SYNCALL"): -7, ("restore", "UCGABAR_WAIT"): -3,
                }[name.split("_")[-1], op]
                assert at(guard) == "S2R R4, SR_GpcLocalCgaId"
                assert at(guard + 1) == "LOP3.LUT P4, RZ, R4, 0x80000000, RZ, 0xc0, !PT"
                assert at(guard + 2).startswith("@!P4 BRA.U ")
            match op:
                case "UCGABAR_ARV.SYNCALL" | "UCGABAR_WAIT": pass
                case "__HIR0X1F2 UR7":
                    assert at(-1) == "UCGABAR_WAIT"
                    assert at(1) == "MOV R8, UR7"
                    assert at(4) == "@P0 STG.E [RZ.U32+UR4+0x17c], R8"
                case "__HIR0X1F3 UR7":
                    assert at(-2) == "LDG.E R8, [RZ.U32+UR4+0x17c]"
                    assert at(-1) == "R2UR UR7, R8"
                    assert at(1) == "BPT.DRAIN"
                    assert at(2) == "UCGABAR_ARV.SYNCALL"
                case _: raise ValueError((arch, name, hex(pc), op))
            yield name, pc, op


def main(path):
    data = Path(path).read_bytes()
    print(sha256(data).hexdigest(), path)
    counts = Counter()
    for start, image in images(data):
        rows = list(protocol(image))
        if not rows: continue
        target = image[49]
        print(f"SM{target} ELF {start:#x}", *(f"{name}+{pc:#x} {op}" for name, pc, op in rows))
        assert [(name.split('_')[-1], op) for name, _, op in rows] == [
            ("save", "UCGABAR_ARV.SYNCALL"), ("save", "UCGABAR_WAIT"), ("save", "__HIR0X1F2 UR7"),
            ("restore", "__HIR0X1F3 UR7"), ("restore", "UCGABAR_ARV.SYNCALL"), ("restore", "UCGABAR_WAIT")]
        counts[target] += 1
    if not counts: raise ValueError("no cluster save/restore pairs found")
    print("Matched pairs by SM:", dict(counts))


if __name__ == "__main__":
    main(sys.argv[1])
