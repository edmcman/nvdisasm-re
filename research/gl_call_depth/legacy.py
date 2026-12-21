"""GDB instrumentation for legacy.cpp, loaded by trace.gdb."""
import hashlib
import re

import gdb

# SM89 compiler output from the initial return-address MOV through the terminal BRA.
CHAINS = {
    31: '0a6fc11ae0a3ea352a4a118abe189c98d24a7096140b27420cebe009056f7cdb',
    32: '299fbe074697bed26df5dae31e8c0d5527e69c33e8d7cc6fef6eafdbb2ab84d7',
    33: '65f0392b8644a0e195b7ede26c64c09606adb048f1b090c322dcd75c0ded855f',
    34: '29271ea104e553ecb1f2a1aede9f51d79aa4be4f317ca2ec4c6502d427fb6b23',
    64: 'dfe7607d050b2611bfb2636b50ef3c01751344d70329cddcea0c2fdec17271e1',
}


def chain(heap, start):
    pc = start
    for depth in range(1, max(CHAINS) + 1):
        dst = pc + 16 + int.from_bytes(heap[pc+4:pc+10], 'little', signed=True)
        if heap[dst+32:dst+34] != b'\x44\x79':
            if hashlib.sha256(heap[start-16:pc+192]).hexdigest() == CHAINS.get(depth):
                yield depth, pc, dst
            break
        pc = dst + 32


class Capture(gdb.Breakpoint):
    def stop(self):
        mode = gdb.parse_and_eval('$legacy').string()
        assert mode in ('depth', 'active', 'paired', 'nodec')
        inf = gdb.selected_inferior()
        mapping = next(line for line in open(f'/proc/{inf.pid}/maps') if '[heap]' in line)
        lo, hi = (int(x, 16) for x in mapping.split()[0].split('-'))
        heap = bytes(inf.read_memory(lo, hi-lo))

        def read(offset, rd, selector):
            word = 0x3fe1e00000000000000000000007355 | selector << 24 | rd << 16
            inf.write_memory(lo + offset, word.to_bytes(16, 'little'))

        for m in re.finditer(bytes.fromhex('44790000300000000000800300ea0f00'), heap):
            start = m.start()
            for depth, pc, dst in chain(heap, start):
                print(f'{mode}: {depth} nested calls')
                # Green reports the deepest BMOV, alpha the post-return depth.
                p = heap.index(bytes.fromhex('247601ff00098000'), dst, dst+64)
                read(p, 1, 26 if mode == 'active' else 29)
                inf.write_memory(lo + dst + 48, bytes.fromhex('45720100010000000010200000e21f00'))
                read(start + 16, 0, 29)
                inf.write_memory(lo + start + 32, bytes.fromhex('45720300000000000010200000e21f00'))
                if mode in ('paired', 'nodec'):
                    for site in ([pc, dst + 80] if mode == 'paired' else [dst + 80]):
                        inf.write_memory(lo + site + 10, bytes([heap[site + 10] | 64]))
        return False


Capture('*($base+0x3bdeab9)')
