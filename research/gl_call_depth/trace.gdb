set debuginfod enabled off
set pagination off
set env __GL_SHADER_DISK_CACHE 0
set env __EGL_VENDOR_LIBRARY_FILENAMES /usr/share/glvnd/egl_vendor.d/10_nvidia.json
init-if-undefined $force_off = 0
init-if-undefined $probe = -1
catch load libnvidia-gpucomp
run
python
import gdb, hashlib, pathlib
pid = gdb.selected_inferior().pid
mapping = next(line for line in open(f'/proc/{pid}/maps') if 'libnvidia-gpucomp' in line)
library = pathlib.Path(mapping.split()[-1])
if hashlib.sha256(library.read_bytes()).hexdigest() != '9bff924b5e0e7b08bc8cd6419587251ca9dd8543f7e9273a9eb353244bf78074':
    raise gdb.GdbError('Offsets require the recorded 595.112.07 gpucomp binary')
gdb.set_convenience_variable('base', int(mapping.split('-')[0], 16))
end
if !$_isvoid($legacy)
  source research/gl_call_depth/legacy.py
else
if $probe < 0
  break *($base+0x3bdca29)
  commands
    silent
    printf "OpenGL configuration +0x8c = %u\n", *(unsigned*)($rbx+0x8c)
    if $force_off
      set *(unsigned*)($rbx+0x8c)=0
    end
    continue
  end
  break *($base+0x3a8db30)
  commands
    silent
    printf "CALL selector input = %u\n", *(unsigned char*)(*(long*)($rdi+8)+0x586)&1
    continue
  end
else
  tbreak *($base+0x3bdeab9)
end
end
continue
if $probe >= 0
  python
import re
inf = gdb.selected_inferior()
seed = int(gdb.parse_and_eval('$probe'))
if seed not in (0, 3, 31, 32, 33, 0xffffffff):
    raise gdb.GdbError('Unexpected seed')
# Match the complete 41-instruction shader through the terminal branch.
def matches():
    for line in open(f'/proc/{pid}/maps'):
        if '[heap]' not in line:
            continue
        lo, hi = [int(x, 16) for x in line.split()[0].split('-')]
        heap = bytes(inf.read_memory(lo, hi-lo))
        for match in re.finditer(bytes.fromhex('44730006'), heap):
            start = match.start() - 0x120
            code = heap[start:start+0x290]
            if hashlib.sha256(code).hexdigest() == '0672c7df169c079b11d60988edb227de486237fadb0cf0ddeca14f33427d0ddf':
                yield lo + start, code

(address, code), = matches()
# Replace POPC by BMOV. Retain the destination and scoreboards, allow 15 cycles.
selector = 26 if seed == 0xffffffff else 29
for offset in (0xb0, 0x170, 0x1d0, 0x230):
    word = int.from_bytes(code[offset:offset+16], 'little')
    assert word & 0xfff == 0x309
    read = (word >> 105 << 105) | (15 << 105) | (selector << 24) | (word & 0xff0000) | 0x7355
    inf.write_memory(address + offset, read.to_bytes(16, 'little'))
if seed and selector == 29:
    # CS2R R4, SRZ initializes the bounds fallback. All 32 lanes load valid data instead.
    write = 0x3ffde0000000000000000001d007956 | (seed << 32)
    inf.write_memory(address + 0x20, write.to_bytes(16, 'little'))
  end
  continue
end
