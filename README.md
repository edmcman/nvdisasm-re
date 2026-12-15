# nvdisasm-re

[![opcode semantics](https://img.shields.io/endpoint?url=https%3A%2F%2Fraw.githubusercontent.com%2Fedmcman%2Fnvdisasm-re%2Fmain%2Fprocessor%2FSASS%2Fsemantics%2Fbadge.json)](https://raw.githack.com/edmcman/nvdisasm-re/main/processor/SASS/semantics/coverage.html)
[![CI](https://github.com/edmcman/nvdisasm-re/actions/workflows/ci.yml/badge.svg)](https://github.com/edmcman/nvdisasm-re/actions/workflows/ci.yml)

Reverse engineering NVIDIA's `nvdisasm` (CUDA 13.4) to recover how it models SASS instructions,
and building on that a SASS assembler, disassembler, and Ghidra processor with instruction semantics.

`nvdisasm` doesn't hard-code instruction knowledge: it embeds an encrypted, compressed
**machine description** per GPU architecture. This repo extracts them and derives a
per-instruction table of operand semantics (registers read and written, register spans,
pipes, latencies). The results for CUDA 13.4 are committed, so you can browse them without
running anything, in `src/sass/md/data/`:

```
SM80/md/FFMA.txt               every md CLASS definition for FFMA
SM80/semantics/FFMA.json       operand semantics for those classes
SM80/latencies.txt             connectors, operation sets, latency tables
SM80/patterns.txt              a tiny pattern file (JUMP_UNCOND: BRA)
```

[`docs/machine-descriptions.md`](docs/machine-descriptions.md) describes the embedded blobs,
the `src/sass/md/data/` layout and JSON format, and how to re-extract them.

The machine descriptions are complete enough to decode instructions. `src/sass/` turns them
into an assembler and two disassemblers, checked against `nvdisasm` itself. Install with `uv sync`.

## Using `sass` as a library

The `sass` package installs from git like any other dependency; the wheel carries the machine
descriptions, and needs no CUDA tools, Ghidra or GPU:

```sh
uv add git+https://github.com/edmcman/nvdisasm-re --tag v0.1.0
```

To install the current default branch instead, omit `--tag v0.1.0`.
Release tags are published from `main` after the release PR merges and CI passes.

It caches derived data (decode tables, `nvdisasm` results) in `$SASS_CACHE`, else `.cache/` in a
checkout, else `$XDG_CACHE_HOME/sass` (`~/.cache/sass`). Lifting every instruction of a cubin
to semantics ([`examples/lift_cubin.py`](examples/lift_cubin.py)):

```python
import sys
from pathlib import Path
from sass.decode import cubin, pydecode
from sass.semantics import lifter, ordered

data = Path(sys.argv[1]).read_bytes()
arch = cubin.elf_arch(data)
for name, body in cubin.text_sections(data).items():
    print(arch, name)
    for addr, word in enumerate(cubin.words(body)):
        addr *= 16
        try: sem = lifter.lift(arch, word, addr)
        except pydecode.NoMatch as e: print(f"  {addr:#06x} undecodable: {e}"); continue
        print(f"  {addr:#06x} {sem.text:40} {sem.status} {sem.reason}")
        if sem.body is not None:
            for statement in ordered.linearize(sem.body): print(f"      {statement}")
```

On [`examples/assembler/write_value.sass`](examples/assembler/write_value.sass) (`sass-assemble` it to a cubin first):

```
SM89 .text.write_value
  0x0000 MOV R1, c[0x0][0x28]                     native
      ...
      ReadMemory(target=q0, space='cbank', address=0x28:64)
      Move(target=q1, value=q0)
      WriteRegister(location=('R', 1, 1), value=q1)
  ...
  0x0050 STG.E [R2.64], R5                        native
      ...
      WriteMemory(space='ram', address=q2, value=q4)
  0x0060 EXIT                                     native
      ...
      Transfer(kind='return', target=0x0:64)
```

`sem.status` is `native` when the instruction has modelled semantics and `opaque` otherwise
(`sem.reason` says why). [`examples/assemble_and_lift.py`](examples/assemble_and_lift.py) goes
from SASS text to a word, nvdisasm's text and the lifted IR, and
[`examples/evaluate.py`](examples/evaluate.py) runs a lifted instruction on concrete registers
(`sass.semantics.evaluate`). The Ghidra processor and the test suite need a checkout.

Whole kernels run on the native emulator, which compiles each kernel's lifted semantics to C++
(`sass.emulate`, a C++20 compiler on `PATH`; [`docs/emulation.md`](docs/emulation.md)):
[`examples/emulator/`](examples/emulator) has three examples: `run_kernel.py` launches one over
4096 threads, `trace_kernel.py` prints each step's register writes and the outputs, and
`equivalence.py` compares kernels thread by thread on the same launches, and `show_cpp.py`
prints the C++ the emulator compiles for a kernel (all three run the kernels of
its `times3.sass`, assembled without CUDA tools).

### Generate and replay kernel inputs

Given a cubin or assembler source and launch dimensions, `sass-discover` generates inputs
on the CPU and verifies each case by replaying it. For example, generate three launches
of the same kernel with different seeds and replay the saved cases:

```sh
uv run sass-discover examples/emulator/times3.sass --kernel times3 --grid 2 --block 32 --seed 42 --count 3 -o cases.jsonl
uv run sass-discover examples/emulator/times3.sass --replay cases.jsonl
```

See [input discovery](docs/emulation.md#dynamic-input-discovery) for argument hints,
memory limits, the Python API and the limits of synthetic inputs.

## Assembler (`src/sass/assemble/`)

Assemble nvdisasm-style SASS into raw code or native CUDA cubins, with labels,
explicit scheduling controls, parameters, shared memory, constants, and multiple kernels:

```sh
uv run sass-assemble examples/assembler/write_value.sass -o write_value.cubin
uv run sass-assemble --format raw --arch SM89 code.sass -o code.bin
```

Assembly needs no CUDA tools. Raw output supports every committed machine description;
cubin output supports established ABI profiles (SM107 is raw-only). Native execution
is verified on SM89. See [`docs/assembling.md`](docs/assembling.md) for syntax, the
Python API, scheduling responsibilities, and architecture-specific limits.

## Reference decoder (`src/sass/decode/pydecode.py`)

A pure-Python decoder that reproduces `nvdisasm`'s text exactly:

```sh
uv run sass-decode kernel.cubin                               # arch from the ELF header, every .text.* section
uv run sass-decode --arch SM89 code.bin                       # raw instruction binary
uv run sass-decode --arch SM89 0278050004000000000f000000e20f00 47790000f02700000000800300ea0f00
```

```
        /*0000*/  MOV R5, 0x4 ;                                                /* 0278050004000000000f000000e20f00 */
        /*0010*/  BRA 0x2810 ;                                                 /* 47790000f02700000000800300ea0f00 */
```

It runs on the committed `src/sass/md/data/` files with no dependencies. `--float-hex` prints float
immediates as raw bits, the way the Ghidra decoder does. From Python:

```python
from sass.decode import pydecode
d = pydecode.decode("SM89", bytes.fromhex("247210ffff00000002008e0700e40f10"), addr=0)
d.text        # 'IMAD.MOV.U32 R16, RZ, RZ, R2.reuse'
d.klass.name  # 'imad_pseudo__RRR_RRR' (the md CLASS that matched)
d.env         # decoded field values, e.g. d.env["Rd"] == 16
```

`sass.provenance.evidence("SM89", word)` says which evidence ran a word's class and modifier form,
e.g. `{"gpu": {"SM89", "SM90"}, "reference": {"SM89"}}`, from the committed
`processor/SASS/semantics/evidence.json`; the wheel leaves it out (85 MB), so outside a checkout
point `$SASS_EVIDENCE` at a copy.
Words that don't decode raise `pydecode.NoMatch`. The rules it implements (how classes are
matched, which md conventions `nvdisasm` honours, and its printing quirks) are listed in
[`docs/decoding.md`](docs/decoding.md).

## Ghidra processor (`processor/SASS/`)

Build and install with Python 3 and a working Ghidra installation. The full test suite uses Ghidra 12.2 (Java 25); release archives also receive cursory SM89 import, disassembly and kernel-argument analysis checks on Ghidra 12.0.4 and 12.1.4 (Java 21). These checks do not comprehensively verify compatibility with those versions.
The generator uses the committed `src/sass/md/data/` descriptions.

Download `sass-extension.zip` from the [latest release](https://github.com/edmcman/nvdisasm-re/releases/latest)
and follow the [Ghidra extension guide](docs/ghidra-extension.md) for supported versions, installation,
updates, importing cubins, and coverage. The guide is self-contained: the release ships it inside the
ZIP as `README.md` at the archive root.

To install a branch build, open the [languages workflow](https://github.com/edmcman/nvdisasm-re/actions/workflows/languages.yml) on GitHub and select a successful run for the branch and commit you want. Under **Artifacts**, download **sass-extension.zip** and select that ZIP directly in Ghidra's extension manager. Every branch push starts a build, including documentation-only pushes. A newer push to the same branch can cancel a build in progress, so superseded commits may have no artifact.

To build and install from source instead:

1. From the repository root, set your Ghidra installation path and build the languages
   for every architecture:

   ```sh
   export GHIDRA_INSTALL_DIR=/path/to/ghidra_12.2_PUBLIC
   uv run sass-build-languages
   ```

   To build only selected architectures, pass them as arguments, for example
   `uv run sass-build-languages SM89 SM90`; `--fp exact` or `--fp readable` builds
   one floating-point variant (default: both). Detailed semantic coverage is opt-in
   with `--coverage`; normal builds write only the small runtime calling-convention
   manifest. The SLEIGH compiler defaults to Ghidra's `support/sleigh` launcher
   (`support/sleigh.bat` on Windows); pass `--sleigh /path/to/sleigh` (or `sleigh.exe`)
   to use another.

2. Close Ghidra and copy the complete processor module into its installation:

   ```sh
   cp -a processor/SASS "$GHIDRA_INSTALL_DIR/Ghidra/Processors/"
   ```

   When updating, replace the installed `SASS` directory with the newly built module.
   Keep `.sla`, `.slaspec`, `sass_common.sinc`, all `.pspec` files, `sass.cspec`, and
   `sass.ldefs` from the same build together. Mixing versions can fail at import with
   `Unknown register: R1`.
   Include `SASS/lib/SASS.jar`, which the normal build generates.

3. Restart Ghidra and import a `.cubin` (extract one from a fat binary with
   `cuobjdump -xelf`). The **CUDA Cubin** loader uses Ghidra's ELF importer and picks the language
   `SASS:LE:64:smXX` from the ELF header. Each architecture also has a
   `smXX_readable` variant, which writes floating-point arithmetic as the plain
   formula (`a f* b f+ c`), ignoring rounding modes, denormal flushing, fused
   rounding and NaN/signed-zero selection; choose it in the import dialog's
   Language field. The default variant computes hardware-exact results.

   Every cubin section has address 0, so the loader places each allocated section
   (`.text.<kernel>`, `.nv.constant0.<kernel>`, ...) at its own `ram` address,
   in section order. A kernel's addresses are therefore offset from nvdisasm's, which
   start each kernel at 0. Reimport programs imported before 2026-11-20 to get this
   layout. Older imports fail on most real kernels with
   `Address Overflow in subtract`, or put all but one kernel in overlay spaces.

   Constant bank 0 has automatic labels for known launch fields (`blockDim_x/y/z`,
   `local_stack_base`, generic address window bases), known default global-memory
   descriptor slots, and `kernel_arguments` at the ABI argument base. The argument
   region defaults to a 4 KiB byte array during **CUDA Cubin** import, before
   analysis. Interior offsets display relative to `kernel_arguments` (for example,
   `[16]` for byte offset `0x10`); individual arguments depend on the kernel. The bank
   is uninitialized, so runtime values remain unknown. SM107's layout is unresolved
   and receives no labels. Reimport existing programs to receive the new labels.

   Thread and block coordinates appear as `threadIdx_x/y/z` and `blockIdx_x/y/z`
   in the decompiler. They are marked as global register state, removing Ghidra's
   unexplained-input `in_` prefix. Original `SR_TID.X/Y/Z` and `SR_CTAID.X/Y/Z`
   names remain aliases for register access and emulation.

   Automatic analysis enables **SASS Kernel Arguments**. It reads each kernel's
   `.nv.info` parameter offsets and sizes and creates function parameters in
   constant bank 0. The decompiler then shows `arg_0`, `arg_1`, etc. in the
   signature and body. Names and types absent from the metadata remain unknown;
   user-edited signatures are preserved. After installing the analyzer, restart
   Ghidra and analyze an existing program to populate its arguments.

Semantics, their coverage and their limits are documented in
[`docs/semantics.md`](docs/semantics.md); generator details and Ghidra quirks in
[`docs/sleigh.md`](docs/sleigh.md).

### Publish a Ghidra extension release

In GitHub's Releases UI, publish a stable release or prerelease using a tag whose commit includes the updated `languages` workflow. GitHub must allow asset uploads after publication, so immutable releases must be disabled for this workflow. [GitHub release asset rules](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository#editing-a-release)

The publication event builds the tagged commit and attaches `sass-extension.zip` after all compatibility checks pass. Leave that asset name available when publishing. The upload fails if the release already has an asset with that name. [GitHub release events](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#release)

## Development

[`AGENTS.md`](AGENTS.md) maps the source tree and the workflow for adding semantics;
[`tests/README.md`](tests/README.md) describes the tests (`uv run pytest`, plus Ghidra and GPU
markers). Reverse-engineering findings live in [`docs/`](docs/): the `nvdisasm` binary
([`nvdisasm-binary.md`](docs/nvdisasm-binary.md)), hardware-established behavior
([`hardware-facts.md`](docs/hardware-facts.md)), the test harness ([`testing.md`](docs/testing.md))
and open questions ([`open.md`](docs/open.md)).

## Disclaimer

Independent interoperability research. Not affiliated with or endorsed by NVIDIA. The
contents of `src/sass/md/data/` are derived from NVIDIA's `nvdisasm` binary.
