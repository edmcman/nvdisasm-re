# LEPC (2026-12-15, issue #143)

Plain LEPC writes the current instruction's absolute address. SM90's immediate
form writes the next instruction's address plus the signed 58-bit immediate,
modulo 2^64. Both write a 64-bit GPR pair and honor the execution predicate.

`SM89.json`, `SM90-plain.json` and `SM90-immediate.json` retain the raw generated
observations, exact words, device identities and independently relocated code
anchors. The observations cover 36 SM89 scenarios and 288 SM90 scenarios, including
both predicate polarities, disabled writes, two destination pairs, RZ, three logical
instruction addresses and seven immediates. Logical addresses are emulator test
coordinates; `code_address.instruction` is the actual GPU instruction address.
Raw register values have not been translated to those logical coordinates.

`tests/harness/code_address.py` adds an `R_CUDA_64` (type 2) relocation of the
kernel symbol into constant bank 2. The wrapper captures that address independently
of LEPC. Regression comparison translates only enabled LEPC destinations between
the real and logical code bases; discovery preserves raw values and the anchor.

The whole-kernel fixtures in `tests/harness/lepc.py` provide a second anchor.
`tests/kernels/lepc.ptx` is separately compiled and linked with preserved
relocations: types 56/57 load an absolute function pointer and return address.
The compiler emits `CALL.ABS.NOINC`/`RET.ABS.NODEC`; the fixture replaces the
callee's constant with synthetic LEPC at offsets 0, 16, 64 and 128. All 32 lanes
return LEPC minus the independently relocated callee pointer. Return-construction
fixtures replace the caller's relocated return address with LEPC and a carry-aware
addition (plain), or immediate LEPC. Both still return through the compiler's call.
The emulator fixture resolves just these code relocations and places the two text
sections into its existing single code image. This adds no production ELF linker.

The default whole-program ptxas mode uses relative function pointers and
`CALL.REL`; those values cannot establish an absolute code address. The
2026-10-14 probe had no retained fixture and left this assumption unverified;
the independent anchors above supersede it. Separate compilation is essential here;
`-pic=false` on a whole-program compile alone still produced relative calls.

Compiler identities are in `toolchain.json` (CUDA 13.0.88). The generated runner's
cubins and patched LEPC words are synthetic, not evidence that ptxas emits LEPC.
SM90 nvlink warns that `--preserve-relocs` is not fully implemented; these fixtures
check the specific code relocation types and symbols, and they passed on hardware.
No hardware claim is made for SM75/80/86 or SM100 and later.

Reproduce the observations with autocase candidates:

```python
from tests.harness import autocases, device_cases
cases = autocases.generate("SM90", "lepc__R_I_R", {}, discovery=True)
observations = device_cases.observe(cases)
```

Run shared-case and whole-kernel hardware regressions on each matching GPU:

```sh
nice uv run pytest -m gpu --require-gpu --family control
nice uv run python -m tests.observe control --fixture lepc --diff
```

The local device is SM89. SM90 observations used GPU 0 (H100 NVL) on `bayer`,
from an isolated source snapshot; its existing checkout was left intact.
