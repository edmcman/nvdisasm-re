# GPU oracle and hardware-established behavior

What GPUs established about SASS behavior, by topic, and the GPU oracle that established it.
Everything here is SM89 unless stated; SM90 results are marked as such. Neither establishes other
architectures: where the semantics cover other architectures, they are inferred from the machine
descriptions, compiler evidence or published models, and carry no hardware verification. How to
run, write and record GPU tests (shared cases, fixtures, probes, evidence) is in
[`tests/README.md`](../tests/README.md); the harness history is in [`docs/testing.md`](testing.md).

Provenance:

| Architecture | Device | Driver / CUDA | Notes |
|---|---|---|---|
| SM89 | NVIDIA GeForce RTX 4070 Laptop GPU | driver 580.178.04, CUDA driver API 13.0 | Every SM89 observation. Runs from 2026-10-29 on initialize CUDA with locally extracted, checksum-verified `libnvidia-compute-580` 580.178.04-1ubuntu1 libraries (the "private driver-library environment"; system packages and the running kernel unchanged). |
| SM90 | NVIDIA H100 NVL (two devices; device ordinal 0 used) | driver 610.57.04 | Runner validation and MUFU cross-check (2026-10-22), LEPC. |
| SM90 | Bayer's H100 NVL | CUDA driver API 13.3 | Memory/atomic/async rerun (2026-12-11). |

Fixture and compiler probes use nvcc/ptxas 13.0.88 (`-O3`, without fast math, unless stated); the
cache-control compiler probes use ptxas 13.4.92; decoding uses nvdisasm 13.4.92. "Discovery"
observations are synthetic autocase encodings run with `device_cases.observe` independently of any
expectation; they earn no verification credit until promoted into an independent reference and an
autocase profile or fixture.

- [The GPU oracle](#the-gpu-oracle)
- [Integer and predicate](#integer-and-predicate)
- [Floating point](#floating-point)
- [Conversions](#conversions)
- [MUFU](#mufu)
- [Tensor cores](#tensor-cores)
- [Memory](#memory)
- [Warps, threads and control flow](#warps-threads-and-control-flow)
- [Encoding](#encoding)
- [Open hardware questions](#open-hardware-questions)

## The GPU oracle

- GPU access works outside the sandbox. Fixture kernels are built with CUDA 13.0.88
  (`/usr/local/cuda` or the dev group's identical wheels).
- Fixtures: `pytest -m gpu --require-gpu` (`test_refs_on_gpu`) compiles the fixture kernels for
  the device's architecture, runs them on the GPU through the CUDA Driver API (ctypes), and
  compares each fixture's vectors (typically 128 random/edge vectors) with its reference.
  `pytest -m ghidra` (`test_fixtures_emulated`) runs the same kernels whole in Ghidra's
  `PcodeEmulator`, checks that the target mnemonics execute, and compares with the same reference
  (no GPU).
- Whole-kernel emulation: `src/sass/decode/cubin.py::kernel_image` reads the actual text, constant
  sections and CUDA parameter metadata. The harness seeds bank-0 launch dimensions,
  metadata-defined pointers and the named TID/CTAID registers, and runs independent threads from
  entry to EXIT with PC bounds and an instruction budget. Scalar fixtures keep shared memory
  thread-private; BSSY/BSYNC are acknowledged for independent scalar loop execution.
- Cooperative fixtures (`Fixture(cooperative=True, block=N)`): one `BlockEmulator` per block, warps
  in lockstep, SHFL/VOTE gathered across lanes, BAR.SYNC as a whole-block barrier; details in
  [`tests/README.md`](../tests/README.md#multi-thread-fixtures).
- Scope: warp collectives, shared memory across BAR.SYNC, MUFU, barrier reductions and the
  cache controls below are hardware-observed. Memory ordering and device calls/returns other than
  the LEPC/`CALL.ABS` fixtures are not hardware-verified. Per-class evidence is derived from the
  tests into `processor/SASS/semantics/evidence.json`.
- SM90: the native assembler launch/ABI smoke test and all 1,024 compiled whole-kernel fixtures
  pass on H100 NVL, including arithmetic/conversions, carry chains, predicates, CX and ordinary
  memory, shared-memory exchange, and warp collectives. These check the executed fixtures, not
  every legal encoding or modifier combination. nvcc 13.0.88 lowers the SM90 scalar IMNMX fixture
  to VIMNMX.U32 and several HADD2/HMUL2/HFMA2 fixtures to HFMA2.MMA; target-execution checks name
  the actual instruction, and the independent expected values are the same as on SM89. The
  constant-move patch must preserve MMA (`hfma2_mma__RRI` on SM90, corresponding to
  `hfma2_mma__RRI_norelu` on SM89): ordinary `hfma2__RRI` changes the instruction class, and a run
  with it established no different NaN rule.
- Native assembler execution (`tests/test_assemble.py::test_native_cubin_on_gpu`): cubins written
  directly by `sass.assemble`, without compiling or patching templates, load and execute.
  Verified: pointer/scalar parameters, multiple entry points including a zero-parameter entry, a
  backward branch loop, initialized constant bank 2, static/dynamic shared-memory accesses with
  BAR.SYNC, and CTAID.Z in a three-dimensional grid. These are executable/ABI checks, not hardware
  evidence for every instruction or other architecture.
- Kernel argument sizes (`tests/test_launch.py::test_aggregate_kernel_gpu`): the fixture runner
  passed 1-, 2-, 3-, 4-, 8-, 12- and 16-byte parameters in one compiled kernel on SM89. A weighted
  checksum of every parameter byte, including embedded zeros and high bits, agreed with the
  independent expected outputs and the equivalent lifted-emulator request for all 32 threads.
  SM89 and SM90 reference-emulator regressions also pass; hardware validation covers SM89.
- Native probe scheduling: variable-latency scheduling must cover constant-source ALU, FCHK and
  DSETP as well as loads. Assigning write/read scoreboards from the md scheduling fields and
  draining them resolves stale-output failures. Relocated VOTEU fixtures need conservative
  producer/consumer scheduling: the scheduling controls of the compiler-selected offsets are
  insufficient after hoisting the predicate producer, and draining scoreboards with
  `WAIT15_END_GROUP` makes the ballot and inverted-ballot fixtures agree with their unchanged
  references on SM90.
- Native probe storage: local storage uses EIATTR_MIN_STACK_SIZE (0x12) and EIATTR_FRAME_SIZE
  (0x11), matching the compiled `sem_local` kernel's 1024-byte records; local addresses include
  `c[0][0x28]`. Constant bank 2 is per-kernel, while bank 3 uses a module-wide `.nv.constant3`
  section, matching ptxas output; `.nv.constant3.kernel` leaves bank-3 inputs unreadable as
  intended data.
- Partial-form planner validation: the generated memory, int_alu, int_simd and fp16 selections
  passed 11,974 hardware-valid shared scenarios on SM89 at default sampling; 1,640 model-only
  scenarios reported explicit exclusions. After the migrated FLO/VABSDIFF4/HADD2 boundary corpora,
  those three families passed 7,999 shared scenarios. This validates the tested words and operand
  rows, including ordinary LDG completion and aligned wide accesses; it does not establish
  unresolved output predicates, concurrent memory ordering or other architectures. The
  [partial-form section](testing.md#partially-native-forms) lists the operand contracts and software
  checks.
- Recorded outputs of the shared GPU suite are in `tests/baseline/gpu_observations/SM89.jsonl`;
  only passing reference-backed cases and fixtures contribute verification evidence. Emulator-only
  exclusions are opaque/error assertions or synthetic/driver-owned launch constants.
- The generated numeric-definition CUDA test passes for all 1,072 discovered signatures, plus
  wide/mixed-argument ABI regressions, across ten architectures and both lowering modes (652
  seconds with competing cold validation work). It checks generated functions against independent
  numeric expectations; it grants no HMMA-instruction hardware evidence.

## Integer and predicate

- PRMT: SASS source order is data A, selector, data B.
- Carry chains: native carry chains include IADD3.X (two predicate inputs), LEA LO/HI/SX32 with
  .X, and IMAD LO/HI/WIDE .X, including uniform aliases. IADD3 Pu/Pv are unary thresholds at
  2^32/2^33; Pu wins aliased outputs. Ordinary negation preserves the 33-bit +1; .X uses complement
  plus predicate inputs. LEA selects its shifted low/high word before modifiers. IMAD HI/WIDE carry
  reports unsigned overflow of the full 64-bit product-plus-addend. Ra/Rb cannot both be modified
  for IADD3/LEA. The carry GPU fixtures (`tests/cases/carry.py`) check patched whole kernels against
  independent integer references and actual Ghidra p-code.
  - Negated IMAD addend (`-Rc`; generated profile `imad_negated` in
    `tests/harness/autocase_profiles.py`): it enters the sum as `~C + 1`, as in IADD3, so
    Pu = product >= C and `-0` always carries. Checked for IMAD.HI/.WIDE U32/S32 and UIMAD.WIDE with
    zero, one, all-ones and sign-bit pair addends.
  - Every IMAD/UIMAD operand form (generated profile `imad_forms`: B and C from register, uniform,
    `c[][]` bank 2, bindless `cx[][]` or immediate, U32/S32, `-C` and `.X` `~C` with both
    carry-ins) follows the same rules. The .HI/.WIDE addend is 64 bits in every form, including
    `cx[][]`, whose md ISRC size describes its header pair rather than the loaded value.
- Plain IMAD has no carry output (patched `imad__RRR_RRR` words): the md gives it no `Pu` field,
  bits 81-83 are `PT` in ptxas output, and nvdisasm prints the same `IMAD.U32` for any value
  there. Hardware treats them as a predicate destination and writes false to `Pk` when they are
  `k` < 7 (checked for P0-P3, U32/S32, plain and negated addend, vectors from {0, 1, 0xffff,
  0x10000, 0x7fffffff, 0x80000000, 0xffffffff} x C in {0, 1, 0xffffffff}), whether or not the low
  sum or the 64-bit product-plus-addend overflows. So `IMAD R0, P0, R1, R2, R3` is not a carry
  form; carries exist only on `.HI`, `.WIDE` and the `.X` forms. The result is lo32(A*B) + C (or
  - C) as usual. The md names these bits `Pu` (83:81, plus `Pp` at 89:87) on the plain IMAD/UIMAD
  classes but marks them `ignore`; the semantics do not model the write. See
  [Encoding](#encoding).
- Uniform datapath twins (generated profiles; shared cases `uniform_plain` in
  `tests/cases/carry.py`): UIADD3 (result, both carry-outs, negated sources), UIMAD (U32/S32),
  UIMAD.WIDE (low, high, carry-out) and USEL (with `!UP`) match their per-thread counterparts on the
  carry vectors, and so do the shared `IDP.4A` register-form cases for all four S8/U8 pairs. The
  uniform `.X` shared cases run on the GPU only narrowly: UIADD3.X, UIMAD.WIDE.X (U32) and
  ULEA.HI.X on the carry vectors with carry-in 1 and no inverted sources; UIMAD.X and ULEA.LO.X
  with one all-zero case each.
- UIADD3.64: 445 autocase observations (together with the descriptor LDG/STG.256 classes,
  [below](#packed-256-bit-ldgstg)) match the references, covering plain and .X, register and signed
  immediate, negated and inverted sources, carry aliases and disabled guards.
- SGXT (shared cases in `tests/cases/int_alu.py` and shared native probes): the width n is B for
  `.C` (clamped to 32) and B & 31 for `.W`; the result keeps A's low n bits and extends them from
  bit n-1 (sign for `.S32`, zero for `.U32`); n = 0 gives 0 and a clamped n = 32 returns A. Checked
  for all four cw/fmt variants on values {0, 1, 0x7f, 0x80, 0xff, 0x7fffffff, 0x80000000,
  0xffffffff, 0xdeadbeef} and widths {0, 1, 2, 7, 8, 15, 16, 30, 31, 32, 33, 63, 0xff, 0xffffffff}
  for register, uniform, immediate and constant sources. It is not a byte select (Ra & 3 indexing a
  byte of Rb).
- ISETP.EX (shared native probes): keeps F false and T true even for equal high words; Pr decides
  equal operands only for the other six comparisons.
- SETP output aliases: Pu wins when Pu and Pv name the same predicate. Inputs are read before
  either result is written; disabled guards preserve the old predicate. Separate-output controls
  distinguished the two results. 18,350 vectors covered ISETP with and without `.EX`, both UISETP
  classes, FSETP, DSETP (including MIN/MAX), and HSETP2 with both lane reductions, varying
  comparisons, boolean operations, predicate inputs, integer signedness, floating
  unordered/constant comparisons and input/output aliases. The semantics write Pv before Pu. SM89
  has no UFSETP class; its shared implementation is supported by inference, not a UFSETP hardware
  observation.
- FLO (fixtures `bfind_s32`/`bfind_shift_s32`): FLO.S32 (plain `FLO`; ptxas emits it for
  `bfind.s32`) searches the complement of a negative source: the highest bit differing from the
  sign, so -1 gives -1 like 0. FLO.U32 searches the value.
- VIADDMNMX (SM90; absent from the SM89 md): the packed S16x2/U16x2 B negation is lane-wise,
  before lane addition and min/max, not a 32-bit negation followed by splitting. Raw H100 probes
  with A=0, B=1, C=0x7fffffff and Pp=PT return 0x0000ffff for both packed formats, through
  register, bank-2 constant and CX sources. The corresponding U32 and S32 forms return 0x7fffffff
  and 0xffffffff.
- I2I.SAT (84 `tests.probe` scenarios, then the shared `i2i_case` cases):
  `I2I.<U8|S8|U16|S16>.S32.SAT` clamps the S32 source to the destination range and writes the
  clamped value as 32 bits: S8/S16 results are sign-extended (`I2I.S8.S32.SAT` of 0x80000000 is
  0xffffff80), U8/U16 zero-extended. Rd's previous value doesn't matter.
- I2IP sub-byte forms: S2/U2 `.28` and S4/U4 `.24` fill the high bits from C unshifted; only H1
  selects C's high half.
- PLOP3 (fixtures in `tests/cases/predicates.py`): with Pu == Pv it writes Pu's value.
- P2R merge into a non-RZ base (44 patched `P2R Rd, PR, R4, mask` fixtures in
  `tests/cases/predicates.py`, bases 0xffffffff and 0xa5a5a5a5, every byte, masks 0, 1, 0x2a,
  0x55, 0x80, 0xff, 0xffffffff, and Rd == Ra): with `k = (mask & 0xff) << 8b`,
  `Rd = (Ra & ~k) | ((PR << 8b) & k)`. Only the masked bits of the selected byte change; the whole
  byte is not replaced. The mask covers all eight bits of that byte; bit 7 has no predicate behind
  it (P7 is PT, but it reads 0), so mask bit 7 clears it. Mask bits above 7 are ignored. The same
  rule holds for every P2R/R2P mask source (53 fixtures: R6, UR6, `c[0x0][0x0]` = blockDim.x with
  blocks of 32/64/128, and CX through the BMSK descriptor wrapper with bit-7-only P2R masks, in and
  out of bounds); CX reads the mask with BMSK's bounded load. UP2UR `.B0` with an immediate mask
  merges into URa the same way (12 fixtures: bases 0xffffffff and 0xa5a5a5a5, the same masks,
  URd == URa). ptxas emitted only RZ bases in every kernel tried and in 17,580 P2Rs of the CUDA
  13.0 libraries' SM89 SASS (cuSPARSE, cuSOLVER, NPP).

## Floating point

### FP32 and FP64

- Exact rounding: FADD/FMUL/FFMA (every rounding mode, FTZ, SAT) and DADD/DMUL/DFMA are exactly
  rounded. Floating comparisons are exact except NaN payload/sign.
- Arithmetic NaN results (814 probe observations: NaN operands of both signs, quiet and
  signaling, in every position and pair, under `-`/`|.|`, .SAT and .FTZ, and invalid operations
  Inf-Inf, 0*Inf):
  - FADD/FMUL/FFMA: always +0x7fffffff, whatever the operands, payloads or modifiers.
  - DADD/DMUL/DFMA: the first NaN register of Rb, Rc, Ra (DADD: Rc before Ra; DMUL: Rb before Ra),
    quieted, with its own sign and payload: `-`/`|.|` on it are ignored (as FRND.F64 and F2F).
    Signaling and quiet NaNs have no priority over each other. Without a NaN operand an invalid
    operation gives 0xfff8000000000000.
  - .SAT turns any NaN result into +0.
- Source `|x|` and `-x`: pure sign-bit operations, absolute value before negation.
  - DADD/DMUL/DFMA (every operand form and modifier tuple, 64,022 shared-case scenarios): applied
    before exact rounding, so `-|+0|` is -0 and `|-Inf|` is +Inf. NaN results ignore them, as
    above.
  - FADD/FMUL/FFMA, FSET/FSETP and FMNMX (every generated non-FMZ operand form and modifier tuple,
    580,088 fp32 shared-case scenarios including negative Inf/NaN, signed subnormals and saturation
    boundaries): applied before rounding, FTZ, saturation and comparison. FMZ forms and
    FMNMX.XORSIGN are covered by the next two entries.
- FMUL/FFMA `.FMZ` (22,125 raw `Cases.probe` observations, 9,168 FMUL and 12,957 FFMA: every
  rounding mode, SAT, FMUL scales and immediates, every `|x|`/`-x` combination; synthetic words):
  `.FTZ`, except that a factor with a zero exponent (zero or subnormal, after the modifiers) makes
  the product +0, even times Inf or NaN, and `-0 * x` is +0. FFMA then computes `+0 + Rc` with FTZ,
  the rounding mode and SAT, so `0 * Inf + -0` is +0 under RN and -0 under RM, and a NaN Rc gives
  0x7fffffff. Same rule as HMUL2.FMZ.
- FMNMX.XORSIGN (shared native probes, then 12,288 observations over NAN/FTZ/min/max with
  `|x|`/`-x` on either source): the modified signed operands are compared, and the numeric result's
  sign is replaced by the XOR of the encoded signs before `|x|` and `-x`; the XOR of the modified
  signs fails 5,120 of those observations. `.abs` source modifiers account for the magnitude
  comparison of PTX `min.xorsign.abs`. A NaN result (two NaNs, or any NaN under `.NAN`) stays the
  canonical 0x7fffffff, without the XOR sign.
- FCHK.DIVIDE Pu, a, b (fixtures in `tests/cases/fp32.py`) depends only on the biased exponents:
  `ea <= 24 or ea == 255 or eb <= 1 or eb >= 252 or ea - eb >= 127 or eb - ea >= 125` (signs,
  mantissas and |x|/-x ignored; 0 mismatches on 1.1M pairs including every boundary cell).
- FSET/HSET2/HSETP2 (68 fixtures in `tests/harness/scalar.py` `SETS`; ptxas `set`/`setp` carriers
  with a live Pp, patched per selector): all 16 comparisons, AND/OR/XOR against Pp and !Pp, FTZ,
  HSET2 `.BF` (0x3c00 per true lane) and `.BM` (0xffff), H1_H1/H0_H0 swizzles with -x/|x|, and
  HSETP2 `.H_AND` follow the references with no mismatches across 128 edge/random vectors each.
  `.H_AND` (no PTX form; ptxas uses PLOP3 for `and.pred`) gives Pu = (lane 0 && lane 1) bop Pp and
  Pv = !(lane 0 && lane 1) bop Pp. ptxas lowers `set.u32.f32` (FSET's BM) to FSETP+SEL; the md has
  only `FSET.BF`.
- DSETP.MIN/MAX: not the constant false/true masks their nibble values (0, 15) suggest.
  Pu = cond bop Pp, where MIN is `totalOrder(Ra) <= totalOrder(Rc)` and MAX is
  `totalOrder(Ra) > totalOrder(Rc)` (so -0 < +0, subnormals count, `-|x|`/`-x` apply first),
  except that a NaN Rc makes both true and a NaN Ra makes both false (even for a NaN Rc). Pv ignores
  the combiner and Pp: it is 1 only when both inputs are NaN, else 0 (a preset Pv is overwritten).
  Probed over 13 values squared x MIN/MAX x AND/OR x Pp 0/1; the shared cases (all modifier forms,
  5,366) pass.
- Compiled double fmin/fmax (`research/sass2cu-2026-10-29/`: inputs, outputs, exact instruction
  words, disassembly and tool identities): each runtime-input kernel executed 64 pairs. The emitted
  sequence uses `DSETP.MIN/MAX.AND`, high-word FSEL, low-word SEL and guarded LOP3 quieting. A
  numeric operand wins against one NaN. Two NaNs return the second operand with its quiet bit set,
  preserving sign/payload. Mixed signed zeros return negative zero for fmin and positive zero for
  fmax, independent of order; two negative zeros remain negative. This is evidence for the compiled
  sequence, not for one DSETP instruction in isolation.
- FRND (fixtures in `tests/cases/conversions.py`) rounds to an integral value keeping a zero's
  sign; an F32 NaN gives 0x7fffffff. FRND.F64 of a NaN gives the register's own NaN, quieted, with
  sign and payload untouched by `-` and `|.|` (`-R4` and `-|R4|` of 0x7ff81234 give 0x7ff81234, of
  0xfff81234 give 0xfff81234); non-NaN sources are negated/abs'd as usual.

### Half precision

The packed half forms were established by the half requests R1-R12 (numbered as supplied) through
`research/half_precision_2026_11_02.py`, which reproduces the request forms and saves instruction
words, original inputs, raw outputs, tool paths and SHA256s; the runtime `__half2float` fixture is
compiler-generated rather than synthetic. The V16 domain is the supplied 28 signed values: zeros,
`0001`, `03ff`, `0400`, `0401`, `1c00`, `3c00`, `7bff`, infinities, quiet NaNs `7e00`, `7e01`,
`7fff`, and signaling NaNs `7c01`, `7dff`. Representative two-source forms use all 784 ordered
pairs. Three-source forms cover every pair of positions with the remaining source in
`{+0, 1, +inf, qNaN}`; high lanes differ deterministically and duplicate vectors are removed.
Swizzles and sign modifiers use smaller samples. BF16 has a separate 24-value domain and rationally
chosen witnesses. Discovery counts:

| Request | Observations | Established result |
|---|---:|---|
| R1 | 196 | HADD2.F32 H0_H0/H1_H1, FTZ/no-FTZ: every tested NaN sign/payload gives `0x7fffffff` (not `0x7fc00000`). This is a widening-instruction observation, independent of F2F conversion behavior. |
| R2 | 18,839 | Ordinary HADD2/HFMA2 FTZ flush signed input subnormals and exact results below minimum normal, before rounding. SAT, half swizzles, absolute/negate and `-RZ` agree with that rule. |
| R3 | 33,506 | MMA FTZ with SAT/RELU follows the same rule. HMUL2 FMZ zeroes a zero/subnormal factor before multiplication, including multiplication by infinity. |
| R4 | 1,904 | Min/max register predicates, inversion, both predicate values, signed-zero/two-NaN pairs and source modifiers agree with the reference. |
| R6 | 17,178 | FMA midpoint witnesses require direct half rounding; overflow brackets, cancellation zeros and tiny-product/large-addend cases agree. |
| R7 | 36 | Ordinary HFMA2 `-RZ, RZ, hi, lo` preserves finite/zero/subnormal/infinity bits and canonicalizes every NaN lane to `0x7fff`. |
| R8 | 1,104 | Bank-2 H0_H0/H1_H1 comparison/min/max sources support negate, absolute and negate-absolute in the measured forms. |
| R9 | 17,251 | Equal sources and in-place H1 widening; shared regression profiles additionally cover each destination alias and an independently false P1 guarding equal HSETP2 outputs. |
| R10 | 32 | F2I.FTZ.F16.TRUNC.NTZ on H0 agrees bitwise on V16 and representable integer-boundary witnesses ([Conversions](#conversions)). |
| R12 | 17,533 | HFMA2.BF16_V2 and RELU are fused, RN once, preserve subnormals and return canonical positive `0x7fff` NaNs. RELU is enabled by Pp. |

- NaN results: HADD2/HMUL2/HFMA2 (F16_V2, and HFMA2 BF16_V2) give +0x7fff in each NaN lane,
  whatever the operands' signs or payloads (exact-bit cases for each operand and lane, signed
  quiet/signaling payloads, mixed finite/NaN lanes, multiple NaNs, invalid arithmetic, saturation
  and broadcasts). SAT maps NaN results to +0. Readable mode retains its documented numerical
  contract and skips NaN payload assertions.
- FTZ/FMZ flush before rounding: `0400 * 3bff` rounds to `0400` without flushing but gives `0000`
  with FTZ/FMZ; the negative witness gives `8000`. `1c00 * 1c00` gives a subnormal result from
  normal inputs.
- HFMA2 rounds once, directly to half: `(3c01, 3bff, 0009)` gives `3c01`, whereas a binary32
  intermediate would give `3c00`; `(3c02, 3bff, 000f)` gives `3c01` rather than `3c02`. Both signs,
  and sums/FMA results bracketing ±65520, are included.
- HFMA2.RELU and HFMA2.MMA.RELU (54 `tests.probe` scenarios, then the shared half-lane cases):
  `Rd = Pp ? relu(r) : r` per lane. RELU makes negative values, -0 and negative subnormals +0 and
  keeps the canonical +0x7fff NaN; the RELU classes' predicate operand Pp enables it (Pp false or
  `!Pp` true gives the plain HFMA2 result). HFMA2.MMA gives the same values as HFMA2.
- HFMA2.BF16_V2: the exact rational reference rejects input flushing on 2,593 observations; tiny
  addends on either side of a BF16 midpoint also distinguish binary32 intermediate rounding. The
  focused BF16 domain contains 48 vectors, each checked with ordinary FMA and RELU enabled/disabled
  by its predicate. Overflow brackets `7f7f * 3f80 + c`, for `c=7aff,7b00,7b01`, produce
  `7f7f,7f80,7f80`; sign-mirrored inputs produce `ff7f,ff80,ff80`. Zero-times-infinity and
  opposed-infinity witnesses produce canonical positive NaN `7fff`.
- HADD2/HFMA2 FMZ and unresolved mixed-F32 flushing remain guarded in the semantics.

Verification runs (SM89, reference-backed):

- 28,504 shared scenarios across int_alu, fp32, fp64, fp16 and conversions plus the whole-kernel
  fixtures (375 emulator-only exclusions); 83,524 exhaustive fp16/conversion scenarios (368
  exclusions); with explicit HFMA2 zero-times-infinity inputs, 54,472 exhaustive fp16 scenarios (43
  exclusions); after the SM75 comparison adapter was extended, 8,484 default fp16 scenarios (43
  exclusions), verifying the affected SM89 cases but not the SM75-only F32 selectors.
- The exhaustive half/conversion run passed 540 tests in 653.48 seconds: 313,861 hardware scenarios,
  including the complete representative domains and the compiler-generated runtime widening
  fixture, plus 326 emulator-only cases (324 use driver-owned launch constants, two assert errors or
  opaque semantics). Reproduce with the private driver-library environment and
  `nice uv run pytest tests/test_cases_on_gpu.py tests/test_refs_on_gpu.py -m gpu --require-gpu --family fp16 --family conversions --exhaustive -q`.
- Focused autocase input profiles carry the request-specific checks: 548 declared checks
  deduplicate to 545 exact SM89 scenarios, all passing bitwise as part of 13,184 default
  half/conversion hardware scenarios (203 tests, 35.62 seconds). Instructions come from the
  maintained adapters and native assembler; recorded observations retain their words, inputs and
  outputs. Generic three-way modifier coverage, including BF16 as a format selector, is separate;
  min/max's source modifiers, broadcasts and predicate inversion are audited separately. Covering
  each three-modifier interaction is insufficient to cover a complete requested form (R7's ordinary
  constant move was missed that way), so each requested form is checked against its recorded
  reference-backed observations.
- Retained affected constants use bank 2, and immediate/uniform HADD2 cases carry no unused memory
  (R5's harness bindings).

Mixed-precision and SM75 forms: no SM75 GPU was used. ptxas traces establish HADD2 conversion's
packed high-lane duplication and RZ conversion folding into HSET2/HSETP2 comparisons; default-rounding
add/mul can fold RZ conversion into mixed HADD2/HMUL2, and implicit mul/add can contract to mixed
HFMA2 in all three operand positions, while explicit `.rn` inhibits that promotion. Live compiler RE
and saved Ghidra annotations locate the differing HSET2/HMUL2 promotion decisions. Standalone
conversions plus half operations support the inferred input rounding when the compiler preserves the
PTX result. Mixed HADD2/HMUL2/HFMA2 F32 inputs and SM75 two-input HADD2.F32 use these
compiler-backed inferred models (documented in [`docs/semantics.md`](semantics.md)); they carry no
SM75 GPU verification. Mixed-input FTZ/FMZ ordering and SM75 NaN bits remain unverified; see
[Open hardware questions](#open-hardware-questions).

## Conversions

- F2I (fixtures in `tests/cases/conversions.py`): saturates in every mode (infinities and finite
  overflow clamp); a NaN gives 0 with .NTZ (ptxas emits it for 32-bit destinations from F32/F16)
  and the destination's top bit otherwise (0x80000000, 0x8000000000000000, also for U64). .FTZ
  flushes a denormal input (CEIL of +denormal: 1 without, 0 with).
- Narrow F2I (1,768 vectors: S8/U8/S16/U16 from F16/F32/F64, rounding modes, saturation boundaries,
  NaNs and infinities): signed numerical results extend through the full 32-bit destination;
  unsigned results are zero-extended. `.NTZ` produces zero for NaNs. Without `.NTZ`, the narrow
  destination's top-bit NaN sentinel is zero-extended even for signed destinations: S8 NaN gives
  `0x00000080`, whereas a numerical saturated minimum gives `0xffffff80`; S16 gives `0x00008000`
  versus `0xffff8000`. Narrow BF16 sources and predicate-result forms remain opaque.
- F2I.FTZ.F16.TRUNC.NTZ.H0 (R10): agrees bitwise on V16 and integer-boundary witnesses. Inputs
  `3bff,3c00,3c01,3fff,4000,4001` produce integers `0,1,1,1,2,2`; their sign-bit partners produce
  `0,-1,-1,-1,-2,-2`, encoded as two's-complement 32-bit outputs. With V16 and the half-integer
  inputs, the focused conversion domain has 42 values.
- I2F is exactly rounded in all four modes; an F16 result is zero-extended in Rd. I2F.S64's 32-bit
  immediate (shared native probes) is the high word of its 64-bit source (`-1` encodes -2^32,
  producing F32 0xcf800000), rather than a sign-extended low word.
- F2F NaNs (shared native probes): F32-to-F16 produces 0x7fff and F16-to-F32 produces 0x7fffffff
  regardless of source sign/payload. Conversions with an F64 source or destination (F32/F64,
  F16/F64 both ways) keep the NaN's sign and payload (aligned to the top of the fraction), quieted,
  and ignore `-` and `|.|` on a NaN, returning the register's own quieted NaN (as FRND.F64).
- F2F.FTZ.F64.F32 (144 vectors: signed zeros, subnormal/normal boundaries, finite values,
  infinities and signed quiet/signaling NaNs with the source modifiers): F32 subnormal inputs flush
  to signed zero before widening. Normal values widen exactly. NaNs retain the original register
  sign and top-aligned payload and are quieted; absolute/negate modifiers do not change that NaN
  result. FTZ leaves NaNs intact. Other FTZ conversion directions are uninvestigated.
- F2F.BF16.F32 (scalar): 5,256 distinct autocases agree with an independent exact-rational
  reference, covering register, uniform register, immediate, constant-bank and indexed
  constant-bank sources, RN/RZ/RM/RP, FTZ, applicable absolute and negate flags, and both aliased
  and separate destinations; the planned conversion GPU suite passed 3,979 runnable scenarios and
  records 72 scalar BF16.F32 observations. The output is a zero-extended BF16 value. FTZ flushes F32
  subnormals to signed zero before rounding, and both quiet and signaling NaNs produce 0x7fff.
  CUDA 13.0.88 ptxas lowers a load, scalar `cvt.rn.bf16.f32` and 16-bit store to
  `F2FP.BF16.F32.PACK_AB` with a zero first source on SM89 and SM120. The SM120 vine-corpus BERT
  softmax cubin instead contains `F2F.BF16.F32 R3, R3` at 0x180 and then shifts that result left 16
  bits to form an F32 value; it establishes the scalar encoding and its consumer on SM120 (no SM120
  hardware was used).
- F2FP NaN: F2FP packs any NaN, of either sign, signaling or quiet, to +0x7fff in F16 as well as
  BF16 and E6M9 (scalar and uniform, PACK_AB and MERGE_C); F2FP.TF32 turns any NaN into
  0x7fffe000, with or without RELU. Preserved MERGE_C lanes are compared exactly.

## ERRBAR

On SM89, four predication probes preserved R8 (`0x12345678`) and P0. A kernel with
ERRBAR between MUFU.TANH and a store also preserved the computed result. These tests
exercise normal execution only. Asynchronous fault delivery and timing remain unknown.

## MUFU

On an SM89 RTX 4070 Laptop GPU (driver API 13.2), `research.mufu.root_exp_verify`
found zero mismatches across all 2³² input words for each of FP32 TANH, EX2 and SQRT.
TANH preserves inputs below 2⁻⁸ in magnitude, including signed zeros and subnormals.
Magnitudes of at least 8 give signed unity, including infinities. NaNs give `0x7fffffff`.

MUFU is a runtime primitive. The full-width SIN/COS, FP32 TANH, RCP/RSQ (F16, F32, 64H) and EX2/SQRT (F16,
F32) handlers are bit-exact models in `src/sass/emulate/include/sass/mufu.hpp` (with
`reciprocal_coefficients.hpp` and `root_exp_coefficients.hpp`); LG2, BF16 reciprocals and
packed EX2 remain unresolved. SM103's SIMD MUFU classes permit EX2 only, not reciprocal
operations. BF16 forms permitted by the machine descriptions are generated as error contracts and
acquire no numerical verification credit. SM90 and the other architectures have software support
inferred from their descriptions.

SM90: the 1,462 recorded SM89 inputs for each of COS, SIN, EX2, LG2, RCP, RSQ, RCP64H, RSQ64H,
SQRT and TANH give bit-identical outputs on H100 NVL (14,620 sampled results; padding threads repeat
the first input). The MUFU fixtures run on both SM89 and SM90, with separate hardware pass records.
This does not establish cross-architecture equivalence on all 2^32 inputs or the half-precision
forms.

### Accuracy survey

Raw `MUFU.<op> R11, R2` patched into the carry kernel; `research/mufu/`, data in
`tests/refs/mufu_samples.json` and `mufu_survey.json`, fixtures `mufu_*` in `tests/cases/mufu.py`.
Every 32-bit input was run for COS, SIN, EX2, LG2, RCP, RSQ, RCP64H, RSQ64H, SQRT and TANH and
compared with the correctly rounded float64 result (ulp distance on the f32 bit pattern; on the
high word for the 64H ops).

- Bit-exact fraction and worst distance for normal inputs with normal results: RCP 86.8% / 1 ulp,
  RCP64H 93.1% / 1, RSQ64H 94.3% / 1, SQRT 83.1% / 1, RSQ 78.3% / 2, EX2 91.5% / 2, TANH 94.4% /
  about 130 (|x| from 2^-7 to 2), COS 87.8%, LG2 49.7%, SIN 4.8%. These IEEE-reference distances
  describe the hardware's approximation, not the accuracy of the models below.
- SIN and COS take their argument in turns (`MUFU.SIN(0.25) = 1.0`) and have an absolute error of
  up to 3.4e-7 (2^-21.5) across arguments from 2^-31 to 2^33, so their ulp distance explodes near
  zero crossings: for |x| below 2^-25 SIN returns +/-0 (sign kept), and SIN returns +/-0 at integer
  and half-integer arguments from 2^22 up; COS is near +/-1 there
  ([argument reduction](#sincos-argument-reduction)). LG2 is likewise absolute-error-limited near
  1.0 (up to about 0.9M ulps in the two exponent buckets around 1).
- Subnormal inputs are flushed (RCP of 0x007fffff is +inf, LG2/RSQ/SQRT of a subnormal flush to the
  zero/inf results), NaNs come out as 0x7fffffff, and overflow and underflow go to inf and zero. The
  64H ops take and return the high word of a double.
- A single ulp bound cannot describe SIN, COS, LG2 and TANH; the ops with tight bounds are RCP, RSQ,
  SQRT, EX2 and the 64H forms. The `mufu_*` fixtures compare 1,462 inputs per op (specials, powers
  of two and neighbours, values around 1, large arguments, random bit patterns) with the recorded
  outputs.
- The half-precision forms (`mufu_fp16__*`, `research/mufu/fp16.py`) are much more regular:
  `.H0`/`.H1` select the half read, the result lands in Rd's low half with the high half zero, NaN
  results are 0x7fff, and subnormal inputs are not flushed. LG2 equals round-toward-zero of the
  exact result for normal inputs with a handful of exceptions, and TANH returns small inputs
  unchanged. RCP, RSQ, EX2 and SQRT are modeled exactly below.

### SIN/COS argument reduction

`research/mufu/sincos_reduction.py` issued 84,488 unique synthetic register-form discovery probes
through `Cases.probe` / `device_cases.observe`. Inputs, raw outputs, instruction encodings,
device/run identity and the analysis report are under `research/mufu/sincos-reduction/`; its
README gives GPU-run and CPU-replay commands. No PTX/compiler mapping or other architecture was
tested. The observations support sass2cu's proposed 25-bit fixed-point reduction, including
complement reflection. For finite x in turns:

1. `F = floor(abs(x) * 2^25) mod 2^25` (truncate, rather than round).
2. COS adds `2^23` modulo `2^25` and ignores x's sign.
3. Split F into quadrant `q = F >> 23` and `r = F & (2^23 - 1)`.
   In descending quadrants 1 and 3, replace r with `2^23 - 1 - r`, one step
   short of ordinary reflection.
4. Evaluate the same function as SIN at `r * 2^-25`. Negate for quadrants 2/3;
   SIN also applies x's sign, including signed zero.

The comparison uses the GPU's SIN output at that reduced argument, rather than an ideal
mathematical sine. All 36,248 finite target inputs per operation match this identity bit for bit
(including direct first-quadrant controls). The vectors select 4,096 offsets across a quadrant,
both input signs, all four quadrants, whole-turn translations, boundary neighbors and large
inputs. They are rounded to binary32 before deriving the expected coordinate. There are zero
mismatches in 1,280 within-cell comparisons across 768 groups (operation/sign/cell), 720 predicted
signed-zero checks, 32 zero/subnormal checks, and 20 nonfinite checks (all give `0x7fffffff`).
Ordinary reflection, measured against its own direct SIN baseline, disagrees on 14,866 SIN and
16,488 COS target inputs. Scheduling changes only control bits; the generated wrappers retain the
target's low 105 encoding bits verbatim.

The distinguishing cases include `SIN(0x32ffffff) = +0`, `SIN(0x33000000) = 0x34491200`,
`SIN(0x3effffff) = +0`, and `COS(0x3e7fffff) = +0`. The model explains the first nonzero SIN
input at 2^-25 turns and the zero-only SIN range for finite |x| >= 2^22, where binary32 spacing is
at least half a turn; at |x| >= 2^23 every input is a whole turn. COS at integer/half-integer
inputs is near +1/-1, respectively, rather than zero.

This finite experiment supports the reduction identity throughout the sampled quadrants,
including their interiors; it is not an exhaustive proof, nor evidence that the physical
implementation literally uses a bitwise complement. Maximum residuals against ideal sine after this
reduction are 1.584e-7 for SIN and 1.571e-7 for COS on these vectors, not universal error bounds.

### SIN reduced-angle evaluator

`research/mufu/sin_fit.py` captured all 8,388,609 SIN outputs at `r * 2^-25` for integer
`0 <= r <= 2^23`, including the quarter-turn endpoint. The bulk MUFU runner (`MUFU.SIN R11, R2` at
0x100 in the pinned CUDA 13.0.88 carry wrapper, variable-latency scoreboard scheduling) agrees with
all 16,262 distinct offsets observed through the independent shared native-case harness, and
repeated full captures have the same output checksum. Lossless compressed outputs, the executed
cubin, capture identity, fitted coefficients and replayable analysis are in
`research/mufu/sin-fit/`.

**Bit-exact model:** replacing the ordinary square with a truncated sum of square partial products
and converting the final fixed-point value toward zero matches all 8,388,608 captured reduced
offsets, with every one of the 64 segments exact. `research/mufu/sin_quantization.py` recovers
integer coefficients from 8,192 offsets per segment (524,288 fitting positions), snaps them to fixed
grids, and checks all remaining 7,864,320 coefficient holdouts. The arithmetic was discovered from
segment 0's captured staircase before applying it to the other segments.

For reduced offset `r`, let `segment = r >> 17` and `d = r & 0x1ffff`. Calculate the modified
square `I` by retaining individual diagonal terms `2^(2i)` only for `2i >= 19`, and combined
symmetric cross terms `2^(i+j+1)` only for `i+j+1 >= 19`, then adding them in units of `2^19`.
Equivalently, with `H = d >> 10` and `L = d & 1023`:

```python
I = 2 * H * H
for k in range(7):
    I += ((H >> k) & 1) * (L >> (8 - k))
```

Select integer coefficients `[a0,a1,a2]` from `quantized-model.json` and form
`N = (a0 << 12) + a1*d + a2*I`. Convert `N * 2^-37` to float32 toward zero. The first segment's
triple is `[0,25737,-14]`; its modified square is zero for all `d < 1024`. This explains both the
small-angle gain and the initially linear outputs, followed by the nonlinear staircase. All
arithmetic before conversion is integer arithmetic, with N fitting in 38 bits. These are
behavioral scales and a successful coefficient table, not measured physical register widths or a
table extracted from the binary.

Using the same coefficients but squaring normally before dropping low bits matches only 77.75% of
reduced outputs; changing final conversion to nearest-even matches 50.04%. Normalized versions of
this arithmetic fitted with 32/128 segments match 6.51%/45.70%; those comparisons do not exclude
every alternative parameterization. The 64-entry model also matches the quarter-turn endpoint
after folding, all 84,488 shared-harness reduction observations, and all 1,462 survey SIN samples
and 1,462 COS samples, including signs/zeros/NaNs. Scalar enumeration independently checks the
fast square and integer float conversion. `research/mufu/sin-fit/QUANTIZATION.md` explains the
recovery and reproduction; `quantization.json` has per-segment training/holdout results and
arithmetic ablations, and `quantization.png`/`.svg` show the corrected errors.

This is an exact model of the captured SM89 reduced domain. Outer argument reduction has not been
exhaustively checked on every binary32 input, and the physical circuit is not uniquely identified.
The independent regression reference (`tests/refs/mufu.py`) enumerates square terms and rounds
exact rationals; production uses the fast high/low decomposition and integer float encoding.
Runtime tests compare every captured reduced grid point with `--exhaustive`, and the shared cases
target all 64 segment boundaries, retained-square thresholds, source modifiers and operand forms.

Smooth fits, which the exact model replaces, establish the segment structure. Fitting the 16,262
earlier offsets and validating on a separate 83,760-offset sample, global odd polynomials (degrees
3–15) and 16–512 aligned segments with quadratic/cubic fits improve markedly from 32 to 64
quadratic pieces; larger tables and cubic pieces add little. The 64-quadratic model matches 85.78%
of the remaining 8,288,587 offsets exactly and 99.95% within one ulp (worst 6 ulps); over the
complete reduced domain it is 85.76% exact, 99.91% within one ulp, worst 14 ulps, maximum absolute
difference 5.960e-8, against 28.49% exact, worst 699 ulps and 1.788e-7 for ordinary sine (float64
then float32). No smooth fit is exact everywhere: the best segment in `segments.json` is segment
22 (121,874/131,072 exact, 92.98%, otherwise one ulp away). The first segment's fitted linear gain
over ideal sine is 4.165e-5, close to the hardware step gain of 4.169e-5; the first 127 nonzero
offsets are exactly proportional to the measured step. Residual plots and boundary comparisons
(`research/mufu/sin_structure.py`) support aligned 64 segments: on the 101,864 validation offsets a
dense 64-piece fit is 82.62% exact versus 31.37% with a half-segment shift (sparse fit 82.65%,
aligned 128-piece 82.93%). One- or two-grid-position shifts are indistinguishable there; arbitrary
nonuniform segmentations are untested. The first four residual curves show discontinuities at
candidate boundaries, and the near-zero nonlinear correction is a staircase. On segment 22, a
linear-programming feasibility check over all 131,072 rounding intervals finds that no real
quadratic with only one final nearest float32 rounding fits them all (minimum additional allowance
0.297874 ulp, solver tolerance 1e-9 ulp), numerical evidence for internal quantization. Plots
(`residuals.png`/`.svg`), alternative fit coefficients and the comparisons (`structure.json`) are in
`research/mufu/sin-fit/`.

### RCP and RSQ

`research/mufu/reciprocal_observe.py` collects raw autocase observations without computing
expectations; the captures are in `research/mufu/reciprocal/`. Independent references and
precision-specific fixtures promote the established behavior.

- F16: RCP and RSQ were observed for all 65,536 F16 inputs with H0 and H1 extraction. The other
  half contains different poison values in the two captures; selected results agree for every input
  and occupy Rd[15:0], with Rd[31:16] zero. RCP matches precision-specific round-toward-zero
  arithmetic exactly, with overflow to infinity and preserved subnormal inputs. RSQ follows the same
  rule except for 15 positive finite inputs whose low 11 bits are `0x713`: those outputs are one F16
  ulp above the truncated result. NaNs and negative nonzero RSQ inputs produce `0x7fff`; signed zeros
  produce signed infinities. The shared integer runtime matches all four complete captures exactly:
  F16's limit is zero ulps on the complete observed domain, and it does not inherit an F32
  tolerance.
- F32 captures contain 8,962 inputs per operation: regular normalized-mantissa grids in both
  exponent parities, every finite exponent boundary and its neighbors, and exceptional values. The
  64H captures contain 14,338 inputs per operation over the corresponding double-high-word domains.
- 64H contract: a 32-bit source interpreted as `source << 32` in binary64, and a high-word
  destination; neither input nor output consumes the neighboring register. F64 immediate encodings
  convert to this high-word contract. Generated hardware cases cover the available register,
  immediate, constant, CX and uniform forms, source modifiers, predicates, aliases and zero-register
  destinations.
- Model: the same 15-bit retained-partial-product square as SIN; ordinary squaring, or truncating
  after a complete square, cannot satisfy all the observed rounding intervals. RCP has 128 mantissa
  segments; RSQ has 64, with separate tables for the two exponent parities. `reciprocal_fit.py` fits
  interval constraints and solves coefficient grids using exact integer output-rounding bounds;
  `reciprocal_refine.py` selects new autocase inputs where feasible coefficient sets disagree
  (sparse fits alone matched their fitting inputs but missed independent random captures). The
  fixed-point representation uses a 57-bit accumulator, 42 fractional constant bits,
  `57-local_width` linear bits and 40 quadratic bits; these widths describe a fitted realization,
  not recovered physical ROM storage. F32 uses nearest-even output rounding; 64H keeps the high word
  with truncation. Powers with a unit normalized significand use the separately observed exact
  result.
- Validation: complete normalized-domain observations are delta-encoded, with device identity,
  target form and SHA-256 in each `*-full.json`. `reciprocal_verify.py` compares both the fitted
  model and the actual C++ runtime against every captured output; `validation.json` records the
  domains and mismatch counts. The complete RCP mantissa domain and both RSQ exponent parities
  contain 25,165,824 F32 words and 3,145,728 64H words; all 28,311,552 have zero model or runtime
  mismatches. Exponent transitions, exceptional inputs and operand forms are checked separately.

### EX2 and SQRT

FP32: the shared C++ runtime matches the raw result of each instruction for all 4,294,967,296 input
words on SM89. The SM90 evidence is the 1,462 survey words per instruction on H100 NVL, which also
agree exactly.

Both functions produce a fraction in units of 2^-23. Split the reduced index into a segment and a
17-bit local coordinate t. Let S be the SIN retained square of t: keep diagonal terms of weight at
least 2^19 and cross terms of that weight after doubling, then divide by 2^19. The result fraction
is `floor((a + b*t + c*S) / 2^17)`. Add this to the biased exponent shifted left 23 bits. The fitted
intercept includes the rounding bias. Least squares on all 131,072 outputs per segment yields the
integer slopes after rounding. For each point the observed fraction y requires
`0 <= a + b*t + c*S - y*2^17 < 2^17`; the smallest common a satisfies every bound. This recovers an
equivalent function without identifying physical coefficient widths or a unique internal rounding
circuit.

- SQRT preserves signed zero, flushes subnormals to signed zero, passes positive infinity and
  returns 0x7fffffff for NaNs and all other negative inputs. Divide the unbiased exponent by two,
  rounding down. Its remainder is the high bit of the reduced index above the 23 fraction bits,
  giving 64 segments per parity.
- EX2 maps NaNs to 0x7fffffff, inputs below -126 to zero and inputs at least 128 to positive
  infinity. Truncate the absolute input times 2^23 to an integer. For positive inputs its upper
  bits give the exponent and its low 23 bits select one of 64 segments and the local coordinate. For
  negative inputs with zero fractional field, negate the integer exponent. Otherwise use the next
  lower exponent and complement the fractional field. For example, -2^-23 uses index 0x7ffffe,
  yielding 0x3f7ffffe. Ordinary signed fixed-point negation gives 245,589,737 mismatches over the
  full sweep.

FP16: each operation produces identical 32-bit destination words for H0 and H1 over all 65,536 half
inputs, with different poison values in the unused half; the upper result half is always zero. The
following model matches all 262,144 observations, without assuming the hardware widens internally:

1. Widen the selected half to FP32 exactly, preserving signed zeros and subnormals.
2. Evaluate the corresponding FP32 model.
3. Return 0x7fff for NaN and infinity on overflow. Otherwise narrow toward zero,
   retaining subnormal results and the sign of zero.

SQRT preserves negative zero and returns 0x7fff for negative nonzero inputs. EX2 produces 0x0001 at
-24, zero below -24, and positive infinity from 16 onward. With these special cases and overflow
rules, direct rounding toward zero of the mathematical function (an 80-digit comparison) agrees for
every SQRT input. EX2 differs only at 0x8001 (-2^-24): the FP32 model truncates the argument to
zero, giving 0x3c00 instead of 0x3bff. No BF16, packed SIMD or SM90 results are inferred from these
measurements.

Reproduction: `nice uv run --with numpy python -m research.mufu.root_exp` refits from the signed
little-endian delta streams in `research/mufu/root_exp/`; `--capture` on SM89 regenerates the
special-value autocase observations and the dense captures (SQRT on [1,4), EX2 on k/2^23 for
0 <= k < 2^23), which the bulk runner streams without constructing millions of case objects.
`nice uv run --with numpy python -m research.mufu.root_exp_verify` compares the runtime against
fresh SM89 results for both complete input spaces and writes `verification.json`.
`nice uv run python -m research.mufu.root_exp_half` checks the C++ runtime and regenerates the FP16
comparison report in `research/mufu/root_exp_half/`; `--capture` on SM89 regenerates the four
captures via autocase discovery, and the test oracle reads captured words independently of the C++
evaluator. These sweeps earn no generated-case evidence.

## Tensor cores

Observations and tool hashes are in `research/additional-opcodes/`; the discovery files there earn
no verification credit, and their inputs are promoted into independent rational references
(`tests/refs/matrix.py`) and the `hmma_forms` / `hmma_tf32_forms` autocase profiles. Other
architectures are implemented by inference from
[Khattak and Mikaitis, Accurate Models of NVIDIA Tensor Cores, v3](https://arxiv.org/html/2512.07004v3):
SM80/86 use the same eight-term F16/BF16 grouping and four-term TF32 grouping as SM89, while SM90
and Blackwell use one sixteen-term block (eight-term for TF32) with two extra alignment bits. No
non-SM89 hardware verification is claimed; SM75's different shapes and selectors, sparse/indexed
forms, other shapes and other formats remain opaque.

- Common accumulation model (dense HMMA on SM89): products stay unnormalized; each block of
  consecutive products includes its incoming accumulator, aligns with one extra fractional bit,
  truncates each aligned term, then normalizes. F32 outputs round toward zero; F16 outputs round
  RN-even directly from the aligned sum. Overflowing intermediate products can cancel within a
  block. NaN/invalid results are `0x7fffffff` (F16 output `0x7fff`); exactly zero sums, and results
  that become zero during final normalization/truncation, are positive zero (IEEE round-toward-zero
  packing would give -0 in 168 negative-underflow cases, all 672 output words differing only in
  that sign bit; shared IEEE packing keeps its ordinary signed zero). Accumulator subnormals
  survive, finite overflow produces infinity, infinities propagate unless an invalid product or
  opposing infinities produce NaN.
- `HMMA.16816.F32` (F16 inputs): consecutive K=0..7 and K=8..15 blocks.
  - 60 raw observations establish lane ownership for coordinate/identity matrices and retention of
    accumulator fragments. Sixteen products `1 * 2^-24` added to accumulator 1 give `0x3f800008`;
    sixteen products split equally between +1 and -1 with accumulator `2^-24` give +0. Repeated
    scalar FMA and an exact dot rounded only once cannot both explain these results.
  - `hmma-grouping-SM89.json` (85 observations): two half-ulp products at K=0 and K=1, 2, or 4
    increment accumulator 1 by one FP32 ulp; at K=0 and K=8 or 15 both are lost. Products +1 at K=0
    and -1 at K=1 through 7 retain accumulator `2^-24`; -1 at K=8 through 15 loses it. Alternating
    +1/-1 also retains it.
  - `hmma-rounding-SM89.json` (103 observations): with one product `A * 2^-24`, A = 0.5, 1, or 1.5
    leaves accumulator 1 unchanged; A = 2.5, 3, or 3.5 increments it by one FP32 ulp, also with
    accumulator `1 + 2^-23`, ruling out round-to-nearest-even and agreeing with truncation. NaNs in
    A, B, or C and opposite infinities produce `0x7fffffff`; a minimum FP32 subnormal accumulator
    survives zero products, while negative-zero products with a negative-zero accumulator produce
    positive zero.
  - `hmma-alignment-SM89.json`: with four additional products `2^-24`, `1.5 * 1.5` gives
    `0x40100001`, whereas `1 * 2.25` gives `0x40100000`, so products remain unnormalized during
    alignment. Sixteen products `±0.5 * 2^-24` with accumulator 1 are all discarded: individual
    truncation with one extra alignment bit, not an exact eight-term sum.
  - `hmma-model-SM89.json` (628 observations: sixteen seeded matrices across every lane,
    cancellation/rounding inputs, half subnormals and maximum finite halves, signaling NaNs, zero
    times infinity, infinities and signed zero): all 2,512 outputs match the model. The independent
    reference quantizes exact rational products at the common exponent and truncates the summed
    result; it does not use the implementation's integer formula.
- `HMMA.1684.F32.TF32` uses one four-product block; `HMMA.1688.F32.TF32` two consecutive
  four-product blocks. The lower thirteen input bits are ignored, including NaN payload bits: a NaN
  whose entire payload is in those bits becomes infinity. `hmma-tf32-168*-SM89.json` retain the
  mapping, cancellation, exceptional-value and seeded-matrix observations. Thirteen precision
  probes and nineteen cancellation probes (`hmma-tf32-precision-SM89.json`,
  `hmma-tf32-alignment-SM89.json`) establish, with C zero, a minimum alignment exponent of **-132**,
  hence a quantum of `2^-156`, on this device. This differs from the **-133** the paper reports for
  A100, L40S, RTX Ada 1000, H100 and B200; the reference keeps the published floor on other
  architectures and the observed floor on SM89. Neither verifies every other SM89 device.
- `HMMA.16816.F32.BF16` uses the packed F16 lane/register ownership with BF16 operands and two
  consecutive eight-product blocks. `hmma-bf16-SM89.json` retains 704 autocase-derived observations
  with no harness errors; eight precision probes distinguish the same minimum alignment exponent of
  -132 (q=1..6 produce the least positive F32 subnormal, q=7..8 zero). Subnormal inputs and
  accumulators, infinities, signaling/quiet NaNs, finite overflow and zero signs are in the
  reference and profile.
- `HMMA.16816.F16` uses the same A/B lane ownership as the F32-output form; each lane's four C/D
  half values occupy two packed registers, in the same matrix-coordinate order as the four F32
  registers. K=0..7 and K=8..15 are separate stages, rounding C back to F16 with RN-even after each
  stage; terms are truncated on the 24-significand-bit plus one-extra-bit alignment grid, and the
  aligned sum rounds directly to F16 (an intermediate F32 RZ result loses information needed for the
  half rounding). With C=1, products `1 * 2^-11` and `2^-24 * 1` produce `0x3c01`, where rounding
  through F32 predicts `0x3c00`; replacing the second product with `2^-24 * 0.5` gives `0x3c00`,
  distinguishing the alignment grid from an exact dot. Half-ulp pairs within one stage combine;
  pairs straddling K=7/8 round independently. Seeded full-range finite half inputs distinguish
  four-product stages and scalar half FMAs. Input and accumulator half subnormals are preserved
  before alignment and final rounding. `hmma-f16-output-SM89.json` retains 738 observations
  (layout, staging, rounding boundaries, exceptional values, accumulator predicates).
- `HMMA.1688.F32`, `HMMA.1688.F32.BF16` and `HMMA.1688.F16` use two packed A registers and one
  packed B register per lane; row, column and half ownership follows PTX `mma.m16n8k8`. F32 C/D
  occupies four registers; F16 C/D two packed registers. A single eight-product stage uses the same
  model as the `16816` stages; pair probes at K=0 and K=4 distinguish it from two four-product
  stages. BF16 keeps the minimum alignment exponent -132. Captures: 686 F16/F32, 704 BF16/F32 and
  725 F16/F16 observations, no device errors; source profiles omit K indices outside the shorter
  matrix.
- `HMMA.1688.F32.E6M9` and `HMMA.16816.F32.E6M9` use the F16/BF16 packed ownership. E6M9 has one
  sign bit, six exponent bits with bias 31 and nine fraction bits; exceptional values follow the
  tensor NaN/infinity model. 1688 performs one eight-product stage, 16816 two, each truncating to
  F32. Captures: 686 and 699 observations, plus 523 per shape of full-exponent random inputs and
  format boundaries (minimum subnormal, largest subnormal, minimum normal, maximum finite,
  zero-times-infinity) in `hmma-e6m9-*-wide-SM89.json`, with no device errors or reference
  mismatches; the files retain actual operand groups and lane register inputs, with shared contexts
  deduplicated. Check a capture with `nice uv run python -m research.matrix_observe --check-capture
  research/additional-opcodes/hmma-e6m9-1688-SM89.json` (and the `16816` file).
- Operand controls (`hmma-controls-SM89.json`, 178 observations): UPp gates only the initial C
  input, with inversion honored; disabled C contributes zero even when its registers contain NaNs.
  Negating Ra or Rb negates the corresponding matrix entries; negating both preserves the product.
  Predicate probes cover F16/16816 and TF32/1684; negation probes cover those shapes and TF32/1688.
  Shared cases use UPp=UPT where it is not the subject (explicitly constrained partial-primitive
  operand adapters); other accumulator predicate values are covered only by these controls.
- Aliases and scheduling: the shared cases cover seven legal source-overlap placements,
  destination overlaps, RZ sources/sinks and predication with lane-distinguishing coordinate and
  identity inputs. The strict encoder rejects misaligned spans: F32 C requires four-register
  alignment; overlapping B can begin at R18 because its span requires two-register alignment. In
  the whole-warp fixtures, an immediately following vector store captured unchanged upper
  destination registers; two fifteen-cycle NOP slots before the store resolve that hazard (a valid
  probe schedule, not an exact latency or scoreboard-completion model).
- Regression: 11,844 SM89 shared cases cover all 80 direct dense HMMA selector combinations,
  including source negation and accumulator predicates and their inversion, plus 30 whole-warp alias
  fixtures that write separately or over each source register group; Python/native cooperative
  fixtures also run round-robin, reverse and seeded schedules, and the cooperative scheduler
  fixtures also pass on SM90. The other architectures' forms pass independent reference and
  exact/readable Ghidra checks only.
- Compiler emission (CUDA 13.0.88 ptxas; establishes encoding, not the accumulation model):
  `tests/ptx/hmma/tf32_1684.ptx` and `tf32_1688.ptx` emit the TF32 shapes; `tests/ptx/hmma/bf16.ptx`
  (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) emits `HMMA.16816.F32.BF16`;
  `tests/ptx/hmma/f16_output.ptx` (`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`) the F16
  output form.
- `LDSM.16.M88/MT88`: row-owning lanes provide shared addresses; each lane receives two halfwords
  per matrix. Direct and uniform-address observations agree with the mapping in
  `tests/refs/matrix.py`. The adapter snapshots the address operand of every lane before destination
  writes. Packed/expanded modes remain unresolved.

## Memory

### Addressing

- Implicit memory descriptor forms use ordinary global/local pointers (explicit ones
  [below](#descriptors-and-load-predicates)). Shared-memory X4 addressing scales the base register
  without changing its value.
- Register-plus-uniform `.E` addresses with `.U32` (generated synthetic shared cases): LDG/STG and
  generic LD/ST read one general register and a 64-bit uniform pair. A nonzero adjacent general
  register does not enter the address; the uniform high word does. The cases include signed
  offsets, a low-word carry, and load destination/address aliases. The memory and atomic hardware
  selection passed 5,176 scenarios on SM89; on SM90 (Bayer's H100 NVL) all 5,127 hardware-valid
  shared memory/atomic/async scenarios passed (103 tests, 19 skips), establishing the same behavior
  there. SM75 and SM121 are untested on hardware. The test wrapper subtracts the original
  general-register contribution from a relocated pointer over the full 64 bits (a low-word-only
  subtraction loses borrows and ignores the high word for `.64`); independent construction tests
  cover low-word underflow and nonzero high words before hardware execution.
- Generic addressing (one-off S2R/cvta probes and the `generic` fixture in
  `tests/cases/memory.py`): the shared window is `[SR_SWINHI:SR_SWINLO, + SR_SWINSZ)` and the local
  window `[SR_LWINHI:SR_LWINLO, + SR_LWINSZ)`, each 16 MiB (`SR_*WINSZ = 0x1000000`; one run had
  bases 0x796c_59000000 and 0x796c_57000000, `SR_SMEMSZ` 0x400, `SR_LMEMHIOFF` 0xfff9c0).
  `cvta.shared`/`cvta.local` of 0 give the bases, which ptxas reads from `c[0x0][0x18]`/
  `c[0x0][0x20]` on SM75-SM89; SM90+ build the shared base from `SR_SWINHI` with a zero low word
  and read the local base from `c[0x0][0x20]` (SM90) or `c[0x0][0x2f8]` (SM100+). A generic
  `ST.E`/`ST.E.U8`/`LD.E`/`LD.E.S16` inside a window reaches that space at the address minus the
  base: LDS/LDL at the offset read what it wrote, and other generic addresses are global.
- 32-bit generic LD: `Ra + UR + offset` wraps modulo 2^32, then names the zero-extended generic
  address. `research/ld32.py` uses the shared generated wrappers and registered MAP_32BIT host
  memory whose CUDA device pointer is checked to equal its CPU pointer. All 19 observations in
  `research/ld32/observations-SM89.json` passed: positive/negative offsets, an immediate-offset
  overflow and a register-plus-uniform overflow, UR-only and absolute-immediate addresses, all seven
  ordinary load sizes, an address/destination alias, RZ, and a false Pnz. Nonzero R3/UR5 sentinels
  are ignored by the 32-bit R2/UR4 address operands and preserved unless they belong to the
  destination. The overflow probes read mapped global data at the wrapped address, distinguishing
  32-bit addition from a 64-bit zero-extended sum. A fixed registered mapping at `0x90000000`
  distinguishes zero-extension from sign-extension: both a plain load at `0x90000100` and
  `0x10 + (-0x6fffff10)` read its global data, the latter distinguishing a wrapped signed-offset
  underflow from a negative 64-bit address. Truncated runtime shared/local generic pointers faulted
  (CUDA status 700), while paired `.E` controls read their initialized storage (raw results in
  `research/ld32/window-probes-SM89.json` and `window-observations-SM89.json`). These faults alone
  do not define memory-fault semantics; together with the low-global probes they exclude routing by
  low window words or treating the 32-bit address as a window offset. The shared regression
  reference is `tests/refs/memory.py:generic32`; cases include signed narrow values and window
  boundaries. CUDA 13.0.88 ptxas rejects `ld.u32 [b32]` in a 64-bit module and rejects 32-bit
  compilation; explicit `cvt.u64.u32` followed by generic `ld.u32` emits `LD.E` with a zero high
  register (`tests/ptx/ld/generic_u32.ptx`), so the non-`.E` observations are synthetic, not
  compiler output.
- CX on SM90: address reconstruction uses bits 0..50 in units of 64 bytes, while the 13-bit size
  field still counts 16-byte units. The CX boundary fixtures pass at zero, small, high-bit and
  maximum representable sizes.
- QSPC: on H100 it returns tag 0xa for a physical generic shared address (shared bit 0x2 plus
  cluster-shared bit 0x8), for G/S/L queries; its query predicate still identifies the requested
  space. SM89's corresponding physical probes return 0x2. The Hopper anchors supply overlapping
  shared and cluster-shared ranges; the reference and runtime permit this overlap and combine the
  bits, while rejecting other ambiguous provenance maps.

### Descriptors and load predicates

- Memory descriptors (one-off probes in a scratch kernel and the `desc` fixture in
  `tests/cases/memory.py`): `desc[URx]` is PTX's 64-bit L2 cache policy. ptxas passes a
  `createpolicy` result or a policy operand unchanged into URx, and `c[0x0][0x118]`, the driver's
  default descriptor that every SM89 kernel loads, was 0. `createpolicy` values all set bit 60.
  Fractional ones put the primary priority in bits 57-58 (unchanged 0, evict_first 1, evict_last 2,
  evict_normal 3), a secondary evict_first in bit 56 and the fraction in bits 52-55
  (ceil(16f) - 1). Range ones set bit 59 and carry their window in the low bits. No descriptor
  changed a loaded or stored value. Descriptors with bit 59 clear never trapped: 40 random values,
  every single bit but 59, all 75 fractional `createpolicy` results, and 0. Of 34 with bit 59 set,
  17 trapped (CUDA_ERROR_ILLEGAL_INSTRUCTION), among them bit 59 alone and range tags with fraction
  bits; the rest, including `createpolicy.range` results, ran normally. The `desc` fixture runs
  LDG, STG and generic ST/LD (into shared, local and global memory) through bit-59-clear
  descriptors built from each thread's inputs. A descriptor is a uniform register that `R2UR`
  fills, so the GPU likely uses one lane's value per warp: the fixture establishes the accesses,
  not one descriptor per thread; the emulator, running threads alone, uses each thread's own. PTX
  rejects `.L2::cache_hint` on `.local`, so LDL/STL descriptor forms were not run.
- Descriptor visibility (shared native probes): LDG, generic LD into shared storage, and LDL with
  descriptor bit 59 alone trap with CUDA status 715 even when bit 101 is clear
  (`e_desc=noexp_desc`, descriptor omitted from disassembly), also when the selected pair is
  UR8/UR9, independent of the wrapper's UR4/UR5 default descriptor. Bit-59-clear descriptor cases
  pass for both e_desc settings. The emulator reads the selected descriptor in both forms and
  conservatively rejects range forms; this does not establish every range descriptor's behavior.
- LDG/LD `Pnz` and `Pu` (one-off patched-LDG probes; the `pnz` fixture in `tests/cases/memory.py`;
  generated probes in `research/ldg-predicate-probes.json` and
  `research/ldg-predicate-observations-SM89.json`): a false `Pnz` (after its `!`) makes `Rd` 0 and
  accesses no memory, so an unmapped address doesn't trap. A true one loads normally. The md also
  writes `Pnz` (it is a producer in the latency tables), but the register kept its value in every
  case: true or false, zero or non-zero data, any prior state. Ordinary completion clears `Pu`:
  the nine reproducible scenarios cover both old predicate values, zero/nonzero data, zero-fill,
  Pu/Pnz aliasing, signed narrow loads, 64/128-bit loads and the four prefetch labels. Aliasing
  reads the original Pnz before clearing the shared predicate. A false instruction guard preserves
  Pu and the destination data register. An unmapped address still traps with `Pu` set
  (CUDA_ERROR_ILLEGAL_ADDRESS). No exceptional condition producing Pu=1 has been identified; other
  architectures use the same inferred rule.

### Atomics and reductions

- ATOMS.POPC.INC.32 ([probe and raw observations](../research/popc_inc/README.md)): for a uniform
  shared address (`Ra=RZ`, UR2 plus offset), **every participating lane receives the same old
  counter value** (not `old + rank`), and memory becomes `old + popcount(participating_mask)`
  modulo 2^32. With counter 10 and lanes 0, 2 and 5, the register results are 10, 10, 10 and memory
  ends at 13. Forty-four scenarios cover predication and exited lanes, full/sparse/single/zero
  masks, overflow, offsets 0/+16/-16, destinations R8/RZ, and repeated executions. Four ordinary
  ATOMS.ADD controls return distinct old values, confirming the wrapper captures individual lanes.
  CUDA 13.0.88 ptxas emits the RZ form for discarded-result shared increments on
  SM80/SM89/SM90/SM100 at O1–O3; consumed results use ATOMS.ADD, SHFL and explicit rank arithmetic.
  The returning words were synthetic, not compiler-generated; the returning form is not supported
  until a real use is found, and the IR remains lane-scoped. Nonzero/nonuniform Ra, other
  architectures' return values and competing warps are untested. The capture's MEMBAR.ALL.CTA is
  separate from the target, so these probes establish values, not intrinsic memory-ordering
  guarantees or verification coverage.
- `ATOMG`: 384 integer discovery cases distinguish ADD, signed MIN, unsigned MAX, INC, DEC, EXCH,
  and CAS, including destination aliases with the address/source registers and RZ sinks. Ordinary
  completion clears Pu. Returned values and memory updates agree with `tests/refs/atomic.py`'s
  integer rules.
- Floating atomic ADD: FP32 flushes input and result subnormals, rounds RN-even, and produces
  positive `0x7fffffff` for NaN/invalid results. Packed FP16 retains subnormals and produces
  `0x7fff` independently per half. FP64 retains subnormals; it preserves a NaN operand's bits
  without quieting signaling NaNs, preferring the source value over old memory when both are NaNs.
  Opposite infinities give `0xfff8000000000000`. 136 observations and 56 FP64 follow-up
  observations cover signed zero, ties, overflow, cancellation, and exceptional values; these rules
  have independent references.
- `RED.E.ADD.STRONG.GPU` with the implicit memory descriptor and 32-bit operands: 11 generated
  single-instruction observations agree with unsigned atomic addition, including wraparound. The
  SM80 encoding found in vine has the same decoded form; SM80 was not tested.
- RED word `8e79000e1100000086e7100c00e81100` (little-endian bytes): all 14 observed memory results
  match the F32.FTZ.RN addition reference. REDG on SM90 is unverified on hardware.
- Regression: all 1,102 hardware-runnable atomic/matrix shared cases (at the time of the atomic
  investigation) passed their independent references. Four atomic contention fixtures pass: 32/64-bit
  ADD within one warp and across two blocks. Each returned old value selects an output slot, so the
  comparison checks unique, contiguous old values without assuming a hardware thread order.
- `SAFEADD.64` is not ordinary integer ADD: 48 discovery observations include changed returned bits
  and memory tag bits. Its encoding, update, and returned predicate are unresolved; it remains
  opaque.

### Async copies

- ptxas lowers cp.async issue/commit/wait to LDGSTS, LDGDEPBAR (with an assigned write scoreboard),
  and DEPBAR.LE. False Pnz zero-fills in both ordinary and ZFILL forms. Dependency waits and encoded
  scoreboard waits make completed copies visible in shared memory. The cooperative regressions
  cover 4/8/16-byte copies, two blocks, thresholds 1/0, empty groups, scoreboard 3, deferred
  barriers, and packed uniform operands.
- Twenty-four LDGSTS observations capture P0 and shared bytes after commit/wait: P0 retains its
  original value for both predicate inversions, ordinary/ZFILL, and 4/8/16-byte copies. This
  supports an identity write to Pnz, matching the md's read/write role. The dependency-aware `async`
  device adapter permits referenced single-instruction regression captures.
- Packed uniform form: URn is the 32-bit shared address component and URn+1 is the high word of the
  cache policy; adding the entire UR pair as an address is incorrect. `async-packed-SM89.json`
  (32 LDGSTS.32 observations across UR6/UR7 and UR12/UR13, ordinary/ZFILL, predicate inversion,
  true/false P0): every zero packed policy traps with CUDA status 715; every policy `0x10000000`
  completes normally. This validity check precedes Pnz's zero-fill decision. Unlike ordinary 64-bit
  cache-policy operands, the packed high-word form cannot use zero as its policy. Other packed policy
  values are unverified.

### Packed 256-bit LDG/STG

445 autocase observations (with UIADD3.64) match the references for the descriptor LDG/STG.256
classes. With bytes 0 through 31 and mask 0x55, LDG into printed R4, R8 returned words 0 and 2 in
R8:R9 and words 4 and 6 in R4:R5. STG from R8, R12 containing their register indices left the odd
words unchanged and wrote 8, 9, 12, 13 to the even words. CUDA 13.0 Compute Sanitizer initcheck
reported zero errors with all words initialized, with excluded word 1 missing, and even with
selected word 0 missing; memcheck likewise reported zero errors with 32, 28 and 24 bytes allocated
although selected word 6 needs 28 bytes. Neither establishes masked read behavior. The logical
access rule comes from PTX and the compiler trace in
[the ptxas notes](../research/ptxas/ptxas-finalizer-notes.md). No SM75 or SM120 hardware was used.

### Cache control

Sources, compiler hashes, decoded words and observations are in `research/additional-opcodes/`.
Other architectures have compiler/specification evidence, not these SM89 observations.

- Compiler mapping (ptxas 13.4.92; `cache-controls-13.4.json`, `cache-standalone-13.4.json`):
  CCTL.D.PF1 for global L1 prefetch and CCTL.D.PF2 for global L2 prefetch. On SM80 and newer, L2
  evict-last prefetch emits PML2; applypriority L2 evict-normal emits DML2, and discard L2 emits
  RML2. SM75 rejects the latter PTX operations. Local L1 prefetch emits CCTLL.PF1, and the PTX 9.4
  32-byte valid-address prefetch emits a destination-sink LDG.U8 on SM90 and newer. The uniform
  prefetch probes emit CCTL.D.PF1; they do not establish cache-selector U. These mappings establish
  compiler intent, not cache-state verification. Reproduce with
  `PTXAS=/tmp/additional-cuda-13.4/ptxas nice uv run python -m research.cache_controls_trace
  --out /tmp/cache.json --sources /tmp/cache-sources`, adding `--standalone` to omit the preceding
  global load.
- PTX 9.4 specifies prefetch and priority operations as cache effects, while discard permits
  unstable indeterminate values in the selected 128-byte range. RML2 therefore cannot be treated as
  an ordinary prefetch or an unconditional no-op; it is unimplemented.
- Values (`cache-controls-SM89.json`: compiler-generated before/after volatile global-load
  observations for six cache operations, three repetitions each; reproduce with
  `PTXAS=/tmp/additional-cuda-13.4/ptxas nice uv run python -m research.cache_controls_observe
  --out /tmp/cache-controls.json`): the requests preserve memory values. Twelve independent
  cooperative regression kernels pass: CCTL.D.PF1/PF2/PML2/DML2 with P0, inverted P0 and an
  always-true predicate, each executing its target and comparing 64 outputs across two CTAs. This
  does not establish physical cache residency, eviction timing or cache performance. The
  implementation records explicit requests completed under the SC model; its ordinary 32-bit
  address behavior is inferred from the address encoding (hardware probes use paired E addresses).
- Whole-cache invalidation (`cache-invalidation-13.4.json`: eighty compiler probes across ten
  architectures, varying only the polling load's semantics and scope): GPU/system acquire loads emit
  CCTL.D.IVALL; the corresponding relaxed loads do not; both emit YIELD. Reproduce with the pinned
  compiler selected through `PTXAS`: `nice uv run python -m research.cache_invalidation_trace --out
  /tmp/invalidation.json --sources /tmp/invalidation-sources`.
- CCTL.D.IVALL invalidates: a one-block warmed-payload probe does not distinguish it from a NOP
  replacement or a false instruction guard, but the cross-block probe does. Consumers cache zero and
  announce readiness through an atomic counter; the producer waits for every consumer, writes 42,
  then publishes a release flag; consumers acquire the flag before reloading the cached payload.
  All warm-up values are zero, every consumer observes the release flag, and no bounded loop
  exhausts its limit. Across three repetitions of sixteen and thirty-two blocks, all 4,416
  consumers read 42 with CCTL.D.IVALL, and every consumer reads stale zero with NOP or a false guard
  instead; producer outputs remain 42. `cache-invalidation-cross-SM89.json` includes source, image
  hashes, patched words, readiness/flag values and polling counts; reproduce with
  `nice uv run python -m research.cache_invalidation_observe --cross-block --out
  /tmp/invalidation-cross.json`. Three independent SASS regression fixtures pass, each comparing all
  64 lane outputs after a two-block handoff, with the invalidation unconditional, enabled by an
  inverted producer predicate, or enabled by the acquired flag; they omit YIELD. The SC runtime
  records the invalidation and advances an internal generation for each enabled request; logical
  memory already exposes the latest stores, and physical cache contents, weak-memory outcomes and
  timing are not simulated. Other cache selectors and whole-cache operations are unresolved.

## Warps, threads and control flow

### Collectives

- Multi-thread forms (cooperative fixtures, all lanes active): SHFL IDX/UP/DOWN/BFLY follow PTX
  shfl.sync exactly (524288 lane results with random b and c; UP's bound
  `(lane & seg) | (clamp & ~seg)` is a lower bound, the other modes check only `j <= bound`, so BFLY
  may leave the segment downward; b's bits above 4 and c's other bits are ignored), VOTE ANY/ALL/EQ
  and the ballot, and shared memory across BAR.SYNC between four warps.
- MATCH, REDUX and VOTEU (cooperative fixtures in `tests/cases/threads.py`, 16 warps each, all
  lanes active) follow PTX `match.any/all.sync` (U32 and U64), `redux.sync` (add, and/or/xor,
  min/max unsigned and signed) and `vote.sync` ballot. ptxas emits VOTEU only for `activemask`
  (UPT, PT); the VOTEU fixtures hoist the predicate's LOP3 above it and patch Pp to P0 and !P0.
- Divergent warps (fixtures `div_*` in `tests/cases/threads.py`, kernels in
  `tests/kernels/threads_semantics.cu`): with only the lanes whose C bit 0 is set executing
  (patterns 0x55555555, 0x0000ffff, 0xaaaaaaaa, a single lane, ...), VOTE ballot/any/all and REDUX
  add/and/or/min range over the executing lanes, and the hardware activemask equals that set. SHFL
  (all four modes; shared cases in `tests/cases/threads.py`, observing Pu too): a valid source lane
  that is not executing the shuffle (idle at the reconvergence point or exited, even with a
  non-zero register) returns 0 with Pu true; an out-of-range source keeps the lane's own value with
  Pu false. In the compiled `__reduce_*_sync` kernels, the bare `REDUX` mnemonic is the AND
  reduction (`.SUM`, `.MIN`/`.MAX` with `.S32` for signed, `.OR`, `.XOR` are the others). ptxas puts
  `BRA.DIV UR, slow_path` (or `BRA.CONV UR, fast_path`) with UR = `__activemask()` before each
  `*_sync` intrinsic.
- PTX votes: a CUDA 13.0.88 PTX kernel computed `vote.sync.any.pred` and `vote.sync.all.pred` on
  `%laneid < n` with mask 0xffffffff. For n = 0, 1, 32 respectively, every SM89 lane returned 0, 1,
  3 with ANY in bit 0 and ALL in bit 1. For SM90 and SM120, ptxas compiled explicit votes followed
  by bra or bra.uni to separate VOTE and branch instructions, so this does not establish the fused
  BRA.U.ANY encoding's hardware behavior.

### Branches

- BRA.DIV/.CONV `[~]URb` (`research/bra_div/probe.py`, 88 generated single-instruction probes;
  regression cases `divergence_branches` in `tests/cases/control.py`): a lane is diverged when URb
  (inverted by `~`) names it and it is alive without executing the branch, e.g. waiting at a BSYNC;
  exited lanes never are, so with only exited inactive lanes CONV is always taken and DIV never.
  DIV is taken when some lane is diverged, CONV when none is, and neither when Pp is false; whether
  the observer lane is in URb doesn't matter. Tested with every inactive lane exited or every one
  waiting at a `BSSY`/`BSYNC` barrier.
- BRA after a partial deferred BAR arrival: in the synthetic `sync_deferred_branch_div`/`conv`
  cooperative fixtures lanes 0–15 issue `BAR.SYNC.DEFER_BLOCKING 0, 32`, all lanes execute
  `BRA.DIV` or `BRA.CONV` with UR0 = `0xffff`, and lanes 16–31 subsequently issue `BAR.ARV 0, 32`.
  DIV is untaken in all 32 lanes; CONV is taken in all 32 lanes (the lane groups are not split).
  The raw discovery observations are in `.cache/ordered-gate/deferred-branch-gpu-observation.json`;
  the independent expected outputs are in `tests/refs/control.py`.
- BRA.U: a full warp takes `BRA.U PT, UPT`. With P0 true only in odd lanes, `BRA.U P0, UPT` and
  `BRA.U !P0, UPT` both fall through in every lane. Negating UPT prevents the branch in all tested
  cases. SM89 lacks the USEL field available on SM90 and later.
- `BRX` without a depth modifier uses next PC + a 64-bit register pair + the signed immediate byte
  offset. Three cooperative GPU fixtures distinguish positive/negative targets and Pp inversion.
- [Nested calls](../research/call_depth.py) (#176, SM89 RTX 4070 Laptop, driver
  595.112.07). Both INC/DEC and NOINC/NODEC give the same observations. Inside a uniform
  absolute outer call, an inner `@P0 CALL.ABS R4 0xa0` or immediate `@P0 CALL.REL`
  to the same target selects all, no or the low 16 lanes.
  BMOV MACTIVE in the inner callee reports exactly the participating mask when executed.
  With R6 from LEPC at outer entry, `RET.ABS R6 0x60` executes the marker immediately
  after the inner call and offset 0x70 skips it. A predicated return to 0x70 for lanes
  below 8 followed by a return to 0x60 skips the marker only for participating lanes
  below 8. The outer return uses the relocated R20 pair.
  BMOV API_CALL_DEPTH reads zero inside the inner callee. Writing 3, 31, 32 or 33 before the
  uniform inner call gives the same value on its first instruction in both modes. Both
  unconditional and uniformly true guarded calls execute even at 32 and 33. Thus the
  [counter model](https://gh.evko.io/crucible-notes/ptxas/sass-isa/control-flow.html)
  does not predict the visible register in this CUDA kernel. The compiler option selects
  instruction encodings. The legacy fragment measurements below establish a separate
  execution-dependent effect on the visible counter. The hardware mechanism selecting
  that behavior and interactions with barriers and exit remain open.
  Compiler evidence (ptxas 13.0.88, SHA256
  `daba837a68265cae38c832d13399b61dab811891de9b8914defddef143b849f2`):
  compiling `tests/kernels/lepc.ptx` with `-arch=sm_89 -c -pic=false`, configuration
  word +0x8c is zero at both function initializations. Setting
  `*(int*)($rbx+0x8c)=1` at 0x7f8ffe on both hits sets function +0x586 bit 0.
  The entire object changes only at instruction bit 86 of CALL.ABS and RET.ABS,
  selecting INC and DEC. The call helper at 0xbe9260 inverts this flag. The return
  helper at 0xbe9280 can also select NODEC based on function and resource-owner
  flags. A separate SM89 noinline integer increment compiled with CUDA 13.0 nvcc
  uses CALL.ABS.NOINC and RET.ABS.NODEC with `-G`, and CALL.REL.NOINC and
  RET.REL.NODEC with `-O3`. The [ptxas GPU probe](../research/ptxas_call_depth.py) checks that both
  linked images differ only at those two bits before and after instrumentation.
  It preserves the compiler's CALL and RET and reads API_CALL_DEPTH on callee entry
  and after return. All 32 lanes in each variant read (0, 0) without initialization
  and (s, s) for each seed s in {3, 31, 32, 33}. An unmatched DEC after NOINC
  leaves 0 and 3 unchanged too. CUDA-GDB 13.0 with a breakpoint at `anchor`
  (ignore the first seven hits to stop at INC with seed 32) reproduces these values
  without a hardware stack exception. The stopped PC points to the callee's first
  BMOV. This provides no observation inside the driver's handler.
- SM89 [BMOV round trip](../research/call_depth.py), RTX 4070 Laptop, driver
  595.112.07. With no call in the executed path, writing 3, 31, 32 or 33 to
  API_CALL_DEPTH and reading it back gives that value in every lane. Writing zero
  then reads back zero.
- Static driver evidence for #176 (Linux libcuda.so.595.112.07, SM89 embedded ELFs,
  file offsets specific to this build). At 0x21bcb74, traphandler uses LEPC R12
  at 0x400 and CALL.ABS to do_read_trap_reason at 0x410. Helpers return via
  RET.ABS R12 0x20. At 0x21e0aec, handle_continuation reads API_CALL_DEPTH at
  0xee0, stores it at [R2+0x174] at 0xf10, clears it at 0x1130 and restores it
  at 0x70d0 from the load at 0x70a0. A second save/clear occurs at 0x8020/0x8270.
  This establishes context preservation. No automatic increment follows from it.
  Across 134 SM89 text sections containing `syscall` in their names, all 738
  CALLs use NOINC and all 123 RETs use NODEC.
- Vulkan ray tracing (same GPU and driver). A ray-generation shader passes its
  launch x coordinate to executeCallableEXT with index x & 1 and stores the result
  in a buffer. The callable computes 7*x+1. The pipeline cache's Zstandard records
  contain SM89 ELFs for two ray-generation sections and one callable section.
  All three return via RET.ABS.NODEC R4 0x0. None contains CALL or BMOV.
  This covers compiled shader bodies only, excluding runtime dispatch.
- OptiX 9.0 headers, CUDA 13.0 nvcc `-arch=sm_89 -rdc=true -ptx`, same GPU and
  driver. A compiled ray-generation program calls a recursive direct callable
  then a recursive continuation callable. In the module cache ELFs, ray generation
  uses CALL.ABS.NOINC R14 at 0x120. The direct callable uses CALL.ABS.NOINC R2
  at 0x170, saves and restores B3 with BMOV, and returns via RET.ABS.NODEC R6.
  Ray generation and the continuation callable each split into two sections, all
  returning via RET.ABS.NODEC R4. No section accesses API_CALL_DEPTH. These are
  static results for the generated program, excluding OptiX runtime dispatch.
- SM89 [branch and recursion probes](../research/call_depth.py), RTX 4070 Laptop,
  driver 595.112.07. BRA and BRX (R6:R7 = 32, displacement -16) skip one marker
  when taken. The marker and target BMOV agree in all 32 lanes for both predicate
  outcomes, plain/INC/DEC and seeds 0, 3, 31, 32, 33. All 60 cases preserve the seed.
  A bounded recursive CALL.REL chain at 1, 31, 32, 33, 256, 4096 and 65536 calls
  reads zero at the bottom with either INC/DEC or NOINC/NODEC. Each lane reports
  N+1 entries including the initial invocation and completes N RET.ABS transfers to
  a shared decrement site. This uses a fixed register footprint and no per-call
  local memory. It tests uniform nesting, excluding divergent stack exhaustion.
- Compiler option provenance for #176. In ptxas 13.0.88, an access watchpoint on
  configuration +0x8c in the LEPC compilation observes the configuration clear
  at 0xc1b7d0 and an explicit zero store at 0xc1b8fe, with no override before
  function initialization. In Linux libnvidia-gpucomp.so.595.112.07 (module offsets),
  `ManageAPICallDepth` at 0x45654ea is named at 0x22b51e7 for options byte +0x46
  bit 7. Dispatch table 0x436d608 entry 136 selects 0x21536a7, which writes that bit.
  The default initialization at 0x21528e5 clears it. Code at 0x4014e13–0x4014e24
  copies it to configuration +0x8c. The load at 0x2c762ed and packed store at
  0x2c76573 set function +0x586 bit 0. The CALL selector at 0x3a8db30 inverts it.
  In the uncached OptiX compile, all four helper invocations saw bit 0 clear.
  Setting bit 7 at 0x4014e13 in GDB made all four see it set. This identifies
  the compiler option. The Vulkan ray-generation and callable shader compilation
  also left it clear.
- [OpenGL compute probe](../research/gl_call_depth/subroutine.cpp), SM89,
  Linux 595.112.07. The EGL OpenGL path bypasses the option-136 dispatch.
  In libnvidia-gpucomp, 0x3bdca1f writes the constant 1 directly to configuration
  +0x8c. The preceding comparison sets flags used by the following SETNE at
  0x3bdca29 and does not predicate the store. Both a GLSL subroutine uniform
  selecting sin or exp and a plain sin control reach this store. The subroutine
  shader reaches the CALL selector with function +0x586 bit 0 set.
  In a 640-byte compiler output window the indirect CALL.REL R2 at +0x80
  is followed by BRA.DEC to the next instruction at +0x90 (target +0xa0).
  Both subroutines use RET.REL.NODEC R0. Forcing the configuration word to zero
  immediately after the store changes only CALL bit 86 in this window. BRA.DEC
  remains present.

  On the RTX 4070 Laptop GPU, the execution variant dispatches one warp twice,
  selecting exp and sin. The debugger matches the compiler and the 41-instruction
  shader by SHA256 before replacing four POPC instructions with BMOV reads.
  These read before CALL.REL (INC), inside each subroutine before RET.REL.NODEC,
  and after the caller's BRA.DEC. The control transfers are unchanged. With no
  initialization, all three reads give zero. Replacing the unused bounds fallback
  initialization with a BMOV write of 3, 31, 32 or 33 gives the seed at all three
  points. All 32 lanes also return the expected exp(0.5) or sin(0.5). A MACTIVE
  control returns the full-mask value rounded to 2^32 by the shader's unsigned
  integer to float conversion. Thus enabling ManageAPICallDepth in this OpenGL
  compute path does not produce a visible increment. These probes do not test
  other shader stages, divergent subroutine selection or privileged execution.

- [Legacy OpenGL fragment probe](../research/gl_call_depth/legacy.cpp), same SM89
  RTX 4070 Laptop GPU and driver 595.112.07. **API_CALL_DEPTH changes in this
  fragment program.** In a 4.6 compatibility context GL_MAX_PROGRAM_CALL_DEPTH_NV
  reports 32 for vertex and fragment programs. The driver rejects recursive CAL
  during compilation. Distinct labels allow nonrecursive nesting. A 1×1 RGBA32F
  draw completes at depths 1, 2, 8, 31, 32, 33, 34 and 64. Both entry and unwind
  counts equal the requested depth and the final caller writes its completion marker.
  [NV_fragment_program2](https://registry.khronos.org/OpenGL/extensions/NV/NV_fragment_program2.txt)
  specifies termination on overflow. No termination at 32 was observed.

  The [instrumentation](../research/gl_call_depth/legacy.py) follows direct
  CALL.REL targets and verifies the compiled instruction bytes by SHA256 before
  modifying them. At depths N = 31, 32, 33, 34, 64, BMOV reads selector 29 in the
  deepest subroutine and after the outermost RET.REL. Green and alpha carry the
  converted values. Red carries the raw final bits and blue still counts unwinds.

  | Innermost pair | Deepest | After return |
  |---|---:|---:|
  | INC / DEC | N | 0 |
  | NOINC / NODEC | N − 1 | 0 |
  | INC / NODEC | N | 1 |

  Reading MACTIVE instead at the deepest point gives 15. A CUDA control using
  direct CALL.REL and register RET.REL preserves zero or a seed of 3 inside and
  after the call for all four selector pairs. Instruction form alone cannot
  explain the difference. The fragment stage and legacy programming interface
  have not been separated experimentally.

  Reproduce the selector check from the repository root with the recorded driver
  and [GDB script](../research/gl_call_depth/trace.gdb). The first loop checks
  compiler selection without dispatch. The second executes the instrumented shader.
  Zero selects an unseeded read and 4294967295 selects the MACTIVE control.
  The legacy runs check the original and instrumented fragment programs.

  ```bash
  dir=$(mktemp -d)
  nice g++ research/gl_call_depth/subroutine.cpp -lGL -lEGL -o "$dir/gl"
  trace_shader() {
      nice gdb -nx -batch --return-child-result -iex 'set debuginfod enabled off' \
          -ex "$1" -x research/gl_call_depth/trace.gdb --args "$dir/gl" "${@:2}"
  }
  for flag in 0 1; do
      trace_shader "set \$force_off=$flag"
  done
  for value in 0 3 31 32 33 4294967295; do
      trace_shader "set \$probe=$value" "$value"
  done
  nice g++ research/gl_call_depth/legacy.cpp -lGL -lEGL -o "$dir/legacy"
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json nice "$dir/legacy"
  for mode in depth active paired nodec; do
      nice gdb -nx -batch --return-child-result -iex 'set debuginfod enabled off' \
          -ex "set \$legacy=\"$mode\"" -x research/gl_call_depth/trace.gdb --args "$dir/legacy" "$mode"
  done
  ```

  Independent [SM120 observations](https://github.com/cicuvc/nvidia-sass-document/blob/58d8d712eb63aaa7d9e22c7174cd7006c188d9f2/notes/sm90/instr/call.md#L116-L120)
  report unchanged API_CALL_DEPTH for all four CALL/RET depth combinations,
  including a nonzero seed. The same source distinguishes Rpc writes by target
  form. Those observations do not establish SM89 Rpc behavior.
- [Static vine-corpus scan](../research/vine_call_depth.py) at 51c98b2d9 (#176).
  The 25 archived SASS files with depth-changing calls contain 61 SGEMM sections
  counting repeats (488 CALL.REL, 61 RET.ABS). Across 4,233 distinct cubins by SHA256,
  including functions outside the archived launch paths, 64 SM80 and 612 SM89 sections
  match. In 520 sections eight unconditional calls share one target, in 156 four do.
  Every call follows LEPC and the single RET.ABS uses that register plus 0x20.
  In gemm_8e02d6b04d1e, ampere_sgemm_128x128_nn saves 0x3e50 in R64:R65,
  calls from 0x3e60 to 0x4550, and returns at 0x4a40 to 0x3e70. The shared
  epilogue stages results through shared memory and predicates global stores.
  None of the 676 sections reads or writes API_CALL_DEPTH with BMOV. This gives no evidence
  that the depth selector is required or that a counter is consumed.
- LEPC (SM89 and SM90): plain LEPC writes the **current instruction's absolute address** to its
  64-bit destination pair. SM90's immediate form writes
  `(instruction address + 16 + sign_extend(sImm58)) mod 2^64`, so a zero immediate differs from
  plain LEPC by 16. Generated probes independently anchor the kernel address through an ELF type-2
  code-symbol relocation; 36 SM89 and 288 SM90 scenarios cover two register pairs, RZ, both
  predicate polarities and disabled writes. SM90 immediates include 0, 1, -1, 16, -32 and both
  signed 58-bit extremes. Logical high-address tests translate the actual GPU code base; they do not
  control the GPU's load address. Separately compiled/linked PTX fixtures call a type-56/57
  relocated absolute function pointer and return LEPC minus that pointer at callee offsets 0, 16, 64
  and 128 (32 lanes). Return-construction fixtures use plain LEPC plus a carry chain before
  `CALL.ABS.NOINC`, or immediate LEPC on SM90, and return through `RET.ABS.NODEC`. Five SM89 and
  nine SM90 fixtures pass. These are synthetic LEPC words in generated/compiled wrappers;
  [raw observations, compiler identity and reproduction](../research/lepc/README.md).

### Reconvergence and barriers

- The nine `sync_*` fixtures in `tests/harness/synchronization.py` pass on SM89. They exercise
  divergent and nested BSSY/BSYNC, ID reuse, predicated membership, exited participants, ordinary
  and deferred BAR generations, independent IDs with 32-thread counts, register/immediate ID and
  count operands, and a shared-memory exchange combining reconvergence, deferred BAR and MUFU.RCP.
  Each fixture asserts that its target instructions were visited in emulation. BSYNC falls through
  to its next instruction even when the recorded BSSY target is farther away. Exited lanes do not
  prevent convergence or a default-count block barrier from completing. Python, native and Ghidra
  run the fixtures under round-robin, reverse and reproducible seeded orders, including partial
  warps and invalid/incompatible waits.
- Convergence masks: in a 32-thread block, writing 0x55555555 to B0 and reading it with
  BMOV.32.CLEAR returns 0x55555555 in all 32 lanes, also after BSSY with all lanes and BREAK in odd
  lanes. With only odd lanes executing BMOV.32.CLEAR RZ, B0, the next read returns zero in every
  lane. A clearing copy from B0 to B1 preserves all 32 set bits. The disjoint BSSY fixture also
  passes.
- Deferred barriers: `research/deferred_barrier.py` compiles the divergent timing kernels in
  `tests/kernels/deferred_barrier.cu`, verifies the compiler's DEFER_BLOCKING encoding, then
  compares patches retaining the original scheduling controls except where named.
  `research/deferred-barrier-SM89.json` records code, patches, tool versions/hashes and eight raw
  repetitions per variant. One warp delays its arrival by 200,000 clock ticks. With
  DEFER_BLOCKING, the earlier warp's subsequent global-timer sample precedes the delayed arrival by
  about 91–92 microseconds; ordinary BAR.SYNC removes that lead. Assigning a read scoreboard to the
  deferred BAR and waiting for it in the timer's request bits does not force the timer to wait.
  Inserting LDS, MUFU.RCP, S2R or BRA before the timer removes the lead even without an explicit
  dependency wait; replacing LDS with a fixed MOV preserves it. The timing consumer's data operand
  is zeroed in every variant so that a loaded value cannot be mistaken for elapsed time. A deferred
  barrier therefore blocks at the next decoupled instruction issue on these forms, not at every
  following instruction or solely at an explicit scoreboard wait. The runtime applies the machine
  description's decoupled classification to other instructions by inference.
- `BAR.RED` and `B2R.RESULT`: POPC returns the number of true input predicates. AND/OR return
  `0xffffffff` for true and 0 for false. Pu is result != 0. Every participant arrives even when its
  reduction predicate is false. Thirteen cooperative regression fixtures cover predicate inversion,
  64 participants, sinks, and barrier reuse; their GPU passes are recorded.
- B2R state (cooperative discovery; whole-kernel sources and outputs in
  `research/additional-opcodes/b2r-*-SM89.json`; reproduce with `nice uv run python -m
  research.barrier_state_observe --extended --out /tmp/b2r.json`, and `--partial-warps` for mixed
  reductions and partial CTAs):
  - Initial BAR, WARP and RESULT reads return zero. `WARPSYNC` leaves WARP zero. Completed ordinary
    `BAR.SYNC` sets RESULT to its actual participant count, including partial warps (17, 33 and 45
    threads). Later ordinary barriers overwrite earlier reduction results. Ordinary results exclude
    exited threads, including whole and partially exited warps (`b2r-exited-SM89.json`).
  - WARP returns RESULT's low eleven bits. True AND/OR reductions return RESULT=0xffffffff and
    WARP=0x7ff; mixed AND returns zero, and mixed OR returns the true encoding. POPC returns the
    number of true lane predicates.
  - Pending BAR state is
    `tag << 28 | expected_warps << 20 | accumulated_threads << 8 | arrived_warps`. The expected
    field is the explicit encoded count in warps, or zero for an implicit count. Tags are 8 for
    SYNC/ARV, 9 for POPC, 10 for AND and 11 for OR. Staggering arrivals in both orders distinguishes
    arrival counts from warp identities. `b2r-pending-values-SM89.json` distinguishes the
    true-thread accumulator from an arrival counter: POPC counts 0, 1, 2, 15, 16, 17 and 31
    increment it in units of 256. SYNC, ARV, POPC and OR count true inputs; AND counts false
    inputs. Completion clears the selected BAR state.
  - Result delivery (`b2r-arrival-results-SM89.json`): an earlier nonblocking ARV retains its prior
    RESULT even after the BAR state clears; the completing warp receives the result. Blocking and
    deferred barriers deliver results to all waiting participants.

### Launch geometry and partial warps

The 43 `launch_geometry` fixtures pass on SM89. Three launch shapes check all six TID/CTAID
coordinates, blockDim/gridDim.xyz and lane IDs against independently enumerated block-major,
X-fastest coordinates:

| Grid | Block |
|---|---|
| (2, 3, 1) | (3, 2, 1) |
| (2, 1, 3) | (2, 3, 2) |
| (1, 2, 2) | (1, 1, 3) |

Four cooperative fixtures launch grid (2, 2, 1) with blocks (1, 1, 1), (17, 1, 1), (3, 11, 1) and
(3, 3, 5). Ballots contain exactly the existing lanes whose input is odd; shuffles read lane 0 of
each block-local warp. WARPSYNC with a full member mask completes for partial warps, as do block
barriers around shared-memory exchanges. Every block's inputs differ, checking shared-memory
isolation. The fixture patches ptxas's converged-sync NOP into WARPSYNC; on SM89 it uses immediate
mask `0xffffffff`. The SM90 fixtures have independent reference expectations and run in the CPU
engines only.

### YIELD

CUDA 13.0.88 ptxas inserts `YIELD` and `CCTL.IVALL` between an acquire GPU load and its consumer in
the bounded loop retained as `research/additional-opcodes/control-acquire.ptx`; the producer uses a
release GPU store. `nice uv run python -m research.control_observe --out PATH` reproduces 32 launches
with producer threads 0, 15, 31 or 63 and blocks of 64 or 128 threads, each polling loop capped at
1024 iterations. All consumers observe one with the original YIELD, a NOP replacement, a false Pp
operand, or a false instruction guard (`yield-scheduling-SM89.json`, with compiler and image
hashes). `yield-poll-counts-SM89.json` records the number of polling loads: all 32 launches execute
the polling path, each consumer loads one or three times, and every producer has zero polling
loads. The four YIELD variants produce identical per-lane flags and counts for each launch
geometry. This confirms activity on the path containing YIELD but does not distinguish its
scheduling behavior; YIELD's state transitions are unresolved and these observations earn no
verification credit.

## Encoding

- Starred encoding literals: `BITS_3_83_81_Pu=*7;`-style starred literals are ignored by the
  decoder but ptxas writes them. Plain `IMAD` with bits 83:81 = k < 7 clears `Pk` (checked for
  P0-P3; [above](#integer-and-predicate)); ptxas emitted 7 in 623 of 623 plain IMAD words in the
  repo's compiled kernels, and all 9 starred field/value kinds occurring in 10,152 ptxas-emitted
  instructions matched the md literal every time. The encoder (`sass.assemble.encoding`) writes
  them in strict and permissive modes.

## Open hardware questions

- SM75-only half forms. SM75-only encodings must run on SM75 hardware, not SM89; SM89 observations
  do not settle these. Supplied hypotheses (not observations):

  | Form | Inputs | Half-rounding hypothesis | Alternative to distinguish |
  |---|---|---|---|
  | HMUL2.F32 H0_H0/H0_H0 | `3c01`, `3c01` | `3f804000` | Exact product `3f804008` |
  | HFMA2.F32, three H0_H0 sources | `3c01`, `3c01`, `+0` | `3f804000` | `3f804008` |
  | Two-source HADD2.F32 | `7bff`, `7bff` | Infinity `7f800000` | Finite sum `47ffe000` |
  | Two-source HADD2.F32 | `3c00`, `1000` | `3f800000` | `3f801000` |
  | HADD2 with F32 and H0_H0 sources | `3f801800`, `1000` | `3c003c00` | `3c013c01` |
  | HADD2.FTZ with F32 and H0_H0 sources | `35800000`, `0400` | `04000400` | `04100410` |

  Also test SAT/FTZ with F32-result multiply/FMA; FTZ with an F32 source in each multiply/FMA
  position; mixed-source signs, constants and high lanes in HMUL2/HFMA2/HSET2/HSETP2; widened NaNs
  and ordinary constant-move NaNs; and the full half corpus with default contraction enabled.
  Mixed-input FTZ/FMZ ordering and SM75 NaN bits are unverified.
- MUFU: LG2 model; BF16 reciprocals; packed EX2; SIN/COS outer argument reduction on every
  binary32 input; cross-architecture equivalence beyond the 1,462 sampled inputs.
- Integer: plain IMAD's hidden predicate write is not modeled in the semantics.
- Conversions: other FTZ conversion directions than F2F.FTZ.F64.F32; narrow F2I from BF16 and its
  predicate-result forms.
- Tensor cores: negative additions, internal precision and overflow beyond the probed cases;
  sparse/indexed forms, other shapes and formats, SM75 forms; accumulator predicates other than
  UPT outside the control probes; other architectures' precision and grouping (inferred from the
  paper).
- Memory: addresses inside a generic window but beyond the allocation, 32-bit generic stores, SM90+
  cluster shared windows; the behavior of range descriptors and of `R2UR` with a value that
  differs across lanes; what sets LDG `Pu`; ATOMS.POPC.INC with nonzero/nonuniform Ra, competing
  warps and other architectures; SAFEADD.64; LDSM packed/expanded modes; other packed LDGSTS
  policy values; masked read behavior of LDG.256; memory ordering in general.
- Control: BRA.DIV/CONV with lanes parked at WARPSYNC or a blocking BAR; fragment BRA/BRX depth forms;
  the fused BRA.U.ANY encoding; overlapping B2R generations; the BAR form sharing one physical
  register for both ID and count (excluded from the BAR family); YIELD and cache selectors beyond
  those above. The synchronization fixtures do not establish full YOLO replay.
- SM90 hardware: no SM90 runs for launch geometry, reconvergence/deferred barriers, the half
  requests, the partial-form planner, REDG or the tensor-core numerics.
