# Emulation

Three engines run SASS on a CPU, all from the same lifted semantics (`sass.semantics.lifter`'s
bitvector IR) and the same runtime primitives:

| Engine | Module | Runs | Use |
|---|---|---|---|
| Ghidra | `sass.ghidra_bridge.ghidra_emulate` | the generated SLEIGH p-code in Ghidra's emulator | checking the languages |
| reference | `sass.emulate.reference` | `lifter.lift` + `evaluate.apply`, in Python | the definition; no Ghidra |
| native | `sass.emulate.kernel` | C++ generated per kernel (`codegen`, `cxx`), compiled on first use | speed (equivalence testing) |

The goal of the native engine is equivalence testing: running two kernels (for example a cubin and
ptxas's SASS for a translation of it) over very many inputs, often without a GPU.

## Device functions in cubins (2026-12-16)

`cubin.kernel_image(data, name, base=0x100000)` places the entry section first and
appends each referenced text section once, following relocations transitively.
The emulator uses this contiguous image for instruction fetch and code addresses.
ELF relocation 58 supplies the absolute call target. Relocations 56 and 57 supply
the low and high words of a symbol address plus its signed addend, including
return addresses. Pass a custom base before creating the launch request so
the PC and relocated addresses agree. Use `base=None` to inspect the original
entry bytes, as GPU fixture fingerprints do.

### Native device assertions (2026-12-18)

`launch.kernel_request` includes an optional `kernel.assertions` pair of lists
for zero-addend `__assertfail` references. The first holds direct call offsets
(relocations 58 and 75), including the offsets of linked sections. The second
holds constant-bank pointer addresses (relocation 2), encoded as
`(bank << 32) + offset`. An undefined direct assertion target can stay unlinked.

The native executor checks both instruction and call predicates. It recognizes
direct targets and constant-bank pointers, including pointers copied through
registers. A register call requires all eight pointer bytes in order and a
zero displacement. Arithmetic and overwrites clear the affected tags.

At `LEPC` the generator looks ahead at most 24 instructions for an unconditional
call with a stable target. Conditional calls are checked at the call itself.
A confirmed assertion stops execution and reports the kernel, thread, setup
offset and call offset. The metadata participates in the compilation cache key.
Kernels without it incur no runtime checks or tag storage.

## Whole-kernel requests and the shared scheduler (2026-10-23)

A kernel request (`sass.launch.kernel_request`) gets the same response from every engine:
`{outputs, threads, steps, visited, exit[, trace]}` or `{error}`. Since 2026-11-03,
all engines use the C++ scheduler in `include/sass/run.hpp`. Native instructions execute directly;
Python reference and Ghidra lanes use a C callback adapter. `schedule.py` supplies request
validation, decoded instruction facts, and diagnostics; it contains no scheduling loop.

The callback adapter passes the program base and an array of `sass::Info` records to one
compiled scheduler. Native kernels still compile their instruction bodies. For Ghidra kernels,
each request owns a decode cache shared by its lanes. Entries contain a decoded instruction
and its p-code program, keyed by address, processor context and all 16 bytes read from the
lane's memory. Each execution starts a fresh p-code frame. A suspended lane keeps its own
frame until it resumes. Ghidra's hash-only prototype cache remains disabled.

`scope="launch"` is the default for every engine: global (`ram`) storage is shared across the
launch, shared storage is private to each block, and local storage is private to each thread.
`scope="block"` isolates global memory by block; `scope="thread"` runs isolated threads without
warp collectives. Ghidra routes global memory through one launch state, shared memory through
each block's state, and local memory through each thread's state.
The removed `cooperative` request field raises a migration error. Replace old `False` with
`scope="thread"` and old `True` with `scope="block"`; remove the positional boolean from
`kernel_request` calls and pass scope by keyword.

Launch execution is sequentially consistent with all blocks resident. Each round visits every
block's warps once, executing the live lanes at their lowest PC in ascending lane order.
`schedule="reverse"` reverses block and warp visitation; `"round_robin"` is the default.
`"seeded"` shuffles both orders reproducibly using `schedule_seed` (default `0x5a55`).
Alternate schedules require launch scope. BAR.SYNC holds remain block-local, and WARPSYNC
membership and collective operands remain warp-local. Outputs are read after every thread exits.
A launch uses one scheduler invocation regardless of host worker count; independent requests
can execute concurrently. Memory resets for each request.

This stronger visibility model does not validate CUDA weak-memory protocols or GPU residency
requirements. Supported ATOMG transactions and MEMBAR fences run in launch scope. On SM75, launch scope
also accepts weak `LDG.SYS` and `STG.SYS` and `LDG.CONSTANT.SYS`. The caller must isolate
the buffers from host, peer GPU and other launch accesses and keep the bytes read by
`LDG.CONSTANT` unchanged throughout the launch. The emulator uses ordinary global memory
without simulating non-coherent caches or checking that read-only assumption. CUDA 13.0.88
ptxas emitted these three forms for `ld.global.u32`, `st.global.u32` and `ld.global.nc.u32`
respectively when targeting SM75. Other atomics, MMIO and other external/system scope
accesses remain rejected. Launch scope also accepts descriptor-based
RED and REDG with E, ADD, F32.FTZ.RN, STRONG and GPU. These atomically update
global memory and discard the old value. YIELD advances the PC under the existing
instruction-by-instruction scheduler. It makes no timing or fairness guarantee.
Other unsupported instructions retain their runtime errors; synchronization context
flags cannot enable rejected ordering operations. Polling may exhaust the per-thread instruction
limit; when no warp can progress the scheduler reports `no thread can proceed` instead.

### Operand groups, barrier results, and async copies (2026-11-03)

Warp context retains the scalar `values` and `predicates` columns and adds
`operand_groups`: named groups of 32 rows, each row holding that operand's
register words. The scheduler captures every participating lane before any lane
writes. LDSM uses address groups, including uniform operands; direct HMMA uses
Ra/Rb/Rc fragment groups. Indexed HMMA operands remain unresolved.
The large snapshot storage is referenced by the context, rather than copied
at every instruction. The native and Python callback ABIs carry the same
groups. A standalone instruction must supply its explicit warp context.

On 2026-11-04 the shared scheduler also models ordinary BAR.SYNC results, counted
generation completion between warp turns, and nonblocking BAR.ARV. Barrier
arrivals retain their predicate values independently of later register writes.
Blocking and deferred participants receive completed results; earlier ARV
participants retain their prior result, and the completing warp receives the
new result. Cooperative kernels start with result zero.

B2R.RESULT reads that result and sets Pu when it is nonzero. B2R.WARP reads its
low eleven bits. B2R.BAR reads a selected packed barrier state: operation tag,
explicit expected warp count (zero for implicit counts), accumulated predicates
(false for AND, true otherwise), and arrived warp count. Completed states clear.
Python, native and Ghidra callbacks receive the same sixteen state words,
snapshotted only for instructions that read BAR state.
Standalone instructions require explicit `barrier_result` or sixteen
`barrier_states`; missing context fails explicitly. Packed-register BAR producers
and overlapping arrival generations remain unresolved.

Each lane owns an async-copy queue in the common C++ scheduler. LDGSTS snapshots
the source value when issued; LDGDEPBAR commits the open group to its encoded
write scoreboard, including an empty group. DEPBAR.LE completes all but the
requested number of most recent groups on that scoreboard. Scoreboard masks
and encoded instruction waits complete the named groups. Completion writes
shared memory before the waiting instruction executes. Ordinary stores remain
immediate; BAR alone does not complete an async copy. Python and Ghidra callback
lanes use the same queue through the scheduler ABI.

This is a deterministic completion policy under SC. It does not model ordinary
instruction latency or claim a complete hardware scoreboard simulation.

On 2026-11-04 ordinary CCTL.D.PF1/PF2 address forms record cache requests;
SM80 and newer also support PML2/DML2. The shared scheduler owns the request
state, with one global state in launch scope. Python and Ghidra callbacks
use that same state. Requests complete immediately under SC and preserve
memory. The model does not simulate physical cache contents, residency,
eviction timing or performance. DML2 requires 128-byte alignment.
The hardware-established CCTL.D.IVALL form records a whole-cache invalidation
and advances an internal generation for each enabled request. Its input
predication gates both transitions. Descriptor operands, predicate results,
other cache selectors, other whole-cache operations and RML2 discard remain unresolved. Standalone evaluation records
an explicit event; native callers can provide a cache state to inspect requests.
Unsupported environment controls still fail explicitly. Atomic sources, old
memory, and returned values are captured before the instruction commits any
register or memory writes; scheduler turns never interleave inside the transaction.

Since 2026-11-03, BSSY snapshots enabled participants in a warp-local convergence ID.
BSYNC holds arrivals until the remaining live participants arrive; exited lanes are removed.
IDs can nest and be reused after completion. Since 2026-12-16, two groups can
also use the same ID concurrently when their lane masks share no bits. Each BSYNC
finds its group by lane membership. Overlapping re-entry still faults.
BREAK removes the executing lane. BMOV supports immediate mask writes, reads
to a register and clearing transfers between barriers. A clearing read returns
the same pre-clear mask to every executing lane and clears the entire barrier. BSYNC resumes at its next instruction, even
when BSSY's target is farther away. Since 2026-11-06 the ordered bodies capture
membership and issue explicit entry, arrival, wait and release operations through
the shared coordinator in native, Python and Ghidra execution. The scheduler no
longer performs instruction-specific convergence actions. Isolated instruction
evaluation still requires explicit context.

BAR.SYNC generations are block-local and keyed by ID. Immediate/register IDs and
immediate/register counts are supported when they are separate operands; explicit counts must
be multiples of 32 within the launched block. Omitted counts include all non-exited threads.
The form encoding ID and count in one shared register remains explicitly unresolved.
DEFER_BLOCKING records arrival and permits coupled instructions to proceed; subsequent
decoupled instructions wait for that generation. The SM89 timing probe establishes this
boundary for LDS, MUFU, S2R and BRA, against a passing CS2R/MOV control. Other decoupled classes
use the same machine-description classification, an inference beyond those tested forms.

Kernel arguments follow the cubin's parameter order, sizes and offsets.
`launch.serialize_arguments` accepts unsigned integers, encoded little-endian at the declared
size, or `bytes`, `bytearray` and `memoryview` payloads of exactly that size. Aggregate arguments
can use raw bytes (for example, a 12-byte struct); signed integers and floating-point values
use explicitly packed bytes, such as `struct.pack("<i", -1)` or `struct.pack("<f", 1.5)`.
Missing or extra arguments, negative or overflowing integers, wrong payload sizes and unsupported
types are rejected. Packing preserves alignment gaps and neighboring constants (2026-11-03).

Launch geometry (2026-11-03): `kernel_request(image, arguments, memory, threads=None,
block=32, output=None, context=None, *, grid=None, scope="launch", schedule="round_robin")` accepts integers or
one-to-three-element tuples/lists for `grid` and `block`; omitted axes are 1. For example,
`grid=(2, 3), block=(3, 3, 5)` launches 270 threads. Explicit geometry derives the count;
a supplied `threads` must agree. Dimensions are positive uint32 integers and the total
count must fit uint64. Explicit requests carry normalized `kernel.grid` and `kernel.block`
triples alongside `threads` and `block_size`.

Without `grid`, the requested count is retained and an X-only grid is inferred by ceiling
division. Scalar calls keep their legacy request shape, including callers that edit
`kernel.threads`; a final emulator block may be incomplete. Both blocks and their threads
are enumerated with X varying fastest, then Y, then Z. Output records, traces and error
thread numbers use that block-major linear order. `SR_LANEID` is the block-local linear
thread rank modulo 32.

Interacting blocks may end in a partial warp. Warp groups restart in every block;
active/waiting masks and WARPSYNC membership include only existing lanes. BAR.SYNC
still waits for every live thread in the block. Barrier scope remains the block.

## The native machine

- `include/sass/machine.hpp`: a thread's register file (R, UR, SR, P, UP and the PC), sparse
  256-byte pages per space (`ram`, `shared`, `localmem`, `cbank`) over a read-only launch image,
  copied on a thread's first write; the lane's warp context and the launch environment
  (synchronization handlers, BMOV values, QSPC ranges). Unmapped memory reads 0, as in Ghidra.
- `cxx.instruction` lowers one `Semantics` to `SASS_HD static void f(sass::Ctx &)` in `evaluate.apply`'s
  order: guard, effects, every write, store and branch evaluated against the pre-state, then the
  writes, the stores and the PC. Widths up to 64 bits live in `uint64_t`, up to 128 in
  `unsigned __int128`, every bit above the width zero. Pure nodes are computed once and eagerly;
  an `ite` whose arms reach a primitive keeps its laziness (SHFL never reads an invalid lane). Memory
  controls are checked when the code is generated (`runtime.memory_controls`), since they are
  encoding constants. A form the lowering lacks becomes that instruction's fault (`not compiled`).
- `codegen.kernel` makes one translation unit per kernel: a function per instruction word, a
  dispatch table, EXIT flags and the decoder's message for undecodable words. `build.library`
  compiles it into `CACHE/emulate` keyed by the source, the runtime headers, the compiler and the
  flags (`-O2 -ffp-contract=off -fno-fast-math -frounding-math`, plus `-msse2 -mfpmath=sse` on x86-64).
  Required flags follow `SASS_CXXFLAGS` so custom options cannot silently override strict
  arithmetic. `SASS_CXXFLAGS=-DSASS_FP_SOFT` selects the reference backend; its libraries
  have different cache keys from the default host libraries.

### Generated operator calls (2026-10-27)

`codegen.fragments`, `codegen.semantic_fragments` and `codegen.kernel` call N5's pure
defined-operator functions in `sass::def` by default. Each translation unit emits only
the requested forms, once per signature, before the instruction functions. Operand
widths determine the registered form and its `Bits<W>` arguments; operand-count
variants use overloads. Nested definitions inside these functions remain expanded
inline. Instruction operands still read the pre-state, and primitive arguments in an
`ite` remain lazy. Guards still precede effects and value evaluation.

Each instruction's functions are validated before its uses join the translation
unit. An unsupported expansion produces that instruction's `not compiled` fault;
its partial uses cannot leave invalid functions in the library. Functions must be
pure, have bound parameters and resolved selectors, and fit in 128-bit values.
Pass the trailing `definition_calls=False` option to any of the three generators
to expand definitions inline for comparison or troubleshooting. `machine.Fragments`
and `kernel.Kernel` expose the same option. Direct `cxx.instruction` and `cxx.Lower`
retain inline expansion unless given a definition-use collector.

### Native instrumentation and fusion

`kernel.Kernel` and `codegen.kernel` enable fusion by default when no instrumentation
is supplied. Pass `fusion=False` to disable it or `fusion=True` to opt in with
instrumentation. Fusion combines up to sixteen consecutive
register instructions for one warp in launch scope. Memory accesses, control
transfers and synchronization end a sequence. Tracing and short instruction
budgets retain single stepping. With fusion enabled, hooks can observe several
instructions for one lane before the next lane starts. Leave fusion disabled
when hooks depend on the order of events across lanes.

Instrumentation is supplied at compilation time:

```python
from sass.emulate import kernel
from sass.semantics import ordered

class CountStores:
    preamble = '#include "store_counter.hpp"\n'
    headers = (header_path,)

    def declarations(self, types, suspends):
        return []

    def before(self, statement, position, lower, target, value):
        if isinstance(statement, ordered.WriteMemory):
            lower.emit('count_store();')

engine = kernel.Kernel(arch, code, base, instrumentation=CountStores())
```

`preamble` supplies C++ declarations or includes. `headers` explicitly lists all
external headers, including transitive dependencies: their parent directories enter
the include path and their paths and contents enter the compilation-cache key.
`declarations(types, suspends)` emits function-local C++; `before(...)` emits C++ at an
ordered statement's execution position. `lower` is the C++ expression emitter;
`target` names an ordered result and `value` lowers an operand. These Python methods
run during code generation, and their emitted C++ runs during execution. Resumable
operations can execute a hook again when polled.

For direct source generation, pass the same object to
`codegen.kernel(..., instrumentation=hooks)` and its headers to
`build.library(source, stem, headers=hooks.headers)` when compiling that source.

## Primitives and floating point

The runtime primitives (`sass.semantics.primitive`) are what the IR cannot express: other lanes'
values, the environment's state, hardware approximations. Their signatures, context, state changes
and ordering are listed in the [runtime reference](runtime-primitives.md).
`include/sass/primitives.hpp` is their
only implementation, warp-wide (32 lanes' inputs and a `need` mask of the lanes whose results are
used). The native kernels call it inline; `sass.semantics.runtime` (Python, so the reference engine
and Ghidra's userops) parses its context and calls the same code through `sass.emulate.native`. MUFU
SIN/COS is `mufu.hpp` (the recovered SM89 model); `tests/refs/mufu.py` stays the independent
reference.

`include/sass/softfloat.hpp` is the IR's floating point (`softfloat.py`: IEEE 16/32/64, round once in
RN/RZ/RP/RM, FMUL's power-of-two scale, canonical quiet NaN that the IR's `nanresult` replaces by the
GPU's). Add and FMA keep exact terms in 128 bits, with a jamming right shift: inputs carry at most 106
significant bits and are normalized to bit 125, so a shift that loses bits cancels at most one
leading bit, far above the jammed bit. Its namespace is `sass::softfloat`; comparisons order
encodings directly, with NaNs unordered and both zeros equal, so the reference also compiles
on CUDA devices.

### Floating-point backends (2026-10-27)

`include/sass/fp.hpp` selects `sass::fp_cuda` in a CUDA device pass (`__CUDA_ARCH__`),
`sass::softfloat` when `SASS_FP_SOFT` is defined, and `sass::fp_host` otherwise. The
`sass::fp` alias preserves generated calls and their templates: add, multiply with a signed
power-of-two scale, FMA, convert, comparisons and NaN classification at widths 16, 32 and 64.
Arguments and results are integer IEEE encodings. Arithmetic NaNs are positive canonical
quiet NaNs; conversion NaNs keep the source sign and use the destination's canonical payload.
`fp_common.hpp` owns `Rnd` (RN=0, RZ=1, RP=2, RM=3) and `SASS_HD`.

The native emulator defaults to `fp_host`. Use `SASS_CXXFLAGS=-DSASS_FP_SOFT` for
the explicit reference option. The C ABI hook `sass_fp` and Python `native.fp`
remain bound to softfloat independently of that selection. The ABI-identical
`sass_fp_host` and `native.fp_host` explicitly expose the host implementation.

The host backend requires float and double evaluation without excess precision
(`FLT_EVAL_METHOD` 0: SSE2 on x86-64, always on ARM64), IEEE subnormal handling, dynamic rounding support
(`-frounding-math`), no fast math and no contraction. Every native arithmetic operation
establishes the requested rounding mode, including RN, and restores the caller's mode.
The scope reads the current mode and calls `fesetround` only when it differs from the
requested mode; restoration likewise happens only after a change. It does not cache
process or thread settings, so external changes and nested scopes remain visible.
FP32/FP64 use native add/multiply and `std::fma`. Scaled multiplication first tries to
adjust either normal operand's exponent exactly, retaining a normal result, then performs
one native multiplication in the requested mode. This preserves single rounding even when
the unscaled product would underflow or overflow. If neither operand can be rescaled this
way, `fp_multiply.hpp` normalizes both significands exactly, including subnormals, and
redistributes their combined exponent plus the scale between two normal operands.
One native multiplication then rounds the final scaled value, including subnormal results.
Writing the normalized operands as `sa*2^ea`, `sb*2^eb`, their significand product lies
in [1,4). For combined exponent `e`, the only nontrivial rounding range is
`minimum-M-2 <= e <= bias`. Assigning exponents `max(e, minimum)` and
`e-max(e, minimum)` keeps both operands normal in that range. More extreme shifts have
known overflow/underflow results according to mode and sign. Exponent arithmetic uses
64 bits for every signed-int scale. CUDA needs no exact 106-bit product or double intermediate.
On the host, prepared operands whose combined exponent is below the normal minimum instead
use a specialized integer product rounded on the subnormal grid. This avoids the measured
SSE tiny-result penalty. FP32 needs a 64-bit product, FP64 a 128-bit container for its at-most
106-bit product; guard/sticky rounding also handles a carry into the first normal binade.
The prepared exponents bound the shifts. Hot host multiplication, preparation and rounding
scope construction are explicitly inlined to avoid calls and returning structs through memory.

FP16 host add/multiply use exact double intermediates and specialized integer narrowing
in `fp_convert.hpp`, without changing the caller's rounding mode. Half widening constructs
the exact double encoding; narrowing needs only 64-bit integers and also handles scaled
half products directly, including extreme scales.
FP16 FMA widens exactly, forms an exact double product, then uses RN TwoSum to recover
the exact sum's residual. If it is nonzero, the residual's sign determines whether the
RN sum overshot in magnitude; that case moves one double step toward zero. Setting
the low significand bit produces a round-to-odd intermediate, which the specialized
converter rounds once to FP16 in the requested mode. This retains tiny products beside large
addends without double rounding. The intermediate calculation establishes RN regardless
of the caller's mode, with contraction disabled. Exact-zero signs and exceptional
values are handled separately. FP32↔FP64 conversions use native widening or directed
narrowing. Same-width conversions preserve the encoding except for signed canonical NaNs.
The host and CUDA backends neither include nor call softfloat; it remains an
explicit emulator option and the independent reference for tests.

The CUDA backend uses explicit rounding intrinsics (RP maps to `_ru`, RM to `_rd`),
directed double-to-float conversion and the same scaled multiplication strategy.
FP16 RN uses `__hadd_rn`, `__hmul_rn` and `__hfma`. Directed half arithmetic uses FP32
rounding intrinsics followed by the same directed half conversion; composing roundings
in the same direction gives the final directed result. Finite half products are exact
in FP32, and finite half FMA values stay inside its normal range. Scaled half products
use the shared specialized integer converter.
CUDA conversions use `__half2float`, `__float2half_*` and `__double2half` (RN).
Directed double-to-half conversions compose directed double-to-float and float-to-half
conversions. NaNs are normalized explicitly.
The development dependencies include matching CUDA CCCL headers for `cuda_fp16.h`;
an old system `nv/target` is insufficient. Compile with C++20,
`-ftz=false` and `--fmad=false`; exclude `--use_fast_math`. `SASS_HD` annotates bit
helpers, floating-point functions and generated instruction functions, including
empty and fallback functions. These annotations prepare generated code for reuse;
the host machine, scheduler and primitive infrastructure still need a separate CUDA port.

After each runtime library load, `build.library` checks the host's floating-point control
register and raises a clear Python error if it flushes subnormals or replaces NaN operands:
MXCSR bits `0x8040` (FTZ/DAZ) on x86-64, FPCR bits `0x3080003` (FZ, FZ16, DN and FEAT_AFP's
AH/FIZ) on ARM64 (2026-11-20). It does not change
process settings. A consumer must arrange the IEEE environment before loading the
runtime and keep it while executing. The external sass2cu shim must perform the
same check at startup; its source is absent here, so this repository cannot install
that guard in the shim. F16C optimization, broader A.6 campaigns and the complete
emulator CUDA port remain separate work.

Focused normal-input benchmarks on 2026-10-27 measured host FP16 add/multiply/FMA at
about 7–19 ns per operation, roughly 1.5–2.5 times faster than CPU softfloat in RN/RM.
Ordinary scaled FP64 measured about 2.3 ns in RN and 11 ns in RM. With two subnormal
inputs and normal scaled outputs, the host path measured about 6 ns in RN and 11 ns in RM.
For subnormal scaled outputs, the integer path measured about 7–11 ns, versus 31–37 ns
for native multiplication and 14–18 ns for softfloat in the paired measurements.
On the SM89 RTX 4070 Laptop GPU, FP16 CUDA kernels were about 9–22 times faster than
device softfloat. CPU times divide a single core's loop time by its operation count;
CUDA event times cover 65,536 threads executing 256 operations each and measure aggregate
throughput. The loops include checksum and operand maintenance; these are backend
microbenchmarks, exclude GPU transfers, and do not predict whole-emulator performance.
Reproduce them with `nice uv run python research/fp_backends_host.py` and, outside the
sandbox, `nice env PYTHONPATH=. uv run python research/fp_backends_cuda.py`. The CUDA
script also prints aggregate Gop/s and saves its source, cubin and JSON results under
`CACHE/fp-benchmark` (or `--output DIRECTORY`). Both scripts compare result checksums
against the reference and include scaled FP64 with two subnormal operands producing normal
or subnormal outputs. These focused measurements do not establish the fastest implementation
for every operand distribution, compiler or CPU.

### Native backend and generated-call benchmark (2026-10-27)

[`research/native_backend_benchmark.py`](../research/native_backend_benchmark.py)
compares all four host/softfloat and generated-call/inline combinations. Each workload
uses the same deterministic input image, 8,192 threads and 16 repetitions of its SASS
body, on SM89 exact semantics with one worker. Arithmetic covers packed FP16 and
FP32/FP64 add, multiply and FMA (including directed modes); conversion covers
FP16/32/64 and integer conversions. Integer work uses PRMT/IMAD/IADD3; cooperative
work uses SHFL, WARPSYNC and BAR.SYNC. The first warp is checked against the Python
reference using only its 1 KiB input buffer, and every full response is compared across
all four configurations before reporting comparisons.

Generation medians use three samples after warming MD/lifting discovery. Each cold
compilation sample uses a fresh temporary cache, and includes source hashing, compilation,
loading and floating-point control validation. Warm execution takes 15 samples (five per compiled library),
after an untimed warmup, including `Kernel.run`'s Python launch, memory setup and output
handling. The compiler is Clang 18.1.8 with the strict flags above. The CPU is an Intel
i9-13900HX, pinned to logical CPU 8, a performance core; configurations rotate between
repetitions. No other test jobs ran during measurement.

Warm execution medians, milliseconds:

| Workload | Softfloat inline | Host inline | Softfloat calls | Host calls |
|---|---:|---:|---:|---:|
| FP16 | 25.50 | 16.54 | 25.37 | 16.71 |
| FP32 | 14.36 | 7.93 | 14.16 | 8.06 |
| FP64 | 14.70 | 8.68 | 14.72 | 8.46 |
| Conversions | 11.39 | 11.41 | 10.95 | 10.78 |
| Integer | 5.60 | 5.45 | 5.46 | 5.46 |
| Cooperative | 20.70 | 20.54 | 20.49 | 20.76 |

Generation / cold compilation medians, milliseconds:

| Workload | Softfloat inline | Host inline | Softfloat calls | Host calls |
|---|---:|---:|---:|---:|
| FP16 | 18.10 / 758.9 | 18.25 / 936.3 | 18.70 / 756.0 | 18.50 / 959.0 |
| FP32 | 14.67 / 745.9 | 14.70 / 776.1 | 13.62 / 730.9 | 13.63 / 775.4 |
| FP64 | 18.38 / 772.4 | 18.64 / 812.2 | 15.16 / 754.8 | 15.46 / 762.6 |
| Conversions | 105.03 / 1024.5 | 106.03 / 1076.7 | 68.12 / 869.9 | 63.97 / 904.5 |
| Integer | 20.44 / 681.0 | 20.22 / 720.1 | 19.81 / 695.9 | 19.24 / 737.4 |
| Cooperative | 17.93 / 784.8 | 17.74 / 825.9 | 17.51 / 784.6 | 17.55 / 838.2 |

Holding generated calls fixed, the host backend improves arithmetic execution by
1.52× (FP16), 1.76× (FP32) and 1.74× (FP64). It adds cold compilation cost, most
visibly FP16 (959 versus 756 ms), because the selected backend compiles different
arithmetic implementations; this first-use cost is retained for faster repeated execution.
Conversion, integer and cooperative workloads establish no substantial backend gain.

Holding the host backend fixed, generated calls reduce conversion generation by
40% and compilation by 16%, with a 5.5% warm improvement. The conversion translation
unit shrinks from 397,104 to 77,745 bytes by sharing expansions. FP64 generation and
compilation also improve. Most other warm differences are within approximately 2%,
with overlapping sample ranges; there is no general runtime speedup claim for calls.
Small compilation costs remain for FP16/integer/cooperative kernels (about 1–3%),
accepted for the shared function interface and reduced duplication; inline lowering
remains available for consumers measuring a different workload.

The initial unpinned run showed apparent warm regressions, including integer differences
where the FP backend should have little effect, with sample ranges up to 2–3×.
Pinning the repeated run removed those large differences. The pinned
[complete samples](../research/native-backends-2026-10-27.json) and the
[unpinned diagnostic run](../research/native-backends-2026-10-27-unpinned.json)
retain all configurations, flags and output hashes. Reproduce the pinned run on this
machine with:

```sh
nice taskset -c 8 uv run python research/native_backend_benchmark.py \
    --out /tmp/native-backends.json
```

Choose a suitable performance core on other machines. These results describe these
workloads, this compiler and one CPU; they do not predict every kernel's performance.

## Models

- `scope="thread"`: isolated thread execution, parallel native worker chunks.
- `scope="block"`: interacting warps within isolated blocks, parallel native worker chunks.
- `scope="launch"` (default): interacting blocks sharing global storage under the SC contract above.
- Scoped CUDA weak memory remains planned (`docs/open.md`).

## Real-workload validation (2026-11-03)

`research/yolo_all.py` and `research/yolo_record.cpp` record ordinary eager YOLOv8n inference
through CUPTI and replay every launch independently against its captured GPU memory. The first
run used pretrained weights, a seeded random `[1, 3, 64, 64]` input, PyTorch 2.7.1+cu126 and an
SM89 RTX 4070 Laptop GPU. All 313 inference launches (27 symbols) were captured without reported
capture errors or unsupported launch APIs. The native executor matched every captured allocation
byte for 16 launches: five additions, two nearest-neighbor upsamplings, six arange launches and
three fills. The other 297 launches stopped explicitly: 167 at BSSY, 69 at
BAR.SYNC.DEFER_BLOCKING, 57 at unresolved MUFU.RSQ and four at unresolved MUFU.RCP. There were
no numerical mismatches or replay budget skips. These are first executed blockers; static
instruction inventories also contain missing tensor-core and asynchronous-memory operations.
The executor does not yet run the entire network. The retained summary is
`research/yolo-results-2026-11-03.json`; missing semantics are tracked in
[issue #117](https://github.com/edmcman/nvdisasm-re/issues/117).

Capture runs outside the sandbox. Use a separate environment with
`torch==2.7.1`, `torchvision==0.22.1`, and `ultralytics==8.3.0`:

```bash
nice c++ -std=c++20 -O2 -shared -fPIC -pthread -I/usr/local/cuda/include \
  research/yolo_record.cpp -L/usr/local/cuda/lib64 -L/usr/local/cuda/lib64/stubs \
  -Wl,-rpath,/usr/local/cuda/lib64 -lcupti -lcuda -o /tmp/yolo-record.so
nice /path/to/yolo-env/bin/python research/yolo_all.py capture /tmp/yolo-capture \
  --recorder /tmp/yolo-record.so --weights /path/to/yolov8n.pt --size 64
nice uv run python research/yolo_all.py replay /tmp/yolo-capture --max-threads 262144
```

The recorder serializes launches, saves loaded cubins and parameter bytes, and snapshots
parameter-reachable allocations (including candidate indirect pointers) before/after each launch.
CUDA memory and metadata queries run on a helper thread rather than inside CUPTI callbacks.
Unsupported launch forms, inaccessible allocations and capture limits become explicit errors.
Replay compares all captured allocations, including unchanged inputs; it records the first
execution failure per launch and retains budget skips separately. The capture is about 2.5 GiB;
raw cubins, weights and snapshots remain local. This validates individual launches from this
specific inference path, not alternate shapes, algorithms, dtypes, or concurrent execution.

## Equivalence testing

`sass.emulate.equivalence.differences(a, b, launches)` runs two kernel images
(`cubin.kernel_image`) on the same launches (`equivalence.Launch`: parameter values, memory regions,
output layout, grid, context), each through its own `launch.kernel_request` (so each architecture
gets its bank-0 layout), and yields a `Difference` per thread whose outputs differ (`same` may relax
the comparison), or per launch where only one side failed or they failed differently. `equivalent`
is whether there is none. `test_equivalence` checks a kernel against itself and against itself with
its instruction under test replaced by a NOP.
`equivalence.Launch` accepts the same optional `grid` and multidimensional `block`;
`threads` may be omitted when `grid` is supplied.

## Verification

`test_emulate_fp` (C++ against `bitvec.OPS` on special-value products, random encodings,
cancellations and ties), `test_emulate_primitives` (against `refs/primitive.py`), `test_emulate_ops`
(random unsimplified IR trees over every operator, widths 1-128, against `evaluate`),
`test_emulate_cases` (the shared case stream as compiled fragments, against the references; every
SM89 class passes, 2 minutes) and `test_kernels_native` (every SM89/SM90 fixture and the `c.kernel`
cases). These are opt-in (`-m native`), like the Ghidra and GPU tests: the default run keeps
`test_mufu` and `test_lifted_semantics`, which reach the C++ primitives through the Python runtime. Mutating the RN tie rule or an unsigned comparison fails these tests.

## Performance (2026-10-23, 32 cores, the `ffma` fixture kernel, 19 steps per thread)

| Engine | SASS steps per second |
|---|---|
| reference (Python) | 3,000-6,000 |
| native, one core | 47 million |
| native, all cores (262,144 threads) | 83 million |

Small launches are dominated by per-request costs (the image, output assembly in Python). The
next gains are structure-of-arrays registers with SIMD over inputs, flat per-thread memory instead of
hashed pages, and fewer Python-side copies.

## Ordered-body backend checks (2026-11-05)

The ordered-body executors are exercised by `test_ordered`,
`test_ordered_native`, `test_ordered_schedule`, `test_ordered_ghidra`, and
`test_ordered_formal`, and `test_ordered_kernel`. Production Python and native
memory, cache, special-register, fence, global-atomic, control-flow, query,
asynchronous-copy issue/commit/waits, MUFU, SHFL, VOTE/VOTEU, MATCH, REDUX, LDSM,
and HMMA instructions now execute
direct ordered bodies alongside the converted numerical instructions. The shared callback scheduler
retains suspended Python frames, lets peers progress, and advances counts and
completed-instruction traces only on completion. The native kernel generator
uses ordinary functions for non-suspending instructions and a separate resumable
function table. Ordinary functions using runtime-owned state also share the
per-block runtime; they do not allocate execution frames. Kernel tests retain
snapshots through a later barrier and check
that an earlier register increment runs once under three schedules. The migrated
collectives capture their source values or predicates in their bodies and release
each participant's snapshot after use. Aliased SHFL, VOTE, and 64-bit MATCH loops,
and repeated REDUX, check reuse of the same instruction site across two warps
under round-robin, reverse, and seeded schedules. Native standalone fragments use
the same ordered function with an explicit warp-context provider. Synchronization
families still need migration.

LDSM and HMMA use typed retained word groups for one, two, or four source words
per lane (2026-11-06). Each lane supplies its own captured value. Indexed snapshot
reads validate the participant and word index. Standalone contexts are copied
when captured; modifying a context later does not change an existing snapshot.
The scheduler no longer scans register values, predicates, or matrix operands.
The native snapshot-word binding returns a typed value without constructing a
generic result record. Resumable native functions save their position at
suspending operations and execute the intervening statements directly.

LDGDEPBAR supplies its decoded dependency slot as an argument to the commit
operation. The callback adapter no longer sets an implicit commit slot. A native
test supplies an invalid slot in the warp context while exercising all six valid
IR arguments, then checks that arguments 6 and 7 fault.

DEPBAR executes distinct group-count and slot-mask waits in its ordered body.
The former validates the slot before changing copy queues; both write completed
copies at their statement positions. Native tests cover two queued groups,
another occupied slot, counts 0/1/2/63, all encoded slot values, and four masks.
Invalid slots preserve an earlier register write and leave queued copies intact.

Ghidra's executor advances the p-code cursor before calling a user operation.
`ghidra_bridge.ordered.Execution` retains that frame and the pending operation's
output varnode. On completion it writes the result and calls
`finishInstruction()`, preserving unique-space temporaries and the selected
control path. Reissuing `stepInstruction()` would restart instruction execution
and is therefore inappropriate for a suspended frame.
The execution wrapper exposes the frame's next p-code index to the shared
runtime so captures at different statement positions use distinct keys.
A regression interleaves two pending captures at indices 3 and 7 and verifies
their separate lane values and handle release.
Fresh instructions begin with `stepPcodeOp()` before `finishInstruction()`
(2026-11-06). Ghidra's `stepInstruction()` exposes its new frame only after
execution returns or suspends. Without the explicit begin, a lane completing
one capture immediately could enter a second capture without a visible cursor
and join a different group from resumed peers. Cooperative matrix fixtures
exercise this path in both modes under all three schedules.

Multiple results use one runtime-owned record handle, typed result projections,
and explicit record release. Atomic boundaries are separate user operations;
ordinary p-code loads and stores remain between them. The isolated thirteen-form
language, including explicit barrier-ticket release, occupies 10,647 decompressed
bytes in exact mode and 10,382 in readable mode (2026-11-06).
Its atomic read/update/write uses
five operations: two boundary calls and ordinary load, add, and store. The
decompiler retains the memory update between the boundary calls. This small
language measurement does not establish the sizes of migrated SASS languages.
Its numerical form passes captured operands to the existing numerical-definition
scratch registers; it uses 69 p-code operations in exact mode and 63 in readable
mode. A second output using that captured result adds two operations in either
mode, without repeating the numerical calculation.

Two-thread capture tests collect original operands before destination writes
and retain the snapshots through suspension. Python and Ghidra exercise
round-robin, reverse, and seeded orders; native tests exercise both lane orders.
Fault tests retain earlier writes and release atomic ownership.
Ready frames are polled before fresh instructions. A poll that makes no progress
lets another PC in the warp run, so a fresh lane's loop cannot starve a ready
frame. Capture identities use lane numbers within each block, including blocks
whose sizes are not multiples of 32.
The production lifted regression selected 973,986 shared cases across all ten
architectures and both FP modes (12,786 tests passed). Focused native
SM89/SM90 instruction and kernel regressions passed 1,731 tests. These checks
establish software agreement, not new hardware observations.

`nice uv run python -m tests.harness.ordered_perf` compares the existing native
lowering with an ordinary ordered function on the same two aliased assignments.
With Clang 18, nine alternating runs of 100 million iterations had medians of
0.058717464 s and 0.059027684 s, a ratio of 1.00528. The difference is within the
sample variation. This checks the small ordinary-function path, not whole-kernel
performance after migration. Source and samples are saved under
`.cache/ordered-gate/`.

A pinned comparison on CPU 8 (2026-11-05) used the original checkout and the
ordered checkout in separate processes and caches, checked identical outputs,
and alternated 13 batches of 200 calls per version. The ordinary barrier-result
and asynchronous-copy fixtures had candidate/original median ratios of 1.0180
and 1.0133 after specializing the scheduler for native execution without
callbacks. VOTE, MATCH, and REDUX loops remained at 1.3738, 1.4205, and 1.4007.
These residual regressions remain unresolved; no timing baseline was updated.
The comparison precedes the separate DEPBAR wait migration. Samples are in
`.cache/ordered-gate/collectives-performance-specialized.json`.

A later comparison using the same method (2026-11-06) included the matrix
fixtures. Outputs agreed for every sample. Candidate/original ratios were
1.0428 for the barrier-result fixture, 1.0310 for asynchronous copies,
1.4240/1.4521/1.4414 for VOTE/MATCH/REDUX, and
1.1758/1.1630/1.1967 for the F16 16816, F16 1688, and TF32 1688 matrix fixtures.
These regressions remain unresolved. A controlled source variant removing only
the new ordinary shared-runtime dispatch measured current/variant ratios of
0.9483–0.9979 across those eight inputs; the dispatch did not introduce a
slowdown in this comparison. Samples are in
`.cache/ordered-gate/shared-runtime-{performance,ablation}.json`.

Specializing generated functions to the concrete native runtime did not
materially improve matrix performance and slowed collective fixtures by 1–2%
in a pinned alternating comparison. The experiment was removed; source equality
with the saved pre-experiment files was checked. Samples are in
`.cache/ordered-gate/concrete-runtime-performance.json`. No timing baseline
was changed.

Typed snapshot-calculation bindings improved VOTE and REDUX by 2.8% and 4.2%
against an otherwise identical source copy in a pinned alternating comparison
(2026-11-06). Direct release bindings then improved VOTE/MATCH/REDUX by
2.0%/5.7%/2.8% and the three matrix fixtures by 1.6–1.9%. The same runtime
primitives compute the results; direct release still checks the opaque type and
rejects released handles. Python/native ordering, cooperative fixtures, retained
execution, and invalid-reply checks passed 378 tests. Samples are in
`.cache/ordered-gate/snapshot-{binding,release}-ablation.json`.

The final same-input comparison against the original checkout still measured
regressions: 1.0767 for the barrier fixture, 1.0424 for asynchronous copies,
1.3044/1.3176/1.2968 for VOTE/MATCH/REDUX, and
1.1684/1.1627/1.1873 for the three matrix fixtures. These remain unresolved;
no timing baseline was changed. Samples are in
`.cache/ordered-gate/snapshot-release-original-performance.json`.

Native operation arguments now use spans over fixed-size arrays, and common
result tuples use two inline slots with dynamic storage for larger tuples.
Completed captures retain their pending handle instead of allocating another
handle. The arena keeps 64 inline records and uses a map for occupied-slot
collisions; tests retain 257 snapshots simultaneously and reject released handles
after subsequent generations. Non-suspending kernels omit native execution
frames. `nice uvx py-spy` native profiles before and after these changes show
reduced allocation overhead; scheduler turns now dominate the collective run.

A same-input Python comparison ran 109,434 SM89 cases in both modes from the
original source and the ordered source. Worker process CPU time separated case
preparation from instruction work. Initially instruction work grew from
413.16 CPU seconds to 491.57: validation repeatedly expanded the same numerical
definition for different operands. Caching the state-access property by
definition and argument types reduced that phase to 230.70 CPU seconds. Case
preparation used 341.26 CPU seconds before and 256.05 after; wall times were
97.17 and 98.00 seconds, dominated by the longest case-preparation shards.
Both runs passed identical case counts. These measurements do not replace the
historical suite timing baselines.

After direct numerical migration, nine alternating runs of two million native
calls compared IADD3, IMAD, FADD and FFMA against the original generated
functions in the same translation unit. Functions were aligned to 64 bytes,
checksums agreed, and candidate/baseline median ratios were 0.9800, 1.0040,
0.9775 and 0.9904 after normalizing calculation capture. These are instruction microbenchmarks, not whole-kernel
measurements (2026-11-05). Source and samples are in
`.cache/ordered-gate/numerical-performance.{cpp,json}`.

A controlled coordinator comparison (2026-11-06) disabled only the new block
coordinator initialization and the warp-context pointer that enables exit
notifications. Thirteen alternating batches of 200 calls on the same pinned
CPU checked identical outputs before timing. Candidate/control median ratios
were 1.0063 for BAR POPC, 0.9967 for asynchronous copies,
1.0077/1.0074/1.0050 for VOTE/MATCH/REDUX, and
0.9954/1.0035/0.9927 for the three matrix fixtures. This establishes no clear
regression from these hooks; it measured the hooks before production BAR migrated
and does not resolve earlier whole-kernel regressions.
Samples and the saved control root are in
`.cache/ordered-gate/coordination-ablation.json` and
`.cache/ordered-gate/coordination-ablation-root.txt`.

After direct BAR migration, thirteen alternating same-input batches against the
original source passed output equality but exposed a regression (2026-11-06).
Candidate/original median ratios were 1.3228 for BAR POPC, 1.1504 for asynchronous
copies, 1.3386/1.3087/1.2957 for VOTE/MATCH/REDUX, and
1.1815/1.1610/1.1918 for the three matrix fixtures. The BAR fixture grew from
81.4 to 107.7 microseconds. Timing baselines were not changed.

Twenty-second `nice uvx py-spy` native captures of the same BAR fixture collected
1,996 samples each with no sampling errors. Allocation appeared in 68 original
samples and 142 ordered samples; scheduler turns appeared in 580 and 861.
The ordered capture includes ticket retention, separate pending-wait records,
frame storage, and polling. These inclusive counts are not additive and do not
isolate a single cause. They identify allocation and resumption work for the
next optimization; the regressions remain unresolved. Results and profiles are
`.cache/ordered-gate/bar-ordered-original-performance.json`,
`.cache/ordered-gate/bar-original-profile.raw`, and
`.cache/ordered-gate/bar-ordered-profile.raw`.

Selective pure LOP3 definitions introduce no measured native slowdown on
the four tested LUTs (2026-11-06). Thirteen alternating batches of 20 million
calls compare the inline expansion and named definition in the same compiled
library, pinned to the same CPU, with identical inputs and checked outputs.
Candidate/baseline median ratios for XOR (`0x96`), majority (`0xe8`), `0x17`,
and mux (`0xca`) are 1.001, 0.990, 0.981 and 0.993. Clang 18.1.8 inlines the
definitions. This comparison concerns the naming/sharing change, and does
not resolve the scheduler regressions above. Results and generated C++ are
in `.cache/ordered-gate/lop3-native-performance.{json,cpp}`.

Normal WARPSYNC now uses the shared coordinator from its ordered body
(2026-11-06). Arrival returns a typed retained generation; a separate wait
may suspend, and release removes only the original handle. Waiting records
retain the same generation directly, so releasing a ticket cannot cancel an
issued wait. Per-warp live and arrived masks replace repeated member scans
within each coordinator completion check. Completed generations remain ready
when later generations reuse the same members. The old scheduler's WARPSYNC
instruction classification and mask/arrival/release actions are removed.
Unsupported exclusive execution faults in its enabled ordered arm; false
Pg or Pp skips it.

Thirteen alternating batches on unchanged 32-thread immediate, register and
uniform-register fixtures initially measured candidate/pre-migration ratios
of 1.3031, 1.3037 and 1.3044. Sharing the generation directly between tickets
and pending waits reduced times by 2.8–3.5%; replacing repeated membership
scans reduced them by another 6.9–7.6%. Final same-input ratios are 1.2082,
1.2004 and 1.1992 (63.1–63.9 to 76.2–76.7 microseconds). This is an unresolved
regression, not a new timing baseline. Those controls already include the
ordered BAR and collective implementations, so they isolate the WARPSYNC
migration rather than the full refactor.

Moving new WARPSYNC dispatch checks after existing collective checks reduced
MATCH time from 95.1 to 92.9 microseconds in an identical-source comparison.
An eight-slot inline handle arena was also measured against the retained
64-slot arena, but increased the shared BAR/async/collective/matrix timings by
1.5–7.3% and was discarded. The retained arena size and performance baselines
are unchanged. Comparisons, source controls and correctness logs are under
`.cache/ordered-gate/warpsync-*` and `arena-shared-performance.json`.

The cooperative native runtime and its handle arena are shared per block.
Captures and waits belonging to different lanes can occupy records concurrently;
shrinking the inline arena therefore increases map use in collective fixtures.

Direct convergence migration (2026-11-06) initially measured candidate/control
ratios of 1.5588, 1.1810, 1.1672 and 1.4425 on unchanged nested, exited,
predicated and combined 64-thread fixtures. Retaining convergence generations
directly instead of allocating callable pending wrappers reduced the migrated
times by 1.4–2.5% on the same inputs. These costs remain under investigation;
performance baselines are unchanged. Raw comparisons are
`.cache/ordered-gate/convergence-performance.json` and
`convergence-pending-performance.json`.

A final alternating comparison against the pre-convergence source measured
ratios of 1.5256, 1.1699, 1.2062 and 1.4046; the raw samples are in
`convergence-final-performance.json`. Two immutable-snapshot scalar reduction
cache layouts were tested and discarded. The first reduced convergence timings
by 1.0–1.9% (`convergence-reduction-cache-performance.json`). The smaller layout,
tested against an otherwise identical source after validation jobs finished,
improved REDUX by about 3%, but a TF32 matrix fixture remained about 1% slower.
Its samples are in `snapshot-reduction-cache-final-idle-performance.json`.
The retained implementation calculates reductions from the captured values.
These experiments do not remove the larger migration regression.

After canonical interface cleanup (2026-11-06), a fresh comparison against the
original source used fifteen unchanged fixtures, thirteen alternating samples
of 200 calls per variant, pinned to CPU 8. Complete results matched on every
input. Candidate/original medians were 1.3181 for BAR POPC, 1.1089 for async copy,
1.3008/1.3490/1.3370 for VOTE/MATCH/REDUX,
1.1805/1.1532/1.1843 for the three matrix fixtures,
1.8239/1.3384/1.3400/1.8889 for nested/exited/predicated/combined convergence,
and 1.2199/1.2151/1.2166 for immediate/register/uniform WARPSYNC.
The convergence ratios above used a pre-convergence control; these new ratios
use the original source, so they are different comparisons. Regressions remain
open and timing baselines are unchanged.

Two 30-second `nice uvx py-spy` native profiles of the unchanged combined
convergence input collected 3,108 ordered and 3,141 original samples without
errors. The ordered generic operation dispatcher appeared in 20.8% of samples;
ticket and pending-generation allocations were also visible. Inclusive stack
counts overlap and do not apportion the full regression. Further investigation
targets dispatch and handle allocation while preserving statement positions and
retained suspension state. Samples, complete benchmark results, source hashes
and input provenance are in `.cache/ordered-gate/canonical-convergence-*` and
`canonical-runtime-original-performance*.json`.

Typed deferred-wait and convergence enter/wait bindings, plus arena-owned
interned type names, reduce some of this overhead (2026-11-06).
The arena shares its name storage when copied, preserving the lifetime of
retained objects after caller strings and the original arena are destroyed.
A tree-based name pool slowed VOTE and MATCH by 2.6–2.8% and was discarded;
the retained pool scans its small list of owned names.
Instrumentation of the four convergence inputs found no polls of unready
operations: nested/combined inputs each polled 370 times, including 154
convergence polls, and exited/predicated inputs each polled 122 times,
including 30 convergence polls. Avoiding unready scheduler turns therefore
does not explain or fix these inputs' regression.

The combined comparison against the original source, before the subsequent
typed-capture experiment, measured 1.2772 for BAR POPC, 1.1192 for async copy,
1.2732/1.3500/1.3068 for VOTE/MATCH/REDUX,
1.1627/1.1569/1.1643 for matrix,
1.6352/1.2807/1.3125/1.5966 for nested/exited/predicated/combined convergence,
and 1.2053/1.2000/1.2090 for WARPSYNC.
Complete results matched. All 444 combined native checks passed in
136 seconds, including cold generated libraries. A fresh SM90 exact source
comparison retained SHA-256
`873374b66ea5272a29b079a3765cb40dfa496bb064e56676858622e6a13dd840`;
these native bindings do not alter that language.
An anomalous incremental MATCH speedup did not reproduce: isolated tests
in both process orders instead measured about a 2.2% slowdown after the
convergence bindings.
Timing baselines remain unchanged. Diagnostics are in
`.cache/ordered-gate/native-runtime-optimized-original-performance.json`,
`type-name-*-performance.json`, `convergence-poll-counts.json`,
`match-binding-isolated-*.json`, and `native-optimized-*`.

Typed scalar, 64-bit and predicate capture bindings subsequently bypass the
generic dispatcher while retaining the same capture/poll implementation.
Default bindings still forward to a caller's operation handler; native
resumption still validates result arity, width and opaque type.
Twenty-one malformed-reply and suspension checks preserve the preceding write
and issue the operation once. All 465 combined native checks pass in
227 seconds with rebuilt libraries.
Isolated comparisons in both process orders reproduce a 3–4% MATCH gain
and a 0.6–1.5% REDUX cost relative to the pre-capture-binding source.
The full original-source comparison measured
1.2943/1.1025 for BAR POPC/async copy,
1.2578/1.3135/1.3088 for VOTE/MATCH/REDUX,
1.1610/1.1390/1.1668 for matrix,
1.6046/1.2647/1.3042/1.6572 for convergence,
and 1.2103/1.2117/1.2007 for WARPSYNC.
All complete results match; the larger migration regressions remain open.
Samples and source/input provenance are in
`.cache/ordered-gate/capture-binding-*-performance.json` and
`capture-binding-performance-provenance.json`.

Two further frame-storage experiments (2026-11-06) were discarded. A four-value
inline buffer improved MATCH by roughly 2–3% in repeated, reversed-order
comparisons, but slowed the nested convergence input by about 1%. Across the
fifteen fixtures, 119 suspending instruction bodies retained no values and
only eighteen retained any; reserving four values enlarged the common empty
frame. A one-value inline buffer with shared result-storage code produced mixed
costs and no consistent improvement. Both candidates passed 276 native checks,
and every timed complete response matched the control. Production frame storage
and timing baselines are unchanged. Samples and source snapshots are under
`.cache/ordered-gate/frame-values-*` and `frame-hybrid-*`.

Binding SHFL's target and validity calculations once (2026-11-06) removed
repeated Ghidra arithmetic without changing native timing materially.
The aliased, repeated-site 64-thread kernel was compared against the preceding
source snapshot under round-robin, reverse and seeded schedules. Thirteen
alternating samples of 200 calls, pinned to one CPU, checked complete response
equality throughout. Candidate/control ratios were 0.9984, 0.9957 and 0.9997
(about 84–85 microseconds per call), within 0.5%. This isolates the SHFL change;
the larger original-source migration regressions remain open and timing
baselines are unchanged. Inputs, samples and immutable source paths are under
`.cache/ordered-gate/shfl-sharing-*`.

Further barrier allocation/dispatch experiments (2026-11-06) were not retained.
Pooling boxed objects with an arena-owned shared allocator preserved all fifteen
fixtures' complete responses, but increased BAR time by 1.7% and nested
convergence by 4.4%. Typed block-barrier arrival/wait/defer bindings and direct
pending-generation retention passed 364 native checks and twenty malformed
arrival-reply checks, including invalid direct overrides and faults after writes.
Two process orders reproduced a 5.1% BAR gain, but also a 1.7–2.4% MATCH cost
and a 1.8–2.4% nested-convergence cost. Preserving the prior virtual-method order
did not remove the unrelated costs. A pending-generation-only candidate avoided
interface changes but still slowed MATCH and nested convergence.
Each comparison used the same fifteen inputs, thirteen alternating batches of
200 calls, one pinned CPU and complete response equality throughout. These
trials do not justify accepting new timing baselines. Production bindings,
object allocation and pending waits remain unchanged. Immutable candidates and
samples are under `.cache/ordered-gate/object-pool-*`,
`block-bindings-*` and `block-pending-*`.

Inlining the small native instruction dispatcher (2026-11-06) avoids a separate
call between the scheduler and the generated ordinary/resumable function.
The retained change preserves the runtime bindings and frame protocol.
Fifteen identical fixtures, thirteen alternating batches of 200 calls and one
pinned CPU reproduce approximately 4% gains for VOTE/REDUX and 2–3% for
WARPSYNC in both process orders. Every complete response agrees. Other changes
are small and mixed; this does not resolve the original migration regressions
above. A comparison run during concurrent generation showed misleading
wall-time increases; thread CPU time and a later idle comparison did not
reproduce them. Samples are under `.cache/ordered-gate/inline-dispatch-*`.
Rebuilt production libraries pass 391 native frame, scheduler, barrier and
collective checks (eleven skips) in 87 seconds. The production source matches
the immutable benchmark candidate byte for byte.

An isolated entry counter (2026-11-06) separates extra lane execution from
completed instructions. Original/current executions are 1,152/1,215 for BAR
POPC, 1,600/1,786 for VOTE, 1,552/1,922 for nested convergence,
2,192/2,562 for combined synchronization, and 784/815 for WARPSYNC.
Complete responses, including instruction counts, agree. Resuming suspended
frames therefore adds observable scheduler work, but these counts alone do
not account for all of the timing regression. Instrumentation remains in
temporary copies; production has no counters. Results and source paths are
in `.cache/ordered-gate/step-count-{diagnostic,roots}.json`.

Final ordered-IR performance comparison (2026-11-06) uses the original source,
the final production source and the same fifteen fixture inputs. Thirteen
alternating batches of 200 calls per fixture use one pinned CPU and thread CPU
time; complete responses agree. Candidate/original ratios are:

| Workload | Ratio |
|---|---:|
| BAR POPC | 1.2707 |
| Async copy | 1.0806 |
| VOTE / MATCH / REDUX | 1.1869 / 1.2883 / 1.2499 |
| Three matrix fixtures | 1.1560 / 1.1450 / 1.1793 |
| Nested / exited / predicated / combined convergence | 1.6250 / 1.2740 / 1.2720 / 1.6328 |
| Three WARPSYNC operand forms | 1.1813 / 1.1807 / 1.1848 |

These cooperative costs remain material. Explicit per-lane requests, retained
ticket/snapshot ownership, result validation and extra resume calls replace
operations the original scheduler performed outside instruction bodies.
The profiles and ablations above investigate those costs; they do not attribute
every cycle or establish that further optimization is impossible. Timing
baselines are unchanged. The native path for bodies that cannot suspend remains
ordinary code: the final alias-capture gate agrees on every checksum and has a
median ratio of 0.9820 over nine alternating 100-million-iteration samples.
Results are in `.cache/ordered-gate/final-original-native-performance.json`
and `final-fast-path-performance.log`.

Caching the block runtime pointer was also tested and discarded. It preserved
all fifteen complete responses but slowed several fixtures by 1–3% compared
with the retained dispatcher. The production runtime lookup remains unchanged;
the isolated candidate and samples are under `.cache/ordered-gate/runtime-cache-*`.

The final standard Python suite passes 4,219 tests and 109,434 selected shared
cases in both SM89 floating-point modes, with 180 skips. It took 674 seconds
including fixture construction and native comparisons. An earlier invocation
accidentally omitted the default `native_full` exclusion and was interrupted
during optional exhaustive enumeration; it is not the final suite result.
The final result is in `.cache/ordered-gate/final-python-sm89-standard.log`.

## Cooperative scheduler profiling (2026-11-07)

An isolated worktree on `perf/cooperative-exec` compares against an immutable
snapshot of `67b05ca`. This is an incremental comparison against the ordered
runtime, distinct from the original-source migration comparisons above.
The inputs are the same fifteen cooperative fixtures used there, the aliased
SHFL kernel, and a non-suspending integer kernel that stores its results.
Warm timings use SM89 exact mode. All seventeen complete responses also agree
across native, reference and Ghidra execution. Validation separately covers
SM89/SM90, both FP modes and all three schedules.

Each worker has a separate runtime cache. Measurements run sequentially under
`nice`, pinned to CPU 8, with thirteen alternating baseline/candidate batches.
Batch sizes target 80 ms, bounded to 1–1,000 calls, after an untimed warmup.
A second run reverses process startup and batch order. Wall and process CPU
time are recorded; process CPU includes JVM threads and setup subprocesses.
Ghidra requests call the session handler directly, bypassing result caching.
Setup records separate imports/JVM startup, first requests, lifting, native
library setup and compiler subprocesses. Instrumentation is removed before
warm measurements. The four SM89/SM90 exact/readable languages are generated
and compiled before loading them.

`nice uvx py-spy` profiles identify native allocation in scheduler turns,
Python instruction evaluation and lifting, and Ghidra decoding, execution and
JPype callbacks. An eight-second JVM Flight Recorder tail contains 210 Java
execution samples and 49 native-method samples, including instruction-prototype
construction, p-code userops and reference-queue activity. Ghidra's native
sampling had 637 errors over 4,352 collected samples, so it is diagnostic
rather than a complete cycle attribution. The language build took about
three minutes with two workers: stack inspection identified CPU-bound SLEIGH
specialization/merging, followed by compilation; the generator is unchanged.

The retained scheduler uses a stack array for up to 32 active lanes, a mask
and first-lane pointer instead of a second lane vector, and an existence check
instead of constructing a vector of live block lanes. Traversal order,
predication, suspension/resumption, instruction issuance, retained objects,
validation and failure reporting use the existing paths.

The unchanged-source native control spans ratios 0.990–1.020. The candidate
improves every native input in both process orders: median ratios 0.933 and
0.915 (about 7% and 9% faster). Python median ratios are 0.993 and 0.987;
these small changes do not establish a substantial Python gain. Ratios below
are candidate/baseline process CPU time, first/reversed order. Absolute native
values are the first run's warm wall-time medians.

| Input | Native before / after (µs) | Native ratio | Python ratio | Ghidra ratio (one JVM) |
|---|---:|---:|---:|---:|
| bar_result_POPC_P0 | 105.3 / 98.2 | 0.933 / 0.900 | 0.985 / 0.984 | 0.940 / 0.803 |
| async_128_False_True_False_False | 174.0 / 160.4 | 0.922 / 0.893 | 0.989 / 0.983 | 1.018 / 1.004 |
| vote | 84.2 / 77.9 | 0.923 / 0.920 | 1.007 / 0.995 | 0.999 / 1.003 |
| match | 93.4 / 82.5 | 0.884 / 0.871 | 0.989 / 0.985 | 0.997 / 0.996 |
| redux | 91.5 / 81.8 | 0.894 / 0.881 | 0.977 / 0.986 | 1.003 / 1.004 |
| hmma_f16_16816_alias_16 | 96.8 / 93.1 | 0.961 / 0.950 | 0.981 / 0.978 | 1.007 / 1.003 |
| hmma_f16_1688_alias_16 | 85.8 / 83.2 | 0.969 / 0.960 | 0.986 / 0.983 | 0.449 / 0.669 |
| hmma_tf32_1688_alias_16 | 89.6 / 86.2 | 0.962 / 0.965 | 0.986 / 0.987 | 0.997 / 0.994 |
| nested | 162.4 / 146.6 | 0.903 / 0.914 | 0.989 / 0.998 | 1.007 / 1.002 |
| exited | 97.8 / 90.7 | 0.927 / 0.903 | 0.998 / 0.993 | 0.995 / 0.998 |
| predicated | 98.2 / 92.5 | 0.943 / 0.915 | 0.996 / 0.987 | 1.001 / 1.008 |
| combined | 182.2 / 167.3 | 0.918 / 0.911 | 0.996 / 0.992 | 1.004 / 1.003 |
| warp_sync_immediate | 73.3 / 68.9 | 0.939 / 0.924 | 0.998 / 0.984 | 0.996 / 1.004 |
| warp_sync_register | 74.4 / 69.9 | 0.941 / 0.920 | 0.995 / 0.992 | 0.997 / 1.000 |
| warp_sync_uniform | 73.8 / 69.8 | 0.946 / 0.924 | 0.994 / 0.993 | 0.994 / 1.012 |
| aliased_shfl_round_robin | 85.7 / 77.4 | 0.903 / 0.900 | 0.996 / 0.989 | 0.991 / 0.995 |
| ordinary_integer | 39.7 / 38.3 | 0.965 / 0.952 | 0.993 / 0.994 | 1.001 / 0.989 |

Independent Ghidra processes were not stationary. The two orders measured
nested convergence at ratios 1.211/0.431 and exited convergence at 1.033/3.101;
TF32 measured 1.320/1.307. JVM compilation/collection counters expose some
activity, but do not explain every change. Within an unchanged baseline's
single-JVM F16 matrix samples, CPU time also shifted from about 0.19 to 0.97 s
without a recorded Java collection or compilation. These are measurement
limitations, not accepted speedups or new baselines.

The one-JVM columns alternate the exact original and candidate callback
libraries through the same handler, with a second JVM reversing library load
and sample order. All complete responses agree. Median ratios are 0.997 and
1.002, and no input is over 2% slower in either order. The apparent F16 matrix
gains (ratios 0.449/0.669) overlap shifting execution-time phases; neither
is credited as a reliable scheduler gain.
Temporary thread-CPU timers on BAR, TF32, nested and exited convergence bound
time outside callbacks to at most 0.43% of `sass_run`, including timer overhead.
Thus the scheduler contributes little to Ghidra's total request cost;
decoding, p-code execution, bridge calls and their allocation/collection remain.
The timers observe identical callback counts for both libraries (1,215 BAR,
574 TF32, 1,922 nested and 1,114 exited).

Temporary counters on the unchanged native source count 1,039 removed vector
growth allocations per nested-convergence call, 1,349 per combined call and
186 per integer control call. The per-round ordering vectors remain (71, 91
and 13 allocations respectively). Retained captures, tickets and frames use
the existing ownership machinery. The final pinned native profile has 3,255
samples and no sampling errors. Python launch/memory/output handling remains
material natively; instruction evaluation and per-request lifting dominate
the reference path. No runtime counters or timers are retained.

Fresh-cache setup for the BAR fixture is separate from the warm table above.
The first-request column includes its nested lifting/library setup columns;
these columns must not be added together. Native/Python import setup is about
0.14 s. Ghidra initialization includes JVM startup, language loading and Java
helper compilation, before its first kernel request.

| Engine | Initialization before / after (s) | First request before / after (s) | Lifting before / after (s) | Native library setup before / after (s) |
|---|---:|---:|---:|---:|
| Native | 0.136 / 0.135 | 7.339 / 7.348 | 4.330 / 4.330 | 2.583 / 2.595 |
| Python | 0.137 / 0.134 | 7.513 / 7.466 | 4.688 / 4.628 | 2.335 / 2.348 |
| Ghidra | 5.853 / 5.859 | 4.617 / 4.155 | — | 2.453 / 2.546 |

JVM startup alone takes 2.702/2.882 s. Compiler subprocess time accounts for
2.582/2.593 s natively, 2.333/2.346 s in Python and 2.452/2.544 s in Ghidra's
native callback/runtime libraries. Ghidra decoding is included in request
handling rather than Python lifting. The initial identical-source full native
input setup took 49.7/51.4 s with separate cold caches. These single setup
observations characterize costs, not a setup-performance improvement.

Raw inputs, source hashes, samples, profiles, temporary instrumentation and
scripts remain untracked in the worktree's `.cache/perf/`: `provenance.json`,
`scheduler-{native,python,ghidra}.json`, `reverse-{native,python,ghidra}.json`,
`ghidra-isolated-{0,1}.json`, `scheduler-counts.json`, `ghidra-exclusive.json`,
`cold-setup.json` and `profile-*.raw`. The native gains are incremental; the
larger original-source migration costs documented above remain separate.

Cold validation exposed eight existing failures at two assertion sites, reproduced
unchanged on `67b05ca` (eight failures, 24 skips in 36.8 s). The launch-geometry
test expected `thread 18:` although the canonical diagnostic includes
`thread 18 at 0x30:`; it now checks the complete error string. The native B2R
profile test compared register values with p-code-only metadata added to its
case contracts. It now projects expectations using the existing
`lifted.PCODE_ONLY` policy; register expectations and shared p-code contracts
are unchanged. The first broad cold run was interrupted for this diagnosis
after 892 passes, eight failures and 24 skips in 559 s. Its long tail was
serial compilation of the barrier-state fixture matrix, not an accepted
execution-time regression. Logs are `baseline-failures.log` and
`validation-initial-focused.log` under `.cache/perf/`.

Final validation passes 3,132 pytest items: 1,108 native fixture checks in
139.5 s, 907 focused checks in 76.9 s (24 skips, 18 deselections), and 1,117
Ghidra checks in 348.7 s (93 deselections). The focused selection includes
ordered runtime/definitions, frame suspension, object lifetimes, barriers,
async operations, launch scope, partial warps, geometry, faults and aliases.
The native/Ghidra fixture selections cover control, threads, asynchronous
operations and matrix instructions on SM89/SM90 in both FP modes. Ghidra's
largest phases were fixture emulation (157.5 s) and SM89/SM90 geometry
(40.1/84.0 s); these validation costs are separate from the benchmark table.

An additional 84 cases compare complete responses across all three engines:
SM89/SM90 × exact/readable × round-robin/reverse/seeded × VOTE/MATCH/REDUX,
SHFL and three aliased F16/TF32 matrix fixtures. All agree, with fixture
outputs also checked against their independent references. The closing
pinned baseline profile has 3,204 samples with no sampling errors. Final
stage statuses/times are in `.cache/perf/validation.json`, with
`validation-{native-fixtures,focused,ghidra,combinations}.log` and
`combinations.json`. Shared cases, references, fixture inputs and generated
semantics are unchanged; this run adds no hardware-verification claim.

Reference lift reuse (2026-11-09): the Python kernel engine retains up to 1,024
recent instruction lifts across requests. The key includes the full instruction
bytes, PC, architecture, FP mode and lifter implementation. Each kernel copies
the semantic record before using it; the immutable ordered body can be shared.
Lane state, memory, runtime operations and execution frames remain request-local.
This saves repeated lifting when the same kernels are run with new input data;
eviction simply causes a later request to lift the word again.

## Prerequisite-grid acquisition (2026-12-15)

ACQBULK is the SASS instruction for PTX `griddepcontrol.wait`. It orders a
kernel's execution after its prerequisite grids and their memory operations.
A grid is one launch instance: prerequisite and dependent launches may run
different kernel functions or the same kernel function.
The lifted IR preserves this as the explicit `grid_wait` effect; it does not
reuse asynchronous copy groups or the instruction's dependency-slot waits.

A request executes one launch, so its external prerequisites are assumed
complete by default. The optional runtime context field
`grid_dependencies_complete` expresses this assumption explicitly. Setting it
to `false` makes an enabled ACQBULK fail in the reference, native and Ghidra
engines with `prerequisite grids are incomplete; concurrent grid execution is
unsupported`. A disabled instruction does not acquire or fail. Callers must
finish prerequisite grids and supply their resulting memory before executing
a dependent launch; the built-in scheduler does not run several dependent
grids concurrently. Standalone Python evaluation also records a `grid_wait`
event, and an explicit `sass_grid_wait` runtime handler may provide acquisition.

## Dynamic input discovery

Added 2026-12-15. Given a kernel and a known grid and block, `sass-discover` searches
for inputs that produce global memory activity and finish within the execution budgets.
Strict discovery emits cases only after successful strict replay. Opt-in approximate
discovery can also emit explicitly unverified candidates.
This requires the emulator's C++ compiler and no GPU.

```sh
uv run sass-discover examples/emulator/times3.sass --kernel times3 --grid 2 --block 32 --seed 42 -o case.json
uv run sass-discover examples/emulator/times3.sass --replay case.json
```

A cubin works in place of the source. Select `--kernel NAME` when there are multiple
text sections. Grid and block take one to three comma-separated dimensions in XYZ order.
The command writes one versioned JSON object per line to stdout or `-o FILE`, summaries
and errors to stderr. `--count N` uses N consecutive seeds starting at `--seed` (default 0).
Replay uses the saved kernel name and geometry. A failed generation or replay stops
the batch with nonzero status. Earlier successful records remain in the file.

- Repeat `--arg INDEX=VALUE` to pin unsigned arguments (zero-based, decimal or hex).
  Use `--pointer INDEX` to keep a pointer classification or `--scalar INDEX` for a
  64-bit scalar. Combine the value and classification flags for an explicit scalar.
- `--pattern small` generates integers in 0–15. `random` uses arbitrary 32-bit words and
  `boundary` samples zero, one, signed extrema and all ones. An eight-byte load generates
  one integer with a zero upper word. Wider loads retain individual word values until
  address provenance identifies index slices. Bytes already read or written are preserved
  across overlapping accesses within an attempt.
- `--max-attempts` defaults to 256, `--max-steps` to 200,000 instructions per thread,
  and `--max-memory` to 1 MiB of distinct global bytes touched, counting reads and writes
  together. Python lane state, tracking and compilation consume additional host memory.
  Start with small launches. Use the same or a larger memory budget for replay.
- `--approximate` permits discovery-only host FP32 `MUFU.EX2`, `MUFU.SQRT` and `MUFU.LG2` when the
  exact implementation reports that the operation is unresolved. Every candidate still
  undergoes strict replay. JSONL records have `status: "verified"` or `"unverified"`; both
  share the normal output stream. An unverified record includes `stats.approximations`
  and `stats.verification_error`. `--replay` always runs strictly, including when given
  `--approximate` or an unverified record. Version-1 records without status mean verified.
- `--provenance` collects full byte dependencies. It is also enabled by verbose diagnostics,
  approximation and failed speculative attempts. Reference execution also enables it
  for kernels with assertion references.
- `--verbose` reports byte-field dependencies, argument roles, repairs and assertion
  diagnostics. Normal stderr summaries include verification status and repair counts.

```python
from pathlib import Path
from sass.assemble import assemble_cubin
from sass.decode import cubin
from sass.emulate import discovery

data = assemble_cubin(Path("examples/emulator/times3.sass").read_text())
image = cubin.kernel_image(data, "times3", base=None)
case = discovery.generate(image, grid=2, block=32, seed=42)
print(case.reads, case.writes, case.stats)
discovery.replay(image, case.json())
```

The Python keyword arguments `arguments={index: integer}`, `pointers`, `scalars`, `pattern`,
`max_attempts`, `max_steps`, `max_memory`, `provenance=False` and `approximate=False` correspond to the CLI options. Pass
`report=print` for diagnostics. `case.request(image, output)` creates a normal launch
request for a known output layout. Saved argument strings are little-endian hex payloads.
The case includes the code SHA-256, architecture, allocation intervals, initial RAM
regions, coalesced read ranges, final bytes of every written range and generation statistics.

### Native discovery and instrumentation (2026-12-17)

The default first candidate runs without byte dependencies on the native emulator.
C++ performs instruction execution, allocation checks, input initialization, access
tracking and branch counting. Input bytes use the same BLAKE2s-derived words as the
reference engine; overlapping loads and writes preserve already initialized bytes.
Sparse 256-byte pages carry initialized, initial-input, read and written bitmaps.
Default generation and strict replay share one compiled library and the existing disk cache.
Replay uses fresh state with initialization disabled, and compares read ranges and
final written bytes. There are no Python callbacks in the native execution loop.

A failed speculative execution restarts the same candidate with full provenance;
the restart consumes no additional attempt and adds no failure to the repair history.
Full provenance also uses generated C++ where supported. Arithmetic propagates interned
integer IDs for lazy unions; extracts, concatenation and memory retain byte slices.
C++ resolves the graph and reports source ranges, argument roles and fields,
inferred widths and the loads relevant to repairs. The graph and per-byte load
map stay in C++. Between sampled blocks the runtime compacts global memory
dependency roots and releases lane and shared-memory dependency state.
The reference observer uses the same lazy-ID
strategy. Approximate execution uses the reference path.
Unsupported native forms also fall back to reference execution.

`stats.provenance` records whether dependency tracking ran, and `stats.engine` records
the successful generation engine. Without provenance, dependency statistics
(`address_inputs`, `control_inputs`, `stored_inputs`, `argument_roles`, `inferred_widths`)
are absent. Arguments, memory, accesses, branches, step counts, visited PCs, repairs and
verification remain available. Saved case versions and the replay format are unchanged.

`discovery.generate(..., native=False)` selects reference execution. Public
`discovery.replay(image, case)` defaults to independent reference replay;
`native=True` requests native replay with reference fallback for unsupported forms.
Native-generated cases are checked against independent Python replay in the differential
suite and the VINE benchmarks.

Register-only sequences of up to sixteen instructions are fused for untracked,
single-warp discovery launches. Memory operations, transfers, synchronization,
collectives, suspending operations and potentially faulting primitives end a sequence.
The scheduler disables fusion for multiple warps, multiple concurrently resident
blocks, traces, suspended lanes and any active lane lacking the budget for the whole
sequence. It retains individual instruction counts, visited PCs and fault positions.
`fusion=False` disables this optimization. Full-provenance fusion remains disabled
because its performance has not been established.

On the two-block VINE BERT FP16 benchmark (2,596,864 lane instructions), generation
and strict replay took 558.13 s with eager reference tracking and 137.94 s with lazy
reference tracking. Native compilation took 5.57 s separately. Two warm native runs
took 0.486 and 0.482 s including replay. This multi-warp workload cannot use fusion.
A separate pinned CPU comparison against the earlier native implementation measured
101.1 to 104.1 ms for generation and 95.2 to 98.2 ms for replay. We accepted that
roughly 3% overhead for the shared scheduler.

The isolated fusion benchmark ran a single warp through 2,000 iterations with
sixteen consecutive IADD3 operations per iteration. Median warm time across five
runs fell from 33.72 to 7.25 ms with identical generated cases. This measures a
register-heavy loop and does not predict the gain on memory-heavy kernels.

### Instruction budget (2026-12-17)

The default instruction budget increased from 10,000 to 200,000 per thread after
investigating VINE discovery failures. Static instruction counts omit repeated loop
bodies. In the SM100 BERT TVM FP16 production kernel
`fused_matmul3_add2_add1_kernel`, `BRA.U` at offset `0x1670` returns to `0x2e0`.
The 314-instruction body runs 32 times: `UR4` starts at zero, increments by one,
and is compared with `0x20`. Including 46 setup and 50 final instructions gives
10,144 per thread. The old limit stops at offset `0x10a0` on the last iteration,
matching the reported failure. One complete 128-thread block generated and passed
strict replay with an explicit 11,000 budget: 1,298,432 completed instructions,
without argument or memory repairs.

The SM100 ResNet18 TVM FP32 production kernel `fused_conv2d1_add_relu1_kernel`
branches from `0x21a0` to `0x360`. Its counter starts at one, increments by `0x10`,
and stops at `0x241`, requiring 36 iterations of a body containing up to 485
instructions. Other inspected ResNet loops reach 288 iterations of a 500-instruction
body, approximately 144,000 instructions before setup and finalization. The new
finite budget covers these bounds. Empty `steps dependencies []` is expected when
the loop bound is an instruction immediate rather than an input dependency.

The scheduler counts completed instructions, including predicated-off instructions;
suspension and polling do not add completed steps. Its counting and resumption
behavior is unchanged. Explicit `max_steps` / `--max-steps` values still take
precedence. Replay retains the budget recorded in `stats.max_steps` unless explicitly
overridden; existing cases are not migrated to the new default.

### Block selection and replay

As of 2026-12-17, `--max-blocks N` (Python `max_blocks=8`) takes a positive integer.
Set it to at least the grid's block count for a complete launch. Complete cases retain
version 1. Larger grids produce version 2 cases with the original dimensions and an
ordered `block_ids` list. Block IDs are flattened with X varying fastest. For B blocks
and N samples, sample i uses floor(i × (B − 1) / (N − 1)). A single sample uses block 0.
Replay follows the saved list. Use `discovery.replay` for sampled cases because
`case.request` only supports complete launches.

Each attempt executes one whole block at a time in selection order. Threads see the
original IDs and launch constants. Global memory and its dependencies persist between
blocks. Shared memory, warp collectives and barriers are local to each block. This
schedule cannot model cooperative grid or cluster synchronization. Inter-block races
can also give different results under the ordinary emulator's interleaved schedule.

`stats.sampled` distinguishes sampled from complete verification independently of
`status` and `stats.approximations`. Counts appear in `stats.blocks`, `stats.total_blocks`,
`stats.threads` and `stats.total_threads`. Strict replay checks observed reads and final
writes for participating blocks only. It provides no hardware validation or coverage
of skipped blocks. RAM records remain sparse. Their size can grow with distinct accesses.

On 2026-12-17, both SM80 Vine `fused_conv2d_add_kernel` jobs passed strict sampled
replay on the first attempt with seed 0. Each process ran under a 2 GiB address-space
limit. GNU time measured startup, cubin loading, generation and replay together.

| Vine job | Blocks | Threads | Wall time | Peak RSS |
|---|---:|---:|---:|---:|
| 1212 | 8 / 65,536 | 2,048 / 16,777,216 | 9.62 s | 366,520 KiB |
| 1240 | 8 / 8,192 | 2,048 / 2,097,152 | 9.30 s | 366,148 KiB |

Both executed 84,014 instruction steps per launch and touched 600 distinct global
bytes. The eightfold difference in grid size had little effect on peak memory here.

### How discovery works

The first attempt assigns each eight-byte argument a separate 1 GiB sparse address
range starting at a multiple of 4 GiB. Smaller scalars start at the smaller of 16 and
the launch thread count. Larger by-value parameters start as zero-filled byte arrays.
The common scheduler runs with launch scope and the usual round-robin schedule. Only
bytes read before a write enter the initial state; sparse allocations do not eagerly
allocate their virtual extent.

An observer follows executed ordered statements through registers, temporaries,
arithmetic, predicates and global, shared, local and constant memory. Dependencies
retain origin and byte slices. Whole scalar arguments keep labels such as `arg0`;
structured fields use labels such as `arg0[272:276]`. Register slices preserve fields
from vector loads, adjacent 32-bit fields and split pointer reads. Arithmetic uses
compact dependency sets while retaining byte slices for extracts. Global accesses
record PC, lane, address, width and direction.

Dependency tracking performance (2026-12-17). Sampling 24 active Vine workers with
`uvx py-spy` put about one third of generation samples in range merging in one pass.
The observer now groups slices by origin before sorting. For example, a sum of values
from 64 distinct load addresses needs no interval sorting. Slices from one load
still coalesce only when adjacent or overlapping. A microbenchmark merging 64
distinct memory origins took 23 ms for 1,562 calls, down from 215 ms.

On the SM100 BERT TVM `fused_matmul3_add2_add1_kernel` with grid (1,2,1) and
block (8,16,1), the first 150,000 lane steps took 30.24 s versus 36.48 s before
the change, with peak RSS about 408 MiB in both runs. This measures a generation
prefix under concurrent load. It excludes the rest of the launch and strict replay.

A second pass on 2026-12-17 cached predicate and destination locations across
lanes, kept predicate values local to each suspended instruction, and specialized
single-register accesses. Compared with `619f4a7` on the same CPU core, the
150,000-step prefix above fell from 27.49 to 24.46 s. Ten smaller Vine launches
(IDs 0, 34, 37–40 and 106–109 in the local run) took 6.68 CPU seconds on a warm
second pass, down from 8.33 s. Generation accounted for 3.97 s and strict replay
for 2.71 s, previously 4.89 s and 3.44 s. These are single paired measurements
under concurrent load.

Address faults, memory/instruction budgets, inactive paths and confirmed assertions
feed a deterministic candidate queue. Repairs accumulate on the current candidate,
combined repairs take priority and duplicate candidates are discarded. Discovery can:

- zero contributing memory slices at their inferred width and apply that repair to
  similar loads in the same allocation with the same address dependencies and access size;
- try aligned byte offsets, including separate 4 KiB regions for multiple offsets,
  together with bounded control values and small strides;
- initialize observed count fields from launch geometry and try bounded flag values;
- try each eight-byte window in contiguous argument bytes contributing to the
  faulting address, starting with naturally aligned windows. Each candidate gets
  a sparse allocation and leaves existing pointer fields intact. This handles
  split loads such as the cuBLAS GEMV pointer at bytes 48–55 in the DLRM case;
- reinterpret ambiguous whole eight-byte arguments as scalars.

Argument changes replace individual fields and leave unrelated bytes intact. Explicit
argument values and pointer hints remain fixed. Statistics include inferred widths,
argument roles, memory and argument repairs, previous failures and assertion records.
These are concrete execution heuristics: arithmetic can overestimate dependencies,
field roles can be ambiguous, and runtime collectives may transfer values without
transferring another lane's producing tags. Eight attempts and the original execution
and memory budgets remain the defaults.

### Native device assertions (2026-12-18)

The optional kernel request field `assertions` holds two lists, code offsets for
direct calls and constant-bank addresses for function pointers. The loader uses
zero-addend `__assertfail` relocations of types 58 and 75 in reachable text
(including the linked section offset) and type 2 in a shared or kernel-owned
constant bank. An undefined direct assertion target can remain unlinked.
The metadata participates in the native compilation cache key. Saved discovery
cases obtain it from the image on replay.

Both engines inspect up to 24 instructions from `LEPC` for a straight-line
call with a stable target. A conditional call is checked at the call itself.
The check respects both instruction and call predicates. Native code records
the byte positions of relocated pointers in each lane's registers. Copies
and byte-aligned slices preserve positions, arithmetic and overwrites clear
them, and a register call requires all eight bytes in order with zero offset.
The checks also cover deferred constant loads. No check or tag storage is
generated for kernels without metadata. Functions that can raise assertion
faults end fused sequences.

Ordinary execution and native replay report the thread, setup PC and call PC.
Speculative discovery restarts a failing candidate with native dependency
tracking without consuming a repair attempt. The tracked run exports the
last input-dependent branch and its sources for the failing lane. The Python
observer independently tracks bytes and branches for reference execution.

The following measurements used the original SM89 VINE cubins and launch
dimensions, seed 0, default arguments and seven timed repetitions after
warmup. Discovery includes strict replay. The random cases took two attempts
on 4588 and three on 3052. Both engines agreed on assertion records, failure
messages, attempts, repairs, arguments, initial bytes, reads and final writes.
Restoring the original random word after repair triggered the ordinary and
replay faults shown below.

| Warm wall time (ms, median) | 4588 (8 × 64) | 3052 (2 × 128) |
|---|---:|---:|
| Small-pattern discovery | 85.55 | 54.10 |
| Ordinary execution, small | 10.53 | 6.23 |
| Replay, small | 35.34 | 9.70 |
| Random discovery with repair | 272.93 | 51.32 |
| Ordinary execution after repair | 19.69 | 3.25 |
| Replay after repair | 28.22 | 4.98 |
| Ordinary assertion fault | 6.77 | 2.37 |
| Replay rejection | 1.89 | 2.00 |

Peak process RSS was 360.2 and 360.3 MiB respectively with cached libraries,
including decoder and lifter state. Cold generation, compilation and loading
took 13.5 / 12.4 seconds for ordinary execution, 21.3 / 19.3 seconds for
speculation and replay, and 72.3 / 50.5 seconds for tracked discovery.
The two launches ran concurrently with cold regression builds. Compiler CPU
contention was particularly high during tracked compilation, so these wall
times describe that run only. Launch 3052 failed at setup `0x590`, call
`0x600`, from branch `0x160` depending on argument 5 and the word at
`0x100000100`.

### Approximate execution and strict replay

With approximation enabled, discovery replaces only FP32 EX2, SQRT and LG2 expressions with a
strict-first provider. The fallback uses host `exp2`, `sqrt` and `log2`, explicit FP32 conversion,
NaN/infinity handling, signed zero and overflow/underflow handling. Approximation tags
follow results through arithmetic, registers, predicates and memory, including loads
whose address depends on an approximation. Their records list potential `address`,
`control` and `stored` effects. Control influence is conservative and may extend beyond
reconvergence. Other MUFU operations and unrelated unsupported instructions remain
errors. No emulator semantics or numerical tolerances change.

Replay freezes argument and RAM bytes, disables generation and approximations, checks
read/write ranges and compares final written bytes. Native replay skips discovery-only
provenance work even for kernels with assertion references; access checks and instruction
execution remain strict. A candidate receives verified
status only when these checks pass. Only a strict replay failure on unresolved EX2, SQRT or
LG2 can produce an unverified approximate candidate; other failures and replay
discrepancies propagate. An unverified case is exploratory input, without a successful
strict execution claim.

Success describes one emulated schedule. Sparse allocations can admit indices outside
real buffers, and a scalar can look like a pointer. Pointer graphs and unseen field
roles can remain unresolved. There is no guarantee of GPU safety, race freedom or
application-level meaning. Never pass synthetic virtual addresses to a GPU launch.

### VINE validation (2026-12-15)

The retained 484-launch sample uses `vine-corpus` revision `1148c6b2`, seed 0 and
its original recorded grid/block dimensions. Baseline discovery is from `df4b0c1`.
All runs use the default eight attempts, 10,000 instructions per thread and 1 MiB
of touched global memory, with no argument hints and no GPU execution.

| Original group | Launches | Strict | Approximation enabled |
|---|---:|---|---|
| Successful | 349 | All verified | All verified |
| IREE address failures | 13 | All verified | All verified |
| TensorRT inactive `naiveSlice` structures | 4 | All verified | All verified |
| Assertion paths | 2 | 4588 verified; 3052 reaches EX2 | 4588 verified; 3052 reaches independent ordering failure |
| EX2 / SQRT failures | 7 / 3 | Unresolved | All ten emitted as unverified candidates |
| Other emulator limitations | 106 | Original classifications retained | Original classifications retained |

Strict discovery verifies **367/484**, preserving every original success. Approximate
discovery verifies the same 367, emits ten unverified candidates and reports 107
remaining failures. Strict failures are 57 ordering, 47 ACQBULK, one IADD width,
one missing EXIT, eight EX2 and three SQRT. Approximate failures replace the eleven
MUFU failures with launch 3052's independent ordering failure. Discovery leaves numerical tolerances and
emulator instruction semantics alone.

Random-pattern discovery of 4588 additionally exercises the assertion detector:
lane 0 reaches setup at `0x6b0`, the confirmed call is at `0x720`, and branch `0x200`
depends on the first input word. Repairing that word produces a strict replay.
Unit tests also cover ordinary calls, overwritten targets, nonzero relocation
addends and exhausted assertion retries.

The same eight-worker runner measured the following end-to-end runs, including
strict replay. Peak RSS is the maximum worker RSS, including decoder/lifter caches
and provenance, rather than the synthetic RAM budget. Attempt statistics cover
emitted cases; failed cases retain their execution diagnostics.

| Mode | Verified | Unverified | Failures | Seconds | Peak worker MiB | Mean / max attempts |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 349 | 0 | 135 | 345.2 | 1239 | 1.01 / 2 |
| Strict | 367 | 0 | 117 | 158.9 | 1060 | 1.09 / 4 |
| Approximate | 367 | 10 | 107 | 159.2 | 1060 | 1.09 / 4 |

Profiling caught repeated copies of byte dependency sets in the first implementation.
Compact arithmetic summaries preserve slices without those copies. Replay now avoids
rebuilding discovery-only dependencies on images without assertion references. Nine
launches that initially appeared slower were checked serially on identical frozen
inputs, alternating baseline/current with one warm-up and two measured replays. Final
replays were 14–52% faster; the earlier apparent regressions were not accepted as new
baselines. The largest matrix launch dominates total wall time. Baseline and final
resource figures use the same runner, rather than the original sample's 16-worker run.

`tests/test_discovery.py` and adjacent cubin, launch and assembler checks passed 286
tests (two GPU tests deselected). All 21 launches involving refinements or assertion
paths were rechecked after preserving load origins per lane and limiting repairs to
their allocation; classifications and frozen inputs/outputs were unchanged. The final
full runs also preserve every verified case's frozen arguments, allocations and RAM
reads/writes from the preceding full run.

Local cases, per-launch results, summaries, profiles and comparisons are under
`.cache/discovery-plan/`; corpus binaries and generated cases are not committed.

### Initial discovery sample (2026-12-15)

Five SM89 entries completed and replayed with grid 1, block 8, seed 0, small inputs
and a 500-step limit. The sample uses the repository's `double_minmax.cubin` and
`sin-kernel.cubin`, plus the two smallest text sections in the local
`libcurand.so.10.4.0.31.sm_89.cubin`. Both cuRAND copies initially exceeded an
allocation because a 64-bit offset was classified as a pointer. Trying that argument
as a scalar succeeded. These tiny launches measure feasibility only.

| Kernel | Attempts | Visited PCs / text slots | Branch outcomes | RAM accesses | Input / touched bytes | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| double_fmax | 1 | 23/32 | 6 | 24 | 128/192 | 0.842 |
| double_fmin | 1 | 23/32 | 6 | 24 | 128/192 | 0.015 |
| sem_probe | 1 | 27/40 | 1 | 32 | 96/128 | 0.021 |
| cpy_mtgp (true, 0) | 2 | 17/32 | 3 | 16 | 32/64 | 0.023 |
| cpy_mtgp (false, 256) | 2 | 17/32 | 3 | 16 | 32/64 | 0.012 |

Times include replay with cached compiled scheduler libraries in one Python process.
The first entry includes initial decoder setup. Peak process RSS was 362 MiB.
Text slots include padding. Access counts refer to the successful discovery attempt.

### Discovery memory budget on TVM ResNet18 (2026-12-17)

SM100 production FP32 artifact `5b95a5698ee8`, launch 19
(`fused_conv2d9_relu4_kernel`), runs all eight blocks of grid (1, 8, 1)
with block (8, 16, 1). The host wrapper declares FP32 tensors and
`device/module-000.cu` orders the pointers as output, input, weights.
Each block reads 64 output channels of weights (294,912 floats).
Even one block exceeds the default 1 MiB.

Native discovery with a 12 MiB limit verified replay on attempt one with
no repairs. The two reads covered 8,192 bytes at `0x200000000` (1×512×2×2)
and 9,437,184 bytes at `0x300000000` (512×512×3×3). The write covered
8,192 bytes at `0x100000000` (1×512×2×2), totaling 9,453,568 distinct
bytes. Both 1 and 4 MiB failed at `0xe30` on arg2. Refinements can
reinterpret a presumed pointer as a scalar when multiple arguments
contribute addresses. Zeroing arg2 leaves the weight offset `0x48000`
outside allocations. This secondary failure says nothing about the
validity of the original pointer.

With the 1 MiB limit and one attempt, resolving dependencies in C++ reduced
the failure report from 137,911,742 to 231 bytes and process peak RSS from
2.79 to 0.94 GiB on this launch. The failure still identified thread 56,
PC `0xe30` and arg2. These are single-process measurements. Native tracking
still retains the per-byte graph during execution.

### Full VINE run memory and termination (2026-12-18)

The 24-worker corpus runner lost a Python worker to the kernel OOM killer
at 21:50 on December 17. The victim had 24.7 GiB of anonymous resident
memory. Several other Python processes in the same OOM snapshot were
also using multiple GiB. The runner only recorded launch IDs after jobs
returned, so its checkpoint cannot identify the victim's launch.
A separate worker-kill reproduction confirmed that Python's
`multiprocessing.Pool.imap_unordered` replaces the worker but leaves the
iterator waiting for the lost result.

In an isolated replay of corpus job 1074, a ResNet18 convolution, the
1 MiB global-memory limit was reached with 16,732,633 native dependency
nodes, including 15,684,036 interned unions. Before report assembly the
heap had about 1.93 GiB in live allocations. Python's high-water RSS
was 2.26 GiB before decoding the 201-byte failure report and did not
increase during decode. The dependency pool keeps intermediate nodes and
its union lookup table until compaction at a block boundary or destruction
of the execution state. Neither allocation is covered by the emulated
global-memory limit. After three identical jobs in one worker, RSS was
roughly 1.5 GiB after collection and 351 MiB after returning free allocator
pages each time. This reproduces substantial per-job graph growth and
allocator retention without showing cumulative live growth on that input.

Three reduction launches from the overnight run (6411, 14687, 14811)
reproduced a different allocation spike. Job 14811 returned a
164,626,698-byte dependency report with 1,048,576 repair rows, 1,048,577
control roots and 1,048,578 failure roots. Current RSS rose from 1.19 GiB
before decoding to 2.13 GiB after decoding and 3.05 GiB after building
Python dependency objects. It peaked at 3.35 GiB over the full run.
The convolution and reduction profiles explain measured peaks in those
launches. The overnight worker's 24.7 GiB has yet to be attributed.

The OOM task table narrows the likely workload. Two of the original
workers (438202 and 438206 in the archived process snapshot) were still
present at the kill. Two unfinished GEMMs had been dispatched in the
first wave. The other eight unfinished jobs before the checkpoint
frontier were identical DLRM embedding-bag launches, dispatched around
20:04 based on neighboring case timestamps. The task table contains
eight Python PIDs from 509859 through 510035, including the victim.
Those PIDs fall between journaled process births at 19:55 and 20:05.
Fourteen newer Python PIDs are consistent with the remaining 24-worker
pool slots. This is circumstantial evidence for the embedding-bag
workload. No historical record maps the victim PID to a launch or
reports its live heap by allocation type.

An isolated test of the reference interpreter's dependency pool shows
another growth mechanism. Resolving every prefix of 6,000 distinct byte
sources retained 18,008,999 set entries across cached resolutions.
The sets occupied 820 MiB by Python object size, excluding the sources,
dictionary and graph nodes. The prefix case is quadratic in the number
of sources even though it uses only 6,000 emulated bytes. The initial
embedding-bag samples have not shown comparable growth, so this test
establishes a possible mechanism without attributing the historical
peak to it. Bounding the resolved-set cache to 16 MiB reduced peak RSS
on the same prefix test from 853 MiB to 49 MiB. Evicted sets are
reconstructed from the dependency graph when needed.

The next morning's command-session restart appended 60 results. Its last
write was at 07:43:55. The replacement Codex process started at 07:43:59
and Codex recorded a shutdown for the same thread at 07:44:01. The
journal contains no OOM kill at that time. Command-session teardown is
the likely cause of the interruption. The runner has no saved exit
status or signal for that invocation. The new runner uses a separate
systemd user service and logs worker PIDs and launch IDs before work
starts.

### Discovery replay for #164–#167 (2026-12-17)

With the semantics applied to discovery revision d9ed37d, all 19 reported
launches reproduced their read ranges, write ranges and final bytes in
strict replay using the manifests' grid and block dimensions.

| Form | Architecture | Manifest ordinals |
| --- | --- | --- |
| LDG.U.128 | SM75 | ResNet18 11, 18, 25 |
| UIADD3.64 | SM120 and SM121 | ResNet18 5, 8, 12, 15, 19, 22 on each |
| STG.256 | SM121 | Conv2d-1x1 0 and Depthwise-Pointwise 2 |
| LDG.256 | SM121 | ResNet18 11 and 18 |

SM121 uses the SM120 description. Replay tests emulator consistency.
The additional SM75 Conv1d-s2-p1 launch (ordinal 1) passed LDG.U.128
at 0x100 and stopped at `ULDC UR4, c[0x3][UR4]` at 0x3c0.
