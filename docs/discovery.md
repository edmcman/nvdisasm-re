# Dynamic input discovery

Given a kernel and a known grid and block, `sass-discover` searches for inputs that produce
global memory activity and finish within the execution budgets. Strict discovery emits cases only
after successful strict replay. Opt-in approximate discovery can also emit explicitly unverified
candidates. It runs on the emulator ([emulation.md](emulation.md)) and needs its C++ compiler and no GPU.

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
  `--max-total-steps` to 2^28 (about 268 million) instructions per attempt over all threads,
  `--max-blocks` to 8, and `--max-memory` to 1 MiB of distinct global bytes touched,
  counting reads and writes together. Python lane state, tracking and compilation consume
  additional host memory, and native dependency graphs are not covered by the limit (see
  [Memory use](#memory-use)). Start with small launches. Use the same or a larger memory budget
  for replay.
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
`max_attempts`, `max_steps`, `max_total_steps`, `max_blocks`, `max_memory`, `provenance=False` and `approximate=False`
correspond to the CLI options. Pass `report=print` for diagnostics. `case.request(image, output)`
creates a normal launch request for a known output layout. Saved argument strings are little-endian
hex payloads. The case includes the code SHA-256, architecture, allocation intervals, initial RAM
regions, coalesced read ranges, final bytes of every written range and generation statistics.

## Instruction budget

The default budget of 200,000 instructions per thread covers loop bodies that static instruction
counts omit. In the SM100 BERT TVM FP16 kernel `fused_matmul3_add2_add1_kernel`, `BRA.U` at
`0x1670` returns to `0x2e0`; the 314-instruction body runs 32 times (`UR4` counts from zero to
`0x20`), so with 46 setup and 50 final instructions a thread executes 10,144 instructions. The
SM100 ResNet18 TVM FP32 kernel `fused_conv2d1_add_relu1_kernel` branches from `0x21a0` to `0x360`
for 36 iterations of up to 485 instructions, and other ResNet loops reach 288 iterations of a
500-instruction body, about 144,000 instructions before setup and finalization. Empty
`steps dependencies []` is expected when the loop bound is an instruction immediate rather than an
input dependency.

The per-thread budget alone allows 1.6 billion instructions for eight blocks of 1,024 threads, about
16 minutes of native tracking. `max_total_steps` / `--max-total-steps` therefore bounds each attempt
over all sampled threads. Its default grows in proportion to the sampled block count above eight.
The largest verified Vine case, a 512-thread-block launch, uses 210 million. Replay applies only the
per-thread budget because a saved case is known to finish.

The scheduler counts completed instructions, including predicated-off instructions; suspension and
polling do not add completed steps. Explicit `max_steps` / `--max-steps` values take precedence.
Replay keeps the budget recorded in `stats.max_steps` unless explicitly overridden, so cases saved
with an older default replay with their own budget.

## Block selection and replay

`--max-blocks N` (Python `max_blocks`) takes a positive integer. Set it to at least the grid's
block count for a complete launch. Complete cases are version 1. Larger grids produce version 2
cases with the original dimensions and an ordered `block_ids` list. Block IDs are flattened with X
varying fastest. For B blocks and N samples, sample i uses floor(i × (B − 1) / (N − 1)). A single
sample uses block 0. Replay follows the saved list. Use `discovery.replay` for sampled cases
because `case.request` only supports complete launches.

Each attempt executes one whole block at a time in selection order. Threads see the original IDs
and launch constants. Global memory and its dependencies persist between blocks. Shared memory,
warp collectives and barriers are local to each block. This schedule cannot model cooperative grid
or cluster synchronization. Inter-block races can also give different results under the ordinary
emulator's interleaved schedule.

`stats.sampled` distinguishes sampled from complete verification independently of `status` and
`stats.approximations`. Counts appear in `stats.blocks`, `stats.total_blocks`, `stats.threads` and
`stats.total_threads`. Strict replay checks observed reads and final writes for participating
blocks only. It provides no hardware validation or coverage of skipped blocks. RAM records remain
sparse; their size grows with distinct accesses.

## How discovery works

The first attempt assigns each eight-byte argument a separate 1 GiB sparse address range starting
at a multiple of 4 GiB. Smaller scalars start at the smaller of 16 and the launch thread count.
Larger by-value parameters start as zero-filled byte arrays. The common scheduler runs with launch
scope and the usual round-robin schedule. Only bytes read before a write enter the initial state;
sparse allocations do not eagerly allocate their virtual extent.

Dependency tracking follows executed ordered statements through registers, temporaries,
arithmetic, predicates and global, shared, local and constant memory. Dependencies retain origin
and byte slices. Whole scalar arguments keep labels such as `arg0`; structured fields use labels
such as `arg0[272:276]`. Register slices preserve fields from vector loads, adjacent 32-bit fields
and split pointer reads. Arithmetic uses compact dependency sets while retaining byte slices for
extracts. Global accesses record PC, lane, address, width and direction. Range merging groups
slices by origin before sorting, so a sum of values from many distinct load addresses needs no
interval sorting; slices from one load coalesce only when adjacent or overlapping.

Address faults, memory/instruction budgets, inactive paths and confirmed assertions feed a
deterministic candidate queue. Repairs accumulate on the current candidate, combined repairs take
priority and duplicate candidates are discarded. Discovery can:

- zero contributing memory slices at their inferred width and apply that repair to
  similar loads in the same allocation with the same address dependencies and access size;
- try aligned byte offsets, including separate 4 KiB regions for multiple offsets,
  together with bounded control values and small strides;
- set observed count fields to small values (at most 16) before launch-sized ones, because a
  thread-count loop bound can exhaust the instruction budget, and try bounded flag values.
  For inactive branches, try changing selected fields independently as well as
  together. Within a by-value structure, also try the two 32-bit halves of an
  eight-byte control field;
- try each eight-byte window in contiguous argument bytes contributing to the
  faulting address, starting with naturally aligned windows. Each candidate gets
  a sparse allocation and leaves existing pointer fields intact. If the same address
  error and dependencies recur, try the remaining windows from the original candidate
  before refining the failed pointer choice further. This handles
  split loads such as the cuBLAS GEMV pointer at bytes 48–55 in the DLRM case;
- reinterpret ambiguous whole eight-byte arguments as scalars. For an address
  or memory-budget failure, also try a smaller value for a control field used as
  a count when its bytes do not contribute to a memory address. This can
  reclassify an argument initialized as a pointer if the kernel uses it as a
  loop bound;
- on memory-budget exhaustion, try those smaller counts without rewriting
  observed buffer addresses. When no candidate succeeds, the error reports the
  memory limit alongside the attempt history.

Argument changes replace individual fields and leave unrelated bytes intact. Explicit argument
values and pointer hints remain fixed. Statistics include inferred widths, argument roles, memory
and argument repairs, previous failures and assertion records. These are concrete execution
heuristics: arithmetic can overestimate dependencies, field roles can be ambiguous, and runtime
collectives may transfer values without transferring another lane's producing tags.

### Search limitations

The configured memory budget limits the number of distinct global bytes touched.
Discovery keeps this limit when trying alternate arguments. Kernels with larger
fixed working sets need a larger configured budget.

Inactive execution selects the last input-dependent branch recorded for the
lowest-index lane. If that branch is a loop exit or another downstream
condition, discovery can miss the fields that kept the kernel inactive.
Independent field changes and 32-bit subfields cover some common layouts.
The search still relies on observed branch dependencies and load widths, which
can conflate packed values or miss relationships between descriptor fields.

## Native discovery

The first candidate runs on the native emulator without byte dependencies. C++ performs
instruction execution, allocation checks, input initialization, access tracking and branch
counting. Input bytes use the same BLAKE2s-derived words as the reference engine; overlapping
loads and writes preserve already initialized bytes. Sparse 256-byte pages carry initialized,
initial-input, read and written bitmaps. Generation and strict replay share one compiled library
and the disk cache. Replay uses fresh state with initialization disabled, and compares read ranges
and final written bytes. There are no Python callbacks in the native execution loop.

A failed speculative execution restarts the same candidate with full provenance; the restart
consumes no attempt and adds no failure to the repair history. Full provenance also uses generated
C++ where supported. Arithmetic propagates interned integer IDs for lazy unions; extracts,
concatenation and memory retain byte slices. C++ resolves the graph and reports source ranges,
argument roles and fields, inferred widths and the loads relevant to repairs; the graph and per-byte
load map stay in C++. Between sampled blocks the runtime compacts global memory dependency roots
and releases lane and shared-memory dependency state. The reference observer uses the same lazy-ID
strategy. Approximate execution uses the reference path, and unsupported native forms fall back to
reference execution.

`stats.provenance` records whether dependency tracking ran, and `stats.engine` the successful
generation engine. Without provenance, dependency statistics (`address_inputs`, `control_inputs`,
`stored_inputs`, `argument_roles`, `inferred_widths`) are absent. Arguments, memory, accesses,
branches, step counts, visited PCs, repairs and verification remain available.

`discovery.generate(..., native=False)` selects reference execution. Public
`discovery.replay(image, case)` defaults to independent reference replay; `native=True` requests
native replay with reference fallback for unsupported forms. Native-generated cases are checked
against independent Python replay in the differential suite and the VINE benchmarks.

Register-only sequences of up to sixteen instructions are fused for untracked, single-warp
discovery launches. Memory operations, transfers, synchronization, collectives, suspending
operations, potentially faulting primitives and functions that can raise assertion faults end a
sequence. The scheduler disables fusion for multiple warps, multiple concurrently resident blocks,
traces, suspended lanes and any active lane lacking the budget for the whole sequence. It retains
individual instruction counts, visited PCs and fault positions. `fusion=False` disables it.
Full-provenance fusion is disabled because its performance has not been established.

## Assertions during discovery

Discovery uses the kernel's assertion metadata ([Native device assertions](emulation.md#native-device-assertions));
saved cases obtain it from the image on replay. Both engines check assertions. Ordinary execution
and native replay report the thread, setup PC and call PC. Speculative discovery restarts a failing
candidate with native dependency tracking without consuming a repair attempt; the tracked run
exports the last input-dependent branch and its sources for the failing lane, and repairing those
inputs is a discovery candidate. The Python observer tracks bytes and branches independently for
reference execution. For example, random-pattern discovery of VINE launch 4588 reaches setup at
`0x6b0` with the confirmed call at `0x720`, from branch `0x200` depending on the first input word;
launch 3052 fails at setup `0x590`, call `0x600`, from branch `0x160` depending on argument 5 and
the word at `0x100000100`.

## Approximate execution and strict replay

With approximation enabled, discovery replaces only FP32 EX2, SQRT and LG2 expressions with a
strict-first provider. The fallback uses host `exp2`, `sqrt` and `log2`, explicit FP32 conversion,
NaN/infinity handling, signed zero and overflow/underflow handling. Approximation tags follow
results through arithmetic, registers, predicates and memory, including loads whose address
depends on an approximation. Their records list potential `address`, `control` and `stored`
effects. Control influence is conservative and may extend beyond reconvergence. Other MUFU
operations and unrelated unsupported instructions remain errors. No emulator semantics or
numerical tolerances change.

Replay freezes argument and RAM bytes, disables generation and approximations, checks read/write
ranges and compares final written bytes. Native replay skips discovery-only provenance work even
for kernels with assertion references; access checks and instruction execution remain strict. A
candidate receives verified status only when these checks pass. Only a strict replay failure on
unresolved EX2, SQRT or LG2 can produce an unverified approximate candidate; other failures and
replay discrepancies propagate. An unverified case is exploratory input, without a successful
strict execution claim.

Success describes one emulated schedule. Sparse allocations can admit indices outside real buffers,
and a scalar can look like a pointer. Pointer graphs and unseen field roles can remain unresolved.
There is no guarantee of GPU safety, race freedom or application-level meaning. Never pass
synthetic virtual addresses to a GPU launch.

## Memory use

The global-memory limit covers emulated bytes only. Native dependency tracking keeps intermediate
nodes and its union lookup table until compaction at a block boundary or destruction of the
execution state, and neither is covered by the limit. In an isolated replay of VINE job 1074 (a
ResNet18 convolution), the 1 MiB limit was reached with 16,732,633 dependency nodes, 15,684,036 of
them interned unions, and about 1.93 GiB of live heap; Python's peak RSS was 2.26 GiB. Repeating the
job three times in one worker left about 1.5 GiB RSS after collection and 351 MiB after returning
free allocator pages, so growth is per job, not cumulative. Resolving dependencies in C++ keeps
failure reports small: on TVM ResNet18 `fused_conv2d9_relu4_kernel` (SM100 artifact `5b95a5698ee8`,
launch 19, grid (1, 8, 1), block (8, 16, 1)) with a 1 MiB limit and one attempt, the report is 231
bytes and peak RSS 0.94 GiB.

Some failures still produce large reports. Reduction launches 6411, 14687 and 14811 return
dependency reports with about a million repair, control and failure roots; job 14811's report is
164,626,698 bytes, and RSS rose from 1.19 GiB before decoding to 3.05 GiB after building Python
dependency objects (3.35 GiB peak).

The reference interpreter's dependency pool bounds its cache of resolved sets
(`RESOLVED_CACHE_BYTES`, 16 MiB) and reconstructs evicted sets from the graph. Without the bound,
resolving every prefix of 6,000 distinct byte sources is quadratic: it retained 18 million set
entries (820 MiB); with it, peak RSS on that test is 49 MiB.

One unattributed out-of-memory kill remains: a 24-worker VINE run lost a worker with 24.7 GiB of
anonymous memory. The evidence points at DLRM embedding-bag launches but does not establish it. The
corpus runner runs as a separate systemd user service and logs worker PIDs and launch IDs before
work starts, so a recurrence can be attributed. `multiprocessing.Pool.imap_unordered` replaces a
killed worker but waits forever for its lost result.

A kernel whose working set exceeds 1 MiB needs a larger `--max-memory`. TVM ResNet18
`fused_conv2d9_relu4_kernel` (above; output, input and weight pointers) reads 64 output channels of
weights (294,912 floats) per block, so even one block exceeds 1 MiB. With a 12 MiB limit native
discovery verified on the first attempt without repairs: reads of 8,192 bytes at `0x200000000`
(1×512×2×2) and 9,437,184 bytes at `0x300000000` (512×512×3×3), and a write of 8,192 bytes at
`0x100000000`, 9,453,568 distinct bytes in all. Limits of 1 and 4 MiB fail at `0xe30` on arg2.

## Performance

On the two-block VINE BERT FP16 benchmark (2,596,864 lane instructions), generation and strict
replay take 137.94 s with lazy reference dependency tracking (558.13 s with eager tracking). Native
compilation takes 5.57 s separately, and two warm native runs took 0.486 and 0.482 s including
replay. This multi-warp workload cannot use fusion. Running native discovery through the shared
scheduler costs about 3% against the earlier dedicated native implementation (101.1 to 104.1 ms
for generation and 95.2 to 98.2 ms for replay, pinned CPU).

An isolated fusion benchmark (one warp, 2,000 iterations of sixteen consecutive IADD3 operations)
takes 7.25 ms median warm time over five runs, against 33.72 ms without fusion, with identical
generated cases. It measures a register-heavy loop and does not predict the gain on memory-heavy
kernels.

On the SM100 BERT TVM `fused_matmul3_add2_add1_kernel` with grid (1,2,1) and block (8,16,1), the
first 150,000 lane steps of reference generation take 24.46 s under concurrent load. Ten smaller
VINE launches (IDs 0, 34, 37–40 and 106–109) take 6.68 CPU seconds warm: 3.97 s generation and
2.71 s strict replay.

Sampled launches stay small: both SM80 VINE `fused_conv2d_add_kernel` jobs passed strict sampled
replay on the first attempt with seed 0 under a 2 GiB address-space limit (GNU time, including
startup, cubin loading, generation and replay). Each executed 84,014 instruction steps and touched
600 distinct global bytes.

| VINE job | Blocks | Threads | Wall time | Peak RSS |
|---|---:|---:|---:|---:|
| 1212 | 8 / 65,536 | 2,048 / 16,777,216 | 9.62 s | 366,520 KiB |
| 1240 | 8 / 8,192 | 2,048 / 2,097,152 | 9.30 s | 366,148 KiB |

Assertion-path launches on the original SM89 VINE cubins and dimensions (seed 0, default
arguments, median of seven warm repetitions, discovery including strict replay; random cases took
two attempts on 4588 and three on 3052; both engines agreed on every record):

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

Peak process RSS was about 360 MiB with cached libraries, including decoder and lifter state.

## Validation

The VINE sample of 484 launches uses `vine-corpus` revision `1148c6b2`, seed 0 and its recorded
grid/block dimensions, with eight attempts, 10,000 instructions per thread, 1 MiB of touched global
memory, no argument hints and no GPU execution, on an eight-worker runner. Peak RSS is the maximum
worker RSS, including decoder/lifter caches and provenance.

| Launch group | Launches | Strict | Approximation enabled |
|---|---:|---|---|
| Successful before input repairs | 349 | All verified | All verified |
| IREE address failures | 13 | All verified | All verified |
| TensorRT inactive `naiveSlice` structures | 4 | All verified | All verified |
| Assertion paths | 2 | 4588 verified; 3052 reaches EX2 | 4588 verified; 3052 reaches an ordering failure |
| EX2 / SQRT failures | 7 / 3 | Unresolved | All ten emitted as unverified candidates |
| Other emulator limitations | 106 | Fail | Fail |

| Mode | Verified | Unverified | Failures | Seconds | Peak worker MiB | Mean / max attempts |
|---|---:|---:|---:|---:|---:|---:|
| Strict | 367 | 0 | 117 | 158.9 | 1060 | 1.09 / 4 |
| Approximate | 367 | 10 | 107 | 159.2 | 1060 | 1.09 / 4 |

Strict failures are 57 ordering, 47 ACQBULK, one IADD width, one missing EXIT, eight EX2 and three
SQRT. With approximation the eleven MUFU failures become unverified candidates, and launch 3052
moves on to an ordering failure. Unit tests also cover ordinary assertion calls, overwritten
targets, nonzero relocation addends and exhausted assertion retries. Local cases, per-launch
results, summaries and profiles are under `.cache/discovery-plan/`; corpus binaries and generated
cases are not committed.

Tiny SM89 launches (grid 1, block 8, seed 0, small inputs, 500-step limit) on the repository's
`double_minmax.cubin` and `sin-kernel.cubin` and the two smallest text sections of
`libcurand.so.10.4.0.31.sm_89.cubin` complete and replay; the cuRAND kernels need the
pointer-to-scalar repair for a 64-bit offset.

### Launches for issues #164–#167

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
