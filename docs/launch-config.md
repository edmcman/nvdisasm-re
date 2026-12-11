# Launch configurations from cubins

`sass-launch-config FILE [--kernel K] [--json]` (`src/sass/launch_config/`) predicts the block and
grid sizes the host launches each kernel with. It reads only the cubin. Each size comes with the
evidence that fixed it. A size it cannot fix is `?`, with the reason:

```
conv3d_kernel: block (1024, 1, 1) grid (?, 1, 1)
  block.x = 1024  (race/hole)
  block.y = 1  (race (a repeat along an unread axis))
  grid.x = ?  (no block up to 2147483647 is idle)
```

It evaluates the global stores of `sass-symbolic` (`docs/symbolic.md`) concretely, thread by
thread, over candidate launches, and keeps the launches whose stores are consistent (the race/hole
check below). Facts from the metadata come first; every other step is a named assumption, and the
evidence of each size names the assumptions that decided it.

## Metadata (`cubin.kernel_image`, 2026-12-10)

Established with `tests/launch_config/bounds.cu`. It is built for SM90 by nvcc 13.0 and ptxas,
with `.reqntid` added to one entry's PTX, and read with `cuobjdump -elf`:

| attribute | id | payload | key |
|---|---|---|---|
| `EIATTR_MAX_THREADS` (`.maxntid`, `__launch_bounds__(n)` gives `(n, 1, 1)`) | 0x05 | 3 × u32 | `max_threads` |
| `EIATTR_REQNTID` (`.reqntid`) | 0x10 | 3 × u32 | `required_threads` |
| `EIATTR_CTA_PER_CLUSTER` (`__cluster_dims__`; `EIATTR_EXPLICIT_CLUSTER` 0x3e marks it) | 0x3d | 3 × u32 | `cluster_blocks` |
| `.nv.shared.<kernel>` NOBITS `sh_size` | — | — | `shared_size` |

- `shared_size` is where the kernel's shared addresses end, not the size of its arrays. On SM90 the
  first 0x400 bytes are reserved: `tile[128]` of floats sits at 0x400 and the section is 0x600 bytes.
- `EIATTR_CTAIDZ_USED` was not emitted for a kernel reading `blockIdx.z` on SM90, so whether an axis
  is used comes from the code instead.
- `sass-symbolic` bounds `tid.<d>` by `required_threads[d]` when the cubin requires it. A required
  size of 1 makes the index the constant 0.

## Race and hole check (`check.shapes`, 2026-12-10)

A launch passes when its stores are those of a correct kernel:
- **No race.** No two different threads plain-store (not atomically) the same global address. A
  thread storing an address again, in a later loop iteration, is fine.
- **No hole.** Each output's stored bytes form one contiguous range.

Too large a block races with the next block (`256*ctaid.x + tid.x` with 512 threads: thread 256 of
block 0 and thread 0 of block 1 store one element). Too small a block leaves a hole between blocks
(128 threads leave elements 128..255 unwritten). Only 256 passes.

How it is evaluated:
- **Inputs.** The k-th pointer gets the base `(k + 1) << 40`, so an address's output is its bits
  above 40. Pointers are the 64-bit arguments, or 64-bit fields of a struct argument
  (`arg0[127:64]`, `docs/symbolic.md`), that some access adds with coefficient 1; a field's base sits
  at its bit offset, the struct's other bits 0. Solved loop trip counts are fixed. A store reading
  any other argument bits, or `ntid`/`nctaid`, is not checked (`store 0x80 reads arg1`, `store 0x6a0
  reads arg0[287:256]`).
- **Compiled.** Each store's address and guard become a Python function over `bitvec.OPS`
  (`evaluate`'s semantics), so float guards evaluate too.
- **Loops.** Only the loops whose counter a store reads are iterated; other iterations repeat its
  stores. A trip count `sass-symbolic` leaves unsolved is found by running the back-edge condition
  when it reads only the counter (`iterated`).
- **Loaded values.** A guard reading a loaded value (`ld@…`, at most two) holds if it holds for any of
  0, 1.0f, infinity, NaN and 0x12345678, so every possible writer counts.
- **Unread axes are 1.** A second thread or block along an axis the stores never read repeats every
  store of the first: a race.
- **Sweep.** For each size of the other read thread axes, the first read axis grows one thread at a
  time, and only the new threads are evaluated. A thread's stores do not depend on the block shape
  (no `ntid` is read), so growing the block only adds threads, and the first race ends the sweep. A
  race at size 1 rules out every componentwise larger shape of the other axes. The sweep stops at
  1024 threads, or `__launch_bounds__`'s product: a larger launch fails.
- **Blocks.** Block 0 and the next block along each read grid axis are evaluated. Holes are judged
  along the nearest grid axis, the one whose next block's stores start closest: a farther axis's
  neighbour is adjacent only once the whole grid below it is in place.
- **Interleaved tiles.** One block's tile may interleave with its neighbours' (a tiled matmul's rows,
  MLP-Block). With block 0 storing T bytes over a span W and the next block starting s later, k
  blocks are contiguous only when k = ⌈(W − s)/(T − s)⌉ (rounded up: a guard may cut the last block
  short). Those k blocks are evaluated (at most 2048, Conv2d-3x3 needs 32 and resnet18's
  `conv2d_kernel` 392). If block k then races with them, the grid along that axis is k: fewer blocks
  leave the hole and more race. The extension uses its own coverage, so a race among its blocks rules
  out that shape alone. The formula assumes block j starts j·s after block 0; blocks spaced unevenly
  (2026-12-11, below) are not closed.
- **Budget.** At most 8,000,000 store evaluations per kernel (threads × iterations), memoized per
  thread.

## Block (`infer.block`)

1. **Fact:** `required_threads` (`EIATTR_REQNTID`) fixes all three sizes.
2. Shapes over `.maxntid`'s product are dropped (a fact: their launch fails).
3. **`.maxntid` count:** only shapes with exactly `.maxntid`'s product of threads are kept. TVM's
   `__launch_bounds__(n)` gives `(n, 1, 1)` and IREE writes its workgroup size; every VINE launch
   with the attribute (4,602 kernels) has exactly that many threads. Other compilers are untested,
   and an nvcc kernel may launch fewer threads than its bound.
4. **race/hole:** one passing shape is the block.
5. **most stores:** of several, the host launches one storing the most. A block of threads that
   store nothing passes the check (`tid.x < 64` lets every block of 64 or more pass).
6. **`.maxntid` shape:** still tied, `.maxntid`'s own shape if it is among them. With no shape
   passing (at that count), or a kernel `sass-symbolic` does not support, `.maxntid`'s shape is the
   block. Every IREE kernel's `.maxntid` is its workgroup size (all 516), while the race/hole check's
   assumptions fail on IREE's padding copies (holes by design) and on rows of threads repeating
   another row's stores (2026-12-11, below). A store reading an unresolved input still leaves `?`.
7. Otherwise `?`, with the candidates' count and ranges (`--json` lists them).

## Grid (`infer.grid`)

1. An axis whose `ctaid` the stores never read is 1 (a race, as for the block).
2. **race/hole:** an interleaved-tile closure that fixes the axis (above) gives it.
3. **race, most stores (`check.period`, 2026-12-11):** if block P, the least power of two up to
   2048, stores exactly block 0's addresses (every thread of the predicted block) and blocks 0..P−1
   race nowhere, the grid is P. More blocks race (block P with block 0); of the grids that do not,
   the host launches the one storing the most. Stores reading the index only as `ctaid.x % P` or
   `(ctaid.x / a) % b` repeat with that period, as rule 1's unread axis repeats with period 1
   (IREE's `4*(ctaid.x % 512)` in Linear-nobias). A period that is not a power of two races before
   P and gives nothing. Thread 0 of block P is compared with thread 0 of block 0 first.
4. **no idle block:** otherwise, with the predicted block, the grid ends before the first block along
   the axis (others at 0) none of whose threads stores. Guards bound the index from above, so once a
   block is idle every later one is; the first is found by doubling then bisection, up to the
   hardware grid limit.
5. With an unguarded store no block is idle, and the axis is `?`. TVM omits the guard when the tiling
   is exact, and the outermost extent then appears nowhere in the kernel.

## VINE corpora (2026-12-10)

These corpora were scored with a local script that is not in the repository. Truth comes from
the `.host.c` launch literals, read as `check/vine.launch` on `feat/tensor-shapes` does but keeping
every fitting assignment. The predictor never reads the `.cu` or `.host.c`. Every `*.cubin` of a
directory is scored, both the artifact's own and its `.13-4` rebuild, so each model counts twice.

The scores:
- `exact`: the unique host launch.
- `consistent`: inside an ambiguous host set. For example, two thread sizes such as 8 and 16 fit
  either way.
- `unknown`: predicted `?`.

The "read" rows count axes the kernel reads; axes it never reads are always right as 1. The
baseline predicts block `(prod max_threads, 1, 1)` and an unknown grid.

| corpus | block read: exact / consistent / unknown / wrong | grid read: exact / consistent / unknown / wrong | whole launch right | wall time (24 workers) |
|---|---|---|---|---|
| `sm_90` | 656 / 0 / 0 / 0 | 30 / 0 / 166 / 0 | 490 of 656 | 4.7 s |
| `sm_90_opt` | 548 / 104 / 6 / 0 | 18 / 42 / 198 / 0 | 404 of 598 | 58 s |
| `sm_80`, `sm_75` | as `sm_90` | as `sm_90` | 490 of 656 | 6 s |
| `sm_75_opt` | as `sm_90_opt` | as `sm_90_opt` | 404 of 598 | 56 s |
| `sm_80_opt` | 547 / 16 / 3 / 0 | 18 / 4 / 170 / 0 | 384 of 552 | 5 s |

`sm_80_opt` has 104 kernels `sass-symbolic` does not support (local `CALL`s), against 58 elsewhere;
its slowest kernel takes 3 s, so resnet18's slow `conv2d_kernel` is presumably among them.

- The baseline gets no launch right, and 116 block sizes wrong on `sm_90_opt`.
- An earlier version of this branch fixed block sizes from tiling place values and grid sizes from
  guard polynomials, with a rule per corpus failure (copies, digits, guards). It scored 490 and 384
  whole launches; the race/hole check replaced it with fewer assumptions and more launches right.
- **Unknown blocks.** `sm_90_opt`'s 6 are ConvTranspose2d's, whose loop trip count depends on the
  thread.
- **Unknown grids.** Mostly unguarded stores (Grid, rule 4).
- **Time.** resnet18's `conv2d_kernel` takes 51 s, its races found only in runs of 450–1057 blocks;
  `conv2d1` 24 s. Vectorizing the evaluation with numpy gained nothing (55 s against 51 s) and was
  dropped.

### Full VINE evaluation, including IREE (2026-12-10)

Evaluated all 1,456 cubins in the ten artifact directories at source revision
`4b87bd5d3e2b1996d39eef3545c5ffa194c7fabf`: 4,674 kernel instances, including both original and
CUDA 13.4 TVM builds. Unlike the earlier table, these totals retain unsupported kernels.
TVM truth uses every fitting host assignment, including kernels without `__launch_bounds__`.
The 48 dynamic Cumsum launches (eight per TVM directory) have no complete literal launch truth;
they were evaluated but are excluded from accuracy denominators. All 516 IREE kernels have truth:
block sizes from `workgroup_size` in the ZIP's configured MLIR, grid sizes from the VM metadata's
`hal.command_buffer.dispatch` arguments, matched through `hal.executable.lookup.function`.
All 340 IREE VM metadata files embed the exact PTX shipped beside their cubins. Host artifacts
are used only for scoring; prediction reads only cubins.

The table counts **whole shapes**, including unused axes. Correct includes a complete shape
consistent with an ambiguous TVM host assignment. Wrong counts any incompatible known dimension,
even if another dimension is unknown. Unknown predictions remain in the scored denominator.

| corpus | kernels | scored | block correct | grid correct | whole launch correct | wrong block | unsupported |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sm_75` | 722 | 714 | 660 | 490 | 490 | 0 | 58 |
| `sm_80` | 722 | 714 | 660 | 490 | 490 | 0 | 58 |
| `sm_90` | 722 | 714 | 660 | 490 | 490 | 0 | 58 |
| `sm_75_opt` | 664 | 656 | 600 | 404 | 404 | 0 | 58 |
| `sm_80_opt` | 664 | 656 | 555 | 384 | 384 | 0 | 104 |
| `sm_90_opt` | 664 | 656 | 600 | 404 | 404 | 0 | 58 |
| `sm_75_iree` | 129 | 129 | 71 | 10 | 6 | 5 | 28 |
| `sm_80_iree` | 129 | 129 | 75 | 10 | 6 | 5 | 24 |
| `sm_89_iree` | 129 | 129 | 75 | 10 | 6 | 5 | 24 |
| `sm_121_iree` | 129 | 129 | 56 | 7 | 3 | 4 | 51 |
| **total** | **4,674** | **4,626** | **4,012** | **2,699** | **2,683** | **19** | **521** |

The unsupported column counts kernel instances whose symbolic execution fails. These remain in
the kernel totals and, where host truth is available, in the scored denominator.
For example, `sm_90_opt`'s 656 scored kernels comprise 600 correct blocks, 54 unsupported kernels,
and two with unresolved loop counts. Its eight unscored Cumsum kernels include four more
unsupported kernels, giving 58 unsupported overall. The columns therefore do not form a partition.

Whole-launch recovery is 58.0% of scored instances (57.4% of all instances): 2,625 uniquely exact,
58 consistent with ambiguous truth, 1,924 unknown, and 19 wrong. There are no wrong grid dimensions
and no evaluation crashes. Of complete block predictions, 4,012 are correct and 19 wrong (99.5%
precision); 595 scored block shapes remain unknown. Counting only axes the source reads avoids
credit for trivial axes: block dimensions are 3,888 exact, 224 consistent, 653 unknown, 19 wrong;
grid dimensions are 195 exact, 40 consistent, 1,705 unknown, none wrong. In particular, the high
whole-grid score includes many kernels that read no grid index; only 12.1% of read grid axes are
recovered.

IREE's 516 instances partition by outcome or the first applicable blocker into 21 correct complete
launches, 19 wrong blocks, 127 unsupported kernels, 84 with no passing block shape, eight with
unresolved store inputs or loop values, one with ambiguous block shapes, and 256 with a known
block but no inferred grid bound. IREE block recovery alone is 277/516 (53.7%); whole-launch
recovery is 21/516 (4.1%). The grid comparison also reflects different workloads: 2,706/4,110
scoreable TVM kernels (65.8%) never read a grid index, against 40/516 (7.8%) for IREE. Unread axes
are predicted as 1, giving TVM many complete launches without recovering an actual grid bound.
For example, IREE Abs launches two blocks of 32 threads, but its stores use
`32 * blockIdx.x + threadIdx.x` without a bound of 64. Those stores alone do not determine the
host's two blocks. The 84 no-passing-shape cases and 19 wrong blocks additionally expose the
contiguous-output and local-tiling assumptions; fixing instruction support alone cannot resolve
these cases or supply grid extents absent from the executable instructions.

The instruction-form gaps are SM121 `IADD.64` rejected by the integer family's width guard,
register-indexed `ULDC`, SM121 256-bit `LDG`/`STG` with two register operands, SM121 `RPCMOV.32`
without a semantics family, and SM75 `LDG.E.U.128` with an unsupported size selector.

480 of the unsupported instances stop at `CALL.REL.NOINC`. It already has lifted transfer
semantics, but `Kernel.cfg` accepts only `goto` and `return`, so every call stops symbolic execution.
The other 41 fail earlier: `Kernel.__init__`
lifts every instruction and rejects the whole kernel if any lacks semantics. Neither check is
restricted to instructions contributing to a store address or guard; a numerical helper can
therefore block launch inference even when its result affects only the stored value.

The IREE errors expose two limitations of the race/hole inference:

- **ReflectionPad2d: 16 instances.** Dispatches 0, 1, 3 and 4 on all four architectures launch
  `(64, 1, 1)` but predict `(1, 1, 1)`. Only threads 0 through 2 store, with a 1,296-byte output
  stride. These are intentionally sparse subview copies. The no-hole assumption rejects the
  host block and accepts one thread's isolated element; the most-stores preference then has no
  valid larger block to select.
- **Conv2d-dilated: three instances.** SM75, SM80 and SM89 launch `(32, 1, 1)` but predict
  `(16, 1, 1)`. The local block-span check rejects the host shape before the complete tiling is
  visible. Evaluating the actual 784-block host grid establishes that 32 threads write 100,352
  contiguous bytes without races, whereas 16 write 50,176 bytes over a 97,216-byte span, leaving
  holes. Thus the selected block fails the inference's own criterion over the complete grid.

The run used 24 nice-priority workers and took 118.6 s. Each job processes a cubin's kernels in
sequence, so this is not directly comparable to the earlier per-directory timings.
The slowest `conv2d_kernel` instances took 55–58 s and `conv2d1_kernel` 22–25 s, close to their
earlier 51/24 s measurements under the concurrent corpus workload. As new IREE host artifacts
arrived, 48 cubins changed; a frozen 80.9 MB snapshot and SHA-256 checks caught this, and those
48 were rerun in 4.7 s before scoring. The local evaluator, snapshot, manifest, per-kernel
`scored.jsonl`, and `summary-scored.json` are under `.cache/launch-eval-2026-12-10/`; scoring
tooling remains outside the tracked repository. No inference code was changed by this evaluation.

### After symbolic execution through calls (2026-12-11)

The same corpus, rescored after `sass.symbolic` began inlining calls (`docs/symbolic.md`,
Calls). Columns and rules are as in the table above.

| corpus | kernels | scored | block correct | grid correct | whole launch correct | wrong block | unsupported |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sm_75` | 722 | 714 | 714 | 532 | 532 | 0 | 0 |
| `sm_80` | 722 | 714 | 714 | 532 | 532 | 0 | 0 |
| `sm_90` | 722 | 714 | 714 | 532 | 532 | 0 | 0 |
| `sm_75_opt` | 664 | 656 | 654 | 440 | 440 | 0 | 0 |
| `sm_80_opt` | 664 | 656 | 653 | 440 | 440 | 0 | 0 |
| `sm_90_opt` | 664 | 656 | 654 | 440 | 440 | 0 | 0 |
| `sm_75_iree` | 129 | 129 | 91 | 10 | 6 | 5 | 7 |
| `sm_80_iree` | 129 | 129 | 95 | 10 | 6 | 5 | 1 |
| `sm_89_iree` | 129 | 129 | 95 | 10 | 6 | 5 | 1 |
| `sm_121_iree` | 129 | 129 | 75 | 7 | 3 | 4 | 32 |
| **total** | **4,674** | **4,626** | **4,459** | **2,953** | **2,937** | **19** | **41** |

Block recovery rose from 4,012 to 4,459 of the scored kernels (86.7% to 96.4%), and whole
launches from 2,683 to 2,937 (58.0% to 63.5%). 447 kernels moved from unknown to correct.
None moved the other way, the 19 wrong blocks are the same ones, and nothing crashed. All 480
call failures are gone, the 48 `sm_80_opt` loop exits through a call included, so `sm_80_opt`
now matches the other TVM directories. The 41 kernels still unsupported are the
instruction-form gaps (`IADD.64` 21, 256-bit `LDG`/`STG` 8, register-indexed `ULDC` 8, `RPCMOV.32`
3, `LDG.E.U.128` 1). IREE block recovery is 356/516 (69.0%). Of the nine scored call kernels
that still lack a block, most now stop at the race/hole check, as the other IREE kernels do.

The run took 134.5 s with 24 workers, against 118.6 s. Kernels analyzed before take the same
time (1,027 against 1,023 kernel-seconds). The additional 416 kernel-seconds belong to the newly
analyzed kernels. The wall time follows the slowest: `sm_80_opt` resnet18's two `conv2d_kernel`s
used to stop at a call after 0.3 s and now take 61 s, like the other directories' copies.

### Remaining block failures and `.maxntid` (2026-12-11)

After call support, 167 scored blocks were not right, all but 7 (ConvTranspose2d's thread-dependent
trip count, one LayerNorm build) in IREE: 86 with no passing shape, 41 unsupported, 19 wrong, 15
with a store reading an unresolved input, 6 tied. Replaying each over its host launch (every block
and thread) showed why the race/hole check rejects the host's block:
- **Holes by design.** IREE's padding models and the convolutions' input copies split a padded
  buffer across dispatches, each `slow_memcpy` writing a strided sub-rectangle (ZeroPad2d: 48 runs
  over 4,464 bytes). TVM's `pad_kernel`, `replicate_pad_kernel` and `mirror_pad_kernel` each write
  their whole output in one run, so pass.
- **Repeated rows.** The 16×4 and 32×2 `slow_memcpy` launches read only `tid.x` (their PTX too): the
  rows along `tid.y` store the same addresses. AdaptiveAvgPool2d's reduction has 64 threads store one
  address.
- **Interleaved blocks.** Conv2d-depthwise's convolution (and Conv2d-dilated's, above) is contiguous
  over the host grid, but block 2, not block 1, starts 4 bytes after block 0, so `closed` (judged
  from block 1) fails. Only the whole grid (2,048 blocks) closes the holes. Conv2d-dilated splits
  `ctaid.x` into digits (divisions by 7 and 49): blocks step by 16 bytes, then jump at block 28.
  Since `.maxntid` (below) both blocks are right, so this costs only Conv2d-depthwise's grid (4
  launches). Adding blocks one at a time until the holes close recovers it, but scanning every
  candidate shape to 2,048 blocks doubled the corpus time (257 s) and exhausted the store budget
  before TVM's 8×16 convolution tiles were reached (42 wrong blocks); confining it to `.maxntid`'s
  count and stopping scans whose filled prefix stalls still cost 8–14% for 4 launches, so it was
  dropped. Its address, `4096*tid.x + 2^17*(ctaid.x % 2) + 4*(ctaid.x / 2)`, is a mixed-radix
  number: coefficients 4 · 1024 = 4096 · 32 = 2^17 give block 32 and grid 2 · 1024 directly, the
  principled fix if these grids matter.

`.maxntid` (`EIATTR_MAX_THREADS`) is the host's block in all 516 IREE kernels and has the host's
thread count in all 4,086 TVM kernels with it (`(n, 1, 1)` for TVM's two-dimensional blocks: 174).
Block rules 3 and 6 use it. Rescored on the same snapshot:

| | before | after |
|---|---:|---:|
| block correct | 4,459 | 4,611 |
| block wrong | 19 | 0 |
| block unknown | 148 | 15 |
| grid correct | 2,953 | 2,953 |
| whole launch correct | 2,937 | 2,953 |

No kernel's outcome got worse. IREE block recovery is 508/516 (was 356); its 8 unknown read a
loop value, a constant bank or an argument, as do the 7 TVM kernels. Of IREE's 152 new blocks, the
16 formerly wrong ReflectionPad2d ones give 16 whole launches (their stores read no `ctaid`); the
41 unsupported kernels get no grid, and the other 95 have unguarded stores (`no block up to
2147483647 is idle`). The run took 135.7 s with 24 workers
(133.5 s before; the slowest kernel is still resnet18's `conv2d_kernel`, 61–64 s). Results are in
`.cache/launch-eval-2026-12-11-maxntid/`.

### Periodic stores (2026-12-11)

Of the 1,617 kernels with a known block and an unguarded store, 1,546 read `ctaid.x` unbounded at
their highest coefficient (`128*ctaid.x + 4*tid.x`): nothing in the kernel ends the grid. 32, all
IREE, read it only as bounded digits (`ctaid.x % 512`, `((ctaid.x / 4) % 2)` with `ctaid.x % 8`),
and Grid rule 3 gives every one the host's grid: Linear-nobias 512, BatchNorm2d/3d 128, Conv2d-1x1
and PixelUnshuffle-r2 32, Permute-021, Transpose-1-2 and PixelShuffle-r2 8, Depthwise-Pointwise's
matmul 4. Grids and whole launches rose from 2,953 to 2,985 (IREE's whole launches from 37 to 69),
none wrong, no other size changed. The run took 136.6 s with 24 workers; `check.period` costs
5.5 kernel-seconds over the 1,617 kernels (at most 0.96 s), within the runs' noise. Results are in
`.cache/launch-eval-2026-12-11-period2/`.

## Not supported

- Kernels reading `ntid` or `nctaid` (grid-stride loops, `times3`, clustered kernels): their stores
  depend on the launch, so growing a block does not just add threads.
- Scalar arguments in a store's address or guard (`i < n`, Cumsum): the check needs concrete values.
- Kernels with no global store, and stores in loops whose count is not found.
- Kernels `sass-symbolic` does not support (local `CALL`s such as float division's slow path):
  `unsupported: …`, every size `?` except a block from the metadata (`EIATTR_REQNTID`, `.maxntid`).

## Handwritten nvcc kernels (2026-12-10)

CuLifter's 12 handwritten kernels (`third_party/culifter/test/cuda_handwritten/KC_*`, SM90 ELFs,
launches in each `host_cpu.cpp`) get no size, and none wrong. They are written for any launch: 8
store through indices or loop counts that read `blockDim`, `gridDim` or scalar sizes (`kc_axpy`'s
`blockIdx.x * blockDim.x + threadIdx.x < p.n`), 2 call float division's slow path, and
`kc_sgemm_naive`/`kc_sgemm_tiled` read the struct fields `K` and `M` in their stores. Running them found three bugs
in `sass-symbolic`, since fixed: struct arguments read as one integer (above), a crash reading a
floor of a product (`blockDim.x * gridDim.x`), and an unsupported kernel aborting the CLI.

Two of the race/hole check's assumptions fail on such kernels once scalars are supported:
- Every thread of `kc_nrm2_unrolled`'s block stores the same value to `p.partial[blockIdx.x]`, a
  benign race. The check would reject every block of more than one thread (the host launches 128).
- `kc_strsm_lower_8x8`'s threads past 8 exit, so every block of 8 to 1024 threads stores the same
  bytes and, with no `__launch_bounds__`, nothing picks the host's 8.

## Open

- Scalar arguments as symbols, giving grid formulas such as `ceil(n / 256)`.
- Grids from tensor extents fixed by other kernels (with `sass-shapes`): Conv3d's 64 blocks.
- nvcc kernels without `__launch_bounds__`, scored against CuLifter's handwritten `host_cpu.cpp`
  launches. VINE is all TVM.
