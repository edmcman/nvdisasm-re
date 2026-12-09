# Tensor shapes from symbolic addresses

`sass-shapes FILE [--kernel K] [--json]` (`src/sass/shapes/`) prints, for each kernel, an ML-style
type for each pointer argument. Dimension variables are shared across arguments, and dims sized by
scalar arguments or by the launch are allowed:

```
matmul(arg0: f32['c, 'a], arg1: f32['a, 'b], arg2: f32['c, 'b], arg3: i32 = 'c, arg4: i32 = 'b, arg5: i32 = 'a)  where 'a = arg5, 'b = arg4, 'c = arg3
conv3d_kernel(arg0: f32['a, 'b, 3, 3, 3], arg1: f32['a, 16, 16, 16], arg2: f32['b, 16, 16, 16])  where 'a = ceil((nctaid.x) / 4), 'b = 8
```

The analysis is per kernel. It reads the readable addresses, conditions, stored values and trip
counts of `sass-symbolic` (`docs/symbolic.md`). It is one pass over those polynomials and uses no
solver or sampling: index, then digits, then dimensions, then unification. The earlier attempts
(`research/shape-analysis`, `shape-vsa`, `shape-simplification`) stacked range and congruence
passes, z3 and sampled hypotheses; this shares nothing with them.

## Pipeline

1. **Indices** (`index.py`). An access's base is the 8-byte parameter `argK` with coefficient 1.
   The rest of the readable address is the byte offset. Accesses without a parameter base (shared,
   local) are counted as `unbased` and not typed. Solved trip counts are substituted.
2. **Digits** (`digits.py`). Each coordinate is written in a mixed radix, one digit per
   dimension, as `numpy.unravel_index` splits a flat index.
   - A digit (S, lo, hi) is ⌊S/lo⌋ mod (hi/lo), with place values lo and hi and dimension size
     hi/lo. For example `tid.x % 16` is (tid.x, 1, 16) and `tid.x / 256` is (tid.x, 256, None).
   - The index S being split is a coordinate (`tid.*`, `ctaid.*`, a loop counter `i.*`) or a
     positive combination of coordinates. Indices are made canonical by folding
     ⌊(a + ⌊b/D⌋)/E⌋ = ⌊(D·a + b)/(D·E)⌋, so the two spellings of resnet18's flattened
     `1024*ctaid.x + tid.x` meet.
   - Each index is split at every place value its digits and guards show, as long as the place
     values still divide one another; the pieces between them are the digits.
   - Each index is then Σ stride · digit + constant. Strides are polynomials of sizes (scalar
     arguments, `ntid`/`nctaid`, trip counts).
3. **Unrolled copies** (`layout.build`).
   - Unrolled copies of a loop count as one loop: same parent and the same known trip count.
     Loops whose counts are unknown are never merged.
   - The offsets of accesses that differ only in their offset form a lattice of unroll digits.
     Offsets may be symbolic: matmul's B copies sit at `0, N, 2N, 3N`, which is one digit of
     stride N.
   - Terms holding a trip count `n.*` are excluded from the lattice. They mark where an earlier
     loop left the counter, so they shift the coordinate like a padding offset.
   - Pairs of values combined by one operation (an `ffma`'s factors) re-express a coarser group's
     unroll digits in a finer group's. Conv3d's weights at `9 kz + 3 ky + kx` take the input
     window's three digits.
4. **Dimensions** (`layout.layout`).
   - Digits are sorted by stride: constants by value, then symbolic strides by degree. Multiples
     of one polynomial sort by their factor. Among symbolic strides of equal rank, one equal to
     the current dim's span comes first: transpose's `ntid.x`, the span of `tid.x`, comes before
     its row stride `arg3`.
   - Overlapping digits (a window's `2*x + kx`, or two digits with one stride) always share a dim.
   - Contiguous digits share a dim when every tensor using either uses both, with proportional
     strides, and no guard bounds the dim without the new digit.
   - A symbolic stride is contiguous only when it equals a digit's span; a whole `tid.*` spans
     `ntid.*`.
   - A pair of digits kept apart in any tensor stays apart everywhere (repeated to a fixpoint).
   - A dim's extent is the next stride over its own; else a guard on its coordinate (`x < arg3`,
     padding `1 <= d < 17` less its offset); else its digits' extents. A thread index's extent is
     `ntid`, which the launch bound only caps.
5. **Types** (`types.py`, `dtype.py`).
   - Dims with the same digit combination, at any constant offset, are one class. A class is
     split when its dims have different known extents (a slice's [65] input against its [64]
     output).
   - A class used by several arguments, or of non-constant extent, prints as a variable bound in
     `where`. A scalar argument that sizes a class is typed by it (`arg3: i32 = 'a`). Launch
     extents read `1024*nctaid.x` or `ceil((...) / 784)`.
   - Element types come from use:
     - float operations or `.f32`-typed definitions make a float;
     - integer operations, typed integer definitions or use in an address make an integer;
     - `cvt.<rnd>.<to>.<from>` types both sides;
     - a stored value takes its operation's type, or its source tensor's type.
   - Copies give no evidence and print `b32` (transpose).

## Dynamic sizes under nvcc -O3 (2026-12-08)

`tests/shapes/dynamic.cu` (vecadd, matmul, transpose, rowsum and scale3d, sizes as `int`
arguments) compiled by nvcc 13.0 for SM90 types exactly as written. Two compiler patterns needed
the rules above:
- **A loop with an argument bound becomes three loops.** In matmul, `for (k = 0; k < K; ++k)`
  becomes a 16-copy main loop, a 4-copy loop and a remainder loop of `K % 4` iterations; rowsum
  adds an 8-copy block. The later loops start at `16*n.main` and the like.
- **Path merges give the same access several starting offsets.** Examples are
  `[... + 64*n.0x1f0]` and `[... + 32]`.

Symbolic unroll strides, excluding trip-count starts and the span-first stride order together
merge all of K's digits into the one dim whose extent is the row stride `arg5`. Loops of unknown
count were wrongly unified as unrolled copies of one loop before (None equal to None). That made
A's main counter read as 4 per iteration instead of 16.

## Evaluation (`sass-compare-shapes`, 2026-12-08)

`sass-compare-shapes DIR` scores each pointer argument against TVM's packed-function signature in
the VINE artifacts' `.host.c`, after dropping size-1 dims. The launch (grid and block sizes from
the host's call) evaluates launch extents. The scores are:

| score | meaning |
|---|---|
| `exact` | the true dims |
| `variable` | the true dims, an unknown extent matching any run of them |
| `coarser` | each predicted dim a product of adjacent true dims, e.g. Conv3d weights' flat 27 when the window is unrolled without structure |
| `finer` | the reverse: a pooling input's rows split by the window |
| `numel` | the same element count |
| `wrong` | none of the above |

Intermediates absent from the signature are `no_oracle`. A run takes about 15 s. Launch sizes
come from `check/vine.launch` (`docs/symbolic.md`), read for 656 of 664 `sm_90` kernels; reading
more of them turned 46 `variable` dims into numbers (mostly `exact`; PixelShuffle's flat dims
`coarser`).

| corpus | exact | coarser | variable | finer | numel | wrong | no oracle | symbolic oracle | unsupported kernels | dtypes correct / unknown / wrong |
|---|---|---|---|---|---|---|---|---|---|---|
| `sm_90` | 503 | 281 | 46 | 4 | 2 | 32 | 690 | 46 | 58 | 641 / 227 / 0 |
| `sm_90_opt` | 376 | 258 | 42 | 18 | 16 | 146 | 552 | 46 | 58 | 465 / 391 / 0 |

No element type is ever wrong. On `sm_90`, the 17 distinct wrong arguments are:
- pooling and upsample inputs typed as finer views with variables (`['a, 2, 'b, 2]`), which the
  scorer cannot match against finer dims with unknowns;
- mirror, replicate and zero pad gathers, whose indices are clamped or reflected;
- GLU's `split_kernel`, `log_softmax_kernel_1` and `fused_strided_slice1_subtract`'s `lv`;
- resnet18's `mean_kernel` and the strided 1×1 convolutions' inputs.

`sm_90_opt` is the same models built with dlight's default schedules (`Matmul`, `GEMV`,
`Reduction`, `GeneralReduction`, then `Fallback`; `sm_90` uses `Fallback` alone, per VINE's
`generate_artifacts.py`). Its matmuls and convolutions are tiled: threads load tiles into shared
memory together, flattened over `tid.x`, and compute into per-thread register tiles. Their global indices contain magic-number divisions of
polynomials that themselves hold floors. For example
`(715827884*i + 715827883*tid.x + 357913940*(tid.x / 4)) / 2^30` is a division by 3 that
`normal` does not yet recognize. Those indices stay irregular, and their tensors print without
dims (`input0: []`).

## Flattened indices split by non-powers of two (2026-12-09)

TVM flattens a convolution's (channel, tap) pairs into one index and splits it with `/ K` and
`% K`. Conv1d-s1's input reads `f = 16*i + 4*(tid.x % 4) + c` over its 4 unrolled loads c and
splits it by 3: channel `f / 3` (dimension size 16) and tap `f % 3` (3).
- `digits.laned` treats loads that differ only by one c inside their divisions' dividends (c =
  0..n-1, the trailing constant moving by a·c) as one load over a lane coordinate `lane.<k>` < n,
  a narrow parameter so bounds see its range. At each value of the lane it is the original
  address, so no address changes.
- `digits.is_index(s, d)` accepts an index built from coordinates and bounded digits
  (`tid.x % 4`) where d does not divide the digit's coefficient. Where it does, as in Conv3d's
  ⌊(tid.x + 1024·(ctaid.x % 4)) / 256⌋, the division is already digits of tid.x and ctaid.x.
- A flattened index's dimension size comes from its terms' bounds (`layout.extent`).

`sm_90_opt` went from 146 to 124 wrong and 378 to 384 exact (Conv1d-s1, Conv-GELU-Conv,
ResNet-BasicBlock-Sub and resnet18 `conv2d2` inputs); `sm_90` 505 exact, 32 wrong, unchanged by
it. `fields.py` is now `digits.py`, named by what it computes: mixed-radix digits.

Linear-nobias's tiled `matmul_kernel` shows the remaining limits of tiled kernels: its global
copy addresses carry all three tensors' dims (input0's row stride 128 floats, 128 columns from
`16*i + 4*(tid.x % 4)` and two 64-bit loads, 4 rows from `(tid.x / 4) + 2*tid.y`), but
64-bit loads become 8-byte elements, the linking rule keeps digits apart because the copy code
uses `tid.x % 2` as a row digit of `lv` and a column digit of `input0`, and without the host the
block shape (`ntid.x`, `ntid.y`) is unknown.

## Bounded mechanism experiment (2026-12-09)

`research/shape_mechanisms.py` compares two research paths with the current pipeline. Neither is
enabled in `sass-shapes`. The reports in `research/shape-mechanisms/` retain source and input
hashes, launch candidates, refusals, controls and timings. These are concrete-launch experiments,
not corpus-wide coverage improvements or a general symbolic algorithm.

The first path reuses the existing addresses, conditions and mixed-radix digits, enumerates the
whole launch, and measures the coordinates actually accessed. Guards already participate in the
production pipeline; this experiment adds no guard support. It bypasses unroll inference and
dimension grouping to locate information lost after address analysis. Its inferred stride chain
remains a candidate view rather than evidence of the original source rank.

| padding input | current result | enumerated view | outcome |
|---|---|---|---|
| replication | `[1282]` | `[3,16,16]` | matches the source, 0.27 s |
| reflection | `[802]` | refused | index has non-digit terms |
| zero | incorrect | `[3,16,16]` | matches the source, 0.15 s |

Replication's output stays `[3,18,18]`; zero padding's stays `[3,20,20]`. Disabling only the
existing unroll lattice changes replication's input to `[802]`, still wrong. Removing the
conditions from the enumerator admits negative accesses and is refused. Every exact and readable
global access of all three kernels agrees with separate source indexing formulas over their
complete launches (1,024, 1,024 and 2,048 threads). Reflection remains a failed recovery despite
correct addresses. Zero padding was initially refused too; a concurrent change in `normal.division`
made its digits usable. The saved results apply to the final source hashes, including that change.
This does not establish that a new guard mechanism is needed or identify a sufficient symbolic fix.

The second path combines two additions: scalar value provenance through shared memory, and
contraction inference from the resulting input/output relationships. Each 32-bit word copied from
a global load keeps its source argument and offset. Shared stores from every thread become visible
at a full-block barrier; each shared load must have an unambiguous synchronized producer. The
loaded words are followed into zero-initialized `f32` FMA chains. Outputs with identical A input
sets define rows; those with identical B input sets define columns. Every row/column combination
must have the same bijective reduction pairing, and its physical storage must be dense and affine.

| optimized kernel | A view | B view | C view |
|---|---|---|---|
| Linear-nobias, matmul | `[4,128]` | `[128,128]` | `[4,128]` |
| Linear-Norm-GELU, matmul | `[2,128]` | `[128,256]` | `[2,256]` |
| MLP-Block, matmul | `[2,64]` | `[64,256]` | `[2,256]` |
| MLP-Block, matmul1 | `[2,256]` | `[256,64]` | `[2,64]` |

All twelve views match their signatures; the same-launch baseline has eight `wrong` and four
`finer` arguments. All twelve element types become `f32` through the FMA operands. Independent
matrix-index formulas check all 196,608 multiplication terms for 1,664 outputs. Another 445,952
address evaluations check the readable addresses against their exact bitvector expressions. This
checks indexing and provenance, not floating-point numerical equivalence or hardware execution.

Each kernel has two host-compatible thread geometries. The 8-by-16 geometry passes; 16-by-8 has
overlapping shared writers and is refused. Both candidates remain in the reports. This filters
candidates under the race-free full-block model; it does not repair the production launch reader.
Removing the producer/consumer barrier also causes refusal in every successful kernel. Without
shared provenance the existing direct-global-operand pairing finds zero pairs in these outputs.
These controls establish that forwarding is necessary for this prototype; the shape result also
depends on the new contraction inference and exhaustive traversal.

Shared analysis adds 0.86–2.02 s per successful kernel after symbolic address analysis, compared
with a few milliseconds for existing dimension inference. It supports one counted loop, direct
copies or zero fills, full-block barriers and dense `f32` contractions. The Linear-64-256 control
already types exactly and is refused because it has no counted loop. Larger domains, other
schedules, asynchronous copies, tensor-core operations and symbolic launch sizes are untested.

Reproduce with the local VINE artifact directory:

```sh
nice uv run python -m research.shape_mechanisms /path/to/vine/artifacts --heldout --output /tmp/padding.json
nice uv run python -m research.shape_mechanisms /path/to/vine/artifacts --mechanism shared --heldout --output /tmp/shared.json
nice uv run pytest tests/test_shape_mechanisms.py tests/test_shapes.py -q
```

The focused checks pass 33 tests in 1.86 s, including repeated-product, inconsistent-pairing,
missing-barrier, overlapping-writer and uninitialized-read rejection. The evidence supports further
work on shared provenance plus contraction inference. The padding result supports investigating
the existing branch and dimension aggregation before adding another symbolic mechanism.

## Full corpus experiment (2026-12-09)

`research/shape_mechanisms_corpus.py` applies both prototypes to all 1,386 kernels in `sm_90`
and `sm_90_opt`. The fixed scored set has 868 and 856 argument instances respectively, including
both compiler builds: **1,724 total**. All 1,724 baseline verdicts match separate runs of
`sass-compare-shapes --all`, argument by argument. The 116 unsupported kernels, 1,242 arguments
without an oracle and 92 with symbolic oracle sizes retain their original exclusions.

Predictions are selected without consulting the oracle. A prototype must succeed consistently
across compatible launch geometries. Shared inference may discard a geometry for overlapping
shared writers; other refusals do not establish which geometry is correct. Combined inference
uses an accepted shared prediction first, then accepted enumeration, then the baseline. A
separate launch-only control evaluates the original signature at a uniquely resolved launch.
The oracle is used afterward to score the resulting predictions. Existing exact predictions
are allowed to regress and remain in the totals.

| path | exact, ordinary | exact, optimized | exact, total | newly exact | lost exact | net exact | wrong, total |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 505 | 384 | 889 | — | — | — | 156 |
| launch-only control | 505 | 384 | 889 | 0 | 0 | 0 | 156 |
| shared provenance + contraction | 505 | 397 | 902 | 13 | 0 | +13 | 147 |
| enumeration | 487 | 350 | 837 | 16 | 68 | −52 | 164 |
| combined | 487 | 363 | 850 | 29 | 68 | −39 | 155 |

The shared path raises exact recovery from **51.57% to 52.32%, +0.75 percentage points**. Its
five accepted kernels are the four optimized matmuls above and Depthwise-Pointwise's
`conv2d1_kernel`. The latter's weights become exact, while its other two tensors become coarser
views. The shared path falls back in the other 1,265 supported kernels. Its gain is narrow and
comes from shape inference rather than the launch-only control.

Enumeration recovers some padding inputs but loses more original shapes than it recovers.
Examples include GroupNorm's `[32]` becoming `[8,4]` and Linear-64-256's transpose input
`[256,64]` becoming `[256,16,4]`. Refined execution coordinates are useful access views, but
retaining them as separate tensor dimensions loses the production grouping's information.
Its 68 lost exact results include 64 becoming finer and four becoming coarser. These are
regressions in source-shape recovery even when the access view remains meaningful.

The initial four-worker run took 205.2 s with a 10 s limit per method and launch. Fourteen
enumeration kernels and four shared kernels hit that limit. All eighteen were rerun with three
workers and a 180 s limit; that took 336.8 s. **No timeouts or unexpected errors remain.** The
prototypes' original structural and finite-domain limits still apply: enumeration is loop-free,
the launch domain is at most 100,000 points, and shared inference has one counted loop of at
most 64 iterations with at most 100,000 thread/block/iteration positions. Unknown inputs or
memory-dependent addresses and conditions cause refusal rather than guessed zero values.

`research/shape-mechanisms/full-complete.json` retains every prediction, refusal and transition,
with source and cubin hashes; `baseline-full.json` retains the independent CLI results, and
`full-summary.json` gives the compact comparison. `full.json` is the initial limited run, linked
from the completed report's retry metadata. No production recovery path is enabled or changed.

```sh
nice uv run python -m research.shape_mechanisms_corpus /path/to/vine/artifacts --output /tmp/full.json
nice uv run python -m research.shape_mechanisms_corpus /path/to/vine/artifacts --resume /tmp/full.json --seconds 180 --workers 3 --output /tmp/full-complete.json
nice uv run pytest tests/test_shape_mechanisms.py tests/test_shapes.py -q
```

The final focused checks pass 37 tests in 1.91 s, including launch consensus, fallback selection,
memory-dependent input rejection and explicit accounting for both newly exact and lost exact
results. The full-set measurement supports the shared path's small gain; blanket enumeration
reduces exact recovery and the combined policy also regresses.

## Tests

`tests/test_shapes.py` covers:
- the signatures of the five dynamic kernels, Linear-64-256's `matmul_kernel` and
  `transpose_kernel` (`tests/shapes/`, from the VINE corpus) and Conv3d (`tests/symbolic/`);
- Conv3d's launch extent;
- digit place values and folding, digit refinement, lattices (constant, symbolic and refused) and the
  symbolic stride order.

`tests/shapes/dynamic.cubin` is committed because CI has no nvcc. It was built with
`nvcc -arch=sm_90 -cubin -O3`, as noted in the source's header.
