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
solver or sampling: index, then fields, then dimensions, then unification. The earlier attempts
(`research/shape-analysis`, `shape-vsa`, `shape-simplification`) stacked range and congruence
passes, z3 and sampled hypotheses; this shares nothing with them.

## Pipeline

1. **Indices** (`index.py`). An access's base is the 8-byte parameter `argK` with coefficient 1.
   The rest of the readable address is the byte offset. Accesses without a parameter base (shared,
   local) are counted as `unbased` and not typed. Solved trip counts are substituted.
2. **Fields and digits** (`fields.py`).
   - A field (S, lo, hi) is ⌊S/lo⌋ mod (hi/lo). For example `tid.x % 16` is (tid.x, 1, 16) and
     `tid.x / 256` is (tid.x, 256, None).
   - A source S is a coordinate (`tid.*`, `ctaid.*`, a loop counter `i.*`) or a positive
     combination of coordinates. Sources are made canonical by folding
     ⌊(a + ⌊b/D⌋)/E⌋ = ⌊(D·a + b)/(D·E)⌋, so the two spellings of resnet18's flattened
     `1024*ctaid.x + tid.x` meet.
   - Each source is cut at every cut its fields and guards show, as long as the cuts still divide
     one another. The pieces between cuts are mixed-radix digits: digits of one number in a base
     that may change from digit to digit.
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

## Tests

`tests/test_shapes.py` covers:
- the signatures of the five dynamic kernels, Linear-64-256's `matmul_kernel` and
  `transpose_kernel` (`tests/shapes/`, from the VINE corpus) and Conv3d (`tests/symbolic/`);
- Conv3d's launch extent;
- field cuts and folding, digit refinement, lattices (constant, symbolic and refused) and the
  symbolic stride order.

`tests/shapes/dynamic.cubin` is committed because CI has no nvcc. It was built with
`nvcc -arch=sm_90 -cubin -O3`, as noted in the source's header.
