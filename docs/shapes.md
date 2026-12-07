# Tensor shape inference

The implementation is in [`research/tensor_shapes/`](../research/tensor_shapes/README.md).
It infers kernel argument element types and conditional tensor dimensions from
SASS. The [HTML report](shapes.html) contains the results, constraint rules,
examples, and a worked proof for DOT's groups of four reads. The
[manifest](../research/tensor_shapes/common_results/manifest.json) records the
input contexts, cubin hashes, source hashes, tests, and per-entry results.

## Method

The analyzer builds def/use relationships and SSA, giving each definition its
own identity even when registers are reused. Structural type unification connects
loads and stores to their consumers. For example, a value loaded through `p` and
consumed by `FADD.F32` constrains `p` to point to `f32` elements.

A common equality/inequality analysis then propagates address and index facts:

- Parallel assignment substitutes all incoming SSA definitions together.
- Branch comparisons restrict each successor. Contradictory paths are unreachable.
- Merging paths keeps common equalities and bounds that cover every predecessor.
- A finite polynomial basis retains products such as `M*i`, where `M` is unchanged
  during the loop but need not be a literal constant.
- Each natural loop has an auxiliary counter, initialized to zero on entry and
  incremented on a backedge. Ordinary equality propagation derives relationships
  such as `index = start + 4*stride*iterations`.
- Integer range and congruence information strengthens bounds. Masks retain
  quotient/remainder relationships, for example `x = 4*(x >> 2) + (x & 3)` for a
  nonnegative integer view.
- Values selected by the same condition are analyzed together, preserving shared
  relationships. A one-bit true is `1`; zero extension keeps `1`, while sign
  extension gives signed `-1`.
- Widening weakens growing loop bounds to force termination. A final fixed-point
  check verifies that the result covers every successor transfer.

The basis includes expressions from addresses and comparisons, their SSA
preimages, and products with invariant parameters. Degree and feature limits
bound the analysis. Linear algebra derives equalities; Z3 bounds the polynomial
feature columns. Numerical constraints use fresh solver contexts and local
auxiliary names so earlier queries cannot perturb later proofs under a time limit.

Unknown operations and missing or ambiguous bounds remain unresolved. The analyzer
does not recognize kernel names, countdown loops, tile sizes, or unroll recipes.
Testing proposes arithmetic relationships and separately reported shape
hypotheses; sampled evidence never establishes a verified coordinate bound.

On 2026-12-07, range evaluation gained access to the SSA definitions behind
compact `pure` expressions. These references name deterministic calculations
from kernel inputs, including thread coordinates; they do not imply a constant
value or a value shared by threads. Following their definitions lets existing
intervals, congruences, and known bits establish bounds that were previously
hidden from VSA. Only inputs used by the expression are queried for contextual
bounds. Guard-dependent evaluations remain local, and cyclic definitions retain
conservative ranges.

The existing scalar block worklist computes these ranges and verifies its fixed
point. Bounds and simplifications for word expressions are derived once per
block from that result. Instruction-local guards refine the scalar context at
the affected access. This uses the existing range pass rather than adding a
second scheduler or a cache of expression results for historical input contexts.
The worklist entry state shares the arithmetic pass's cubin thread-count limit.
Only the metadata tuple's product bounds each coordinate; its components are
not treated as exact launch dimensions. This lets a signed `tid <= 63` guard
combine with the nonnegative thread range.

Contextual normalization folds values with a singleton range and replaces
disjoint OR/XOR fields with modular addition. Relations enter the existing
arithmetic basis only when all their features are already represented. Thus an
upper offset word can disappear under a thread bound without assuming that the
pointer's upper word is zero. Fixed-point verification and the exact bitvector
fallback remain enabled.

Before invoking linear optimization, the bounds backend tries interval endpoints
and previously found satisfying assignments. A candidate upper bound is exact
when an assignment satisfies every inequality and attains that bound. Those
checks use rational arithmetic; coupled objectives without such a certificate
still use Z3 with push/pop. Register merges are sorted to make SSA identities
independent of Python's hash seed.

Regression comparisons keep all recorded dimension and proof fields strict,
while treating the convergence iteration count separately. Following an SSA
definition can expose a constant such as `64` where a word previously had the
full 32-bit range. NRM2's final/partial counts then change from 124/37 to 143/43
without changing the recovered dimensions, proof checks, or fixed-point
verification. Disabling both new range paths restores the recorded counts.

The subsequent testing-assisted simplifier evaluates original integer SSA
expressions with seed zero, using 256 discovery inputs and 256 separate
validation inputs. Boundary inputs include powers of two, sign boundaries,
interval endpoints, and values near divisor multiples. Shared definitions use
shared concrete values. Loads and unsupported operations remain unknown.
Arithmetic candidates include constant unsigned division and affine bit
packing. A reciprocal-division certificate uses exact integer inequalities;
other candidates use the existing bounded exact checker. Solver counterexamples
reject rewrites and enter subsequent concrete batches.

Verified rewrites update a working SSA representation and invalidate transitive
users through def/use links. Original definitions and origins remain available.
Discovery finishes before arithmetic features are built. More aggressive
bit-slice normalization is confined to candidate checking: applying it to the
integer representation changed the widths of signed/unsigned views and broke
DOT's numerical relation and triangular-solve verification. Keeping the integer
views intact restores both checks. The numerical adapter also honors explicit
unsigned word interpretations. Immutable expressions cache their unchanged
structural representations to avoid repeated recursive formatting during sorting.
Unsigned division and remainder have explicit operations, so the shared scalar
worklist propagates their ranges, and normalization retains `n % d` instead of
repeatedly analyzing `n - d*(n / d)`. Quotient/remainder equalities are introduced
only when their arithmetic features are already present and the numerator's
integer bounds justify the interpretation. A control that added an additional
numerator view enlarged Conv3d's basis by 126 features and 572 templates; that
version was rejected.

Verified reports keep their existing tensor/proof fields. Additive `discovery`
statistics record candidates, validation outcomes, evaluation time, and
normalized expression counts. A separate `hypotheses` collection contains
sampled decompositions with observed checks, seed, sample counts, assumptions,
and exact-validation results. These do not contribute to verified completeness.
Phi values sampled within scalar ranges are not claimed to be reachable states.
Discovery and sampled recovery are enabled by default and can be disabled
through `DiscoverySettings(enabled=False)`.

## Recovering dimensions

Subtract the pointer base and divide byte offsets by the access width to obtain
element indices. For example:

```text
address = base + 4*(i + M*j)
0 <= i < M and 0 <= j < N
=> a sufficient access shape is A[M,N]
```

Dimensions follow physical element-stride order. Candidate extents come from
comparisons, constant coordinate ranges, and architecture-dependent launch
conventions. Inclusive comparisons are normalized: `j <= 7` supplies extent `8`. Structural strides guide
the decomposition; whole-index bounds are also checked. Smaller comparable bounds
are preferred. When minimal bounds are incomparable, a comparison enforced by the
kernel is preferred to a launch-size expression.

Launch assumptions use the recorded block/grid layouts in `sass.launch` for the
binary's architecture: each present thread or block coordinate is nonnegative and
less than its positive launch extent. Missing or unknown architectures supply no
launch assumptions. This includes SM75/SM80 and the relocated SM100-family layouts;
layout support alone does not establish measured shape recovery on those targets.
The recorded handwritten shape corpus remains SM90.

Every coordinate of every access must be nonnegative and below its extent, and
the remaining quotient must be zero, before an argument is marked complete.
Whole-kernel completeness also requires every reachable global-memory access to
have an identified buffer. Unresolved instructions and their reasons remain
visible even when the recovered buffers all have complete bounds. Older results
use their raw shape evidence when available; missing access-coverage evidence
means unknown completeness.

After ordinary decomposition, an unresolved affine outer index may be bounded
by a sum of launch extents. This retains already recovered inner dimensions.
For example, after stripping an inner extent of four from Conv3d's output,
the remaining indices are `thread_x + 8*block_x + 4096*thread_y + k`, with
`k` in `{0,1024,2048,3072}`. Launch inequalities provide the sufficient outer
extent `blockDim.x + 8*gridDim.x + 4096*blockDim.y - 1032`. The bound does not
assume an exact block shape and does not establish the allocation's capacity.

On 2026-12-04, address reconstruction was extended to separately loaded words of
declared 64-bit arguments, carries, borrows, and joins. Cubin parameter offsets
and sizes connect the words without assuming that a 64-bit argument is a pointer.
Packed joins retain matching word projections through loop updates. Type
constraints identify a buffer, and the shared analysis retains its byte-offset
expression through same-buffer arithmetic and joins. Different roots, ambiguous
arithmetic, and cycles without an argument seed remain unresolved. These facts
establish buffer identity, not bounds or absence of address wrapping.

Named floating-point rounding operations retain their format signatures during
type inference. Ceil, Floor, and Round store floating-point values; conversions
to integers use their declared integer result types. The opcode semantics and
lowering are unchanged.

Storage typing distinguishes an element from a wide memory transfer. Scalar and
vector transfers can share `f32` storage, with every vector lane included in
access bounds. Genuine wide scalars retain their format; incompatible scalar
views do not establish an element type.

Dimension decomposition preserves a whole index whose existing bounds already
fit the candidate extent. This retains correlations such as the bounded
remainder `x - 32 * (x >> 5)` without adding exact queries. It is a fallback
after the existing attempts, so complete structured results are retained.

The comparison labels recovered dimensions and counts as **access bounds**, and
reference shapes and counts as the **allocation**. GLU's first split accesses
320 elements of a 640-element reference allocation. Both numbers are retained:
the smaller bound does not establish the full allocation size or prove partial
coverage. Numeric comparison categories remain unchanged.

## Reciprocal arithmetic and DOT

DOT's compiler-generated division uses floating-point conversion, an approximate
reciprocal, integer refinement, and quotient corrections. Treating the reciprocal
as entirely unknown loses the bound needed to justify groups of four reads.
`numeric_relations.py` carries numerical constraints through the individual
operations instead of inserting a division summary for this kernel.

Conversion metadata preserves the rounding mode alongside expanded bitvector
expressions. The model handles positive-normal float encoding adjustments and
conversion back to an integer. It assumes the documented one-ulp reciprocal
accuracy applies to the SM90 SASS primitive; an ulp is the spacing between
neighboring floating-point values. NVIDIA's
[reciprocal specification](https://docs.nvidia.com/cuda/parallel-thread-execution/#floating-point-instructions-rcp)
and the repository's SM89 survey in `hardware-facts.md` support the accuracy bound.
Applying it to SM90 remains an explicit architecture assumption, not new hardware
verification or an exact reconstruction of reciprocal bits.

For positive stride `s`, initial index `g`, and extent `N`, the corrected quotient
satisfies `q*s <= N-g-1 < (q+1)*s`. Let `r=(q+1)%4`, `h=(q+1)//4`, and let `c`
count completed four-read iterations after the initial scalar reads:

```text
q+1 = r+4*h
index = g+s*r+4*s*c
index < N <= g+s*(q+1)
=> s*(c-h) < 0
=> c <= h-1
=> index+3*s <= g+s*q <= N-1
```

The positive-factor cancellation uses the linear polynomial-feature solver;
integer rounding supplies `c <= h-1`. This bounds the fourth read and therefore
all preceding reads. The loop condition alone would bound only the first read.

Possible zero divisors, unsupported rounding modes, exceptional floating-point
ranges, and solver timeouts supply no numerical fact. Real relaxations of floor
and modular operations can lose precision. Boundary tests ensure that short valid
inputs are admitted, including when intermediate word arithmetic wraps.

## Validation and limits

The 2026-12-07 SSA/VSA change passed 167 research tests in 296.9 seconds and
24 evaluation tests. All 12 handwritten reports retain their dimensions and
proof fields; convergence counts are compared separately as described above.
Randomized boundary checks compare range containment and rewrite equivalence
against an independent concrete evaluator. Small-width bit operations and
disjoint packing also have exhaustive checks. Linear-bound fast paths are
compared with 200 independent Z3 optimization queries, including coupled
rational bounds; a retained regression covers unsigned constants with bit 31 set.

Ten challenge binaries were compared with frozen `df5388f` sources using no input
contexts, `PYTHONHASHSEED=0`, two workers, and a 600-second per-kernel limit.
Both versions completed all ten. No input type or previously complete buffer
proof was lost. LayerNorm gains complete conditional `[32,32]` access bounds for
`cb210` and `cb218`, raising complete buffers from 6 to 8. These are access
bounds, not inferred source ranks or independently established allocation shapes.
Softplus retains both `[64]` buffers while its exact queries fall from four to
zero. Conv3d still recovers no complete buffer shape.

| Challenge | HEAD seconds | SSA/VSA seconds | Complete buffers, HEAD → SSA/VSA |
|---|---:|---:|---:|
| Conv3d | 416.0 | 177.8 | 0/3 → 0/3 |
| ConvTranspose2d | 333.3 | 166.0 | 0/3 → 0/3 |
| ResNet18 conv2d5 | 199.5 | 66.8 | 0/3 → 0/3 |
| Matmul | 3.5 | 2.4 | 0/3 → 0/3 |
| Cumsum | 146.1 | 33.4 | 0/2 → 0/2 |
| LayerNorm | 13.8 | 3.5 | 0/4 → 2/4 |
| Clamp | 1.1 | 0.7 | 2/2 → 2/2 |
| Softplus | 2.6 | 1.7 | 2/2 → 2/2 |
| Concatenate | 2.9 | 1.8 | 1/1 → 1/1 |
| DOT | 277.3 | 100.0 | 1/3 → 1/3 |

These wall times are observations from the paired run, not new timing baselines.
A separate instrumented Conv3d control records 120,058 optimizer checks versus
30,837 in the final candidate, a 74.3% reduction. Its feature/template counts
remain 846/3,964. Profiles identify optimization, expression ordering, and repeated
range evaluation as distinct costs. The exact fallback and its budgets remain
enabled. Frozen sources, binary hashes, raw results, controls, profiles, and
`validation.json` are retained locally under `.cache/shape-vsa/` in the
`research/shape-vsa` worktree; the published HTML and historical manifests were
not regenerated.

### Testing-assisted follow-up (2026-12-07)

The follow-up passed 187 research tests, including every handwritten corpus
check, with no skips, and 24 evaluation tests. The ten challenges were rerun
against the preceding frozen, uncommitted SSA/VSA implementation, using the same
binaries, no supplied input contexts, seed zero, two workers, and 600-second
per-kernel limits. All ten complete without errors or timeouts. Input type
reports are unchanged; no previously complete buffer or positive coordinate
proof is lost. Verified complete buffers increase from 8 to 12.

| Challenge | Before seconds | Follow-up seconds | Complete buffers |
|---|---:|---:|---:|
| Conv3d | 213.7 | 104.1 | 0/3 → 1/3 |
| ConvTranspose2d | 197.4 | 189.1 | 0/3 → 1/3 |
| ResNet18 conv2d5 | 86.0 | 59.2 | 0/3 → 1/3 |
| Matmul | 3.3 | 3.1 | 0/3 → 1/3 |
| Cumsum | 41.9 | 29.4 | 0/2 → 0/2 |
| LayerNorm | 4.4 | 10.4 | 2/4 → 2/4 |
| Clamp | 1.5 | 0.7 | 2/2 → 2/2 |
| Softplus | 7.2 | 1.9 | 2/2 → 2/2 |
| Concatenate | 2.3 | 1.9 | 1/1 → 1/1 |
| DOT | 112.5 | 96.6 | 1/3 → 1/3 |

These are paired-run observations, not replacement timing baselines. Aggregate
worker time falls from 670.3 to 496.4 seconds. LayerNorm's apparent increase
includes lifting variation, but its analysis also has a real cost: controlled
phase measurements show about 2.5 seconds in sampled recovery of unresolved
buffers, without an accepted hypothesis. Sampling is enabled by default by
design and can be disabled. Softplus retains both `[64]` buffers with zero exact
queries.

Conv3d has 27 verified arithmetic rewrites, including its divisions by 3, 9,
and 27. Unique nodes in its normalized address expressions decrease from 338
to 156; ConvTranspose2d decreases from 333 to 186. These counts use the same
integer normalization before and after rewriting. Conv3d's complete output
access bound is `[4, blockDim.x + 4096*blockDim.y + 8*gridDim.x - 1032]`,
in physical element-stride order. Both input buffers remain unresolved.
An intermediate `[4,27]` decomposition of `cb160` is not retained in the
validated version. None of the ten final results needs a sampled shape
hypothesis; the separate sampled path is exercised by a retained regression.

Frozen sources, raw results, failed intermediate runs, controls, and profiles
are under `.cache/shape-vsa/`. `validation-reviewed.json` checks all preserved
proofs and records four gains. After the full run, a report-only correction made
the node-count baseline use the integer normalizer; 29 focused checks passed,
and AST comparison confirms the analysis is unchanged. Corrected node counts
are in `normalization-metrics.json`. Historical manifests and HTML remain intact.

The 2026-12-04 buffer-identity and completeness change passed 158 research tests
in 485.6 seconds and 24 evaluation tests. All 12 strict handwritten reports preserve their
dimensions and proof checks. Only STRSM's convergence counter changes, from
224 to 248; a same-input control confirms all other shape fields are identical.
The existing solver and template budgets are unchanged. All 3,614 recorded
kernels passed a type-only preflight without new failures, and 78 target cases
checked buffer identity, floating rounding types, and GLU's two size measures.

The full refresh completed all 3,626 analyses in 62.7 minutes and regenerated
5,330 comparison rows. Accounting for unresolved accesses corrects 358 formerly
complete runs, including 292 green runs. Against that corrected baseline,
complete runs rise from 2,368 to 2,668 with no losses; unresolved accesses fall
from 4,571 to 910. Exact size matches rise from 942 to 1,006, and all 42 incorrect
type scores become correct. No previously exact size match or correct type score
is lost. There remain 41 unsupported analyses and two timeouts, one newly added.
The [refresh evidence](../research/tensor_shapes/evaluation/refreshed-results/refresh-summary.json)
separates coverage corrections, inference gains, accuracy changes, and timings.
Paired bounds analysis costs 11.3% more; the recorded constraint controls and
profiles investigate this as a performance issue rather than a new baseline.

The [VINE comparison](shape-inference-comparison.html) evaluates this analyzer and
VINE's `find-tensors` on shared binaries, including VINE's expanded TVM and IREE
corpora. The [evaluation harness](../research/tensor_shapes/evaluation/README.md)
records exact counts, conditional bounds, unresolved results, and runtime separately.

On 2026-12-03, the launch-layout generalization passed **93 research tests** and
14 evaluation harness tests. All 12 recorded handwritten SM90 shape reports and
all six selected SM90 TVM reports remained exactly unchanged. The separate
[launch comparison](../research/tensor_shapes/evaluation/launch-comparison/README.md)
records improved conditional bounds on selected SM75/SM80 TVM entries; it does
not establish complete shape coverage on those architectures.

The 2026-12-03 convolution follow-up recovers conditional weight bounds of
`27 * gridDim.x` for TVM's Conv2d-3x3 on SM75, SM80, and SM90. Model totals rise
from 3/8 to 4/8 complete buffer bounds. All 27 input-column checks now pass:
dimension decomposition carries positive remainder overflow into the quotient,
and integer disequalities remove excluded interval endpoints. Launch coordinates
also supply stride candidates without replacing already recovered spatial
coordinates. Input outer dimensions remain incomplete because compiled
funnel-shift row predicates are not connected to their address expressions;
output bounds also lack a bound tying thread indices to the literal stride 1024.
The concrete output-channel count 64 is not inferred from the binary.
The [comparison artifact](shape-inference-comparison.html) keeps this follow-up
separate from the frozen baseline and launch-layout measurements.

Further diagnosis on 2026-12-03 separates the four unresolved Conv2d buffer
entries into three causes. The input's row predicate uses the low word of
`((concat(threadIdx.x, 0) >>s 5) >>u 32)`, while address decomposition uses
`threadIdx.x >>u 5`. A bitvector proof establishes equality for nonnegative
thread indices, but not unrestricted inputs. An isolated diagnostic linking
those expressions recovers input dimensions `[32, 32, 3]`, innermost first.
The unconditional convolution output uses `1024 * blockIdx.x + threadIdx.x`;
supplying the diagnostic assumption `blockDim.x = 1024` recovers
`[32, 32, gridDim.x]`. Both bias-add buffers use that same flattened index,
but dimension selection chooses the block-size symbol before its literal
stride: even supplying the block size does not resolve them until candidate
extents are reduced through the known equalities. That second diagnostic
recovers `[1024, gridDim.x]` for both. These probes establish analyzer gaps,
not new binary-only recovery results; recorded measurements are unchanged.

The same day's metadata check found `EIATTR_MAX_THREADS` (attribute `0x05`)
with payload `(1024, 1, 1)` in both the original SM75 convolution and bias-add
cubins' kernel records. The accompanying disassembly names the attribute, and
the raw cubin payload confirms its values. The tuple's product limits the total
threads per block, rather than each axis independently; the needed consequence
is `threadIdx.x < 1024`. See NVIDIA's
[maximum-thread directive](https://docs.nvidia.com/cuda/parallel-thread-execution/#performance-tuning-directives-maxntid).
The reader now preserves this metadata and the analyzer bounds each present
block dimension by that total, without assuming an exact block size. Candidate
extents are also reduced through proved equalities before stride matching.
The convolution output and both bias-add buffers now recover complete
conditional bounds of `1024 * gridDim.x`, raising the selected model totals
from 4/8 to 7/8 on SM75/SM80/SM90. Missing metadata supplies no bound. The
separate launch-limit measurements retain the earlier comparisons unchanged.

The final 2026-12-03 row-equality follow-up connects the low-word extraction
above to the logical row shift only when the source is proved nonnegative with
its sign bit clear. The relation is a conditional constraint, not an
unconditional rewrite of machine arithmetic. Independent bitvector checks
cover arbitrary low words and demonstrate counterexamples for negative sources.
Dimension selection also requires every access remainder to fit a candidate
extent. This rejects an undersized row extent 31 and avoids choosing a loose
whole-index bound 1024 over the valid row extent 32. The convolution input now
recovers `[32, 32, 3]`, innermost first, exactly 3,072 elements. The selected
Conv2d model has 8/8 complete conditional buffers on SM75/SM80/SM90. Earlier
measurements remain frozen in their own directories; the new evidence is in
`research/tensor_shapes/evaluation/row-comparison/`. Original rank, allocation
capacity, and the concrete output-channel count are not established.

The same day's Sum-dim1 follow-up reuses the semantics builder's concatenation
slice calculation (`bitvec.concat_slice`) in the SSA builder and polynomial
normalizer. The missed slice appears after expanding a left shift and projecting
the low word through a register phi. This now preserves the address's connection
to the `threadIdx.x < 2` guard. Dimension selection considers valid strides even
when a loose whole-index bound exists, so stride 32 wins over bound 1024.
Sum-dim1's input recovers `[32, 2]`, innermost first, exactly 64 f32 elements;
its output has 2. All selected model/architecture rows now have complete
conditional buffers. Only Sum-dim1 changed in the 18-entry comparison, saved in
`research/tensor_shapes/evaluation/sum-comparison/`; earlier results stay frozen.

After the 2026-11-06 cleanup, all **91 current-analyzer tests pass**, without
failures, errors, or skips. The separate corpus pass retains **28 of 28 complete
conditional tensor argument shapes across all 12 entries**, with every coordinate
bound and fixed point verified. Recorded source hashes match the cleaned files.

The recorded corpus comprises 12 SM90 entries and 28 tensor arguments. It includes
DOT's `x[N]`, `y[N]`, `partial[grid.x]` and triangular solve's `L[8,8]`, `X[8,8]`.
The manifest and HTML report give the current measured pass counts and results.
The suite tests the active analyzer, including concrete SASS address and scalar
range checks, reciprocal boundaries, joins, symbolic strides, local calls,
shared-memory types, and all four formerly unresolved arguments.

All dimensions remain conditional on the integer interpretation of machine
arithmetic and the explicit input contexts. Overflow, signed extensions, and
address wrapping still require a complete connection to the bitvector semantics.
Recovered access dimensions do not establish original source rank or allocation
capacity. Both `integer_interpretation_proven` and `source_tensor_rank_inferred`
remain false.

The extra loop and word relationships increase inequality-projection costs even
for previously resolved kernels. The prior full run took roughly 15 minutes:
DOT partial about 206 seconds, naive GEMM 138, GEMV 88, tiled GEMM 37, and triangular
solve 20. Profiling located the cost in projection and loop joins. This is a
precision/runtime tradeoff rather than a performance improvement.

## Reproduction

Follow the [runner instructions](../research/tensor_shapes/README.md). The runner
needs Python 3.13, lz4, and Z3 5.3.3; it needs neither a GPU nor the earlier analysis
toolkits. Tests and corpus runs use `nice`. Logs update during the test phase.
