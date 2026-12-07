# Tensor shapes

Infer conditional tensor argument dimensions from SASS using structural type
unification and a common SSA equality/inequality analysis. The recorded corpus
contains 12 SM90 entries and 28 tensor arguments. See the
[HTML report](../../docs/shapes.html) for results, constraint rules, and examples.

## Run

From the worktree root, with Python 3.13 and `uv`:

```sh
nice uv run --no-project research/tensor_shapes/experiment.py \
  /path/to/culifter/test/cuda_handwritten research/tensor_shapes/common_results
python research/tensor_shapes/render_common_report.py \
  research/tensor_shapes/common_results/manifest.json docs/shapes.html
```

The runner installs its declared dependencies, runs the current tests, analyzes
every SM90 entry, and writes results and source hashes. It needs neither LLVM,
Loopy, Claripy, Crab, IKOS, Ghidra, nor a GPU. Allow roughly 17 minutes on the
recorded machine. `common_results/tests.txt` updates during the test phase.

For tests alone, set `SHAPE_CORPUS` to that corpus directory and run:

```sh
SHAPE_CORPUS=/path/to/culifter/test/cuda_handwritten \
PYTHONPATH=src:research/tensor_shapes nice uv run --no-project \
  --python 3.13 --with lz4 --with z3-solver==5.3.3 \
  python -m unittest discover -s research/tensor_shapes
```

## Files

- `infer_types.py`, `type_system.py`, `call_graph.py`, `memory_types.py`: SSA,
  structural types, local calls, and shared-memory type constraints.
- `access_relations.py`: shared modular polynomial normalization.
- `common_constraints.py`, `constraint_domain.py`, `constraint_state.py`:
  assignments, guards, joins, loop iteration counts, and fixed-point verification.
- `linear_algebra.py`, `linear_bounds.py`, `polynomial_bounds.py`: solver support.
- `word_ranges.py`, `scalar_bounds.py`, `numeric_relations.py`: integer ranges,
  congruences, and numerical error constraints.
- `word_proofs.py`: bounded exact bitvector proofs for unresolved word relationships
  and coordinate bounds.
- `discovery.py`: concrete sampling, arithmetic candidates, exact rewrite
  validation, and separately reported sampled bounds.
- `common_shapes.py`: tensor dimensions from bounded element indices.
- `experiment.py`, `type_suite.py`: reproduction and corpus runners.
- `render_common_report.py`, `constraint_rules.html`: the HTML report and rules.
- `experiment_contexts.json`: explicit input ranges used by the corpus run.
- `test_*.py`, `common_results/`: current regression tests and recorded evidence.

Dimensions remain conditional on the integer interpretation of machine arithmetic
and the recorded input contexts. DOT also assumes the stated reciprocal accuracy.
Overflow, address wrapping, source rank, and allocation capacity are not certified.

## Shared word ranges and exact fallback

`word_ranges.py` owns the operation transfers for both context-free `Ranges` and
the branch/loop analysis in `ScalarBounds`. `WordRange` combines an unsigned
interval, a congruence (such as `value % 4 = 0`), and masks of bits known to be
zero or one. Joins,
restrictions, widening, and fixed-point checks retain all three kinds of facts.
The existing `Ranges.word()` interface still returns an interval.

Input-only expressions can remain compact `pure` references in arithmetic rows.
Range evaluation follows these references back to their SSA definitions, retaining
their widths and input dependencies. The existing block worklist computes and
verifies scalar ranges. Word bounds and simplifications are derived once from
those block results, with instruction-local guards applied at their accesses.
The entry state uses the same cubin thread-count limit as arithmetic analysis.
Guarded evaluations have separate memo tables, so a branch guard cannot narrow
an unrelated access. Cyclic or unsupported definitions remain conservative.
Known constants and disjoint OR/XOR fields simplify before arithmetic recovery;
rewrites cannot discover new conditional cases or enlarge the feature basis.

Linear bounds first try interval endpoints and a satisfying assignment. A bound
is returned without optimization only when an assignment satisfies every
inequality and attains a known upper bound. All arithmetic is rational; remaining
queries use the existing Z3 optimizer with push/pop. This preserves optimal
bounds rather than replacing optimization with sampled estimates.

`CommonShapes` first attempts ordinary arithmetic recovery. Only unresolved
buffers get exact relationship and bound queries, using the original word
expressions, applicable guards, and verified invariants. The query adapter keeps
word operations modular and widens finite arithmetic rows before comparing them;
it does not assume away overflow or unroll loops. Reference shapes are not inputs
to either analysis. Already complete arithmetic reports are retained.

Buffer identity is separate from offset bounds. Declared 64-bit argument slices
share an input, and exact carry/borrow rewrites and packed phi projections retain
full-width arithmetic through loops. Structural type constraints supply the
buffer root; common constraints and the bounded exact fallback analyze the
remaining byte offset. Joins must agree on their root, and cycles need an
argument seed. Numeric concatenations can be offsets without making every
64-bit argument a pointer. Named float-rounding operations retain their floating
format signatures; integer conversions retain integer result types.

Storage elements are distinct from memory-transfer widths. Mixed scalar and
vector accesses share their inferred lane type, and bounds analysis includes
every transferred lane. A genuine wide scalar retains its format; incompatible
scalar views leave the storage type unresolved.

Dimension decomposition retains a whole index when existing arithmetic facts
already prove it lies within the candidate extent. For example,
`x - 32 * (x >> 5)` can lie in `[0, 31]` even when its individual terms are
large. Splitting those terms must not discard their proved relationship. This
check adds no exact queries. It runs only after the existing arithmetic and
exact attempts remain incomplete, preserving their complete structured results.

The evaluation records shape residuals as `unresolved_accesses`, with instruction
origins and reasons. Whole-kernel completeness requires recovered buffers,
complete bounds, and no unresolved reachable global-memory accesses. Buffer-bound
counts and allocation-size/type accuracy remain independent. Legacy records use
raw evidence when available and otherwise have unknown access coverage.

`ProofLimits` defaults to 250 ms per solver check, 64 checks, five seconds of
solver time per kernel, and 256 nodes per translated expression slice. Pass
`proof_limits=ProofLimits(queries=0)` to `CommonShapes` to disable exact queries.
Unsupported expressions, counterexamples, unknown results, infeasible contexts,
and exhausted budgets cannot establish a proof. The evaluation worker adds
`word_proofs` counters and elapsed solver time to raw results.

## Testing-assisted simplification (2026-12-07)

Before constructing the arithmetic basis, discovery evaluates integer SSA
expressions on 256 discovery inputs and 256 separate validation inputs, with
seed zero. Discovery inputs include interval endpoints, sign boundaries, powers
of two, and nearby divisor multiples. Shared subexpressions share their concrete
values. Loads and unsupported operations are not assigned invented values.
Candidates include constant division, constants, and affine bit packing.
Range-based rewrites use the same simplifier as scalar propagation.

Reciprocal division candidates have an integer-arithmetic certificate where
applicable; remaining equivalences use the bounded exact bitvector checker.
Counterexamples reject candidates and enter subsequent concrete batches.
Validated rewrites update a working SSA view and invalidate dependent
definitions. Rewriting finishes before the arithmetic basis is constructed.
Bit-slice normalization used for candidate checking preserves the separate
integer representation's word widths and signed views. The original graph,
identities, instruction origins, and memory
effects remain available for verification. Explicit unsigned division/remainder
operations retain their shared numerator, and scalar propagation knows the
remainder bounds. Arithmetic relationships use existing block features; they
do not create an additional numerical view of every numerator.

Normal reports retain their verified `tensors`, with additive `discovery`
statistics and a separate `hypotheses` list. Sampled hypotheses contain observed
coordinate checks, seed, attempted/valid sample counts, assumptions, and exact
validation outcomes. They never set the verified completeness or proof flags.
Phi samples respect scalar ranges and access guards, but are not claimed to be
reachable executions. No sampled fact enters the verified fixed point.

Pass `discovery_settings=DiscoverySettings(enabled=False)` to `CommonShapes`
to disable discovery and sampled reporting, importing `DiscoverySettings` from
`discovery`. `samples`, `validation_samples`, and `seed` are configurable. The
evaluation worker accepts the same settings in a job's `discovery` object.
Structural normalization and verified launch-bound completion remain enabled
when discovery is disabled.

When normal decomposition leaves an affine outer index, launch-coordinate
bounds can supply a sufficient symbolic outer extent. Existing inner dimensions
are retained. Crossing an unrolled row boundary enlarges the outer extent;
neither the original allocation capacity nor original source rank is inferred.

The follow-up passes 187 research tests without skips and 24 evaluation tests.
Across the same ten challenge kernels, verified complete buffers increase from
8 to 12, with no lost positive coordinate proofs or changed input types.
Conv3d recovers its output access bound and takes 104.1 seconds versus 213.7
in the paired control; its two input buffers remain unresolved. LayerNorm pays
about 2.5 seconds for sampled recovery without a new accepted hypothesis.
The full comparison and controls are documented in `docs/shapes.md`.

Normalization reuses `sass.semantics.bitvec`'s constant folding. The shared range
domain also folds expressions proved constant without input assumptions, so
constants do not become symbolic parameters. Arithmetic SSA identities remain
stable, exact expression translation is shared across proof contexts, and
immutable normalized expressions cache their hashes.

Validation on 2026-12-04 passed 141 test methods, all 12 strict recorded-report
comparisons, and 21 evaluation tests. Only the approved STRSM iteration counter
changed (223 to 224); shape and proof expectations were retained. Among 120
kernels sampled from the failure inventory, 52 gained 70 complete conditional
buffer proofs. Previously complete buffers retained their proofs and dimensions;
the same four kernels remained unsupported. These counts measure inference
completeness; ground-truth accuracy is scored separately.

The subsequent buffer-identity and completeness change passed 158 research tests
in 485.6 seconds and 24 evaluation tests. All 12 strict handwritten reports
retain their dimensions and proof checks; only STRSM's convergence counter
changes from 224 to 248. A same-input control confirms the other shape fields
are identical, with the largest per-block template count reduced from 60 to 48.
Its regenerated constraint companion reflects the canonical aliases; fixed-point
verification passes, with 90 equality rows and 1,038 recorded bounds.
Proof budgets are unchanged. A type-only preflight checked all 3,614 recorded
kernels without new failures, and 78 target cases verified buffer identity,
rounding storage types, and GLU's access/allocation distinction. Concrete tests used
Clang 18 with the installed GCC 13 headers through
`SASS_CXXFLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13`; the host's
automatically selected GCC 14 installation lacks C++ headers.

The full 3,626-analysis refresh took 62.7 minutes and regenerated 5,330 HTML
rows with frozen binary inputs and unchanged independent oracles. The corrected
completeness baseline is 2,368 runs, excluding 358 formerly complete runs with
unresolved accesses; the new analysis reaches 2,668 with no complete-run losses.
Unresolved accesses fall from 4,571 to 910. Exact size matches rise from 942 to
1,006, with no previously exact size or correct type score lost. There remain
41 unsupported runs and two timeouts, one newly added. The
[evaluation record](evaluation/README.md) separates coverage corrections,
inference gains, accuracy, and investigated performance costs.

Launch-coordinate assumptions follow `sass.launch`'s recorded block/grid layouts
for each architecture, including SM75/SM80 and SM100-family offsets. Unknown or
missing architectures add no launch assumptions. The recorded handwritten shape
recovery results above are SM90 measurements; layout support does not certify
shape coverage, source rank, or allocation capacity on another architecture.

The analyzer consumes the lifter's ordered statement bodies directly: temporary
captures retain their values, register writes take effect in order, and branch
results and memory accesses retain their execution conditions. Call expansion
resolves ordered control targets and rewrites transfers within their original
conditional bodies. Runtime operations remain explicit unsupported effects;
unknown scalar results are nondeterministic. A memory read after an earlier write
to the same address space within one instruction is rejected until forwarding is
modelled, rather than assigned an entry-memory value.

Concrete trace tests execute the ordered CPU runtime and need a working C++20
compiler (`CXX`, compiled libraries cached on first use). The numerical proof
view projects widened integer arithmetic without rewriting pointer carries in
the typed SSA, and recognizes the typed MUFU reciprocal node with the existing
conditional accuracy contract. The corpus tests compare all 12 complete shape
reports with the recorded reports, reusing cached analyses within the suite.

On 2026-12-03, integration with the ordered lifter passed all 104 research tests
in 506.8 seconds, without failures, errors, or skips. This includes exact equality
of all 12 recorded shape reports. The additional time versus the 93-test suite
pays for checking seven more entries, especially GEMV, with analyses reused within
the suite. All 18 selected SM75/SM80/SM90 TVM reports also remained unchanged.

The subsequent Conv2d-3x3 follow-up uses bounded stride remainders and launch
coordinates to recover `27 * gridDim.x` weight access bounds. Positive carries
and excluded integer endpoints prove all 27 input-column bounds. Complete
buffer totals rise from 3/8 to 4/8 on each of SM75/SM80/SM90; input/output outer
dimensions and the concrete channel count remain unresolved. Separate evidence
and reproduction live in `evaluation/bounds-comparison/`; the earlier
launch-layout measurements remain frozen.

The convolution change passed 108 research tests, including all 12 recorded
reports, plus 18 evaluation tests. After removing redundant solver work, 37
focused tests passed and all 18 selected TVM reports remained identical.

The cubin launch-limit follow-up preserves `EIATTR_MAX_THREADS` and bounds each
block dimension by the tuple's total-thread product. It does not assume exact
block dimensions or separate per-axis maxima. Dimension candidates are reduced
through proved equalities before stride matching. At this stage Conv2d-3x3 has 7/8
complete conditional buffers on SM75/SM80/SM90, with only its padded input still
incomplete. Evidence is separate in `evaluation/thread-limits-comparison/`.
Validation passed 112 research tests in 532.2 seconds with all 12 recorded
reports unchanged, plus 241 cubin/launch/assembler tests and 18 evaluation tests.

The guarded row-equality follow-up connects the compiled row predicate to its
address coordinate only when the source sign bit is proved clear. Candidate
extents must bound every access remainder, preventing loose or undersized
coordinate choices. Conv2d-3x3 now has **8/8 complete conditional buffers** on
SM75/SM80/SM90; its input has dimensions `[32, 32, 3]` (innermost first), exactly
3,072 elements. Evidence is in `evaluation/row-comparison/`. The comparison
webpage shows one searchable table for every recorded architecture and kernel,
with incomplete results in red. Evidence directories retain detailed measurements.
Validation passed 116 research tests in 537.9 seconds, including all 12 recorded
reports unchanged, and 18 evaluation tests.

The Sum-dim1 follow-up shares the existing concatenation-slice calculation
from `sass.semantics.bitvec` across semantics construction, SSA projection,
and polynomial normalization. Valid strides now remain dimension candidates
when a loose whole-index bound is present. Sum-dim1 recovers input `[32, 2]`
(64 elements) and output `[2]` on SM75/SM80/SM90. All selected model rows have
complete conditional buffer bounds; full-corpus recovery is not established.
Only the three Sum-dim1 reports changed among the 18 selected entries. Evidence
is separate in `evaluation/sum-comparison/`.
Final validation passed 118 research tests in 538.8 seconds with all 12 recorded
reports unchanged, 19 evaluation tests, and 18 shared bitvector tests. The HTML
covers all 3,614 recorded kernels in one searchable table; the standalone
Markdown comparison report has been removed.
