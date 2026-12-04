# Shared concatenation slicing — 2026-12-03

This reruns the same 18 selected TVM kernels against the frozen guarded-row
results. No external shapes or launch contexts are supplied. Sum-dim1 rises
from **1/2 to 2/2 complete conditional buffers** on SM75/SM80/SM90. Its input
has dimensions `[32, 2]`, innermost first, exactly **64 f32 elements**. Its
output has 2 f32 elements. Only the three Sum-dim1 shape reports changed.
All 12 selected model/architecture rows now have complete conditional buffer
bounds; this is not a claim of full-corpus recovery.

The semantics builder already simplifies slices of concatenations. The
surviving address instead contains a low-word extraction of a left shift whose
operand includes a projected register phi. Polynomial normalization expands
the shift into multiplication and then projects the operand's low word. This
creates a new slice of a normalized concatenation, after the earlier graph
simplification has run. That path had no concatenation-slice rule.

`bitvec.concat_slice` now holds the existing calculation that identifies the
concatenation part containing a slice. The semantics builder, SSA builder,
phi projection, and polynomial extraction all reuse it. Slices crossing part
boundaries remain extracts. This refactor preserves shared semantics behavior;
it adds the missing application during analysis rather than a Sum-specific rule.

A second issue became visible after simplification: dimension selection used
valid strides only when no whole-index candidate existed. A loose whole-index
bound 1024 therefore hid the row stride 32. Valid strides now participate
alongside the other candidates, with the same required remainder proofs and
minimal-candidate selection. The kernel's `threadIdx.x < 2` guard then bounds
the outer extent. No exact block size is assumed.

The focused regressions cover projection through a register phi and shift at
8/16/32 bits, wrapped high-bit inputs, high-word selection, cross-part slices,
and tight row-stride selection despite an available loose bound. Existing
shared bitvector tests check every slice of a mixed-width concatenation against
explicit bit strings. The comparison records all analyzer source hashes,
including `src/sass/semantics/bitvec.py`, raw kernel results, and phase timings.
Earlier evidence directories remain frozen.

Validation passed **118 research tests in 538.8 seconds**, including exact
equality of all 12 recorded handwritten reports, **19 evaluation tests**, and
**18 shared bitvector tests**. The 56 focused normalization/type/dimension
tests passed in 1.4 seconds. Adjacent logs retain their output. Native checks
used `SASS_CXXFLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13`.
The generated HTML was checked for one table covering all 3,614 kernel cases,
5,330 model/build/track memberships, and all five corpus target architectures.
Latest reruns replace only matching baseline rows; failures remain red.
The standalone Markdown report has been removed; HTML reads JSON directly.

Reproduce from the repository root:

```sh
nice uv run research/tensor_shapes/evaluation/compare_bounds.py \
  --baseline research/tensor_shapes/evaluation/row-comparison/comparison.json \
  --output research/tensor_shapes/evaluation/sum-comparison
nice uv run --no-project --python 3.13 --with lz4 --with z3-solver==5.3.3 \
  python research/tensor_shapes/evaluation/report.py \
  research/tensor_shapes/evaluation/results
nice uv run research/tensor_shapes/evaluation/webpage.py
```
