# Guarded convolution row equality — 2026-12-03

The same 18 selected TVM entries are compared with the frozen launch-limit
results. No external shapes or launch contexts are supplied. Conv2d-3x3 rises
from **7/8 to 8/8 complete conditional buffers** on SM75/SM80/SM90. The convolution
input now has innermost-first dimensions `[32, 32, 3]`, exactly 3,072 elements.
Its weights remain `[27, gridDim.x]` and output `[32, 32, gridDim.x]`.

The compiler's extracted high-word arithmetic shift and the address's logical
shift become equal when the source sign bit is proved clear. This fact enters
the conditional constraint state; it does not change the lifted expression or
assume an exact launch shape. Independent Z3 bitvector checks prove the identity
for arbitrary low words, widths 8/16/32, and multiple shift amounts. Negative
sources provide counterexamples; unknown or sign-bit-set domains do not gain
the equality, and incorrect extraction offsets are rejected.

Candidate dimensions must bound every access remainder. This rejects the
undersized row coordinate 31 and prevents a loose whole-index bound 1024 from
replacing the valid row extent 32. An overrun regression retains only the
certified dimension prefix rather than reporting an invalid outer dimension.

These are complete conditional access bounds, not recovery of original source
rank, allocation capacity, or concrete output-channel count 64. Sum-dim1 still
has one incomplete buffer per architecture. Earlier measurements are unchanged.
`comparison.json` records baseline/source/binary hashes and per-kernel evidence.
The revision names the base checkout; source hashes identify the measured edits.

Validation passed **116 research tests in 537.9 seconds**, including exact
equality of all 12 recorded handwritten reports, plus **18 evaluation tests**.
The 37 focused proof/dimension tests passed in 8.0 seconds. Adjacent logs retain
the output. Native checks used
`SASS_CXXFLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13`.
The standalone webpage was checked for a single current table, 12 model rows,
three red incomplete rows, and Conv2d 8/8 on all three architectures.

Reproduce from the repository root:

```sh
nice uv run research/tensor_shapes/evaluation/compare_bounds.py \
  --baseline research/tensor_shapes/evaluation/thread-limits-comparison/comparison.json \
  --output research/tensor_shapes/evaluation/row-comparison
nice uv run --no-project --python 3.13 --with lz4 --with z3-solver==5.3.3 \
  python research/tensor_shapes/evaluation/report.py \
  research/tensor_shapes/evaluation/results
nice uv run research/tensor_shapes/evaluation/webpage.py
```
