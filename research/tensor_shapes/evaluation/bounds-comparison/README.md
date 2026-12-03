# Convolution bounds follow-up — 2026-12-03

This reruns the same 18 selected original-build TVM kernels on SM75/SM80/SM90.
The baseline is the saved `launch-comparison` after-results, not the full-corpus
baseline. Neither earlier measurement is overwritten. No external shapes or
launch contexts are supplied.

Conv2d-3x3 rises from **3/8 to 4/8 complete conditional buffer bounds** on each
architecture. The actual convolution rises from **0/3 to 1/3**: weights have
dimensions `[27, gridDim.x]` in innermost-first report order. This bounds accesses
under launch assumptions; it does not recover the concrete channel count 64,
original source rank, or allocation capacity.

All 27 guarded input-column bounds are proved, fixing the nine previously
unproved upper bounds. Input and output outer dimensions remain incomplete:
compiled funnel-shift row predicates are not yet related to their address
expressions. Bias-add still has two incomplete buffers; its new launch-dimension
candidates do not pass all coordinate checks. The other selected models' reports
are unchanged.

The fixes:

- Include independent launch coordinates when discovering strides.
- Accept a stride as a dimension only when all decomposed remainders are bounded.
- Carry a remainder in `[extent, 2*extent)` into the quotient.
- Strengthen integer bounds when a disequality excludes a proved endpoint.
- Expand temporary coordinate names in unresolved index expressions.

`comparison.json` records the baseline hash, source/binary hashes, phase timings,
and raw per-kernel result paths. Its revision identifies the checkout's base;
source hashes include the uncommitted implementation being measured.

An identical-input SM75 timing check isolates the additional cost to dimension
recovery: 0.397 → 0.549 seconds, while constraint solving remains 0.079 → 0.076
seconds. The report now verifies 83 coordinates instead of 29, including 54
weight coordinates. This is additional proof work for the new recovered bound;
the recorded baseline is unchanged. See `performance.json`.

Validation passed all 108 research tests in 545.0 seconds, including exact equality
of all 12 recorded handwritten shape reports, and all 18 evaluation tests.
After removing redundant state rebuilding and bound queries, 37 focused tests
passed in 7.9 seconds and all 18 selected TVM shape reports were rechecked and
remained identical. Logs and `post-optimization-check.json` are saved alongside
the measurements. The full-suite time records that validation run; it does not
replace the previous runtime baseline.

Reproduce from the worktree root (about 10–20 seconds):

```sh
nice uv run research/tensor_shapes/evaluation/compare_bounds.py
nice uv run --no-project --python 3.13 --with lz4 --with z3-solver==5.3.3 \
  python research/tensor_shapes/evaluation/report.py \
  research/tensor_shapes/evaluation/results \
  --report docs/shape-inference-comparison.md
nice uv run research/tensor_shapes/evaluation/webpage.py
```
