# Cubin launch-limit follow-up — 2026-12-03

This measures the same 18 selected original-build TVM kernels on SM75/SM80/SM90
against the frozen `bounds-comparison` after-results. No external shapes or
launch contexts are supplied. Earlier measurements remain unchanged.

Conv2d-3x3 rises from **4/8 to 7/8 complete conditional buffer bounds** on each
architecture. The convolution output and both bias-add buffers now have bounds
of `1024 * gridDim.x`. The actual convolution rises from **1/3 to 2/3** complete
buffers. The padded input remains incomplete because its compiled row predicates
are disconnected from the address expression. Neither the concrete channel
count 64 nor allocation capacity is established.

`cubin.kernel_image` preserves `EIATTR_MAX_THREADS` as `max_threads`; the graph
retains the tuple. The tuple's product limits total threads. Positive block
dimensions are each bounded by that product, supplying conservative per-axis
bounds without requiring an exact launch shape. Missing metadata adds no bound;
malformed payloads and zero limits are rejected. Candidate extents are reduced
through proved equalities before stride matching.

NVIDIA documents that only the product is guaranteed for `.maxntid`:
[PTX maximum-thread directive](https://docs.nvidia.com/cuda/parallel-thread-execution/#performance-tuning-directives-maxntid).
For example, `(256, 4, 1)` permits a total of 1024 threads; treating its tuple
entries as independent axis limits would be unsound. Regression tests admit
`(1, 1024, 1)` and smaller blocks, and reject recovery when the known maximum
exceeds the address stride.

`comparison.json` records the prior comparison hash, binary/source hashes,
raw metadata tuples, phase timings, and per-kernel evidence paths. Its revision
identifies the checkout's base; source hashes identify the uncommitted changes.

Validation passed 112 research tests in 532.2 seconds, including exact equality
of all 12 recorded handwritten reports; 241 cubin/launch/assembler tests passed
(two tests deselected by the default marker selection), as did 18 evaluation
tests. Focused metadata/shape tests passed all 33 methods. Adjacent logs retain
the commands' output. Native checks used the installed GCC 13 headers through
`SASS_CXXFLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/13`.

Reproduce from the worktree root:

```sh
nice uv run research/tensor_shapes/evaluation/compare_bounds.py \
  --baseline research/tensor_shapes/evaluation/bounds-comparison/comparison.json \
  --output research/tensor_shapes/evaluation/thread-limits-comparison
nice uv run --no-project --python 3.13 --with lz4 --with z3-solver==5.3.3 \
  python research/tensor_shapes/evaluation/report.py \
  research/tensor_shapes/evaluation/results \
  --report docs/shape-inference-comparison.md
nice uv run research/tensor_shapes/evaluation/webpage.py
```
