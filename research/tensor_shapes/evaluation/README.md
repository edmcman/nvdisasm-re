# Shape inference evaluation

Compare recorded versions of this branch's analyzer with VINE's `find-tensors`, using
VINE's historical corpus, the expanded corpus on its `main` branch, and the
12 handwritten SM90 entries recorded by this branch.

The [webpage report](../../../docs/shape-inference-comparison.html) shows one
searchable table covering all 3,614 recorded binary/kernel pairs, retaining model,
corpus, build, and analysis-track memberships (5,330 rows). Incomplete results
and other recovery gaps are red. Click a row to compare inferred and ground-truth
shapes across the full table width. The newest applicable rerun replaces its
matching baseline row. A completed full refresh in `refreshed-results/` replaces
those mixed measurements by default; earlier comparisons are not overlaid on it.
Actual targets are displayed, including SM121 (whose
decoder family is SM120). It works offline; evidence links require the local
repository/cache. Generate it directly from recorded JSON results:

```sh
nice uv run research/tensor_shapes/evaluation/webpage.py
```

`COMPLETE` requires a successful analysis, recovered buffers with complete bounds,
and no unresolved reachable global-memory accesses. Expanded rows show unresolved
instructions and reasons. Legacy records use their raw evidence when available;
missing access-coverage evidence remains unknown. Size and type accuracy are
scored independently. Recovered dimensions describe access bounds, while the
reference describes an allocation: GLU's first split retains 320 accessed elements
and a 640-element allocation without claiming an exact allocation match.

The full refresh retains the original manifest's kernel cases and independent
oracles, with a new analyzer revision and source hashes. It runs only the current
analyzer, leaving the frozen `results/` and earlier selected comparisons unchanged:

```sh
nice uv run research/tensor_shapes/evaluation/benchmark.py run \
  --output research/tensor_shapes/evaluation/refreshed-results \
  --analyzer current --workers 12 --timeout 600
nice uv run --no-project --python 3.13 --with lz4 --with z3-solver==5.3.3 \
  python research/tensor_shapes/evaluation/report.py \
  research/tensor_shapes/evaluation/refreshed-results
nice uv run research/tensor_shapes/evaluation/webpage.py
```

The source-frozen refresh manifest is required before running; a source mismatch
is rejected. Finished jobs are cached, so rerunning the same manifest resumes
them. The 3,626 jobs comprise 3,614 binary runs and 12 recorded context runs.
The previous eight-worker full comparison took 51 minutes; allow roughly
40–60 minutes for the current-only refresh with 12 workers and the same
600-second per-job limit. `refresh-summary.json` records the final validation
and completeness changes.

The 2026-12-03 refresh completed all 3,626 jobs in 40.8 minutes. Complete
conditional bounds rose from 558 to 2,247 distinct runs, with 1,689 gains and
no completeness losses relative to the previously displayed measurements.
Runs with recovery gaps fell from 3,108 to 1,567; red table memberships fell
from 4,467 to 2,020. There remain 70 unsupported runs and one timeout. All
input hashes and source hashes were verified, and the independent oracle
entries are unchanged. Nineteen evaluation tests passed.

The 2026-12-04 refresh uses analyzer revision `061936c` and completed all
3,626 jobs in 58.6 minutes. Complete conditional bounds rose from 2,247 to
2,726 runs, adding 837 complete buffers without losing any previously complete
proofs. Runs with recovery gaps fell from 1,567 to 1,164; red table memberships
fell from 2,020 to 1,546. There remain 70 unsupported runs and one timeout.
All 5,330 table rows were regenerated, source and binary hashes were verified,
independent oracle entries were unchanged, and 21 evaluation tests passed.

Ground-truth accuracy is separate from completeness: exact size matches rose
from 912 to 942. Of the previously unresolved scores, 56 became overestimates,
26 became symbolic, 10 became grid-compatible, and one became missing after
a Conv3d timeout. No previously exact size matches changed. Overestimates
remain red even when their bounds proof is complete.

The refresh also exposed a performance regression. Across 3,554 paired runs
with phase timings, bounds analysis rose from 15,414 to 27,831 aggregate
seconds; the new exact solver checks account for 974 seconds. The timed-out
Conv3d case was in the existing linear solver before the exact fallback.
These costs remain a performance issue rather than an accepted timing baseline.
`refresh-summary.json` records the paired phase totals and exact proof budgets.

`refreshed-results/performance-control.json` records a solver-cost regression:
a same-input convolution control takes about 50 seconds in bounds analysis
at the frozen baseline versus 333 seconds in the 2026-12-03 measurement. Tracked expressions grow from
333 to 677, and bound templates from 776 to 2,412. It gains one partial
dimension but remains incomplete. This is a performance issue, not a new
timing baseline; the original measurements remain frozen.

The subsequent 2026-12-04 buffer-identity refresh uses revision `769149c` plus
the working-tree source hashes in its manifest. All 3,626 analyses finished in
62.7 minutes with 12 workers: 3,583 succeeded, 41 were unsupported, and two
timed out. All 5,330 HTML rows were regenerated. Binary and source hashes
match the frozen inputs, and independent oracle entries and sources are unchanged.
Validation passed 158 research tests, including all 12 strict handwritten
reports, and 24 evaluation tests.

Coverage corrections are separate from inference gains. Of the previously
reported 2,726 complete runs, 358 had unresolved accesses, including 292
previously green runs. The corrected baseline is 2,368 complete runs; the new
analysis reaches 2,668, gaining 300 without losing any previously complete run.
Unresolved accesses fall from 4,571 to 910. Complete buffer summaries rise from
6,408 to 6,855, with 451 gains and four LayerNorm summaries correctly becoming
incomplete as additional accesses are identified. Separate checks retain the
original four-access subsets' bounds in all four cases; newly attached offsets
remain unresolved. Runs with recovery gaps fall from 1,456 to 1,144, and red
table memberships from 2,084 to 1,522, using the corrected coverage definition.

Exact size matches rise from 942 to 1,006. All 42 incorrect type scores become
correct, and 41 previously missing type scores become correct. No previously
exact size match or correct type score is lost. Five previously unresolved
size scores become overestimates; two symbolic and two grid-compatible scores
become unresolved. One unresolved score becomes missing after the added Conv3d
timeout. `accuracy-audit.json` and `refresh-summary.json` retain every category
change rather than treating completeness as accuracy.

Across 3,554 paired runs, aggregate bounds time rises from 27,471 to 30,579
seconds (11.3%); lift time falls from 6,123 to 5,882 seconds, and type time
rises from 47.7 to 55.2 seconds. Exact checks consume 1,139 seconds with unchanged
proof budgets. Same-input Cumsum controls and profiles are in
`performance-controls.json`; Conv3d constraint controls and the live-stack
investigation are in `conv3d-performance-investigation.json`.
`conv2d-constraint-controls.json` isolates the two largest paired slowdowns:
relay-join normalization adds 72 features and 152 templates in each, while
substituting the baseline join aliases restores the original constraint counts.
Both retain three incomplete buffer summaries. These construction controls
explain constraint growth, not the full solver timing.
One Conv3d case
that previously returned only incomplete buffers now reaches the existing
600-second limit; the other timeout was already present. These costs remain
performance issues, not accepted timing baselines.

From the nvdisasm-re root:

```sh
nice uv run research/tensor_shapes/evaluation/benchmark.py prepare
nice uv run --no-project --python 3.13 --with lz4 --with z3-solver==5.3.3 \
  python research/tensor_shapes/evaluation/oracle_audit.py
nice uv run research/tensor_shapes/evaluation/benchmark.py run --select Abs --results pilot.jsonl --workers 4
nice uv run research/tensor_shapes/evaluation/benchmark.py reproduce
nice uv run --no-project --python 3.13 --with lz4 --with z3-solver==5.3.3 \
  python research/tensor_shapes/evaluation/policy.py
nice uv run research/tensor_shapes/evaluation/benchmark.py run
nice uv run --no-project --python 3.13 --with lz4 --with z3-solver==5.3.3 \
  python research/tensor_shapes/evaluation/report.py \
  research/tensor_shapes/evaluation/results
```

The benchmark script declares Python 3.13, lz4, and Z3 5.3.3 dependencies.
`--vine` defaults to `~/Projects/vine`; `--vine-ref` defaults to
`origin/find-tensors`, and `--main-ref` to local `main`. No fetch, checkout,
artifact regeneration, or analyzer changes are performed.

`prepare` snapshots the selected revisions into `.cache/shape-evaluation`,
disassembles each binary with this project's nvdisasm, builds independent input
oracles, and writes a manifest with hashes. Source files, wrappers, and model
shapes are read only during preparation/scoring; analyzer subprocesses receive
only binary/listing paths, the kernel entry, and the declared context.

The bundled CUDA 13.4 disassembler is preferred; `--nvdisasm` overrides it.
Run `uv sync` first if the checkout does not have the bundled tool.
`oracle_audit.py` retains a separate oracle for every model membership, including
models with identical kernel binaries but different declared input shapes.
`policy.py` separately audits VINE main's compiler detection and ordering/identity
claims. It does not add a third shape analyzer.

`run` defaults to eight workers and 600 seconds per analyzer/kernel/track.
Every subprocess runs under `nice`. `--select` filters model/directory names by regular expression;
`--limit` bounds the number of jobs, and `--results` selects the result filename.
The full run can take hours depending on timeouts. Logs and raw results are
cached individually; restarting with the same sources, manifest, and options
resumes finished jobs, including timeouts. Changing the harness or time limit
invalidates affected cache keys. The JSONL result file is rebuilt on each run.
Do not run two writers against the same result filename.

The `binary` track has no external launch contexts. The `context` track repeats
handwritten entries with their existing recorded ranges. VINE cannot consume
those arbitrary input ranges, which are explicitly recorded as unused.

The oracle maps **all** named TVM external inputs through CUDA declarations and
literal model input specifications, preserving actual parameter ordinals.
Unmapped entries remain in analysis coverage. IREE's supplied PTX has generic
parameter names and no host binding map; those cases have buffer/runtime results
but no model-input accuracy score. The handwritten oracle is a source-reviewed
table of element counts, translated to constant-bank offsets through the actual
CUDA struct layouts. It never consults inferred shapes.

Exact numeric element counts, equal symbolic counts, grid-compatible counts,
over/under counts, unresolved results, and missing buffers are distinct.
Allocation-size equality and conditional access-bound completeness answer
different questions. Neither establishes original tensor rank. No canonical
source-axis agreement is claimed for compiler-generated factorizations.

`reproduce` runs VINE's original evaluator unchanged on both historical
architectures, with and without metadata. It retains the evaluator's first-input,
best-kernel, existential-grid policy only in those historical logs.

Once a timeout is recorded, a bounded diagnostic profile earns no verification credit:

```sh
PYTHONHASHSEED=0 nice uv run --no-project --python 3.13 --with lz4 --with z3-solver==5.3.3 \
  python research/tensor_shapes/evaluation/diagnose.py --seconds 30
PYTHONHASHSEED=0 nice uv run --no-project --python 3.13 --with lz4 --with z3-solver==5.3.3 \
  python research/tensor_shapes/evaluation/diagnose.py --warmup 90 --seconds 30 --name timeout-profile-late
```

Focused harness tests (seconds):

```sh
nice uv run --no-project --python 3.13 --with lz4 --with z3-solver==5.3.3 \
  python -m unittest discover -s research/tensor_shapes/evaluation -v
```

Current analyzer regressions, using its documented corpus (allow several minutes):

```sh
PYTHONPATH=src:research/tensor_shapes nice uv run --no-project \
  --python 3.13 --with lz4 --with z3-solver==5.3.3 \
  python -m unittest discover -s research/tensor_shapes -v
```

`results/manifest.json`, `results/oracles.json`, `results/results.jsonl`, `results/scores.jsonl`, and
`results/summary.json` provide provenance, measured outcomes, individual argument
scores, and grouped statistics. Detailed output under `.cache/shape-evaluation`
is intentionally untracked.

The launch-layout change has a separate before/after comparison, leaving the
original evaluation frozen:

```sh
nice uv run research/tensor_shapes/evaluation/compare_launch.py --baseline HEAD
```

This runs the original-build TVM Abs, Sum-dim1, Conv2d-3x3, and ReflectionPad2d
entries on SM75/SM80/SM90. Only the baseline revision's `launch_constraints`
method is substituted for the before run; the rest of the analyzer is identical.
It also compares all 12 handwritten SM90 shape reports with the recorded reports.
Results, per-phase times, source hashes, and raw reports go to
`launch-comparison/`, separately from `results/`. Allow about eight minutes for
both the TVM comparisons and handwritten proof reports. Pass the recorded baseline
revision from `launch-comparison/comparison.json` when HEAD has moved.

Regenerating the main comparison with `report.py` includes the measured
`launch-comparison/comparison.json` follow-up by default (`--launch-comparison`
overrides its path). Full-corpus tables remain labelled as the frozen baseline.
Run `webpage.py` to rebuild the single full-corpus HTML table from the recorded JSON.

The subsequent convolution-bounds update has its own evidence directory:

```sh
nice uv run research/tensor_shapes/evaluation/compare_bounds.py
```

This reruns the same 18 TVM entries in about 10–20 seconds, comparing against
the saved launch-layout after-results. It leaves both earlier measurements
unchanged. `report.py` includes `bounds-comparison/comparison.json` by default
(`--bounds-comparison` overrides the path), and uses those newer measurements
in the latest kernel-gap inventory. The directory's README records the gains,
remaining limits, and identical-input phase timing comparison.

The cubin launch-limit follow-up reuses that runner with a separate baseline
and output (about 10–20 seconds):

```sh
nice uv run research/tensor_shapes/evaluation/compare_bounds.py \
  --baseline research/tensor_shapes/evaluation/bounds-comparison/comparison.json \
  --output research/tensor_shapes/evaluation/thread-limits-comparison
```

`report.py` includes this follow-up by default (`--thread-comparison` overrides
the path) and uses its newer measurements in the latest kernel-gap inventory.
The runner records raw maximum-thread metadata and the reader's source hash.

The guarded row-equality follow-up uses the same 18 entries (about 10–20 seconds):

```sh
nice uv run research/tensor_shapes/evaluation/compare_bounds.py \
  --baseline research/tensor_shapes/evaluation/thread-limits-comparison/comparison.json \
  --output research/tensor_shapes/evaluation/row-comparison
```

`webpage.py` includes this follow-up by default and applies the newest matching
measurement for each kernel, model membership, and analysis track. Earlier
measurements remain in their evidence directories. Missing shape references
alone are not classified as failures. No Markdown report is generated or needed.

The shared concatenation-slicing follow-up reuses the runner (about 10–20 seconds):

```sh
nice uv run research/tensor_shapes/evaluation/compare_bounds.py \
  --baseline research/tensor_shapes/evaluation/row-comparison/comparison.json \
  --output research/tensor_shapes/evaluation/sum-comparison
```

`webpage.py` includes this result by default. Pass `--comparisons` with a list
of comparison JSON paths to select other measurements, in oldest-to-newest
order. It preserves all earlier evidence. The runner now includes the shared bitvector builder in its
source hashes. Sum-dim1 is 2/2 complete, with a tight input count of 64 and
output count of 2 on all three recorded architectures.
