# Launch-layout comparison — 2026-12-03

Only `CommonConstraints.launch_constraints` changes between the before/after runs.
The baseline method comes from revision `f022c9cf9611a6665e2047cca35962d6e3bad656`; all other analyzer code is shared.
Both variants run freshly on the same original-build TVM binaries, without external launch contexts.
The original evaluation under `../results/` remains unchanged.

Counts below are complete conditional access bounds for all recovered buffers, including intermediates.
They do not establish allocation size or original source rank. Conv2d spans three kernel entries.

| Architecture | Model | Entries | Buffers | Complete before | Complete after |
|---|---|---:|---:|---:|---:|
| SM75 | Abs | 1 | 2 | 0 | 2 |
| SM75 | Conv2d-3x3 | 3 | 8 | 0 | 3 |
| SM75 | ReflectionPad2d | 1 | 1 | 1 | 1 |
| SM75 | Sum-dim1 | 1 | 2 | 0 | 1 |
| SM80 | Abs | 1 | 2 | 0 | 2 |
| SM80 | Conv2d-3x3 | 3 | 8 | 0 | 3 |
| SM80 | ReflectionPad2d | 1 | 1 | 1 | 1 |
| SM80 | Sum-dim1 | 1 | 2 | 0 | 1 |
| SM90 | Abs | 1 | 2 | 2 | 2 |
| SM90 | Conv2d-3x3 | 3 | 8 | 3 | 3 |
| SM90 | ReflectionPad2d | 1 | 1 | 1 | 1 |
| SM90 | Sum-dim1 | 1 | 2 | 1 | 1 |

All six SM90 TVM shape reports are exactly unchanged.
The 36 TVM before/after executions took 38.1 seconds of measured analyzer time in total.

Phase timing isolates the SM75/SM80 cost increase to bounds analysis: Conv2d rises from
about 0.20 to 0.46 seconds, and ReflectionPad2d from 1.42–1.46 to 1.80–1.81 seconds.
Lifting and type inference remain stable. The added launch constraints and extent features
enter the existing polynomial constraint solver; this extra proof work is expected even
when the recovered extent stays the same. No historical timing baseline is changed.

`comparison.json` records individual outcomes, timings, binary/source hashes, and the
baseline revision. The adjacent per-case JSON files retain complete raw shape reports.
`comparison.txt` records progress; test logs are separate.

All 12 recorded handwritten SM90 reports match exactly. The complete comparison
and report checks took 544.1 seconds. The research suite passed
93 tests in 408.5 seconds, without failures, errors, or skips; the evaluation
harness passed 14 tests. The final focused tests passed all three methods,
including 54 architecture/register combinations and empty-coordinate handling.
