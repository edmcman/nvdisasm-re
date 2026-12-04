import argparse
import datetime
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import benchmark
import completeness
import failures
import oracle_audit
from oracle import grid_compatible, polynomial, score
from oracle_audit import membership_key


def normalized_listing(text):
    labels, pending, records = {}, [], []
    for line in text.splitlines():
        label = re.match(r"^\s*([\w.$]+):", line)
        if label:
            pending.append(label[1])
        instruction = re.match(r"^\s*/\*([0-9a-fA-F]+)\*/\s*([^;\n]+);", line)
        if instruction:
            for name in pending:
                labels[name] = int(instruction[1], 16)
            pending = []
            records.append((int(instruction[1], 16), " ".join(instruction[2].split())))
    return [(address, re.sub(r"`\(([\w.$]+)\)", lambda m: hex(labels[m[1]]) if m[1] in labels else m[0], code))
            for address, code in records]


def audit_listings(manifest):
    cases = {c["sha256"]: c for c in manifest["cases"]}
    result = []
    for artifact in manifest["artifacts"]:
        if artifact["listing_instructions_match"] is not False:
            continue
        case = cases[artifact["sha256"]]
        provided = Path(case["cubin"]).with_suffix(".sass")
        canonical = Path(case["sass"])
        if not provided.exists() or not canonical.exists():
            continue
        left, right = normalized_listing(provided.read_text()), normalized_listing(canonical.read_text())
        differences = [{"supplied": a, "canonical": b} for a, b in zip(left, right) if a != b]
        result.append({
            "artifact": artifact["path"], "corpus": artifact["corpus"],
            "kind": "symbolic_targets" if left == right else "instruction_difference",
            "supplied_instructions": len(left), "canonical_instructions": len(right),
            "differences": differences[:8],
        })
    return result


def argument_score(tensor, truth, arch=None):
    verdict = score(tensor, truth)
    if arch != "SM90" or verdict["size"] != "symbolic":
        return verdict
    terms = polynomial(tensor["numel_expr"])
    if terms and set(terms) <= {(), ("cbc",)}:
        expression = f'{terms.get(("cbc",), 0)}*gridDim.x + {terms.get((), 0)}'
        if grid_compatible(expression, truth["numel"]):
            return {**verdict, "size": "grid_compatible", "grid_compatibility_expression": expression}
    return verdict


def summarize(manifest, rows, oracles=None):
    cases = {c["id"]: c for c in manifest["cases"]}
    groups = defaultdict(lambda: {
        "jobs": 0, "status": Counter(), "sizes": Counter(), "dtypes": Counter(),
        "mapped_arguments": 0, "buffers": 0, "complete_buffers": 0, "completeness": Counter(),
        "unmapped_jobs": 0, "seconds": [], "unique_seconds": {}, "diagnostics": Counter(),
    })
    scores = []
    for row in rows:
        case = cases[row["case"]]
        recovered = {t["offset"]: t for t in row["tensors"]}
        memberships = {tuple(sorted(m.items())) for m in case["memberships"]}
        for items in sorted(memberships):
            membership = dict(items)
            corpus, directory, toolkit = (membership[k] for k in ("corpus", "directory", "toolkit"))
            truths = (oracles or {}).get(membership_key(case["id"], membership), case["oracle"])
            argument_scores = [
                {**argument_score(recovered.get(truth["offset"]), truth, case.get("arch")), "parameter": truth["parameter"],
                 "offset": truth["offset"], "input": truth.get("input"),
                 "expected_expression": truth.get("numel_expr"), "expected_shape": truth.get("shape")}
                for truth in truths
            ]
            scores.append({"case": case["id"], "entry": case["entry"], "membership": membership,
                           "analyzer": row["analyzer"], "track": row["track"],
                           "status": row["status"], "scores": argument_scores})
            group = groups[f'{corpus}/{directory}/{toolkit}/{row["analyzer"]}/{row["track"]}']
            group["jobs"] += 1
            group["status"][row["status"]] += 1
            group["completeness"][completeness.classify(row)] += 1
            group["seconds"].append(row["elapsed"])
            group["unique_seconds"][row["case"]] = row["elapsed"]
            group["mapped_arguments"] += len(argument_scores)
            group["buffers"] += len(row["tensors"])
            group["complete_buffers"] += sum(t.get("complete", False) for t in row["tensors"])
            group["unmapped_jobs"] += not bool(argument_scores)
            group["sizes"].update(s["size"] for s in argument_scores)
            group["dtypes"].update(s["dtype"] for s in argument_scores)
            if row.get("diagnostic"):
                group["diagnostics"][row["diagnostic"].splitlines()[0][:160]] += 1
    for group in groups.values():
        seconds = sorted(group.pop("seconds"))
        unique_seconds = group.pop("unique_seconds")
        group["runtime"] = {
            "membership_sum_seconds": sum(seconds), "unique_runs": len(unique_seconds),
            "unique_sum_seconds": sum(unique_seconds.values()), "median_seconds": statistics.median(seconds),
            "p95_seconds": seconds[math.ceil(.95 * len(seconds)) - 1],
            "max_seconds": max(seconds),
        }
        group["diagnostics"] = dict(group["diagnostics"].most_common(8))
    return dict(sorted(groups.items())), scores


def examples(manifest, rows):
    paired = defaultdict(dict)
    for row in rows:
        paired[row["case"], row["track"]][row["analyzer"]] = row
    result = []
    for case in manifest["cases"]:
        membership = case["memberships"][0]
        model, directory = membership["model"], membership["directory"]
        wanted = ((model in ("Abs", "Conv2d-3x3", "Sum-dim1", "ReflectionPad2d")
                   and directory in ("sm_75", "sm_90") and membership["toolkit"] == "original")
                  or membership["corpus"] == "handwritten")
        if not wanted:
            continue
        track = "context" if case["ranges"] else "binary"
        pair = paired.get((case["id"], track), {})
        if len(pair) != 2:
            continue
        truth_records = case["oracle"][:1]
        if case["entry"] == "kc_strsm_lower_8x8":
            truth_records = case["oracle"]
        for truth in truth_records:
            cells = []
            for analyzer in ("current", "vine"):
                row = pair[analyzer]
                tensor = next((t for t in row["tensors"] if t["offset"] == truth["offset"]), None)
                verdict = argument_score(tensor, truth, case.get("arch"))["size"]
                value = tensor.get("numel") if tensor else None
                if value is None and tensor:
                    value = tensor.get("numel_expr")
                cells.append(f'{row["status"]}: {verdict}' + (f" `{value}`" if value is not None else ""))
            result.append(
                f'| {directory}/{model} | {case["entry"]} | {truth["parameter"]} | '
                f'`{truth.get("numel") if truth.get("numel") is not None else truth.get("numel_expr")}` | '
                + " | ".join(cells) + " |"
            )
    return result


def headline(groups):
    rows = []
    cohorts = [(f"TVM SM{arch}, original", f"vine_main/sm_{arch}/original/", "/binary")
               for arch in (75, 80, 90)]
    cohorts.append(("Handwritten SM90, recorded context", "handwritten/", "/context"))
    for label, prefix, suffix in cohorts:
        selected = {analyzer: [g for name, g in groups.items()
                               if name.startswith(prefix) and name.endswith(f"/{analyzer}{suffix}")]
                    for analyzer in ("current", "vine")}
        if not all(selected.values()):
            continue
        sizes = {analyzer: sum((Counter(g["sizes"]) for g in subset), Counter())
                 for analyzer, subset in selected.items()}
        arguments = [sum(g["mapped_arguments"] for g in selected[a]) for a in ("current", "vine")]
        counts = [" / ".join(str(sizes[a].get(k, 0)) for k in ("exact", "conditional_exact", "grid_compatible"))
                  for a in ("current", "vine")]
        rows.append(f"| {label} | {arguments[0]} / {arguments[1]} | {counts[0]} | {counts[1]} |")
    return rows


def comparison_table(data):
    groups = defaultdict(lambda: [0, 0, 0, 0])
    cases = [case for case in data['cases'] if 'before' in case['results']]
    for case in cases:
        model = next(m['model'] for m in case['memberships'] if m['corpus'] == 'vine_main' and m['toolkit'] == 'original')
        group = groups[case['arch'], model]
        group[0] += 1
        group[1] += len(case['results']['after']['tensors'])
        for i, variant in enumerate(('before', 'after'), 2):
            group[i] += sum(t['complete'] for t in case['results'][variant]['tensors'])
    return [
        '| Architecture | Model | Kernel entries | Buffers | Complete before | Complete after | Recovery status |',
        '|---|---|---:|---:|---:|---:|---|',
        *[f'| {arch} | {model} | ' + ' | '.join(map(str, counts))
          + (' | INCOMPLETE — ' + str(counts[1] - counts[3]) + ' buffers unresolved |'
             if counts[3] < counts[1] else ' | COMPLETE |')
          for (arch, model), counts in sorted(groups.items())], '',
    ]


def bounds_comparison(data):
    if not data: return []
    return [
        '## Convolution bounds update (2026-12-03)', '',
        'This follow-up reruns the same 18 selected TVM kernels after improving stride decomposition and '
        'guard reasoning. “Before” is the separately recorded launch-layout result below. The original '
        'full-corpus baseline and launch-layout measurements remain frozen.', '',
        *comparison_table(data),
        'The convolution weight accesses now have complete conditional bounds: 27 taps per output channel '
        'and a channel extent of `gridDim.x` (`cbc:32`). This does not recover the concrete channel count 64 '
        'or the original weight rank. All 27 guarded input loads now have proved lower and upper bounds for '
        'the recovered column dimension 32. At this stage the input row predicates remain disconnected '
        'from their addresses, and the output lacks a thread bound tied to its literal stride 1024. '
        'The bias-copy and bias-add kernels are included in the model totals.', '',
        'The fixes preserve independent spatial coordinates when adding launch-coordinate candidates, '
        'use uniform strides only when every remainder is proved in range, carry remainders above a '
        'dimension into the quotient, and tighten integer bounds when a guard excludes a proved endpoint. '
        'No model shape or concrete launch context is supplied.', '',
        f"The selected rerun took {data['wall_seconds']:.1f} seconds. "
        '[Raw follow-up results](../research/tensor_shapes/evaluation/bounds-comparison/comparison.json) '
        'record source and binary hashes, phase timings, and per-kernel evidence paths. '
        '[Follow-up notes](../research/tensor_shapes/evaluation/bounds-comparison/README.md) '
        'describe validation and proof costs.', '',
    ]


def thread_limits_comparison(data):
    if not data: return []
    return [
        '## Cubin launch-limit update (2026-12-03)', '',
        'This follow-up reads the kernels’ actual `EIATTR_MAX_THREADS` metadata and normalizes candidate '
        'dimensions through proved equalities. “Before” is the convolution-bounds measurement below. '
        'Earlier measurements remain frozen; no external shapes or launch contexts are supplied.', '',
        *comparison_table(data),
        'The metadata tuple supplies a maximum total thread count through its product. Because block '
        'dimensions are positive, each dimension is bounded by that total. The analyzer uses these '
        'conservative upper bounds; it does not assume an exact block size or treat the tuple entries '
        'as independent per-axis limits. Missing metadata adds no such bound.', '',
        'The convolution and bias-add kernels record `(1024, 1, 1)`, establishing `threadIdx.x < 1024`. '
        'The convolution output and both bias-add buffers now have complete conditional access bounds '
        'of `1024 * gridDim.x`. Conv2d improves from 4/8 to 7/8 complete buffers on SM75/SM80/SM90. '
        'The remaining convolution input still lacks the connection between compiled row predicates and '
        'address expressions. The concrete channel count 64 and allocation sizes are not inferred.', '',
        f"The 18 selected kernels took {data['wall_seconds']:.1f} seconds to rerun. "
        '[Raw launch-limit evidence](../research/tensor_shapes/evaluation/thread-limits-comparison/comparison.json) '
        'records metadata, source/binary hashes, and phase timings. '
        '[Validation notes](../research/tensor_shapes/evaluation/thread-limits-comparison/README.md) '
        'describe the tests and reproduction.', '',
    ]


def sum_comparison(data):
    if not data: return []
    return [
        '## Shared concatenation slicing (2026-12-03)', '',
        'This measurement reuses the semantics builder’s concatenation-slice calculation in SSA '
        'construction and expression normalization. “Before” is the guarded row-equality measurement '
        'below. Earlier measurements remain frozen; no external shapes or launch contexts are supplied.', '',
        *comparison_table(data),
        'Sum-dim1 now has 2/2 complete conditional buffers on SM75/SM80/SM90. Its input dimensions '
        'are `[32, 2]`, innermost first, exactly 64 elements; its output has 2 elements. The compiled '
        'thread guard bounds the two rows, and the 32 unrolled loads establish the column extent. '
        'Extracting the low word after polynomial expansion now reuses the existing concatenation '
        'projection rule, so the address retains the guarded thread coordinate.', '',
        'Dimension selection considers valid strides alongside coordinate and whole-index bounds, '
        'rather than considering strides only when the other candidates are absent. Every candidate '
        'still requires proved remainder bounds. This selects stride 32 instead of the loose bound 1024.', '',
        f"The 18 selected kernels took {data['wall_seconds']:.1f} seconds to rerun. "
        'Only the three Sum-dim1 reports changed; all selected models now have complete conditional '
        'buffer bounds. This selected result does not establish full-corpus recovery. '
        '[Raw evidence](../research/tensor_shapes/evaluation/sum-comparison/comparison.json) and '
        '[validation notes](../research/tensor_shapes/evaluation/sum-comparison/README.md) retain '
        'the source hashes, timings, and reproduction steps.', '',
    ]


def row_comparison(data):
    if not data: return []
    return [
        '## Guarded row-equality update (2026-12-03)', '',
        'This follow-up connects the convolution’s compiled row predicate to the logical-shift expression '
        'used in its addresses. “Before” is the cubin launch-limit measurement below. All earlier '
        'measurements remain frozen; no source shapes or external launch contexts are supplied.', '',
        *comparison_table(data),
        'The common constraint domain recognizes high-word arithmetic-shift extracts and adds an equality '
        'to the corresponding logical shift only when the source is proved nonnegative with a clear sign bit. '
        'Unknown-sign and negative sources receive no equality. The lifted instruction bodies are unchanged.', '',
        'Dimension selection retains proved coordinate extents alongside loose whole-index bounds and '
        'requires every proposed remainder to be in range. This selects row extent 32, instead of an '
        'oversized whole bound or an invalid radix derived from a shifted coordinate.', '',
        'Conv2d now has 8/8 complete conditional buffer bounds on SM75/SM80/SM90. The actual convolution '
        'has 3/3: input dimensions are `[32, 32, 3]` in innermost-first order, giving exactly 3072 elements; '
        'output bounds are `[32, 32, gridDim.x]`, and weights are `[27, gridDim.x]`. '
        'The concrete output-channel count 64, original source rank, and allocation capacity remain unproved.', '',
        f"The 18 selected kernels took {data['wall_seconds']:.1f} seconds to rerun. "
        '[Raw row-equality evidence](../research/tensor_shapes/evaluation/row-comparison/comparison.json) '
        'records source/binary hashes, phase timings, and per-kernel results. '
        '[Validation notes](../research/tensor_shapes/evaluation/row-comparison/README.md) '
        'describe the independent bitvector checks and regression tests.', '',
    ]


def launch_comparison(data):
    if not data: return []
    return [
        '## Launch-layout update (2026-12-03)', '',
        'The current analyzer now uses the existing `sass.launch` block/grid layouts for every recorded architecture, '
        'including SM75/SM80 and the relocated SM100-family layouts. Unknown or missing architectures add no launch '
        'assumptions. This removes the SM90-only launch-bound limitation described for the frozen baseline.', '',
        'A separate comparison reran the original-build TVM Abs, Sum-dim1, Conv2d-3x3, and ReflectionPad2d entries '
        'on SM75/SM80/SM90. Only the baseline revision’s `launch_constraints` method was substituted for the before '
        'runs; all other analyzer code was shared. No external launch contexts were supplied. '
        'The full-corpus tables below retain the original evaluation; they have not been recomputed with this change.', '',
        *comparison_table(data),
        'SM75 and SM80 each gain six complete conditional buffer bounds across the selected entries. '
        'These counts include intermediate buffers, not just mapped model inputs, and must not be added to '
        'the full-corpus exact-count scores. Conv2d spans three kernel entries. ReflectionPad2d is unchanged. '
        'Launch-layout support and this selected recovery improvement do not establish complete shape coverage, '
        'original source rank, allocation capacity, or measured recovery on SM100-family targets.', '',
        'All six selected SM90 TVM reports and all 12 recorded handwritten SM90 shape reports are exactly unchanged. '
        'The updated research suite passed 93 tests in 408.5 seconds without failures, errors, or skips; '
        'the evaluation harness passed 14 tests. The earlier 91-test results below describe the frozen baseline.', '',
        'The 36 TVM before/after executions took 38.1 seconds of analyzer time in total. '
        'Additional bounds analysis costs about 0.3–0.4 seconds for SM75/SM80 Conv2d and ReflectionPad2d; '
        'lifting and type inference remain stable. Including all handwritten report checks, the comparison took '
        f"{data['wall_seconds']:.1f} seconds. No historical timing baseline is replaced.", '',
        'The [separate comparison summary](../research/tensor_shapes/evaluation/launch-comparison/README.md) and '
        '[raw comparison evidence](../research/tensor_shapes/evaluation/launch-comparison/comparison.json) '
        'record individual outcomes, source/binary hashes, baseline revision, and phase timings.', '',
    ]


def render(manifest, rows, groups, scores, reproduction=(), regression=None, listing_audit=(), policy=None, performance=None, oracle_records=None, profiles=(), launch_update=None, bounds_update=None, thread_update=None, row_update=None, sum_update=None):
    provenance = manifest["provenance"]
    unique_jobs = {(r["case"], r["analyzer"], r["track"]) for r in rows}
    expected_jobs = sum(4 if c["ranges"] else 2 for c in manifest["cases"])
    lines = [
        "# Shape inference comparison", "",
        f"Evaluation date: {datetime.date.today().isoformat()}.", "",
        f'Current analyzer: `{provenance["current_revision"]}`. '
        f'VINE `find-tensors`: `{provenance["vine_revision"]}`. '
        f'VINE corpus `main`: `{provenance["main_revision"]}`.', "",
        f'{len(manifest["artifacts"])} artifact memberships; {len(manifest["cases"])} distinct binary/kernel pairs. '
        f'{len(unique_jobs)} / {expected_jobs} planned analyzer runs recorded.', "",
        "The full-corpus tables record the frozen baseline analyzers. Separate bounds and launch-layout updates appear below. "
        "Every pair receives the same binary: the current analyzer reads the cubin, "
        "and VINE reads a fresh disassembly of it. Duplicate binaries share execution results. "
        "Tables count artifact/kernel memberships and retain each model's independent oracle; a reused measurement "
        "can appear in several memberships. "
        "Architecture labels use the decoder's machine-description family (SM121 uses SM120); "
        "corpus directory names preserve the actual target.", "",
        "## Assessment", "",
        "The two implementations offer different evidence. VINE's prototype factors recognized address patterns and "
        "estimates element counts; this branch derives conditional coordinate bounds from lifted semantics and an "
        "SSA constraint fixed point. An equal count is useful recovery evidence, but is not the same result as bounding "
        "every access. Neither implementation establishes original source rank.", "",
        "The recorded validation scopes differ: VINE's published corpus covers SM75/SM80, while this branch's "
        "shape-proof corpus covers SM90. Cross-target rows measure portability beyond those baselines.", "",
        "Two concrete implementation limits explain the frozen baseline’s architecture split:", "",
        "- At the frozen baseline, this branch's `CommonConstraints.launch_constraints` supplies thread/block launch relationships only for "
        "SM90. Supporting instruction lifting on another target does not automatically provide those bounds. "
        "Its scalar and type recovery can succeed while tensor dimensions remain unresolved.",
        "- VINE `find_tensors/sassinterp.py` handles `ULDC`, but not `LDC`. SM90 `Abs` loads argument pointers with "
        "`LDC.64`, so VINE loses parameter provenance before the global access. An apparently successful analyzer "
        "return can therefore contain no buffers. This is a missing opcode transfer, rather than evidence that "
        "the newer architecture has no recoverable shape.",
        "",
        "The tables keep numeric recovery, symbolic equality, conditional completeness, and runtime separate. "
        "Use them to assess coverage and evidence strength rather than reducing both approaches to one success rate.", "",
        *sum_comparison(sum_update), *row_comparison(row_update), *thread_limits_comparison(thread_update), *bounds_comparison(bounds_update),
        *launch_comparison(launch_update), "## Results (frozen baseline)", "",
        "`Exact` means a recovered numeric element count equals the independent model input count. "
        "`Conditional` means a symbolic element-count polynomial equals the CUDA-source oracle. "
        "`Grid compatible` means some positive grid size makes a reported grid-linear expression match; "
        "it is weaker than exact recovery. "
        "The same check applies to this branch's grid-only linear SM90 expressions after identifying `cbc:32` "
        "with `gridDim.x` under its existing launch-ABI assumption. Other symbolic parameters remain unresolved. "
        "`OK` means the analyzer returned, including partial or unresolved results. "
        "Mapped arguments include failures and missing buffers in their denominator. Buffer completeness is the current "
        "analyzer's conditional coordinate-bound result, not source-rank recovery or a bitvector safety proof.", "",
        "Selected cohorts use the original TVM builds and the recorded handwritten contexts. Each cell lists "
        "**numeric exact / symbolic exact / grid compatible**, with no combined recovery percentage. "
        "The complete breakdown follows.", "",
        "| Cohort | Mapped arguments (current / VINE) | Current | VINE |",
        "|---|---:|---:|---:|",
        *headline(groups), "",
        "| Corpus / toolkit / analyzer / track | Runs | OK | Errors¹ | Timeout | Mapped args | Exact | Conditional | Grid compatible | Over / under | Missing / unresolved² | Complete / buffers | Median / p95 seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, g in groups.items():
        s, state, runtime = g["sizes"], g["status"], g["runtime"]
        lines.append(
            f'| {name} | {g["jobs"]} | {state.get("ok", 0)} | '
            f'{sum(v for k, v in state.items() if k not in ("ok", "timeout"))} | {state.get("timeout", 0)} | '
            f'{g["mapped_arguments"]} | {s.get("exact", 0)} | {s.get("conditional_exact", 0)} | '
            f'{s.get("grid_compatible", 0)} | {s.get("over", 0)} / {s.get("under", 0)} | '
            f'{s.get("missing", 0)} / {sum(s.get(k, 0) for k in ("unresolved", "symbolic", "no_oracle"))} | '
            f'{g["complete_buffers"]} / {g["buffers"]} | {runtime["median_seconds"]:.2f} / {runtime["p95_seconds"]:.2f} |'
        )
    dtype_counts = Counter(t.get("dtype") for r in (oracle_records or {}).get("entries", []) for t in r["oracle"])
    lines += ["", "¹ Includes parse errors, unsupported analysis, and exceptions; details are in `summary.json`. "
              "² Symbolic but unevaluated results and unavailable shape truth are included in unresolved here; "
              "the JSON preserves separate categories.", "",
              "## Dtype accuracy", "",
              "This measures agreement of emitted labels with the model/source oracle, not a soundness proof. "
              "VINE's `Tensor.describe()` falls back to a floating-point type of the inferred element width when "
              "its consumer-based type is unknown. The oracle's mapped argument distribution is "
              + ", ".join(f"{name}: {count}" for name, count in sorted(dtype_counts.items())) + ".", "",
              "| Corpus / toolkit / analyzer / track | Correct | Incorrect | Unknown | Missing |",
              "|---|---:|---:|---:|---:|"]
    for name, g in groups.items():
        counts = g["dtypes"]
        lines.append(f'| {name} | ' + " | ".join(str(counts.get(k, 0)) for k in ("correct", "incorrect", "unknown", "missing")) + " |")
    mismatches = [a for a in manifest["artifacts"] if a["listing_instructions_match"] is False]
    baseline_failures = failures.inventory(manifest, rows, scores)
    oracles = {membership_key(r["case"], r["membership"]): r["oracle"] for r in oracle_records["entries"]} if oracle_records else {}
    latest = {case['id']: case for update in (launch_update, bounds_update, thread_update, row_update, sum_update) if update for case in update['cases']}
    updated_failures = failures.latest(manifest, {'cases': list(latest.values())}, oracles, argument_score)
    lines += ["", *failures.render(baseline_failures, updated_failures)]
    lines += ["", "## Representative paired results", "",
              "One fixed input argument per selected model/kernel is shown, plus both triangular-solve matrices. "
              "Handwritten entries use the recorded context track; other examples use the primary binary track.", "",
              "| Corpus model | Kernel | Argument | Oracle elements | Current | VINE |",
              "|---|---|---|---|---|---|", *examples(manifest, rows)]
    if reproduction:
        lines += ["", "## Historical reproduction", "",
                  "The original evaluator is run unchanged, retaining its first-input, best-kernel and existential-grid "
                  "rules. These model-level counts are not the stricter per-argument benchmark denominator.", "",
                  "| Historical run | Exact | Grid compatible | Approximate | Non-affine | No input kernel |",
                  "|---|---:|---:|---:|---:|---:|"]
        for record in reproduction:
            lines.append(f'| {record["name"]} | ' + " | ".join(
                str(record["counts"].get(k, 0)) for k in ("exact", "grid", "approx", "non-affine", "no-input-kernel")) + " |")
    if regression:
        lines += ["", f'Current analyzer regression suite: **{regression["run"]} tests**, '
                  f'{regression["failures"]} failures, {regression["errors"]} errors, '
                  f'{regression["skipped"]} skips, {regression["seconds"]:.1f} seconds.']
    if performance:
        lines += [
            "", "## Runtime investigation", "",
            "The original 91-test run took 389.9 seconds; this execution took 485.1 seconds. "
            "Analyzer source hashes match the recorded baseline. To investigate the increase, three expensive "
            "entries were timed by phase and their complete proof reports were compared with the recorded outputs. "
            "All three reports and fixed-point iteration counts match exactly.", "",
            "| Entry | Recorded seconds | This run seconds | Lift | Types | Bounds | Iterations |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for entry in performance["entries"]:
            phases = entry["phases"]
            lines.append(
                f'| {entry["entry"]} | {entry["recorded_seconds"]:.1f} | {entry["current_seconds"]:.1f} | '
                f'{phases["lift"]:.2f} | {phases["types"]:.2f} | {phases["bounds"]:.2f} | '
                f'{entry["current_iterations"]} |')
        lines += [
            "",
            "Bounds analysis accounts for more than 97% of these entries' measured time; parsing/lifting and type "
            "recovery do not account for the increase. These measurements ran alongside eight corpus workers, "
            "with two audit workers on a shared Intel i9-13900HX machine. This is not a controlled before/after "
            "code-change comparison, and it does not establish the cause of the remaining cross-run throughput "
            "difference. Historical timing baselines are unchanged. The evaluation reports the actual observed "
            "times and retains the 600-second cap.",
        ]
        control = performance.get("serial_control")
        if control:
            lines += [
                "",
                f'After the corpus workers stopped, the same tiled-GEMM job at nice {control["nice"]} took '
                f'**{control["serial_seconds"]:.1f}s**, compared with {control["concurrent_seconds"]:.1f}s concurrently. '
                f'The proof reports match: **{control["same_shape_report"]}**. '
                "This comparison checks sensitivity to execution load; it does not isolate all causes of the "
                "difference from the historical run.",
            ]
    if profiles:
        lines += [
            "", "## Timeout diagnosis", "",
            "The IREE `Linear-Norm-GELU` reduction is sampled in separate diagnostic processes. "
            "The first window covers initialization; the second starts after 90 seconds of unprofiled execution. "
            "Both sampling windows last 30 seconds and earn no verification credit. Profiling overhead affects "
            "these times, and cumulative entries overlap.", "",
            "| Window | Function | Cumulative seconds | Calls |",
            "|---|---|---:|---:|",
        ]
        wanted = {"phi_aliases", "depends", "transfer", "numeric_reduce", "query", "bound", "Z3_optimize_check"}
        for profile in profiles:
            warmup = profile.get("warmup_seconds", 0)
            for function in profile["top_functions"]:
                if function["function"] in wanted:
                    lines.append(
                        f'| {warmup:g}–{warmup + profile["sample_limit_seconds"]:g}s | '
                        f'`{function["file"]}:{function["line"]} {function["function"]}` | '
                        f'{function["cumulative_seconds"]:.2f} | {function["calls"]} |')
        lines += [
            "",
            "The initial sample exposes repeated graph-reachability walks in `phi_aliases.depends`. "
            "The later sample exposes repeated numerical reductions and bound queries during constraint transfer; "
            "recursive hashing also consumes substantial time. These are concrete costs to investigate in a later "
            "optimization. The samples do not establish which phase dominates the entire 600-second run, and "
            "neither analyzer was changed to close the timeouts.",
        ]
    if oracle_records:
        lines += [
            "", "## Shared binaries and source shapes", "",
            f'The oracle audit retains {len(oracle_records["entries"])} artifact/kernel memberships. '
            f'{len(oracle_records["shared_binary_differences"])} memberships have a different model oracle from '
            "the shared binary's first membership. For example, the same clamp kernel occurs with model inputs "
            "`[2,32]` and `[1,64]`. Both contain 64 elements. Execution is deduplicated, but scoring keeps the "
            "model identities and source shapes separate. Identical kernel bytes cannot establish which of "
            "those source dimensions the host intended.",
        ]
    if policy:
        lines += [
            "", "## VINE main toolchain policy", "",
            f'Additional unchanged source revision: `{policy["revision"]}`. '
            "`src/vine/parser/toolchains.py` selects a producer policy, proposes kernel order, and supplies "
            "cross-kernel parameter-identity tokens. It does not recover tensor dimensions. "
            "`memory_map.Access.tensor_shaped` records thread-index dependence; `elements_read` counts loads "
            "within a recognized region. Neither is an allocation extent.", "",
            "This audit runs the actual detector on canonical disassembly. Producer truth comes from corpus generation, "
            "independent of the adapter. A policy claim is reported as a claim; this audit does not verify launch order "
            "or actual cross-kernel allocation aliases.", "",
            "| Corpus | Actual producer | Selected adapter | Artifacts | Metadata order claimed | Parameter identity claimed |",
            "|---|---|---|---:|---|---|",
        ]
        for group in policy["groups"]:
            lines.append(
                f'| {group["corpus"]}/{group["directory"]} | {group["actual_producer"]} | '
                f'{group["selected_adapter"]} | {group["artifacts"]} | '
                f'{group["metadata_order_claim"]} | {group["parameter_identity_claim"]} |')
        lines += [
            "",
            "The TVM detector accepts `.nv.info`, a per-kernel constant bank, and absence of C++-mangled names. "
            "Those properties also occur in IREE output and the handwritten `extern \"C\"` kernels. "
            "Selecting TVM therefore imports a producer-specific interpretation of symbol order and positional "
            "buffer identity without establishing the producer. Matching a parameter position is not host alias evidence.",
            "",
            "The closer shape-producing comparison on this revision is "
            "`DataflowFacts.contraction_dims` in `src/vine/parser/dataflow_facts.py`. It recovers `(K,N)` "
            "for selected contraction idioms and supports shaped placeholder weights in the ONNX emitter. "
            "This is operation-specific dimension recovery, distinct from per-argument bounds. It is reviewed here "
            "but is not included as a third analyzer in the element-count benchmark.",
            "",
            "That recovery factors immediate load displacements into a one-dimensional float32 lattice. "
            "`N` comes from the strided operand's pitch; `K` comes from taps per pass and, for a counted loop, "
            "a recognized constant trip count. It abstains on wide loads, two-dimensional windows, ambiguous operand "
            "ordering, and unresolved loop counts. The neighboring `load_lattice` fact recovers load-window geometry, "
            "which likewise need not be the full tensor extent. This branch's symbolic GEMM argument bounds address "
            "a broader class of dimension expressions, with substantially greater solver cost.",
        ]
    lines += [
        "", "## Evidence and limits", "",
        f'- {len(mismatches)} supplied listings differ from canonical instruction text; all runs use canonical disassembly. '
        "Formatting and tool-version differences can account for a mismatch; it does not by itself prove different code.",
        "- The primary `binary` track uses code and binary metadata. `context` adds this branch's recorded SM90 ranges. "
        "VINE has no interface for those arbitrary ranges; its context run records them as unused.",
        "- TVM model inputs are mapped through CUDA declarations, counting scalar as well as pointer parameter ordinals. "
        "All mapped external inputs are scored independently. IREE lacks host binding evidence in the supplied corpus: "
        "its recovered buffers and runtime are reported, but model-input shape accuracy is unscored.",
        "- The handwritten oracle comes from the CUDA structs and their indexing. It covers scalar outputs and symbolic "
        "matrix/vector sizes as well as inputs. Fixed-point and coordinate checks remain conditional on this analyzer's "
        "integer interpretation and numerical assumptions.",
        "- Equal allocation element counts do not establish exact touched footprints, and smaller touched footprints can "
        "be legitimate. Over/under classifications describe count differences, not automatically unsoundness.",
        "- Dimensions use different order conventions and may reflect compiler tiling. The main score compares element "
        "counts rather than claiming original model-axis recovery.",
        "- VINE selects its preferred access pattern for each buffer. An exact element count does not establish that "
        "every other access pattern is bounded. VINE also uses launch-bound metadata, or a 1024-thread fallback, "
        "as its thread extent; these are analysis assumptions rather than recovered host launches.",
        "- A 600-second process limit applies independently to each analyzer/kernel/track. Timed-out runs stay in coverage "
        "denominators. Successful-run timing starts inside the worker, including analyzer imports but excluding interpreter "
        "startup and disassembly. Timeout timing includes process startup. Current runs also record lift/type/bounds phases.",
        "", "## Frequent failures", "",
    ]
    material = [a for a in listing_audit if a["kind"] == "instruction_difference"]
    if material:
        lines[-3:-3] = [
            "",
            "The listing audit resolves symbolic branch, call, and return targets before comparing instructions. "
            f'{sum(a["kind"] == "symbolic_targets" for a in listing_audit)} mismatches disappear after that normalization. '
            + " ".join(
                f'`{a["artifact"]}` retains an instruction difference: '
                f'`{a["differences"][0]["supplied"][1]}` versus '
                f'`{a["differences"][0]["canonical"][1]}` in the cubin.'
                for a in material if a["differences"]),
        ]
    failure_counts = Counter()
    for row in rows:
        if row.get("diagnostic"):
            failure_counts[(row["analyzer"], row["diagnostic"].splitlines()[0][:200])] += 1
    for (analyzer, diagnostic), count in failure_counts.most_common(15):
        lines.append(f"- {analyzer}, {count} runs: `{diagnostic.replace('`', chr(39))}`")
    lines += ["", "## Reproduction", "",
              "See the [harness instructions](../research/tensor_shapes/evaluation/README.md). "
              "The [manifest](../research/tensor_shapes/evaluation/results/manifest.json) pins revisions and input/source hashes. "
              "[Results](../research/tensor_shapes/evaluation/results/results.jsonl), "
              "[argument scores](../research/tensor_shapes/evaluation/results/scores.jsonl), and "
              "[aggregate statistics](../research/tensor_shapes/evaluation/results/summary.json) are saved beside it. Raw analyzer output "
              "and logs live in the ignored cache; rerunning resumes completed jobs.", ""]
    text = "\n".join(lines)
    text = text.replace("Current", "nvdisasm-re").replace("current analyzer", "nvdisasm-re analyzer")
    text = text.replace("current / VINE", "nvdisasm-re / find-tensors")
    text = re.sub(r"\bVINE\b(?! corpus| main)", "find-tensors", text)
    text = text.replace("find-tensors `find-tensors`:", "find-tensors:")
    return text.replace("/current/", "/nvdisasm-re/").replace("/vine/", "/find-tensors/").replace("- current,", "- nvdisasm-re,")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--results", default="results.jsonl")
    parser.add_argument("--launch-comparison", type=Path, default=benchmark.DIRECTORY / "launch-comparison/comparison.json")
    parser.add_argument("--bounds-comparison", type=Path, default=benchmark.DIRECTORY / "bounds-comparison/comparison.json")
    parser.add_argument("--thread-comparison", type=Path, default=benchmark.DIRECTORY / "thread-limits-comparison/comparison.json")
    parser.add_argument("--row-comparison", type=Path, default=benchmark.DIRECTORY / "row-comparison/comparison.json")
    parser.add_argument("--sum-comparison", type=Path, default=benchmark.DIRECTORY / "sum-comparison/comparison.json")
    args = parser.parse_args()
    manifest = json.loads((args.output / "manifest.json").read_text())
    rows = [json.loads(line) for line in (args.output / args.results).read_text().splitlines()]
    oracle_path = args.output / "oracles.json"
    oracle_records = json.loads(oracle_path.read_text()) if oracle_path.exists() else None
    if oracle_records is None or oracle_records.get("manifest_sha256") != oracle_audit.manifest_hash(manifest):
        oracle_records = oracle_audit.audit(manifest)
        benchmark.write_json(oracle_path, oracle_records)
    oracles = {membership_key(r["case"], r["membership"]): r["oracle"] for r in oracle_records["entries"]} if oracle_records else {}
    groups, scores = summarize(manifest, rows, oracles)
    listing_audit = audit_listings(manifest)
    (args.output / "listing-audit.json").write_text(json.dumps(listing_audit, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(groups, indent=2) + "\n")
    (args.output / "scores.jsonl").write_text("".join(json.dumps(row) + "\n" for row in scores))
    if args.report:
        reproduction_path = args.output / "historical-reproduction.json"
        regression_path = args.output / "current-regression.json"
        policy_path = args.output / "policy.json"
        performance_path = args.output / "performance-audit.json"
        profiles = [json.loads(p.read_text()) for name in ("timeout-profile.json", "timeout-profile-late.json")
                    if (p := args.output / name).exists()]
        args.report.write_text(render(
            manifest, rows, groups, scores,
            json.loads(reproduction_path.read_text()) if reproduction_path.exists() else (),
            json.loads(regression_path.read_text()) if regression_path.exists() else None,
            listing_audit, json.loads(policy_path.read_text()) if policy_path.exists() else None,
            json.loads(performance_path.read_text()) if performance_path.exists() else None,
            oracle_records, profiles,
            json.loads(args.launch_comparison.read_text()) if args.launch_comparison.exists() else None,
            json.loads(args.bounds_comparison.read_text()) if args.bounds_comparison.exists() else None,
            json.loads(args.thread_comparison.read_text()) if args.thread_comparison.exists() else None,
            json.loads(args.row_comparison.read_text()) if args.row_comparison.exists() else None,
            json.loads(args.sum_comparison.read_text()) if args.sum_comparison.exists() else None))


if __name__ == "__main__":
    main()
