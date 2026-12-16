# Testing notes

Dated findings, design decisions and measurements behind the test harness: why it works the way
it does and what changed when. How to run and write tests (commands, options, suites, shared
cases, GPU fixtures, sampling, evidence, ratchets, caches, prerequisites; never pytest-xdist) is
in [`tests/README.md`](../tests/README.md), which is canonical where the two overlap. What the GPU
established about instruction behavior is in [`docs/hardware-facts.md`](hardware-facts.md).

- [Sampling](#sampling)
- [Shared cases on the GPU](#shared-cases-on-the-gpu)
- [Sharded case consumers](#sharded-case-consumers)
- [Generated shared cases](#generated-shared-cases)
- [Verification evidence and the coverage report](#verification-evidence-and-the-coverage-report)
- [PR coverage comments](#pr-coverage-comments)
- [Ghidra bridge and whole-kernel requests](#ghidra-bridge-and-whole-kernel-requests)
- [Case construction](#case-construction)
- [SM90 GPU runner port](#sm90-gpu-runner-port-2026-10-22)

## Sampling

Three-way verification (2026-10-25, issue #81) separates modifier selection from input sampling.
The shared policy defaults to strength 3 for every opcode and permits per-opcode strength or
exhaustive overrides. A deterministic greedy cover selects only legal complete native/primitive
extensions that adapters can construct. Since 2026-10-26 (#80), adapters may also declare
supported operand rows within partially native forms. Those cases retain native/effect guards;
the class's exhaustive support classification remains partial.
Scheduling/reuse fields were already excluded; memory hints and consistency qualifiers are retained.
Family-local roles let additional neutral variants reuse a minimal input corpus, while value
projections retain full profiles and manual regressions remain independent.

Positive reference forms are stored separately from raw exact-form provenance. The coverage
page and PR comment retain their existing class/form evidence tables, architecture cards,
filters and diagrams. Three-way selection does not add a separate coverage metric to either report.
The [performance measurement](verification-performance-2026-10-25.md) records a 71% reduction
in all-architecture evidence wall time and the increased planning cost.

Caller-controlled input sampling (2026-10-21; mechanism in
[`tests/README.md`](../tests/README.md#sampling)):

- `--sample 0..100` selects shared cases after generation and reference filtering, replacing the
  earlier `Cases.sweep`-based sampling; `Cases.sweep` now enumerates its full domain. Selection is
  local to manual families and generated planned forms, preserving shard independence; duplicate
  forms across the two sources may retain multiple representatives. Reference evidence uses 0%.
- GPU pass records include the percentage and sampling algorithm version; legacy records require
  actual revalidation rather than being relabelled.
- Retained cases always run in full, so retained corpora must stay small: keeping the SM100+ F2FP
  suites whole made them about 149,000 retained cases per language (exhaustive 256-code sweeps ×
  modifier combinations × five operand-source classes), more than the rest of the language's
  shared cases at 0%. `@anchored` suites retain each sweep's anchors on the all-register class
  (about 6,000 F2FP cases on SM100, 8,700 on SM107) and sample the rest, which records its reason
  in `sampled_reasons`.
- Generated adapters select reference-backed input descriptions before encoding/decoding, so
  unselected instructions are never built; lightweight input/reference enumeration still runs
  for the full profile. IMAD immediate aliases and explicit memory adapters retain eager
  classification; selected deferred encodings are checked against their declared form/backend
  eligibility.
- Manual `c.add` cases were still encoded eagerly, which made F2FP's hand-written shard on SM100
  take 35 s (66 of 100 profiled seconds encoding 148,876 cases to keep 6,996) and set each SM100+
  language's evidence wall time. They now keep their fields and are encoded after selection
  (`Cases.encode_words`, now `Cases.complete`), identified by fields rather than words, with forms
  memoized per class and modifier fields (sampling version 3). The shard takes 9 s and SM100's exact evidence 13 s instead
  of 39; at 100% the 1,778,617 hand-written cases are identical to eager encoding.
- Wasted test work (2026-10-22, audited by file with measured costs). Hand-written sweeps computed
  every candidate's reference before sampling discarded about 95% of them (SM100 F2FP: 148,886
  built, 6,996 kept); an expected value may now be `Later(fn, *args)`, computed by `Cases.complete`
  for kept cases only. `encoding.encode` is memoized (85-95% of kept cases repeat a word), per-class
  modifier names and the non-alternate class map are cached, a worker parses its plan once per family
  rather than per shard, and label checks consult the current enum before loading every
  architecture's IR. `-m ghidra`/`-m gpu` no longer lift every CPU case at collection; the manual
  cases' class list for naming Ghidra items is cached on disk per source digest; each worker keeps one
  Ghidra-side process instead of starting one (about 20 s of CPU) per shard. Ghidra cache stamps hash
  only the language's own `sass.ldefs` entry (any newly built language changed every stamp) and
  normalized source and language-output paths, and no longer include the generator or the bridge
  package. Scratch language directories outside the checkout also keep stable stamps. Coverage
  writing is single-pass (296 to 151 CPU-s), generated files are rewritten only when they change (a
  refresh made every `.sla` look stale), and generation caches legality enumeration, cube covers and
  operation costs (9-28% less CPU per language in a fresh process: SM75 90 to 65 s, SM89 187
  to 145 s, SM100 120 to 109 s). Every hand-written case list (300 architecture/lowering/
  family lists), all 20 generated languages and the coverage outputs are byte-identical before
  and after on the original base. The refresh takes about 10.5 minutes instead of 19 on that
  32-core machine. After merging main's explicit runtime primitives and per-scenario GPU
  fingerprints (2026-10-22), no runtime manifest is generated or hashed by Ghidra's cache. GPU
  evidence follows the current probe fingerprints rather than expiring on a source-file digest;
  coverage and evidence are regenerated from the combined tree.

## Shared cases on the GPU

- Shared hardware cases (2026-10-16): `tests/test_cases_on_gpu.py` executes exact-mode
  `emulator_cases` using native cubins, preserving operand bits, register aliases and reference
  outputs. `tests/harness/device_cases.py` batches scalar probes and isolates faults in bounded
  subprocesses; `device_setup.py` binds memory, lanes and runtime windows. Unknown state is an
  error, and model-only cases report explicit reasons. `device_evidence.py` records passes in
  `tests/baseline/gpu_case_passes.json` (per scenario since 2026-10-22, below; observations
  instead since 2026-10-23);
  `tests/evidence.py` credits the tested word directly as `cases/FAMILY`. Records never replace
  execution. Existing whole-kernel fixtures and their evidence remain integration coverage. Sampling
  originally followed `Cases.sweep`; the percentage policy ([Sampling](#sampling)) supersedes it.
- Probe-source digest (2026-10-17): the generator digest first hashed all of `src/sass`,
  `tests/refs` and the harness, so any semantics or reference edit (PR #30's new
  `tests/refs/integer.py` helpers) dropped every family's GPU evidence, FP included. It now hashes
  only the import closure of `device_cases`/`device_setup`/`device_runner` within `sass` and
  `tests` (no `sass.semantics` but `softfloat`, no `tests.cases` or `tests.harness.autocases`),
  plus the target architecture's `src/sass/md/data/SMxx` (`SM89` before the SM90 port); the signature already fixes the inputs and expectations. Records are
  all-or-nothing per family, so adding cases to a family still drops its evidence until a fresh
  GPU run. Both superseded on 2026-10-22 (next item).
- Per-scenario GPU passes (2026-10-22): the closure digest still dropped every record on edits
  that build no probe. f641f09 changed only `sleigh/gen.py`'s immediate printing and a
  fixture-only `gpu.py` request after the H100 run, so all 14 SM90 family records were stale on
  `origin/main` (0 `cases/` classes in the committed evidence), and an agent's `gen.py`/`lifted.py`
  cleanup did the same to both architectures. Adding HADD2 source-modifier cases would likewise
  have dropped all 31,837 fp16 words on SM89. A pass is now `device_evidence.fingerprint(scenario)`:
  the scenario's probe built alone (target word, inputs, setup, scheduling, capture layout, launch
  shape), its hardware expectation and a hash of the comparison code (the F16 NaN lanes until NaNs
  compared bitwise, #49), with no source digest. `record` adds the fingerprints that passed under the
  device string and drops those that failed; scenarios without a result keep theirs. A word is
  `gpu` evidence when every GPU scenario for it in the evidence run's selection has passed, so
  new cases leave only their own words unverified. Store version 4 (`{architectures: {arch:
  {device: [fingerprint]}}}`) was seeded from the v3 records valid under the old rules: all 14
  SM89 families, and all 14 SM90 families, whose signatures and words match `origin/main`'s cases
  and whose recorded digest is that of f641f09's parent (recomputed from its blobs). Fingerprints
  are fewer than scenarios where several build identical probes (f2fp 4,991 for 5,471). SM89
  evidence came out identical (566 `cases/` classes); SM90 recovered 124,530 words, from 141 GPU
  classes (fixtures only) to 599, 595 of them `cases/`. A local int_simd GPU run afterwards
  reproduced its migrated fingerprints byte for byte, and comments added to `gen.py`/`lifted.py`
  left both architectures' verified words unchanged. The
  single-case probe differs from its batched instance only in output and arena offsets; a
  batching fault fails rather than passes.
- GPU memory harness (2026-10-18): `device_setup.memory_binding` sign-extends `Ra_offset` by the
  operand's own width (generic `LD` has a 32-bit offset, not 24) and adds the uniform register to
  the address for every `*_uniform` LD/ST/LDG/STG/LDL/STL/LDS/STS class, not only
  `ld_uniform`/`st_uniform`. A uniform pair is dropped from the case registers only when the
  wrapper rebinds it; shared LDS/STS keep the case's own UR value.
- Warp-context branches (2026-10-19): the GPU warp adapter runs BRA.DIV/.CONV with the branch
  adapter's landing-PC capture; the context's `waiting` mask chooses whether every inactive lane
  exits or every one waits at a `BSSY`/`BSYNC` barrier (`lane_guard(waiting=True)`, joined after
  the observer's capture). The Ghidra bridge compiles its Java helpers with `--release` of the
  running JVM (PATH's `javac` was Java 25, Ghidra's JVM 21) and removes a compile race's losing
  temp directory.

## Sharded case consumers

2026-10-20. With fp32 at about 680,000 cases per language, every consumer that built a language's
cases in one process became the bottleneck: `tests.evidence` (one worker per architecture, then
SM89's `verified_words` rebuilding every family), `test_sweep_policy_and_all_cases_classified`
(SM89 built sampled and exhaustive, serially: tens of minutes) and
`test_retained_adapter_cases_have_reasons` (126 s). All now run `tests.harness.sharded.run` jobs,
with `shards=sharded.manual` where only the manual cases matter (at that time only manual sweeps
depended on `--exhaustive`; the percentage policy now applies to both sources). That required an
order-free GPU signature (sum of per-scenario sha256 digests mod 2^256,
`device_evidence.summary`), since strided shards don't preserve case order, so the records written
before then went stale and needed a GPU re-run. `test_lifted_semantics` parametrizes from its
results (one generation, not a tally pass and then an evaluation), and `test_pcode_semantics` from
the saved plans' classes plus the manual cases. The memory side of the same change is in
[`tests/README.md`](../tests/README.md#cost).

## Generated shared cases

How the planner, plans, profiles and adapters work is in
[`tests/README.md`](../tests/README.md#generated-shared-cases). History, per batch:

- Partial operand rows (2026-10-26, #80): the planner's shared status selection admits partial
  native candidates only for adapters with an explicit operand-row contract. Predicate outputs
  are discarded with PT/UPT where their meaning is unknown, MOV enables the full pixel mask,
  memory pairs/quads use aligned registers, and literal half arithmetic uses ordinary register
  factors or its supported negative-zero move shortcut. Full/minimal input profiles and
  three-way selection apply normally. Failed construction never earns interaction coverage,
  and opaque P-code still fails native/effect guards. Ordinary FLO, VABSDIFF4, partial VIMNMX,
  wide memory/constant and HADD2 widening manual cases were removed; window/descriptor,
  constant-predicate, conversion-boundary, fallback and operation-count regressions remain.
  Shared table fields constrain modifier combinations to their decoded tuples: LD's
  sem/sco/private encoding aliases no longer create impossible independent forms. The strict
  encoder and exact provenance checks remain unchanged.
  `research/partial_form_audit.py` reports every partial native class, its declared operand rows,
  selected partial forms and remaining interaction blockers. The
  [dated audit and performance report](partial-form-planning-2026-10-26.md) records
  the migration, remaining gaps and validation.
- Generated shared cases (2026-10-17): supported ordinary integer forms are owned by
  `tests/autocases.py` and committed per-architecture plans. Named profiles in
  `tests/harness/autocase_profiles.py` preserve edge values and seeded random corpora; adapters
  place operands and calculate independent reference outputs at runtime. A retained manual
  regression supplements generation rather than excluding that form. `@retained(reason)` records
  why special-register, CX-header, p-code-cost or partial/opaque cases remain, and a test checks
  the supported manual cases have reasons. Operations without adapters remain manual. Missing
  architecture plans fail loudly, since silently skipping them would now lose migrated coverage.
- Scalar coverage expansion (2026-10-17): IABS, UMOV, BMSK and fully modelled MOV forms use
  reference-backed adapters. BMSK routes to its existing family and moves ordinary dense/seeded
  inputs into profiles; descriptor bounds, header layouts, special registers and guards remain
  named manual regressions. MOV's 64-bit register-pair cases check the high word, while partial
  pixel-mask behavior remains explicit and unresolved.
- Packed coverage expansion (2026-10-17): VIMNMX and VISET use independent lane references and
  declarative seeded corpora. Fully modelled forms replace ordinary manual sweeps; VIMNMX with
  unresolved predicate outputs retains its PT-only subset, and explicit CX descriptor regressions
  remain manual.
- Three-input packed expansion (2026-10-17): VIADDMNMX and VIMNMX3 use independent
  modular-add/minmax references, preserving their seeded operand rotations in profiles. Every
  supported B-source negation and predicate inversion is expanded from the md. Constant PT and
  explicit CX descriptors remain focused manual regressions.
- Boolean coverage expansion (2026-10-17): LOP3/ULOP3 profiles test every LUT bit with bit-sliced
  A/B/C words (F0/CC/AA per byte), all 256 selectors, POR/PAND, input predicate inversion and
  output aliases. The old selector sweep used input combinations 0..5 only; its original words
  remain a supplemental profile. The reference enumerates bits using the PTX truth-table
  definition and checks the live predicate result.
- Arithmetic/carry expansion (2026-10-17): IADD3/UIADD3, LEA/ULEA and IMAD/UIMAD move ordinary
  seeded sweeps into profiles. References retain negate-zero carry, .X predicate inputs, LEA
  shifted-word selection, IMAD pair addends and older narrow HI carry boundaries. Operand widths
  come from corrected md metadata. IMAD immediate B=0/1 printing aliases receive an explicit
  class/settings check; alternate-only constructors remain reported gaps. Manual tests retain
  constant UPT, aliased-output precedence, costs, special registers and independent literal
  boundary examples.
- Uniform bit adapters (2026-10-17): UBREV/UPOPC/USGXT reuse the independent
  reversal/popcount/sign-extension references and shared bit profiles. These add new coverage; the
  arithmetic migration routes generated cases through the existing carry family. Expanded carry
  and int_alu hardware signatures require new passing GPU runs.
- Floating/predicate expansion (2026-10-17): adapters for FADD/FMUL/FFMA, DADD/DMUL/DFMA,
  FSEL/FMNMX/FMNMX3, FSET/FSETP/UFSETP/DSETP, FCHK/FRND, PLOP3/UPLOP3 and P2R/R2P/UP2UR. FP64
  immediates encode the high word; constants and registers use full pairs. Exact/readable
  references differ for unfused arithmetic, flushing and ordered min/max selection. Initial
  floating profiles own unmodified data sources; source-sign, XORSIGN and FMZ corpora remain
  manual, with explicit counted adapter gaps. Existing dense seeded, exponent-boundary,
  exceptional-result and cost regressions still provide input coverage beyond the generated
  profile. Predicate LUTs check all eight inputs, both outputs and input/output overlap; transfer
  cases check masked preservation and destination aliases. Expanded fp32/fp64/conversions/
  predicates families require fresh hardware passes.
- Floating modifier/uniform follow-up (2026-10-18): FSEL, FRND and FCHK now apply source absolute
  value before negation at the operand width, including negative zero and NaN payloads. FCHK
  ignores those sign bits in its independent exponent test. The original 1,792-pair boundary/seed
  corpus is shared by fixtures and a named profile; the ordinary manual FCHK loop is removed.
  UFADD/UFMUL/UFFMA/UFSEL/UFRND adapters use the appropriate exact/readable formulas, and UFRND is
  routed through conversions. Other FP source-sign, FMZ and XORSIGN gaps remain explicit. HFMA2's
  no-flush spelling `nofmz_hfma2` also occurs in the `fmz` selector of older mixed-source FMUL/FFMA
  forms; the adapter accepts it as an alias of `nofmz` and validates it with the ordinary
  independent arithmetic references.
- Scalar conversion form profiles (2026-10-18): F2I/UF2I, I2F/I2FP/UI2F/UI2FP and F2F use
  independent conversion references for IEEE F16/F32/F64, integer widths, selectors and source
  signs. Selected byte/half inputs carry nonzero filler in the other slices; destinations
  alternate between separate and aliased registers. Floating and integer 64-bit immediates supply
  the high word, unlike full register/constant pairs. Readable F2I truncates and readable F2F
  rounds to nearest; I2F retains its rounding mode. Named eight-value profiles cover ordinary
  forms; an unmodified-register boundary supplement owns the former scalar conversion corpora,
  while literal hardware/encoding anchors remain manual with recorded reasons. BF16/other formats,
  narrow F2I outputs, F2F FTZ and limited conversion runtime fallbacks remain explicit gaps or
  unresolved semantics. No instruction semantics or hardware credits are added by generation.
- Packed half/conversion form profiles (2026-10-18): named form profiles for F2IP/I2IP and
  HADD2/HMUL2/HFMA2/HMNMX2/HSET2/HSETP2. Ordinary half profiles cover lane broadcasts, separate
  packed immediates, constants/CX/uniform sources, predicate combines and destination overlap.
  Mixed formats, source signs, XORSIGN/source-predicate outputs and predicate-controlled RELU
  retain explicit gaps and denser manual regressions. The former F2I/I2F/I2FP/F2F register
  boundary corpora moved into `conversion_boundaries`, including the legacy F2F half-input corpus;
  fixtures reuse the same lists, and ordinary scalar conversion loops are removed.
- Packed binary32/float-pack form profiles (2026-10-18): ordinary FADD2/FMUL2/FFMA2 profiles add
  asymmetric binary32 pairs, lane swaps/broadcasts, NP lane signs, rounding/FTZ, uniform sources
  and pair overlap. F2FP/UF2FP profiles add ordinary F32 PACK_AB/MERGE_C to F16/BF16/E6M9 and TF32
  PACK_B, including rounding, RELU/SATFINITE and preserved-half selection. FP8/FP6/FP4, scaling and
  specialized layouts remain named gaps and dense manual regressions. Manual retention reasons are
  recorded throughout packed FP families.
- Larger generated matrices (2026-10-18): plans keep the version-2 JSON schema, with one form per
  line to reduce generated diff size. New scalar/packed adapter families aggregate unresolved gaps
  by class, preserving counts; modifier-specific semantics still live in the coverage manifest's
  factored table. Case generation and eligibility are unchanged.
- Additional integer profiles (2026-10-18): native VIADD, UVIMNMX, UI2IP and MOV64IUR forms use
  generated shared cases. VIADD reuses the original twelve seeded uniform arithmetic input pairs,
  replacing their manual loop. Uniform min/max checks signed/unsigned packed lanes and both
  predicate values; integer packing checks saturation, preserved C bits and aliased destinations.
  The SM120 SATRELU_ui2ip enum gives SATRELU and RELU the same encoding, so the printed RELU
  spelling includes saturation. Pair moves check both words of 64-bit immediates and
  uniform-register pairs. Packed/saturating VIADD and opaque IADD remain explicit gaps.
- Reduced half-comparison inputs (2026-10-18): HSET2/HSETP2 use the named
  `half_comparison_forms` profile and an audited input-only selection table. Every generated form
  and both lowerings remain. Selected seeds preserve both predicate values, separate/aliased HSET2
  destinations, and the existing reference-level fault distinctions; additional unmasked subnormal
  inputs expose FTZ in 22,080 forms where seed/predicate correlation previously hid it. The
  comparison matrix falls from 4,571,136 to 1,957,914 cases per engine (57.2%). Expected outputs
  still come from independent references at runtime. The table records its numeric corpus and
  fails when stale; regression checks verify fault preservation and deterministic regeneration.
  See `research/shared-case-matrix-audit.md` and regenerate with
  `python -m research.audit_shared_cases OUTPUT.json --write-inputs tests/harness/data/half_comparison_inputs.json`.
  Dense manual exceptional-value cases remain unchanged.
- System and mixed-pair forms (2026-10-18): this 15-opcode batch adds FHADD2/FHMUL2/FHFMA2,
  S2R/CS2R/S2UR, BRA/CALL/RET/EXIT/NOP, LDC/LDCU/ULDC and QSPC. Named profiles describe finite
  mixed-lane inputs, constant bytes/banks/offsets, synthetic special registers, control-flow
  predicates/displacements and mapped address ranges. Expectations come from independent
  references; the mixed numerical helpers are shared with the unchanged dense manual corpus in
  `tests/refs/mixed.py`. Pure instructions retain the strict native p-code assertion. Constant
  loads with ordering require exactly the `sass_memory_order` userop plus one event; NOP requires
  an inspected zero-op body. Structured p-code bounds are emulator assertions and do not change GPU
  expectations or hardware classification. QSPC is classified as primitive in Python; its values
  are checked in Ghidra. Ordinary constant-load and scalar control/register cases move to the
  profiles. Manual aligned 64-bit constant pairs remain because their manifest forms are partially
  native. Masked/cluster QSPC, missing-context failures, physical branch/lane/CTA/query anchors,
  synchronization, kernel termination errors and dense mixed floating-point corpora remain with
  explicit reasons.
- Remaining modeled-operation batch (2026-10-18): `autocase_remaining.py` adds independent memory
  and collective value profiles plus explicit synchronization environment contracts. Memory
  profiles cover signed loads, stores, register aliases, uniform/zero bases, offsets and shared
  strides; generic window boundaries and decoys remain manual. Warp profiles cover active masks,
  both predicate polarities, signed reductions and wide matches. Synchronization checks exercise
  the supplied environment response/event contract; they do not establish scheduler or
  barrier-state-machine correctness. MUFU then had no hardware-specific numerical model: its
  explicit failure contract is testable, but the planner reports a numerical-oracle gap rather
  than treating errors as value coverage (full-width SIN/COS gained the fixed-point reference on
  2026-10-19, [`docs/hardware-facts.md`](hardware-facts.md#mufu)). Generic memory's bounded p-code
  contract explicitly permits window-routing branches while still requiring exactly the named
  memory effects; ordinary pure-native and integer op-count guards stay strict.
- DSETP coverage follow-up (2026-10-19): every comparison, including MIN/MAX, and source
  absolute/negate combinations belong to the generated floating profile for every operand form
  and architecture. Focused FP64 cases retain adjacent-mantissa, signed-zero, subnormal/normal
  boundary, predicate alias/inversion/discard and false-guard checks. SM89 hardware validates all
  5,366 DSETP shared cases.
- FP64 arithmetic source-modifier follow-up (2026-10-19): DADD/DMUL/DFMA source absolute/negate
  combinations belong to the generated floating profile for every operand form and architecture,
  through the existing `source_modifiers` reference (absolute before negation). SM89 hardware
  validates all 64,022 fp64 shared-case scenarios. The seeded manual FP64 corpus stays for its
  denser rounding and cancellation inputs.

## GPU observations instead of pass fingerprints (2026-10-23, #63)

Pass fingerprints hashed the expectation and the comparison code, so any change to how results
are judged expired every recorded pass: #61's bitwise NaN comparison would have taken SM90 GPU
evidence from 599 classes to 141 had the H100 not been available to re-record it. GPU access may
end, so what the GPU returned is now the durable record (`tests/README.md` "Shared-case hardware
evidence"): observations keyed by the probe alone, judged afresh when evidence is built.

The existing passes were converted without a GPU (`research/migrate_gpu_passes.py`, run at #61's
01129e0). A scenario whose current fingerprint had passed was judged by exactly that comparison
against exactly that expectation, so each exactly compared capture held its expected value. Only
captures the comparison tolerated (an FP8 NaN byte, none in the current cases) or skipped (memory
regions after the first) would be unknown. All 128,279 SM89 and 142,822 SM90 current GPU
scenarios matched; the remaining 127,678 and 142,193 fingerprints were main-era ones no current
scenario builds. The same inference at main 60cfa3a, where F16 NaN lanes were still tolerated
(238 SM89 and 241 SM90 scenarios unknown there), added 8,207 and 8,398 observations of probes that
no longer run and conflicted with none. Judged by the new path, the observations verify exactly the
words the fingerprints did (110,870 SM89, 124,530 SM90), every GPU scenario passing. Run on main's
comparison alone, the unknown F16 NaN lanes would have dropped 36 SM89 and 38 SM90 F2FP forms: the
inference must run on the comparison that recorded the passes.

## Committed evidence encoding (2026-10-23)

`processor/SASS/semantics/evidence.json` had grown to 86 MB (49 MB on 2026-10-19), 84.7 MB of it
form rows: 946,597 reference and 229,659 GPU rows, each spelling every modifier label, the GPU rows
almost all repeating reference rows (1,090 of 1,121 classes). `sass.sleigh.modifiers.compact` now
stores each class's labels once per modifier (`labels`) and each form once, as a string of label
indices (one base-36 digit per modifier, at most 17 labels with `null` seen), under the evidence
kinds that ran it (`"gpu+reference"`); `modifiers.expand` restores the `tests/evidence.py` rows (`sass.provenance` expands the class it
looks up).
13.7 MB, lossless over every class (`sass_smXX_evidence.json`, which `sass-coverage` reads, keeps the
expanded rows).

## Verification evidence and the coverage report

Verification evidence per class (2026-10-15) is derived from the tests by `tests/evidence.py` into
`processor/SASS/semantics/evidence.json` (`uv run sass-refresh-coverage`; CI fails when it is
stale) and shown in the coverage report:

- `reference`: emulator cases (`tests/cases`) name the class, checked against `tests/refs`.
- `ptxas`: an annotated `tests/ptx` probe (`// sass: MNEMONIC`) makes ptxas 13.0.88 emit the
  class; this is lowering evidence, not values.
- `gpu` (SM89 and SM90, the architectures with GPU runs): the class is on a GPU fixture kernel's data path, a static slice over md
  register reads/writes (`tests/harness/dataflow.py:expected`) in code order: the backward slice of
  the output stores' data, not following load/store address operands (`Ra*`,
  `memoryDescriptor`), plus the instructions in both the forward slice of the input loads (LDG)
  and the full backward slice. Stores of sliced values carry the slice through memory to later
  loads; a branch on a forward-sliced predicate counts. Address arithmetic is excluded; LDG/STG
  count for every fixture. Only fixtures that passed on the GPU exactly as committed count:
  `pytest -m gpu` records each passing fixture's fingerprint (kernel image, launch, inputs,
  reference outputs) and device in `tests/baseline/gpu_passes.json` and drops failing ones, so
  editing a fixture or its reference removes its G marks until the GPU tests run again (CI rebuilds
  the same cubins from the pinned CUDA 13.0.88 wheels, so it checks fingerprints without a GPU).
  Since relocation metadata was added to kernel images (2026-12-15), fingerprints retain
  executable relocations but exclude debug relocations. Debug metadata must not invalidate
  earlier passes for identical executable code and inputs.
  Limits: straight-line code order (no CFG; the kernels are essentially straight-line) and one
  memory cell. Mnemonic matching of fixture `targets` credited 80 SM89 classes, including address
  arithmetic; the slice credits 119. Shared cases that pass on the GPU (2026-10-16) add
  `cases/FAMILY` evidence ([above](#shared-cases-on-the-gpu)).

Evidence and status per modifier value (2026-10-15). A class fixes only the operand form; its
modifiers (FADD's `ftz`, `rnd`, `sat`; operand flags such as `Ra@negate`) are fields inside it. So
class-level marks overclaimed: one FADD.RN fixture marked FADD "G" though FADD.FTZ.RZ never ran on
hardware, and `f2fp_8b_upconvert__*` counted as native though only `dstfmt=F16` is modelled.

- Forms: `src/sass/sleigh/modifiers.py` defines a class's modifiers (the md modifiers but the
  scheduling hints, and each non-guard operand flag, `set`/`unset`, labelled by the first-defined
  enum member). A **form** is one combination of their values, decoded from an instruction word.
  `tests/evidence.py` records, per class, the forms each kind of evidence ran (`modifiers`: the
  column names; `forms`: {kind: [[label per modifier]]}), from the words themselves, independent
  of how the semantics branch. Full combinations are kept, so FTZ and RZ tested separately do not
  make FTZ+RZ tested.
- Value status: the generator writes each value's status into the manifests (`modifiers`:
  {modifier: {label: status}}), from the static rows `lower.enumerate_rows` produces: the status
  the admitting rows share, `partial` when some are opaque and some not (other modifiers decide;
  F2FP's `relu` is native only with `dstfmt=F16`), `primitive` when native and primitive rows mix.
  Values only illegal rows admit are left out, as are modifiers the encoding doesn't hold. The
  report marks a class `partial` when it has semantics but some of its values are opaque or partial
  (on SM89, 37 of F2FP's 42 classes with semantics; drawn half green, half red, and in the details
  as an "overall" chip coloured in proportion to its values), since the manifest's `native` only
  says some encoding is modelled.
- Combinations: the generator also writes each class's `combinations`: {decides: [modifier],
  table: [[label..., status]], free: n}, the status of every combination of the modifiers that
  decide anything, each entry standing for `free` combinations of the rest. Only legal
  combinations count: the md error conditions that read only modifiers are evaluated on each
  combination (`modifiers.conditions`), so F2FP's `srcfmt=F32` classes, which allow only `dstfmt`
  F16, E6M9 and BF16, no longer count 48 illegal TF32/E5M2/E4M3 combinations as opaque (on SM89
  every F2FP class with semantics is then fully native). Each choice's chip status is derived from
  the same table (`modifiers.value_statuses`), and a choice no legal combination makes is left
  out. Labels are the enum member nvdisasm prints (`BF16`, not the first-defined `E8M7`).
  `modifiers.minimal` drops a modifier whose choices never change the status, so a uniform class
  is one entry (FADD's `fadd__RRR_RR`: native, 256 combinations) and `f2fp_merge_c__RCxR` is six
  (`dstfmt`, 16 each).
- Report cells: each cell shows C (classes) and M (modifier combinations, i.e. complete instruction
  forms; a class without modifiers counts as one) as full+partial/total, compacted (606k, 51.4M)
  with exact counts in the tooltip. A combination is verified only when a test ran exactly it:
  each tested form is looked up in its class's table. Evidence is counted once per class or value
  by its strongest kind, GPU, then ptxas, then reference (ptxas shows which PTX operation a class
  implements, a reference check only agreement with our own model); it is in the tooltips, the
  cards and the explanation box, not the cells. The evidence filter keeps rows with a matching
  cell and dims the others. A worked example (F2F on SM89, pinned to
  `f2f_f64_downconvert__RRR_RRR`: native except `.FTZ`, GPU-tested) heads the page; clicking a
  cell explains it the same way, rendered in the browser from the embedded detail.
- Rendering: `coverage.html` is `src/sass/sleigh/report/index.html` with `report.css` and
  `report.js` inlined; Python only computes the data (the summary's per-opcode counts and the
  per-class detail), and the JavaScript renders the whole page from it, so the grid, cards,
  tooltips, example and explanations share one renderer and one set of numbers. The data is
  embedded as base64 gzip, inflated by the browser's `DecompressionStream`;
  `gzip.compress(mtime=0)` is byte-identical only for the same zlib (uv's Python 3.13 bundles
  1.3.1, locally and in CI), which the CI diff of `coverage.html` relies on.

## PR coverage comments

2026-10-16, revised 2026-10-17, 2026-10-19, 2026-10-25 and 2026-10-26:

- CI compares committed `processor/SASS/semantics/coverage.json` at the PR event's base and head
  SHAs, independently of the generator freshness check. Same-repository PRs get a current bot
  comment with per-architecture opcode totals and changed class/modifier-combination status and
  recorded-evidence counts; fork PRs and pushes skip commenting. Readable variants are omitted.
- Since 2026-10-17 the report leads with what changed: a red caution alert when GPU, ptxas or
  reference evidence falls (each opcode named once, at the strongest level that fell, with how to
  restore GPU passes), a warning when semantic coverage falls, and a per-architecture
  verification-change table; the opcode-coverage table is collapsed when no architecture's
  percentage moved. Every change is colored 🟢 better, 🔴 worse or ⚪ neutral, judging a level by
  its count together with the stronger levels, so a GPU pass demoted to reference is 🔴 for GPU
  and ⚪ for reference; more opaque counts are worse. Regressed opcodes sort first in each
  architecture's details.
- Since 2026-10-25, increasing `none` counts within growth in modeled classes or combinations
  is neutral for evidence trends, with an amber “Semantics grew with gaps in recorded evidence”
  warning and labels in opcode details. Added semantics without checks can be an implementation
  improvement without being labeled a regression in evidence. Drops in existing evidence remain
  red, including when semantics also grow. Removing unevidenced semantics alone does not count as
  adding checks. Warnings report net increases per changed opcode; aggregate counts cannot identify
  which individual forms gained or lost evidence. The comment says “recorded evidence” throughout:
  GPU evidence records passing checks on the architecture where they ran, PTX evidence records
  compilation, and reference evidence records available cases, not current passing test results.
- Since 2026-10-26 the report is organized around the questions a reviewer asks, in order: a
  summary line each for what changed (opcodes with their architectures, consecutive ones as
  ranges such as `SM100–SM120`), implemented semantics, recorded evidence, evidence gaps and what
  needs attention; then a semantics table and an evidence table (one row per opcode and set of
  architectures with identical changes), the evidence gaps under a note that they are not test
  failures, and a numbered "Needs attention" list. Each attention item names the affected classes
  and forms and the next useful check: the GPU run on SM89/SM90, reference cases with `--arch` on
  architectures without a GPU, a `tests/ptx` probe, or the family's lowering tests for weakened
  semantics, with the case family read from `evidence.json`'s GPU sources. The CAUTION/WARNING
  alerts and top-level Sankey diagrams, which read as failures and showed evidence flowing from
  "opaque", were dropped; the diagrams remain in the per-architecture details, the evidence source
  now labelled "no semantics".
- Forms are named from the per-class detail embedded in the committed `coverage.html` (modifier
  values with their combinations by status, evidence kinds and checked combinations), read at both
  SHAs; a form is one modifier value (`ftz=FTZ`, a set flag such as `Ra@negate`; unset flags are the
  default and omitted) summed over the opcode's classes. Without a readable page at either SHA the
  report falls back to counts. Class-level comparison also catches what opcode totals hide: in
  #77, `hfma2__RRI` lost 35 native combinations (now partially native) on every architecture,
  while the old report flagged only SM75 because other HFMA2 classes' gains masked it elsewhere.
- Merged with #88's report changes (2026-10-26): the collapsed guide opens the comment, a link
  to the head's `coverage.html` replaces the badge, the redundant opcode-percentage table is gone,
  and the guide and the weakened-semantics next check note that a counting correction (#88's
  per-domain coverage collector) can lower counts without removing an implementation.
- When the summary alone would exceed the comment limit (#86's evidence redefinition: 48
  opcodes, 129 attention items), the comment keeps the first 25 rows or items of each list and
  points to the `coverage-comment-report` artifact for the rest.
- The PR carries a `coverage` label exactly while coverage differs from the base. When a newer
  report replaces the current comparison, CI posts it first, then edits previous reports into
  closed-by-default “Outdated coverage report” expansions with a superseded notice. Identical
  reports are not reposted, archived comments are ignored, and retries finish archiving without
  duplicating the latest report. Reverting all changes posts a no-change report, archives the
  previous summary, and removes the label, while an unchanged PR gets no initial comment. The
  `coverage-comment-report` artifact contains the full Markdown report when comment details exceed
  the size limit.
- Each report opened with the README's opcode-coverage badge, pinned to the PR head SHA so it showed
  the head's `badge.json` and linked to its `coverage.html` (2026-10-17); since 2026-10-26 it links
  the head's `coverage.html` directly.
- The standard-library helper is `.github/scripts/coverage_comment.py`; its comparison and mocked
  API tests are `tests/test_coverage_comment.py`. Outside CI,
  `python3 .github/scripts/coverage_comment.py local [REV]` prints the same report comparing `REV`
  (default `HEAD`) with the working tree's `coverage.json` and `coverage.html`, without the report or CI link
  (2026-10-19; the `sass-opcode-coverage` skill uses it for before/after).

## Python CI timing (2026-11-20)

The SM89 or SM90 Python job finished last in four sampled CI runs. Its pytest
step took 28–44 minutes. On the same commit, the SM89 PR job started about
17 minutes later than its counterpart relative to workflow start and spent
another 16 minutes in pytest. The two jobs used different Ubuntu 24.04 image
builds, and the historical logs do not record which compiler was invoked.
The Python job now reports the actual C++ compiler, CPU model and slowest
pytest durations.
[PR job](https://github.com/edmcman/nvdisasm-re/actions/runs/44770492689/job/136406809012)
· [Push job](https://github.com/edmcman/nvdisasm-re/actions/runs/44770454230/job/136406602507)

The default Python suite includes native kernel checks in the barrier and
matrix modules. Each distinct kernel builds a C++ shared library on first use,
and the sampled Python CI jobs started with an empty emulator cache. In a focused local
SM89 run with GCC 11.4 and a fresh cache, those two modules took 10:30, including
7:14 across 149 compiler invocations. The first schedule for each fixture set
paid the compilation cost and later schedules reused the same libraries.
The same tests took 3:11 with a warm cache and zero compiler invocations.
Both runs passed the same 96 tests. The matrix operand-control tests still
evaluate complete numerical profiles on the warm run.
The workflow now restores `.cache/emulate` by runner platform, SASS architecture,
and compiler fingerprint so subsequent runs can reuse matching libraries.

## Ghidra tests in CI (2026-10-22)

- The `ghidra-tests` job (`.github/workflows/ci.yml`) runs `pytest -m ghidra --arch SMxx --fp all`
  once per architecture, each building only its two languages (`sass-build-languages SMxx`): capped
  at `-Xmx4g`, they fit a standard runner. Ghidra's zip and `.cache/ghidra` results are
  cached between runs. `test_coverage` is deselected; the coverage check runs elsewhere.
- Fresh runners exposed a launcher race: concurrent first `support/sleigh` launches failed to save
  the JDK path (`docs/sleigh.md`), so `sass-build-languages` launches it once before compiling.

## Ghidra bridge and whole-kernel requests

- `sass.ghidra_bridge` is the only path to `ghidra_emulate.py`/`ghidra_decode.py`; Ghidra tests run
  all selected languages concurrently, and `emulate_sharded` (`test_pcode_semantics`,
  `test_fixtures_emulated`) also splits each language's batch into chunks so up to 24 JVMs stay
  busy. `tests/harness/selection.require_languages` fails on a stale `.sla` instead of letting
  concurrent Ghidra processes recompile it.
- In-process callers (no subprocess per batch) start the JVM themselves and use
  `ghidra_decode.describe` and `ghidra_emulate.session(ldefs, language)`, a request handler; kernel
  requests with `kernel.trace` also return each step's register writes for the first
  `kernel.trace_threads` threads. `launch.kernel_request` builds a whole-kernel request from
  `cubin.kernel_image` metadata.
- Result cache (2026-10-14): Ghidra results are cached per request in `.cache/ghidra/`, keyed by
  the language's `.sla`, specs and manifest, every `src/sass` source and the Ghidra install;
  editing only tests reuses them. Since 2026-10-21 the key is the sources the program imports
  minus generator-only modules (`ghidra_bridge.GENERATORS`: families, operations, operands,
  lowering, build), which reach Ghidra only through the hashed `.sla`/manifest: measured over
  control/mufu/threads requests and samples of every family, the emulator loads 15 to 17 sass
  modules and no generator, and `test_ghidra_bridge` guards that. The key previously also missed
  `ghidra_decode.py`, which the emulator imports as a sibling script module. The launch layout
  (`sass.launch`: `LAUNCH_LAYOUT`, `WINDOWS`, `kernel_request`) lives outside `ghidra_bridge`
  because the GPU pass records' generator digest covered it: in the bridge package, every
  cache-code edit invalidated all GPU evidence (no source digest since 2026-10-22).
- Stale `.sla` after a coverage refresh (2026-10-21): `sass-refresh-coverage` (and
  `sass.sleigh.build --generate-only`) rewrite every `.slaspec` even when the text is unchanged,
  and `require_languages` compares modification times, so afterwards every Ghidra test fails setup
  with "`.sla` is missing or stale" until `sass-build-languages` recompiles (1.5 minutes for all
  languages; the `.sla` bytes come out identical).
- Launch constants (2026-10-15, nvcc 13.0 probe kernels each reading one of blockDim.x/y/z or
  using a local stack, per architecture): SM75-SM90 read blockDim from `c[0x0][0x0]`-`0x8` and the
  local stack base from `0x28`; SM100/SM103/SM110 (decoded as SM101)/SM120 use `0x360`-`0x368` and
  `0x37c`. `0x118` (SM80-SM89), `0x208` (SM90) and `0x358` (SM100+) hold the global memory
  descriptor; parameters start at `0x160`, `0x210` and `0x380`. SM107 has no nvcc 13 target, so it
  is not in `LAUNCH_LAYOUT`, and `kernel_request` refuses it rather than seed the wrong words. Since
  descriptors were modelled (2026-10-15), whole-kernel emulation of nvcc output gets through
  `desc[URx][Ra.64]` accesses: a scratch `out[i] = in[i] * 3 + blockDim.x` kernel gave the
  expected outputs on SM89, SM90, SM100 and SM120. The default descriptors stay 0 in bank 0. SM87's
  prologue needs BMOV barrier state from the environment.
- Grid dimensions (2026-11-03): `nice uv run python research/launch_constants.py`
  compiles six independent scalar `blockDim`/`gridDim` probe kernels per supported
  target. SM75/SM80/SM86/SM89/SM90 read grid dimensions from `0xc/0x10/0x14`;
  SM100/SM101/SM103/SM120 use `0x370/0x374/0x378`. nvcc calls the SM101
  machine-description target `sm_110`. SM90 prints the zero bank offset as `[RZ]`.
  `launch.GRID_LAYOUT` packs these fields, and processor specs label them `gridDim_x/y/z`.
  The SM107 launch-layout limitation remains.
- Concurrent cold decode-cache loads (2026-11-03): native compiler threads can call
  `ir.load` for the same architecture before its in-process cache is populated.
  PID-only temporary filenames collided between those writers. Cache writes now
  use a unique temporary directory per writer and atomically replace the snapshot;
  pruning retains the current key, including snapshots another writer just published.
  `test_decode_cache.py` forces eight writers to finish writing before any rename.
- Multidimensional scheduler validation (2026-11-03): coordinate fixtures compare
  block-major, X-fastest ordering against independently enumerated coordinates,
  with unit axes, multiple blocks and 2D/3D blocks. Cooperative fixtures cover block
  sizes 1/17/33/45, partial ballots, valid-source shuffles, WARPSYNC, block barriers
  and per-block shared memory. SM90's `WARPSYNC.ALL` modifier is implicit in its
  machine-description format, so `sync_form` must recognize it even without an
  `all` entry in the decoded environment. Scalar legacy requests keep their shape
  and permit truncated final emulator blocks.
- One scheduler, two engines (2026-10-23): `ghidra_emulate.run_kernel`'s scheduling moved
  unchanged into `sass.emulate.schedule` (seeding, lowest-PC warp turns, BAR.SYNC and WARPSYNC
  holds, collectives' warp context, step limit, every error message, the response). Ghidra lanes
  and the lifted semantics' lanes (`sass.emulate.reference`: `lifter.lift` per PC +
  `evaluate.apply`, the in-place `execute`) both run under it, so whole kernels need no Ghidra.
  `c.kernel` cases now also run in `test_lifted_semantics`. A one-time parity check (2026-10-23)
  compared both engines' whole responses on every SM89/SM90 fixture, including the first 64
  threads' traced writes (opaque errors by pcodeop, since Ghidra names its arguments and Python the
  lifter's reason): all 2032 matched (7 minutes), as did the native engine's (`docs/emulation.md`).
  Before #61 (the hardware NaN rule, #49), 16 differed by NaN results of FP arithmetic: the IR
  returned IEEE +qNaN, the exact lowering the host's -qNaN, and the GPU neither. The only other
  difference was Ghidra 12.1.4's minimum-subnormal underflow (section 3 of `docs/semantics.md`),
  where Python's output is the hardware reference and the fixtures already excuse Ghidra's. The
  check is not a test: both engines are judged against the same references on every instruction
  (the shared cases) and kernel (the fixtures), now bitwise, and its extra reach (step counts and
  interleaving) cost tens of minutes per CI job on SM89/SM90.
- Inherent engine differences: p-code inspection (`__native`, `__max_ops`, `pcode_ops`) is
  Ghidra-only; an instruction's `text` comes from SLEIGH on Ghidra and from pydecode in Python
  (kernel traces use pydecode on both); Ghidra observes any SLEIGH register, the lifted harness
  R/UR/P/UP and seeded SR; trace writes are p-code register outputs on Ghidra and lifted write
  locations in Python (identical on every fixture so far); a non-cooperative thread still has no
  warp context on either, so its collectives fail rather than act as a lone lane.

## Case construction

- Op-count samples (`synth.synthetic(..., legal=True)`) are md-legal words: up to 256 redraws use
  aligned low registers (UR0-UR63 on SM100+ are the only in-range uniform registers in 8-bit
  fields) or the zero register (HADD2.F32 requires `-RZ`).
- Operand flags (`Rc@negate`, `Sb@invert`) are not keys of `k.operand_types`; ask
  `tests.harness.case.flagged(k, name, flag)`, which reads them from the md format (2026-10-17).
  Five case checks spelled `"Rc@negate" in k.operand_types` were always false, so IDP's negated
  accumulator and the integer ALU's inverted sources had no cases until then; with them, all pass
  on SM89.
- Pseudo print forms (`IMAD.MOV`/`IADD`/`SHL`, alternate classes with the base class's constraint
  bits) are accepted by the permissive encoder: a case on `imad__RsIR_RIR` with B = 0 or 1 is the
  same instruction and also evidences `imad_pseudo__RsIR_RIR` (2026-10-17).

## SM90 GPU runner port (2026-10-22)

Both native shared-case probes and compiled/patched whole-kernel fixtures target SM89
or SM90 explicitly. GPU pytest collection detects device ordinal 0; an explicit
`--arch` must include its architecture. CPU-only selection retains the SM89 default.
`tests.probe --arch` and `tests.observe --arch` likewise validate the requested target
against the actual device. Workers carry the architecture in the serialized probe,
validate the device before loading a module, and decode/encode every wrapper for it.

Launch parameters use the assembler profile (SM89 0x160; SM90 0x210); the global
descriptor is at 0x118 or 0x208. The local-stack word stays at 0x28, and SM90 generic
shared addressing uses a zero low word with SR_SWINHI. Bindless CX headers use the
shared `launch.cx_layout`: SM89 has a 45-bit address in 16-byte units, SM90 a 51-bit
address in 64-byte units. Both size fields count 16-byte units. Boundary fixtures use
the representable size range for their target rather than truncating SM89 header bits.

Compiler wrapper patch sites are decoded and checked instead of fixed file offsets.
The SM90 carry wrapper interleaves one output-address IMAD.WIDE among the reserved
BARs; it is validated and hoisted ahead of the contiguous patch slots before those
slots can overwrite R11 (the thread index). CX and scalar wrappers account for
SM90 register/form changes. Relocated vote setup drains scoreboards and uses
WAIT15_END_GROUP, preserving the predicate producer/consumer dependency.

GPU evidence files partition records under `architectures`; old unpartitioned records
are interpreted as SM89 only. A run replaces only the selected architecture/families.
Source hashes include the target md, and shared-case signatures include architecture;
old hashes may become stale after the port. The 1,462 captured inputs per MUFU operation also match on Hopper (2026-10-22);
the fixtures run on both architectures, with independent pass records. Hardware passes are never inferred
from successful case generation or Ghidra emulation.


### SM90 port verification (2026-10-22)

The port was verified on two machines; GPU pass records are partitioned by architecture, and
SM89 records were not transferred to SM90.

On the H100 NVL (SM90, device 0): the full legacy path plus native cubin smoke test passed (1,025
tests). The full shared GPU run passed (603 tests, 76 skipped) before the final HFMA2.MMA
extension. After that extension, the FP16 hardware run passed (244 tests, 52,387 shared
scenarios); the restored original integer SIMD corpus passed (37 tests, 458 scenarios). All 1,462
original captured inputs for each of the ten MUFU operations matched the SM89 observations. The
focused all-architecture FP16 CPU and family-lowering run passed 621 tests and found one
readable-reference failure; after correcting its fused versus unfused expectation, the SM90
readable rerun passed all 43 tests (49,051 selected cases).

On the RTX 4070 Laptop (SM89), after two fixes found there (WARPSYNC scheduling in the cooperative
emulator, `docs/semantics.md`; folding SM90's `convertFloatType` half immediates, which made the
HFMA2.MMA constant move 22 run-time operations instead of one COPY):

- CPU suite, all architectures and lowerings: 11,271 passed (2,221,415 lifted cases).
- All 20 languages built; Ghidra on every architecture and lowering passed: SM89/SM90 5,238 tests
  (537,557 cases, including the nine SM90 divergent-thread fixtures that needed WARPSYNC), the
  other eight architectures 8,987 tests (1,692,134 cases).
- P-code op-count baselines changed only where expected and were accepted: immediate forms of
  HMNMX2/HMUL2/HSET2/HSETP2 and the F2F upconversions shrink on SM80+ (their immediate's NaN tests
  are now folded), HFMA2.MMA RRR becomes native FP16 arithmetic on SM90, and VIADDMNMX gains its
  per-lane negation on SM90/SM100/SM103.
- SM89 GPU: 1,602 passed, 77 skipped; the SM89 pass records were re-recorded with this harness.
- Coverage and evidence were refreshed (`sass-refresh-coverage`).

No comparison tolerance was weakened. BF16/FMZ/RELU and other unimplemented MMA arithmetic forms
keep the opaque fallback.

## NaN comparison policy (2026-10-22, issue #49)

NaN results are compared bit for bit everywhere: emulator and Ghidra cases, GPU shared cases and
scalar fixtures. Before, the GPU accepted any F16 NaN for HADD2/HMUL2/HFMA2 and F2FP F16
(`half_nan_equal`, `same_halves`), scalar fixtures' emulator check accepted any F32/F64 NaN, and the
FP32/FP64/FP16 sweeps and autocases skipped NaN results, because the semantics returned softfloat's
generic NaNs rather than the GPU's. The SM89 probes behind `hardware-facts.md` "Arithmetic NaN
results" fixed every NaN bit; the semantics now produce them (`semantics.md` section 3) and the
generators compute expectations with `refs.float.rounded`, so NaN results create evidence. The one
remaining NaN-class check, `__fp8_nan`, covers SM100+ FP8 downconversion, which has no hardware here.

## Definition discovery and selector widths (2026-10-27)

PR #98's expanded all-architecture discovery exposed an order-dependent label test:
`test_fixed_point_and_lane_choice_labels` passed a 3-bit S2_6 source-format constant,
while the lifter registers that choice as an 8-bit constant. Defined operators require
their fixed expression arguments to agree, including widths. The test now uses the
lifter's 8-bit selector and first lifts a scaled S2_6 instruction, so the registration
conflict is exercised even when this test runs alone.
## Half modifier planning and generation timing (2026-11-02)

The SM89 half request suite adds explicit form anchors before constrained
three-way planning. Three-way coverage guarantees each legal combination of
three modifiers, but does not guarantee the entire conjunction used by an
HFMA2 literal move. Its required conjunction is now an explicit anchor.
Anchors use each architecture's enum labels; SM75 has no BF16 arithmetic
label, and MMA's default no-flush spelling differs across architectures.
SM107's pure-half HMUL2 format decodes to `F16_V2`, so the adapter accepts
that normalized label as well as its `F16x2.F16x2.F16x2` spelling.
The initial request audit checked each complete target form against both the shared
SM89 plan and its reference-backed GPU evidence. Discovery coverage alone
did not satisfy this check. Explicit anchors retained the requested FTZ
swizzle/sign combinations, comparison/min/max constant forms, HMUL2 flush
modes and the guarded HSETP2 alias form.
The final audit adds 113 SM89 anchors (451 total in the new adapter), but
only 40 net planned forms: 17,585 to 17,625. Constrained replanning selects
1,528 new forms and removes 1,488; the exhaustive follow-up verifies every
input of all 1,528 new forms.

The new SM75 HADD2 FTZ rows exposed a generator performance bug. Some rows
leave irrelevant modifiers unasked. `determining_keys` inferred mandatory
keys only from rows asking every key, then searched thousands of subsets
for these partial rows. A key is also mandatory when removing it from the
complete key set makes two partial rows indistinguishable. Checking that
condition preserves the chosen minimum key set and skips the needless search.
The captured 13-row, 13-key cases fell from about 0.3 seconds to under
1 millisecond; the six mandatory keys were unchanged.

Sequential full manifest comparisons used all ten architectures, both FP
modes, detailed coverage and the default 20 workers, under `nice`. The
unchanged `101d313` archive took 59.82 seconds; the expanded half semantics
took 172.72 seconds before the search fix and 62.94 seconds after it.
All 40 specs/manifests were byte-identical before and after the search fix.
The last timing included the lightweight 9-second anchor checks on another
core. A separate SM100 exact comparison took 23.00 seconds unchanged and
20.33 seconds with the expanded semantics: one architecture alone did not
expose the SM75 regression. The initial two-minute estimate did not measure
the full job and should not be used as a baseline.

The shared-expression prototype exposed a second repeated-work cost: the Python
evaluator expanded the same immutable BF16 expression for every input. An
`uvx py-spy dump` of the final regression loop identified `bitvec.lowered`
and `fpformat.fused_parts` as the active stack. Evaluation now caches at most
128 expanded expressions; state reads and numerical results are still evaluated
afresh. On 512 identical BF16 inputs, uncached expansion took 1.468 seconds
and cached expansion 0.076 seconds, with identical output hashes. The focused
55-test run took 13.49 seconds, compared with 69.54 seconds before caching
while language builds were also running. Those suite timings have different
contention and are not an isolated speedup measurement.

A separate unchanged-domain comparison used 748 SM89 I2F/FRND forms from
`101d313`, sample 0%, and the same frozen cases for evidence aggregation.
Generation took 2.755 seconds in the archive and 2.310 seconds in the current
checkout; request hashes matched. Median evidence aggregation took 0.00437
and 0.00198 seconds, respectively, with matching result hashes. Other
validation jobs were running, so these are checks for a large regression,
not whole-refresh timing estimates. Expanded half domains deliberately do
more work and are excluded from this identical-input comparison.

The final all-architecture refresh completed in about four minutes after the
validation jobs finished. The refreshed report has no hardware disagreements.
All ten request-form audits and the two coverage checks pass (12 tests,
11.67 seconds); they require each requested SM89 form to have shared GPU
evidence. The final anchor checks passed 952 Python tests across architectures
and FP modes, and 396 SM89 Ghidra tests across exact/readable modes.
The regenerated half cases also pass all 132 SM89 native C++ tests across
both FP modes (31.81 seconds).
An isolated run of the two new regression modules, `test_half_evidence.py`
and `test_modifier_merging.py`, passed 58 tests in 15.43 seconds. This measures
their standalone cost, excluding the expanded shared domains. Comparable
before/after wall times for the complete Python, Ghidra, native and GPU
suites were not collected; the recorded totals are not incremental costs.

A final sequential pipeline comparison used the complete tracked archive of
`101d313387451b7fdafddba05d2e50cf734d3ed1` and the final checkout, each with
its own manifests, plans, references and stored GPU observations. Both used
the same Python interpreter, warm machine-description/oracle cache,
`PYTHON_CPU_COUNT=20`, `PYTHONHASHSEED=0`, isolated outputs and `nice`.
Generation, case streaming and evidence used 20 workers; planning used ten
workers; compilation used eight compilers with the existing 4 GiB heap cap.
These are single paired wall-time measurements across all ten architectures
and both FP modes, with all families and the default 0% sweep sample.

| Phase | Unchanged | Final | Added |
|---|---:|---:|---:|
| SLEIGH generation and detailed manifests | 55.96 s | 62.84 s | 6.87 s |
| Autocase planning | 73.68 s | 97.77 s | 24.09 s |
| Shared case generation | 99.67 s | 122.12 s | 22.46 s |
| Evidence, including shared case generation | 136.35 s | 171.79 s | 35.44 s |
| SLEIGH compilation | 36.58 s | 38.47 s | 1.89 s |
| Coverage report rendering | 15.44 s | 15.73 s | 0.29 s |
| Refresh stages: generation + evidence + report | 207.76 s | 250.36 s | 42.60 s |

The refresh row sums separately measured stages; it excludes wrapper overhead.
Case generation is already inside evidence, so those two rows must not be
added together. Evidence checks stored GPU observations; these timings do not
include launching new GPU tests. All ten regenerated plans matched their
revision's saved plans, and all 20 languages compiled successfully.
Failed benchmark setup attempts were discarded.

Planned forms increased from 143,241 to 147,331, and coverage requirements
from 1,774,892 to 1,834,054. Selected shared cases increased from 735,481 to
766,875; all 31,394 added cases belong to `fp16`, whose count rose from
143,975 to 175,369. Representative exhaustive input matrices also enlarge
the candidate domains traversed before sampling, so selected-case growth
alone does not measure the extra generation work. Reference evidence,
including generation, adds 25.06 seconds; checks of stored SM89/SM90 GPU
observations add 10.40 seconds.

A five-second `uvx py-spy record` of the current SM89 planning worker captured
499 samples without errors. The greedy coverage selector's `next` accounted
for about 52% of sampled leaf time. This identifies the active planning
hotspot, but does not attribute the entire before/after difference to it.
The raw timings, per-phase metadata and benchmark scripts are retained locally
in `.cache/half-pipeline-timings-2026-11-02/`; the planning profile is
`.cache/half-pipeline-current-plan-SM89.speedscope.json`.

The subsequent user review released 160 of the 451 SM89 anchor specifications:
all 149 min/max anchors and 11 arithmetic controls or redundant sign/broadcast
variants. At that stage, the remaining 291 comprised 26 arithmetic/conversion anchors and
265 comparison anchors still awaiting review. Replanning reduces the ten
architectures' total from 147,331 to 146,370 forms and SM89 from 17,625 to
17,478. Requirement, covered and blocked counts are unchanged on every
architecture. The run took 94.84 seconds; this is not an isolated timing
comparison with the earlier run.

Selected shared cases after the reduction total 764,953, of which 173,447
belong to `fp16`: 1,922 fewer than before review and 29,472 more than the
unchanged revision. Predicate comparisons still account for 25,464 of the
added cases, value comparisons for 2,384, min/max for 334 and arithmetic/
widening for 1,290. The comparison anchors had not yet been reviewed.
The reduction passed 186 adapter/planner/regression tests, 896 all-architecture
lifted tests over 173,389 scenarios, and 264 SM89 Ghidra/native tests; Ghidra
checked 19,047 exact/readable scenarios. Default SM89 GPU validation passed
10,223 hardware scenarios, with one intentional emulator-only error assertion.
These execution totals are validation results, not incremental timing
measurements. The final half-regression and refreshed-coverage checks passed
59 tests in 33.21 seconds; the refreshed hardware verdicts contain no
disagreements.

Broadcast and sign operations decompose before min/max, with predicate inversion
handled separately. The regression audit now checks F16 source/sign operations,
each broadcast and each predicate-inversion setting separately, instead of
requiring the entire fixed cross-product. Original requested complete forms are
still generated and re-judged against their stored reference-backed GPU
observations; they are not automatically credited as current planned evidence.
That intermediate audit required surviving SM89 anchors to remain in the shared
plan and have GPU evidence. It restricted metadata lookups to eligible,
plannable half/F2I forms, preserving synthetic-row and wholly opaque-row handling.

An anchor guarantees a complete modifier form, not its numerical inputs.
`-RZ` scenarios need an architectural zero-register operand: adding negative
zero preserves a negative-zero value where adding positive zero does not under
RN. Flushing-order witnesses need normal inputs whose exact result is just below
minimum normal but rounds up to it without flushing. These are input/operand
regressions; their necessity does not establish a need to anchor every surrounding
modifier combination. The per-specification review is retained locally in
`.cache/half-anchor-review-2026-11-02.json`.

### Focused request regressions (2026-11-02)

The request-by-request review subsequently replaced all 451 original SM89
anchor specifications with focused autocase input profiles. There are no
remaining request-specific planner anchors. `autocase_half_requests` generates
the retained scenarios through the ordinary packed/conversion adapters once
per architecture and FP mode, independently of the modifier plan. The default
stream keeps every applicable focused scenario; readable exclusions retain
their documented approximation contract.

| Request | Declared SM89 checks |
|---|---:|
| R1 NaN widening | 40 |
| R2 ordinary FTZ | 30 |
| R3 MMA FTZ/SAT/RELU and HMUL2 FMZ | 74 |
| R4 min/max predicates and finite source modifiers | 114 |
| R6 rounding, zeros and unary `-RZ` | 39 |
| R7 ordinary literal move | 14 |
| R8 constant-bank sign/broadcast operands | 36 |
| R9 aliases and independent false guard | 15 |
| R10 exact half-to-integer conversion | 42 |
| R12 BF16 FMA/RELU | 144 |

The 548 declared checks deduplicate to 545 exact SM89 scenarios. R4 comprises
60 exceptional/predicate checks and 54 finite source-modifier checks. These
counts describe the focused inputs, not new modifier requirements or net case
growth. Source kinds and classes absent on an architecture are omitted.

Routine modifier generation no longer constructs the V16 pair/triple or BF16
matrices, or appends the request-specific rounding/unary/alias vectors to every
planned form. Full matrices remain available at 100% sampling and through
expectation-free discovery. The independent-false HSETP2 guard is now two
focused scenarios rather than an additional sampling floor on every form.
BF16 remains a format-selector value in the ordinary three-way plan.

All ten plans retain identical requirement, covered and blocked counts.
Planning took 80.04 seconds; this is not a new paired timing comparison.
The plans contain 144,665 forms, including 17,284 on SM89. Validation passed
3,046 lifted tests over 224,248 scenarios across the affected half/conversion
families, all architectures and both modes; 804 SM89 Ghidra/native tests, with
25,561 Ghidra scenarios; and 13,184 default SM89 hardware scenarios. The GPU
selection also contains 326 existing emulator-only cases: 324 driver-owned
launch-constant cases and two error assertions.

An isolated comparison against unchanged revision `101d313`, with the same
warm caches, 20 workers, all ten architectures and both modes, measured:

| Phase | Unchanged | Focused profiles | Added time |
|---|---:|---:|---:|
| Default shared-case generation | 94.20 s | 96.46 s | 2.26 s |
| Evidence generation, including shared cases | 133.39 s | 135.99 s | 2.59 s |

These phases overlap in work and must not be added together. The default
selection contains 747,838 cases versus 735,481 unchanged, an increase of
12,357 (1.68%). Half cases are 155,492 versus 143,975; conversion cases are
68,830 versus 67,990. Before the focused review, the selection contained
766,875 cases and the paired increases were 22.46 and 35.44 seconds.
The revised evidence phase spends 3.53 additional seconds checking retained
SM89 observations; reference evidence including generation took 0.61 seconds
less and SM90 checks took 0.25 seconds less. This accounts for the remaining
cost without attributing ordinary timing variation to a speedup.
Raw timings and isolated outputs are in `.cache/half-focused-pipeline/`.

The final `sass-refresh-coverage` completed successfully. Its 747,838
reference-backed cases match the isolated count; semantic class/status and
opcode counts remain unchanged across all twenty languages. SM89 verdicts
contain 9,245 passing half scenarios and 3,939 passing conversion scenarios,
with no recorded hardware disagreements. The final adapter, request audit,
modifier and coverage consistency checks passed 181 tests in 29.17 seconds.

### Dense BF16 HMMA validation (2026-11-04)

The integrated source suite passes 575 tests in 452 seconds, including all
architecture planning-policy checks, matrix arithmetic and cooperative
round-robin/reverse/seeded fixtures, definition grammar and real parameter
expansions. Definition discovery takes 303 seconds. A same-machine run against
pushed pre-BF16 commit `524b38c` takes 237 seconds, so the dated 111-second
discovery record is not the current baseline.

The SM89 exact matrix discovery shard grows from 4,612 cases and 300 distinct
instruction words (12.1 seconds) to 5,892 cases and 620 words (19.7 seconds).
BF16 adds eight supported selector forms; legal source-overlap placements more
than double the distinct matrix words. A separate same-word comparison of
existing F16/TF32 lifting and parameter expansion finds no slowdown. The added
coverage explains the extra discovery work; no timing regression is hidden by
replacing an old baseline.

Final exact/readable Ghidra matrix validation passes 106 tests and 99,880 shared
cases over ten architectures in 408 seconds. All twenty reviewed P-code
operation-count baselines pass. The retained YOLO replay passes 249 launches
with 470 complete captured-region comparisons, leaves 65 launches blocked, and
finds no mismatches. Hardware verification covers 5,892 SM89 shared cases and
twelve whole-warp fixtures; other architectures' tensor arithmetic remains
specification/paper inference.

### CI architecture selection (2026-11-05)

Six Python jobs on PR #119's `e925a82` hit the 60-minute limit. SM89's log
shows 1,274 seconds between the start and completion of the definition test
group, which discovered every architecture and both lowering modes inside
each architecture job. Barrier and cooperative runtime tests also repeated
their full architecture domains.

Explicit `--arch` selection now limits definition discovery and the barrier,
async, cache and matrix runtime modules. SM89-only matrix checks expose their
architecture as a parameter so they can be excluded from other jobs.
Unqualified discovery still covers twenty variants; the CI matrix and
`--arch all --fp all` retain complete architecture coverage. The timeout is
unchanged. The focused SM89 suite passes 128 tests with 173 architecture
skips; default/subset discovery contracts and selected matrix execution pass
separately. Fresh CI results must establish whether every job finishes.

### Ordered semantics CI contracts (2026-11-07)

PR #119's first ordered-IR CI run exposed stale generated plans and retained
P-code expectations. Regenerating all ten architecture plans changes 1,036
`native` classifications from false to true; the selected forms, profiles,
settings and selection policy are identical.

P-code checks for decoupled instructions require exactly one named deferred
barrier wait, in addition to each instruction's declared effects. Cache
operation bounds account for that wait even when the profile is generated
without a native-only check. Retained FP64 cases use the same contract, and
absent architecture forms have no contract before `Cases.add` skips them.
The imported-program label harness registers the shared ordered runtime
instead of executing against an empty user-operation library. Numerical
expectations and comparison functions are unchanged.

Synchronization profiles declare exact arrival, wait, ticket release,
convergence capture and state-operation names. Contract normalization retains
those effects and adds the deferred wait once, including when a profile is
generated without a native-only check.

Focused contract regressions pass 30 tests. FP64 Ghidra validation passes
390 tests and 66,425 shared cases across all twenty language variants in
110 seconds. SM89 FP64 and cache hardware validation passes 29 tests and
4,074 shared cases, with six emulator-only launch-constant cases.
The all-language synchronization audit passes 2,152 shared cases. SM89
control hardware validation passes nine tests and 153 shared cases, with
193 emulator-only environment and synthetic-state cases. Full coverage and
evidence regeneration leaves the committed artifacts unchanged.
Native B2R profile checks use the shared evaluator comparison path, which
excludes P-code requirements from native result checks; comparing observed
registers with the complete expectation dictionary incorrectly treated
operation-name metadata as register values. All thirty architecture/mode
profile checks pass.

### Ghidra suspension retention (2026-11-07)

PR #119's SM89 and SM90 Ghidra jobs reached the 60-minute limit while
evaluating whole-kernel fixtures. Other architectures completed their Ghidra
suites in 182–440 seconds. A cold SM89 reproduction with two workers and
2 GiB Java heaps filled a heap during the matrix fixtures: the live-object
histogram contained about six million p-code operations and 1,828 execution
frames. CPU time went into garbage collection.

JPype 1.5.2 constructs synthetic Java traceback frames when Ghidra's
suspension exception crosses back into Python. Those frames retain the Python
callers, including the lane adapter's captured Java frame and executor.
Clearing exception tracebacks, collecting Python cycles and releasing runtime
context references did not remove that retention.

`BlockEmulator.advance` catches normal suspension inside Java and returns
completion or suspension to the ordered executor. The existing Ghidra frame,
temporaries and instruction position remain available for resumption; ordinary
faults still propagate. The gate captures a weak reference to a suspended
frame and requires its release after completion. That check fails with the
original Python boundary and passes with the Java boundary in both FP modes.
Two focused matrix kernels retain zero Python execution frames after collection,
compared with 62 additional frames per kernel before the fix.

The complete cold Ghidra-result SM89 fixture batch passes all 1,841 variants
in 500.69 seconds with two workers and 2 GiB Java heaps. Native compilation
caches were partly populated by the diagnostic runs; sampled process resident
memory peaks at 1.66 GiB. Both FP-mode gates pass, including frame collection,
and the SM90 matrix checks pass three tests. Focused ordered/cache Python
validation passes 115 tests. These diagnose and verify the retention fix;
they do not replace the existing suite timing baselines.

The subsequent CI run completes the SM90 Ghidra suite in 22:06 and SM89 in
33:09, including cold fixture and numerical results. Both pass their semantic
checks; SM89's import audit catches scheduler metadata loading every semantics
family to check supported WARPSYNC classes. The class predicate now lives in
`semantics.primitive`, shared by the family and scheduler without importing
generators into the Ghidra process. These cold runs cannot establish a regression
against main's cached four-minute run.
The corrected import audit, unsigned-address regressions and both suspension
gates pass five Ghidra tests in 106.85 seconds; focused merger, launch and cache
checks pass 135 Python/native tests.

Definition inventory and matrix references (2026-11-09): numeric-definition
discovery streams matrix autocases in their existing discovery mode. It uses
instruction words, not expected numerical results, and avoids computing the
matrix references that it would discard. Other families retain ordinary case
generation: their discovery mode can also expand input domains. Tests compare
ordinary and discovery word/id sequences for representative forms on all ten
architectures and both FP modes. Verification and evidence generation continue
to evaluate references; inventory cases provide no verification evidence.
