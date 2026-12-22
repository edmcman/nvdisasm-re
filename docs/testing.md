# Testing notes

Design decisions, contracts and measurements behind the test harness: why it works the way it
does. How to run and write tests (commands, options, suites, shared cases, GPU fixtures, sampling,
evidence, ratchets, caches, prerequisites; never pytest-xdist) is in
[`tests/README.md`](../tests/README.md), which is canonical where the two overlap. What the GPU
established about instruction behavior is in [`docs/hardware-facts.md`](hardware-facts.md).

- [Verification policy](#verification-policy)
- [Case selection and sampling](#case-selection-and-sampling)
- [Partially native forms](#partially-native-forms)
- [Generated shared cases](#generated-shared-cases)
- [Focused request profiles](#focused-request-profiles)
- [Manual GPU probes](#manual-gpu-probes)
- [Shared cases on the GPU](#shared-cases-on-the-gpu)
- [Sharded case consumers](#sharded-case-consumers)
- [Verification evidence and the coverage report](#verification-evidence-and-the-coverage-report)
- [PR coverage comments](#pr-coverage-comments)
- [Ghidra bridge and whole-kernel requests](#ghidra-bridge-and-whole-kernel-requests)
- [Launch constants](#launch-constants)
- [Case construction](#case-construction)
- [Contracts for effects and ordering](#contracts-for-effects-and-ordering)
- [CI](#ci)
- [Measurements](#measurements)

## Verification policy

- Hardware passes are never inferred from successful case generation, Ghidra emulation or another
  architecture's records: SM89 and SM90 evidence is recorded separately, and generating a plan gives
  no GPU evidence.
- Discovery (expectation-free probes, `device_cases.observe`, definition inventory) earns no
  verification credit. Inventory cases from definition discovery use instruction words, not
  expected results; verification and evidence generation always evaluate the references.
- NaN results are compared bit for bit everywhere: emulator and Ghidra cases, GPU shared cases and
  scalar fixtures. The semantics produce the GPU's NaN bits (`semantics.md` section 3; the SM89
  probes behind `hardware-facts.md` "Arithmetic NaN results") and the generators compute
  expectations with `refs.float.rounded`, so NaN results create evidence. The one remaining
  NaN-class check, `__fp8_nan`, covers SM100+ FP8 downconversion, which has no hardware here.
  Arithmetic keeps the undefined-NaN-payload and documented Ghidra RN-underflow exclusions.

## Case selection and sampling

Three-way verification (issue #81) separates modifier selection from input sampling. Native support
remains exhaustively enumerated; only the verified selection is constrained. The shared policy
(`sass.sleigh.verification.POLICY`) defaults to strength 3 for every opcode and permits per-opcode
strength or exhaustive overrides. A deterministic greedy cover selects only legal complete
native/primitive extensions that adapters can construct. Scheduling/reuse fields are excluded;
memory hints and consistency qualifiers are retained. Family-local roles let neutral variants reuse
a minimal input corpus, while value projections retain full profiles and manual regressions remain
independent. Three-way coverage guarantees each legal combination of three modifiers, not every
larger conjunction: a form whose whole conjunction matters (for example the HFMA2 literal move)
needs its own operand row or focused profile.

Three-way selection replaced exhaustive generated form plans because the exhaustive plans made
evidence the dominant cost: on SM89 it cut the saved plan from 110,033 forms to 13,315 (10,756
full-profile, 2,559 minimal-profile), and the warm all-architecture evidence refresh from 401 s to
116 s wall, 8,464 to 1,803 s process-tree CPU and 11.5 to 5.7 GiB peak RSS, with 2,235,749 reference
cases down to 585,305 (32 logical CPUs, Python 3.13, `nice`, active desktop; see
[Measurements](#measurements)). Planning itself costs slightly more, since it constructs
requirements and searches for a legal cover, but the result is reused by every case consumer.

Positive reference forms are stored separately from raw exact-form provenance. The coverage page
and PR comment keep their class/form evidence tables, architecture cards, filters and diagrams;
three-way selection adds no separate coverage metric.

Input sampling (`--sample 0..100`; mechanism in [`tests/README.md`](../tests/README.md#sampling)):

- Selection happens after generation and reference filtering, locally to manual families and
  generated planned forms, preserving shard independence; duplicate forms across the two sources
  may retain several representatives. `Cases.sweep` enumerates its full domain. Reference evidence
  uses 0%.
- GPU records include the percentage and sampling algorithm version (`sampling.VERSION`, 3); a
  record from another version requires actual revalidation rather than relabelling.
- Retained cases always run in full, so retained corpora must stay small: keeping the SM100+ F2FP
  suites whole made them about 149,000 retained cases per language (exhaustive 256-code sweeps ×
  modifier combinations × five operand-source classes), more than the rest of the language's shared
  cases at 0%. `@anchored` suites retain each sweep's anchors on the all-register class (about 6,000
  F2FP cases on SM100, 8,700 on SM107) and sample the rest, which records its reason in
  `sampled_reasons`.

Work is avoided before selection rather than discarded after it:

- Generated adapters select reference-backed input descriptions before encoding/decoding, so
  unselected instructions are never built; lightweight input/reference enumeration still runs for
  the full profile. IMAD immediate aliases and explicit memory adapters keep eager classification;
  selected deferred encodings are checked against their declared form/backend eligibility.
- Manual `c.add` cases keep their fields and are encoded after selection (`Cases.complete`),
  identified by fields rather than words, with forms memoized per class and modifier fields.
  Eager encoding made F2FP's hand-written shard on SM100 take 35 s (66 of 100 profiled seconds
  encoding 148,876 cases to keep 6,996); deferred, it takes 9 s and SM100's exact evidence 13 s
  instead of 39. At 100% the 1,778,617 hand-written cases are identical to eager encoding.
- An expected value may be `Later(fn, *args)`, computed by `Cases.complete` for kept cases only:
  hand-written sweeps otherwise computed every candidate's reference before sampling discarded about
  95% of them.
- `encoding.encode` is memoized (85-95% of kept cases repeat a word); per-class modifier names and
  the non-alternate class map are cached; a worker parses its plan once per family rather than per
  shard; label checks consult the current enum before loading every architecture's IR.
- `-m ghidra`/`-m gpu` do not lift every CPU case at collection; the manual cases' class list for
  naming Ghidra items is cached on disk per source digest; each worker keeps one Ghidra-side process
  instead of starting one (about 20 s of CPU) per shard.
- Ghidra cache stamps hash only the language's own `sass.ldefs` entry (otherwise any newly built
  language changed every stamp) and normalized source and language-output paths, not the generator
  or the bridge package; scratch language directories outside the checkout also keep stable stamps.
- Coverage writing is single-pass; generated files are rewritten only when their content changes
  (`gen.update`: a rewritten `.slaspec` looks newer than its `.sla`, so every language would look
  stale after a refresh); generation caches legality enumeration, cube covers and operation costs
  (9-28% less CPU per language in a fresh process: SM75 90 to 65 s, SM89 187 to 145 s, SM100 120 to
  109 s).
- `lower.determining_keys` treats a key as mandatory when removing it from the complete key set
  makes two partial rows (rows that leave irrelevant modifiers unasked) indistinguishable. Inferring
  mandatory keys only from rows asking every key made it search thousands of subsets for the SM75
  HADD2 FTZ rows: 13-row, 13-key cases took about 0.3 s each instead of under 1 ms, and all-
  architecture manifest generation 173 s instead of 63 s. One architecture alone (SM100) did not
  expose it, so manifest timings must cover every architecture.
- The Python evaluator caches up to 128 expanded expressions (`evaluate.expanded`); state reads and
  numerical results are still evaluated afresh. Expanding the same immutable BF16 expression for
  every input took 1.468 s on 512 identical inputs, cached 0.076 s, with identical outputs.
- Numeric-definition discovery streams matrix autocases in their discovery mode, which avoids
  computing matrix references it would discard. Other families keep ordinary case generation, since
  their discovery mode can also expand input domains. Tests compare ordinary and discovery word/id
  sequences for representative forms on all ten architectures and both FP modes.

## Partially native forms

The three-way planner also selects reference-backed operand rows inside partially native modifier
forms (#80). This changes case selection and evidence, not instruction semantics or the exhaustive
support classification: the class stays partial.

`tests/harness/autocase_partial.py` (`ROWS`) declares the eligible opcodes and their operand
constraints. Adapters must preserve those constraints, encode the requested class and modifiers
exactly, and supply independent reference values. Failed construction never satisfies a
requirement or earns interaction coverage. Native p-code and explicit effect/cost guards still
reject an opaque fallback. Full/minimal input profiles and three-way selection apply normally.

| Opcodes | Generated operand row |
| --- | --- |
| LD, LDL, LDS, ST, STG, STL, STS | Aligned data registers, including pairs/quads; unresolved predicate outputs discarded with PT/UPT. |
| LDG | Aligned data registers; ordinary completed load, its predicate output `Pu` checked. |
| LDC, LDCU, ULDC | Direct constant bank, aligned destination pair/quad, every output word checked. |
| FLO, UFLO | Unresolved predicate output fixed to PT/UPT. |
| MOV | All four pixel-mask lanes enabled. |
| IADD | Ordinary 32-bit add or 64-bit register-pair add, Pu=PT. |
| VABSDIFF4 | Pu=PT. |
| VIMNMX | Pu=Pv=PT where present. |
| HADD2 | F32 widening, with a negative-zero register operand where required. |
| HFMA2, HFMA2.MMA | Ordinary register factors plus literal half lanes; the default literal-move row. |
| HMMA | Direct F16/BF16/TF32 inputs with F32 or F16 1688/16816 accumulators. |

Ordinary manual FLO, IADD, VABSDIFF4, partial VIMNMX, full-mask MOV, wide memory/constant and
HADD2 widening cases were removed where generation replaces them; focused operation-count,
constant-predicate, descriptor/window, conversion-boundary, fallback and opaque-form regressions
remain, and whole-kernel compiler fixtures remain integration tests. Generated R2UR and
predicate-input ELECT cases exercise lane selection, execution guards, discarded outputs and
predicate aliases. The warp GPU adapter seeds the execution guard separately from the active
lanes. Cooperative fixtures observe the uniform write in lanes that skip the instruction. The profiles preserve the
former FLO bit boundaries, VABSDIFF4 byte rotations and HADD2 normal/subnormal widening boundaries.
Wide-memory profiles use distinct high words, so a missing output cell fails. Source-sign and
mixed-precision forms outside the supported rows keep their manual regressions and explicit gaps;
the SM75/SM80 HADD2 blockers cover additional source-sign/mixed-precision corpora and operand
legality restrictions.

The generated selection covers the configured three-way requirements and preserves the migrated
numerical boundaries, but it does not retain every exact tuple of the dense manual matrices it
replaced: HADD2's widening matrix and LDG's manual selection had exact-form reference evidence
(37-38 HADD2 combinations on SM86 and SM100+, nine LDG combinations per architecture) that the
generated selection does not. This is a selection tradeoff, not an exhaustive-verification claim.

Modifiers decoded from one table field stay correlated: LD's sem/sco/private modifiers share a
field, and coverage enumeration keeps the first decoded tuple for each raw field value rather than
counting later spelling aliases as independent forms. This lowered LD, LDG, ST and STG modelled
combination counts and atomic instructions' opaque inventories without changing their semantics.
Strict encoding and provenance checks are unchanged.

`research/partial_form_audit.py` reads the exhaustive manifests, saved plans and adapter-gap reports
and reports every partially native class, including classes without a declared operand row, with
its selected partial forms and remaining interaction blockers:

```sh
PYTHONPATH=src:. python research/partial_form_audit.py --out /tmp/partial-audit.json
```

Its counts describe the current three-way selection; they do not imply exhaustive operand or
exact-form verification.

## Generated shared cases

How the planner, plans, profiles and adapters work is in
[`tests/README.md`](../tests/README.md#generated-shared-cases). Supported forms are owned by
`tests/autocases.py` and committed per-architecture plans (one form per line, to keep generated
diffs small); named profiles in `tests/harness/autocase_profiles.py` hold edge values and seeded
random corpora, and adapters place operands and calculate independent reference outputs at run
time. A retained manual regression supplements generation rather than excluding its form;
`@retained(reason)` records why (special registers, CX headers, p-code cost, partial/opaque forms,
denser corpora), and a test checks every supported manual case has a reason. Operations without
adapters remain manual. Missing architecture plans fail loudly, since skipping them would silently
lose coverage. Unresolved gaps are aggregated by class in `tests/cases/generated/SMxx.gaps.json`;
modifier-specific semantics live in the coverage manifest's factored table.

Scope and remaining gaps by area:

- **Integer and bit operations.** IABS, UMOV, BMSK and fully modelled MOV forms; IADD3/UIADD3,
  LEA/ULEA and IMAD/UIMAD, whose references keep negate-zero carry, .X predicate inputs, LEA
  shifted-word selection, IMAD pair addends and older narrow HI carry boundaries; UBREV/UPOPC/USGXT
  with the shared reversal/popcount/sign-extension references; VIADD (reusing the twelve seeded
  uniform arithmetic input pairs), UVIMNMX (signed/unsigned packed lanes, both predicate values),
  UI2IP (saturation, preserved C bits, aliased destinations) and MOV64IUR (both words of 64-bit
  immediates and uniform pairs). Operand widths come from corrected md metadata. IMAD immediate B=0/1
  printing aliases get an explicit class/settings check; alternate-only constructors remain reported
  gaps. MOV's 64-bit pair cases check the high word; partial pixel-mask behavior remains unresolved.
  Packed/saturating VIADD remains an explicit gap. The SM120 `SATRELU_ui2ip` enum gives SATRELU and
  RELU the same encoding, so the printed RELU spelling includes saturation. Manual cases keep
  constant UPT, aliased-output precedence, costs, special registers, BMSK descriptor bounds and
  header layouts, and independent literal boundary examples.
- **Packed integer.** VIMNMX and VISET use independent lane references and declarative seeded
  corpora; VIADDMNMX and VIMNMX3 independent modular-add/minmax references with their seeded operand
  rotations. Every supported B-source negation and predicate inversion is expanded from the md.
  Constant PT and explicit CX descriptors remain focused manual regressions.
- **Boolean and predicate.** LOP3/ULOP3 profiles test every LUT bit with bit-sliced A/B/C words
  (F0/CC/AA per byte), all 256 selectors, POR/PAND, input predicate inversion and output aliases; the
  reference enumerates bits from the PTX truth-table definition and checks the live predicate
  result. PLOP3/UPLOP3 check all eight inputs, both outputs and input/output overlap; P2R/R2P/UP2UR
  check masked preservation and destination aliases.
- **Scalar floating point.** FADD/FMUL/FFMA, their uniform forms, DADD/DMUL/DFMA, FSEL/FMNMX,
  FSET/FSETP/UFSETP/DSETP (every comparison, including DSETP MIN/MAX), FCHK and FRND/UFRND. Source
  absolute value is applied before negation at the operand width, including negative zero and NaN
  payloads, for every operand form and architecture; FCHK ignores those sign bits in its exponent
  test. Profiles include negative infinity/NaN, signed subnormals and saturation boundaries. On
  SM89, every FMUL, FFMA and FMNMX combination has GPU evidence; SM120's uniform forms have
  reference evidence only. `.FMZ`
  uses `refs.float.fmz` and FMNMX.XORSIGN `fmnmx_xorsign(encoded=)` (`hardware-facts.md`). FP64
  immediates encode the high word; constants and registers use full pairs. Exact/readable references
  differ for unfused arithmetic, flushing and ordered min/max selection. HFMA2's no-flush spelling
  `nofmz_hfma2` also occurs in the `fmz` selector of older mixed-source FMUL/FFMA forms and is
  accepted as an alias of `nofmz`. The 1,792-pair FCHK boundary/seed corpus is shared by fixtures and
  a named profile. Remaining gaps: newer `fmnmx_pred__*` forms are opaque (their `is_A` predicate
  outputs are not modelled), and FMNMX3 interactions have no usable operand adapter, with a retained
  manual corpus. Retained manual corpora: seeded rounding/cancellation and exponent boundaries,
  directed residuals, dense FMZ zero/Inf/NaN factor pairs, FP64 adjacent-mantissa, signed-zero,
  subnormal/normal boundary, predicate alias/inversion/discard and false-guard checks, and p-code
  costs.
- **Conversions.** F2I/UF2I, I2F/I2FP/UI2F/UI2FP and F2F use independent conversion references for
  IEEE F16/F32/F64, integer widths (including narrow-output boundaries), selectors and source signs,
  plus F2F F32 to BF16. Selected byte/half inputs carry nonzero filler in the other slices;
  destinations alternate between separate and aliased registers. Floating and integer 64-bit
  immediates supply the high word, unlike full register/constant pairs. Readable F2I truncates and
  readable F2F rounds to nearest; I2F keeps its rounding mode. `conversion_boundaries` holds the
  former register boundary corpora, including the F2F half-input corpus, and fixtures reuse the same
  lists. Remaining gaps: other non-IEEE formats, F2F FTZ in directions other than F32 to F64 and F32
  to BF16, conversion predicate outputs and limited conversion runtime fallbacks. Literal
  hardware/encoding anchors remain manual with recorded reasons.
- **Packed half and float pack.** F2IP/I2IP and HADD2/HMUL2/HFMA2/HMNMX2/HSET2/HSETP2 profiles
  cover lane broadcasts, separate packed immediates, constants/CX/uniform sources, predicate combines
  and destination overlap. HSET2/HSETP2 inputs come from the audited `half_comparison_forms` table
  (`tests/harness/data/half_comparison_inputs.json`): selected seeds preserve both predicate values,
  separate/aliased HSET2 destinations and the reference-level fault distinctions, and unmasked
  subnormal inputs expose FTZ in 22,080 forms that seed/predicate correlation previously hid. It cut
  the comparison matrix from 4,571,136 to 1,957,914 cases per engine (57.2%) while keeping every
  generated form and both lowerings. The table records its numeric corpus and fails when stale;
  regenerate it with
  `python -m research.audit_shared_cases OUTPUT.json --write-inputs tests/harness/data/half_comparison_inputs.json`
  (`research/shared-case-matrix-audit.md`). FADD2/FMUL2/FFMA2 add asymmetric binary32 pairs, lane
  swaps/broadcasts, NP lane signs, rounding/FTZ, uniform sources and pair overlap. F2FP/UF2FP cover
  F32 PACK_AB/MERGE_C to F16/BF16/E6M9 and TF32 PACK_B, with rounding, RELU/SATFINITE and
  preserved-half selection. Mixed formats, source signs, XORSIGN/source-predicate outputs,
  predicate-controlled RELU, FP8/FP6/FP4, scaling and specialized layouts remain named gaps with
  denser manual regressions.
- **Mixed pairs, system and control.** FHADD2/FHMUL2/FHFMA2 (finite mixed-lane inputs; helpers in
  `tests/refs/mixed.py` shared with the dense manual corpus), S2R/CS2R/S2UR (synthetic special
  registers), BRA/CALL/RET/EXIT/NOP (control-flow predicates/displacements), LDC/LDCU/ULDC (constant
  bytes/banks/offsets) and QSPC (mapped address ranges). Pure instructions keep the strict native
  p-code assertion. Constant loads with ordering require exactly the `sass_memory_order` userop plus
  one event; NOP requires an inspected zero-op body. Structured p-code bounds are emulator assertions
  and do not change GPU expectations or hardware classification. QSPC is classified as primitive in
  Python; its values are checked in Ghidra. Masked/cluster QSPC, missing-context failures, physical
  branch/lane/CTA/query anchors, synchronization, kernel termination errors and dense mixed
  floating-point corpora remain manual with explicit reasons.
- **Memory, collectives and synchronization** (`autocase_remaining.py`). Memory profiles cover
  signed loads, stores, register aliases, uniform/zero bases, offsets and shared strides; generic
  window boundaries and decoys remain manual. Generic memory's bounded p-code contract permits
  window-routing branches while still requiring exactly the named memory effects; ordinary
  pure-native and integer op-count guards stay strict. Warp profiles cover active masks, both
  predicate polarities, signed reductions and wide matches. Synchronization checks exercise the
  supplied environment response/event contract; they do not establish scheduler or
  barrier-state-machine correctness.
- **MUFU.** SIN/COS (`mufu_sincos`), RCP/RSQ/RCP64H/RSQ64H (`mufu_reciprocal`) and EX2/SQRT
  (`mufu_root_exp`), with F16 RCP/RSQ/EX2/SQRT, have references (`docs/hardware-facts.md#mufu`). Other
  operations have an explicit failure contract, and the planner reports a numerical-oracle gap
  rather than counting errors as value coverage.
- **Matrix.** Dense HMMA covers its supported selector forms, BF16 included. Hardware verification is
  the SM89 shared cases (5,892) and twelve whole-warp fixtures; the retained YOLO replay passes 249
  launches with 470 complete captured-region comparisons and no mismatches, leaving 65 launches
  blocked. Other architectures' tensor arithmetic remains specification/paper inference.

## Focused request profiles

`tests/harness/autocase_half_requests.py` holds focused input profiles for requested half and
half-to-integer behaviors. They are generated through the ordinary packed/conversion adapters once
per architecture and FP mode, independently of the modifier plan; the default stream keeps every
applicable focused scenario, and readable exclusions keep their documented approximation contract.
Source kinds and classes absent on an architecture are omitted.

| Request | Declared SM89 checks |
|---|---:|
| R1 NaN widening | 40 |
| R2 ordinary FTZ | 30 |
| R3 MMA FTZ/SAT/RELU and HMUL2 FMZ | 74 |
| R4 min/max predicates (60) and finite source modifiers (54) | 114 |
| R6 rounding, zeros and unary `-RZ` | 39 |
| R7 ordinary literal move | 14 |
| R8 constant-bank sign/broadcast operands | 36 |
| R9 aliases and independent false guard | 15 |
| R10 exact half-to-integer conversion | 42 |
| R12 BF16 FMA/RELU | 144 |

The 548 declared checks deduplicate to 545 exact SM89 scenarios. They are input profiles, not
modifier requirements: an earlier version pinned 451 complete forms as planner anchors, but an
anchor guarantees a complete modifier form, not its numerical inputs, and what the requests needed
were inputs and operands. `-RZ` scenarios need an architectural zero-register operand (adding
negative zero preserves a negative-zero value where adding positive zero does not under RN);
flushing-order witnesses need normal inputs whose exact result is just below minimum normal but
rounds up to it without flushing. There are no request-specific planner anchors. Routine modifier
generation does not construct the V16 pair/triple or BF16 matrices or append the request vectors to
every planned form; full matrices remain available at 100% sampling and through expectation-free
discovery. The independent-false HSETP2 guard is two focused scenarios rather than a sampling floor
on every form. BF16 remains a format-selector value in the ordinary three-way plan.

The regression audit checks F16 source/sign operations, each broadcast and each
predicate-inversion setting separately rather than the whole fixed cross-product, since broadcast
and sign operations decompose before min/max with predicate inversion handled separately. The
originally requested complete forms are still generated and re-judged against their stored
reference-backed GPU observations; they are not credited as planned evidence.

Labels differ by architecture: SM75 has no BF16 arithmetic label, MMA's default no-flush spelling
differs across architectures, and SM107's pure-half HMUL2 format decodes to `F16_V2`, which the
adapter accepts alongside its `F16x2.F16x2.F16x2` spelling.

## Manual GPU probes

Single-instruction GPU discovery goes through autocase adapters and `device_cases.observe`
(`AGENTS.md`, `tests/README.md` "Raw single-instruction probes"). Historical raw observations
remain evidence of what executed; changing their driver does not create reference verification
credit. The probes under `research/` and the fixture entry points under `tests/cases/` are
classified against the adapters as follows, so that an existing script is not a reason to reuse a
manual matrix:

| Probe | Classification |
| --- | --- |
| `research/fmz_xorsign/probe.py` | Single-instruction matrix belonging to autocases: `autocase_extended.py` covers FMUL/FFMA.FMZ and FMNMX.XORSIGN. Its dense zero/Inf/NaN factors and seeded triples should become profile supplements so the ordinary GPU runner replaces its manual requests. |
| `research/mufu/sincos_reduction.py` | SIN/COS discovery belonging to autocases: `autocase_remaining.py` owns the operations and `mufu_sincos` the corpus. Reduction-boundary inputs should extend that profile; raw re-observation of adapter candidates remains appropriate for unknown results. |
| `research/mufu/probe.py`, `survey.py`, `fp16.py`, `segment_fit.py`, `sin_fit.py`, `structure.py`, `sin_structure.py`, `absolute_error.py`, `by_exponent.py` | Use a patched kernel as transport for one MUFU instruction. The analysis remains useful, but GPU input generation should use or extend the MUFU adapter; F16 and unresolved operations need discovery support there, and large exhaustive domains a streamed corpus. |
| `research/bra_div/probe.py` | Fits the shared probe runner. The branch adapter in `autocase_system.py` lacks the divergence reference and active/waiting-lane profiles it needs. |
| `research/ld32.py` | Most sizes, offsets, aliases and predicate behavior belong in the memory profiles. Explicit low virtual-address placement and overflow/underflow controls need an extended memory setup adapter; that is a setup limitation, not a reason to duplicate ordinary cases. |
| `research/ldg-predicate-probes.json`, `research/ld32/window-probes-SM89.json` | Manual single-instruction inputs. Ordinary memory/predicate scenarios belong in the memory adapter. Synthetic address windows need an explicit setup contract; windows that cannot be placed on the GPU remain emulator-only. |
| `research/popc_inc/probe.py` | Concrete harness limitation: shared-memory initialization, synchronization, selected/exit lanes, repeated atomics and per-lane capture are combined in a custom kernel that the memory and warp adapters cannot express. A multi-instruction cooperative probe until a combined adapter exists. |
| `research/fp_backends_cuda.py`, `fp_backends_host.py` | Backend arithmetic/performance experiments, not SASS single-instruction probes; their compiled comparison kernels are appropriate. |
| `research/ptxas/*`, `research/sm107/probe.py` | Compiler tracing and PTX-to-SASS investigations, whose subject is compilation; functional verification of the emitted instructions belongs in autocases. |
| Single-target `scalar.launch` fixtures in `tests/cases/int_alu.py`, `fp32.py`, `fp64.py`, `fp16.py`, `conversions.py` | Compiled whole-kernel regression coverage. New instruction discoveries and missing numerical/profile scenarios belong in the existing adapters; a compiled wrapper alone does not justify bypassing autocases. |
| `tests/cases/carry.py`, `bmsk.py`, `memory.py`, `mufu.py` | Whole-kernel fixtures are justified where the subject is chained carry/comparison lowering, indexed mask construction, memory addressing/lifecycle or compiler-generated MUFU selection sequences. Direct isolated targets and patched modes belong in the matching adapter; shared memory, synchronization and repeated effects need an explicit setup contract. |

The SM75 HADD2 F32-source numerical corpus lives in `half_f32_sources` and the packed-half adapter.

## Shared cases on the GPU

- `tests/test_cases_on_gpu.py` executes exact-mode `emulator_cases` on SM89 or SM90 using native
  cubins, preserving operand bits, register aliases and reference outputs.
  `tests/harness/device_cases.py` batches scalar probes and isolates faults in bounded subprocesses;
  `device_setup.py` binds memory, lanes and runtime windows. Unknown state is an error, and
  model-only cases report explicit reasons. Existing whole-kernel fixtures and their evidence remain
  integration coverage. The single-case probe differs from its batched instance only in output and
  arena offsets, so a batching fault fails rather than passes.
- What the GPU returned is the durable record (`tests/baseline/gpu_observations/SMxx.jsonl`,
  `tests/README.md` "Shared-case hardware evidence"): observations keyed by the probe alone, judged
  afresh when evidence is built. Two earlier designs lost evidence on unrelated edits. A digest of
  the probe generator's import closure dropped every family's records on edits that build no probe
  (an immediate-printing change in `sleigh/gen.py` left SM90 with no `cases/` classes). Per-scenario
  pass fingerprints, which also hashed the expectation and the comparison code, expired every pass
  whenever judging changed: the bitwise NaN comparison (#61) would have taken SM90 GPU evidence from
  599 classes to 141 had the H100 not been available to re-record it. GPU access may end, so nothing
  that can change without a GPU may be part of the key. Several scenarios can build one identical
  probe, so keys are fewer than scenarios.
- `inferred` observations were converted from pass fingerprints without a GPU
  (`research/migrate_gpu_passes.py`, run at #61's 01129e0): a scenario whose current fingerprint had
  passed was judged by exactly that comparison against exactly that expectation, so each exactly
  compared capture held its expected value. Only captures the comparison tolerated (an FP8 NaN byte)
  or skipped (memory regions after the first) are unknown (`null`). Judged by the new path, the
  observations verify exactly the words the fingerprints did, every GPU scenario passing. The
  inference must run on the comparison that recorded the passes: run on a comparison that still
  tolerated F16 NaN lanes, the unknown lanes would have dropped 36 SM89 and 38 SM90 F2FP forms.
- Records and observations are partitioned by architecture; a run replaces only the selected
  architecture/families, and SM89 records are never transferred to SM90. The 1,462 captured inputs
  per MUFU operation match on SM89 and SM90; the fixtures run on both, with independent records.
- GPU pytest collection detects device ordinal 0; an explicit `--arch` must include its
  architecture, and CPU-only selection keeps the SM89 default. `tests.probe --arch` and
  `tests.observe --arch` validate the requested target against the device. Workers carry the
  architecture in the serialized probe, validate the device before loading a module, and
  decode/encode every wrapper for it.
- Launch parameters use the assembler profile (SM89 0x160; SM90 0x210); the global descriptor is at
  0x118 or 0x208. The local-stack word stays at 0x28, and SM90 generic shared addressing uses a zero
  low word with SR_SWINHI. Bindless CX headers use the shared `launch.cx_layout`: SM89 has a 45-bit
  address in 16-byte units, SM90 a 51-bit address in 64-byte units; both size fields count 16-byte
  units. Boundary fixtures use the representable size range of their target.
- Compiler wrapper patch sites are decoded and checked instead of fixed file offsets. The SM90 carry
  wrapper interleaves one output-address IMAD.WIDE among the reserved BARs; it is validated and
  hoisted ahead of the contiguous patch slots before those slots can overwrite R11 (the thread
  index). Relocated vote setup drains scoreboards and uses WAIT15_END_GROUP, preserving the
  predicate producer/consumer dependency.
- Memory: `device_setup.memory_binding` sign-extends `Ra_offset` by the operand's own width (generic
  `LD` has a 32-bit offset, not 24) and adds the uniform register to the address for every
  `*_uniform` LD/ST/LDG/STG/LDL/STL/LDS/STS class. A uniform pair is dropped from the case registers
  only when the wrapper rebinds it; shared LDS/STS keep the case's own UR value.
- Warp context: the warp adapter runs BRA.DIV/.CONV with the branch adapter's landing-PC capture;
  the context's `waiting` mask chooses whether every inactive lane exits or every one waits at a
  `BSSY`/`BSYNC` barrier (`lane_guard(waiting=True)`, joined after the observer's capture).

## Sharded case consumers

Every consumer that built a language's cases in one process became the bottleneck once fp32
reached about 680,000 cases per language: `tests.evidence`, `test_sweep_policy_and_all_cases_classified`
(SM89 built sampled and exhaustive serially: tens of minutes) and
`test_retained_adapter_cases_have_reasons` (126 s). They all run `tests.harness.sharded.run` jobs,
with `shards=sharded.manual` where only the manual cases matter. Strided shards don't preserve
case order, so the GPU signature is order-free (sum of per-scenario sha256 digests mod 2^256,
`device_evidence.summary`). `test_lifted_semantics` parametrizes from its results (one generation,
not a tally pass and then an evaluation), and `test_pcode_semantics` from the saved plans' classes
plus the manual cases. Reference evidence streams one family and lowering at a time to bound
memory. The memory side is in [`tests/README.md`](../tests/README.md#cost).

## Verification evidence and the coverage report

Verification evidence per class is derived from the tests by `tests/evidence.py` into
`processor/SASS/semantics/evidence.json` (`uv run sass-refresh-coverage`; CI fails when it is
stale) and shown in the coverage report:

- `reference`: emulator cases (`tests/cases`) name the class, checked against `tests/refs`.
- `ptxas`: an annotated `tests/ptx` probe (`// sass: MNEMONIC`) makes ptxas 13.0.88 emit the class;
  this is lowering evidence, not values.
- `gpu` (SM89 and SM90, the architectures with GPU runs): shared cases whose GPU scenarios all
  pass credit their target word as `cases/FAMILY` ([above](#shared-cases-on-the-gpu)). For a GPU
  fixture kernel, the class must be on its data path, a static slice over md register reads/writes
  (`tests/harness/dataflow.py:expected`) in code order: the backward slice of the output stores'
  data, not following load/store address operands (`Ra*`, `memoryDescriptor`), plus the
  instructions in both the forward slice of the input loads (LDG) and the full backward slice.
  Stores of sliced values carry the slice through memory to later loads; a branch on a
  forward-sliced predicate counts. Address arithmetic is excluded; LDG/STG count for every fixture.
  Mnemonic matching of fixture `targets` was not used because it credited address arithmetic (80
  SM89 classes, against 119 from the slice). Only fixtures that passed on the GPU exactly as
  committed count: `pytest -m gpu` records each passing fixture's fingerprint (kernel image, launch,
  inputs, reference outputs) and device in `tests/baseline/gpu_passes.json` and drops failing ones,
  so editing a fixture or its reference removes its G marks until the GPU tests run again (CI
  rebuilds the same cubins from the pinned CUDA 13.0.88 wheels, so it checks fingerprints without a
  GPU). Fingerprints include executable relocations but exclude debug relocations, so debug
  metadata does not invalidate passes for identical executable code and inputs. Limits:
  straight-line code order (no CFG; the kernels are essentially straight-line) and one memory cell.

Evidence and status are recorded per modifier value, because a class fixes only the operand form;
its modifiers (FADD's `ftz`, `rnd`, `sat`; operand flags such as `Ra@negate`) are fields inside it.
Class-level marks overclaimed: one FADD.RN fixture would mark FADD "G" though FADD.FTZ.RZ never ran
on hardware.

- Forms: `src/sass/sleigh/modifiers.py` defines a class's modifiers (the md modifiers but the
  scheduling hints, and each non-guard operand flag, `set`/`unset`, labelled by the first-defined
  enum member). A **form** is one combination of their values, decoded from an instruction word.
  `tests/evidence.py` records, per class, the forms each kind of evidence ran, from the words
  themselves, independent of how the semantics branch. Full combinations are kept, so FTZ and RZ
  tested separately do not make FTZ+RZ tested.
- Encoding: `sass.sleigh.modifiers.compact` stores each class's labels once per modifier (`labels`)
  and each form once, as a string of label indices (one base-36 digit per modifier, at most 17
  labels with `null` seen), under the evidence kinds that ran it (`"gpu+reference"`);
  `modifiers.expand` restores the `tests/evidence.py` rows (`sass.provenance` expands the class it
  looks up). Spelling every label per row made `evidence.json` 86 MB, almost all of it GPU rows
  repeating reference rows; compact it is about 14 MB and lossless. `sass_smXX_evidence.json`, which
  `sass-coverage` reads, keeps the expanded rows.
- Value status: the generator writes each value's status into the manifests (`modifiers`:
  {modifier: {label: status}}), from the static rows `lower.enumerate_rows` produces: the status the
  admitting rows share, `partial` when some are opaque and some not (other modifiers decide),
  `primitive` when native and primitive rows mix. Values only illegal rows admit are left out, as
  are modifiers the encoding doesn't hold. The report marks a class `partial` when it has semantics
  but some of its values are opaque or partial (drawn half green, half red, and in the details as an
  "overall" chip coloured in proportion to its values), since the manifest's `native` only says some
  encoding is modelled.
- Combinations: the generator also writes each class's `combinations`: {decides: [modifier], table:
  [[label..., status]], free: n}, the status of every combination of the modifiers that decide
  anything, each entry standing for `free` combinations of the rest. Only legal combinations count:
  the md error conditions that read only modifiers are evaluated on each combination
  (`modifiers.conditions`), so F2FP's `srcfmt=F32` classes, which allow only `dstfmt` F16, E6M9 and
  BF16, do not count illegal TF32/E5M2/E4M3 combinations as opaque. Each choice's chip status is
  derived from the same table (`modifiers.value_statuses`), and a choice no legal combination makes
  is left out. Labels are the enum member nvdisasm prints (`BF16`, not the first-defined `E8M7`).
  `modifiers.minimal` drops a modifier whose choices never change the status, so a uniform class is
  one entry (FADD's `fadd__RRR_RR`: native, 256 combinations) and `f2fp_merge_c__RCxR` is six
  (`dstfmt`, 16 each).
- Report cells: each cell shows C (classes) and M (modifier combinations, i.e. complete instruction
  forms; a class without modifiers counts as one) as full+partial/total, compacted (606k, 51.4M) with
  exact counts in the tooltip. A combination is verified only when a test ran exactly it: each
  tested form is looked up in its class's table, and unknown evidence settings are never filled
  with modifier defaults. Evidence is counted once per class or value by its strongest kind, GPU,
  then ptxas, then reference (ptxas shows which PTX operation a class implements, a reference check
  only agreement with our own model); it is in the tooltips, the cards and the explanation box, not
  the cells. The evidence filter keeps rows with a matching cell and dims the others. A worked
  example (F2F on SM89, pinned to `f2f_f64_downconvert__RRR_RRR`: native except `.FTZ`, GPU-tested)
  heads the page; clicking a cell explains it the same way, rendered in the browser from the
  embedded detail.
- Rendering: `coverage.html` is `src/sass/sleigh/report/index.html` with `report.css` and
  `report.js` inlined; Python only computes the data (the summary's per-opcode counts and the
  per-class detail), and the JavaScript renders the whole page from it, so the grid, cards,
  tooltips, example and explanations share one renderer and one set of numbers. The data is
  embedded as base64 gzip, inflated by the browser's `DecompressionStream`;
  `gzip.compress(mtime=0)` is byte-identical only for the same zlib (uv's Python 3.13 bundles 1.3.1,
  locally and in CI), which the CI diff of `coverage.html` relies on.

## PR coverage comments

The helper is `.github/scripts/coverage_comment.py` (standard library only); its comparison and
mocked API tests are `tests/test_coverage_comment.py`.

- CI compares the committed `processor/SASS/semantics/coverage.json` and `coverage.html` at the PR
  event's base and head SHAs, independently of the generator freshness check. Same-repository PRs
  get a bot comment; fork PRs and pushes skip commenting. Readable variants are omitted.
- The comment opens with a collapsed guide and a link to the head's `coverage.html`, then is
  organized around the questions a reviewer asks, in order: a summary line each for what changed
  (opcodes with their architectures, consecutive ones as ranges such as `SM100–SM120`), implemented
  semantics, recorded evidence, evidence gaps and what needs attention; then a semantics table and
  an evidence table (one row per opcode and set of architectures with identical changes), the
  evidence gaps under a note that they are not test failures, and a numbered "Needs attention"
  list. Each attention item names the affected classes and forms and the next useful check: the
  GPU run on SM89/SM90, reference cases with `--arch` on architectures without a GPU, a `tests/ptx`
  probe, or the family's lowering tests for weakened semantics, with the case family read from
  `evidence.json`'s GPU sources. The guide and the weakened-semantics check note that a counting
  correction can lower counts without removing an implementation. Per-architecture details carry
  Sankey diagrams of what moved between levels, the evidence source labelled "no semantics". There
  are no top-level CAUTION/WARNING alerts or diagrams, which read as failures.
- Every change is marked 🟢 better, 🔴 worse, 🟡 a gap that comes with added semantics, or ⚪
  neutral, judging a level by its count together with the stronger levels, so a GPU pass demoted to
  reference is 🔴 for GPU and ⚪ for reference; more opaque counts are worse. More `none` within
  growth in modelled classes or combinations is a 🟡 gap, not a regression, since added semantics
  without checks can be an improvement; drops in existing evidence stay 🔴, including when semantics
  also grow, and removing unevidenced semantics alone does not count as adding checks. Gaps report
  net increases per changed opcode; aggregate counts cannot identify which individual forms gained
  or lost evidence. The comment says "recorded evidence" throughout: GPU evidence records passing
  checks on the architecture where they ran, PTX evidence records compilation, and reference
  evidence records available cases, not current passing test results.
- Forms are named from the per-class detail embedded in `coverage.html` (modifier values with
  their combinations by status, evidence kinds and checked combinations), read at both SHAs; a form
  is one modifier value (`ftz=FTZ`, a set flag such as `Ra@negate`; unset flags are the default and
  omitted) summed over the opcode's classes. Without a readable page at either SHA the report falls
  back to counts. Class-level comparison catches what opcode totals hide: one HFMA2 class losing
  native combinations on every architecture can be masked by other HFMA2 classes' gains.
- When the summary alone would exceed the comment limit, the comment keeps the first 25 rows or
  items of each list (`LIMIT_ROWS`) and points to the `coverage-comment-report` artifact, which holds
  the full Markdown report.
- The PR carries a `coverage` label exactly while coverage differs from the base. When a newer
  report replaces the current comparison, CI posts it first, then edits previous reports into
  closed-by-default "Outdated coverage report" expansions with a superseded notice. Identical
  reports are not reposted, archived comments are ignored, and retries finish archiving without
  duplicating the latest report. Reverting all changes posts a no-change report, archives the
  previous summary and removes the label, while an unchanged PR gets no initial comment.
- Outside CI, `python3 .github/scripts/coverage_comment.py local [REV]` prints the same report
  comparing `REV` (default `HEAD`) with the working tree's `coverage.json` and `coverage.html`,
  without the report or CI link (the `sass-opcode-coverage` skill uses it for before/after).

## Ghidra bridge and whole-kernel requests

- `sass.ghidra_bridge` is the only path to `ghidra_emulate.py`/`ghidra_decode.py`. Ghidra tests run
  all selected languages concurrently, and `emulate_sharded` (`test_pcode_semantics`,
  `test_fixtures_emulated`) also splits each language's batch into chunks so up to 24 JVMs
  (`jvm_workers`, as many as fit in memory) stay busy. `tests/harness/selection.require_languages`
  fails on a stale `.sla` instead of letting concurrent Ghidra processes recompile it.
- In-process callers (no subprocess per batch) start the JVM themselves and use
  `ghidra_decode.describe` and `ghidra_emulate.session(ldefs, language)`, a request handler; kernel
  requests with `kernel.trace` also return each step's register writes for the first
  `kernel.trace_threads` threads. `launch.kernel_request` builds a whole-kernel request from
  `cubin.kernel_image` metadata.
- Result cache: Ghidra results are cached per request in `.cache/ghidra/`, keyed by the language's
  `.sla`, specs and manifest, the Ghidra install and the sources the program imports (including
  `ghidra_decode.py`, which the emulator imports as a sibling script module) minus generator-only
  modules (`ghidra_bridge.GENERATORS`: families, operations, operands, lowering, build). Those reach
  Ghidra only through the hashed `.sla`/manifest: over control/mufu/threads requests and samples of
  every family, the emulator loads 15 to 17 sass modules and no generator, and `test_ghidra_bridge`
  guards that. Editing only tests reuses the results.
- One scheduler, several engines: `sass.emulate.schedule` holds whole-kernel scheduling (seeding,
  lowest-PC warp turns, BAR.SYNC and WARPSYNC holds, collectives' warp context, step limit, every
  error message, the response). Ghidra lanes and the lifted semantics' lanes
  (`sass.emulate.reference`: `lifter.lift` per PC + `evaluate.apply`, the in-place `execute`) both
  run under it, so whole kernels need no Ghidra and `c.kernel` cases also run in
  `test_lifted_semantics`. A one-time parity check compared both engines' whole responses on every
  SM89/SM90 fixture, including the first 64 threads' traced writes (opaque errors by pcodeop, since
  Ghidra names its arguments and Python the lifter's reason): all 2,032 matched (7 minutes), as did
  the native engine's (`docs/emulation.md`). The only difference besides NaN results, since fixed by
  the hardware NaN rule, was Ghidra 12.1.4's minimum-subnormal underflow (section 3 of
  `docs/semantics.md`), where Python's output is the hardware reference and the fixtures excuse
  Ghidra's. The check is not a test: both engines are judged against the same references on every
  instruction (the shared cases) and kernel (the fixtures), bitwise, and its extra reach (step
  counts and interleaving) would cost tens of minutes per CI job on SM89/SM90.
- Inherent engine differences: p-code inspection (`__native`, `__max_ops`, `pcode_ops`) is
  Ghidra-only; an instruction's `text` comes from SLEIGH on Ghidra and from pydecode in Python
  (kernel traces use pydecode on both); Ghidra observes any SLEIGH register, the lifted harness
  R/UR/P/UP and seeded SR; trace writes are p-code register outputs on Ghidra and lifted write
  locations in Python (identical on every fixture so far); a non-cooperative thread has no warp
  context on either, so its collectives fail rather than act as a lone lane.
- Suspension: `BlockEmulator.advance` catches Ghidra's normal suspension inside Java and returns
  completion or suspension to the ordered executor; the Ghidra frame, temporaries and instruction
  position remain available for resumption, and ordinary faults still propagate. Letting the
  suspension exception cross into Python leaked memory: JPype 1.5.2 constructs synthetic Java
  traceback frames that retain the Python callers, including the lane adapter's captured Java frame
  and executor, and clearing tracebacks, collecting cycles or releasing context references did not
  free them. SM89/SM90 Ghidra CI jobs then hit the 60-minute limit in whole-kernel fixtures, with a
  2 GiB heap holding about six million p-code operations and 1,828 execution frames and the CPU
  in garbage collection. The gate captures a weak reference to a suspended frame and requires its
  release after completion, in both FP modes. With the fix, the cold SM89 fixture batch (1,841
  variants) passes in 501 s with two workers and 2 GiB heaps, peaking at 1.66 GiB resident.
- Import audit: the Ghidra process must not import generators. The scheduler's check for supported
  WARPSYNC classes lives in `semantics.primitive`, shared by the family and scheduler, because
  reading it from the family loaded every semantics family.
- Multidimensional scheduling: coordinate fixtures compare block-major, X-fastest ordering against
  independently enumerated coordinates, with unit axes, multiple blocks and 2D/3D blocks.
  Cooperative fixtures cover block sizes 1/17/33/45, partial ballots, valid-source shuffles,
  WARPSYNC, block barriers and per-block shared memory. SM90's `WARPSYNC.ALL` modifier is implicit
  in its machine-description format, so `sync_form` recognizes it even without an `all` entry in
  the decoded environment. Scalar legacy requests keep their shape and permit truncated final
  emulator blocks.
- Concurrent cold decode-cache loads: native compiler threads can call `ir.load` for the same
  architecture before its in-process cache is populated. Each writer uses a unique temporary
  directory and atomically replaces the snapshot (PID-only temporary names collided); pruning
  keeps the current key, including snapshots another writer just published. `test_decode_cache.py`
  forces eight writers to finish writing before any rename.

## Launch constants

nvcc 13.0 probe kernels, each reading one of blockDim.x/y/z or using a local stack, per
architecture: SM75-SM90 read blockDim from `c[0x0][0x0]`-`0x8` and the local stack base from `0x28`;
SM100/SM103/SM110 (decoded as SM101)/SM120 use `0x360`-`0x368` and `0x37c`. `0x118` (SM80-SM89),
`0x208` (SM90) and `0x358` (SM100+) hold the global memory descriptor; parameters start at `0x160`,
`0x210` and `0x380`. Grid dimensions (`nice uv run python research/launch_constants.py`, six
independent scalar `blockDim`/`gridDim` probe kernels per supported target) are at `0xc/0x10/0x14`
on SM75/SM80/SM86/SM89/SM90 and `0x370/0x374/0x378` on SM100/SM101/SM103/SM120; `launch.GRID_LAYOUT`
packs them, and processor specs label them `gridDim_x/y/z`. nvcc calls the SM101
machine-description target `sm_110`. SM90 prints the zero bank offset as `[RZ]`. SM107 has no nvcc 13
target, so it is not in `LAUNCH_LAYOUT`, and `kernel_request` refuses it rather than seed the wrong
words.

With descriptors modelled, whole-kernel emulation of nvcc output gets through `desc[URx][Ra.64]`
accesses: a scratch `out[i] = in[i] * 3 + blockDim.x` kernel gave the expected outputs on SM89,
SM90, SM100 and SM120. The default descriptors stay 0 in bank 0. SM87's prologue needs BMOV barrier
state from the environment.

## Case construction

- Op-count samples (`synth.synthetic(..., legal=True)`) are md-legal words: up to 256 redraws use
  aligned low registers (UR0-UR63 on SM100+ are the only in-range uniform registers in 8-bit
  fields) or the zero register (HADD2.F32 requires `-RZ`).
- Operand flags (`Rc@negate`, `Sb@invert`) are not keys of `k.operand_types`; ask
  `tests.harness.case.flagged(k, name, flag)`, which reads them from the md format. A check spelled
  `"Rc@negate" in k.operand_types` is always false and silently generates no cases.
- Pseudo print forms (`IMAD.MOV`/`IADD`/`SHL`, alternate classes with the base class's constraint
  bits) are accepted by the permissive encoder: a case on `imad__RsIR_RIR` with B = 0 or 1 is the
  same instruction and also evidences `imad_pseudo__RsIR_RIR`.
- Defined operators require their fixed expression arguments to agree, including widths: the lifter
  registers the S2_6 source-format choice as an 8-bit constant, so label tests use that 8-bit
  selector, and `test_fixed_point_and_lane_choice_labels` first lifts a scaled S2_6 instruction so
  the registration conflict is exercised even when the test runs alone.

## Contracts for effects and ordering

- P-code checks for decoupled instructions require exactly one named deferred barrier wait in
  addition to each instruction's declared effects. Cache operation bounds account for that wait even
  when the profile is generated without a native-only check; retained FP64 cases use the same
  contract, and forms absent on an architecture have no contract before `Cases.add` skips them.
- Synchronization profiles declare exact arrival, wait, ticket release, convergence capture and
  state-operation names; contract normalization keeps those effects and adds the deferred wait
  once.
- The imported-program label harness registers the shared ordered runtime rather than executing
  against an empty user-operation library.
- Native B2R profile checks use the shared evaluator comparison path, which excludes p-code
  requirements from native result checks; comparing observed registers with the complete
  expectation dictionary would treat operation-name metadata as register values.

## CI

- Python jobs run per architecture. Explicit `--arch` limits definition discovery and the barrier,
  async, cache and matrix runtime modules, and SM89-only matrix checks expose their architecture as
  a parameter so other jobs exclude them: discovering every architecture and both lowerings inside
  each architecture job took 1,274 s of SM89's job and pushed six jobs to the 60-minute limit.
  Unqualified discovery still covers twenty variants; the CI matrix and `--arch all --fp all` keep
  complete architecture coverage.
- The Python job restores `.cache/emulate` by runner platform, SASS architecture and compiler
  fingerprint, and reports the actual C++ compiler, CPU model and slowest pytest durations. The
  default suite's barrier and matrix modules build a C++ shared library per distinct kernel on first
  use: on SM89 with GCC 11.4 those two modules took 10:30 with a fresh cache (7:14 in 149 compiler
  invocations) and 3:11 warm, with zero compilations and the same 96 tests passing.
- The `ghidra-tests` job (`.github/workflows/ci.yml`) runs `pytest -m ghidra --arch SMxx --fp all`
  once per architecture, each building only its two languages (`sass-build-languages SMxx`): capped
  at `-Xmx4g`, they fit a standard runner. Ghidra's zip and `.cache/ghidra` results are cached
  between runs. `test_coverage` is deselected; the coverage check runs elsewhere. With cold fixture
  and numerical results, SM90 takes about 22 minutes and SM89 about 33; cached runs take about
  four.
- Concurrent first `support/sleigh` launches failed to save the JDK path on fresh runners
  (`docs/sleigh.md`), so `sass-build-languages` launches it once before compiling.

## Measurements

Timings carry their setup; they are observed runs on shared machines, not throughput guarantees.
`tests/README.md` "Cost" has the suite-level table.

**Three-way evidence refresh** (`research/verification_performance.py`, raw files in
[`research/verification-performance/`](../research/verification-performance/)). Run from each
checkout with its own source imports and environment:

```sh
PYTHONPATH=src:. SASS_CACHE=/tmp/verification-bench nice uv run \
  python research/verification_performance.py plan --repeat 3 --out /tmp/plan.json
PYTHONPATH=src:. SASS_CACHE=/tmp/verification-bench nice uv run \
  python research/verification_performance.py cases --sample 0 --repeat 3 --out /tmp/cases-0.json
PYTHONPATH=src:. SASS_CACHE=/tmp/verification-bench nice uv run \
  python research/verification_performance.py cases --sample 100 --repeat 3 --out /tmp/cases-100.json
PYTHONPATH=src:. SASS_CACHE=/tmp/verification-bench nice uv run \
  python research/verification_performance.py refresh --repeat 1 \
  --artifacts /tmp/verification-evidence --out /tmp/refresh.json
```

`--classes` selects a workload and `--plan-dir` isolated comparison plans. The refresh measurement
runs `tests.evidence`, including both lowerings, PTX probes and rejudging recorded GPU
observations; it excludes manifest generation, coverage-page aggregation and a new GPU run, and does
not measure Ghidra speed. `getrusage(CHILDREN)` does not reliably include forkserver worker CPU, so
the script samples the descendant process tree every 100 ms; tree CPU can miss short-lived
processes, and summed RSS includes shared pages (it is not proportional set size). Coordinator CPU
and largest-process RSS are also kept in the raw files. Switching source archives invalidates
decode-IR cache entries, so cold IR construction in a comparison is not an adapter regression.

Partial-form planning kept the refresh cost about level (raw files in
[`research/partial-form-performance/`](../research/partial-form-performance/)): removing duplicate
manual corpora offset the added operand rows, with reference cases up 1.6%, reference forms up
9.1% and worker CPU down 9.4%. Encoding, decoding and sampling are the dominant case-construction
phases.

**Refresh phases** (all ten architectures, both FP modes, all families, 0% sample, warm
machine-description/oracle caches, `PYTHON_CPU_COUNT=20`, `PYTHONHASHSEED=0`, `nice`; 20 workers for
generation, case streaming and evidence, ten for planning, eight compilers with the 4 GiB heap cap),
measured before the focused half profiles:

| Phase | Time |
|---|---:|
| SLEIGH generation and detailed manifests | 62.8 s |
| Autocase planning | 97.8 s |
| Shared case generation | 122.1 s |
| Evidence, including shared case generation | 171.8 s |
| SLEIGH compilation | 38.5 s |
| Coverage report rendering | 15.7 s |
| Refresh stages: generation + evidence + report | 250.4 s |

The refresh row sums separately measured stages and excludes wrapper overhead; case generation is
inside evidence, so those two rows must not be added. Evidence checks stored GPU observations
without launching GPU tests. Replacing the half anchors with focused profiles brought the default
shared-case generation to 96.5 s and evidence to 136.0 s on the same setup (747,838 selected cases,
of which 155,492 `fp16` and 68,830 `conversions`), and planning to 80 s. A `uvx py-spy record` of
an SM89 planning worker put about 52% of sampled leaf time in the greedy coverage selector's
`next`.

**Definition discovery** for all ten architectures and both FP modes takes about 303 s with dense
BF16 HMMA; the SM89 exact matrix discovery shard has 5,892 cases and 620 distinct words (19.7 s).
BF16 adds eight supported selector forms, and legal source-overlap placements more than double the
distinct matrix words; existing F16/TF32 lifting and parameter expansion did not slow down.
