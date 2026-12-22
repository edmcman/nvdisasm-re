# Open questions and roadmap

## SLEIGH language size

- Remove size-driven SLEIGH sharing ([#120](https://github.com/edmcman/nvdisasm-re/issues/120))
  once every supported Ghidra release includes the upstream `.sla` loader fix
  (GP-7358, `dea9863592465937a4714ac33112638f3af9c06c`). Restore constant specialization
  and remove argument/result copies introduced solely to fit below 16 MiB. Keep reusable
  pure numerical definitions and arithmetic improvements. Review the broader
  [size compromises](sleigh.md), with numerical/dataflow checks, operation counts,
  representative decompiler output and measured performance before retaining any sharing.
- FTZ cost of native FMZ. FMUL/FFMA `.FTZ` and `.FMZ` share one body (`select_in`), and FTZ
  forms execute about 9-17 more p-code operations than they did before FMZ was native
  (`ffma__RRR_RRR` 48 -> 65). Each factor's hoisted value table (`Lower.sel` -> `shared_subtrees`
  -> `value_table`) recomputes the zero test, since a table can't reuse another's values, and FTZ
  forms evaluate the test and AND it with a decode-time 0. Testing the unflushed factors removed
  the duplicated flushes (81 -> 65); testing the encoded factors would save one more op per form
  but made every language about 45 KB larger. The rest would need values shared by hoisted tables
  computed once in the parent into named temporaries before `build`ing the choice. That costs
  pseudo-register writes in p-code (check decompiler output), a write-before-build invariant (a
  stale read would see the previous instruction's value), and a `cost()` change ("a choice's arms
  can't reuse values") that shifts merging and sizes in every language; SM90 exact had about
  181 KB of headroom when this was measured.
- Sharing strategies for `.sla` size, untried (the current compromises are listed in
  `docs/sleigh.md`): (1) the rounding mode as a decode-time value rather than a string argument
  of `fadd`/`fmul`/`ffma`, so RZ/RP/RM share one directed-rounding body (`Lower.directed` differs
  only in the final step) instead of the merger keeping a whole body per mode, as FFMA2/FHADD2/FHMUL2
  do on SM107; (2) a `cost` that charges a hoisted value table by its references across the whole
  language rather than in full to every class, so the merger credits tables that many classes share
  instead of preferring whole-body copies; (3) pass values from a body to its choice subtables
  through temporaries written before an explicit `build` (as `SEMTMP` registers hold wide values,
  and as pure-definition `SCRATCH` calls already do), so a choice reuses the body's loads and
  computed operands. (3) would remove the repeated constant loads the load-aware `cost`
  (`LOAD_OPS`) trades against whole-body copies (FP64 c[]/cx[] forms: ~79 KB on SM89/SM90), the
  FMZ zero-test recomputation (previous entry) and FFMA2/FHADD2's per-rounding-mode bodies; its
  costs are listed in the previous entry.

## Emulation and scheduling

- Native emulator speed (`docs/emulation.md`): structure-of-arrays registers with SIMD across
  inputs, flat per-thread memory instead of hashed pages, a converged-warp fast path (run until a
  sync instead of a turn per instruction; outputs, steps and visited must stay those of the parity
  schedule), direct jumps between instructions of a basic block, hardware fast paths for RN
  arithmetic (then NaN fixups), fewer Python-side copies. A benchmark harness
  (`tests/emulate_benchmark.py`, not yet written) should measure each.
- Model 3, scoped weak memory: per-location store histories and per-thread, per-scope views
  (acquire/release joins, a seeded choice per load), only the load/store/fence hooks changing.
  Prerequisites: atomic families with an atomic read-modify-write for every form (ATOM and ATOMS
  have none; RED models only 32-bit ADD and REDG only F32 GPU ADD), MEMBAR/FENCE effects, and
  `sass_memory_order`'s sem/sco decoded into (semantics, scope) per access; validate with
  MP/SB/LB/IRIW litmus kernels against the PTX model's allowed outcomes. Equivalence under it
  compares sets of outcomes (refinement), not one output per input. Unsupported atomic types and
  MMIO/async fence forms raise in every engine.
- Scheduling orders: round-robin, reverse and seeded warp orders exercise BSSY/BSYNC and block
  barrier generations in Python, native and Ghidra through the shared C++ scheduler. Warp-greedy
  scheduling remains a possible adversarial order. Timing matters for racy code, fence-based
  ordering and scoreboards: instructions complete instantly in the emulator, and GPU patches
  retain controls unless the experiment explicitly changes them.
- A standalone libFuzzer harness linking both kernels of an equivalence pair.

## Unimplemented and unresolved instruction forms

- Replay blockers ([#117](https://github.com/edmcman/nvdisasm-re/issues/117)): in the last replay
  (`research/additional-opcodes/yolo-replay.json`, which records actual memory comparisons and
  visited instructions), 249 retained YOLO launches compared all 470 captured memory regions
  exactly and 65 stopped on unresolved instructions. Forty-eight passing launches execute HMMA,
  LDSM, LDGSTS, LDGDEPBAR and DEPBAR. The stops were 59 launches reaching MUFU.EX2, five reaching
  YIELD in a global-memory polling loop, and one reaching a system-scope load. That replay predates
  scalar FP32 MUFU.EX2 support, so it should be rerun. YIELD occurs before CCTL.D.IVALL (supported)
  in the polling loop; its scheduling obligations remain unresolved.
- Additional opcode forms (#117): HMMA shapes/formats beyond dense F16/BF16/E6M9/1688/16816 and
  TF32/1684/1688 with F32 accumulators, or F16/1688/16816 with F16 outputs; legacy SM75 HMMA,
  sparse metadata and indexed registers; packed/expanded LDSM; SAFEADD, newer floating atomic
  types/operations and MMIO; BRX depth changes; CCTL operations beyond ordinary D-cache
  prefetch/priority address forms and D.IVALL; asynchronous fault delivery at ERRBAR; hardware YIELD timing. B2R reads all three
  modes; packed-register BAR producers and overlapping arrival generations remain unresolved.
  MEMBAR's async/MMIO obligations and a complete ordinary-instruction scoreboard model are
  unresolved. `research/additional-opcodes/inventory-current.json` and the per-architecture
  plan-gap reports distinguish implemented forms, references, and evidence. Discovery
  observations are retained without assigning guessed regression expectations.
- Physical SFU coefficient-table formats, BF16/SIMD MUFU numerical behavior, MUFU.LG2,
  packed-register BAR ID/count and BMOV special-state transfers are unresolved.
  Register-source BMOV replacement with a pending BSYNC or multiple active convergence
  generations needs hardware evidence. SM90 BMOV hardware behavior also remains unverified.
- Generic LD/ST model only the CTA's own shared window. On SM90+ the shared window may also hold
  distributed (cluster) shared memory, and ptxas builds the base from `SR_SWINHI` alone, so
  `SR_SWINSZ` and the rank layout there need hardware. Faults (window addresses beyond the
  allocation, unmapped global addresses) and 32-bit generic stores are not modelled. LD's 32-bit
  address sum and zero-extension are established on SM89 (`docs/hardware-facts.md`); SM90
  hardware validation is pending.
- LDG/LD `Pu`: ordinary completed LDG models Pu=0, confirmed on SM89 with generated probes
  including Pu/Pnz aliases and a predicated-off instruction (which preserves it). What exceptional
  condition sets Pu=1 is unknown; an unmapped-address experiment trapped rather than returning a
  flag. LD's predicate result stays opaque. ptxas writes PT there on every path it was seen to
  take, so nothing it compiles uses `Pu`. Its only operand-driven encoders are in Mercury class
  0xe6, whose creator is unknown (`research/ptxas/ptxas-finalizer-notes.md`, "LDG's Pu operand").
  `Pnz` is modelled as zero-fill (`docs/hardware-facts.md`).
- Memory descriptors: which range-form descriptors (bit 59) trap is unknown, so the runtime
  rejects them all. Value neutrality and the format are established only on SM89. The SM90+
  default descriptors (`c[0x0][0x208]`, `0x358`) are unknown, and the emulator leaves them 0.
  ATOMG, LDGSTS and the RED/REDG descriptor forms have families; ATOM's are unresolved. A zero
  packed LDGSTS policy traps on SM89, independently of its zero-fill predicate.
- Memory order inside one instruction: the ordered IR makes reads and writes explicit, so a later
  read observes an earlier write. Hardware behavior is unresolved for data writes followed by
  mbarrier updates (`STAS`, `REDAS`, `UTMALDG`), overlapping `UBLKCP`, and aliasing accesses in
  unmodelled dual-register forms; the IR supplies a representation, not their missing semantics.
- ELECT `.IGNOREKILL` and R2UR OR and fill/broadcast are unresolved. Hardware evidence for
  predicate-input ELECT covers SM90. Compiler provenance for a real plain R2UR predicate
  destination remains open.
- Consumer warp/MUFU APIs (#75): IR stays lane-scoped and uses the existing runtime operations. A
  typed warp context and supported SIN/COS wrappers remain follow-up API work. The returning
  ATOMS.POPC.INC form is deferred until it is found in real code; its SM89 result is a common old
  value, not old plus lane rank ([hardware finding](hardware-facts.md#memory)).

## Hardware

Open hardware questions (SM75 half forms, MUFU LG2/BF16/packed EX2, tensor-core sparse and
other formats, memory-window and descriptor edge cases, BRA.DIV with WARPSYNC/BAR-parked lanes, BRX
depth forms, the BAR form with both Rb and Rc, YIELD) are listed in
[hardware-facts.md](hardware-facts.md#open-hardware-questions).

## Input discovery

- Discovery heuristics leave pointer graphs, ambiguous field roles and provenance transferred
  between lanes by collectives unresolved ([discovery.md](discovery.md#how-discovery-works)).
- Of the 484-launch VINE sample, 117 launches still fail strict discovery: 57 on ordering, 47 on
  ACQBULK (concurrent prerequisite grids), eight EX2, three SQRT, one IADD width and one missing
  EXIT ([validation](discovery.md#validation)).
- Attribute the 24.7 GiB worker of the full VINE run, likely the DLRM embedding-bag launches
  ([memory use](discovery.md#memory-use)).

## Manual GPU probes to migrate into autocases

These single-instruction probes predate the autocase adapters ([audit](testing.md#manual-gpu-probes)):

- `research/fmz_xorsign/probe.py`: move its dense zero/Inf/NaN factors and seeded triples into
  `autocase_extended.py` profile supplements so the ordinary GPU runner replaces the manual requests.
- `research/mufu/sincos_reduction.py`: add its reduction-boundary inputs to the `mufu_sincos` profile.
- `research/mufu/{probe,survey,fp16,segment_fit,sin_fit,structure,sin_structure,absolute_error,by_exponent}.py`:
  generate GPU inputs through the MUFU adapter; add discovery support for F16 and unresolved
  operations, and a streamed corpus for large exhaustive domains.
- `research/bra_div/probe.py`: extend `autocase_system.py`'s branch adapter with the divergence
  reference and active/waiting-lane profiles.
- `research/ld32.py`, `research/ldg-predicate-probes.json`, `research/ld32/window-probes-SM89.json`:
  move ordinary size/offset/alias/predicate scenarios into the memory profiles; extend the memory
  setup adapter with an explicit contract for low virtual-address placement, overflow/underflow
  controls and synthetic address windows (windows not placeable on the GPU stay emulator-only).
- `research/popc_inc/probe.py`: needs a combined adapter for shared-memory init, synchronization,
  selected/exit lanes, repeated atomics and per-lane capture; until then it stays a cooperative
  multi-instruction probe.

## Semantics roadmap

Ordered by `src/sass/check/census.py` (`sass-census`; share = average fraction of all
real-corpus instructions across SM75-SM120). The census of 2026-10-08 measured
native 58-76% per arch, opaque 16-36%, primitive 6-8%. Remaining:

- Recover source-level kernel parameter names/types when available. `SassKernelArgumentsAnalyzer`
  derives constant-bank-0 parameters from `.nv.info` offsets/sizes; names and types remain
  unspecified.
- Environment-bound semantics: the warp collectives' captures, BAR, BSSY/BSYNC, QSPC's address
  space and MUFU (a hardware approximation; measured on SM89, modelling scoped in #21) depend on
  runtime operations rather than closed-form p-code. Ghidra's emulator FloatFormat underflow bug
  (`docs/semantics.md`) could be reported upstream.
- F2I: narrow BF16 sources and predicate outputs remain opaque, as do the CX 64-bit-source F2I/I2F
  classes.
- SM75 mixed half precision: compiler-backed inferred models cover F32 inputs to
  HADD2/HMUL2/HFMA2 and two-input HADD2.F32. Mixed F32 inputs with FTZ/FMZ stay guarded where
  flush ordering is unknown; NaN result bits use the shared SM89 model by inference. No SM75 GPU
  observations exist. SM80 forbids the two-nonzero-input HADD2.F32 encoding.
- SM107 semantics still inferred (the rest has ptxas 13.4 / PTX 9.4 / cuda_fp8.hpp evidence,
  `docs/semantics.md`): Rd[31:16] of the scaled F2FP downconverts (taken as Rc[15:0]; ptxas passes
  0), VISET's packed 16x2/8x4 lanes (ptxas only emits .S32/.U32), NaN results of FH*2's F16/BF16
  outputs, and `.FTZ` of the F16x2-result FHADD2/FHMUL2 (PTX defines `.ftz` for half types
  generally, not in §9.7.5). Opaque: FH*2/FFMA2 `.FMZ`, `.NP` on broadcasts, UE5M3 upconverts, E8
  downconvert. An SM107 GPU would settle all of them.

## nvdisasm

- Trace the `-plr` (`--print-life-ranges`) liveness code that consumes connectors (start at the
  "Cannot %s as flow analysis is disabled" check, Ghidra 0x10a327; `docs/nvdisasm-binary.md`).
- Why nvdisasm prints some decodable instructions blank (GATHER, SCATTER, `__HIR*`, BPT.PAUSE,
  E6M9 immediates, SM75 HMMA .BF16/.TF32) and silently drops some modifier values (SM75 HMMA
  `altfmt=INVALID3`). Not a name table in the binary; never seen in real code.
