# Open questions and roadmap

- **Kernel input discovery (2026-12-15).** The four discovery improvements are
  implemented: width-aware buffer repairs, independent by-value fields, ELF-confirmed
  assertion paths and opt-in FP32 EX2/SQRT exploration. The 484-launch VINE sample
  strictly verifies 367 launches, preserving all 349 original successes and recovering
  all 13 IREE address failures, all four TensorRT `naiveSlice` launches and launch 4588.
  All ten original MUFU failures produce explicitly unverified approximate candidates.
  Launch 3052 reaches EX2 strictly, then an independent ordering limitation with
  approximation enabled. Remaining discovery limits include pointer graphs, ambiguous
  field roles and provenance transferred between lanes by collectives. See the
  [algorithm and validation record](emulation.md#dynamic-input-discovery).
- Remove size-driven SLEIGH sharing ([#120](https://github.com/edmcman/nvdisasm-re/issues/120),
  2026-11-05) once every supported Ghidra release includes the upstream `.sla` loader fix
  (GP-7358, `dea9863592465937a4714ac33112638f3af9c06c`). Restore constant specialization
  and remove argument/result copies introduced solely to fit below 16 MiB. Keep reusable
  pure numerical definitions and arithmetic improvements. Review the broader
  [size compromises](sleigh.md), with numerical/dataflow checks, operation counts,
  representative decompiler output and measured performance before retaining any sharing.
- Consumer warp/MUFU APIs (#75 design decision, 2026-10-25): retain lane-scoped IR and
  the existing runtime primitives. A typed warp context and supported SIN/COS wrappers
  remain follow-up API work. Defer the returning ATOMS.POPC.INC form until it is found
  in real code; its SM89 result is a common old value, not old plus lane rank
  ([hardware finding](hardware-facts.md#memory)). A pre-instruction `read_init` snapshot
  primitive remains a possible extension if a supported instruction requires it.
- Cooperative scheduling (2026-11-03): round-robin, reverse and seeded warp orders now exercise
  BSSY/BSYNC and block barrier generations in Python, native and Ghidra. Warp-greedy scheduling
  remains a possible adversarial order. Timing proper matters for racy code, fence-based ordering
  and scoreboards: instructions complete instantly in the emulator, and GPU patches retain
  controls unless the experiment explicitly changes them.
- Replay blockers (#117, 2026-11-04): 249 retained YOLO launches compare all 470 captured
  memory regions exactly and 65 stop on unresolved instructions. Forty-eight passing launches
  execute HMMA, LDSM, LDGSTS, LDGDEPBAR and DEPBAR. Remaining blockers are 59 launches
  reaching MUFU.EX2, five reaching YIELD in a global-memory polling loop, and one reaching
  a system-scope load. YIELD occurs before the now-supported CCTL.D.IVALL
  in the polling loop; its scheduling obligations remain unresolved.
  `research/additional-opcodes/yolo-replay.json` records actual memory comparisons and visited
  instructions. Physical SFU coefficient-table formats, BF16/SIMD MUFU numerical behavior,
  packed-register BAR ID/count, BREAK and BMOV remain unresolved. SM89 observations do not
  establish SM90 numerical or synchronization behavior.
- Additional opcode forms (#117, updated 2026-11-04): HMMA shapes/formats beyond dense
  F16/BF16/E6M9/1688/16816 and TF32/1684/1688 with F32 accumulators, or F16/1688/16816 with F16 outputs;
  legacy SM75 HMMA, sparse metadata and indexed registers;
  packed/expanded LDSM; SAFEADD, newer floating atomic types/operations and
  MMIO; BRX depth changes; CCTL operations beyond ordinary D-cache
  prefetch/priority address forms and D.IVALL, ERRBAR and YIELD remain unfinished. B2R reads
  all three modes; packed-register BAR producers and overlapping arrival
  generations remain unresolved. MEMBAR's
  async/MMIO obligations and a complete ordinary-instruction scoreboard model are unresolved.
  `research/additional-opcodes/inventory-current.json` and the per-architecture plan-gap reports
  distinguish implemented forms, references, and evidence. Discovery observations are retained
  without assigning guessed regression expectations.
- Native emulator (2026-10-23, `docs/emulation.md`). Next:
  - Speed: structure-of-arrays registers with SIMD across inputs, flat per-thread memory instead of
    hashed pages, a converged-warp fast path (run until a sync instead of a turn per instruction;
    outputs, steps and visited must stay those of the parity schedule), direct jumps between
    instructions of a basic block, hardware fast paths for RN arithmetic (then NaN fixups), fewer
    Python-side copies. A benchmark harness (`tests/emulate_benchmark.py`) should measure each.
  - Model 3, scoped weak memory: per-location store histories and per-thread, per-scope views
    (acquire/release joins, a seeded choice per load), only the load/store/fence hooks changing.
    Prerequisites: ATOM/ATOMG/ATOMS/RED families with an atomic read-modify-write, MEMBAR/FENCE
    effects, and `sass_memory_order`'s sem/sco decoded into (semantics, scope) per access; validate
    with MP/SB/LB/IRIW litmus kernels against the PTX model's allowed outcomes. Equivalence under it
    compares sets of outcomes (refinement), not one output per input.
  - Unsupported atomic types and MMIO/async fence forms still raise in every engine.
  - Launch-wide SC global memory is implemented (2026-11-03, #114), through one C++ scheduler
    for every backend, including Ghidra launch scope.
  - Warp-greedy adversarial scheduling; reverse and seeded orders share the C++ scheduler.
  - A standalone libFuzzer harness linking both kernels of an equivalence pair.
- Generic LD/ST (2026-10-15) model only the CTA's own shared window. On SM90+ the shared window may also hold distributed (cluster) shared memory, and ptxas builds the base from `SR_SWINHI` alone, so `SR_SWINSZ` and the rank layout there need hardware. Faults (window addresses beyond the allocation, unmapped global addresses) and 32-bit generic stores are not modelled. LD's 32-bit address sum and zero-extension were established on SM89 on 2026-10-25 (#79); SM90 hardware validation is pending.
- LDG/LD `Pu` (2026-10-15; updated 2026-10-25): ordinary completed LDG now models Pu=0, confirmed again on SM89 with generated probes including Pu/Pnz aliases and a predicated-off instruction (which preserves it). What exceptional condition sets Pu=1 remains unknown; the earlier unmapped-address experiment trapped rather than returning a flag. LD's predicate result stays opaque. ptxas writes PT there on every path it was seen to take, so nothing it compiles uses `Pu`. Its only operand-driven encoders are in Mercury class 0xe6, whose creator is unknown (`research/ptxas/ptxas-finalizer-notes.md`, "LDG's Pu operand"). `Pnz` is modelled as zero-fill (`docs/hardware-facts.md`).
- Memory descriptors (2026-10-15; updated 2026-11-03): which range-form descriptors (bit 59) trap is unknown, so the runtime rejects them all. Value neutrality and the format were established only on SM89. The SM90+ default descriptors (`c[0x0][0x208]`, `0x358`) are unknown, and the emulator leaves them 0. ATOMG/LDGSTS descriptor forms now have families; ATOM/RED remain unresolved. Zero packed LDGSTS policy traps on SM89, independently of its zero-fill predicate.
- Memory order inside one instruction (2026-10-16; updated 2026-11-06). The ordered IR now makes reads and writes explicit, so a later read can observe an earlier write without memory-state version variables. Captured inputs preserve simultaneous-assignment behavior where needed. Hardware behavior remains unresolved for data writes followed by mbarrier updates (`STAS`, `REDAS`, `UTMALDG`), overlapping `UBLKCP`, and aliasing accesses in unmodeled dual-register forms; the IR change supplies a representation, not their missing semantics.
- Trace the `-plr` (`--print-life-ranges`) liveness code that consumes connectors (start at the "Cannot %s as flow analysis is disabled" check, Ghidra 0x10a327; `docs/nvdisasm-binary.md`).
- Why nvdisasm prints some decodable instructions blank (GATHER, SCATTER, `__HIR*`, BPT.PAUSE, E6M9 immediates, SM75 HMMA .BF16/.TF32) and silently drops some modifier values (SM75 HMMA `altfmt=INVALID3`). Not a name table in the binary; never seen in real code.
- Semantics roadmap, ordered by `src/sass/check/census.py` (`sass-census`; 2026-10-08; share = average fraction of all real-corpus instructions across SM75-SM120). After the control-flow fix: native 58-76% per arch, opaque 16-36%, primitive 6-8%. Done since: control flow, cheap uniform/alias coverage, PRMT/FSEL/FMNMX, fp64, packed fp16x2 and carry chains (see `docs/semantics.md`). Remaining:
  - Recover source-level kernel parameter names/types when available. Automatic
    constant-bank-0 parameters from `.nv.info` offsets/sizes are implemented by
    `SassKernelArgumentsAnalyzer` (2026-10-28); missing names/types remain unspecified.
  - Stays primitive (explicit `sass_prim_<name>` calls since 2026-10-22): the warp collectives' environment reads (SHFL, VOTE, MATCH, REDUX, ELECT are otherwise native), BAR, BSSY/BSYNC, QSPC's address space, MUFU (hardware approximation; measured on SM89, modelling scoped in #21). Ghidra's emulator FloatFormat underflow bug (`docs/semantics.md`) could be reported upstream.
  - F2I's 8/16-bit destinations from F16/F32/F64 are now native with SM89 evidence (2026-10-29). Narrow BF16 and predicate outputs remain opaque. The CX 64-bit-source F2I/I2F classes lost their untested runtime fallback (2026-10-22) and remain opaque.
  - SM75 mixed half precision (2026-10-29): compiler-backed inferred models
    now cover F32 inputs to HADD2/HMUL2/HFMA2 and two-input HADD2.F32.
    Mixed F32 inputs with FTZ/FMZ stay guarded where flush ordering is unknown;
    NaN result bits use the shared SM89 model by inference. No SM75 GPU
    observations exist. SM80 forbids the two-nonzero-input HADD2.F32 encoding.
- SM107 semantics still inferred (2026-10-14; the rest has ptxas 13.4 / PTX 9.4 / cuda_fp8.hpp evidence, `docs/semantics.md`): Rd[31:16] of the scaled F2FP downconverts (taken as Rc[15:0]; ptxas passes 0), VISET's packed 16x2/8x4 lanes (ptxas only emits .S32/.U32), NaN results of FH*2's F16/BF16 outputs, and `.FTZ` of the F16x2-result FHADD2/FHMUL2 (PTX defines `.ftz` for half types generally, not in §9.7.5). Opaque: FH*2/FFMA2 `.FMZ`, `.NP` on broadcasts, UE5M3 upconverts, E8 downconvert. An SM107 GPU would settle all of them.
- LEPC's value (2026-10-14): CuLifter writes 0 and ptxas emits no LEPC for SM89 indirect calls (relocated MOV return addresses instead). One SM89 probe (`docs/hardware-facts.md`) gave the kernel's start if `c[0x2]` function pointers are absolute; an absolute anchor (a relocated code address, which our cubin loader doesn't apply) would settle it. LEPC stays opaque; `lepc__R_I_R`'s RSImm suggests an address relative to the next instruction, but plain LEPC's base is unknown.
- ELECT (SM90+) follows PTX `elect.sync` without hardware evidence; its `Pp` form and `.IGNOREKILL` are opaque.
- FTZ cost of native FMZ (2026-10-20). FMUL/FFMA `.FTZ` and `.FMZ` share one body (`select_in`), and FTZ forms execute about 9-17 more p-code operations than before FMZ was native (`ffma__RRR_RRR` 48 -> 65). Each factor's hoisted value table (`Lower.sel` -> `shared_subtrees` -> `value_table`) still recomputes the zero test, since a table can't reuse another's values, and FTZ forms evaluate the test and AND it with a decode-time 0. Testing the unflushed factors (done) removed the duplicated flushes (81 -> 65); testing the encoded factors would save one more op per form but made every language about 45 KB larger. The rest would need values shared by hoisted tables computed once in the parent into named temporaries before `build`ing the choice. That costs pseudo-register writes in p-code (check decompiler output), a write-before-build invariant (a stale read would see the previous instruction's value), and a `cost()` change ("a choice's arms can't reuse values") that shifts merging and sizes in every language; SM90 exact has about 181 KB of headroom.
- Sharing strategies for `.sla` size (2026-10-22; the compromises are listed in `docs/sleigh.md`). Two candidates, untried: (1) the rounding mode as a decode-time value rather than a string argument of `fadd`/`fmul`/`ffma`, so RZ/RP/RM share one directed-rounding body (`Lower.directed` differs only in the final step) instead of the merger keeping a whole body per mode, as FFMA2/FHADD2/FHMUL2 do on SM107; (2) a `cost` that charges a hoisted value table by its references across the whole language rather than in full to every class, so the merger credits tables that many classes share instead of preferring whole-body copies. (3), next (chosen 2026-10-22): pass values from a body to its choice subtables through temporaries written before an explicit `build` (as `SEMTMP` registers hold wide values), so a choice reuses the body's loads and computed operands. That removes the repeated constant loads the load-aware `cost` (`LOAD_OPS`) now trades against whole-body copies (FP64 c[]/cx[] forms: ~79 KB on SM89/SM90), the FMZ zero-test recomputation (FTZ cost entry above) and FFMA2/FHADD2's per-rounding-mode bodies; its costs are listed in that entry.
