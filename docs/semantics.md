# Instruction semantics

Value semantics for the generated languages: how families are written, how they reach SLEIGH,
the exact and readable floating-point lowerings, per-opcode behavior and evidence, the runtime
ABI, and how it is built and verified.

Contents:
[1. Framework](#1-framework) ·
[2. SLEIGH lowering](#2-sleigh-lowering) ·
[3. Exact and readable floating point](#3-exact-and-readable-floating-point) ·
[4. Integer](#4-integer) ·
[5. FP32](#5-fp32) ·
[6. FP64](#6-fp64) ·
[7. Packed FP16](#7-packed-fp16) ·
[8. Conversions](#8-conversions) ·
[9. Control flow](#9-control-flow) ·
[10. Memory and special registers](#10-memory-and-special-registers) ·
[11. Runtime primitives](#11-runtime-primitives) ·
[12. SM107](#12-sm107) ·
[13. Runtime ABI](#13-runtime-abi) ·
[14. Build and verification](#14-build-and-verification) ·
[15. K backend](#15-k-backend)

Reading notes:
- Hardware evidence is SM89 (RTX 4070 Laptop GPU) and SM90 (H100 NVL); `docs/hardware-facts.md`
  records what it established. Everything on other architectures is emulator-verified against
  independent references (`tests/refs/`), PTX/CUDA documentation or ptxas lowering, never
  GPU-measured.
- Ten architectures are modelled (SM75, SM80, SM86, SM89, SM90, SM100, SM101, SM103, SM107, SM120),
  each with an exact and a readable language: 20 languages. Counts below of "nine architectures" or
  "18 languages" are results obtained before SM107 was added and cover the other nine.
  `processor/SASS/semantics/coverage.json` is authoritative for what is native where.

## 1. Framework

### Families
- A family is a Python function over the md-decoded instruction (`@family('IMAD', 'UIMAD')`,
  `src/sass/semantics/family.py`) returning an ordered statement block (see
  [ordered statements](#ordered-statements)). Pure calculations use `sass.semantics.bitvec`
  expressions; `assign_from_inputs` captures inputs and calculates all right-hand sides at its
  statement position, then writes destinations in declared order. One definition serves
  `sass.semantics.lifter.lift` (Ghidra-free semantics, evaluated by `sass.semantics.evaluate`), the
  native emulator and the SLEIGH backend `src/sass/sleigh/lower.py`.
- Every opcode with semantics is a family. `src/sass/semantics/operations.py` only routes a class to
  its family (`emit`) and `dispatch`es the native body behind decode-time selector patterns, with the
  opaque call for the rest (see [routing](#routing-fallbacks-and-status)).
- Modules: integer (`integer.py`, including UP2UR), FP32/FP64/packed-half/packed-pair floating
  (`floating.py`, including HFMA2.MMA), conversions FRND/I2F/F2F/F2I (`convert.py`), F2IP (`f2i.py`),
  F2FP except stochastic rounding (`f2fp_rs*`, opaque) (`f2fp.py`), control flow (`control.py`), memory
  and special registers (`memory.py`), runtime-executed operations (`runtime.py`).
- `atomic.py` supplies global and shared integer atomic updates, floating atomic ADD, ordinary SC
  fences and async-proxy fences;
  `asynchronous.py` supplies copy issue, commit, and wait effects and ACQBULK; `matrix.py` supplies
  unexpanded 16-bit M88/MT88 matrix loads and direct HMMA F16/BF16/E6M9/1688/16816 and TF32/1684/1688
  arithmetic with F32 accumulators, plus F16/1688/16816 with packed F16 accumulators and outputs for
  both packed shapes, including source negation and accumulator predicates. Matrix arithmetic is
  defined over values; only lane access is a primitive. The SM89 BF16/TF32 alignment floor comes from
  local hardware; other architectures' grouping, precision and floor are inferred from published
  tensor-core models. F16 output staging on other architectures is inferred from those grouping
  models and SM89 rounding observations. E6M9 source forms are exposed on SM86/SM89/SM90. SM89
  synthetic SASS observations establish their eight-product stages; SM86/SM90 staging remains
  inferred. This does not establish PTX compiler emission of E6M9 HMMA. See
  `docs/hardware-facts.md`. Unsupported selectors retain opaque fallbacks; the form inventory in
  `research/additional-opcodes/inventory-current.json` separates these from evidence.
- Compiler traces of the thirteen retained opcode probes (atomics, asynchronous copies, matrix):
  ptxas 13.0.88 with PTX 9.0 compiles all thirteen on SM80/86/89/90/100/103/120 and six on SM75 (the
  `16816`, BF16 and async-copy probes require SM80); it does not recognize SM101 or SM107. ptxas
  13.4.92 with PTX 9.4 compiles all thirteen on every modelled architecture except SM75, which
  compiles six. The SM101 model is traced using compiler target `sm_110`, following the target rename
  documented in the PTX ISA; the trace records this mapping explicitly. SM107 needs the newer PTX
  version. Generated sources, commands, hashes, emitted words and missing opcodes are in
  `research/additional-opcodes/compiler-probes.json` (13.0.88) and `compiler-probes-13.4.json`;
  `compiler-13.4-identity.json` pins the official wheel and compiler hashes. These traces establish
  encodings, not numerical or synchronization behavior.
- Static answers are Python values that SLEIGH enumerates; operand values are expressions. The
  static API:
  - `i.select_fork(name)`: a selector's label, one family body per label.
  - `i.select_lookup(name, {label: expr})`: the value a selector chooses, as one decode-time choice
    instead of a fork per label (FSETP's comparison, shared by Pu and Pv). `i.select_lookup_const`
    is its constant case (label -> number tables). `i.select_in(name, labels)` forks on label
    membership. `i.select_bits` builds decode-time bit-selection tables (PRMT).
  - Modifier bits `i.operand_negated/absolute/inverted/notted`, `i.is_zero`, `i.has_operand`,
    `i.static` (immediates of at most 8 bits), `i.static_low(name, bits)` (only the low bits of a wide
    immediate: UP2UR's 7-bit predicate mask; SLEIGH constrains a sub-field).
  - `a if c else b`, `and`/`or`/`not` are rewritten so they work on both static and dynamic values.
- A family that never asks about a selector, modifier bit or defaulted numeric operand models only its
  md default: any other value is unmodelled (opaque). Selectors without an md default
  (`/ONLY64:size`, `/XORONLY:xor`) must be asked. `i.ignore(name)` marks an operand irrelevant to an
  encoding (ISETP's Pr without .EX). Operands with bracketed parts (C, CX, A, DESC) are values, not
  selectors, even where the type names an md enum.
- Verification roles: `@family(..., modifier_roles={"cop": "hint", "sem": "effect"})` declares roles
  local to that family. Valid roles are `value`, `hint` and `effect`; an undeclared modifier is
  value-affecting. These declarations only control input-profile reuse and report labels; they do
  not change legality, native guards or exhaustive support counts. Memory cache hints and consistency
  qualifiers remain part of three-way verification. Exact runtime event arguments check their
  emulator effect contract, independently of the value reference.
- Floating point in the IR: `fadd`/`fmul`/`ffma` (rounding mode, FMUL's 2^k scale),
  `flt`/`fle`/`feq`/`fnan`, `fconv`, exactly rounded (`sass.semantics.fp.softfloat`) in
  `lift`/`evaluate`. FTZ (branch-free), SAT and min/max NaN/zero rules are family IR
  (`floating.py`). The SLEIGH lowerings are in [section 3](#3-exact-and-readable-floating-point).
- `concat` stores all operands directly, most significant first, with width equal to their summed
  widths. `concat(x)` returns `x`; zero operands raise `TypeError`. Explicitly nested concats remain
  nested so lowering can preserve shared intermediates and avoid extra widening of sub-byte parts.
  Extraction simplifies slices contained in any one operand; slices crossing operand boundaries
  remain extracts.

### Ordered statements
`sass.semantics.ordered` defines the statement language every family returns: explicit register and
memory reads and writes (`ReadMemory`, `WriteMemory`, with explicit spaces and addresses), temporary
assignments (`Move`), conditional blocks with typed results, atomic blocks, runtime operations
(`Special`), and terminal transfers.
- Expressions in these bodies cannot read state; ordered bodies reject `bitvec.primitive`
  environment expressions. Temporaries have one definition, branch-local values escape only through
  declared results, and atomic blocks reject nesting, suspension, and external transfers.
- A lifted `ReadMemory` or `WriteMemory` carries the decoded `semantics` and `scope` selectors when
  its instruction defines them. `LDG.STRONG.SYS` and `STG.STRONG.SYS` carry `STRONG` and `SYS` on
  their memory accesses alongside the address, space and width. The read and write of an ATOMG, RED
  or REDG both carry the instruction's selectors. Selectors absent from the encoding
  class are `None`.
  The existing `sass_memory_order` operation handles validation of the encoded memory controls.
- A `temp` expression refers to an already bound temporary; it does not execute an operation.
  `Move(q0, 5)` binds the value, and `q0 + 1` uses it. The `Expr.op` field tags expression nodes,
  including constants and temporary references.
- `Builder.assign_from_inputs` captures its right-hand sides at that point in the body and then
  writes destinations in the supplied order. Captured inputs and shared pure calculations are reused
  within this assignment. Conditional memory accesses remain inside their selected branch.
- Unresolved instructions retain an explicit reason and unsupported predicate; supported predicates
  are captured and branched on within their bodies.
- Runtime operations have shared typed definitions in `sass.semantics.ordered.OPERATIONS`, recording
  argument and result types, state access, suspension, and documentation;
  [the generated runtime reference](runtime-operations.md) comes from
  `python -m sass.semantics.ordered_runtime`. Argument-only numerical functions, including MUFU
  calculations, remain expressions. Warp snapshots and barrier tickets have opaque types; runtimes own
  their numeric handles until explicit runtime cleanup. See [section 11](#11-runtime-primitives).
- Execution: the Python frame records its statement position, temporaries, pending operation, and
  outcome. Earlier writes remain visible during suspension and after faults. Resumption polls the
  pending operation and continues after it, without issuing the operation again. PC changes only when
  the body completes. Native functions without suspension use ordinary local variables; resumable
  functions retain only temporaries needed after a possible pause. The native kernel generator
  supplies a separate function table for resumable bodies; non-suspending bodies that use
  runtime-owned state have their own ordinary function table and share the same per-block runtime
  without allocating frames. Typed native bindings cover retained-word reads, snapshot calculations,
  and handle release; they avoid the generic operation-name dispatcher while retaining type, lifetime,
  and result validation.
- The shared scheduler's callback protocol distinguishes completion, suspension, and faults. It
  retains the selected predicate through suspension and counts and traces instructions only on
  completion. Suspended lanes let peers proceed at later PCs. Native comparisons and profiling of the
  cooperative cost are in `docs/emulation.md`.
- In SLEIGH the form merger merges pure values at compatible statement positions; see
  [section 2](#2-sleigh-lowering).
- Definition-inspection tests (`tests/test_definitions.py`) reconstruct pure expressions from ordered
  statements: only captured register inputs, temporary calculations and conditional block results.
  This test-only inspection rejects memory/state operations, repeated temporary definitions, and
  register reads after writes. Constant F/T comparisons and PRMT's unselected input are replaced with
  zero arguments without reading the unused source registers.

### Defined operators
Defined operators let an operation's name survive in lifted IR for consumers (sass2cu's C++ and ONNX
recognition) without changing what anything computes (requested in sass2cu's integration plan,
`nvdisasm-re-integration-plan-2026-10-22.md`, section 4, item 1).
- **An operator per definition.** `@definition("ftz")` on a family function makes a call build
  `op("ftz", x)`, an ordinary interned node. Its expansion is the function (staged like a
  `@helper`) applied to the arguments, registered in `bitvec.DEFINED` with the docstring's first
  paragraph as its English description. `@helper` functions remain macros.
- **Names.** A label is a template over plain parameters (`"cvt.{dst}.{src}"`), or a namer that puts
  constant decode-time choices in the name and drops those arguments. In the lifter that gives
  `f2fp.pack.rz.bf16x2.f32(R2, R3)`; otherwise it falls back to the general `f2fp.pack(<fields>, a, b)`.
  A name must determine what it drops: every call of a label with one operand count must agree on
  the dropped arguments and flattened operand widths, or `definition` raises `TypeError`. That is
  how the expansion rebuilds them. Labels use only ASCII letters, digits and dots; replacing dots
  with underscores gives distinct C++ names. Names follow PTX where it has the operation, are not
  exact otherwise, and compose (`min.f32(ftz(R2), ftz(R3))`). A name belongs to one definition.
- **Opaque and never folded.** Defined operators are not in `OPS`, so neither they nor their parents
  constant-fold: `fadd(ftz(0x1), c)` stays as written, and no simplifier rule looks into one.
  `is_const` doesn't see through them, so a family's constant shortcut doesn't fire on one: the
  structure differs, the values never do.
- **Lowering.** `bitvec.lowered` replaces each defined operator with its expansion (lowered too,
  `sel` arms included). It rebuilds only the changed paths, through `op`, so they simplify and fold
  as if the family had built the expansion in place. Reusing an already lowered defined expression
  preserves its node ID, so memoized predicate values cannot collide with captured temporaries. Every
  consumer that needs plain bitvector operations lowers:
  - SLEIGH, before any pass (`lower.lowered_outputs`), so it has no labels and defining an operator
    leaves the slaspecs byte-identical (checked on SM75/89/90/100/120, exact and readable). The
    readable lowering's NaN stripping never meets an operator.
  - `evaluate`, at its root.
  - `cxx.Lower`, per operator: the place for a per-operation C++ fast path.
  - `primitive_names` and `cxx.Lower.lazy`, since an expansion may hold a runtime primitive.
- **Printing** (`bitvec.show`): operators print as calls, a constant expression's value after it
  (`... = 0x3f800000`), and with `describe=True` the descriptions. `expand=True` prints the lowered
  expressions with each expansion pointing at its operator. A leaf result (a constant, a register)
  gets no pointer: any operator could have produced it. Runtime primitive calls print with a
  `primitive_` prefix, such as `primitive_lane()` and `primitive_ballot(P0)`.
  `bitvec.primitive_label(name)` supplies the same labels to other renderers; operation names and
  the `sass_prim_<name>` runtime ABI keep their own spelling.
- **Structural tests.** A family test of a subexpression's `.op` stops matching when that
  subexpression is an operator. The only one is `fpformat.narrow`'s `nanresult` test, which sees
  its raw input, not an operator. Check `.op ==` uses before defining an operator whose output they
  see.
- **Which functions are definitions.** When the semantics needs a helper for an operation, that
  helper is a `@definition`; an operation written inline from IR operators (IADD3's carry-out,
  LEA's shift-add, IMAD's a * b + c) needs none. Exceptions stay `@helper`s or plain functions: a
  definition's internal pieces (`ordered_minmax`, `round_integral`, NaN tests, primitive comparisons), kept
  out of the contract so families can be restructured, and anything that can't be an operator (it
  asks the instruction, taking `i`, so it must run while the family does since SLEIGH enumerates
  rows from its questions; or it returns a tuple or None). `bitvec`'s own min/max/abs are IR
  building blocks, not family helpers.
- **Decode-time choices as arguments.** A definition whose body differs by a selector that a family
  reads through small `select_lookup` tables (HMNMX2's lane format, the F2FP upconverts' source
  format, PRMT's immediate selector) takes a code instead: `i.select_lookup_const` of each label's
  index (or `select_bits` of each value). Its expansion reads the code with `bitvec.chosen`, which
  gives `f(code)` for a constant (the lifter, which names the format) and rebuilds a `sel` of
  constants as the same `sel` of `f`'s values (SLEIGH: the same keys, rows and collapse
  `select_lookup` builds). SLEIGH is then unchanged.
- **PRMT selectors.** Every mode takes three 32-bit operands, including immediate selectors. The
  family zero-extends its small decode-time choices: four independent nibbles for IDX, one 1- or
  2-bit choice for other modes. The expansion extracts the relevant bits, unwrapping the zero
  extension and concatenation; constants or choices with constant arms use `chosen`. Other selectors
  use the run-time expansion, so the registered expansion also works on arbitrary 32-bit parameters.
  Static and dynamic forms share a label; full slaspecs are byte-identical on all ten architectures in
  both exact and readable modes.
- **Fallback metadata.** General `f2fp.cvt`/`f2fp.pack` calls materialize plain destination fields,
  rounding flags, SATFINITE and RELU as constants with the widths of their decode-time counterparts,
  so plain and symbolic metadata share one operand-width signature. Defined labels spell the
  fixed-point format S2_6 as `s2.6` to stay within the label alphabet.
- The defined operators:
  - Float operand modifiers: `abs.f<w>`, `neg.f<w>` (`family.float_abs`/`float_neg`, used by
    `fvalue` and the conversions' sources; SLEIGH's `Symbolic.modified` lowers one before
    recognizing its mask).
  - Float: `ftz`/`ftz.bf16` (`floating.flushed`, a mask rather than a select, shared by
    FADD/FFMA/FMNMX, the packed lanes and FRND/F2I's input `.FTZ`; implied IEEE half/double use
    `ftz.b16`/`ftz.b64`), `fmz` (HMUL2), `sat.f16`/`sat.f32`, `fchk.divide`; comparisons
    `setp.<cmp>.f32` (FSETP/FSET/UFSETP) and `setp.<cmp>.f64` (DSETP), including MIN/MAX. The
    comparison takes the two modified operands and returns one bit; FTZ, predicate combination and
    FSET's result conversion remain outside the operator.
  - FP64 arithmetic: `add/mul/fma.<mode>.f64` (DADD/DMUL/DFMA). Their NaN result comes from the
    registers before -/|.| (`sass_nan`), so with a modified operand those registers follow the
    operands as NaN sources: `fma.rn.f64(-R2, R4, R6, R2, R4, R6)`.
  - Half arithmetic: `add.rn.f16`, `mul.rn.f16`, `fma.rn.f16` take two, two and three F16 encodings,
    respectively, and return one F16 encoding with one RN rounding and canonical positive NaN
    `0x7fff`. `fma.rn.bf16` applies the analogous BF16 contract. Instruction-level flushing, SAT and
    RELU remain outside these definitions. `widen.f16.f32` preserves finite values, signed zeros and
    infinities exactly; every NaN becomes `0x7fffffff`, measured for SM89 HADD2.F32. This is the
    widening instruction's contract, separate from F2F conversion selectors.
  - FP16/FP32 arithmetic shape contract: at widths 16 and 32, `bitvec.fadd`, `fmul` and `ffma` build
    exactly these shapes before constant folding:
    ```text
    nanresult(fadd(a, b, mode), canonical_nan)
    nanresult(fmul(a, b, mode, scale), canonical_nan)
    nanresult(ffma(a, b, c, mode), canonical_nan)
    ```
    `canonical_nan` is a same-width constant: `0x7fff` for FP16, `0x7fffffff` for FP32.
    No NaN-source operands are needed. `mode` is the rounding mode; `fmul` always carries
    `scale`, including zero, and computes `a * b * 2^scale` rounded once. Operand and result
    modifiers remain outside this arithmetic shape. sass2cu recognizes this structure to emit
    CUDA intrinsics; changing its operator names, argument order, nesting or NaN representation
    is a consumer-visible change.
  - Min/max: FMNMX `min/max[.NaN][.xorsign.abs].f32` or `fmnmx…` with a register predicate; FMNMX3
    `min3/max3…`; HMNMX2 lanes `min/max[.ftz][.NaN][.xorsign].<f16|bf16|e6m9>` or `hmnmx…`, and
    `….is.a`; the readable lowering's `min.readable.f32`, `min3.readable.f32`. Integer
    `min/max.<s|u>32` (IMNMX with PT/!PT, VIMNMX lanes) or `imnmx`/`vimnmx…`, and `relu.s32`.
  - Conversions: F2F `cvt[.<mode>].<dst>.<src>`; FRND `cvt.r<m>i.<fmt>.<fmt>`; F2I
    `cvt.r<m>i[.ntz].<s|u><n>.<fmt>`; I2F `cvt.<mode>.<dst>.<s|u><n>`; F2IP `cvt.rni.sat.<s|u>8.f32`;
    I2I `cvt.sat.<s|u><n>.s32`; I2IP `cvt.pack[.sat][.relu][.h1].<s|u><n>.s32`;
    `narrow.<mode>.<dst>.<src>` (`fpformat.narrow`: FADD2-style narrowing, HMUL2's BF16 forms;
    explicit NaN/overflow policies add `.<nan|overflow>.<signed>.<hex-magnitude>` so different
    policies have distinct definitions); F2FP `f2fp.pack…`, `f2fp.cvt…` lanes for every 16-bit,
    8/6/4-bit, S2_6, TF32 and up-conversion (`.scaled` with a UE8M0 scale), and
    `cvt.rn.bf16x2.ue8m0x2`.
  - Integer and bits: `abs.s32`, `mul.wide.<s|u>32` (IMAD.HI/WIDE), `bmsk`, `szext`, `shf`,
    `prmt.b32[.<mode>]` (always a 32-bit selector), `brev.b32`, `popc.b32`, `bfind[.shiftamt]`,
    `dp4a`/`dp2a`, `vabsdiff4`, `lut3` (PLOP3/UPLOP3), `logic3.b32.<table>` (LOP3/ULOP3).

  Tests: `tests/test_definitions.py`.
- Not defined: the readable lowering's other plain formulas, primitive comparisons and other predicate
  logic (already readable), moves, memory and control flow. MUFU and the warp primitives are primitive
  nodes, named already.
- SLEIGH keeps selected expensive definitions as shared subtables to fit the language size limit;
  see [shared subtables](#shared-subtables-and-the-language-size-limit).

### For consumers

The supported interface is the lifted IR's defined-operator labels, operand signatures and
meanings, plus the generated-function API below. Consumers should pin the repository revision
and review the dated change notes when updating it.

- **Labels and signatures.** Labels contain only ASCII letters, digits and dots
  (`[A-Za-z0-9.]+`), with case significant. A label plus its operand count fixes the ordered
  operand widths, result width and meaning, including any decode-time arguments omitted from
  the call. Operand-count variants may differ; widths alone do not select a different form.
  The registry checks these invariants when a form is encountered. The vocabulary may grow
  as more instructions are lifted; registration happens in the current Python process.
- **Values.** Operands and results are bit patterns of their declared widths, including floats
  as IEEE encodings and predicates as one-bit values. Signed interpretation belongs to the
  operation. C++ callers must clear bits above each operand's width; generated results also
  have those bits clear.
- **Floating-point shapes.** The FP16/FP32 `nanresult(fadd|fmul|ffma(...), canonical_nan)`
  shapes documented above are part of the interface, including argument order, rounding mode,
  FMUL's scale and the NaN constants. Rounding modes are RN, RZ, RP and RM.
  Operand/result modifiers remain outside that shape.
  FP32/FP64 comparisons are `setp.<cmp>.f32`/`setp.<cmp>.f64`, with two modified operands
  and a one-bit result; FTZ and predicate combination remain outside the comparison.
- **Expansion boundaries.** Use `bitvec.DEFINED[label].expand(*operands)` to obtain an
  operator's meaning as IR, or `bitvec.lowered(expr)` to expand a whole expression.
  Expansion structure, internal helpers, simplifier output and generated C++ temporaries
  are implementation details. Consumers may evaluate or generically translate an expansion,
  but must not recognize an operation by matching its internal structure.
- **Truth tables.** `lut3(T, p, q, r)` has operand widths `(8, 1, 1, 1)` and a one-bit
  result: bit `(p << 2) | (q << 1) | r` of `T`. The table is an operand, not part of the
  label. PLOP3 and UPLOP3 use one call for each output after applying input inversions;
  instruction guards and aliased-output ordering remain outside the operator.
  `logic3.b32.<table>` takes three captured 32-bit values; the table is part of the label.

Consumer-visible change notes. Future changes to an existing label's meaning or signature, or to a
contracted arithmetic shape, must add a dated note here.

- **2026-10-26:** named FP32/FP64 comparisons became `setp.<cmp>.f32`/`.f64`.
  PRMT labels always take a 32-bit selector, including immediate forms.
  FP16/FP32 arithmetic shapes became an explicit contract. Narrowing labels distinguish
  explicit NaN/overflow policies; fixed-point labels spell S2_6 as `s2.6`.
- **2026-10-27:** added the generated-function API and host/CUDA floating-point backends.
  Native emulation defaults to the host backend and generated calls, with reference/inline
  options retained. Added `lut3(8, 1, 1, 1) -> 1` for PLOP3/UPLOP3; its lookup expansion
  and instruction values are unchanged.
- **2026-11-07:** added `logic3.b32.<table>` for LOP3/ULOP3; its expansion is the existing Shannon
  truth-table expression.

#### Generated C++ definitions

`sass.emulate.definitions` generates pure functions from the defined operators a consumer has
lifted. The definitions and their operand-count forms must first be registered in the same Python
process, normally by lifting instructions. There is no persistent registry or prebuilt header:

```python
from sass.assemble import assemble_instruction
from sass.emulate import definitions
from sass.semantics import lifter, ordered

word = assemble_instruction("SM89", "FMNMX.FTZ R0, R2, R3, PT")
semantics = lifter.lift("SM89", word)
roots = (value for statement in ordered.linearize(semantics.body)
         for value in ordered.statement_values(statement))
uses = definitions.definition_uses(roots)
header = definitions.definitions_header(uses)
# Write header to a file the consuming C++ translation unit includes.
# The consumer can emit sass::def::min_f32(sass::def::ftz(a), sass::def::ftz(b)).
```

- `definition_uses(exprs)` returns a set of `(label, operand_widths)` pairs. It traverses the
  original expressions and their arguments, collecting nested operators without expanding them.
  Pass the expression roots from every statement, including branches and runtime arguments.
- `definition_name(label, widths)` returns the unqualified C++ name in `sass::def`, replacing
  dots with underscores. A label and operand count fix the operand widths. Different operand
  counts produce overloads; widths alone cannot distinguish overloads because `Bits<W>` aliases
  the same storage type for multiple widths.
- `definition_function(label, widths)` returns a complete `SASS_HD inline` function inside
  `namespace sass::def`. Its operands and result are `sass::Bits<W>`: `uint64_t` through 64 bits
  and `sass::u128` through 128 bits. Callers must supply unsigned bit patterns with all bits above
  each operand's declared width zero; results obey the same invariant.
- `definitions_header(uses)` returns a self-contained header including `sass/fp.hpp` and
  `sass/bits.hpp`, with each requested function once in deterministic order. Each function
  fully expands nested definitions, so no dependency order is needed.

Unknown or mismatched forms, invalid C++ names and ambiguous signatures raise `ValueError`.
Expansions requiring registers, memory loads, runtime primitives, unresolved decode-time selectors,
unbound parameters, or widths above 128 bits raise `NotImplementedError`. Generation failures name
the label and operand widths. The source of an expansion and the generated temporaries are not a
stable interface.

The generated functions use the backend selected by `sass/fp.hpp`: host floating point by default,
softfloat with `SASS_FP_SOFT`, and CUDA intrinsics in device code. `SASS_HD` makes the functions
available to both host and device compilation; ordinary `inline` allows multiple translation units
to include the header. Backend arithmetic produces positive canonical quiet NaNs; conversions
preserve the source NaN sign with the destination's canonical payload. The enclosing IR applies
the instruction's NaN policy, including FP16/FP32's `0x7fff`/`0x7fffffff` and FP64's
NaN-source rules. Consumers calling the backend directly must also apply that policy.

Host builds need `FLT_EVAL_METHOD` 0 (SSE2 math on x86-64; any ARM64), C++20, no fast math or
floating-point contraction, rounding mode support, and no subnormal flushing or default NaNs
(MXCSR FTZ/DAZ, bits `0x8040`, on x86-64; FPCR FZ/FZ16/DN/AH/FIZ, bits `0x3080003`, on ARM64), as
the native runtime requires. Generated headers do not check the control register: a consumer must
check those bits at startup and keep them clear during execution. The native runtime rejects them
when loading a library. CUDA builds need C++20, `-ftz=false`, `--fmad=false`, no `--use_fast_math`,
and matching CUDA/CCCL headers. For example:

```sh
c++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -frounding-math \
    -msse2 -mfpmath=sse -I src/sass/emulate/include consumer.cpp   # omit the SSE flags on ARM64
nvcc -std=c++20 -ftz=false --fmad=false -I src/sass/emulate/include consumer.cu
```

The native emulator uses the host backend and generated calls by default.
`SASS_CXXFLAGS=-DSASS_FP_SOFT` selects its reference backend; `definition_calls=False` selects
inline expansion in `codegen.fragments`, `codegen.semantic_fragments`, `codegen.kernel`,
`machine.Fragments` and `kernel.Kernel`. Header generation itself does not change those settings.

Validation discovers labels/signatures from manual and generated shared cases on every supported
architecture in both FP modes. Parameter expansions and purity are checked before compilation. The
regular native tests compare generated softfloat functions with Python `evaluate`, then host
functions with softfloat; CUDA tests check the same pure-function inventory with arbitrary argument
counts and 128-bit inputs/results. The separate `native_full` suite compares complete FP16
add/multiply and conversion domains and every discovered definition with at most 32 operand bits in
bounded C++ chunks. See
[invocations and timing](../tests/README.md#generated-definitions-and-complete-c-enumerations).
These are backend checks; instruction-form evidence remains separate.

### Operand values
- `src/sass/semantics/operands.py` (`Builder`) preserves exact register effects for all classes and
  builds operand values independently of assembly display.
- Encoded immediates retain their size, sign and scale; multi-field operands and inverse tables use the
  same md rules as the decoder. Floating immediates carry bits, including F64 high-word immediates.
- Modifiers are independent inputs; families apply them in the consuming type's context.
- Register operands use exact md spans and true/zero-register behavior.
- Constant operands load from `cbank` at `(bank << 32) | uint32(offset)`; LDC forms calculate an
  address before loading. Constant-bank widths: see [SLEIGH lowering](#2-sleigh-lowering).
- CX (`cx[URx][offset]`) is a bounded constant-buffer load on SM75-SM90 (the shared provider described
  under [BMSK](#bmsk-and-the-cx-bounded-load)). Other CX forms, descriptors, attribute memory and
  unencoded stateful operands use `sass_operand_value`: a context provider must supply their values;
  the implementation does not invent their address layouts.
- The md's `PR` operand (P2R/R2P) is a 7-bit value, P0 the low bit. `Predicate_vimnmx` (VIMNMX.pred,
  P0-P6, no PT) is a P-file register type; its Pu/Pv semantics are unknown (opaque).
- Special registers are a register file at offset 0x3000 named from the md `SpecialRegister` enum
  (`SR_CTAID.X`; `_64` views for CS2R.64). Emulation seeds them by name like any register; unseeded
  ones read 0.
- Spaces: `ram`, `cbank` (bank << 32 | uint32(offset)), `shared`, `localmem`. The identifier `local` is
  reserved in SLEIGH.
- Latency-only implicit resources are annotations, not guessed fixed registers.

### Routing, fallbacks and status
- Encodings a family doesn't model go to the opaque call. There is no implicit runtime-primitive
  fallback; forms without a case or evidence, such as F2I/I2F's CX 64-bit sources, are opaque.
- Unknown conventions remain opaque: SM107/SM120 extra IMNMX predicates, extended memory and the
  descriptors of opcodes without a family, branch-stack CALL/RET depth changes.
- Every opaque fallback of a class with an md `BRANCH_TYPE` keeps its control flow
  (`Builder.flow`): direct targets (RSImm relative, UImm absolute) and returns use
  `taken = call(...); if (taken == 0) goto <untaken>; goto/call/return`, indirect targets use
  `dest = call(...); goto/call [dest]`. This matters because SM90+ spell BRA defaults
  `nocond__div_conv`/`nodepth_bra`, so an opaque BRA variant must still branch. Guards on default
  selectors use the md default (`sass.sleigh.gen.default_value`). `test_pcode_dataflow` also checks
  Ghidra's flow type against `BRANCH_TYPE` per class. Opaque control-flow variants retain md branch
  properties in the manifest; they need a handler to execute their control effects.
- Status meanings (`coverage.json`, per class):
  - `native`: an override has a supported class shape. Selector guards can still choose an opaque
    fallback, so it does not mean every encoding in the class has value semantics.
  - `primitive`: native semantics that use runtime primitives (a row when its outputs use one, a
    class when all its modelled rows do); the runtime computes them from their arguments or rejects
    a missing context or an unmodelled approximation.
  - `opaque`: the md's register effects, registers and immediates are passed without asserting a
    result. Rejected class selectors are reported as opaque.
- Coverage files: `--coverage` writes a detailed manifest `sass_smXX_coverage.json` beside each `.sla`
  (operand inventory, input order, output widths for every span variant, native selector guards).
  Each variant's combination table is restricted to the raw field domain that selects its register
  spans (#79). Merging preserves differences between those domains even when a modifier is constant
  within a variant. Impossible narrow-destination/wide-size rows therefore cannot make legal
  `.64`/`.128` loads appear partially native; actual overlapping native/opaque rows still do.
  The manifests are generated, not committed; the runtime needs none (primitives carry their
  arguments).
- [`coverage.json`](../processor/SASS/semantics/coverage.json) is the committed compact ledger for all
  architectures. Verification evidence is per class, derived from the tests into
  [`evidence.json`](../processor/SASS/semantics/evidence.json): SM89/SM90 GPU fixture targets and
  shared cases, `tests/ptx` probes and reference emulator cases (`tests/evidence.py`), each with the
  forms it ran, encoded compactly (`sass.sleigh.modifiers.compact`; `expand` decodes a class's
  entry). A class without modifiers (MOV R,R, IABS, S2R) records its one, empty form
  (`"modifiers": []`, `[[]]`), so its evidence reads as that form having run.
  `sass.provenance.evidence(arch, word)` looks a word's class and form up: `{kind: architectures}`,
  reference and ptxas from the word's own architecture, gpu from every architecture whose GPU ran the
  same class and form (an SM80 word can be backed by SM89 hardware).
- `verification_forms.reference` separately records positive reference forms; raw `forms.reference`
  still includes diagnostic error/fallback checks. Interaction masks in `coverage.json` project these
  positive forms onto constrained three-way requirements and keep reference, GPU and PTX sources
  independent. Native support remains an exhaustive count. Declared operand rows let the case planner
  verify supported words within partial native forms too (#80). This changes selection and evidence,
  not value semantics: mixed operand rows keep their partial classification, and untested exact forms
  receive no provenance. Native/effect guards still reject opaque fallbacks.
- `uv run sass-census SMxx...` ranks classes in the real corpus by static occurrence and
  native/primitive/opaque status (each word's status is its family's decision for that encoding, via
  `lifter`; ~2 min per arch on 32 cores).

## 2. SLEIGH lowering
- Merging: compatible statement bodies merge their expression choices jointly, preserving temporary
  references and sharing across outputs. Incompatible statement structures use decode-time body
  alternatives. Stateful statements stay within their selected runtime branches. Pure alternatives
  over captured temporaries use caller-written scratch arguments and an explicit build at the
  calculation's position. Register operand subtables export locations; explicit reads capture their
  values at each statement position.
- In SLEIGH, operand modifier bits (|x|, -x, ~x, !P) are decode-time choices of the operand value,
  except on loaded operands (c[], cx[]), whose load each table would repeat. With `select_lookup` this
  keeps the enumeration small (FFMA has 6 modifier bits).
- md CONDITIONS are enforced for family classes (except conditions on scheduling hints alone);
  `sass-compare-ghidra` expects those words rejected. CONDITIONS that read a span field (sz, e:
  register range/alignment rules such as "sz=64 -> Rd even") are checked per span variant
  (`Gen.conditions(k, domain)`, `Gen.span_variants(domains=True)`), with the span fields narrowed to the
  variant's values, not in the root pattern: at the root they multiplied the global decision tree
  (SM89 10 -> 76 MB with the memory families).
- Native selector checks are decode-time constraints, with separate opaque constructors. Encoded
  scalars use anchored constructor actions (`inst_start * 0 + expression`): unanchored computed
  exports crash Ghidra 12.1's native compiler. Register-view aliases avoid redundant snapshots;
  multi-output calculations capture inputs before writes.
- Constant folding: expressions over constants and plain immediate fields are computed while decoding
  (`sass.sleigh.lower.Fold`: a constructor action exports the constant; comparisons and `ite` are
  carries of 64-bit masked sums), so the HFMA2.MMA constant move is one COPY. A `c[][]` operand's
  address is a decode-time constant (`Gen.immediate_text`, shared with `Fold`), so its load is one
  LOAD. Float immediates with a `convertFloatType` rule fold too when every encoding of the format
  selector picks the same layout (`Gen.float_formats`; F64 supplies the high word, F16/E8M7/E6M9 are
  the packed bits). SM90 declares half immediates as `F64Imm` converted to F16 or E8M7 by `ofmt`
  (SM89 declares `F16Imm`); these fold as well, so the immediate forms of HMNMX2/HMUL2/HSET2/HSETP2
  and F2F upconversions do not recompute their immediate's NaN tests at run time.
- Known zero registers: a register the constructor can only encode as RZ/URZ/PT is that constant in
  the family IR, so it folds like lift's: pseudo-op variants pass the operand values their pattern
  fixes (`Builder.known`, from `Gen.pseudo_variants`), and IMAD.MOV `Rd, RZ, RZ, Rc` is `Rd = Rc`.
  Where a register may or may not be RZ, no zero choice is made: it would shorten only the RZ path,
  and the cost counts the longest. Encoded RZ/URZ inputs become constants before constructing
  expressions, avoiding run-time zero extension, concatenation with zero and shifts by zero in raw
  P-code.
- Decode-time choices (PRMT and similar): a single-use choice exports its zero-extended result when
  needed, so byte slices do not need a COPY solely to cross a subtable boundary. A choice with a
  constant arm exports the constant itself (no COPY), and a concatenation chain is one full-width OR
  of shifted parts, constant parts merged and zero parts dropped (an inner chain of sub-byte parts
  stays nested when widening them would cost more zexts: I2IP.24). Separate bit-slice choices hide
  their constants from the expression combining them, so `constant_slices` gives each row one more
  choice: when every bit-slice choice of an immediate picks a constant arm and the whole output then
  folds to a constant, that constant (`PRMT R3, R2, 0x7654, RZ` is one COPY of 0). This adds one
  constructor per affected row, not a product over slices.
- Unused operand values and unreachable subtables are omitted; shared value tables are evaluated only
  when used. `sass-build-languages` rejects unused-temporary diagnostics.
- Compact p-code: immediate/register MOV emit one operation, ordinary IMAD/IADD3 two, LOP3 XOR with a
  discarded predicate output three (regression fixtures assert these). LOP3 truth tables simplify to
  the boolean expression for the selected table; discarded predicate results elide their
  predicate inputs, while small residual calculations can remain to share the generated body.
  Dataflow checks still require exact reads/writes, adjusted for unused boolean/constant-comparison
  inputs and byte-width store sources; opaque fallbacks retain full md reads.
- Constant-bank widths come from md ISRC_<slot>_SIZE. For a `cx[][]` operand, whose md size is its
  64-bit header's, the width is the same operand's width in the class group's `c[][]` form (IMAD.HI/.WIDE's
  64-bit addend, SM89 GPU). Known md errors are corrected at load (`src/sass/md/fixes.py`,
  applied by `parse.load_classes`; `src/sass/md/data/` keeps the md as shipped):
  - SM75/SM80 F2F.F32/F16.F64's `c[][]` source is 64 bits, not the md's 32 (ptxas converts an `.f64`
    parameter in place, `tests/ptx/f2f/`).
  - SM75/SM80 IMAD.HI/.WIDE `c[][]` addends are 64 bits, not the md's 32 (their `cx[][]` forms and
    SM86+ say 64; ptxas adds 64-bit pointer parameters with `IMAD.WIDE.U32 R2, R2, R3, c[0x0][0x160]`).

### Shared subtables and the language size limit
Ghidra's `.sla` loader rejects languages over 16 MiB decompressed; `sass-build-languages` checks the
limit. Several lowerings trade operation count for size to stay under it:
- SLEIGH keeps selected expensive definitions as shared subtables. Their argument constructors
  preserve class constraints and fields determining operand spans. HMMA products/sums/fragments,
  scalar half/BF16 FMA, selected floating narrowing (`cvt.f16.f32`, `cvt.f16.f64`, `cvt.f32.f64` and
  the parameterized `f2fp.cvt` lane) and atomic floating ADD use caller-written internal argument
  registers, followed by an explicit build and an immediate result copy. Repeated calls in one
  constructor use distinct forwarding operands because SLEIGH rejects duplicate builds of one operand.
  Other constructors reuse those forwarding tables. Nested definitions use separate argument
  registers. Static NaN/overflow and unused rounding inputs stay bound in the shared conversion
  signature.
- Packed F16/BF16/E6M9 HMMA shares fraction-width and output-precision parameters and a common
  biased-exponent product representation. The format's fraction width determines its exponent mask,
  hidden bit, bias and product scaling. The shared body adds parameter operations to F16 P-code, but
  avoids duplicating matrix constructors. Packed dot products, alignment, normalization and half
  accumulator expansion are shared independently. A stage returns four 32-bit cells: F32 bit
  patterns, or zero-extended F16 bit patterns that its caller packs. Tensor half accumulators reuse
  the same exact `cvt.f32.f16` definition as ordinary conversions; every F16 encoding is checked
  against the independent conversion reference. Sharing stages adds an output-mode choice in P-code
  while eliminating duplicated dot-product bodies; computing parameters from the fraction width
  instead of selecting per format reduced sampled HMMA operation counts by 13.9–15.1% against
  `4e99cda`.
- Costs of sharing, measured as raw p-code expansion: shared half-to-float conversion adds 1–2
  operations to sampled register forms, and sampled immediate forms grow from 44 to 118 operations
  because the shared body cannot fold their argument. Sampled F2FP register forms grow from 149 to
  174 operations, immediate forms from 123 to 174. Execution time and decompiler simplification
  require separate comparison. Sharing FP64 FMA or the outer 16816 fragment instead increased
  compiled size, so they are not shared.
- Small predicate results share a body when their extra inputs can be elided without reading
  discarded predicates. Decode-time substitutes handle inputs used only by those results. Larger
  savings and complete-discard cases keep separate bodies. Constant completion predicates never need
  a second body.
- FFMA/FMUL FTZ and FMZ share one body (see [FP32](#fadd-fmul-ffma-fsetp)); LOP3's larger truth-table
  expansions are shared across operand forms (see [LOP3](#lop3-and-plop3)); swizzles and HMNMX2's
  per-format NaN test/order are `select_lookup` values (forking on them made SM90 18.75 MB);
  conversion rounding modes and formats are decode-time lookups (forking made SM86 exceed 16 MiB).
- SM107 exact is the largest language: 16,735,261 bytes after CCTL.D.IVALL (16,734,092 before;
  16,774,025 before the CCTL conversion sharing). Numerical and dataflow validation covers matrices
  and conversions in all twenty languages (191,390 shared cases for the conversion sharing), with
  reviewed operation-count baselines checked separately.
- Removal of size-only sharing is tracked in
  [#120](https://github.com/edmcman/nvdisasm-re/issues/120). Once every supported Ghidra release has
  the larger `.sla` loader limit, restore constant specialization and remove size-driven
  argument/result copies; keep pure numerical definitions and arithmetic improvements.

## 3. Exact and readable floating point
- Two languages per architecture: `SASS:LE:64:smXX` (exact) models hardware results;
  `SASS:LE:64:smXX_readable` writes the plain formula for decompiler reading. They decode, display and
  have the same register dataflow; only floating-point value semantics differ. The ELF opinion lists
  only the exact languages; choose the readable one explicitly.
- Selecting a mode: `Gen(arch, fp)`, `sass.sleigh.gen.variant(arch, fp)`, `sass.sleigh.gen.MODES`;
  `--fp=exact|readable` on `sass-gen-sleigh`/`sass-build-languages` (both built by default). Every
  Ghidra test takes the lowering (`pytest -m ghidra --fp readable|all`,
  `uv run python -m tests.semantics ARCH readable`, `sass-compare-ghidra --fp readable`).
- `src/sass/sleigh/lower.py` (`Lower.float_op`) holds both lowerings.
- Readable: native-width `f+`/`f*` (FFMA is `a f* b f+ c`, one operation per operator plus a copy). It
  treats every rounding mode as round-to-nearest and drops FTZ/FMZ flushing, fused single rounding and
  the FMNMX NaN/±0 rules (including .NAN) and the arithmetic NaN result (Ghidra's NaN bits); families
  write readable FFMA/scaled FMUL as their unfused operations. SAT, absolute and negate remain. So
  encodings unmodelled in the exact lowering (HADD2/HFMA2 .FMZ and the like) are native here. Its
  reference is the unfused RN softfloat formula, compared bit for bit.
- Exact, round-to-nearest: at native width, except that FFMA and FMUL scaling go through the doubled
  format. RN FFMA computes `a*b` exactly in fp64 and narrows the fp64 sum (`float2float(fp64 a*b + c)`):
  deliberate double rounding, rare 1-ulp differences from hardware at midpoints.
- Exact, directed rounding (.RM/.RP/.RZ): fp32 via fp64, fp64 via binary128. s = RN_wide, plus the exact
  residual (a TwoSum error for sums, zero for products, which are exact in the wide format), RN
  narrowing, then ±1 on the encoding by the residual's sign. RM zero-sign fix: an exact cancellation is
  -0 unless both addends are +0. The corrected result is exact, and it also undoes the Ghidra underflow
  error below. SM89 GPU fixtures cover .RZ/.RM/.RP for FADD/FMUL/FFMA/DADD/DMUL/DFMA.
- NaN results (#49): the IR ops `fadd`/`fmul`/`ffma` are the GPU's arithmetic, so a NaN result is
  `bitvec.sass_nan` (hardware-facts "Arithmetic NaN results"): +0x7fffffff (F32), +0x7fff (F16), and
  for F64 the first NaN of operand 1 onward then operand 0 (Rb, Rc, Ra), quieted, else
  0xfff8000000000000. F64 propagates the register as read, so the FP64 families pass the unmodified
  sources as the ops' optional `nans`. The Python evaluator applies it after softfloat (which stays
  IEEE with generic NaNs); the exact lowering ends `float_op` with a branch-free select (`sass_nan`).
- Ghidra 12.1.4 and 12.2 limits (12.2's `FloatFormat` changes only `opNotEqual`'s `|` to `||`):
  - Its emulator flushes results strictly between half and one minimum subnormal (2^-150, 2^-149 for
    fp32) to zero instead of rounding to the minimum subnormal (`FloatFormat.getEncoding`, the `n < 0`
    branch). The p-code itself is IEEE. FP32 and FP64 RN tests exclude that band. The exact F16
    lowering corrects it from the wider arithmetic result, so its arithmetic profiles keep those
    inputs. Readable F16 keeps the plain formula.
  - Its binary128 `f<` orders NaN operands, so the directed-rounding code guards with `nan()`.

## 4. Integer

### Native set and uniform aliases
- Native overrides cover ordinary MOV, IABS, SEL, IMAD low/high/wide, IADD3, LOP3, SHF, LEA
  low/high/extended, IMNMX, ISETP including `.EX`, plus the opcodes below. Mixed ordinary/uniform
  register forms (`URb`/`URc`) of IMAD, IADD3, ISETP and LEA use the same calculations, and UIADD3,
  UIMAD, USHF, ULEA, UISETP, ULOP3, USEL and UMOV share their families.
- These mixed-register forms, uniform aliases, PRMT, FSEL and ordinary FMNMX pass value/dataflow tests
  on the nine architectures other than SM107.
- Ordinary 32-bit IADD and VIADD are native; packed/saturating VIADD and its carry modes stay opaque.
- Plain R2UR selects Ra from the lowest executing lane and writes that value to URd. Each
  executing lane sets Pu when its own Ra differs from the selected value. Without a supplied
  warp context, isolated execution models a single lane. OR and fill/broadcast are opaque.
- Wide views containing the hardwired zero slot remain opaque (writing ordinary backing storage for a
  zero-register component would be wrong), except views starting at RZ/URZ itself, which keep all-zero
  semantics. Uniform wide views follow the same rule.

### 64-bit additions and comparisons (SM120)
- SM120 IADD.64 register, uniform-register and immediate sources are native with Pu=PT (discarded
  carries). Rd, Ra and Rb/URb are aligned little-endian 32-bit register pairs; addition and source
  negation operate modulo 2^64, including carry from the low word. The immediate is sign-extended.
  Inputs are captured before overlapping destinations are written. .X, XOR and writable carry outputs
  remain unresolved. Independent pair regressions and an address-to-LDG kernel cover these forms in
  the emulator; SM120 hardware verification is pending.
- UIADD3.64 uses the IADD3 sum with 64-bit terms, sign-extending Sb before addition. Plain negation
  contributes the complement plus one, retaining the carry for zero. X uses complement and two carry
  inputs. UPu and UPv test the 2^64 and 2^65 thresholds respectively; UPu wins aliases.
- The signed immediate ISETP.S64 comparison uses the same sign extension.

### IMAD, IADD3, LEA and carries
- IMAD.HI forms the full 64-bit product plus a 64-bit addend, including the low-word carry, and keeps the
  high word; IMAD.WIDE writes the whole sum. CUDA's `mad.hi` lowering places its scalar addend in the
  upper register of a pair, and the whole-kernel oracle executes that compiler lowering directly. An
  SM89 probe verifies the 64-bit constant source path; SM75/SM80 constant forms also read 64-bit
  addends (the md's 32 is an md error, see [constant-bank widths](#2-sleigh-lowering)).
- A narrow (32-bit, non-pair) HI addend is added, with the carry-in predicate, to the product's high
  word before the 32-bit result and carry-out are computed. Exact/readable fixtures cover both carry-in
  values at the wrap edge.
- IMAD.X adds one predicate; HI/WIDE carry indicates unsigned overflow of the full 64-bit product and
  pair addend, including signed product bit patterns. A negated addend enters as `~C + 1`, so `-0`
  carries (SM89 GPU); for a narrow addend the same rule applies at 2^32 without hardware evidence.
- IADD3.X adds both predicate inputs to the complemented 32-bit operands. Ordinary negation retains its
  33-bit +1, including the carry from negating zero. IADD3 predicate outputs indicate a sum of at least
  2^32 and 2^33; the first output wins if both destinations name the same predicate.
- LEA computes the shifted low/high word before applying negate/complement and adds its predicate for
  .X.
- These operations capture input predicates before writing overlapping outputs. IADD3/LEA encodings
  modifying both Ra and Rb retain opaque fallbacks. Discarded carry outputs keep the arithmetic compact.
- Carry GPU fixtures: [section 14](#carry-fixtures).

### ISETP, IMNMX and packed min/max
- ISETP `.EX` compares the high words and uses `Pr` for the low-word result when those words are equal,
  then applies the selected AND/OR/XOR combiner with `Pp` to produce `Pu`/`Pv`. Direct register,
  uniform, immediate and ordinary constant-bank forms are native; CX and SM120 ISETP64 forms other
  than the signed immediate stay opaque. SM75's shared `EX`/`noex` selector is handled separately at
  decode time so ordinary ISETP does not read `Pr` or compare high words. Shared GPU probes
  established its constant F/T comparisons (`docs/hardware-facts.md`). Output aliasing: see
  [SETP aliases](#setp-aliases).
- IMNMX: SM107/SM120's extra predicate operands/results (Pu/Pv/Pq) remain opaque.
- VIMNMX implements PT=min and !PT=max for S/U32, S/U16x2 and SM120's S/U8x4 formats with register,
  uniform-register, immediate and SM75-SM90 CX B sources. Signed RELU forms clamp each selected lane at
  zero; unsigned RELU encodings are invalid according to the md. Non-PT predicate outputs remain opaque.
  CuLifter's per-lane behavior has independent exact/readable emulator fixtures on SM100 and SM103, and
  VIMNMX also on SM120; no GPU verification (these instructions are newer than SM89).
- VIADDMNMX adds B modulo each selected lane width, then applies the same predicate-selected min/max
  against C. S/U32 and S/U16x2 with R, uniform-register and immediate B/C forms on SM100 and SM103. The
  encoded B negation is applied before lane extraction, matching CuLifter's operand materialization.
  Signed RELU clamps each result lane at zero; unsigned RELU encodings are md-invalid. Independent
  exact/readable emulator fixtures cover lane overflow, signed comparisons, predicate polarity, B
  negation, RELU and all source shapes. No GPU verification.
- VIMNMX3 uses Pp to select three-way min for PT and max otherwise, per lane, for
  S32/U32/S16x2/U16x2. R, URb and immediate B forms on SM100 and SM103. Signed RELU clamps each result
  lane at zero; unsigned RELU encodings are md-invalid. Independent lane-wise fixtures pass in exact and
  readable mode; no hardware result.
- VISET: see [SM107](#12-sm107).

### PRMT
- Native byte selection for all seven modes: IDX (including sign replication), F4E, B4E, RC8, RC16, ECL
  and ECR, in SASS source order: data A, selector, data B (SM89 GPU).
- Immediate selectors use independent decode-time byte-selection tables (`i.select_bits`), including
  sign replication; register selectors keep dynamic selection. Lowering details in
  [section 2](#2-sleigh-lowering); the defined operator in [defined operators](#defined-operators).
- UPRMT is PRMT's IDX mode (`/IDXOnly("IDX"):idx`).

### LOP3 and PLOP3
- LOP3 and ULOP3 expose `logic3.b32.<table>` as a pure definition over three captured 32-bit values.
  Its expansion is the Shannon truth-table expression; no runtime operation or state access is
  involved. SLEIGH shares the larger expansions across operand forms, while keeping expressions with
  at most three bitwise operations inline. Separate decode alternatives prevent a shared
  calculation's capture requirements from adding copies to the inline forms. All 256 definitions
  match the independent bit-by-bit reference; SM89/SM90 native and both Ghidra modes, four
  aliased-input K contracts, and the SM89 hardware reference group pass.
- PLOP3/UPLOP3 (`integer.py`): Pu and Pv both look their bit up in their truth table through the
  defined operator `lut3(imm8, p, q, r)`, which expands to `(imm8 >> (4p+2q+r)) & 1`. Enumerating Pu's
  256 tables into boolean expressions would cost ~30 KB of SLEIGH per class (SM90 was near the `.sla`
  cap) and both jointly 65536 rows. If Pu and Pv alias, Pu wins (SM89). Register-source classes stay
  opaque.
- Naming the lookup leaves all 20 generated SLEIGH sources byte for byte unchanged. The complete
  2,048 table/input combinations pass Python evaluation and generated host/softfloat functions;
  predicate cases pass both engines on every architecture and FP mode, including PLOP3 aliases. The
  generated function also passes all 2,048 inputs on SM89 CUDA.

### BMSK and the CX bounded load
- BMSK emits a 32-bit mask from position and width. Instruction bit 75 selects clamp (0, `BMSK`) or wrap
  (1, `BMSK.W`). Wrap masks both counts with 31; the mask still ends at bit 31. Clamp returns zero for a
  position of at least 32 and saturates large widths at the end of the word. Zero width returns zero in
  both modes. Register, uniform-register, immediate and ordinary constant-bank inputs are supported.
- CX (`cx[URx][offset]`) has native P-code on SM75-SM90. Its 64-bit uniform-register pair holds a
  bounded constant-buffer header, and the offset is in bytes. SM75-SM89 decode the low 45 bits as
  base/16 and the high 19 bits as size/16; SM90 decodes the low 51 bits as base/64 and the high 13 bits
  as size/16. The load uses `ram` at the decoded GPU virtual address and returns zero outside the
  region. The layouts come from Mesa's `nvk_bindless_cbuf` definitions; SM89 hardware validates
  addressing and bounds. SM90's layout and zero-on-out-of-bounds behavior are emulator-tested, with
  hardware validation pending.
- The shared provider materializes CX values for supported scalar and packed emitters on SM75-SM90.
  Direct GPU evidence is BMSK-only (plus the per-opcode CX probes noted under F2IP, I2IP and P2R/R2P);
  other consumers need opcode-specific probes before their hardware behavior is established.
- Evidence: dedicated SM89 whole-kernel GPU/reference/p-code comparisons cover 1,504 inputs per mode;
  emulator tests cover both languages on all architectures. The BMSK CX GPU fixtures
  (`tests/cases/bmsk.py`) supply a separate manually patched SASS oracle for CX counts, region sizes and
  offsets: 8,192 GPU/reference/P-code comparisons pass in each language variant, and 446 more focused CX
  cases pass in each of the ten SM75-SM90 languages. The oracle does not claim PTX-generated CX.

### BREV, POPC, FLO, SGXT
- BREV and POPC are native 32-bit operations for register, uniform-register, immediate and ordinary
  constant-bank sources where present.
- FLO supports 32-bit sources with `.S32` and `.SH`/default mode: the default result is the highest
  set-bit index, `.SH` returns the leading-zero shift, and zero returns `0xffffffff` in both modes. Its
  predicate destination is supported only when encoded as `PT`; other FLO selectors stay opaque.
- SGXT supports `.C`/`.W` with `.S32`/`.U32`: keep the low n bits of A and extend them from bit n-1
  (sign or zero), with n = `min(B, 32)` for `.C` and `B & 31` for `.W`; n = 0 gives zero (SM89 GPU
  shared-case probes; `docs/hardware-facts.md`).
- CX operands are materialized on SM75-SM90 where those classes exist.
- Tests compare BREV against a per-bit reversal reference, POPC against `bit_count`, FLO against the bit
  length/leading-zero definitions, and SGXT against an independent bit-by-bit extension.

### IDP
- Native guarded semantics for `IDP.4A` and `IDP.2A.LO/.HI` with R, URb, ordinary constant-bank and
  SM75-SM90 CX B forms. `.4A` multiplies four independently signed or unsigned byte pairs; `.2A`
  multiplies two signed or unsigned 16-bit A lanes by consecutive signed or unsigned bytes from B's low
  or high half. Both accumulate into C modulo 2^32, including Rc negation.
- Independent reference fixtures cover all selector and signedness combinations, overflow, Rc negation
  and source/destination overlap on the nine architectures other than SM107 in both languages. Eight
  SM89 PTX `dp2a` kernels lower to the expected SASS selectors and pass 128 whole-kernel
  GPU/P-code/reference comparisons apiece.

### VABSDIFF4
- S8/U8 register, uniform, immediate, ordinary constant-bank and SM75-SM90 CX operands for `SIMD_MRG`
  and `ACC`; non-PT Pu destinations remain opaque. `SIMD_MRG` packs four absolute byte differences and
  ignores C. `ACC` adds the four differences as a scalar, then adds C modulo 2^32. CuLifter's CPU
  handler matches these rules.
- A whole-kernel SM89 oracle patched one LOP3 per fixture to the target VABSDIFF4 encoding; 128 GPU,
  emulator and independent-reference comparisons passed for each fmt/reduction pair. This is patched
  SASS evidence, not a claim that ptxas emits those words for a PTX vabsdiff4 instruction.

### I2I
- `I2I.{U8,S8,U16,S16}.S32.SAT` (the md has no other form) clamps the S32 source to the destination
  range and writes it as a 32-bit value, so S8/S16 results are sign-extended (SM89 GPU, 84 probes over
  every bound and its neighbours). It shares I2IP's clamp.

### I2IP
- S32 inputs packed to signed or unsigned 2-, 4-, 8- and 16-bit lanes. SAT clamps each input to its
  destination range; SATRELU clamps signed inputs to zero through the signed maximum. The no-SAT form
  keeps the low destination bits.
- For 2- and 4-bit packing, the supported `.28`/`.24` extraction selectors place the two converted inputs
  in the high and low lane; the remaining high bits come from C (unshifted, SM89 GPU). The 8-bit and
  16-bit forms accept H0/H1: H1 selects C[31:16] for the preserved upper half of an 8-bit result; C is
  unused for 16-bit results.
- The SM89 GPU oracle compares all eight signed/unsigned widths, plus patched no-SAT and SATRELU selector
  cases, against an independent reference and Ghidra p-code. The SM89 CX probe covers 40 selector/source
  combinations and passes 5,120 GPU/reference and exact/readable P-code comparisons per mode. CX inputs
  are materialized on SM75-SM90; unsupported selector combinations and source shapes stay opaque.

### P2R, R2P and UP2UR
- P2R and R2P support `.B0`-`.B3` with immediate, R, UR and `c[][]` masks on every architecture, and
  CX masks (`cx[URb][offset]`, the bounded load shared with BMSK) on SM75-SM90.
- P2R replaces the bits of the selected byte of its base that the mask's low byte selects with
  `P0`-`P6`; mask bit 7 clears bit 7 (there is no P7), higher mask bits are ignored, and the other base
  bits are kept (SM89 GPU; `docs/hardware-facts.md`).
- R2P reads the selected source byte and updates only the selected predicates, preserving the others;
  its mask bits above 6 are ignored.
- Evidence: exact and readable emulator cases cover every selector and mask source, empty, sparse, full
  and bit-7 masks, a CX mask past the descriptor's size (it reads 0), all-ones and mixed bases, and
  Rd == Ra. Focused dataflow checks pass for the 18 exact/readable languages other than SM107's, with
  24/24 native cases per language. The patched SM89 whole-kernel GPU probe passed 2,304
  GPU/reference/exact-p-code comparisons across 18 selector/mask cases. 44 more P2R fixtures with
  nonzero bases establish the merge rule, and 53 cover the R, UR, `c[0x0][0x0]` (blockDim.x) and CX
  mask forms of both opcodes.
- UP2UR's immediate-mask `.B0` form is native on every architecture. It merges like P2R: each bit
  `i` of the mask's low byte replaces bit `i` of `URa` with `UPi`, bit 7 is cleared (there is no UP7),
  and higher mask bits are ignored (SM89 GPU; CuLifter's handler ORs instead). The p-code
  specializes the immediate mask so it reads only the selected uniform predicates. Register-mask UP2UR
  and non-B0 selectors stay opaque.
- UP2UR evidence: exact/readable emulator fixtures cover empty, sparse, full and high-bit masks and a
  false guard. A GPU fixture (`tests/cases/predicates.py`) patches UP2UR into a compiled SM89 kernel
  wrapper; nine masks across 128 threads passed 1,152 GPU/reference/exact-p-code comparisons with base
  0x100, and 12 more with all-ones and mixed bases (including URd == URa) established the merge. The PTX
  lowering probe did not emit UP2UR, so this result comes from patched SASS.

### SETP aliases
- ISETP/UISETP, FSETP/UFSETP, DSETP and HSETP2 compute both outputs from the original inputs, then
  write Pv followed by Pu. Pu wins equal destinations. SM89 directly establishes ISETP/UISETP, FSETP,
  DSETP (including MIN/MAX) and both HSETP2 lane modes. UFSETP follows the shared implementation; this
  is not a separate hardware claim. Disabled guards preserve the old predicate.
- Autocase adapters emit separate-output controls, active equal-output cases and disabled-guard cases.
  Input-scenario sampling floors retain each category in minimum runs, independently of expected
  values.

## 5. FP32

### FADD, FMUL, FFMA, FSETP
- Native exact p-code (`f+`, `f*`, `f<`, `nan`, ...) for every rounding mode, .FTZ (denormal
  inputs/results flushed to signed zero), .SAT and FMUL scale (computed in fp64, exact). Unknown
  selectors are opaque.
- .FMZ (FMUL/FFMA/UFMUL/UFFMA, SM89 probes): both factors become +0 when one has a zero exponent
  (`product_inputs`), so the product is +0 even against Inf or NaN and FFMA adds Rc to it
  (`docs/hardware-facts.md`). FTZ and FMZ share one body through `select_in` (a fork on label
  membership, then a decode-time FTZ/FMZ choice); a plain `select_fork` made SM90 exact 16,848,482
  bytes, over the limit. That is a size-for-speed override, not a merge fix: the merger sees the
  sharing, but a choice subtable can't reuse values, so the shared body recomputes the zero test per
  factor (on the unflushed factors, so not their flushes), and `cost` rightly prefers separate FMA
  tables. FTZ/FMZ forms pay those operations (FTZ `ffma__RRR_RRR` 48 -> 65); plain forms keep their
  body.
- Source `|x|`/`-x`: generated absolute/negated-source forms are enabled for FADD/UFADD, FMUL/UFMUL,
  FFMA/UFFMA, FSET, FSETP/UFSETP and FMNMX. The case adapter applies the independent reference's
  absolute value before negation, then evaluates the arithmetic/comparison/selection rule. Profiles
  add negative infinity and NaN, signed subnormals and saturation boundaries. The complete fp32 family
  passed on SM89.
- Hardware fixtures: FADD.FTZ and FFMA.SAT have dedicated fixtures, plus the directed-rounding set
  ([section 14](#whole-kernel-gpu-fixtures)). Output aliasing: see [SETP aliases](#setp-aliases).

### FSEL, FMNMX, FMNMX3
- FSEL selects the modified floating input, with optional .FTZ.
- FMNMX: predicate true selects min, false max. Ordinary min/max, including .FTZ: a numeric input wins
  over NaN, two NaNs yield `0x7fffffff`, and equal signed zeros yield -0 for min and +0 for max.
  - `.NAN`: either NaN input produces canonical `0x7fffffff`; numeric inputs still use the ordinary
    min/max and signed-zero rules.
  - `.XORSIGN`: takes the XOR of the raw source sign bits before the absolute/negate source modifiers,
    selects min/max using the modified signed operands, and applies the combined sign to a non-NaN
    result; NaN results bypass the sign update (SM89 shared GPU probes, including `|x|`/`-x` sources).
  - Predicate-result `.IS_A` forms and min/max predicate outputs stay opaque (unresolved).
  - The SM89 GPU checks compare FSEL and FMNMX bits exactly, including `.FTZ`, `.NAN`, `.FTZ.NAN` and
    `.XORSIGN`; FSEL.FTZ and other architectures have emulator coverage.
- FMNMX3 is native on SM100/SM103 for P0-P6/PT with optional inversion, all `FTZ`/`noftz` and
  `NAN`/`nonan` selectors, and RRR, RUR and immediate-B forms. PT selects three-way minimum; !PT
  maximum. Exact mode follows the PTX three-input min/max rules: default min/max selects the numeric
  input when paired with one NaN, `.NAN` returns canonical `0x7fffffff` if any input is NaN, and equal
  signed zeros select -0 for min and +0 for max. `.FTZ` flushes subnormal inputs to signed zero.
  Readable mode keeps CuLifter's ordered comparison formula. Emulator fixtures cover both predicate
  directions and inversion, all selector combinations, NaNs in each input position, signed zeros,
  infinities and subnormals. Emulator-verified against the PTX specification, not hardware-measured
  (no SM100+ GPU).

### FSET, HSET2, HSETP2
- These come from CuLifter's handler list. They reuse FSETP's comparison (`float_test`) and its
  `cond bop Pp` combiner.
- FSET writes 1.0f or +0 (`.BF` is its only md form).
- HSET2 compares each lane and writes 1.0 in the lane format (`.BF`: 0x3c00, SM90+ BF16_V2 0x3f80) or
  0xffff (`.BM`), else 0.
- HSETP2 writes lane 0's result to Pu and lane 1's to Pv; with `.H_AND` it ANDs the lanes and writes
  `both bop Pp` and `!both bop Pp`, like FSETP's Pu/Pv.
- Lanes are widened exactly to binary32 before comparing, after F16 FTZ flushing; the md forbids FTZ
  with BF16.
- Every non-ALTERNATE class is native on SM75-SM120 (register, uniform, immediate, constant and
  SM75-SM90 CX sources). The `fset_simple`, `*_noBop` and SM100+ `*_fixed` classes are ALTERNATE.
- SM75 `.F32` inputs: see [SM75 mixed F32 inputs](#sm75-mixed-f32-inputs-and-results).

### FCHK
- Native (`floating.py`): Pu = the division needs the slow path, from the biased exponents alone (SM89
  GPU).

### SM120 uniform floats
- UFADD/UFMUL/UFFMA/UFSETP/UFSEL/UFRND/UF2I/UI2F/UI2FP register the scalar families
  FADD/FMUL/FFMA/FSETP/FSEL/FRND/F2I/I2F (operand names resolve to URa, UPp, ...). The uniform twins'
  unmodelled encodings, including F16/BF16 UFRND and narrow BF16 UF2I, stay opaque.
  Narrow F16/F32/F64 UF2I follows the shared scalar conversion model (inferred; no SM120 GPU
  measurement).

## 6. FP64
- DADD/DMUL/DFMA are native in every rounding mode with 64-bit register pairs, uniform inputs, high-word
  immediates, constant-bank loads and source absolute/negate modifiers. DFMA uses a 16-byte binary128
  intermediate: the product is exact, but under round-to-nearest the wide sum followed by narrowing can
  double-round in rare midpoint cases. Directed rounding uses the exact residual correction
  ([section 3](#3-exact-and-readable-floating-point)). The Ghidra underflow-band exclusion applies.
  Dynamic constant operands still need an explicit operand provider.
- DSETP shares the ordered/unordered FP32 comparison logic and combines complementary results with
  AND/OR/XOR, for every comparison selector. MIN and MAX are not the constant masks their nibble values
  suggest: they order Ra against Rc by totalOrder (MIN: Ra <= Rc, MAX: Ra > Rc), true for a NaN Rc and
  false for a NaN Ra, and Pv is the uncombined both-NaN flag (SM89 GPU, `docs/hardware-facts.md`).
- DSETP coverage: generated reference cases include absolute/negate combinations on both sources across
  register, uniform, high-word immediate, constant-bank and bindless constant forms. Focused cases
  distinguish adjacent FP64 mantissas and the subnormal/normal boundary, and cover input/output
  predicate aliasing, inverted predicate inputs, discarded PT outputs and false instruction guards.
  `docs/hardware-facts.md` reports the shared cases (all modifier forms, 5,366) passing on SM89.
  Output aliasing: see [SETP aliases](#setp-aliases).
- SM89 hardware fixtures cover all four opcodes.
- Compiled double min/max: CUDA 13.0.88 `-O3` double fmin/fmax fixtures run the compiler's
  DSETP.MIN/MAX, FSEL/SEL and guarded LOP3 sequence. Their exact reference orders signed zeros as
  -0 < +0, selects the numeric input when only one input is NaN, and quiets the second operand when
  both are NaNs. This describes the observed compiled sequence, not a standalone double min/max opcode.

## 7. Packed FP16

### HADD2, HFMA2, HMUL2
- HADD2/HFMA2 F16_V2 under RN: H1_H0/H0_H0/H1_H1 selection, per-lane absolute/negate, SAT, packed
  register/uniform/constant inputs and separate lane immediates (high first in FORMAT). HFMA2 widens to
  binary128 for an exact finite product and sum and narrows once; HADD2 widens to fp64. Both results are
  captured before writing an overlapping destination. A register low-half broadcast (H0_H0)
  uses its low two bytes, with or without |x|/-x (applied to the half). Constant-bank
  sources load four bytes before lane selection.
- Exact HADD2/HFMA2 F16_V2 support .FTZ (SM89): flush signed input subnormals and exact results below
  minimum normal before rounding. HFMA2.MMA follows the same rule, including SAT/RELU. HADD2/HFMA2 FMZ
  remains unresolved; readable keeps its documented treatment of flushing.
- HFMA2.BF16_V2 and RELU use integer fused arithmetic with sticky alignment and one shared RN rounding;
  readable keeps unfused binary32 intermediate arithmetic. E6M9 arithmetic formats and H0_NH1 inputs
  stay opaque.
- HFMA2/HFMA2.MMA `.RELU` (SM89 GPU): `Rd = Pp ? relu(r) : r` per lane, where `relu.f16` makes a result
  whose sign is set (negative, -0, negative subnormals) +0; NaN results are already the canonical
  +0x7fff. Pp is the RELU enable: with Pp false (or `!Pp` true) the result is the plain HFMA2's. ptxas
  emits `.RELU` from `fma.rn.relu.f16x2` with Pp = PT (SM80/89/90).
- HMUL2 multiplies each selected pair with `mul.rn.f16`, rounding once. F16_V2 supports FMZ, FTZ and
  no-flush modes, with SAT and no-SAT. FTZ flushes subnormal inputs and exact results below minimum
  normal before rounding, keeping their signs. On SM89, FMZ produces canonical +0 when either selected
  input has an all-zero exponent, including zero times infinity (GPU-checked). SAT clamps the result to
  [0, 1]. Register, uniform, immediate and constant-bank sources are covered where the md provides
  them. BF16_V2 and SM107's mixed formats: see [SM107](#12-sm107).
- NaN results: ordinary HADD2/HMUL2/HFMA2 exact profiles compare produced F16 NaN lanes with `0x7fff`
  bit for bit. Inputs include positive/negative quiet and signaling NaNs in every operand position and
  lane, distinct payloads, invalid arithmetic, saturation and broadcasts. SAT maps a NaN result to +0.
  Readable mode keeps its formula contract and skips NaN payload checks.
- Exact F16 arithmetic corrects Ghidra's minimum-subnormal encoding error without excluding the
  affected band ([section 3](#3-exact-and-readable-floating-point)).
- Swizzles and HMNMX2's per-format NaN test/order are `select_lookup` values (forking on them made SM90
  18.75 MB).

### HADD2.F32
- HADD2.F32 is native on SM86/89/90/100/101/103/120: it adds the selected low half lanes from `-RZ` and
  the second operand, rounds to binary16 and widens that result to F32 with `widen.f16.f32`; FTZ
  flushes the inputs and the binary16 result. The second-source H1_H0/H0_H0/H1_H1 selectors,
  absolute/negate, FTZ/no-FTZ, SAT/no-SAT, and available register, uniform, immediate and
  constant-bank forms are covered. SM89 GPU fixtures confirm the register form for all 48
  selector/modifier combinations (128 inputs each); RC forms are emulator-tested. SM90 CX is
  emulator-tested; other CX forms use the shared bounded-load provider where their md classes exist.
- NaNs: every tested input sign and payload gives `0x7fffffff` (SM89), with H0_H0/H1_H1 and
  FTZ/no-FTZ.
- SM80's machine description requires Ra to be `-RZ` for this result format; a two-nonzero-operand
  encoding is not legal there. SM75's form is below.

### SM75 mixed F32 inputs and results
SM75 half instructions accept `.F32` inputs and an `.F32` result; SM80+ forbid these selectors. There is
no SM75 GPU, so this model comes from ptxas 13.0.88 lowering and is compiler-backed functional
inference, not a hardware measurement. Exact words and bounded findings are in
`research/ptxas/sm75-half-2026-10-29/` (compact compiler captures in its `internal/` subdirectory);
function addresses and roles are documented in `research/ptxas/ptxas-finalizer-notes.md`, with
annotations saved in Ghidra.
- Inputs: read binary32, apply float sign modifiers, narrow RZ to binary16 and broadcast, then perform
  the half operation. HADD2, HMUL2 and HFMA2 use this for their legal `.F32` inputs, including
  multiple inputs; HADD2 with `-RZ` implements conversion. An explicit PTX packed broadcast stores
  both result lanes directly, making high-lane duplication compiler-backed. NaN canonicalization
  follows the shared SM89-established half model and is inferred on SM75.
- Compiler evidence: a 114-entry matrix shows default-rounding half add/mul folding RZ conversions into
  HADD2/HMUL2 F32 inputs, for scalar and packed consumers in either position, and implicit mul/add
  contracting to HFMA2 with an F32 input in each of its three positions. RN/RM/RP input conversions
  and explicit arithmetic `.rn` keep separate conversions (an earlier 262-entry matrix used explicit
  arithmetic rounding and so did not show nonzero-operand conversion fusion). The standalone add/mul
  traces contain no multiply-add to contract: if ptxas preserves the explicit RZ conversion's
  observable result, the emitted mixed HADD2/HMUL2 must produce the same result as conversion followed
  by the half operation. A neutral-operand example also distinguishes input conversion in each
  contracted HFMA2 position without depending on product rounding. General mixed HADD2 arithmetic,
  including B's precision, rests on this inference.
- Live ptxas tracing identifies the mechanism: explicit rounding sets ORI flag `0x2000`, blocking the
  packed-source promotion exception; omitting it accepts the same RZ-converted register. The encoder
  and optimizer policy alone do not establish the functional rounding rule; the standalone PTX
  lowering gives the conditional inference above, without revealing the hardware's internal
  implementation. This concerns mixed half instructions, not ordinary F32 arithmetic.
- HSET2/HSETP2 are native for `.F32` inputs: traces fold RZ conversions into ordered, unordered,
  numeric and NaN comparisons, in either operand position and with both inputs converted. Sign
  modifiers and FTZ sequencing are inferred from the shared source/half comparison model; the traces
  establish plain RZ conversion folding.
- `.F32` result of the ordinary HADD2 classes supports both nonzero operands: round their low-lane sum
  to F16, then widen it to F32. With implicit rounding, ptxas emits this form for `add.f16` followed by
  widening; explicit `.rn` or `--fmad=false` keeps the half-result boundary in separate instructions.
  The controls and live output-selector rewrite are in the same research directory.
- Opaque: general mixed HMUL2/HFMA2 inputs with FTZ or FMZ, until the flushing order is established
  (constant zero-factor shortcuts keep their existing treatment); a mixed F32 input with FTZ and a
  nonzero second operand on HADD2 (the negative-zero conversion remains native).
- Tests: SM75 mixed source inputs, conversion controls and comparison aliases use autocases, including
  RZ/RN/direct-float distinguishing boundaries, both lanes, signed zeros, subnormals, saturation and
  NaNs. The HADD2 `.F32` corpus is a profile supplement; retained cases contain only unresolved-form
  guards.

### HFMA2.MMA
- Every HFMA2.MMA class (SM80-SM90 `*_norelu`/`*_relu`, SM90 `hfma2_mma[_relu]__*`: register,
  uniform, immediate, constant and CX sources) is HFMA2 (SM89 GPU, the shared half-lane form cases),
  RELU included: two independent fused multiply-adds in the exact lowering, unfused in the readable
  lowering. `.SAT` clamps each lane; `.FTZ` flushes inputs and results to signed zero in the exact
  lowering. BF16 and FMZ remain opaque.
- `HFMA2.MMA Rd, -RZ, RZ, imm_hi, imm_lo` (the constant move): hardware shows it preserves finite
  bits, signed zero, infinities and denormals, while canonicalizing each NaN half to `0x7fff` (`-0 * 0 +
  c` is c, a NaN half canonical). It is computed while decoding as a whole word, so the move is one
  COPY: SLEIGH doesn't fold float arithmetic on immediates, and a concat of halves would join the
  per-lane choices at run time (2 ops, not 1).
- Plain HFMA2 RRI shares that constant-move arm: in the real corpus, every `hfma2__RRI` on SM100
  (4,380) and SM120 (6,464) and every SM90 `hfma2_mma__RRI` (3,264) is this move, which would cost 35
  ops through the fused path; the second arm costs the general RRI form one COPY.

### HMNMX2
- Native for materialized F16_V2, BF16_V2, E8M7_V2 and E6M9_V2 operands: register, uniform, immediate
  and ordinary constant-bank forms where present in the md; CX sources use the shared bounded-load
  provider on SM75-SM90. E8M7_V2 aliases BF16_V2's encoded format.
- `Pp` selects min when true and max when false. Per-lane H1_H0/H0_H0/H1_H1 selection and source
  absolute/negate modifiers are honored. F16 `.FTZ` flushes inputs and results to signed zero;
  BF16/E8M7 and E6M9 do not expose FTZ. `.NAN` canonicalizes NaN results to `0x7fff`. `.XORSIGN`
  compares magnitudes and applies the XOR of raw source signs. `.IS_A` is covered below.
- RRR/RUR/RCR require both absolute flags; RIR has only the register source's absolute flag, and its
  immediate keeps its sign.
- The SM89 whole-kernel oracle covers 19 HMNMX2 fixtures with 128 vectors each; exact/readable semantic
  matrices cover SM75-SM120.
- SM90+ `IS_A` predicate-output classes are native for supported source forms with `nan=nonan`; the
  `.NAN` selector stays opaque until its interaction with source flags is known. `Pu` and `Pv` report
  whether source A supplied the low and high lane results, based on NVIDIA patent US 12,554,493 and the
  `IS_A` selector. Exact/readable emulator and dataflow checks cover 45 cases on SM90 and 27 on SM100,
  SM101, SM103 and SM120. Not GPU-verified: SM89 cannot execute the SM90+ form, and the patent does not
  independently establish every tie/NaN detail. The default two-NaN path's A flag is modelled but not
  measured.

### Fixtures
- Seven GPU fixtures patch only an arithmetic word for lane/modifier/MMA testing, then execute the same
  cubin on GPU and emulator. FP16 has ordinary/saturating and broadcast/modifier fixtures; MMA move
  constants include signed zero, negative signaling/quiet NaNs, denormals and infinities.

## 8. Conversions

### FRND, I2F/I2FP, F2F, F2I
- `convert.py`: FRND (F32/F64), I2F/I2FP (8/16/32/64-bit sources with bsel/hsel, F16/BF16/F32/F64
  destinations), F2F (F16/F32/F64) and F2I (F16/F32/F64 to S/U 8/16/32/64; BF16 to 32/64) are exact in
  every rounding mode on `fpformat` (`int_parts`, 64-bit `round_parts`; `arith` picks W=64 for F64).
- Rounding modes, destination formats, signedness and NTZ are decode-time lookups
  (`fpformat.chosen_rounding`, shared with F2FP; `fpformat.round_up` is the one round-up rule): forking
  per label made SM86 exceed 16 MiB.
- F2F/F2I/I2F/FRND with a half/byte source read only that slice (checked by `part_selector` in
  `tests/harness/dataflow.py`, used by `test_pcode_dataflow`).
- .FTZ flushes a denormal input (FRND, F2I; SM89), through the shared `ftz` operator.
  F2F.FTZ.F64.F32 turns an F32 subnormal into signed zero before exact widening. Normal inputs are
  unchanged; NaNs keep the source register's sign and aligned payload, quieted, ignoring
  absolute/negate. F2F models FTZ for F64.F32 and BF16.F32. Other BF16 pairs and the E8M7/E6M9 pairs
  remain opaque.
- Scalar F2F.BF16.F32 rounds once in RN/RZ/RM/RP in both lowerings. It writes the BF16 encoding to
  Rd[15:0] and clears Rd[31:16]. FTZ flushes an F32 subnormal input to signed zero. Absolute and
  negate apply before rounding, and all input NaNs produce 0x7fff. The machine descriptions expose
  register, uniform register and immediate forms across SM75–SM120, plus constant and indexed constant
  forms through SM90. See the SM89 validation in [hardware-facts.md](hardware-facts.md).
- NaN results follow SM89: FRND F32 gives 0x7fffffff, F64 keeps the quieted sign/payload. F2F
  canonicalizes NaNs between F16 and F32; other pairs (F16/F64, F32/F64) keep the register's quieted
  sign/payload, ignoring -/|.| (shared GPU probes). I2F's 64-bit immediate is the high word of its
  source.
- F2I: NaN gives 0 with .NTZ, else the destination's top bit (SM89, also U64); infinities and overflow
  saturate to the destination limits. Narrow signed numerical results extend their sign through Rd's
  upper bits; unsigned results extend with zeros. A narrow NaN sentinel is zero-extended even for
  S8/S16 (SM89). Decode-time saturation limits reuse the same conversion body across destination
  formats, which costs six operations in the representative F2I bodies but avoids a separate body for
  each narrow format and the language size limit. The readable lowering takes every mode as TRUNC.
  Predicate outputs and narrow BF16 sources remain opaque. Absolute clears the source sign bit before
  negate toggles it; patched SM89 GPU fixtures verify absolute, negate and combined forms against an
  independent integer reference (128 whole-kernel comparisons per form). The F32-to-S32 `.TRUNC.NTZ`
  form's NaN-to-zero, infinity and overflow clamping are also hardware-verified.

### F2IP
- Native for packed F32-to-S8/U8 conversion with round-to-nearest-even, NTZ, no RELU and materialized
  32-bit inputs, including CX loads on SM75-SM90. Each input is rounded and saturated independently;
  NaNs become zero and infinities saturate by sign. The first input occupies bits 8-15, the second bits
  0-7, and the low 16 bits of C occupy bits 16-31. Other destination/source formats, rounding selectors
  and modifiers stay opaque, as does F2IP with C `.H1` (`extract`).
- The SM89 GPU oracle verifies the packed byte order and edge behavior for directly materialized
  sources. The SM89 CX probe covers 16 S8/U8 forms and passes 2,048 GPU/reference and exact/readable
  P-code comparisons per mode.

### F2FP: arithmetic core (`fpformat.py`)
- Values are exact `Parts` (sign, sig, lsb, top); `round_parts` rounds once into any `Dest`
  (`general=True` for scaled parts: an exact left shift where no rounding is needed); `widen` is exact;
  UE8M0 scales are exponent offsets (`Parts.scaled`), not float multiplies. Exhaustive checks against
  `tests/refs/fpformat.py`: 0 mismatches.
- `widen` is static per format (re-bias normals; subnormals shift onto the destination's grid or, where
  it makes them normal, take one constant-shift code per leading bit), and unscaled upconverts choose each
  format's whole widening at decode time.
- FTZ/FMZ are not selector operands in the inspected SM89 F2FP md classes.
- SM86-SM90 UF2FP name formats as one `dfmt.sfmt` selector; `uf2fp_merge_c__URURI` (immediate C, no
  `extract`) stays opaque.
- Stochastic rounding (`f2fp_rs*`), the UE8M0 (E8) downconvert destination and the UE5M3 upconverts
  stay opaque.

### F2FP: F32 to F16/BF16/TF32/E6M9
- `PACK_AB` F32-to-F16 and F32-to-BF16 for RN and RZ, including RELU, SATFINITE and their combination,
  with R/UR, immediate and ordinary constant-bank sources. The first source converts into bits 31-16 and
  the second into bits 15-0. F16 conversion uses integer rounding, including subnormals and overflow;
  BF16 uses its F32 high half and ties-to-even, with NaNs canonicalized to `0x7fff`.
- F32-to-TF32 `PACK_B` supports RN/RZ and RELU with R/UR, immediate and ordinary constant-bank sources;
  TF32 keeps ten fraction bits and rounds the discarded 13 according to RN/RZ. ptxas emits
  `F2FP.TF32.F32.PACK_B` for the RN PTX probe on SM90, but SM89 cannot execute it; TF32 hardware
  validation is pending.
- F32-to-E6M9 `PACK_AB` is native for RN/RZ with RELU, SATFINITE and their combinations on
  SM86/SM89/SM90, where the md exposes that destination. E6M9: one sign bit, six exponent bits with bias
  31, nine fraction bits. RN uses ties-to-even; RZ truncates overflow to max finite; SATFINITE clamps
  infinity and overflow to signed max finite; RELU maps negative outputs, including negative zero, to
  positive zero and leaves NaNs canonical at `0x7fff`. Exact and readable emulator suites pass on all
  three architectures, including R/UR/immediate/direct-C sources where present. A patched SM89 GPU
  probe covered RRR, RIR immediate and RCR constant-bank forms: 13,824 packed-lane comparisons across
  eight selector combinations (RN/RZ, RELU, SATFINITE) matched an exact-rational reference, and 1,536
  whole-kernel lanes matched P-code. The probe includes 576 lanes per selector/source form and checks
  underflow and overflow boundaries, random values, infinities, NaNs and signed zero.
- `MERGE_C` is native for F32-to-F16/BF16/E6M9 `PACK_AB` classes, with RN/RZ, RELU, SATFINITE and
  their combinations. The converted value occupies the low 16 bits; H0/H1 selects the low/high half of
  the merge source, which is copied into the result's high 16 bits. R/UR, immediate, ordinary
  constant-bank and SM75-SM90 CX forms are supported where present. SM89 direct GPU probes established
  H0/H1 placement for F16 and confirmed H0 for BF16 and E6M9; exact and readable suites exercise the
  ordinary source forms on the nine architectures other than SM107 (SM89 cannot execute the SM100
  selector forms).
- Evidence: immediate and ordinary constant-bank sources pass exact/readable emulator fixtures; SM89 GPU
  probes exercise F16 PACK_AB immediate and ordinary constant-bank sources (128 vectors each); other
  source combinations have emulator coverage only. The SM89 oracle confirms the four F16 and BF16 RN/RZ
  forms plus RELU, SATFINITE and combined RELU/SATFINITE for both formats (128 whole-kernel vectors per
  form). Exact/readable semantic and dataflow suites pass on the nine architectures other than SM107.

### F2FP: 8-bit and 6-bit formats (E4M3, E5M2, E3M4, E2M3, E3M2, UE8M0)
- F32-to-E4M3/E5M2 `PACK_AB_MERGE_C` is native for RN, SATFINITE, no RELU, and R/UR, immediate and
  ordinary constant-bank inputs, with H0/H1 selection of the carried C half. E5M2 infinity clamps to max
  finite; NaNs use `0x7f` with the source sign. The SM89 oracle confirms H1 C merging in the in-place
  `Rd=Rc` form for both formats against independent references and P-code (128 whole-kernel vectors per
  format); distinct-destination merge results and H0 hardware behavior are unverified.
- F16/BF16 and F32 downconversion to E4M3/E5M2 is native for RN, SATFINITE, optional RELU and H0/H1
  merge selection. The ordinary R/UR/immediate forms pass 11,040 exact and readable cases per mode on
  SM100/SM101/SM103 and SM120; SM120's six uniform-register `UF2FP` forms are included in its 14,592
  cases. Dataflow passes for all ten ordinary forms per mode on SM100/SM101/SM103 and all sixteen
  ordinary plus uniform forms on SM120. NaN sign and payload are compared by class because F16 widening
  may canonicalize them. These emulator results do not establish SM100+ hardware behavior; other 8-bit
  destination formats and rounding/saturation selectors and stochastic rounding stay opaque.
- `F16.E4M3/E5M2 UNPACK_B` is native for RN with optional RELU and R/UR, immediate and ordinary
  constant-bank sources, with H0/H1 selection of the source half. RELU maps negative results, including
  negative zero, to positive zero per lane; NaNs keep canonical positive `0x7fff`. Finite E4M3 values
  are normalized exactly; E5M2 finite values and infinities widen by shifting the encoding. Both formats
  canonicalize every NaN to positive `0x7fff`, as established by exhaustive SM89 byte probes: the four
  unpack probes compare H0 and H1 conversions for E4M3 and E5M2 across all 256 source bytes (128
  whole-kernel vectors per form), and four RELU probes patch only the RELU selector bit and compare GPU,
  P-code and an independent per-lane reference for 128 vectors per form, covering every source byte in
  both extracts and both formats.
- E3M4 (SM100/SM101/SM103/SM120) widens to F16 for RIR/RRR/RUR sources with RN, UNPACK_B and optional
  RELU. An [independent E3M4 format reference](https://github.com/tjthereal/fp8/blob/main/READMEFP8.md)
  describes sign, 3-bit exponent (bias 3), 4-bit fraction, subnormals and the reserved NaN encoding.
  Exhaustive fixtures check all 256 source bytes in both selected halves and both RELU settings: 3,072
  cases per mode on each architecture. Dataflow passes for all three source classes in both modes.
  Emulator-verified from format evidence, not GPU-measured.
- `F16.E2M3/E3M2.UNPACK_B` (SM100/SM101/SM103/SM120) widens both padded 6-bit lanes to F16 for
  RIR/RRR/RUR sources, with RN and optional RELU. The reference matches CUDA's host FP6 conversion for
  all 64 encodings per format. The SM100 full suites include 4,608 exact and readable cases; the
  targeted SM101/SM103/SM120 matrix has 1,536 cases per mode and arch. Hardware validation pending.
- SM100 UE8M0 `UNPACK_B` to BF16 is native for RIR/RRR/RUR with H0/H1 selection. All 256 source bytes
  pass exact/readable emulator fixtures in both lanes on SM100/SM101/SM103/SM120. Its reference follows
  CUDA's host UE8M0-to-BF16 conversion, including `0x00` to the `2^-127` BF16 subnormal and `0xff` to
  canonical `0x7fff`. No compatible GPU for hardware validation.

### F2FP: 4-bit formats (E2M1, E0M3)
- E0M3 is interpreted as a sign bit plus a 3-bit integer magnitude (-7...7, with signed zero).
- `E2M1.UNPACK_B` (SM100) widens the two nibbles of a selected source byte to F16 for RIR/RRR/RUR
  sources, with RN and optional RELU. B0-B3 select the byte; all 256 byte values pass exact/readable
  emulator fixtures on SM100/SM101/SM103/SM120. The reference follows PTX's documented E2M1-to-F16x2
  packing order. E0M3's unpack: all 256 byte values pass exact/readable emulator fixtures and RIR/RRR/RUR
  dataflow checks on SM100/SM101/SM103/SM120; hardware validation pending (SM89 only).
- F16/BF16-to-E2M1/E0M3 downconvert is native for the SM100/SM101/SM103/SM120 `UNPACK_B_MERGE_C`
  classes in RIR/RRI/RRR/RRU/RUR forms. The B input produces the low output byte, C the next byte, and
  Rd receives the packed 16-bit result. E2M1 follows CUDA's `cuda_fp4.hpp` RN-even conversion, signed
  maxnorm saturation and NaN-to-positive-maxnorm rules. E0M3 finite inputs round to nearest-even
  magnitude and saturate at 7; NaNs canonicalize to positive 7 before RELU. The E2M1 matrix passes 1,560
  exact/readable fixtures per architecture; the expanded E2M1/E0M3 matrix passes 4,320 exact and
  readable fixtures per architecture, covering RIR/RRI/RRR/RRU/RUR, F16/BF16, threshold neighbors, edge
  encodings, RELU and deterministic random inputs. E0M3 hardware behavior is unverified.
- F32-to-E2M1/E0M3 is native for the SM100/SM101/SM103/SM120 `PACK_AB_MERGE_C` classes in
  RIR/RRI/RRR/RRU/RUR forms. A and B produce the high and low nibbles of Rd[7:0], and C supplies the
  preserved upper 24 bits. E2M1 uses RN-even conversion with signed maxnorm saturation; E0M3 uses signed
  integer magnitudes 0-7 with RN-even rounding. Both support SATFINITE and optional RELU. The F32 FP4
  matrix passes 1,440 exact and 1,440 readable cases per architecture, including source forms, threshold
  neighbors, special values and deterministic random inputs; all five forms pass dataflow checks in each
  mode. PTX 9.0 compilation with CUDA 13.0.88 confirms the E2M1 lowering to
  `F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C`. No hardware execution validation (SM89); E0M3 is
  format-derived.

### F2FP: scaled conversions
- Scaled upconverts model only `iswzC=H0` (scales Rc[15:0], low lane low byte): ptxas puts the PTX scale
  pair there independent of `extract_B` and never emits H1/B0-B3
  (`research/semantics-migration/f2fp_scaled_ptx.md`).
- `f2fp_4b_upconvert_scale__` is native for RIR/RRI/RRR/RRU/RUR on SM100/SM101/SM103/SM120. It selects
  one byte from the FP4 source, converts its low/high nibbles to BF16, then multiplies each lane by the
  corresponding low/high UE8M0 byte of the second source. The E2M1 rule follows the PTX ISA; E0M3 uses
  its sign-plus-magnitude integer grid with the same per-lane scaling. RN, SATFINITE and optional RELU
  are implemented. All 256 scale bytes, FP4 codes, B0-B3 selectors, both formats, RELU settings and
  source forms pass 20,480 exact/readable fixtures per architecture, with focused dataflow checks for
  both formats and all five forms. Emulator-only (no SM100+ GPU).
- `f2fp_8b_upconvert_scale__` is native for RIR/RRI/RRR/RRU/RUR on SM100/SM101/SM103/SM120. E5M2, E4M3,
  E2M3, E3M2, E3M4 and signed S2F6 bytes widen to BF16, then multiply by the matching UE8M0 byte. H0/H1
  selects the source pair and matching scale pair; RN, optional RELU and optional SATFINITE are
  implemented. E5M2/E4M3/E2M3/E3M2/S2F6 follow the
  [PTX conversion specification](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cvt),
  including S2F6's signed 8-bit value times 2^-6 and the PTX conversion-then-scale order; E3M4 uses the
  format reference above. Each of the six formats, five source forms, H0/H1, RELU and SATFINITE
  settings passes 61,440 exact/readable emulator cases per architecture. Each lane sweeps all 256
  source-byte and all 256 scale-byte values; the matrix does not enumerate every source/scale
  cross-product. Dataflow/control-flow checks pass 5/5 classes per mode on all four architectures. SM89
  cannot execute SM100 SASS. The PTX 9.2 compile probe is `tests/ptx/f2fp/f8_scaled_upconvert.ptx`;
  CUDA 13.0 ptxas supports PTX 9.0 and rejects the PTX 9.2 version and scaled modifier, so it supplies
  no compiler-lowering evidence.
- Scaled downconverts (`scaled_pair`): see [SM107](#12-sm107).

## 9. Control flow
Family `families/control.py`.
- `i.transfer(kind, target, condition)` captures a predicate and places target access and the
  terminal `Transfer` statement inside the enabled branch. `i.branch_target(name)` is a direct target
  (SLEIGH: the branch-target subtable, `goto`/`call` without brackets; lift: the absolute address,
  RSImm relative to the next instruction); other targets are values (`call [x]`, `return [x]`).
- False and dynamic transfer conditions remain explicit conditional blocks. The instruction-form
  merger preserves their statement structure and keeps stateful target accesses in their selected
  branch. `evaluate.execute` sets `State.pc`, so the lifted tests check `__counter`.
- Modelled:
  - BRA uses a displacement from the next PC. JMP takes an absolute immediate or a target
    from constant memory. Both support .DIV/.CONV with a `[~]URb` lane mask. Their divergence test reads
    the warp's waiting lanes (alive but not executing the branch: lanes waiting at a convergence
    barrier count, exited lanes don't) through the ordered `WAITING` operation (`sass_warp_waiting`),
    supplied by the warp context or the cooperative emulator, and failing without one. `.U` without a
    uniform predicate is a uniformity hint.
  - Uniform-predicate BRA.U and JMP.U combine UPq with a vote over the executing
    lanes' Pp, applying each predicate's negation before combining them. ALL requires every
    participating lane, ANY requires at least one. The ANY interpretation follows the USEL label and is
    inferred.
  - BRX and BRXU add a register pair and a signed offset to the next PC. JMX and JMXU use
    the same sum as an absolute address. The U suffix selects uniform registers.
  - EXIT (.NO_ATEXIT too).
  - CALL supports absolute and relative immediates, c[][] and absolute register targets.
  - RET.ABS uses Ra + offset. RET.REL adds the next PC.
  - RPCMOV.32 reads and writes the low and high halves of a per-lane return PC independently. This
    models explicit transfers only; implicit call-stack behavior is outside that model.
  - LEPC (below) and NOP.
- DIV and CONV without a lane mask remain unresolved. Fallback control flow: [routing](#routing-fallbacks-and-status).

### CUDA and fragment program call depth

The emulator models CUDA launches only. `CALL.INC` and `RET.DEC` behave like
`CALL.NOINC` and `RET.NODEC`. Branches and jumps also leave `API_CALL_DEPTH`
unchanged. The selectors affect neither the branch predicate nor the destination.
For example, a taken `RET.ABS.DEC` still jumps to Ra + offset even at depth zero.

In a legacy OpenGL fragment program on SM89, the same selectors incremented
and decremented a visible nesting counter. The [hardware measurements](hardware-facts.md#api-call-depth)
distinguish this behavior from CUDA and OpenGL compute. The emulator has no fragment mode.

### LEPC
- LEPC is a 64-bit address value: plain LEPC returns the current instruction address; the immediate
  form returns the next instruction address plus signed `sImm58`, modulo 2^64. Shared
  instruction-address expressions lower this calculation into the Python lifter, native emulator and
  SLEIGH. No runtime primitive or caller context is needed. A direct SLEIGH branch-target subtable
  exports code memory, so this data-producing instruction uses explicit address arithmetic instead.
  Predication and paired/zero-register writes use the existing family machinery (#143).
- Compiler-anchored integration fixtures resolve their own narrow set of code relocations into the
  emulator's code image. Production cubin loading does not link device functions or apply code
  relocations. Code generation supports matching machine-description forms on every architecture;
  hardware evidence is limited to SM89 plain LEPC and SM90 plain/immediate LEPC (see
  [hardware evidence](hardware-facts.md#warps-threads-and-control-flow)).

## 10. Memory and special registers
Family `families/memory.py`.
- Memory reads and writes are ordered `ReadMemory` and `WriteMemory` statements with explicit
  spaces and addresses. Conditional accesses remain inside their blocks. Widths follow `sz`;
  incompatible statement structures retain separate decode-time body alternatives.
- `i.encoding(name)` passes a selector's raw value (the memory-ordering controls `sass_memory_order`
  validates). `i.special(name, w)` reads the special register a SpecialRegister field selects (SRZ 0).
  `i.special_register(name)` reads a named one (`SR_SWINLO`) whatever the encoding.
- Families: LDG/STG/LDS/STS/LDL/STL/LDC/LDCU, fixed-bank ULDC (immediate or uniform-register
  indexed on SM75, SM80, SM86, SM89 and SM90) and S2R/CS2R/S2UR (plain copies of named
  special registers; SRZ reads 0). Uniform address parts `Ra_URb`/`Ra_URc` add to the address.
- Address-register widths: explicit `.U32`/`.64` widths override the md latency span for `Ra`. In
  `[Rn.U32 + URx + imm]`, `.E` makes the uniform component a pair; `Rn` remains one zero-extended
  register. The shipped latency metadata gives both components the `.E`-dependent span, which would
  introduce `Rn+1` into the address. `md.parse.load_roles` supplies corrected spans to lifting,
  SLEIGH generation, assembler resource checks and the GPU harness without changing the shipped md.
  The rule also applies to sibling memory and atomic forms with the same explicit size selectors.
  Register-dataflow checks pass in every language, and only zero-extension operation counts were
  affected (every changed sample decodes through a `.U32` address class, including, on newer
  architectures, samples labelled as RZ aliases whose words decode through Ra32).
- SM100+'s LDCU joins LDC: `URd = c[bank][URa + offset]` for `ldcu_const_RCR_`; CX, `ur_offs`, 256-bit
  and `.TEXUNPACK` forms stay opaque.
- Generic LD/ST route a 64-bit address inside the shared window (`SR_SWINHI:SR_SWINLO`, `SR_SWINSZ`
  bytes) to `shared` at its offset from the base, else inside the local window (`SR_LWIN*`) to
  `localmem`, else to `ram` (SM89 GPU, `docs/hardware-facts.md`). A load is a choice between the
  three, a store three stores under exclusive conditions. The environment supplies the window
  registers (the whole-kernel emulator seeds `sass.launch.WINDOWS` and the matching bank-0 constants).
- LD without `.E` (SM89 GPU) adds the register, optional uniform register and offset modulo 2^32,
  then zero-extends that address before the same full-width window comparison. This supports every
  ordinary load size, including `.64`/`.128`, on all md architectures. The high shared/local window
  bases on SM89 make these 32-bit addresses global. Adjacent registers are not address inputs. ST
  without `.E` remains opaque pending independent evidence.
- Descriptors: every class with a descriptor operand (`*_memdesc_*`) passes one
  `sass_memory_descriptor` effect: the selected URx (`Ra_URb`/`Ra_URc`) for both values of SM89's
  `e_desc` and every SM90+ form. SM89 GPU shared-case probes show that `noexp_desc` hides the
  descriptor in the printed text but still reads it: bit 59 alone traps with either setting. The
  access itself ignores the descriptor (SM89 GPU); the runtime rejects range-form descriptors (bit 59),
  whose traps are unpredictable.
- SM75 LDS's `.U` sizes (`LDS.U`, `.U.64`, `.U.128`, `.U.S8`, ...) are the plain accesses: ptxas 13.4
  gives every sm_75 shared load `.U`, per-thread addresses included (no SM75 GPU). SM75 LDG.U.128 uses
  the encoded lane address and the ordinary 16-byte path. The md gives four registers and the compiler
  corpus uses uniform addresses. Divergent addresses remain unverified. Other SIZE3 U.128 opcodes
  remain opaque.
- `sp2` (`.LTC64B`/`.LTC128B`/`.LTC256B` on LD/LDG, an L2 prefetch-size hint) is ignored: it doesn't
  change the value.
- A load's `Pnz` input zero-fills (`Rd = Pnz ? mem : 0`, SM89 GPU). The md also writes `Pnz`, and the
  load writes it back unchanged, as on the GPU (like R2P's masked-off predicates).
- Ordinary LDG completion clears Pu, including zero-filled accesses; the instruction guard preserves
  every output when false. Pu is written after the preserved Pnz value, so an alias reads the old input
  and ends cleared. SM89 generated probes establish this normal-completion rule, which is inferred on
  other architectures. Unknown exceptional conditions that might produce Pu=1 are listed in
  `docs/open.md`.
- LDG.256/STG.256 with a descriptor: each mask bit selects a 32-bit word in address order. Each half
  packs its selected words consecutively. Rd and Rb cover the low half, Rd2 and Rb2 the high half; LDG
  prints Rd2 first. A false Pnz zeroes the packed destinations without reading memory. STG.256 leaves
  excluded words untouched, and RZ supplies zeros for its half. The PTX sink rule and an sm_120
  compiler trace establish selected-word reads (see
  [the ptxas notes](../research/ptxas/ptxas-finalizer-notes.md)); no direct hardware verification.
- STSM.16.M88: lane L stores word j at byte offset 4 × (L mod 4) from the row address supplied by
  lane 8j + floor(L / 4), plus the instruction offset. The mapping follows the inverse of the
  corresponding matrix load. This SM90 and SM120 interpretation lacks direct hardware verification.
- LDSM and HMMA capture their own operand words in ordered bodies. Typed retained word groups collect
  the participating lanes' values before any destination writes. LDSM emits ordinary shared-memory
  reads after capture; HMMA reads retained words and computes its numerical definitions over them.
  Standalone execution copies the explicit operand-group context into snapshots. The cooperative
  scheduler supplies lane masks and does not scan source registers.
- RED and REDG model 32-bit integer ADD and `F32.FTZ.RN` ADD.STRONG.GPU: every scoped RED address form,
  and the descriptor form of REDG. Other operations, sizes and REDG address forms remain opaque.
- ATOMS models the integer operations and CAS that `update` defines, on shared memory in every address
  form. It has no `sem`/`sco` selectors, so its accesses carry none; ptxas emits a separate
  `MEMBAR.ALL.CTA` for acquire or release. CAST (compare-and-swap with a spin result), ARRIVE and
  POPC.INC remain opaque.
- `FENCE.VIEW.ASYNC.S`/`.G` (PTX `fence.proxy.async` on shared/global memory) lift to
  `async_proxy_fence`, separate from MEMBAR's `memory_fence`. It orders ordinary accesses with
  async-proxy ones (bulk copies, WGMMA), none of which are modelled. `.T` remains opaque.
- Opaque: dual registers (including dual-register LDG), other predicate results, non-IA modes, SM75
  `.ZD` (no default, meaning unknown), indexed-register memory, descriptors of ATOM/RED/LDGSTS,
  extended/uniform memory, unsupported address modes and other 256-bit variants.

## 11. Runtime primitives

The [runtime primitive and effect reference](runtime-primitives.md) lists every call family,
arguments/results, context requirements, state changes, ordering guarantees and unsupported cases;
[the generated operation reference](runtime-operations.md) lists the typed ordered operations.

- Families use one primitive expression, `primitive.mufu` (`mufu_<fn>`); warp, barrier and
  convergence calls are typed ordered operations (`sass.semantics.ordered.OPERATIONS`). Of those, the
  ones bound to `sass_prim_<name>` runtime names are the warp's `lane`, `active` and `waiting`,
  QSPC's `address_space`, and the barrier result/state reads `bar_result` and `bar_state`; the others
  use their own `sass_<name>` (`sass_async_commit`, `sass_grid_wait`, `sass_memory_order`, ...).
  `src/sass/semantics/primitive.py` still names the read_lane/ballot/match/redux/operand_lane helpers
  and the standalone synchronization acknowledgement effects
  `bar`/`bssy`/`bsync`/`break`/`warpsync`/`bmov`, which the runtime implements.
  SLEIGH calls a node as `local t = sass_prim_<name>(args)`; `evaluate.execute(semantics, state,
  runtime=...)` and Ghidra's emulator both run it through `Runtime.call`, so the Ghidra-free tests
  evaluate primitive cases with the case's context. Arguments are the values the family passed and
  nothing else: the runtime needs no class, manifest or label tables.
- `src/sass/semantics/runtime.py` (Ghidra's language never loads it) implements them by name: it
  parses the context (the warp dict, lane validity, QSPC's address ranges) and the C++ runtime
  (`src/sass/emulate/include/sass/primitives.hpp`, through `sass.emulate.native`) computes the values,
  warp-wide with a `need` mask of the lanes whose result is used, so the native emulator inlines the
  same code. Its messages are the runtime's; `read_lane` from a lane past 31 fails as unsupported.
- Warp operations use an explicit 32-lane context (values, predicates, active mask and lane index;
  cooperative kernels gather it per instruction, each lane's operand over its md span). A collective's
  lane argument is the raw operand, since the context holds the other lanes' raw values, so transforms
  come after (VOTE's `!Pp` is `active & ~ballot`; signed REDUX MIN/MAX are their own operations). The
  families are native around these: SHFL computes its source lane and bound and reads it with
  `read_lane` (a valid source that isn't executing gives 0, SM89); VOTE's modes compare the ballot with
  `active`.
  - VOTEU is VOTE into URd/UPu.
  - MATCH.ANY gives the active lanes holding the lane's value (U32, or U64's register pair); MATCH.ALL
    gives the active mask and Pu = 1 when they all agree (else 0, 0).
  - REDUX reduces Ra over the active lanes into URd (SUM/AND/OR/XOR, MIN/MAX signed with `.S32`).
  - ELECT selects the lowest executing member. The URa form uses the register mask with its
    optional inversion. The Pp form uses the ballot of Pp after inversion. URd receives the
    elected lane ID and only the elected lane sets Pu. When the Pp form executes with an empty
    ballot, URd is `0xffffffff` and the executing lanes clear Pu. `.IGNOREKILL` is opaque.
  - Plain R2UR and predicate-form ELECT publish their uniform result to the live warp in
    cooperative execution. The instruction guard still controls each lane's predicate write.
- Collectives in ordered bodies: SHFL, VOTE/VOTEU, MATCH, REDUX, plain R2UR, and predicate-form
  ELECT use explicit capture, snapshot
  reads or calculations, and release. Captures gather every participating lane's contribution before
  returning a snapshot; a later generation does not replace a retained snapshot. Each participant
  receives its own handle to the captured values; releasing one handle cannot invalidate another
  participant's pending read. SHFL releases snapshots after their final use. The scheduler supplies
  lane masks but does not fetch these instructions' source registers or predicates. MATCH's 64-bit
  snapshots have a distinct opaque type and retain both words. Standalone evaluation uses the caller's
  explicit warp context through the same operation contracts. `read_lane` assumes the environment has
  prepared the lane values for this instruction execution; it does not rendezvous lanes, reconverge
  control flow or order memory. A consumer translating collectives must preserve this
  execution-context precondition separately from the value expression.
- QSPC computes the generic address natively and asks the environment for its space
  (`address_space`, a tag; shared and shared::cluster may both match). It needs
  `context["address_spaces"]`, a mapping from `global`, `local` and `shared` to half-open
  address intervals; SM90+ also accepts `shared_cluster`. `S` queries CTA shared memory; SM90+'s `D`
  queries cluster-visible shared memory, corresponding to PTX `isspacep.shared::cluster`. `Pu` reports
  whether the address belongs to the queried space. `Rd` reports a one-hot input-space tag: global `1`,
  shared `2`, local `4` (SM89 GPU probes). `Rd` with D stays opaque until checked on SM90 hardware. The
  emulator cannot infer generic-pointer provenance from an integer address; missing mappings, unmapped
  addresses or overlapping ranges raise `UnsupportedSemantics`.
- MUFU is the primitive `mufu_<fn>` (`Rd = sass_prim_mufu_sqrt(Rb)`; the family applies the source
  modifiers, the 16-bit forms' half select and Rd's zero high half). It is an argument-only numerical
  expression over captured source values, with no environment access or suspension; unsupported
  approximation forms fail when evaluated, including in native code, and untaken arms remain
  unevaluated. The CPU runtime (`fp/mufu.py`, `emulate/include/sass/mufu.hpp`) implements:
  - Full-width SIN/COS with the recovered SM89 integer model: fixed-point turn reduction, 64 integer
    coefficient triples, retained square terms and final float32 rounding toward zero.
  - Scalar FP32 EX2 and SQRT with 17-bit local coordinates and integer quadratics with the same
    retained square. See [hardware facts](hardware-facts.md) for argument reduction, full SM89
    verification and the smaller SM90 sample.
  - Scalar FP16 EX2 and SQRT: widen the selected half exactly, evaluate the FP32 model and round
    toward zero to FP16. NaNs become 0x7fff and overflow produces infinity. All inputs matched both
    selectors on SM89.
  - F32/64H reciprocals: integer piecewise quadratics with the same retained-partial-product square as
    SIN, independently established exceptional values and flushing. The coefficients are a
    reproducible high-precision realization of the observed function; their widths do not establish
    the physical SFU table format. Backend and GPU comparisons are exact; the recorded validation
    domains are in `research/mufu/reciprocal/validation.json`.
  - FP16 reciprocals: a precision-specific model matching every captured SM89 input exactly, including
    subnormals, overflow and RSQ's 15 rounding exceptions.

  - FP32 TANH uses a 51-segment quadratic model. For biased exponents 119 through 129,
    discard respectively 6, 6, 6, 5, 5, 4, 4, 4, 3, 2, 3 low fraction bits. The low 17
    remaining bits give the local coordinate x. The upper bits select a segment within
    the exponent. Truncate the Q39 value `(a << 14) + b*x + c*retained_square(x)` to FP32.
    `research/mufu/tanh_fit.py` recovers the coefficients from SM89 samples.

  LG2, BF16 EX2/SQRT and packed EX2 remain unresolved; packed lanes use `mufu_ex2_packed` to
  keep their error path distinct from scalar EX2. BF16 reciprocals keep an explicit unsupported
  runtime fallback; their format argument is preserved by every backend. The models are generated
  wherever the forms exist in the machine descriptions; the numerical hardware evidence is SM89 (and
  the SM90 sample above).
- CPU arithmetic references use the
  [NVIDIA PTX arithmetic definitions](https://docs.nvidia.com/cuda/parallel-thread-execution/) as
  reference conventions; GPU checks are needed to establish SASS equivalence.

### Warp register limits

`USETMAXREG.DEALLOC.CTAPOOL` and `USETMAXREG.TRY_ALLOC.CTAPOOL` take a
10-bit immediate or a uniform register. The ordered operations
`register_deallocate` and `register_try_allocate` accept limits from 24 through
256 inclusive. Equal limits succeed. Reversed directions and requests outside
this range raise an unsupported-semantics error. A false uniform guard preserves
both the predicate and allocation state. Writing UPT discards only the success
bit. `S2R` and `S2UR` read the exact logical limit from `SR_REGALLOC` through
`register_limit`. On SM90 and the inferred later targets, `CS2R.32` reads zero
from both `SR_GEMASK` and `SR_REGALLOC`. The aligned 64-bit `CS2R` pair starting
at `SR_GEMASK` also reads zero. Register 61 (`SR_REGALLOC`) cannot start a pair. See [dynamic register allocation](emulation.md#dynamic-register-allocation).

SM90's alternate ALLOC spelling shares the TRY_ALLOC encoding. The equivalent
forms on SM100, SM101, SM103, SM107 and SM120 are inferred from their machine
descriptions. In [the SM90a PTX fixture](../tests/ptx/usetmaxreg/retry.ptx),
ptxas 13.0.88 lowers the decrement to DEALLOC and the increment to TRY_ALLOC,
copies UP0 to P0 with PLOP3 and branches back on `@!P0`.

### Barriers and convergence
- The shared C++ block-barrier coordinator is available to ordered operations through native
  execution and the Python/Ghidra callback interface. `block_barrier_arrive_implicit` and
  `block_barrier_arrive_counted` return a distinct typed ticket. Waiting, deferring, releasing, result
  reads, and state reads are separate operations. Implicit generations exclude exited threads that
  have not arrived; explicit counts remain fixed positive multiples of 32. Exit supplies the
  coordinator with the participant's liveness change. Tickets retain their generation after handle
  release, barrier ID reuse, or an issued wait; a completed generation remains available through its
  ticket after the barrier ID is reused, and an old completed ticket cannot discard a newer deferred
  generation. `barrier_release_ticket` drops a participant's opaque handle; it does not cancel an
  arrival or a wait already issued, and the runtime retains the generation until its remaining
  arrivals and waits complete. Released handles fail subsequent waits and releases. An arrival in one
  instruction can participate in a wait at a later PC.
- BAR: fifteen classes on every architecture use these operations directly: SYNC, RED and ARV with
  immediate or independent register operands, including deferred SYNC/RED. Immediate zero counts
  select implicit arrival at decode time; register counts use a conditional block with a typed ticket
  result. RED participants contribute their captured predicate even when it is false. ARV releases the
  ticket after arrival; SYNC waits before releasing it; deferred forms retain the generation in the
  coordinator before releasing the handle. B2R reads the coordinator's result/state through separate
  ordered operations. Packed-register forms are unresolved cooperatively; distinct typed operations
  carry packed barrier operands and reduction contributions for standalone acknowledgement.
- DECOUPLED waits: every ordered instruction with an md DECOUPLED type waits for its pending deferred
  generation after predication and before operand reads. This wait does not execute in an untaken
  body. A suspended wait retains its selected predicate; operands are read when it resumes. Native
  kernel generation may remove these waits only when the fresh kernel coordinator has no possible
  deferred arrivals; canonical bodies remain unchanged for callbacks, Ghidra and formal export, and
  validation precedes this specialization.
- DECOUPLED collectives (SHFL, MATCH, REDUX) read barrier eligibility before capturing warp operands.
  The query filters their captured active mask against the coordinator's pending bound generations
  without consuming waits, accounting for peers that have already issued a deferred wait and peers
  that have not reached it yet. Without it, a half-warp deferred barrier followed by an identity SHFL
  deadlocks, because capture would require the blocked peers. Regressions pass under all three
  schedules in Python/native and both Ghidra modes on SM89/SM90. VOTE is not DECOUPLED in these
  machine descriptions and keeps its full executing cohort. These tests preserve the software model;
  they do not establish hardware behavior for partially predicated barriers.
- UCGABAR_ARV and UCGABAR_WAIT implement the ordinary compiler-emitted pair on
  SM90, SM100, SM101, SM103, SM107 and SM120. The model follows
  [PTX barrier.cluster](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-barrier-cluster)
  and compiler output. Hardware behavior remains unverified. A false uniform guard
  skips participation. Both operations rendezvous the warp's live lanes. Arrival
  permits work before wait. Wait requires the cluster's non-exited threads to have
  arrived. A wait without arrival or another arrival before consuming the previous
  generation is outside the supported protocol. See [launch geometry](emulation.md#thread-block-clusters).
  NVIDIA's [preemption handlers](../research/ptxas/ptxas-finalizer-notes.md#cluster-state-during-preemption)
  bracket context save and restore with UCGABAR_ARV.SYNCALL (bit 72) and UCGABAR_WAIT.
  GET (`__HIR0X1F2`) exports one 32-bit word per warp after the save-side wait.
  SET (`__HIR0X1F3`) imports that word before the restore-side arrival. Its bit
  layout and the effect of SYNCALL on an interrupted application barrier remain
  unresolved. All three forms stay opaque. The scheduler generation number is
  internal to the emulator and has no established mapping to GET's value.
  The arrival itself has no release selector. Ordinary pre-arrival writes are visible
  after a release/wait sequence in the sequentially consistent emulator. This model
  cannot test weak outcomes for relaxed arrivals, accesses between arrival and wait,
  or asynchronous transfers. CGAERRBAR accepts only a cluster launch with no pending
  error. Error propagation is unresolved.
- WARPSYNC: immediate, register and uniform-register classes use ordered arrival, wait and ticket
  release. The body captures Pp and the mask after its deferred barrier gate, then enters the protocol
  only when Pp is true. SM90's `.ALL` supplies the explicit full mask. Following CUDA's `__syncwarp`
  contract, each participating live lane must arrive with the same mask; absent or exited members are
  not waited for, and disagreeing masks or a mask omitting the lane raise. Completed generations are
  retained across later arrivals. ptxas emits `WARPSYNC Ra` (Ra = `VOTE.ANY`'s active mask) before
  warp collectives in divergent SM90 code. `.EXCLUSIVE` has a distinct standalone acknowledgement
  operation; it, `.COLLECTIVE`/`.REL` and constant-bank masks (read only when the captured predicate
  is enabled) are unsupported cooperatively. Untaken Pg or Pp makes no request.
- BSSY and BSYNC: an explicit environment query selects cooperative execution or standalone
  acknowledgement. BSSY captures enabled predicates across participating lanes, obtains the member
  mask, releases the snapshot, and enters the convergence ID only for enabled lanes. BSYNC arrives,
  waits, and releases a typed ticket. Tickets and issued waits retain their generation across ID
  reuse. Exit removes live membership requirements; repeated entry and unmatched arrivals fault.
  Encoded reliability modes have distinct operations that preserve the coordinator rules; their
  hardware behavior is not established.
- BREAK guards an explicit convergence ID request with its captured predicate. BMOV has distinct
  operations for state reads, reads with clearing, barrier copies, state imports, exit-PC writes,
  state writes, and barrier-source writes; captured numerical inputs and encoded state selectors are
  explicit. Cooperatively (`ordered_runtime.py`, `ordered_runtime.hpp`'s `convergence_mask`), BREAK,
  BMOV reads with and without clearing, clearing barrier copies and mode-0 immediate or
  general-register writes to B0–B15 are supported. A general-register write takes its mask from
  the lowest enabled lane. Standalone, BMOV to Rd reads `bmov(cbu_state, ...)`: the handler's
  value for the state's encoding.
- Standalone acknowledgement: outside cooperative execution, synchronization maps to effects
  `sass_prim_<op>(enable, inputs...)` (Pp or 1, then multi-valued selectors' encodings and operand
  values in md order; B0-B15 are not in the register model, so barrier registers are encoded
  arguments). They need an explicit synchronization event context and acknowledgement; recording an
  acknowledged event, or explicitly supplied result/state, is not a warp-scheduling implementation.

### Asynchronous copies and dependency waits
- LDGDEPBAR passes its decoded `dst_wr_sb` control as an explicit argument to `async_commit`; neither
  native execution nor callbacks obtain it from the scheduler's warp context. Invalid dependency slots
  fail before committing.
- DEPBAR uses `async_wait_groups(slot, count)` for `.LE`, followed by `async_wait_slots(mask)` for the
  encoded six-slot mask; mask-only forms emit only the latter. Both apply completed copies
  immediately: these waits complete synchronously in the CPU asynchronous-copy model.
- Encoded dependency waits precede predication. `dependency_wait(mask)` completes the selected
  asynchronous-copy groups immediately in the CPU model; it does not require a resumable native
  function. An isolated execution without asynchronous state has an empty scoreboard. SLEIGH selects
  an empty constructor for mask zero, or emits the explicit wait before the guard. No dependency wait
  comes from metadata. SM89/SM90 cooperative fixtures cover predicated-off waits in slots 0 and 3
  under round-robin, reverse, and seeded schedules; their copies remain pending until the operation
  executes, once per lane. Python/native, both Ghidra modes, formal environment transcripts, and SM89
  hardware pass.

### PREEXIT and dependent grids

`PREEXIT` is the producer side of [programmatic dependent launch](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html).
The CUDA device header maps `cudaTriggerProgrammaticLaunchCompletion()` to PTX
`griddepcontrol.launch_dependents` and `cudaGridDependencySynchronize()` to
`griddepcontrol.wait`. The compiler emits PREEXIT and ACQBULK respectively
(see `research/ptxas/ptxas-finalizer-notes.md`).

Under the [PTX contract](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-griddepcontrol),
the first enabled trigger in a thread block counts for that block. Repeats have
no additional effect. Once every producer block has triggered or completed, a
designated dependent grid may start. Overlap is optional. A preceding system-scope
release fence synchronizes with dependent start, as does a GPU-scope release
fence within the same memory synchronization domain. The trigger alone cannot
publish subsequent stores or satisfy the consumer's ACQBULK.

On SM90, SM100, SM101, SM103, SM107 and SM120 the operand-free `preexit_`
class emits the ordered `grid_trigger` effect. It reads `memory_order` to
preserve ordering with preceding fences and writes `grid_triggers`. The
instruction guard gates the deferred block barrier wait (PREEXIT is a
decoupled instruction) and the trigger. Encoded scoreboard waits apply even
when the guard is false.

The isolated emulator has no dependent grids. Execution falls through with
unchanged data and predicates. Python records each enabled trigger, including
repeats. A concurrent scheduler would count only the first per block.
SM90 hardware confirms standalone execution, predication and these launch rules
([observations](hardware-facts.md#dependent-grids)). The deferred block barrier
wait is unverified on hardware.

### ACQBULK and prerequisite grids
- `ACQBULK` implements PTX `griddepcontrol.wait`: the executing thread waits for all prerequisite grids
  in flight to finish and for their memory operations to be performed and visible to the current
  grid. This is a launch dependency, separate from LDGSTS groups, bulk-copy groups, CTA barriers, and
  ordinary scoreboard waits. The asynchronous family emits the ordered `grid_wait` operation
  (`sass_grid_wait`), reading `grid_dependencies` and writing `memory_order`. Input predication gates
  the acquire; generic encoded scoreboard waits keep their independent behavior.
- The md has one class, `acqbulk_`, with no explicit data operands or semantic modifiers on SM90,
  SM100, SM101, SM103, SM107 and SM120; its predicate and scheduling fields use the normal instruction
  framework. The six descriptions agree; compiler emission was independently checked on SM90, SM100,
  SM103 and SM120 with CUDA 13.0.88. SM101 and SM107 support follows the md, without compiler or
  hardware evidence.
- The CPU runtimes model launches whose prerequisites are already complete.
  `context.grid_dependencies_complete` defaults to `true`, including standalone instruction
  evaluation, because a request represents one isolated launch with no external prerequisite
  execution. Setting it to `false` makes an enabled ACQBULK fail explicitly: concurrent grid execution
  is unsupported. A Python runtime handler for `sass_grid_wait` can wait and publish prerequisite
  writes before returning. The built-in runtime never completes unrelated async-copy queues.
- Reference cases cover active/inactive and inverted guards, completed and pending prerequisites,
  unchanged registers, and the explicit acquire event. The SM90 whole-kernel fixture covers standalone
  execution, and a dependent launch on SM90 confirms that ACQBULK waits for the producer to finish
  ([observations](hardware-facts.md#dependent-grids)). The PTX mapping, negative bulk-wait controls and corpus provenance are in
  `research/ptxas/ptxas-finalizer-notes.md`. The normative rule is NVIDIA's
  [PTX ISA, griddepcontrol](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-griddepcontrol).

## 12. SM107
SM107 is its own ISA, not an alias: the SM103 md plus SM120's CONSTANTS and IMNMX shape (Pu/Pv/Pq,
`FMT_flo`), minus E0M3/E3M4, plus UE5M3 and 56 classes no other architecture has. No SM107 GPU: nothing
here is hardware-verified. The evidence is ptxas 13.4.92 (`nvidia-cuda-nvcc` 13.4 wheel; 13.3 has no
sm_107) lowering PTX for `sm_107a`, the PTX ISA 9.4 text (docs.nvidia.com, §9.7.5 mixed precision,
§9.7.10.24 `cvt`), and CUDA 13.4's `cuda_fp8.hpp` host conversions. ptxas encodes its mnemonic strings,
so a `strings` search for opcodes finds nothing: probe it with PTX instead. The probes: `research/sm107/`
(`probe.py PTXAS candidates.txt`, output in `results.txt`).
- Packed binary32 pairs: one family for FADD2/FMUL2/FFMA2 (SM100+) and FHADD2/FHFMA2/FHMUL2
  (`floating.py`, `pair_lanes`). ptxas lowerings of f32x2 PTX fixed the source lanes: a pair is
  (lane 0 = Rn, lane 1 = Rn+1); `.LO_HI` swaps; `.F32` and immediates (32 encoded bits, `F32Imm(64)`
  notwithstanding) broadcast; `|x|` applies to both lanes; lane 0 is negated by the `-` bit and lane 1 by
  `-` XOR NEGA `.NP`, after the swizzle (`-R.NP` = negate lane 0, `R.NP` = lane 1, `-R` = both; also for
  uniform registers). `.NP` on a broadcast has no ptxas form (it copies the register instead) and stays
  opaque; `.FMZ` stays opaque.
- PTX 9.4 mixed precision (sm_107f) lowers 1:1:
  - `add/sub{.rn,.rz,.rm,.rp}.f32x2.{f16x2,bf16x2}.f32x2` -> FHADD2 `a16b`
    (`d[0:31] = convert(a[0:15]) + c[0:31]`);
  - `fma.rnd.f32x2.{f16x2,bf16x2}.f32x2.f32x2` -> FHFMA2 (one fused rounding);
  - `add/sub.rz.ftz.f16x2.f32x2.f32x2` / `.rz.bf16x2` -> FHADD2 `d16b`;
  - `mul.rz.ftz.f16x2.f32x2.f32x2` / `.rz.bf16x2` -> FHMUL2 (`d[0:15] = convert(a[0:31] op c[0:31])`, RZ
    output).

  ptxas requires `.ftz` for the F16x2 result and the md forbids it for BF16x2; PTX's `.ftz` for half
  types is "flushes subnormal inputs and results to sign-preserving zero" (stated for neg/min/max, not
  restated in §9.7.5), modelled as flushing the binary32 inputs and the F16 result. RZ to binary32 then
  RZ to the half format is RZ once. NaN results follow F2FP's F16/BF16 packs (inferred).
- HMUL2 on SM107 names all three formats in one operand (`Dfmt.Afmt.Bfmt`, `F16x2.F16x2.F16x2` =
  `F16_V2`); PTX `mul.f16x2.f16x2.bf16x2` / `mul.bf16x2.bf16x2.f16x2 d, a, c` lower to the mixed forms (no
  rounding modifier or `.ftz` accepted) with `d = a * convert(c)`: c rounded (RN) to d's format, then the
  product rounded RN. BF16_V2 (SM86+) and the mixed forms are native without SAT/FTZ/FMZ.
- VISET (`integer.py`): PTX `set.<cmp>.u32.{s32,u32}` (defined as 0xffffffff/0) lowers to a bare
  `VISET.BM.<cmp>.{S32,U32}` whose result is stored as is, so `.BM` is an all-ones/zero mask;
  `vset2/vset4` lower to per-lane `.S32` VISETs followed by `& 1`. ptxas never emits the packed
  16x2/8x4 formats; they apply the same rule per lane.
- F2FP scaled downconverts (`scaled_pair`): ptxas puts PTX cvt's scale factor in Rc's high half:
  `.scaled::n2::ue8m0` (S2_6) as `IMAD.U32 Rc, s, 0x10000` (A's scale Rc[31:24], B's Rc[23:16]; the
  unscaled S2_6 form passes 0x7f7f0000), and SM107's `.scaled::n1::ue8m0` (`SCALE_BY_C`) as
  `IMAD.SHL.U32 Rc, s, 0x1000000` (Rc[31:24] for both). Rd[31:16] = Rc[15:0], MERGE_C's half (the
  unscaled forms' default H0), is inferred: ptxas always passes zero there. The SM107 forms round RN/RZ
  to E4M3/E5M2/E2M3/E3M2/UE5M3 like the unscaled downconvert.
- UE5M3 (PTX 9.4 `.ue5m3x2`; ptxas `F2FP.UE5M3.F32.PACK_AB_MERGE_C`): `cuda_fp8.hpp`'s host conversion
  drops the sign first, bias 15, largest finite 0xfe, NaN 0xff, no infinity; overflow gives 0xfe under
  SATFINITE, RZ or RM, else 0xff; Inf 0xfe only under SATFINITE. Native in the plain and scaled
  downconverts; the UE5M3 upconverts (`F2FP.F16.UE5M3.UNPACK_B`, scaled to BF16) stay opaque.
- `.PZO` (PTX cvt: "if the result of the conversion produces -0.0, it will be forced to +0.0") is native
  in the 8-bit downconverts; for S2_6 it changes nothing (no -0).
- Opaque with md dataflow, as their analogues everywhere: USYNCS, SYNCSU, SYNCS phasechk_pv, UCCTL,
  UBLKL2CCTL, UTMAL2CCTL, UTMASTG/UTMAREDG URc, UTRACEEVENT, LDTM sparsify, `__HIR0X1C0/1D0`; IMNMX's
  Pu/Pv/Pq forms (SM107, SM120); the E8 (UE8M0) downconvert destination.

## 13. Runtime ABI
- Opaque: `sass_opaque_OPCODE(inputs...)`, where inputs are the register operands and decoded immediates
  in operand order. No raw word (nothing consumed it) and no SM (it comes from the language id).
  Modifiers, scheduling hints and reserved bits are not arguments; they remain in the instruction bytes
  at the call's address.
- An opaque call with several outputs returns one byte bundle, first output in the low bytes, which
  preserves overlapping source/destination values. All inputs are evaluated before assigning any
  output. Sinks discard writes to zero/true registers and register-bank overflow views.
- Primitive: `sass_prim_<name>(args...)` (`src/sass/semantics/primitive.py`), a value of the node's
  width, or a synchronization effect (no result) whose first argument enables it. The arguments are
  the values the family passed, nothing else.
- `Runtime(sm, context=None, handlers={name: callback})` permits environment implementations;
  callbacks receive `(arguments, output_bytes, context)`. Without a handler, unknown operations raise.
- The JSON-line Ghidra harness accepts named special-register values in `registers`,
  `context.operands` keyed by `class.operand` (for `sass_operand_value`), `context.warp` and
  `context.synchronization`. Memory initialization is explicit.

## 14. Build and verification

### Commands
```sh
export SASS_SLEIGH_OUT=/tmp/sass-semantics
nice uv run sass-build-languages --coverage --output /tmp/sass-semantics
# Finish compilation before parallel Ghidra tests. The build command writes
# compiled files atomically, checks the 16 MiB decompressed size limit, and
# rejects unused-temporary diagnostics.
uv run sass-coverage /tmp/sass-semantics --output processor/SASS/semantics/coverage.json
nice uv run pytest                                   # Python tests, incl. softfloat vs libm and lifted semantics
nice uv run pytest -m ghidra --arch all --fp all     # disassembly, dataflow, semantics, emulated GPU fixtures, coverage
nice uv run pytest -m gpu --require-gpu              # references vs the SM89/SM90 GPU
uv run python -m tests.semantics SM89 readable --family f2fp   # test_pcode_semantics outside pytest
```
To refresh all committed coverage files (manifests, evidence, `coverage.json`, report) without Ghidra,
use `uv run sass-refresh-coverage` (AGENTS.md). Run language builds and GPU tests outside the sandbox;
CUDA device access fails inside it. `NVCC` selects the toolkit. Without a GPU, `pytest -m gpu` skips;
`--require-gpu` fails. `uv run python -m tests.observe FAMILY` runs a family's fixtures and prints raw GPU
outputs without asserting.

### Ghidra emulation
- `src/sass/ghidra_bridge/ghidra_emulate.py` runs decoded p-code through Ghidra's `PcodeEmulator` (its
  real byte executor) and a userop library. It checks actual register values, memory and control flow,
  not a Python reimplementation of the instruction dispatcher. `tests/cases/*` cover values, memory,
  predicates, branches, execution limits and strict fallbacks (`test_pcode_semantics`).
- `GHIDRA_PY` selects the pyghidra Python interpreter. In a restricted environment, set
  `XDG_CONFIG_HOME` and `XDG_CACHE_HOME` to writable scratch directories.
- Production Ghidra checks of the control family pass on all twenty languages, including exact named
  deferred waits.

### Whole-kernel GPU fixtures
- The scalar GPU fixtures (`tests/harness/scalar.py`) compile kernels via the CUDA Driver API (ctypes)
  and execute their actual `.text` in the emulator, from the prologue through EXIT, comparing 128
  random/edge input vectors per kernel (four blocks of 32), including NaNs, infinities, denormals,
  signed zero and integer boundaries. Target mnemonics must execute in the emulator (decoded with
  pydecode). `test_fixtures_emulated` runs the SM89/SM90 fixtures through the shared kernel scheduler
  (`docs/emulation.md`) on Ghidra.
- Every fixture has an independent reference: `test_refs_on_gpu` checks it against the GPU and
  `test_fixtures_emulated` checks the emulated kernel against it, so only the former needs a GPU.
- Scalar fixture results on the RTX 4070 Laptop GPU: 96 kernels, all 12,288 output comparisons passed.
  The `isetp_ex` PTX 64-bit comparison compiles to a low-word ISETP followed by
  `ISETP.GE.U32.AND.EX`; all 128 vectors matched.
- Launch layout: the cubin's PARAM_CBANK and KPARAM_INFO records supply parameter offsets and sizes. For
  these SM89 kernels, bank 0 parameters begin at 0x160, with the two 64-bit pointers at 0x160 and 0x168.
  Actual constant sections are loaded into `cbank`; launch dimensions and named TID/CTAID special
  registers are seeded. Kernel PC bounds and an instruction budget reject fallthrough and infinite
  loops.
- Coverage: integer arithmetic, IMAD low/high/wide, LOP3, SHF, LEA, predicates/selects, PRMT,
  HADD2/HFMA2 and the MMA constant move, DADD/DMUL/DFMA/DSETP, FADD/FMUL/FFMA, FSEL, FMNMX, FSETP,
  F2I.TRUNC.NTZ, I2FP, moves, uniform/ordinary constant loads, global/shared/local loads and stores, and
  predicated branching with BSSY/BSYNC. FADD.FTZ and FFMA.SAT have dedicated fixtures. Directed rounding
  has eighteen: .RZ/.RM/.RP for each of FADD/FMUL/FFMA/DADD/DMUL/DFMA, each with edge vectors whose
  residual lies below the wide format's precision, exact cancellations and overflow. FSEL and FMNMX
  min/max have dedicated fixtures, including FMNMX.FTZ and mixed NaN/signed-zero/denormal pairs.
- Mode-specific fixtures replace one arithmetic word in a compiled kernel to request SASS modes
  directly; scheduling bits and compiled prologues remain intact. The manifest records these patches.
- Comparison: floating results are bit-exact except that two NaNs compare equal regardless of
  payload/sign (independently for each packed half); FSEL/FMNMX and MMA move constants are compared
  bit-exactly, including NaN canonicalization. FTZ and saturation have no additional numeric tolerance
  (`tests/README.md`, "Comparison tolerances").
- Outside the scalar fixtures' hardware validation: MUFU operations other than those listed in
  [section 11](#11-runtime-primitives), warp collectives, device calls/returns, barrier reductions and
  cross-thread memory ordering.

### Carry fixtures
- `tests/cases/carry.py` adds 210 patched SM89 whole-kernel variants (26,880 comparisons) for IADD3, LEA
  and IMAD carry chains, including aliased IADD3 outputs, predicate inversion, negate/complement, shift
  boundaries and signed/unsigned full-width overflow. Independent integer references and actual Ghidra
  execution must both match the GPU. The probe checks compiler slot/register assignments before
  replacing eight reserved BAR slots and a placeholder arithmetic instruction; compiled addressing and
  EXIT remain. Other architectures are checked in the emulator, without hardware evidence.

### Shared GPU cases
- The exact-mode single-instruction cases also run through native GPU wrappers; see `tests/README.md`
  ("GPU tests", "Hardware evidence and probes"). These broader probes established SGXT's bit-field rule,
  ISETP.EX's constant F/T comparisons, FMNMX.XORSIGN's signed comparison before sign replacement, I2F's
  high-word 64-bit immediate, F16/F32 F2F NaN canonicalization, F16/F64 F2F quieted NaN payload
  preservation, and descriptor reads under `noexp_desc`. Hardware verification is SM89/SM90-specific;
  other architectures keep guarded native generation and independent reference checks.

## 15. K backend

`src/sass/formal/k/` defines the **executable IR in K**, rather than independently
redefining each SASS opcode. `bits.md` gives the width-explicit integer operators;
`float.md` gives exact IEEE binary arithmetic; `sass.md` gives expression evaluation
and instruction/program state transitions; `ordered.md` gives the ordered statement rules. The Python
exporter translates the existing lifter's output into terms interpreted by those handwritten rules.

The model supports pure bitvector operators, constants, parameters and lazy
expressions over captured temporaries. Ordered statements provide register and
memory access, assignment, conditional blocks, atomic boundaries, terminal
control transfers and typed runtime requests. Named
`@definition` operators expand through their existing definitions; the manifest
retains their names. Decode-time `sel` nodes and staging-only tuples are rejected.
An opaque decoded instruction becomes an explicit unsupported transition, not a
made-up effect. Architecture support follows the existing lifter, including its
selector guards and fallback forms.

`lzcount` (used by the half/BF16 expansions) uses the source width (zero returns that width) and wraps
to the result width. Integer leading-zero counting and floating-point rounding share `SASS-BITS`'s
`log2Floor` helper.

### State and floating point

Registers use R/UR/SR 32-bit and P/UP 1-bit elements. Memory is byte-addressed and
partitioned by the existing space names. Both use the evaluator's zero defaults
and little-endian wide values. Predication happens before effects or operand
reads; a false guard still advances PC by 16. The exporter uses format 2 and requires ordered bodies
for modelled instructions (`sass.formal.k.ordered`); statements execute immediately: a read after a
write observes that write. Explicit temporaries retain captured inputs, and `assign_from_inputs`
calculates its right-hand sides before writing destinations in declared order. Overlaps retain
last-write-wins behavior. Only pure calculations over captured values may share expression evaluation;
state reads and runtime operations execute at their statement positions. The K model is sequential;
atomic boundaries do not introduce a concurrent scheduler.

IEEE operations use exact dyadics (an integer significand times a power of two),
with one final rounding, including fused multiply-add and FMUL scaling. The rules
retain RN/RZ/RM/RP, signed zero, normal/subnormal boundaries, overflow, infinities,
canonical NaNs, and conversion sign rules. SASS-specific FTZ, saturation, and
payload selection remain the existing family expansions; they are evaluated as
bitvector expressions. The readable mode exports the existing readable IR
formulas rather than introducing a different K arithmetic implementation.

A program is a map from PC to lifted instructions. `export_program` defaults to
base `0x100000`, requires nonempty 16-byte-aligned code and an aligned nonzero base,
and reserves PC zero for termination. `export_instruction` also requires an aligned,
nonzero instruction address; re-lift at such an address rather than silently skipping
an instruction lifted at the default zero address. Missing targets, unsupported instructions,
unbound parameters, runtime contract errors, and exhausted instruction budgets
have explicit statuses. Calls and returns follow the lifter's existing flow
targets; no additional call stack, CUDA launch model, scheduler, or concurrent
memory model is introduced.

### Export and execution

K **7.1.337** is pinned. Exporting itself needs only Python:

```python
from sass.formal import k
from sass.semantics import lifter

instruction = lifter.lift("SM89", word, addr=0x100000)
exported = k.export_instruction(instruction)
# Or: exported = k.export_program("SM89", code, base=0x100000, fp="exact")
print(exported.source)
print(exported.manifest())
```

`sass-export-k --arch SM89 input.bin -o program.k` writes a K module and the
adjacent `program.json` contract/provenance manifest. `--base` and `--fp` select
the address and existing floating-point mode. A cubin's code can be obtained
through the existing `sass.decode.cubin` reader.

The optional Python tool adapter compiles definitions into `sass.paths.CACHE`,
keyed by source content, backend, and toolchain version. Compilation is locked
and marked complete only after success. It executes through K, not through the
Python evaluator:

```python
from sass.formal.k import tools
from sass.semantics import evaluate

state = evaluate.State(regs={("R", 2): 17})
result = tools.execute(k.input_term(exported, state, limit=10000))
print(result["regs"], result["pc"], result["status"])
```

Large generated terms use KAST JSON input to avoid the generalized text parser's
memory cost. The ground-term encoder recognizes the exporter's constructors only.
Use `structured=False` for hand-written input requiring additional K syntax.
`tools.execute(..., backend="haskell")` uses the symbolic backend for concrete
execution; LLVM is the default. Both backends execute the same ordered definition. Tool calls run
under `nice`.

A small branching example and direct K commands:

```sh
nice uv run python examples/formal/export.py
nice kompile .cache/formal-example/program.k \
  --main-module SASS-EXPORTED --syntax-module SASS-EXPORTED \
  --backend llvm --output-definition .cache/k-llvm -I src/sass/formal/k
nice krun .cache/formal-example/input.sass --definition .cache/k-llvm --output json
nice kompile .cache/formal-example/program.k \
  --main-module SASS-EXPORTED --syntax-module SASS-EXPORTED \
  --backend haskell --output-definition .cache/k-haskell -I src/sass/formal/k
nice kprove examples/formal/claims.k --definition .cache/k-haskell \
  --spec-module SASS-CLAIMS -I src/sass/formal/k
```

### Published definition

The four modules are literate Markdown: explanations, mathematical notation,
and fenced `k` blocks. K compiles these files directly, extracting the code
blocks. Read [integer bitvectors](../src/sass/formal/k/bits.md),
[exact floating point](../src/sass/formal/k/float.md),
[instruction execution](../src/sass/formal/k/sass.md), and
[ordered statements](../src/sass/formal/k/ordered.md) alongside the
[reading guide](../src/sass/formal/k/reference.md).

Build a complete reference document from those same sources:

```sh
# Debian/Ubuntu document dependencies; no K installation is needed for rendering.
sudo apt-get install --no-install-recommends pandoc texlive-latex-extra texlive-fonts-recommended lmodern
nice uv run python -m sass.formal.k.document
# Check the lifted example's reachability claims during publication (requires K):
nice uv run python -m sass.formal.k.document --prove-example
# Or generate Markdown and LaTeX without a TeX installation:
nice uv run python -m sass.formal.k.document --tex-only
```

The default output directory is `sass.paths.CACHE / "formal-doc"`:
`sass-ir-semantics.md`, `.tex`, and `.pdf`, with a LaTeX `.log`.
`--output-directory PATH` chooses a destination. The publication includes every
handwritten rule, typeset equations, a table of contents, and a source SHA-256
fingerprint. The publisher includes the executable K code blocks of all four modules verbatim,
with syntax highlighting and visual line wrapping. Conditions, casts, cell
contexts, and attributes retain their original K spelling and grouping.
`rules.json` preserves every rule's exact text, filename, and source line.
Pandoc and LaTeX render the result. CI publishes the Markdown, LaTeX, PDF, and source-rule manifest as
the `formal-semantics` artifact.

The worked program is assembled, lifted, and exported by the document builder.
It increments an aliased R0, branches on P0, optionally adds two, and exits.
The document includes the actual lifted IR and K module, inputs, and reference
K reachability claims for both branch paths. Eleven generated claims
cover each instruction, halting, and the two complete executions; the taken BRA and EXIT waits require
explicit environment completion responses. `--prove-example` checks them with K and stops publication
on failure. The PDF quotes the two complete-execution claims directly from `claims.k`
and includes the prover's actual standard output. `proof.json` records that
output, proof status, and source fingerprint. Without the option,
the publication explicitly marks the claims as unchecked. A state graph uses
the generated boundary values. The K source remains the executable definition. A K regression checks
the final registers and instruction counts, proves the execution claims, and
rejects a corrupted intermediate result. Reproducible assembly, bytes, manifest,
module, inputs, claims, and proof records are written to `formal-doc/example/`
and included in the CI artifact. Rendering unchecked claims needs no K installation;
CI checks the proof when publishing.

K's own LaTeX output is not used because it is unavailable in the pinned release: upstream removed
the serializer, output mode, and `latex(...)` functionality in
[PR #3968](https://github.com/runtimeverification/k/pull/3968), merged 2024-02-09. The
[review issue](https://github.com/runtimeverification/k/issues/3909) records missing
formatting-prelude support; the older PL tutorial still describes the removed interface (checked
2026-10-26). The current K documentation uses the
[literate Markdown workflow](https://kframework.org/k-distribution/k-tutorial/1_basic/08_literate_programming/)
and `k-web-theme`, whose
[book builder](https://github.com/runtimeverification/k-web-theme/blob/master/index.js)
calls Pandoc with XeLaTeX; [KEVM's Jello Paper](https://jellopaper.org/evm/) displays explanatory prose
and literal K code. These workflows publish the executable source but do not restore the historical
mathematical rule formatter; this publication follows the same approach with plain K listings, with
its lifted-program reachability claims checked by K.

### Runtime contracts and verification limits

Runtime primitives and effects are an explicit environment boundary. The
manifest lists names, argument/result widths, required context categories, and
per-instruction call-site ids. These context categories describe the contract
provider's responsibility; they do not claim a formalization of that environment.

Concrete execution requires a response transcript. Each entry is indexed by
zero-based execution `step`, instruction `pc`, and site `id`: runtime operation IDs are nonnegative
statement positions and pure numerical response IDs are negative, so the two kinds cannot collide
within an instruction. A response supplies the operation `name`, evaluated integer `arguments`, typed
result list (`width` and `value`), `events`, and the environment maps `before` and `environment`
(after). K checks the request, result range, and pre-environment match; it appends the supplied events
and installs the supplied post-environment. Missing or mismatched responses fail. A width-zero
effect returns zero. Skipped guards/conditional arms do not request responses.

`k.input_term(..., responses=[...], environment=".Map")` constructs this input.
Events are a K List; environment values are K Maps. They default to `.List` and
the supplied initial environment. If an effect changes the environment, subsequent
responses must explicitly identify that new pre-environment. The model never
calls the Python or C++ runtime implicitly. Tests may obtain observations from
that runtime and explicitly supply them; this establishes agreement with the
runtime's model, not additional hardware evidence.

MUFU keeps an explicit approximation contract: its result must fit the declared width, and its
response must contain no events or environment change. This adds no approximation axioms or hardware
evidence. Synchronization operations (barriers, convergence) likewise consume explicit responses;
the formal backend has no concurrent scheduler.

Symbolic proofs import the base model and any chosen contract module explicitly.
A contract module may provide rules for `invoke`; those rules are assumptions
about the environment and should be documented alongside the claim. The base
model supplies no MUFU approximation axioms, warp scheduling axioms, or barrier
no-ops. A primitive response transcript is a concrete assumed environment trace.

`examples/formal/claims.k` contains claims for a predicated-off instruction,
modular addition, aliased operand reads, and a short branching program, with no
primitive contracts. `false-claim.k` deliberately asserts `1 + 1 = 3` and must
fail. All 64 formal execution/contract checks pass on SM89 in both FP modes. These proofs establish
properties of the handwritten IR model. Export correctness is regression-tested against the existing
evaluator and shared cases; hardware correctness still depends on independent references and GPU
observations. K checks do not inflate the committed SASS hardware evidence.

### Optional toolchain container

The published Noble package is pinned by SHA-256. It can be installed on a CI
runner or used in an isolated container:

```sh
mkdir -p .cache/k-toolchain
curl -fL --retry 3 -o .cache/k-toolchain/k.deb \
  https://github.com/runtimeverification/k/releases/download/v7.1.337/kframework_7.1.337_amd64_ubuntu_noble.deb
nice docker build -f src/sass/formal/k/Dockerfile \
  -t nvdisasm-re-k:7.1.337 .cache/k-toolchain
SASS_K_CONTAINER=nvdisasm-re-k:7.1.337 nice uv run pytest -m k --arch SM89,SM90 --fp all
```

The Dockerfile verifies
`3692997e6bfa4be490d24bd9201289d4a05872889c9da725dda21e99d03d6990`
before installing. `SASS_K_CONTAINER` selects the tool container; alternatively
use installed tools on PATH or `SASS_K_BIN` for a directory of K executables.
Container executions disable networking and run as the caller. Definitions,
inputs, and outputs are bound at their original absolute paths.
