# Symbolic memory addresses

`sass-symbolic FILE [--kernel NAME] [--json]` reports every global, shared and local load, store
and atomic of a kernel with its address and execution condition. Both are expressions over the
kernel's inputs. FILE is a cubin or `.sass` source. The library entry point is
`sass.symbolic.execute.accesses(cubin_bytes, kernel_name)`, which returns `Access` records with exact
`bitvec` expressions. `sass.symbolic.normal` renders those expressions.

## Buffer requirements (2026-12-10)

`sass-symbolic FILE --buffers [--kernel NAME] [--block X,Y,Z] [--grid X,Y,Z] [--json]`
computes a byte range relative to each recognized global pointer argument, including pointer
fields of structs passed by value. It combines loads, stores, and atomics; shared and local
accesses do not contribute. This is the extent a launch may access, not the size the host
allocated. A pointer may point into an allocation, and the allocation may be larger.

```sh
uv run sass-symbolic examples/emulator/times3.sass --buffers
uv run sass-symbolic tests/symbolic/Conv3d-3x3x3.cubin --kernel conv3d_kernel \
    --buffers --json
uv run sass-symbolic tests/symbolic/tiles.cubin --kernel tiled_gemm \
    --buffers --block 16,16,1
```

The library returns integer formula objects, which can be printed or evaluated without
wrapping at a machine word's width:

```python
from pathlib import Path
from sass.symbolic import buffers

result = buffers.analyze(Path("times3.cubin").read_bytes(), "times3")
for b in result.buffers:
    print(b.pointer, b.bytes, b.status)  # arg0 / arg1: 4*nctaid.x*ntid.x, exact
    print(b.bytes.evaluate({"ntid.x": 32, "nctaid.x": 3}))  # 384
```

`analyze(data, name, *, block=None, grid=None)` returns an `Analysis` with `buffers`,
`assumptions`, `unresolved` accesses, and loop counts and back-edge conditions. `json()` renders
the result as JSON-compatible data. Each `Buffer` has:

- `pointer`: `arg0`, or a struct field such as `arg0[127:64]`.
- `min_offset` and `end_offset`: inclusive lower bound and exclusive upper end, in bytes.
- `bytes`: `max(0, end_offset)`, the extent following the supplied pointer, including gaps;
  `preceding_bytes`: `max(0, -min_offset)`, the extent preceding it. Neither is a count of the
  distinct bytes touched. An empty domain has zero extents.
- `status`: `exact` when the extrema are established as attainable, `upper_bound` for a
  conservative enclosing range, or `unknown` when a complete range cannot be computed.
- `sites` and `reasons`: contributing instruction addresses and explanations for lost precision.
  Unknown results have null complete bounds; `partial` retains bounds from the understood accesses.

Unspecified block and grid dimensions stay as `ntid.*` and `nctaid.*`; scalar arguments remain
`argN` or their actual struct slices. Required block metadata is substituted as a fact.
Explicit dimensions must satisfy the metadata and hardware limits. `__launch_bounds__` is a
thread-count limit, not a selected block shape. Launch prediction's race/hole assumptions are
not used. The unchanged access-reporting mode does not accept `--block` or `--grid`.

The calculation uses readable integer arithmetic's no-overflow and nonnegative input/index
assumptions, stated in every report. Offsets themselves may be negative. Bounds cover all
threads and blocks of the launch and every loop iteration. Solved trip counts are substituted;
an unsolved count remains `n.<header>`, with its back-edge condition reported. Such a result is
conditional on that count, not a guessed loop length. Formulas can contain `min`, `max`,
`floor`, and `condition ? yes : no` for empty or guarded domains.

Guarded composite indices retain useful relationships: a tiled GEMM's `row + column*M` is
bounded using the guards on `row` and `column`. For the 16-by-16 fixture, a covering grid and
positive dimensions give A/B/output extents `4*M*K`, `4*K*N`, and `4*M*N`; partial grids can give
smaller extents. Correlated or sparse ranges are conservatively marked `upper_bound`, even
where evaluating a formula gives the exact extent. Guards reading loaded data may be ignored
to obtain a conservative bound, with a reason. Loaded indices, unsupported address operations,
and ambiguous pointer bases produce unknown results. Unattributed global accesses prevent a
complete size claim for every recognized pointer they might reference. Unused pointer arguments
cannot be distinguished from unused scalar arguments using parameter metadata alone.

Masks and power-of-two shifts in guards define coordinates used to rewrite flattened indices.
For example, `t = (t % 16) + 16*((t / 16) % 16) + 256*(t / 256)`. Bounding these coordinates
with their guards removes the Conv3d input's former 1,092-byte margin at each end. These tile
widths come from the instruction expressions; they do not fix the block or grid dimensions.
Partial tiles may correlate the coordinate ranges, so the status remains conservative.

With no launch supplied, Conv3d's weights formula is `864*(floor((G-1)/4)+1)` and its output
formula is `4096*(G-1)+4*B`, where `G=nctaid.x` and `B=ntid.x`. Its input formula also retains
these symbols, with guarded minima/maxima. Evaluating those formulas at `B=1024`, `G=64` gives
ranges `[0,13824)`, `[0,262144)`, and `[0,131072)`. This launch is a validation point, not an
input to deriving the symbolic formulas. A conservative lower bound below zero in other
kernels means that preceding bytes have not been ruled out, not that they are necessarily read.

`tests/test_buffers.py` checks formulas against independently enumerated source indices for
Conv3d (formulas derived with no launch supplied, then checked at several block/grid sizes),
guarded flattened coordinates across partial tiles, a shared-memory tiled GEMM, a guarded
8-by-8 copy, and interleaved rows. The handwritten
`tests/symbolic/tiles.cu` contains textbook GEMM and tile-copy patterns, also present in
CuLifter's `KC_sgemm_tiled_smem` and `SH13_2d_tile_8x8`; its committed cubin makes tests independent
of that submodule and the compiler. Rebuild with CUDA 13.0.88 (the dev dependency):

```sh
nice uv run python - <<'PY'
import subprocess
from sass import paths
subprocess.run([paths.NVCC, "--allow-unsupported-compiler", "-arch=sm_90", "-cubin",
                "tests/symbolic/tiles.cu", "-o", "tests/symbolic/tiles.cubin"], check=True)
PY
```

## Access report

```
$ uv run sass-symbolic tests/symbolic/Conv3d-3x3x3.cubin --kernel conv3d_kernel
  0x0110 store  ram       32  [arg1 + 4096*ctaid.x + 4*tid.x]
  0x01f0 load   ram       32  [arg2 + 16384*i.0x190 + 4*tid.x + 4096*(ctaid.x % 4) - 1092]  if tid.x % 16 != 0 && ...
  0x0200 load   ram       32  [arg0 + 108*i.0x190 + 864*(ctaid.x / 4)]
  ...
  0x0b90 store  ram       32  [arg1 + 4096*ctaid.x + 4*tid.x]  if 8 <= n.0x190
```

It runs on the lifter's ordered semantics (`lifter.lift(...).body`). Symbolic values are
`bitvec.Expr`s whose free variables are `bitvec.param`s. There is no separate IR.

## Inputs (`inputs.py`)

| Source | Symbol |
|---|---|
| `SR_TID.*`, `SR_CTAID.*`, `SR_LANEID`, the generic window registers | `tid.x`, `ctaid.x`, `laneid`, `swinlo`, ... |
| other special registers (clocks, ...) | `SR_NAME@pc`, a new value at each read |
| `c[0x0]` bytes of parameter `i` (`EIATTR_KPARAM_INFO`) | `arg<i>`, sliced or concatenated for partial reads |
| `c[0x0]` launch constants (`sass.launch.LAUNCH_LAYOUT`, `GRID_LAYOUT`) | `ntid.*`, `nctaid.*`, `stack`, `shared_window`, `local_window` |
| the global memory descriptor (`launch.GLOBAL_DESCRIPTOR`) | `desc` |
| other constant offsets | `c[bank][offset]` |
| a register read before any write | `entry.R5` |
| a load from a space the kernel never stores to | `ram[address]` (`bitvec.load`), its value at kernel entry |
| a load from a space the kernel stores to | `ld@pc.k`, a fresh value (there is no store forwarding) |
| a runtime operation's result (`Special`) | `name@pc.k` |

The cbank address is `bank << 32 | offset`, as the lifter emits it.

**Struct arguments (2026-12-10).** The cubin records a struct passed by value as one parameter of its
total size (CuLifter's `kc_sgemm_tiled(KCSgemmTiledParams p)` is one 48-byte `arg0`), never its
fields. A partial read is a slice `arg0[hi:lo]`, and `normal.value` reads a slice of an input as its
own value, a field in [0, 2^w), not as a C cast of the whole input. A cast assumes the bits above it
are 0 (no overflow), so before this, C's `arg0[63:0]` read as `arg0`, and every field above it,
`M = arg0[287:256]` among them, read as 0: the store `C + 4*(i + j*M)` printed as `arg0 + 64*ctaid.x +
4*tid.x`. Adjacent fields of one input merge (`normal.joined`), so a pointer loaded in two 4-byte
halves is still the pointer. The store now reads `64*ctaid.x + 64*ctaid.y*arg0[287:256] + 4*tid.x +
4*tid.y*arg0[287:256] + arg0[63:0]` and the tile loop's trip count `(arg0[351:320] + 15) / 16`, K + 15
over 16. No field is guessed: splitting a struct into 8-byte words still read two 4-byte fields
sharing a word as one integer (`M + N` read as `w`, `M*N` as 0).

Launch limits bound the indices (2026-12-08): every block has at most 1024 threads, grids at most
2^31 − 1 × 65535 × 65535 blocks, warps 32 lanes, and a kernel's `EIATTR_MAX_THREADS`
(`__launch_bounds__`, `cubin.kernel_image`'s `max_threads`; only the product of its three values is
a limit) can lower the thread bound. Each bounded index is a parameter of the bound's bit width,
zero-extended, so `tid.x` is `zext(tid.x:10)` in Conv3d and every range computation sees it. A
launch outside the limits fails, so the exact form is still exact for every kernel that runs.

## Paths and joins

The CFG comes from `Transfer` targets. Direct `goto`, `call` and `return` are supported
(Calls); indirect branches and calls raise `Unsupported`. An unconditional `EXIT`, `RET`
or `BRA` has no fall-through edge; any other transfer falls through statically, and
execution decides whether that edge is taken. Blocks run once each, in reverse postorder. Each edge
carries an absolute path condition. A join's register is an `ite` chain over the incoming edges'
conditions, which are mutually exclusive in an acyclic region. The join's condition is their
disjunction, which `normal.disj` simplifies: `a∧x ∨ a∧¬x = a`, absorption, and
`a∧x ∨ a∧¬x∧y = a∧x ∨ a∧y`. An incoming condition that is an earlier join's disjunction is split
into its disjuncts first. Without that (before 2026-12-08), `Argmax-dim1`'s `argmax_kernel`, a
32-step loop unrolled with data-dependent branches in each step, never merged back to
`tid.x < 2`: each join kept the previous ones whole, and its last conditions, about 800 shared
nodes, would print as about 10^22. Inside an instruction, a predicated or conditional body runs both
arms, then joins them the same way. Each access's condition is the block's condition combined
with the instruction's guard.

Merging rather than forking keeps the work linear in kernel size. For example, Conv3d's 27
predicated loads per iteration would otherwise split into up to 2^27 paths. When a joined `ite`
reaches an address, `normal.cases` lifts it out into separate guarded addresses at report time,
at most 16 per access. The split starts from the access's condition and skips an arm as soon as
its condition contradicts what is already known (the conjuncts of a condition together with its
negation, as the predicated arm's `!(t2 > 6 && t4 > 0)` under the access's `t2 > 6`, `t4 > 0`), so impossible
combinations of differently predicated halves never count toward the 16.

PLOP3's `lut3` and other one-bit definitions on at most four one-bit inputs are replaced by a sum
of products. It is computed from the definition's own expansion, so it stays exact.

### Calls (2026-12-11)

ptxas calls functions in the kernel's own `.text` with `CALL.REL.NOINC`. The caller puts the
return address in a register pair, and the function returns through it with `RET.REL.NODEC`
(`docs/assembling.md`). Neither touches a stack, so a call is inlined at its site.
`Kernel.call` runs the function's blocks as a region from the target, in the caller's state and
under the call's condition `c`. Each `RET` must resolve to `pc + 16`, and the returns' states
join there. Their joined condition is not the disjunction of the returns' conditions. In the fp32
division slowpath those depend on the loaded operands, and their disjunction does not simplify,
so `Softmax`'s store guard read "3 loaded values" instead of `tid.x < 64`.

Instead, the paths through a function split `c`, and each one either returns or ends. While a
call runs, every path that ends (an `EXIT`, the one transfer that ends a path) records its
condition in each active call. The condition after the call is `c ∧ ¬E`, `E` being the
disjunction of those conditions, each taken where `c` holds (`normal.given` drops their
conjuncts shared with `c`). It is exactly `c` without an `EXIT`, and a function with
`@P2 EXIT` leaves `c ∧ ¬P2`. A path stuck in an infinite loop inside the function counts as
returning: such a thread never finishes. A path that ended inside one of the function's loops
has a per-iteration condition, so the returns' own conditions are then kept.

A function is a call target from which a `RET` is reachable, with the calls it makes falling
through to their return addresses. `Kernel.cfg` classifies each call once. A call to a function
that returns falls through to its return address, and `Kernel.call` inlines it. Any other call is
a branch, with no fall-through when unconditional, exactly like `BRA`. A function calling one
that never returns may be judged returning by this rule; inlined, it then returns on no path,
which is the truth. ptxas uses one as a loop exit in `sm_80_opt` `conv2d_kernel`
(`@P0 CALL.REL.NOINC .L_x_10; BRA loop`, the epilogue ending in `EXIT`). Its stores are
therefore after the loop, at `n - 1`, rather than at an iteration. Reverse postorder, dominators
and loops are computed for the kernel and for each function separately. A loop that contains a
call treats every register the function writes, transitively, as written in the loop.

The remaining limits raise `Unsupported`: recursion, a return elsewhere, code shared by the
kernel and a function or by two functions, a loop in a function that runs more than once (its
`h.<pc>` symbols and summary are keyed by the header), and a call to a function with a loop from
inside a loop.

## Loops

A natural loop (a back edge to a dominating header) runs once. The registers it writes start as
fresh `h.<header>.<reg>` symbols, and the back edges' states are joined into each register's next
value. Accesses inside the loop, and values leaving it, stay in terms of those symbols until they
are reported.

Each reported address and condition is then resolved one loop at a time, innermost first
(`Kernel.resolve`). Inside the loop it is taken at iteration `i.<header>`, the count of
iterations completed. After the loop it is taken at the last iteration, `n.<header> - 1`, where
`n` is the trip count (free). `Kernel.at_iteration` works on expressions, not registers:

- if an expression E's step over one iteration, `E(next) - E(h)` as an exact polynomial modulo
  2^w, is free of header symbols, E at iteration `at` is `E(init) + at * step`;
- otherwise its subexpressions are resolved the same way, largest first;
- a header symbol left over is its entry value at iteration 0 and its next value at the previous
  iteration otherwise, `ite(at == 0, init, next(at - 1))`, or just the latter when it equals init
  at 0;
- a header symbol whose next value leads back to itself without a polynomial step becomes a fresh
  `loop.<header>.<reg>`. An address with one is *unresolved*.

Because steps are taken for whole expressions, a 64-bit pointer stepped through a carry
(`IADD3 Rlo, P1, Rlo, 0x80` then `IADD3.X Rhi, ..., P1`, or `IMAD.X`) is one 64-bit addition
once its halves are rejoined, and a pointer copied each iteration (`MOV R4, R0` in
AdaptiveAvgPool's `mean_kernel`) is the copied value at the previous iteration. Nested loops are
regions inside the outer loop's pass.

On the SM90 VINE corpus (2026-12-07; 664 of 722 kernels analyzed then, the rest having local `CALL`s),
unresolved accesses fell from 374 with per-register summaries to none with this approach and
context-pruned case splitting (Paths and joins). The last 14, in resnet18's `conv2d6` and
`conv2d8` and both `Upsample-bilinear` `resize2d_kernel`s, went with one fix to that pruning: their
address register is written by a predicated `IMAD.WIDE` under a compound predicate (`conv2d8`: `@P3 IMAD.WIDE R14,
R11, 0x4, R4` then `@P3 LDG [R14.64]`, P3 being `t2 > 6 && t4 > 0`). The register is
`ite(P3, new, stale)`, and only the stale arm, last iteration's value, has no polynomial step.
`resize2d_kernel`'s addresses depend on float arithmetic and split into up to nine cases each.

### Accessed values (2026-12-08)

Each `Access` also carries its `value`. For a store it is the value written, and for a load the
loaded value's symbol: `ld@<pc>.<k>` in a space the kernel also stores to, otherwise
`load(space, address)`. An atomic access carries the value it writes. A vector add's store is
`nanresult(fadd(ld@0x50.0, ld@0x60.0, 'RN'), ...)`. Values stay as the loop pass built them,
with header symbols unresolved, so a loaded value is the same expression wherever another value
uses it. That identity is what element types are inferred from. Resolving the values through the
loops as well cost 13% of the corpus analysis. `--json` reports the value as `value`.

### Trip counts (2026-12-08)

After the pass, each loop's back-edge condition is resolved at iteration `i` (`Loop.back`,
`Kernel.trips`, `execute.analysis`). `solved` reads the one conjunct that depends on `i`, a
comparison `L < R`, `L <= R` or `L != R`, as the difference `d = R - L = d0 - s·i` of readable
polynomials. The loop continues while that holds after iteration i, so it runs
`n = ⌈d0 / s⌉ + 1` times (`d0 / s + 1` for `!=`, only when s divides d0). A symbolic d0 needs a
step of 1; otherwise d0 must be a constant. Anything else leaves `n.<header>` free.
`sass-symbolic` prints one line per loop before the accesses (`loop 0x0190  n.0x190 = 8`, or
`free:` and the condition), substitutes solved counts into the readable forms and adds `loops`
to `--json`. The exact forms keep `n.<header>` free, because the count assumes no overflow. On the
corpus, all 80 loops solve: Conv3d's runs 8 times, Linear's matmul loop 8, resnet18's 7 to 512, and
a loop counting up to a parameter runs `arg1` times.

## Normal forms (`normal.py`)

Both forms come from one integer form, `value(e)`: the source's integer for e, a polynomial
with integer coefficients over atoms, equal to e modulo 2^w. Defined operators are lowered first.
Arithmetic is exact on integers, so add, sub, neg, mul and shl build no floors; a constant reads
as a signed w-bit number (`0xfffffff7` is −9). An operation that needs its operand as an integer
casts it, and a cast is the only place a value's width makes a floor. Casting a w-bit value P to
an integer in [low, low + 2^w) (low 0, or −2^(w−1) signed) gives P − 2^w·q, where
q = ⌊(P − low)/2^w⌋ is the **overflow count**: how many times P wrapped (`overflow_count`).

| expression | value |
|---|---|
| w-bit add, sub, neg, mul, shl by k | the operands' polynomials combined, no floor |
| zext, `x >> k`, `x[hi:lo]` with lo > 0, `x & m`, `concat`, carries, `x | y` | of the operand cast unsigned: x, ⌊x/2^k⌋, ⌊x/2^lo⌋, per run of ones `lo..hi` in m 2^lo·⌊x/2^lo⌋ − 2^(hi+1)·⌊x/2^(hi+1)⌋, 2^k·h + l |
| sext, `sar` | of the operand cast signed, `index`: the reader also takes it as non-negative (sign bit 0) |
| `x[n-1:0]` | x cast signed to n bits, after `sliced` (below) |
| not, `y ⊕ (2^n − 1)` with y < 2^n | (2^n − 1) − P of the cast operand |
| carry `2^j <= S` | ⌊S/2^j⌋ when S < 2^(j+1), ⌊S/2^j⌋ − ⌊S/2^(j+1)⌋ when S < 3·2^j (IADD3's `Pu` beside `Pv`) |
| `x & y`, one passes through (2026-12-08) | x when x's low zeros cover every bit y might clear (`(x << 4) & ~15`); y when y fits in x's known low ones (`(x & 7) & ~(y << 3)`, half of LOP3's bit select `(a & b) | (~a & c)`) |
| anything else | an opaque atom |

A low slice reads its operand's low n bits as the source wrote them (`sliced`): it drops the
2^n·q terms of the overflow counts of casts inside the operand (`counted`), so each operand
enters at its own n bits, and reads the constant as a signed n-bit number. IADD3 adds zero-extended
operands at 64 bits, so `(zext64(x) + zext64(-1))[31:0]` reads `x - 1`: −1's cast added 2^32, and
folding left `0xffffffff`. Other multiples of 2^n stay, since in `x − 2^32·⌊x/2^32⌋`, x's low
word, the multiple of 2^32 is the truncation itself.

A floor ⌊P/2^k⌋ keeps its dividend as written (`whole_multiples`): only terms whose coefficients
are multiples of 2^k come out (⌊(2^k·Q + R)/2^k⌋ = Q + ⌊R/2^k⌋, the floor's integer translation),
and no other coefficient is rewritten with a chosen remainder (17·x is not 32·x − 15·x). A step
that needs a remainder picks it: `divided_folded` tries both readings, and the reader identifies
floors by their dividends' remainders (`same`). Further identities:

- ⌊(2^j·A + B)/2^k⌋ = ⌊A/2^(k−j)⌋ when 0 ≤ B < 2^j;
- ⌊⌊A/2^j⌋/2^k⌋ = ⌊A/2^(j+k)⌋;
- a floor whose bounds decide it is that constant;
- an overflow count or a carry (`count`) is never a division by a constant, which compilers
  write as a high slice: ReflectionPad2d's carry ⌊(⌊y/18⌋ + 2^32 − 1)/2^32⌋ folded into a
  division by 18·2^32 hid that it is the low word's overflow.

Bounds come from the polynomial (an atom of w bits is in [0, 2^w), a truncation
`a − 2^k·⌊a/2^k⌋` in [0, 2^k)) and from the expression it was built from (`span`: widths,
extensions, sums, masks, shifts, extracts, concat, ite). A floor atom is the 128-bit expression
`P >> k` (arithmetic, as P may be negative) and a division the 128-bit `udiv`; `floor_of`,
`division_of` and `divisor` read P and the divisor back from the atom itself (`polynomial`), so no
table maps them. Floors are exact modulo 2^w for w + k ≤ 128.

- `exact(e)` is `value(e)` modulo 2^w. It decides loop steps and is what JSON output reports
  (`exact_address`, `exact_condition`). An `IADD3` / `IADD3.X` pair, `IMAD.X`, and
  `LEA` / `LEA.HI.X` of a sign-extended index (`SHF.R.S32.HI` as the sign) all cancel to one
  64-bit addition.
- `readable(e)` decides each overflow count of e's casts, innermost first (`Reading`): one that
  bounds (`linear`) fix is that value, known rather than assumed; one that can be 0 is assumed 0,
  C's rule that signed overflow does not happen; one that cannot stays. A cast to signed for sext
  or sar also assumes the sign bit 0 (indices are non-negative), and so does a machine-width
  input's signed cast, also where loop resolution rebuilt it from a polynomial. Each equation is
  solved for its own floor or division atom, so a low add's overflow and its carry agree. A solved
  floor ⌊b/D⌋ = t bounds every input in b given b's other terms (`ranges`), which the floors
  rebuilt from the solutions use: `16·i + …` not overflowing puts i below 2^28. Ranges are an
  argument of the functions that build floors, never module state, so the exact form cannot see
  them. The result is read with signed coefficients, and `c·a + d·⌊a/2^k⌋` is written back as
  `c·(a & (2^k − 1))` where that shrinks d, so masks read as written; `b` may itself be a shift of
  a, so `(x & 255) >> 4` reads `(x / 16) % 16`.
- The readable form prints a shift by k as `/ 2^k` and a mask of the low k bits as `% 2^k`
  (2026-12-08), floor division being exact under its no-negative-values assumption. Other
  masks stay `&` and `|`, and XOR prints `⊕`. Powers of two from 2^16 print as `2^n`, one less
  as `2^n - 1`: a magic-number
  division's shift by 32 reads `/ 2^32`, a pointer's high half `2^32*h`.
- Two more display rules shorten the readable form without touching the exact one. A mask under a
  shift is regrouped, the reverse of pulling whole multiples out of a floor: `c·⌊(a + r)/2^j⌋ − c·2^(k−j)·⌊a/2^k⌋` is
  `c·⌊((a & (2^k − 1)) + r)/2^j⌋`, so ConvTranspose2d's `4*((tid.x + 1) / 2) - 64*(tid.x / 32)`
  reads `4*(((tid.x % 32) + 1) / 2)`. And `~y` stays `~y` as the operand of an operator kept
  opaque (an `&` that is not a mask), where nothing could cancel its `-y - 1` (Tile-2x).
- Constant masks with high bits set print as complements (`tid.x | ~15`).
- `condition(c)` prints an unsigned comparison of `x - s` against a constant k as the range test
  it is: `(x - s) mod 2^w <u k` is `s <= x && x < s + k`, exactly, for 0 < s and s + k ≤ 2^w,
  with s read from the exact form. Conv3d's padding check `1 <= d && d < 17`, compiled to
  `15 <u d - 1`, prints `d < 1 || 17 <= d` rather than `15 < d - 1`, which under the readable
  assumptions would hide the `d = 0` case.
- `condition(c)` also moves negations inward, splits a compare of masked bits with a constant
  into one compare per run of the mask, and drops a `!=` that another conjunct's fixed bits
  decide. ConvTranspose2d's `!((tid.x & 0x21) != 1 || 30 <u row || col == 0)` prints
  `tid.x % 2 == 1 && (tid.x / 32) % 2 == 0 && tid.x / 32 <= 30`: col odd, row even (the source's two
  `% 2 == 0` tests, which the compiler merged), and row ≤ 30, col odd implying col ≠ 0.
- `readable` keeps float conversions (`cvt.*` to or from a float type) as calls,
  `cvt.rn.f32.u32(tid.x % 16)`: their integer expansions repeat at every use, and
  `Upsample-bilinear`'s `resize2d_kernel` conditions printed as 13 MB each.
- `decided(c)` makes `x == k` false (and `x != k` true) when k is outside x's range, after
  moving negations, constant offsets and low slices from x onto k modulo 2^w. The executor and
  case splitting apply it as they build conditions, so it is exact and affects the exact form
  too. The compiler keeps unsigned lower-bound checks it cannot rule out, such as Conv3d's
  `R13 == -2` for `R13 = tid.x & 15` (`ax7 + (tid & 15) >= 1` at ax7 = 2); they become false.
  Orderings (`<`, `<=`, signed when both sides are below the sign bit) are decided the same way
  from both sides' ranges: Conv3d's `h + 1 < 17` for `h = (tid.x / 16) % 16`, and, with the
  launch bound, `d + 1 < 17` for the depth `d = 4*(ctaid.x % 4) + tid.x / 256`. `settled` runs
  every resolved address and condition through `simplified` again, since loop resolution
  substitutes values into comparisons without it. Conv3d's window center then loads
  unconditionally.
- A range test's upper half is left out where its operand cannot reach it (`d < 17` for
  `d <= 15`), and a comparison with a constant side reads with the other side's offset moved
  over, `tid.x % 16 + 2 <= 16` as `tid.x % 16 <= 14`.
- An atom's bounds are its structural range (`span`), not its width: `ctaid.x % 4` is at most 3.

### Divisions by constants (2026-12-08)

The compiler divides by a constant d as a multiply by M ≈ 2^k / d and a shift: `IMAD.HI` (the
product's high word, ⌊M·x / 2^32⌋), then a shift, which `value` merges into one floor ⌊M·x / 2^k⌋
(a shift of a shift, of a zero extension, or of a low slice that keeps the value). `magic`
rewrites ⌊(M·Q + c) / 2^k⌋ as the division atom ⌊Q / d⌋, d = ⌈2^k / M⌉, when
Granlund and Montgomery's condition proves it over Q's bounds [0, X]: with e = M·d − 2^k ≥ 0,
e·X + c·d < 2^k. A division atom is a 128-bit `udiv` expression (`division_of` reads it back). It
nests like a floor (⌊⌊Q / a⌋ / b⌋ = ⌊Q / ab⌋), bounds a remainder `Q − d·⌊Q / d⌋` to [0, d), and
reads `Q % d` as a `urem`. Two forms hide the multiplier from a coefficient gcd:

- a floor already split, `⌊(a + ⌊b / 2^j⌋) / 2^k⌋`, which is ⌊(2^j·a + b) / 2^(j+k)⌋ (`folded`);
- coefficients kept only modulo 2^k, as a 32-bit product leaves them. ⌊P / 2^k⌋ =
  ⌊(P − 2^k·A) / 2^k⌋ + A for an integer polynomial A, so `multiplier` takes each coefficient's
  quotient q_m = c_m·M⁻¹ modulo 2^k as signed and keeps the A terms as they are. M is tried among
  the coefficients, their gcd, the constant and each one's odd part, and the constant is tried
  both as a rounding offset and as M times Q's constant (2026-12-09): ConvTranspose2d's
  `x % 9 / 3` is ⌊M·(16·i + … − 9·v + 1)/2^33⌋ with M = 0xaaaaaaab, no coefficient M itself, and
  Q − 1 reaching −1.

The exact form divides only where the proof holds for all inputs. Most dividends are 32-bit values that
readable assumes below 2^31 (a sign-extended `IMAD` result in resnet18's `conv2d_kernel`), so
`readable` rebuilds every floor and division from its operands after substituting its
assumptions (`Reading.read`, `under`). It uses the ranges those assumptions give atoms: an assumed
⌊a / 2^k⌋ = t puts a in [t·2^k, (t+1)·2^k). Only the ranges of the expression's own subterms
apply (`ranges`), and the exact form never sees them. resnet18's conv2d load
then reads `arg2 + 896*i.0x2e0 + 1792*(((64*ctaid.x + (tid.x / 16)) % 784) / 7) +
8*((1024*ctaid.x + tid.x) % 112) - 2700`, a 28×28 feature map's row and column, where it printed
as multipliers like `1402438301*(tid.x / 16)`.

On the SM90 VINE corpus (2026-12-08):
- 974 readable addresses and 238 conditions are shorter, and none longer;
- no multiplier of 8 or more digits is left;
- the divisors are 7, 49, 784, 324, 18, 31, 10, 5 and their multiples;
- the exact forms showed no mismatch in 87,912 random evaluations;
- the readable forms showed none in 26,128 evaluations at inputs below 256, where their
  assumptions hold;
- the sweep takes 13.7 to 14.0 s against 13.3 s before.

### Two's complement after assumed floors (2026-12-08)

The readable form of a w-bit value modulo 2^w reads its polynomial's coefficients in two's
complement, assuming no signed overflow. It used to read them as found. A sign bit that readable
assumes is 0 relates floors whose coefficients in a shifted value are 2^(w-1). Two's complement
reads each such coefficient as -2^(w-1), but they cancel, so the assumed overflow count came out
one too high. nvcc compiles the source's arithmetic shift `(x - 1) >> 1` as
`(sext64(x + 0xffffffff) << 31) >> 32`, which read `((x + 1) / 2) - 4294967297` instead of
`((x + 1) / 2) - 1`. In ConvTranspose2d's `conv2d_transpose_kernel` (VINE `sm_90_opt`), four
loads were 4·2^32 bytes too low for threads inside the launch, on paths where they load.

`trunc` then substituted the floors already assumed before it read the signs, and
`tests/test_symbolic.py` keeps the case. Since 2026-12-09 (below) the value is an integer
polynomial whose constants are read signed, so no coefficient is read modulo 2^w and the case
reads `(x - 1) / 2`.

### Overflow counts instead of eager remainders (2026-12-09)

The normal form used to reduce coefficients modulo 2^w at every node and split each floor's
dividend into a quotient and a chosen remainder (least non-negative or balanced), recorded in
module tables (`FLOORS`, `DIVISIONS`) and a module-level mode for readable ranges. Each choice
made early broke some other kernel: ConvTranspose2d read `t % 9` with a wrong overflow
assumption, and reversing the remainder's sign broke ReflectionPad2d. Now the value is the
source's integer, only casts make floors, a floor's dividend stays as written, and the step that
needs a remainder chooses it (above). Atoms carry their own dividend and divisor, so nothing is
global except caches, and results no longer depend on the order kernels are read (a test that
passed alone failed in the suite).

Atoms are ordered by a structural hash of the expression (`order_key`) inside the polynomial
arithmetic and by their printed text (`atom_key`) only for display: sorting by text cost about
6 s of the corpus check.

On `sm_90_opt`: the exact and readable checks show no mismatch; ConvTranspose2d's addresses
have 16 multipliers of 2^30 or more left, from 107, and its `0x800` load reads the source's
`(x / 9)*256` and `(x % 9) / 3` parts. `sass-check-symbolic` takes 27.9 s (33.9 s before), as
overflow counts no longer seek divisions.

Results on the corpora:
- `sm_90_opt` (dlight-scheduled kernels): the exact forms showed no mismatch in 68,968
  evaluations. The readable forms showed none in 23,840, against 32 before. 8 addresses are
  shorter and none other changed.
- `sm_90`: no address changed.
- That readable check drew every input below 256 and ignored the access's condition and the
  launch, so most inputs were ones no execution has. The four loads were also wrong under the
  real launch, on paths where they load.

`sass-check-symbolic DIR` (`src/sass/check/symbolic.py`, on `feat/tensor-shapes`; VINE tools are
kept out of this branch) runs both checks over a VINE artifact directory. The exact check compares exact addresses and tidied conditions with their
expressions at random inputs. The readable check uses only inputs an execution can have:
- the access's condition holds, so the load or store happens;
- `blockIdx` and `threadIdx` stay within the host's launch (`check/vine.launch`):
  - TVM passes the sizes after the pointers, in its IR's binding order, which the CUDA source
    doesn't show; dimensions the source never uses have size 1;
  - the thread sizes multiply to exactly `__launch_bounds__`;
  - a launch is read only when one assignment fits. Two thread sizes that differ fit either
    way: resnet18's matmul passes 100, 16, 10 for blockIdx.x, threadIdx.y, threadIdx.x.
    The sizes are read for 656 of 664 `sm_90` kernels and 544 of 606 `sm_90_opt` ones; the rest
    keep 256.
- loop counters stay below solved constant trip counts, and the forms checked are the ones
  printed, after substituting the trip counts;
- every other input stays below 256.

Up to 64 draws per case keep the first 4 where the access happens. Results:
- `sm_90`: no mismatch in 87,912 exact and 17,882 readable evaluations; 1,551 of 6,532 cases
  not reached (22 s);
- `sm_90_opt`: none in 68,968 and 19,249; 777 of 5,960 cases not reached (31 s);
- with the fix reverted, every mismatch the readable check reported was in ConvTranspose2d's
  `conv2d_transpose_kernel`.

The cases never reached have guards that random inputs rarely satisfy.

Cost and speed:
- The substitution cost 2 s of the `sm_90` sweep (13.6 s to 15.5 s, back to back).
- `Poly.substitute` now rebuilds only the terms it changes. With that, the sweep takes 14.7 s:
  1.1 s for the correct readable forms.

On the SM90 VINE corpus (2026-12-07):
- readable addresses with a leftover carry predicate fell from 138 to 6;
- 1,289 of the 6,412 accesses read shorter and 18 longer (magic-number divisions whose large
  coefficients the first rule splits), with the regrouping and `~` rules;
- a randomized check of every exact address against its expression found no mismatch in 52,256
  evaluations;
- the corpus sweep takes 13.8 s against 13.0 s before, the cost spread over polynomial
  arithmetic.

### Shared subexpressions (2026-12-08)

`sass-symbolic`'s text output names each subexpression that one access prints more than once,
if it is at least 20 characters long. The definitions print as `let v<k> = ...` lines before the
access, shortest first, each using only earlier names. A name used once is spelled out again.
`normal.shared` does this in one printing pass. Its printer (`normal.Tokens`, a `Printer`)
prints each atom as a token for a node, one node per distinct text. Each node's body holds its own
atoms as tokens. Counting how often each node prints, propagated from parents to children, picks
the names. Expanding the tokens then assembles the texts and definitions. Named terms sort by
their full text, like the unnamed output. JSON output spells everything out.

The machine computes such a value once into a register, but the readable form is a tree and
copied it out at each use. In `sm_90_opt`'s Conv3d input load, the 137-character
`(9*i + … ) / 16` appeared 9 times and its condition repeated each padded coordinate twice. Text
output for the file shrinks as follows:

| file | characters | `let` lines | time |
|---|---|---|---|
| ConvTranspose2d | 200,782 to 70,141 | 417 | 3.4 s to 3.1 s |
| Conv3d-3x3x3 | 23,098 to 13,744 | 19 | |
| Conv2d-3x3 | 16,252 to 12,606 | 11 | |

Naming costs no time: each distinct subexpression is printed once, where the plain output printed
it at every use. A first version printed each access twice (counting, then naming) and took 3.5 s
on ConvTranspose2d. Output without repeats is unchanged (Linear-64-256).

## Verification (2026-12-07)

`tests/test_symbolic.py` checks `conv3d_kernel` from TVM's Conv3d-3x3x3 for SM90 (from the
VINE corpus; `tests/symbolic/` holds the cubin and its CUDA source). It evaluates the exact
addresses and conditions for 256 threads (each padding edge, each `tid.x >> 8`), six blocks and
iterations 0, 1 and 7. For each, the multiset of loads taken must equal what the source's index
formulas and padding condition give over the unrolled 3×3×3 window. Small assembled SM89
kernels cover bounds checks, a grid-stride loop, predication, joins split into cases, shared
memory, dependent loads, and 64-bit pointers stepped through carries (aligned, with the carry
crossing 2^32, and software-pipelined). A randomized check confirms each carry rewrite evaluates
like the original expression.
