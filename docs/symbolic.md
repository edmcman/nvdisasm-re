# Symbolic memory addresses

`sass-symbolic FILE [--kernel NAME] [--json]` reports every global, shared and local load, store
and atomic of a kernel with its address and execution condition. Both are expressions over the
kernel's inputs. FILE is a cubin or `.sass` source. The library entry point is
`sass.symbolic.execute.accesses(cubin_bytes, kernel_name)`, which returns `Access` records with exact
`bitvec` expressions. `sass.symbolic.normal` renders those expressions.

```
$ uv run sass-symbolic tests/symbolic/Conv3d-3x3x3.cubin --kernel conv3d_kernel
  0x0110 store  ram       32  [arg1 + 4096*ctaid.x + 4*tid.x]
  0x01f0 load   ram       32  [arg2 + 16384*i.0x190 + 4*tid.x + 4096*(ctaid.x & 3) - 1092]  if !((tid.x & 15) == 0 || ...)
  0x0200 load   ram       32  [arg0 + 108*i.0x190 + 864*(ctaid.x >> 2)]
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

## Paths and joins

The CFG comes from `Transfer` targets. Only direct `goto` and `return` are supported; indirect
branches and calls raise `Unsupported`. Blocks run once each, in reverse postorder. Each edge
carries an absolute path condition. A join's register is an `ite` chain over the incoming edges'
conditions, which are mutually exclusive in an acyclic region. The join's condition is their
disjunction, which `normal.disj` simplifies: `a∧x ∨ a∧¬x = a`, absorption, and
`a∧x ∨ a∧¬x∧y = a∧x ∨ a∧y`. Inside an instruction, a predicated or conditional body runs both
arms, then joins them the same way. Each access's condition is the block's condition combined
with the instruction's guard.

Merging rather than forking keeps the work linear in kernel size. For example, Conv3d's 27
predicated loads per iteration would otherwise split into up to 2^27 paths. When a joined `ite`
reaches an address, `normal.cases` lifts it out into separate guarded addresses at report time,
at most 16 per access. Cases whose combined condition is contradictory are dropped.

PLOP3's `lut3` and other one-bit definitions on at most four one-bit inputs are replaced by a sum
of products. It is computed from the definition's own expansion, so it stays exact.

## Loops

A natural loop (a back edge to a dominating header) runs twice.

1. The registers the loop writes start as fresh `h.<header>.<reg>` symbols. The body runs once
   without recording anything, and the back edges' states are joined into each register's next
   value.
2. Each register is summarized, with `i.<header>` as the count of iterations completed:
   - a next value that doesn't depend on any header symbol becomes `ite(i == 0, init, next)`, or
     `init` when the two are the same;
   - a step `next - h` that is an exact polynomial (modulo 2^w) free of header symbols becomes
     `init + i*step`;
   - anything else becomes a fresh `loop.<header>.<reg>`.
3. The body runs again from the summary, recording its accesses. Exits leave during the last
   iteration, so they substitute `n.<header> - 1` for `i`, where `n` is the trip count (free).

Nested loops are regions inside the outer loop's passes. The induction check is at 32-bit register
granularity. The compiler's usual pattern, a 32-bit counter rescaled by `IMAD.WIDE` each
iteration (as in Conv3d), is summarized exactly. A 64-bit pointer incremented by an `IADD3` /
`IADD3.X` carry chain is not yet recognized and stays a `loop.` symbol.

## Normal forms (`normal.py`)

- `exact(e)` is a polynomial modulo 2^w over atoms. Add, sub, neg, not, mul and shifts by a
  constant are exact. Low extracts are narrowed first with `bitvec.narrowed`, so
  `(zext64(x) + 1)[31:0]` is `x + 1`. This form decides loop steps.
- `readable(e)` lowers defined operators. It reads through zext, sext, low extracts and
  `concat`, reads constants as signed, and rewrites `2^j q >> k` and `2^j q & m` (when 2^j
  divides m) exactly. It assumes no intermediate result wraps around or changes sign, so the
  output header says that. JSON output keeps the exact expressions (`exact_address`,
  `exact_condition`).

## Verification (2026-12-07)

`tests/test_symbolic.py` checks `conv3d_kernel` from TVM's Conv3d-3x3x3 for SM90 (from the
VINE corpus; `tests/symbolic/` holds the cubin and its CUDA source). It evaluates the exact
addresses and conditions for 256 threads (each padding edge, each `tid.x >> 8`), six blocks and
iterations 0, 1 and 7. For each, the multiset of loads taken must equal what the source's index
formulas and padding condition give over the unrolled 3×3×3 window. Small assembled SM89
kernels cover bounds checks, a grid-stride loop, predication, joins split into cases, shared
memory and dependent loads.
