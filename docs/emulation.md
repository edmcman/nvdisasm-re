# Emulation

Three engines run SASS on a CPU, all from the same lifted semantics (`sass.semantics.lifter`'s
bitvector IR) and the same runtime primitives:

| Engine | Module | Runs | Use |
|---|---|---|---|
| Ghidra | `sass.ghidra_bridge.ghidra_emulate` | the generated SLEIGH p-code in Ghidra's emulator | checking the languages |
| reference | `sass.emulate.reference` | `lifter.lift` + `evaluate.apply`, in Python | the definition; no Ghidra |
| native | `sass.emulate.kernel` | C++ generated per kernel (`codegen`, `cxx`), compiled on first use | speed (equivalence testing) |

The goal of the native engine is equivalence testing: running two kernels (for example a cubin and
ptxas's SASS for a translation of it) over very many inputs, often without a GPU.

The Python reference engine retains up to 1,024 recent instruction lifts across requests. The key
includes the full instruction bytes, PC, architecture, FP mode and lifter implementation. Each
kernel copies the semantic record before using it; the immutable ordered body can be shared. Lane
state, memory, runtime operations and execution frames remain request-local. This saves repeated
lifting when the same kernels run with new input data; eviction only makes a later request lift
the word again.

## Kernel images and device functions

`cubin.kernel_image(data, name, base=0x100000)` places the entry section first and
appends each referenced text section once, following relocations transitively.
The emulator uses this contiguous image for instruction fetch and code addresses.
ELF relocation 58 supplies the absolute call target. Relocations 56 and 57 supply
the low and high words of a symbol address plus its signed addend, including
return addresses. Pass a custom base before creating the launch request so
the PC and relocated addresses agree. Use `base=None` to inspect the original
entry bytes, as GPU fixture fingerprints do.

### Native device assertions

`launch.kernel_request` includes an optional `kernel.assertions` pair of lists
for zero-addend `__assertfail` references. The first holds direct call offsets
(relocations 58 and 75), including the offsets of linked sections. The second
holds constant-bank pointer addresses (relocation 2), encoded as
`(bank << 32) + offset`. An undefined direct assertion target can stay unlinked.

The native executor checks both instruction and call predicates. It recognizes
direct targets and constant-bank pointers, including pointers copied through
registers. A register call requires all eight pointer bytes in order and a
zero displacement. Arithmetic and overwrites clear the affected tags.

At `LEPC` the generator looks ahead at most 24 instructions for an unconditional
call with a stable target. Conditional calls are checked at the call itself.
A confirmed assertion stops execution and reports the kernel, thread, setup
offset and call offset. The metadata participates in the compilation cache key.
Kernels without it incur no runtime checks or tag storage.

## Whole-kernel requests

A kernel request (`sass.launch.kernel_request`) gets the same response from every engine:
`{outputs, threads, steps, visited, exit[, trace]}` or `{error}`. All engines use the C++
scheduler in `include/sass/run.hpp`. Native instructions execute directly; Python reference and
Ghidra lanes use a C callback adapter. `schedule.py` supplies request validation, decoded
instruction facts and diagnostics; it contains no scheduling loop.

The callback adapter passes the program base and an array of `sass::Info` records to one
compiled scheduler. Native kernels still compile their instruction bodies. For Ghidra kernels,
each request owns a decode cache shared by its lanes. Entries contain a decoded instruction
and its p-code program, keyed by address, processor context and all 16 bytes read from the
lane's memory. Each execution starts a fresh p-code frame. A suspended lane keeps its own
frame until it resumes. Ghidra's hash-only prototype cache remains disabled.

### Scope and schedule

`scope="launch"` is the default for every engine: global (`ram`) storage is shared across the
launch, shared storage is private to each block, and local storage is private to each thread.
`scope="block"` isolates global memory by block; `scope="thread"` runs isolated threads without
warp collectives. Ghidra routes global memory through one launch state, shared memory through
each block's state, and local memory through each thread's state.
The removed `cooperative` request field raises a migration error: old `False` is
`scope="thread"` and old `True` is `scope="block"`; `kernel_request` takes no positional
boolean, so pass scope by keyword.

Launch execution is sequentially consistent (SC) with all blocks resident. Each round visits every
block's warps once, executing the live lanes at their lowest PC in ascending lane order.
`schedule="reverse"` reverses block and warp visitation; `"round_robin"` is the default.
`"seeded"` shuffles both orders reproducibly using `schedule_seed` (default `0x5a55`).
Alternate schedules require launch scope. BAR.SYNC holds remain block-local, and WARPSYNC
membership and collective operands remain warp-local. Outputs are read after every thread exits.
When a lane completes plain R2UR or predicate-input ELECT, the scheduler publishes its uniform
destination to every live lane in the same warp, including lanes that skipped the instruction
or waited at another PC. Predicate writes follow each lane's execution guard.
A launch uses one scheduler invocation regardless of host worker count; independent requests
can execute concurrently. Memory resets for each request.

### Memory ordering and external accesses

This stronger visibility model does not validate CUDA weak-memory protocols or GPU residency
requirements. Supported ATOMG transactions and MEMBAR fences run in launch scope.
Launch scope accepts ordinary aligned 8-, 16-, 32-, 64- and 128-bit `LDG.STRONG.SYS` and
`STG.STRONG.SYS` with register, uniform or supported descriptor addresses. They use the shared
global memory image. ptxas encodes acquire and release ordering separately (`CCTL.IVALL` after
the load, `MEMBAR.ALL.SYS` before the store), and those instructions execute on their own.
On SM75, launch scope also accepts weak `LDG.SYS` and `STG.SYS` and `LDG.CONSTANT.SYS`,
which ptxas 13.0.88 emitted for `ld.global.u32`, `st.global.u32` and `ld.global.nc.u32`.
The caller must isolate these buffers from host, peer GPU and other launch accesses and keep
the bytes read by `LDG.CONSTANT` unchanged throughout the launch. MMIO and unresolved system
accesses remain rejected. Launch scope also accepts RED and descriptor-based REDG
`.E.ADD.STRONG.GPU`, as 32-bit integers or `F32.FTZ.RN`. ATOMS integer updates and CAS run on
the block's shared memory; its CAST, ARRIVE and POPC.INC forms remain rejected.
`FENCE.VIEW.ASYNC.S` and `.G` are accepted and leave pending LDGSTS copies pending: PTX performs
`cp.async` in the generic proxy, and the bulk operations this fence orders are not modelled.
Reductions atomically update global memory and discard the old value. Atomic sources, old memory
and returned values are captured before the instruction commits any register or memory writes;
scheduler turns never interleave inside the transaction.

YIELD advances the PC under the instruction-by-instruction scheduler. It makes no timing or
fairness guarantee. Other unsupported instructions keep their runtime errors; synchronization
context flags cannot enable rejected ordering operations. Unsupported environment controls fail
explicitly. Polling may exhaust the per-thread instruction limit; when no warp can progress the
scheduler reports `no thread can proceed` instead.

### Kernel arguments

Kernel arguments follow the cubin's parameter order, sizes and offsets.
`launch.serialize_arguments` accepts unsigned integers, encoded little-endian at the declared
size, or `bytes`, `bytearray` and `memoryview` payloads of exactly that size. Aggregate arguments
can use raw bytes (for example, a 12-byte struct); signed integers and floating-point values
use explicitly packed bytes, such as `struct.pack("<i", -1)` or `struct.pack("<f", 1.5)`.
Missing or extra arguments, negative or overflowing integers, wrong payload sizes and unsupported
types are rejected. Packing preserves alignment gaps and neighboring constants.

### Launch geometry

`kernel_request(image, arguments, memory, threads=None, block=32, output=None, context=None, *,
grid=None, cluster=None, scope="launch", schedule="round_robin")` accepts integers or one-to-three-element
tuples/lists for `grid`, `block` and `cluster`; omitted axes are 1. For example,
`grid=(2, 3), block=(3, 3, 5)` launches 270 threads. Explicit geometry derives the count;
a supplied `threads` must agree. Dimensions are positive uint32 integers and the total
count must fit uint64. Explicit requests carry normalized `kernel.grid` and `kernel.block`
triples alongside `threads` and `block_size`.

Without `grid`, the requested count is retained and an X-only grid is inferred by ceiling
division. Scalar calls keep their legacy request shape, including callers that edit
`kernel.threads`; a final emulator block may be incomplete. Both blocks and their threads
are enumerated with X varying fastest, then Y, then Z. Output records, traces and error
thread numbers use that block-major linear order. `SR_LANEID` is the block-local linear
thread rank modulo 32.

Interacting blocks may end in a partial warp. Warp groups restart in every block;
active/waiting masks and WARPSYNC membership include only existing lanes. BAR.SYNC
still waits for every live thread in the block.

### Thread-block clusters

For SM90 and later, `cluster` gives the number of blocks along each axis of a cluster.
With `grid=(4, 2), cluster=(2, 1)`, each row contains two independent pairs of blocks.
Divide each block coordinate by the corresponding cluster dimension, rounding down,
to find its cluster. Cluster launches require launch scope, complete blocks and exact
divisibility along every axis. A cubin's `EIATTR_CTA_PER_CLUSTER` (0x3d) supplies the
required dimensions. An explicit shape must agree. To request singleton clusters
without that metadata, pass `cluster=1`. With neither source, executing a cluster
barrier reports missing context.

An explicit or required cluster sets the compiler's cluster-path selector to 1 in
constant bank 0 (0x140 on SM90, 0x36c on the SM100+ layout). These offsets follow
the comparison and branches emitted by ptxas 13.0.88. The SM101 layout is inferred.
The emulator does not model cluster residency limits, distributed shared memory
or a cluster cache. Global memory remains launch-wide and shared storage stays
private to its block.

All engines use the scheduler's cluster state. Each cluster tracks its live population,
arrivals still needed and current generation. A lane remembers the generation it
entered until its wait succeeds. The last contribution advances the generation and
resets the count to the live population. An exiting lane reduces the current count
only if it has yet to arrive in that generation. Both instructions use a warp
rendezvous distinct from WARPSYNC. A pending wait suspends its lane while other
warps and clusters continue. See [the barrier semantics](semantics.md) for limits.

## Cooperative execution

Instructions that interact with other lanes or with the environment execute *ordered bodies*:
the lifted semantics as a sequence of statements in which captures, arrivals, waits and releases
are explicit operations on the shared coordinator, in native, Python and Ghidra execution alike.
The scheduler performs no instruction-specific actions: it does not scan register values,
predicates or matrix operands, and it has no WARPSYNC or convergence classification of its own.
Memory, cache, special-register, fence, global-atomic, control-flow, query, asynchronous-copy
issue/commit/waits, MUFU, SHFL, VOTE/VOTEU, MATCH, REDUX, LDSM, HMMA, BAR, WARPSYNC,
cluster barriers and convergence instructions all execute direct ordered bodies, alongside the numerical instructions.
Isolated instruction evaluation requires explicit context (below).

### Suspension and resumption

The shared callback scheduler retains suspended Python frames, lets peers progress, and advances
counts and completed-instruction traces only on completion. Ready frames are polled before fresh
instructions. A poll that makes no progress lets another PC in the warp run, so a fresh lane's
loop cannot starve a ready frame. Capture identities use lane numbers within each block, including
blocks whose sizes are not multiples of 32.

The native kernel generator uses ordinary functions for instructions that cannot suspend and a
separate resumable function table. Ordinary functions using runtime-owned state share the
per-block runtime; they do not allocate execution frames, and kernels with no suspending
instruction omit native execution frames. Resumable native functions save their position at
suspending operations and execute the intervening statements directly. The small instruction
dispatcher is inlined into the scheduler (about 4% faster VOTE/REDUX and 2–3% faster WARPSYNC).
Native standalone fragments use the same ordered function with an explicit warp-context provider.

Ghidra's executor advances the p-code cursor before calling a user operation.
`ghidra_bridge.ordered.Execution` retains that frame and the pending operation's
output varnode. On completion it writes the result and calls `finishInstruction()`, preserving
unique-space temporaries and the selected control path. Reissuing `stepInstruction()` would
restart instruction execution, so it is not used for a suspended frame. The execution wrapper
exposes the frame's next p-code index to the shared runtime so captures at different statement
positions use distinct keys. Fresh instructions begin with `stepPcodeOp()` before
`finishInstruction()`: `stepInstruction()` exposes its new frame only after execution returns or
suspends, so without the explicit begin a lane completing one capture immediately could enter a
second capture without a visible cursor and join a different group from resumed peers.

Multiple results use one runtime-owned record handle, typed result projections and explicit
record release. Atomic boundaries are separate user operations; ordinary p-code loads and stores
remain between them. An isolated thirteen-form test language, including explicit barrier-ticket
release, occupies 10,647 decompressed bytes in exact mode and 10,382 in readable mode. Its atomic
read/update/write uses five operations: two boundary calls and ordinary load, add and store; the
decompiler retains the memory update between the boundary calls. Its numerical form passes
captured operands to the existing numerical-definition scratch registers and uses 69 p-code
operations in exact mode and 63 in readable mode; a second output using that captured result
adds two operations in either mode without repeating the calculation. This small language does
not establish the sizes of the SASS languages.

### Captures, handles and the arena

Collectives capture their source values or predicates in their bodies and release each
participant's snapshot after use; SHFL binds its target and validity calculations once. LDSM and
HMMA use typed retained word groups of one, two or four source words per lane; each lane supplies
its own captured value, and indexed snapshot reads validate the participant and word index.
Standalone contexts are copied when captured, so modifying a context later does not change an
existing snapshot. REDUX calculates reductions from the captured values (two cached-reduction
layouts were tried; neither gained consistently).

Native operation arguments use spans over fixed-size arrays, and common result tuples use two
inline slots with dynamic storage for larger tuples. Completed captures retain their pending
handle instead of allocating another. Typed bindings for scalar, 64-bit and predicate captures,
snapshot words and calculations, direct release, deferred waits and convergence enter/wait bypass
the generic operation dispatcher while using the same capture/poll implementation and runtime
primitives. Default bindings still forward to a caller's operation handler; native resumption
validates result arity, width and opaque type, and direct release checks the opaque type and
rejects released handles. A malformed reply or fault preserves the preceding writes and issues
the operation once.

The cooperative native runtime and its handle arena are shared per block, so captures and waits
belonging to different lanes occupy records concurrently. The arena keeps 64 inline records and
uses a map for occupied-slot collisions; tests retain 257 snapshots simultaneously and reject
released handles after later generations. An eight-slot arena increases map use and slowed the
BAR/async/collective/matrix fixtures by 1.5–7.3%. The arena owns interned type names and shares
that storage when copied, so retained objects outlive caller strings and the original arena; it
scans its small list of owned names (a tree-based pool slowed VOTE and MATCH by 2.6–2.8%).

### Warp context and operand groups

Warp context holds the scalar `values` and `predicates` columns and `operand_groups`: named groups
of 32 rows, each row holding that operand's register words. Every participating lane is captured
before any lane writes. LDSM uses address groups, including uniform operands; direct HMMA uses
Ra/Rb/Rc fragment groups. Indexed HMMA operands are unresolved. The large snapshot storage is
referenced by the context rather than copied at every instruction. The native and Python callback
ABIs carry the same groups. A standalone instruction must supply its explicit warp context.

### Dynamic register allocation

Use block or launch scope for kernels that change their register limits.
`cubin.kernel_image` matches the entry symbol against the global `EIATTR_REGCOUNT`
records. `launch.kernel_request` passes this count as `kernel.register_count`.
Hand-built requests must supply it when the kernel uses allocation state.
Standalone evaluation needs an explicit runtime for the allocation operations.

Each block starts with that logical limit for every warp and four empty pools.
Warp indices start at zero in each block. Warp `w` uses pool `w % 4`.
A limit of `n` reserves `ceil(n / 8)` units, so decreasing from 64 to 41
returns two units. A peer at 64 can now grow to 80. A request for 81 fails
and leaves both the limit and the pool unchanged. Exit releases no units.

The shared coordinator applies the first executing lane's request once per warp
turn and returns the same result to its peers. A failed allocation completes
immediately, so a branch can retry while other warps release capacity.
Register storage and contents survive changes to the limit. The emulator models
neither physical placement nor access restrictions, occupancy, spills or timing.

### Barriers

BAR.SYNC generations are block-local and keyed by ID. Immediate/register IDs and
immediate/register counts are supported when they are separate operands; explicit counts must
be multiples of 32 within the launched block. Omitted counts include all non-exited threads.
The form encoding ID and count in one shared register is unresolved.
DEFER_BLOCKING records arrival and permits coupled instructions to proceed; subsequent
decoupled instructions wait for that generation. The SM89 timing probe establishes this
boundary for LDS, MUFU, S2R and BRA, against a passing CS2R/MOV control. Other decoupled classes
use the same machine-description classification, an inference beyond those tested forms.

The scheduler models ordinary BAR.SYNC results, counted generation completion between warp
turns, and nonblocking BAR.ARV. Barrier arrivals retain their predicate values independently of
later register writes. Blocking and deferred participants receive completed results; earlier ARV
participants retain their prior result, and the completing warp receives the new result.
Cooperative kernels start with result zero.

B2R.RESULT reads that result and sets Pu when it is nonzero. B2R.WARP reads its
low eleven bits. B2R.BAR reads a selected packed barrier state: operation tag,
explicit expected warp count (zero for implicit counts), accumulated predicates
(false for AND, true otherwise), and arrived warp count. Completed states clear.
Python, native and Ghidra callbacks receive the same sixteen state words,
snapshotted only for instructions that read BAR state.
Standalone instructions require explicit `barrier_result` or sixteen
`barrier_states`; missing context fails explicitly. Packed-register BAR producers
and overlapping arrival generations are unresolved.

### WARPSYNC

Normal WARPSYNC uses the shared coordinator from its ordered body. Arrival returns a typed
retained generation; a separate wait may suspend, and release removes only the original handle.
Waiting records retain the same generation directly, so releasing a ticket cannot cancel an
issued wait. Per-warp live and arrived masks avoid repeated member scans in each completion
check. Completed generations remain ready when later generations reuse the same members.
Unsupported exclusive execution faults in its enabled ordered arm; false Pg or Pp skips it.

### Convergence barriers

BSSY snapshots enabled participants in a warp-local convergence ID. BSYNC holds arrivals until
the remaining live participants arrive; exited lanes are removed. IDs can nest and be reused
after completion. Two groups can use the same ID concurrently when their lane masks share no
bits; each BSYNC finds its group by lane membership. Overlapping re-entry faults.
BREAK removes the executing lane. Mode-0 BMOV writes to B0–B15 accept immediates and general
registers. A register write selects the value from the lowest-numbered enabled lane, then
commits one mask for the warp. BMOV also supports reads to a register and clearing transfers
between barriers. A clearing read returns the same pre-clear mask to every executing lane
and clears the entire barrier. BSYNC resumes at its next instruction, even when
BSSY's target is farther away. Convergence waits retain generations directly rather than
allocating callable pending wrappers.

### Asynchronous copies

Each lane owns an async-copy queue in the common C++ scheduler. LDGSTS snapshots
the source value when issued; LDGDEPBAR commits the open group to its encoded
write scoreboard, including an empty group. LDGDEPBAR passes its decoded dependency slot as an
argument to the commit operation; a native test supplies an invalid slot in the warp context
while exercising all six valid IR arguments, and checks that arguments 6 and 7 fault.

DEPBAR.LE completes all but the requested number of most recent groups on that scoreboard.
Scoreboard masks and encoded instruction waits complete the named groups. DEPBAR's ordered body
executes distinct group-count and slot-mask waits; the group-count wait validates the slot before
changing copy queues, and both write completed copies at their statement positions. Native tests
cover two queued groups, another occupied slot, counts 0/1/2/63, all encoded slot values and four
masks; invalid slots preserve an earlier register write and leave queued copies intact.
Completion writes shared memory before the waiting instruction executes. Ordinary stores remain
immediate; BAR alone does not complete an async copy. Python and Ghidra callback lanes use the
same queue through the scheduler ABI.

This is a deterministic completion policy under SC. It does not model ordinary
instruction latency or claim a complete hardware scoreboard simulation.

### Cache control

Ordinary CCTL.D.PF1/PF2 address forms record cache requests; SM80 and newer also support
PML2/DML2. The shared scheduler owns the request state, with one global state in launch scope;
Python and Ghidra callbacks use that same state. Requests complete immediately under SC and
preserve memory. The model does not simulate physical cache contents, residency, eviction timing
or performance. DML2 requires 128-byte alignment. The hardware-established CCTL.D.IVALL form
records a whole-cache invalidation and advances an internal generation for each enabled request;
its input predication gates both transitions. Descriptor operands, predicate results, other cache
selectors, other whole-cache operations and RML2 discard are unresolved. Standalone evaluation
records an explicit event; native callers can provide a cache state to inspect requests.

### Grid dependencies

PREEXIT signals that the current block permits an early start for designated
dependent grids. The ordered `grid_trigger` operation falls through in every
engine. In isolated execution it has no scheduling effect. Python records
each enabled instruction as a `grid_trigger` event. A trigger neither changes
`grid_dependencies_complete` nor drains pending copies. The producer keeps
running until its normal termination. Concurrent scheduling is tracked in
[#195](https://github.com/edmcman/nvdisasm-re/issues/195).

ACQBULK is the SASS instruction for PTX `griddepcontrol.wait`. It orders a
kernel's execution after its prerequisite grids and their memory operations.
A grid is one launch instance: prerequisite and dependent launches may run
different kernel functions or the same kernel function.
The lifted IR preserves this as the explicit `grid_wait` effect; it does not
reuse asynchronous copy groups or the instruction's dependency-slot waits.

A request executes one launch, so its external prerequisites are assumed
complete by default. The optional runtime context field
`grid_dependencies_complete` expresses this assumption explicitly. Setting it
to `false` makes an enabled ACQBULK fail in the reference, native and Ghidra
engines with `prerequisite grids are incomplete; concurrent grid execution is
unsupported`. A disabled instruction does not acquire or fail. Callers must
finish prerequisite grids and supply their resulting memory before executing
a dependent launch; the built-in scheduler does not run several dependent
grids concurrently. Standalone Python evaluation also records a `grid_wait`
event, and an explicit `sass_grid_wait` runtime handler may provide acquisition.

## The native machine

- `include/sass/machine.hpp`: a thread's register file (R, UR, SR, P, UP and the PC), sparse
  256-byte pages per space (`ram`, `shared`, `localmem`, `cbank`) over a read-only launch image,
  copied on a thread's first write; the lane's warp context and the launch environment
  (synchronization handlers, BMOV values, QSPC ranges). Unmapped memory reads 0, as in Ghidra.
- `cxx.instruction` lowers one `Semantics` to `SASS_HD static void f(sass::Ctx &)` in `evaluate.apply`'s
  order: guard, effects, every write, store and branch evaluated against the pre-state, then the
  writes, the stores and the PC. Widths up to 64 bits live in `uint64_t`, up to 128 in
  `unsigned __int128`, every bit above the width zero. Pure nodes are computed once and eagerly;
  an `ite` whose arms reach a primitive keeps its laziness (SHFL never reads an invalid lane). Memory
  controls are checked when the code is generated (`runtime.memory_controls`), since they are
  encoding constants. A form the lowering lacks becomes that instruction's fault (`not compiled`).
- `codegen.kernel` makes one translation unit per kernel: a function per instruction word, a
  dispatch table, EXIT flags and the decoder's message for undecodable words. `build.library`
  compiles it into `CACHE/emulate` keyed by the source, the runtime headers, the compiler and the
  flags (`-O2 -ffp-contract=off -fno-fast-math -frounding-math`, plus `-msse2 -mfpmath=sse` on x86-64).
  Required flags follow `SASS_CXXFLAGS` so custom options cannot silently override strict
  arithmetic. `SASS_CXXFLAGS=-DSASS_FP_SOFT` selects the reference backend; its libraries
  have different cache keys from the default host libraries.

### Generated operator calls

`codegen.fragments`, `codegen.semantic_fragments` and `codegen.kernel` call the pure
defined-operator functions in `sass::def` by default. Each translation unit emits only
the requested forms, once per signature, before the instruction functions. Operand
widths determine the registered form and its `Bits<W>` arguments; operand-count
variants use overloads. Nested definitions inside these functions are expanded
inline. Instruction operands still read the pre-state, and primitive arguments in an
`ite` remain lazy. Guards still precede effects and value evaluation.

Each instruction's functions are validated before its uses join the translation
unit. An unsupported expansion produces that instruction's `not compiled` fault;
its partial uses cannot leave invalid functions in the library. Functions must be
pure, have bound parameters and resolved selectors, and fit in 128-bit values.
Pass the trailing `definition_calls=False` option to any of the three generators
to expand definitions inline for comparison or troubleshooting. `machine.Fragments`
and `kernel.Kernel` expose the same option. Direct `cxx.instruction` and `cxx.Lower`
expand inline unless given a definition-use collector.

### Native instrumentation and fusion

`kernel.Kernel` and `codegen.kernel` enable fusion by default when no instrumentation
is supplied. Pass `fusion=False` to disable it or `fusion=True` to opt in with
instrumentation. Fusion combines up to sixteen consecutive
register instructions for one warp in launch scope. Memory accesses, control
transfers and synchronization end a sequence. Tracing and short instruction
budgets retain single stepping. With fusion enabled, hooks can observe several
instructions for one lane before the next lane starts. Leave fusion disabled
when hooks depend on the order of events across lanes.

Instrumentation is supplied at compilation time:

```python
from sass.emulate import kernel
from sass.semantics import ordered

class CountStores:
    preamble = '#include "store_counter.hpp"\n'
    headers = (header_path,)

    def declarations(self, types, suspends):
        return []

    def before(self, statement, position, lower, target, value):
        if isinstance(statement, ordered.WriteMemory):
            lower.emit('count_store();')

engine = kernel.Kernel(arch, code, base, instrumentation=CountStores())
```

`preamble` supplies C++ declarations or includes. `headers` explicitly lists all
external headers, including transitive dependencies: their parent directories enter
the include path and their paths and contents enter the compilation-cache key.
`declarations(types, suspends)` emits function-local C++; `before(...)` emits C++ at an
ordered statement's execution position. `lower` is the C++ expression emitter;
`target` names an ordered result and `value` lowers an operand. These Python methods
run during code generation, and their emitted C++ runs during execution. Resumable
operations can execute a hook again when polled.

For direct source generation, pass the same object to
`codegen.kernel(..., instrumentation=hooks)` and its headers to
`build.library(source, stem, headers=hooks.headers)` when compiling that source.

## Primitives and floating point

The runtime primitives (`sass.semantics.primitive`) are what the IR cannot express: other lanes'
values, the environment's state, hardware approximations. Their signatures, context, state changes
and ordering are listed in the [runtime reference](runtime-primitives.md).
`include/sass/primitives.hpp` is their
only implementation, warp-wide (32 lanes' inputs and a `need` mask of the lanes whose results are
used). The native kernels call it inline; `sass.semantics.runtime` (Python, so the reference engine
and Ghidra's userops) parses its context and calls the same code through `sass.emulate.native`. MUFU
SIN/COS is `mufu.hpp` (the recovered SM89 model); `tests/refs/mufu.py` stays the independent
reference.

`include/sass/softfloat.hpp` is the IR's floating point (`softfloat.py`: IEEE 16/32/64, round once in
RN/RZ/RP/RM, FMUL's power-of-two scale, canonical quiet NaN that the IR's `nanresult` replaces by the
GPU's). Add and FMA keep exact terms in 128 bits, with a jamming right shift: inputs carry at most 106
significant bits and are normalized to bit 125, so a shift that loses bits cancels at most one
leading bit, far above the jammed bit. Its namespace is `sass::softfloat`; comparisons order
encodings directly, with NaNs unordered and both zeros equal, so the reference also compiles
on CUDA devices.

### Floating-point backends

`include/sass/fp.hpp` selects `sass::fp_cuda` in a CUDA device pass (`__CUDA_ARCH__`),
`sass::softfloat` when `SASS_FP_SOFT` is defined, and `sass::fp_host` otherwise. The
`sass::fp` alias preserves generated calls and their templates: add, multiply with a signed
power-of-two scale, FMA, convert, comparisons and NaN classification at widths 16, 32 and 64.
Arguments and results are integer IEEE encodings. Arithmetic NaNs are positive canonical
quiet NaNs; conversion NaNs keep the source sign and use the destination's canonical payload.
`fp_common.hpp` owns `Rnd` (RN=0, RZ=1, RP=2, RM=3) and `SASS_HD`.

The native emulator defaults to `fp_host`. Use `SASS_CXXFLAGS=-DSASS_FP_SOFT` for
the explicit reference option. The C ABI hook `sass_fp` and Python `native.fp`
are bound to softfloat independently of that selection. The ABI-identical
`sass_fp_host` and `native.fp_host` explicitly expose the host implementation.

#### Host backend

The host backend requires float and double evaluation without excess precision
(`FLT_EVAL_METHOD` 0: SSE2 on x86-64, always on ARM64), IEEE subnormal handling, dynamic rounding support
(`-frounding-math`), no fast math and no contraction. Every native arithmetic operation
establishes the requested rounding mode, including RN, and restores the caller's mode.
The scope reads the current mode and calls `fesetround` only when it differs from the
requested mode; restoration likewise happens only after a change. It does not cache
process or thread settings, so external changes and nested scopes remain visible.

FP32/FP64 use native add/multiply and `std::fma`. Scaled multiplication first tries to
adjust either normal operand's exponent exactly, retaining a normal result, then performs
one native multiplication in the requested mode. This preserves single rounding even when
the unscaled product would underflow or overflow. If neither operand can be rescaled this
way, `fp_multiply.hpp` normalizes both significands exactly, including subnormals, and
redistributes their combined exponent plus the scale between two normal operands.
One native multiplication then rounds the final scaled value, including subnormal results.
Writing the normalized operands as `sa*2^ea`, `sb*2^eb`, their significand product lies
in [1,4). For combined exponent `e`, the only nontrivial rounding range is
`minimum-M-2 <= e <= bias`. Assigning exponents `max(e, minimum)` and
`e-max(e, minimum)` keeps both operands normal in that range. More extreme shifts have
known overflow/underflow results according to mode and sign. Exponent arithmetic uses
64 bits for every signed-int scale. CUDA needs no exact 106-bit product or double intermediate.
On the host, prepared operands whose combined exponent is below the normal minimum instead
use a specialized integer product rounded on the subnormal grid, which avoids the measured
SSE tiny-result penalty. FP32 needs a 64-bit product, FP64 a 128-bit container for its at-most
106-bit product; guard/sticky rounding also handles a carry into the first normal binade.
The prepared exponents bound the shifts. Hot host multiplication, preparation and rounding
scope construction are explicitly inlined to avoid calls and returning structs through memory.

FP16 host add/multiply use exact double intermediates and specialized integer narrowing
in `fp_convert.hpp`, without changing the caller's rounding mode. Half widening constructs
the exact double encoding; narrowing needs only 64-bit integers and also handles scaled
half products directly, including extreme scales.
FP16 FMA widens exactly, forms an exact double product, then uses RN TwoSum to recover
the exact sum's residual. If it is nonzero, the residual's sign determines whether the
RN sum overshot in magnitude; that case moves one double step toward zero. Setting
the low significand bit produces a round-to-odd intermediate, which the specialized
converter rounds once to FP16 in the requested mode. This retains tiny products beside large
addends without double rounding. The intermediate calculation establishes RN regardless
of the caller's mode, with contraction disabled. Exact-zero signs and exceptional
values are handled separately. FP32↔FP64 conversions use native widening or directed
narrowing. Same-width conversions preserve the encoding except for signed canonical NaNs.
The host and CUDA backends neither include nor call softfloat; it remains an
explicit emulator option and the independent reference for tests.

#### CUDA backend

The CUDA backend uses explicit rounding intrinsics (RP maps to `_ru`, RM to `_rd`),
directed double-to-float conversion and the same scaled multiplication strategy.
FP16 RN uses `__hadd_rn`, `__hmul_rn` and `__hfma`. Directed half arithmetic uses FP32
rounding intrinsics followed by the same directed half conversion; composing roundings
in the same direction gives the final directed result. Finite half products are exact
in FP32, and finite half FMA values stay inside its normal range. Scaled half products
use the shared specialized integer converter.
CUDA conversions use `__half2float`, `__float2half_*` and `__double2half` (RN).
Directed double-to-half conversions compose directed double-to-float and float-to-half
conversions. NaNs are normalized explicitly.
The development dependencies include matching CUDA CCCL headers for `cuda_fp16.h`;
an old system `nv/target` is insufficient. Compile with C++20,
`-ftz=false` and `--fmad=false`; exclude `--use_fast_math`. `SASS_HD` annotates bit
helpers, floating-point functions and generated instruction functions, including
empty and fallback functions. These annotations prepare generated code for reuse;
the host machine, scheduler and primitive infrastructure still need a separate CUDA port.

#### Floating-point environment check

After each runtime library load, `build.library` checks the host's floating-point control
register and raises a clear Python error if it flushes subnormals or replaces NaN operands:
MXCSR bits `0x8040` (FTZ/DAZ) on x86-64, FPCR bits `0x3080003` (FZ, FZ16, DN and FEAT_AFP's
AH/FIZ) on ARM64. It does not change process settings. A consumer must arrange the IEEE
environment before loading the runtime and keep it while executing. The external sass2cu shim
must perform the same check at startup; its source is absent here, so this repository cannot
install that guard in the shim. F16C optimization, broader A.6 campaigns and the complete
emulator CUDA port are separate work.

#### Backend microbenchmarks

Focused normal-input benchmarks (2026-10-27) measured host FP16 add/multiply/FMA at
about 7–19 ns per operation, roughly 1.5–2.5 times faster than CPU softfloat in RN/RM.
Ordinary scaled FP64 measured about 2.3 ns in RN and 11 ns in RM. With two subnormal
inputs and normal scaled outputs, the host path measured about 6 ns in RN and 11 ns in RM.
For subnormal scaled outputs, the integer path measured about 7–11 ns, versus 31–37 ns
for native multiplication and 14–18 ns for softfloat in the paired measurements.
On the SM89 RTX 4070 Laptop GPU, FP16 CUDA kernels were about 9–22 times faster than
device softfloat. CPU times divide a single core's loop time by its operation count;
CUDA event times cover 65,536 threads executing 256 operations each and measure aggregate
throughput. The loops include checksum and operand maintenance; these are backend
microbenchmarks, exclude GPU transfers, and do not predict whole-emulator performance.
Reproduce them with `nice uv run python research/fp_backends_host.py` and, outside the
sandbox, `nice env PYTHONPATH=. uv run python research/fp_backends_cuda.py`. The CUDA
script also prints aggregate Gop/s and saves its source, cubin and JSON results under
`CACHE/fp-benchmark` (or `--output DIRECTORY`). Both scripts compare result checksums
against the reference and include scaled FP64 with two subnormal operands producing normal
or subnormal outputs. These focused measurements do not establish the fastest implementation
for every operand distribution, compiler or CPU.

### Native backend and generated-call benchmark

[`research/native_backend_benchmark.py`](../research/native_backend_benchmark.py)
compares all four host/softfloat and generated-call/inline combinations. Each workload
uses the same deterministic input image, 8,192 threads and 16 repetitions of its SASS
body, on SM89 exact semantics with one worker. Arithmetic covers packed FP16 and
FP32/FP64 add, multiply and FMA (including directed modes); conversion covers
FP16/32/64 and integer conversions. Integer work uses PRMT/IMAD/IADD3; cooperative
work uses SHFL, WARPSYNC and BAR.SYNC. The first warp is checked against the Python
reference using only its 1 KiB input buffer, and every full response is compared across
all four configurations before reporting comparisons.

Generation medians use three samples after warming MD/lifting discovery. Each cold
compilation sample uses a fresh temporary cache, and includes source hashing, compilation,
loading and floating-point control validation. Warm execution takes 15 samples (five per compiled library),
after an untimed warmup, including `Kernel.run`'s Python launch, memory setup and output
handling. The 2026-10-27 measurement used Clang 18.1.8 with the strict flags above on an Intel
i9-13900HX, pinned to logical CPU 8, a performance core; configurations rotate between
repetitions. No other test jobs ran during measurement.

Warm execution medians, milliseconds:

| Workload | Softfloat inline | Host inline | Softfloat calls | Host calls |
|---|---:|---:|---:|---:|
| FP16 | 25.50 | 16.54 | 25.37 | 16.71 |
| FP32 | 14.36 | 7.93 | 14.16 | 8.06 |
| FP64 | 14.70 | 8.68 | 14.72 | 8.46 |
| Conversions | 11.39 | 11.41 | 10.95 | 10.78 |
| Integer | 5.60 | 5.45 | 5.46 | 5.46 |
| Cooperative | 20.70 | 20.54 | 20.49 | 20.76 |

Generation / cold compilation medians, milliseconds:

| Workload | Softfloat inline | Host inline | Softfloat calls | Host calls |
|---|---:|---:|---:|---:|
| FP16 | 18.10 / 758.9 | 18.25 / 936.3 | 18.70 / 756.0 | 18.50 / 959.0 |
| FP32 | 14.67 / 745.9 | 14.70 / 776.1 | 13.62 / 730.9 | 13.63 / 775.4 |
| FP64 | 18.38 / 772.4 | 18.64 / 812.2 | 15.16 / 754.8 | 15.46 / 762.6 |
| Conversions | 105.03 / 1024.5 | 106.03 / 1076.7 | 68.12 / 869.9 | 63.97 / 904.5 |
| Integer | 20.44 / 681.0 | 20.22 / 720.1 | 19.81 / 695.9 | 19.24 / 737.4 |
| Cooperative | 17.93 / 784.8 | 17.74 / 825.9 | 17.51 / 784.6 | 17.55 / 838.2 |

Holding generated calls fixed, the host backend improves arithmetic execution by
1.52× (FP16), 1.76× (FP32) and 1.74× (FP64). It adds cold compilation cost, most
visibly FP16 (959 versus 756 ms), because the selected backend compiles different
arithmetic implementations; this first-use cost is accepted for faster repeated execution.
Conversion, integer and cooperative workloads establish no substantial backend gain.

Holding the host backend fixed, generated calls reduce conversion generation by
40% and compilation by 16%, with a 5.5% warm improvement. The conversion translation
unit shrinks from 397,104 to 77,745 bytes by sharing expansions. FP64 generation and
compilation also improve. Most other warm differences are within approximately 2%,
with overlapping sample ranges; there is no general runtime speedup claim for calls.
Small compilation costs remain for FP16/integer/cooperative kernels (about 1–3%),
accepted for the shared function interface and reduced duplication; inline lowering
remains available for consumers measuring a different workload.

Pinning matters: an unpinned run showed apparent warm regressions, including integer differences
where the FP backend should have little effect, with sample ranges up to 2–3×.
The pinned [complete samples](../research/native-backends-2026-10-27.json) and the
[unpinned diagnostic run](../research/native-backends-2026-10-27-unpinned.json)
retain all configurations, flags and output hashes. Reproduce the pinned run on this
machine with:

```sh
nice taskset -c 8 uv run python research/native_backend_benchmark.py \
    --out /tmp/native-backends.json
```

Choose a suitable performance core on other machines. These results describe these
workloads, this compiler and one CPU; they do not predict every kernel's performance.

## Models

- `scope="thread"`: isolated thread execution, parallel native worker chunks.
- `scope="block"`: interacting warps within isolated blocks, parallel native worker chunks.
- `scope="launch"` (default): interacting blocks sharing global storage under the SC contract above.
- Scoped CUDA weak memory is planned (`docs/open.md`).

## Equivalence testing

`sass.emulate.equivalence.differences(a, b, launches)` runs two kernel images
(`cubin.kernel_image`) on the same launches (`equivalence.Launch`: parameter values, memory regions,
output layout, grid, context), each through its own `launch.kernel_request` (so each architecture
gets its bank-0 layout), and yields a `Difference` per thread whose outputs differ (`same` may relax
the comparison), or per launch where only one side failed or they failed differently. `equivalent`
is whether there is none. `test_equivalence` checks a kernel against itself and against itself with
its instruction under test replaced by a NOP.
`equivalence.Launch` accepts the same optional `grid` and multidimensional `block`;
`threads` may be omitted when `grid` is supplied.

## Verification

`test_emulate_fp` (C++ against `bitvec.OPS` on special-value products, random encodings,
cancellations and ties), `test_emulate_primitives` (against `refs/primitive.py`), `test_emulate_ops`
(random unsimplified IR trees over every operator, widths 1-128, against `evaluate`),
`test_emulate_cases` (the shared case stream as compiled fragments, against the references; every
SM89 class passes, 2 minutes) and `test_kernels_native` (every SM89/SM90 fixture and the `c.kernel`
cases). These are opt-in (`-m native`), like the Ghidra and GPU tests: the default run keeps
`test_mufu` and `test_lifted_semantics`, which reach the C++ primitives through the Python runtime. Mutating the RN tie rule or an unsigned comparison fails these tests.

The ordered-body executors are exercised by `test_ordered`, `test_ordered_native`,
`test_ordered_schedule`, `test_ordered_ghidra`, `test_ordered_formal` and `test_ordered_kernel`.
Two-thread capture tests collect original operands before destination writes and retain the
snapshots through suspension; Python and Ghidra exercise round-robin, reverse and seeded orders,
and native tests both lane orders. Fault tests retain earlier writes and release atomic ownership.
A Ghidra regression interleaves two pending captures at p-code indices 3 and 7 and verifies their
separate lane values and handle release. Kernel tests retain snapshots through a later barrier and
check that an earlier register increment runs once under all three schedules. Aliased SHFL, VOTE
and 64-bit MATCH loops, and repeated REDUX, check reuse of one instruction site across two warps
under all three schedules; cooperative matrix fixtures exercise the Ghidra begin-frame path in both
modes under all three schedules. A cross-engine check compares complete responses on SM89/SM90 ×
exact/readable × round-robin/reverse/seeded for VOTE/MATCH/REDUX, SHFL and three aliased F16/TF32
matrix fixtures (84 cases, all agreeing, with fixture outputs also checked against their
independent references). These establish software agreement, not hardware observations.

## Performance

### Whole-kernel throughput

Measured 2026-10-23 on 32 cores with the `ffma` fixture kernel (19 steps per thread), before
fusion and the ordered-body scheduler:

| Engine | SASS steps per second |
|---|---|
| reference (Python) | 3,000-6,000 |
| native, one core | 47 million |
| native, all cores (262,144 threads) | 83 million |

Small launches are dominated by per-request costs (the image, output assembly in Python). The
next gains are structure-of-arrays registers with SIMD over inputs, flat per-thread memory instead of
hashed pages, and fewer Python-side copies.

### Cost of ordered cooperative execution

Cooperative instructions cost more under ordered bodies than under the earlier scheduler, which
performed their captures, arrivals and releases outside instruction bodies. Explicit per-lane
requests, retained ticket/snapshot ownership, result validation and extra resume calls replace
that work. The final comparison used the pre-ordered ("original") source and the ordered
production source on the same fifteen cooperative fixtures: thirteen alternating batches of 200
calls per fixture, one pinned CPU (logical CPU 8 of the i9-13900HX), thread CPU time, and complete
responses agreeing. Candidate/original ratios:

| Workload | Ratio |
|---|---:|
| BAR POPC | 1.2707 |
| Async copy | 1.0806 |
| VOTE / MATCH / REDUX | 1.1869 / 1.2883 / 1.2499 |
| Three matrix fixtures (F16 16816, F16 1688, TF32 1688) | 1.1560 / 1.1450 / 1.1793 |
| Nested / exited / predicated / combined convergence | 1.6250 / 1.2740 / 1.2720 / 1.6328 |
| Three WARPSYNC operand forms (immediate, register, uniform) | 1.1813 / 1.1807 / 1.1848 |

These costs are open; no timing baseline was changed for them. The scheduler improvements in the
next section came later and reduce native times by a further 7–9%. Resuming suspended frames adds
lane executions (original/ordered: 1,152/1,215 for BAR POPC, 1,600/1,786 for VOTE, 1,552/1,922
for nested convergence, 2,192/2,562 for combined synchronization, 784/815 for WARPSYNC), but these
counts alone do not account for the regression. The convergence inputs poll no unready operations
(nested/combined poll 370 times each, 154 of them convergence; exited/predicated 122 times, 30 of
them convergence), so avoiding unready scheduler turns would not help them. `py-spy` profiles of
the combined convergence input put the generic operation dispatcher in 20.8% of samples, with
ticket and pending-generation allocation also visible, which motivated the typed bindings above;
on the BAR fixture, allocation and scheduler turns dominate.

The path for bodies that cannot suspend stays ordinary code:
`nice uv run python -m tests.harness.ordered_perf` compares the pre-ordered native lowering with an
ordinary ordered function on the same two aliased assignments (median ratio 0.9820 over nine
alternating 100-million-iteration samples, Clang 18, checksums agreeing). Direct numerical bodies
for IADD3, IMAD, FADD and FFMA measured 0.98–1.004 against the earlier generated functions, and
selective pure LOP3 definitions 0.981–1.001 on four LUTs (`0x96`, `0xe8`, `0x17`, `0xca`; Clang
18.1.8 inlines them). Coordinator initialization and the exit-notification pointer measured
0.993–1.008 against a control without them. For the Python reference, caching the state-access
property by definition and argument types keeps validation from re-expanding the same numerical
definition for every operand: on 109,434 SM89 cases in both modes, instruction work fell from
491.57 to 230.70 CPU seconds (413.16 before ordered bodies).

Optimizations measured on the same fixtures and not kept, each because it slowed other fixtures
or gained nothing consistently:

- specializing generated functions to the concrete native runtime (collectives 1–2% slower);
- caching the block runtime pointer (several fixtures 1–3% slower);
- an eight-slot inline arena (1.5–7.3% slower; see the arena above);
- a tree-based type-name pool (VOTE and MATCH 2.6–2.8% slower);
- a four-value inline frame buffer (MATCH 2–3% faster, nested convergence about 1% slower: of 119
  suspending bodies across the fifteen fixtures, only eighteen retain any value, so the reserve
  enlarges the common empty frame) and a one-value buffer (mixed);
- pooling boxed objects with an arena-owned allocator (BAR 1.7% and nested convergence 4.4% slower);
- typed block-barrier arrival/wait/defer bindings with direct pending-generation retention (BAR 5.1%
  faster, MATCH 1.7–2.4% and nested convergence 1.8–2.4% slower, also with the prior virtual-method
  order), and a pending-generation-only variant (still slower MATCH and nested convergence);
- cached scalar-reduction layouts for snapshots (REDUX about 3% faster, TF32 about 1% slower).

Raw samples, sources and profiles for these comparisons are untracked under
`.cache/ordered-gate/`.

### Scheduler turns

The C++ scheduler uses a stack array for up to 32 active lanes, a mask and first-lane pointer
instead of a second lane vector, and an existence check instead of constructing a vector of live
block lanes; this removed 1,039 vector-growth allocations per nested-convergence call, 1,349 per
combined call and 186 per ordinary integer call. The per-round ordering vectors remain (71, 91 and
13 allocations respectively).

The inputs below are the fifteen cooperative fixtures, the aliased SHFL kernel and a
non-suspending integer kernel that stores its results, in SM89 exact mode; all seventeen complete
responses agree across native, reference and Ghidra execution. Each worker has its own runtime
cache. Runs are sequential under `nice`, pinned to CPU 8, with thirteen alternating
baseline/candidate batches of 1–1,000 calls (targeting 80 ms) after an untimed warmup; a second
run reverses process startup and batch order. Ratios are candidate/baseline process CPU time,
first/reversed order; process CPU includes JVM threads and setup subprocesses. Absolute native
values are the first run's warm wall-time medians. Ghidra requests call the session handler
directly, bypassing result caching. An unchanged-source native control spans ratios 0.990–1.020;
the candidate's native median ratios are 0.933 and 0.915.

| Input | Native before / after (µs) | Native ratio | Python ratio | Ghidra ratio (one JVM) |
|---|---:|---:|---:|---:|
| bar_result_POPC_P0 | 105.3 / 98.2 | 0.933 / 0.900 | 0.985 / 0.984 | 0.940 / 0.803 |
| async_128_False_True_False_False | 174.0 / 160.4 | 0.922 / 0.893 | 0.989 / 0.983 | 1.018 / 1.004 |
| vote | 84.2 / 77.9 | 0.923 / 0.920 | 1.007 / 0.995 | 0.999 / 1.003 |
| match | 93.4 / 82.5 | 0.884 / 0.871 | 0.989 / 0.985 | 0.997 / 0.996 |
| redux | 91.5 / 81.8 | 0.894 / 0.881 | 0.977 / 0.986 | 1.003 / 1.004 |
| hmma_f16_16816_alias_16 | 96.8 / 93.1 | 0.961 / 0.950 | 0.981 / 0.978 | 1.007 / 1.003 |
| hmma_f16_1688_alias_16 | 85.8 / 83.2 | 0.969 / 0.960 | 0.986 / 0.983 | 0.449 / 0.669 |
| hmma_tf32_1688_alias_16 | 89.6 / 86.2 | 0.962 / 0.965 | 0.986 / 0.987 | 0.997 / 0.994 |
| nested | 162.4 / 146.6 | 0.903 / 0.914 | 0.989 / 0.998 | 1.007 / 1.002 |
| exited | 97.8 / 90.7 | 0.927 / 0.903 | 0.998 / 0.993 | 0.995 / 0.998 |
| predicated | 98.2 / 92.5 | 0.943 / 0.915 | 0.996 / 0.987 | 1.001 / 1.008 |
| combined | 182.2 / 167.3 | 0.918 / 0.911 | 0.996 / 0.992 | 1.004 / 1.003 |
| warp_sync_immediate | 73.3 / 68.9 | 0.939 / 0.924 | 0.998 / 0.984 | 0.996 / 1.004 |
| warp_sync_register | 74.4 / 69.9 | 0.941 / 0.920 | 0.995 / 0.992 | 0.997 / 1.000 |
| warp_sync_uniform | 73.8 / 69.8 | 0.946 / 0.924 | 0.994 / 0.993 | 0.994 / 1.012 |
| aliased_shfl_round_robin | 85.7 / 77.4 | 0.903 / 0.900 | 0.996 / 0.989 | 0.991 / 0.995 |
| ordinary_integer | 39.7 / 38.3 | 0.965 / 0.952 | 0.993 / 0.994 | 1.001 / 0.989 |

Python median ratios (0.993 and 0.987) establish no substantial gain: instruction evaluation and
per-request lifting dominate the reference path. Natively, Python launch, memory and output
handling remain material.

For Ghidra, the one-JVM columns alternate the original and candidate callback libraries through
the same handler, with a second JVM reversing library load and sample order; median ratios are
0.997 and 1.002, no input over 2% slower. The F16 matrix ratios (0.449/0.669) overlap shifting
execution-time phases and are not credited as a gain. Separate Ghidra processes are not stationary
(nested convergence measured 1.211/0.431 across the two orders, exited 1.033/3.101, TF32
1.320/1.307), and CPU time within one JVM's unchanged F16 matrix samples shifted from about 0.19 to
0.97 s without a recorded Java collection or compilation; compare Ghidra timings within one JVM.
Thread-CPU timers bound time outside callbacks to at most 0.43% of `sass_run` (BAR, TF32, nested
and exited convergence, with 1,215, 574, 1,922 and 1,114 callbacks), so Ghidra's request cost is
decoding, p-code execution, bridge calls and their allocation/collection, not the scheduler.
Profiles (`py-spy`, and an eight-second JVM Flight Recorder tail of 210 Java execution and 49
native-method samples) show instruction-prototype construction, p-code userops and reference-queue
activity.

### Setup costs

Fresh-cache setup for the BAR fixture, before/after the scheduler change (seconds). The
first-request column includes its nested lifting and library-setup columns; do not add them.
Native/Python import setup is about 0.14 s. Ghidra initialization includes JVM startup (2.7–2.9 s),
language loading and Java helper compilation, before its first kernel request; Ghidra decoding is
part of request handling rather than lifting.

| Engine | Initialization | First request | Lifting | Native library setup |
|---|---:|---:|---:|---:|
| Native | 0.136 / 0.135 | 7.339 / 7.348 | 4.330 / 4.330 | 2.583 / 2.595 |
| Python | 0.137 / 0.134 | 7.513 / 7.466 | 4.688 / 4.628 | 2.335 / 2.348 |
| Ghidra | 5.853 / 5.859 | 4.617 / 4.155 | — | 2.453 / 2.546 |

Compiler subprocesses account for almost all of the native library setup. Cold setup of all
seventeen native inputs took about 50 s with separate cold caches. Building the four SM89/SM90
exact/readable languages took about three minutes with two workers, CPU-bound in SLEIGH
specialization/merging and then compilation.

## Validation on real workloads

### YOLOv8n launches

`research/yolo_all.py` and `research/yolo_record.cpp` record ordinary eager YOLOv8n inference
through CUPTI and replay every launch independently against its captured GPU memory. The recorder
serializes launches, saves loaded cubins and parameter bytes, and snapshots parameter-reachable
allocations (including candidate indirect pointers) before/after each launch. CUDA memory and
metadata queries run on a helper thread rather than inside CUPTI callbacks. Unsupported launch
forms, inaccessible allocations and capture limits become explicit errors. Replay compares all
captured allocations, including unchanged inputs; it records the first execution failure per
launch and keeps budget skips separately. The capture is about 2.5 GiB; raw cubins, weights and
snapshots stay local. This validates individual launches from this specific inference path, not
alternate shapes, algorithms, dtypes or concurrent execution.

The recorded run (2026-11-03) used pretrained weights, a seeded random `[1, 3, 64, 64]` input,
PyTorch 2.7.1+cu126 and an SM89 RTX 4070 Laptop GPU. All 313 inference launches (27 symbols) were
captured without reported capture errors or unsupported launch APIs. The native executor matched
every captured allocation byte for 16 launches: five additions, two nearest-neighbor upsamplings,
six arange launches and three fills. The other 297 stopped explicitly at their first unsupported
instruction: 167 at BSSY, 69 at BAR.SYNC.DEFER_BLOCKING, 57 at MUFU.RSQ and four at MUFU.RCP,
all of which have semantics now; the replay has not been repeated since. There were no numerical
mismatches or replay budget skips. Static instruction inventories also contained missing
tensor-core and asynchronous-memory operations. The summary is
`research/yolo-results-2026-11-03.json`; missing semantics are tracked in
[issue #117](https://github.com/edmcman/nvdisasm-re/issues/117).

Capture runs outside the sandbox. Use a separate environment with
`torch==2.7.1`, `torchvision==0.22.1`, and `ultralytics==8.3.0`:

```bash
nice c++ -std=c++20 -O2 -shared -fPIC -pthread -I/usr/local/cuda/include \
  research/yolo_record.cpp -L/usr/local/cuda/lib64 -L/usr/local/cuda/lib64/stubs \
  -Wl,-rpath,/usr/local/cuda/lib64 -lcupti -lcuda -o /tmp/yolo-record.so
nice /path/to/yolo-env/bin/python research/yolo_all.py capture /tmp/yolo-capture \
  --recorder /tmp/yolo-record.so --weights /path/to/yolov8n.pt --size 64
nice uv run python research/yolo_all.py replay /tmp/yolo-capture --max-threads 262144
```

### System-scope loads and BMOV discovery replay

With these changes on discovery revision `f37c236`, strict reference and native replay
matched read ranges, write ranges and final bytes for eight Mixtral launches. Four
cubins were SM86 and four were SM90. The original geometry was 32 blocks of 16 lanes,
with eight deterministic sample blocks per launch.

Among the 21 SM80 diffusion-unet launches, which use `LDG.STRONG.SYS`, `ERRBAR` and
`STG.E.64.STRONG.SYS`, ordinals 29 and 45 passed strict reference and native replay on the same
revision with the current system-scope rules. Each sampled two of its eight 512-thread blocks.
The other 19 have not been replayed to completion.

### Indexed ULDC discovery replay (#179)

With indexed ULDC applied to discovery revision `f37c236`, strict replay verified
all eight affected IREE kernels. Each used a 32-thread block and a one-dimensional
grid. SM75 covered Conv3d-3x3x3 (2048 blocks), ConvTranspose2d (1024), both
Conv-GELU-Conv convolutions (128 each) and both ResNet-BasicBlock-Sub convolutions
(512 each). SM80 and SM89 each covered Conv1d-s2-p1 (32 blocks).

### Discovery launches (#164–#167)

With the semantics applied to discovery revision d9ed37d, all 19 reported
launches reproduced their read ranges, write ranges and final bytes in
strict replay using the manifests' grid and block dimensions.

| Form | Architecture | Manifest ordinals |
| --- | --- | --- |
| LDG.U.128 | SM75 | ResNet18 11, 18, 25 |
| UIADD3.64 | SM120 and SM121 | ResNet18 5, 8, 12, 15, 19, 22 on each |
| STG.256 | SM121 | Conv2d-1x1 0 and Depthwise-Pointwise 2 |
| LDG.256 | SM121 | ResNet18 11 and 18 |

SM121 uses the SM120 description. Replay tests emulator consistency.
The additional SM75 Conv1d-s2-p1 launch (ordinal 1) passed LDG.U.128
at 0x100 and stopped at `ULDC UR4, c[0x3][UR4]` at 0x3c0.
