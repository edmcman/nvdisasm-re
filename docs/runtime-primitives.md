# Runtime primitives and effects

Reference for the runtime calls that instruction semantics emit. A runtime
primitive obtains a value from the execution environment. An effect changes or
validates environment state and returns no instruction value. Pure numerical
definitions, such as an atomic update calculation, are separate: they expand into
calculations in the intermediate representation (IR).

Instruction bodies are ordered statement blocks (`sass.semantics.ordered`), and
their runtime calls are typed operations in `ordered.OPERATIONS`. The generated
[operation reference](runtime-operations.md) lists every operation's argument and
result types, the state it reads and writes, and whether it can suspend. This page
describes how those operations behave, what context they need and how they fail.

## Call names

These are the names emitted into Ghidra's p-code. Native code lowers them to C++
helpers or checks. Python and Ghidra callbacks dispatch ordered operations through
`src/sass/semantics/ordered_runtime.py`, and the bound names below through
`Runtime.call` in `src/sass/semantics/runtime.py`.

| Name | Calls |
| --- | --- |
| `sass_ordered_<operation>` | Ordered operations without a bound name: warp captures and snapshot reads, block barriers, warp synchronization, convergence, return-PC reads/writes, standalone acknowledgements. An operation with several results returns a record read with `sass_ordered_result_<width>(record, index)` and freed with `sass_ordered_release_record`. |
| `sass_ordered_atomic_enter`, `sass_ordered_atomic_exit` | The boundaries of an atomic block. |
| `sass_prim_lane`, `sass_prim_active`, `sass_prim_waiting`, `sass_prim_address_space`, `sass_prim_bar_result`, `sass_prim_bar_state` | Bound names of `lane_id`, `active_lanes`, `waiting_lanes`, `address_space`, `barrier_result`, `barrier_state`. |
| `sass_fence`, `sass_async_proxy_fence`, `sass_memory_order`, `sass_memory_descriptor`, `sass_cache_control`, `sass_grid_trigger`, `sass_grid_wait`, `sass_dependency_wait`, `sass_async_issue`, `sass_async_commit`, `sass_async_wait_groups`, `sass_async_wait_slots` | Bound names of the memory, cache, grid-dependency and asynchronous-copy operations. |
| `sass_prim_mufu_<fn>` | MUFU approximations: argument-only numerical expressions, not ordered operations. |
| `sass_operand_value` | Values of stateful operands the environment supplies. |
| `sass_opaque_<OPCODE>` | Instructions without supported semantics. |

`sass.semantics.primitive` builds the MUFU expressions and holds the shared
constants (`OPERAND_GROUPS`, `CACHE_OPERATIONS`, `HALVES`); memory, atomic and
asynchronous families construct their operations directly.

## Execution and context

A **warp** is a group of up to 32 GPU threads. A **lane** is a thread's position
within that group, numbered 0–31. A lane mask is a 32-bit integer with bit `n`
representing lane `n`. The active mask identifies the threads executing this
instruction, rather than all threads still alive.

Standalone evaluation supplies `Runtime(sm, context, handlers)`. A handler is an
override keyed by the full call name; it receives `(arguments, output_bytes, context)`.
Results are integer bit patterns; `output_bytes=0` denotes an effect.
Unknown calls and missing required context fail with `UnsupportedSemantics` or a
native `Fault`, rather than supplying invented values.

An ordered body executes its statements in order: explicit register and memory
reads and writes, single-definition temporaries, runtime operations, conditional
blocks with typed results, atomic blocks and a terminal transfer. Expressions
cannot read state, so a later read observes an earlier write of the same
instruction. Encoded dependency waits come first, before predication; an
instruction with an md DECOUPLED type then waits for its pending deferred barrier
generation, after predication and before operand reads, and an untaken body does
not execute that wait. When an operation suspends, earlier writes stay visible,
resumption continues after the pending operation without issuing it again, and the
PC changes only when the body completes.

Atomic blocks keep other threads from interleaving with the enclosed statements;
they reject nesting, suspension and control transfers. Ordinary memory accesses use
the sequentially consistent execution model described in [emulation.md](emulation.md);
pending asynchronous copies follow their separate completion rules below.

The shared kernel scheduler supplies lane masks, the block-barrier, warp and
convergence coordinator, and asynchronous-copy queues for all three engines.
Providing a standalone context does not implement scheduling, synchronization or
memory ordering by itself.

## Warp values

Collectives (SHFL, VOTE/VOTEU, MATCH, REDUX) and LDSM/HMMA read other
lanes' values through explicit captures. A capture gathers every participating
lane's contribution before any lane writes its destinations, including overlapping
source/destination registers, and returns this participant's typed handle
(`warp_snapshot`, `warp_snapshot64`, `warp_word_group`). Snapshot reads and
calculations (`snapshot_lane`, `snapshot_word`, `snapshot_ballot`, `snapshot_match`,
`snapshot_redux_<op>`) use the handle, and a release drops it. Releasing one
participant's handle does not invalidate another's pending read, and a later
generation does not replace a retained snapshot.

| Operation | Result | Context and failures |
| --- | --- | --- |
| `lane_id` | 32-bit current lane index. | `context.warp`, with a valid executing lane. |
| `active_lanes` | 32-bit executing-lane mask. | Same warp context. |
| `waiting_lanes` | 32-bit mask of live lanes not executing this instruction. | Explicit `context.warp.waiting`; a missing mask fails. |
| `warp_capture`, `warp_capture64`, `warp_capture_predicate` | Snapshot of the masked lanes' 32-bit, 64-bit or predicate values. | The mask must include the current lane and lie within the active mask. Standalone: 32 entries in `warp.values` or `warp.predicates`. |
| `warp_capture_words{1,2,4}` | Each masked lane's 1, 2 or 4 words of one operand group. | Standalone: `warp.operand_groups` rows of at least that many words. |
| `snapshot_lane`, `snapshot_lane64`, `snapshot_word` | A captured lane's value or word. | The source must have been captured; inactive sources and out-of-range words fail. SHFL's semantics handle inactive sources and bounds before reading. |
| `snapshot_ballot` | Mask of captured lanes whose predicates are true. | — |
| `snapshot_match`, `snapshot_match64` | Captured lanes whose values equal the selected lane's. | — |
| `snapshot_redux_and`, `_or`, `_xor` | 32-bit bitwise reduction over captured lanes. | A nonempty captured set. |
| `snapshot_redux_add` | 32-bit sum, wrapping on overflow. | Same. |
| `snapshot_redux_umin`, `_umax`, `_smin`, `_smax` | Unsigned or signed 32-bit minimum/maximum. | Same. |
| `barrier_eligible_lanes` | Lanes of the captured active mask whose earlier block-barrier obligations are ready. | Without a coordinator, the mask itself. Consumes no waits. |

`context.warp` contains `lane`, `active`, and the inputs the operation needs.
Standalone Python context defaults the lane to 0 and the active mask to all 32
lanes when a warp context is present; consumers should supply both explicitly. The
current lane's own value replaces its entry in `values`/`predicates`, and its own
words replace its operand-group row. Captures neither rendezvous threads nor order
memory. Source modifiers such as negation are applied by the instruction semantics
at the appropriate point, not by these operations.

Operand group numbers follow `OPERAND_GROUPS`, in this order:
`Ra`, `Rb`, `Rc`, `Re`, `indexURc`, `Ra_URb`, `Ra_URc`, `Rb_URc`.
These are operand names, not absolute register numbers. The Python context maps
each name to 32 rows of register words; the native ABI holds up to 8 words per
row. Having groups for indexed operands does not establish support for indexed
HMMA forms. In cooperative execution the scheduler supplies the lane masks; it does
not fetch these instructions' source registers or predicates.

DECOUPLED collectives (SHFL, MATCH, REDUX) filter their captured active mask with
`barrier_eligible_lanes` before capturing, so lanes still blocked at a deferred
barrier do not stall the capture. VOTE is not DECOUPLED in these machine
descriptions and keeps its full executing cohort.

## Block barriers

A **barrier** tracks arrivals by a specified set of threads. A completed barrier
may also provide a result, such as the number of arriving threads whose predicate
was true. A **generation** is one use of a barrier ID, from arrival to completion.

BAR's SYNC, RED and ARV classes with immediate or independent register operands,
including deferred SYNC/RED, use these operations on every architecture.
`block_barrier_arrive_implicit` (immediate zero count, selected at decode time) and
`block_barrier_arrive_counted` return a typed ticket; waiting
(`block_barrier_wait_ready`), deferring (`block_barrier_defer`), releasing, and
reading the result or state are separate operations. ARV releases the ticket after
arrival; SYNC waits before releasing it; deferred forms retain the generation in the
coordinator before releasing the handle, and a later DECOUPLED instruction waits
for it (`block_barrier_wait_deferred`). RED participants contribute their captured
predicate even when it is false. Reductions are 0 synchronization, 1 AND, 2 OR,
3 POPC.

In cooperative execution, implicit generations count the block's threads,
excluding exited threads that have not arrived; explicit counts must be positive
multiples of 32 within the block size. Tickets retain their generation after handle
release, barrier ID reuse, or an issued wait, and an old completed ticket cannot
discard a newer deferred generation. Releasing a ticket does not cancel its arrival
or an issued wait; released handles fail later waits and releases.

| Operation | Result | Context and failures |
| --- | --- | --- |
| `block_barrier_result` (`sass_prim_bar_result` standalone) | 32-bit last barrier result for this thread. | Standalone `context.barrier_result`; an absent value fails. Cooperative execution starts at zero and updates it through the coordinator. |
| `block_barrier_state(index)` (`sass_prim_bar_state` standalone) | 32-bit packed pending state of barrier ID `index`. | Standalone `context.barrier_states` with exactly 16 entries; index 0–15. A missing state or invalid index fails. |

The packed state holds the operation tag in bits 31:28 (8 synchronization, 9 POPC,
10 AND, 11 OR), the expected warp count from bit 20 (zero for an implicit count),
the accumulated predicates from bit 8 and the arrived warp count in the low byte.
Completed pending states clear. Blocking and deferred participants receive the
completed result; earlier nonblocking arrivals retain their prior result, while the
completing warp receives the new result. B2R reads the result and state through
these operations; reading neither arrives at a barrier nor waits for it. See
[emulation.md](emulation.md) for the barrier model and
[hardware findings](hardware-facts.md) for the established forms and evidence.

Packed-register BAR forms, barrier scans and BAR.SYNC.ALL forms have only standalone
acknowledgement operations (`barrier_packed_*_ack`, `barrier_scan_ack`,
`barrier_all_ack`, `barrier_all_defer_ack`); their cooperative interpretation,
including overlapping arrival generations, is unresolved.

## Warp synchronization and convergence

`cooperative_context` reports whether a shared coordinator exists; bodies use it to
choose between cooperative operations and standalone acknowledgement.

| Instruction | Cooperative execution | Unsupported or limited behavior |
| --- | --- | --- |
| WARPSYNC (immediate, register, uniform register) | `warp_sync_arrive`/`warp_sync_wait`: holds named live lanes until matching masks arrive, then releases the ticket. The body captures Pp and the mask after its deferred-barrier gate and arrives only when Pp is true; ALL supplies the full mask. | The mask must include the lane; mismatched masks fail; absent or exited members are ignored. Exclusive WARPSYNC (`warp_sync_arrive_exclusive`), COLLECTIVE/REL selectors and constant-bank masks (`warp_*_ack`) are standalone-only; an untaken predicate makes no request. |
| BSSY | Captures enabled predicates across participating lanes, then `convergence_enter` with the member mask for enabled lanes. | Reusing an active ID faults. |
| BSYNC | `convergence_arrive`/`convergence_wait`: holds arrivals until the remaining live members arrive; exited members do not block. Resumes at the next instruction. | It does not jump to the earlier BSSY target. Missing membership and repeated arrivals fault. RELIABLE and RECONVERGENT modes have distinct operations that keep the ordinary rules; they establish no further hardware behavior. |
| BREAK, BMOV | Break, state reads, clearing barrier copies and mode-0 immediate and general-register writes act on convergence masks. Register writes use the lowest enabled lane's value. | Other BMOV moves (state imports, exit-PC writes, barrier-source writes, other modes) fail with `unsupported cooperative convergence move`. |

Standalone `context.synchronization` can acknowledge an enabled request by a truthy
entry under its unprefixed name (`bar`, `bssy`, `bsync`, `break`, `warpsync`,
`bmov`). Python records the acknowledged event; native evaluation checks the
acknowledgement. A standalone BMOV read returns the value
`context.synchronization.bmov` maps its state encoding to, and fails without one.
This is **not** a barrier or scheduler implementation and does not cause other
threads to arrive or memory to become visible. An acknowledged BAR alone does not
complete pending asynchronous copies.

## Hardware approximations

**MUFU** is the SASS instruction family for hardware approximations to mathematical
functions. `sass_prim_mufu_<fn>` takes and returns floating-point bit patterns, not
host-language floating-point numbers, using captured source values only: no warp
snapshot, environment access or suspension. Names: `cos`, `sin`, `ex2`, `lg2`,
`rcp`, `rsq`, `rcp64h`, `rsq64h`, `sqrt`, `tanh`, `ex2_packed`. The models are in
`src/sass/emulate/include/sass/mufu.hpp`.

| Arguments/result | Implemented | Unresolved |
| --- | --- | --- |
| `(x)` → 32-bit | F32 SIN/COS, RCP, RSQ, SQRT, EX2, TANH. | LG2. |
| `(x)` → 32-bit for `rcp64h`/`rsq64h` | The high word of a 64-bit input with a zero low word, returning the high word of the modelled result. | — |
| `(x, format)` → 16-bit | `format=0` (F16): RCP, RSQ, SQRT, EX2. | `format=1` (BF16), other functions, and `ex2_packed` (the SM103+ SIMD form). |

Models are hardware-established on SM89; generating them on another architecture
is not hardware verification there. Precision and exception rules are those of the
recovered approximations, not an assumed host-library calculation. Unresolved forms
fail when evaluated, including in native code; untaken arms stay unevaluated. The
instruction family applies source modifiers and selects/packs half-register inputs
and outputs. See [semantics.md](semantics.md#11-runtime-primitives) and
[hardware-facts.md](hardware-facts.md) for numerical behavior and verification domains.

## Address-space and operand queries

| Call and arguments | Result | Context, effects and failures |
| --- | --- | --- |
| `sass_prim_address_space(address)` | 32-bit tag: global `1`, shared `2`, local `4`, cluster shared `8`; shared plus cluster shared may return `10`. Input is 64 bits. | Requires `context.address_spaces`, mapping space names to lists of half-open `[start, end)` ranges. Missing/malformed ranges, unmapped addresses or ambiguous matches fail. No memory access or ordering action. |
| `sass_operand_value(class_ordinal, operand_index, children...)` | Environment-supplied operand value, with width set by its IR use. | Standalone Python/Ghidra resolves `context.operands["class.operand"]`; a missing value fails. It does not infer stateful operand layouts. |

Address-space range names are `global`, `shared`, `local`, `shared_cluster`.
The query identifies mappings; the instruction family decides whether the requested
architectural form and destination are supported.

## Memory validation, fences and grid dependencies

These effects have no result and do not themselves read or write memory.

| Call and arguments | Behavior | Failures and ordering |
| --- | --- | --- |
| `sass_memory_order(class_ordinal, controls...)` | Validates encoded controls against the architecture's instruction class. Controls are present fields from `sem`, `sco`, `cop`, `cop2`, `private`, in that order. | `INVALID` control labels fail. Python records an event; native lowering validates constant controls during code generation. This call does not implement weak-memory behavior. |
| `sass_memory_descriptor(descriptor[, packed_async])` | Validates a 64-bit cache-policy descriptor; `packed_async` defaults to false. The family shifts a 32-bit packed descriptor into the high word first. | Bit 59 (range-form descriptor) is rejected because which range forms trap is unknown. Zero packed-async descriptors fail. Accepted descriptors do not change the value accessed. |
| `sass_fence(semantics, scope)` | Validates semantics `0=SC`, `1=ALL`, `2=DEFAULT`; scope `0=CTA`, `1=SM`, `2=GPU`, `3=SYS`. Python records a MEMBAR event. | Out-of-range controls fail. Supported obligations are already satisfied by the ordinary-memory model. The family rejects unresolved async/MMIO forms; this effect does not drain async-copy queues. |
| `sass_async_proxy_fence(space)` | FENCE.VIEW.ASYNC (PTX `fence.proxy.async`): orders ordinary accesses with async-proxy accesses in `0=shared` or `1=global` memory. Python records a FENCE event. | Another space fails. No async-proxy operation (bulk copy, WGMMA) is modelled, so there is nothing to order. LDGSTS copies are ordinary accesses in PTX, and this effect leaves their queues pending. |
| `sass_grid_trigger()` | PREEXIT (PTX `griddepcontrol.launch_dependents`) signals that this block permits an early dependent launch. | Python records each enabled trigger. Isolated launches have no dependents. Execution continues without completing the producer or publishing subsequent writes. |
| `sass_grid_wait()` | ACQBULK (PTX `griddepcontrol.wait`): wait for prerequisite grids and make their memory operations visible. | `context.grid_dependencies_complete` defaults to true (an isolated launch); false makes an enabled ACQBULK fail, since concurrent grid execution is unsupported. A handler can wait and publish prerequisite writes. It never completes async-copy queues. |

Scope denotes a thread block (CTA), a streaming multiprocessor (SM), the GPU, or
the system. MMIO means memory-mapped device input/output, whose environment behavior
is not provided by the ordinary-memory model. Numeric controls here are our effect
encodings, not universal SASS bit encodings.

## Asynchronous copies

An asynchronous copy transfers global-memory data into block shared memory while
the issuing thread can continue. Each thread owns an open list of copies.
A **group** is that list after a commit closes it, including an empty list.
A **dependency slot** here is one of six numbered scoreboard queues, 0–5, used to
track committed groups; this does not model all hardware scoreboards.

| Call and arguments | State change | Context and ordering |
| --- | --- | --- |
| `sass_async_issue(destination, low, high, size, enable)` | If enabled, appends captured bytes and their shared destination to the open list. `low`/`high` are 64-bit words; `size` is bytes. | Requires per-thread async state. The LDGSTS family supports sizes 4/8/16 and reads global memory before this call. No shared write occurs here. |
| `sass_async_commit(slot)` | Moves the open list into a committed group in `slot`, clears the open list and marks the slot pending. | LDGDEPBAR passes its decoded `dst_wr_sb` explicitly. A slot outside 0–5 fails before committing. Commit does not write shared memory. |
| `sass_async_wait_groups(slot, count)` | Completes the slot's oldest groups until at most `count` newest remain. | DEPBAR `.LE`. |
| `sass_async_wait_slots(mask)`, `sass_dependency_wait(mask)` | Completes every committed group in the pending slots named by the 6-bit mask. | DEPBAR's encoded mask, and an instruction's encoded scoreboard wait, issued before its guard (mask zero emits nothing). Without async state, `dependency_wait` sees an empty scoreboard. |

Completed copies are written to shared memory immediately, so they are visible to
later statements; the waits complete synchronously in the CPU model. The low word
supplies the first eight bytes, the high word the next eight, least-significant
byte first. Instruction predication can suppress the whole instruction; LDGSTS's
source predicate separately controls the supported zero-fill behavior, resolved by
the family before issue.

Python and Ghidra callbacks use the same C++ queues and transfer completed bytes
into their engine's shared memory. A standalone `context.async` supplies the
corresponding `issue`, `commit`, `wait_groups` and `wait_slots` methods.
`context.async_record` instead records calls for inspection; it neither queues
copies nor establishes completion.

Source bytes are captured at issue and visibility is delayed until required
completion. This is a deterministic emulator policy, not a claim about GPU transfer
latency or the outcome of racing accesses. BAR alone does not drain the queues.

## Cache control

`sass_cache_control(operation, address)` has no result. A cache holds copies of
memory for faster reuse; this effect records the requested cache action while
ordinary reads still use the emulator's memory state.

| Operation | Meaning in the model | Validation |
| --- | --- | --- |
| `0=PF1`, `1=PF2` | Records a prefetch request (request to fetch ahead of use). | The instruction family restricts supported forms; no simulated cache contents. |
| `2=PML2`, `3=DML2` | Records a cache-priority request. | DML2 address must be aligned to 128 bytes. |
| `4=IVALL` | Records whole-data-cache invalidation and increments the cache state's generation counter. | Address must be zero. |

Unknown operation numbers fail. Native execution uses the supplied cache state or
its memory object's state; the shared scheduler supplies launch-wide state in
launch scope. Standalone Python records an event and validates controls even without
`context.cache`; providing cache state also tracks requests/generations.
Predication gates the effect. There is no simulation of cached bytes, stale reads,
eviction timing or cache performance. Other architectural cache forms remain
unresolved, even if a related request number exists here.

## Unsupported instruction calls

`sass_opaque_OPCODE(inputs...)` preserves instruction inputs for forms without
supported semantics. Default execution raises explicitly. A supplied handler can
return the encoded output bundle, but its behavior is external to our established
semantics. These calls are not implemented primitives; their register bundle
convention is documented in [the runtime ABI](semantics.md#13-runtime-abi).

## Maintenance

When adding or changing a runtime operation, define it in `ordered.OPERATIONS`,
regenerate [runtime-operations.md](runtime-operations.md) with
`python -m sass.semantics.ordered_runtime > docs/runtime-operations.md`, and update
its context, state transitions, ordering and failure behavior here. Cross-check
`ordered.py`, `ordered_runtime.py`, `runtime.py`, `primitive.py`, family-generated
operations, `sleigh/ordered.py`, `emulate/cxx.py` and
`emulate/include/sass/{ordered_runtime,coordination,machine,primitives,mufu,async,cache}.hpp`.
Keep architecture support and hardware evidence separate. A handler override or
acknowledged standalone event does not establish a cooperative implementation.

## ERRBAR

An enabled ERRBAR invokes the ordered `sass_error_barrier` checkpoint. It records
an ERRBAR event without changing registers or predicates. Synchronous faults already
stop execution. A context with `pending_error` set raises an unsupported-semantics
error at the checkpoint because asynchronous fault delivery is unmodeled.
A false instruction predicate bypasses the checkpoint.
