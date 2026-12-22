"""Python lane adapters for the common C++ kernel scheduler."""
import ctypes, re
from functools import cache
from sass.emulate import kernel, machine, metadata, schedule
from sass.semantics import ordered, primitive


class Operand(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_uint32) for n in ("kind", "file", "index", "span")), ("value", ctypes.c_uint64)]


class Info(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_uint32) for n in ("exit", "collective", "guard_not", "ndests")),
                ("guard", Operand), ("decode_error", ctypes.c_char_p), ("dests", ctypes.c_void_p),
                ("unsupported", ctypes.c_char_p), ("unsupported_scope", ctypes.c_uint32),
                ("uniform_destination", ctypes.c_uint32)]

    @classmethod
    def from_instruction(cls, arch, instruction):
        exit_, collective, negate, guard, error, unsupported, scope = instruction.facts(arch)
        return cls(exit_, collective, negate, 0, Operand(*guard), error and error.encode(), None,
                   unsupported and unsupported.encode(), scope, instruction.uniform_destination(arch))


SCHEDULER = """
#include "sass/run.hpp"
#include "sass/abi.hpp"
extern "C" uint32_t sass_run(const sass::Launch *l, sass::Result *r, uint64_t base, uint64_t count, const sass::Info *info) {
    return sass::run<false, true>({base, count, nullptr, info}, *l, *r);
}
"""


class Program(kernel.Kernel):
    def __init__(self, arch, code, base):
        self.instructions = [metadata.Instruction(arch, code[i:i + 16]) for i in range(0, len(code), 16)]
        count = len(self.instructions)
        info = (Info * count)(*(Info.from_instruction(arch, ins) for ins in self.instructions))
        self.initialize(SCHEDULER, arch, code, base, ctypes.c_uint64(base), ctypes.c_uint64(count),
                        ctypes.cast(info, ctypes.POINTER(Info)))

    def run(self, request, *, step_lane, block_ids=None):
        if not step_lane: raise ValueError("callback scheduler requires a lane step")
        return super().run(request, step_lane=step_lane, block_ids=block_ids)


@cache
def compiled(arch, code, base): return Program(arch, code, base)


@cache
def register(name):
    file, index = re.fullmatch(r"(UR|UP|R|P)(\d+)", name).groups()
    return machine.FILES[file], int(index)


def run(request, engine, arch, *, block_ids=None):
    spec = request['kernel']
    scope, _ = schedule.options(spec)
    _, base, count, block, _ = schedule.launch(spec)
    out = request['output']
    width = int(out.get('size', 4))
    unit = block if scope != 'thread' else 1
    lanes = {}

    def start_group(index):
        first = index - index % unit
        indices = range(first, min(first + unit, count))
        for i, lane in zip(indices, engine.group(indices, scope)):
            for name, value in schedule.seeds(spec, i, block).items(): lane.seed(name, value)
            lanes[i] = lane

    program = compiled(arch, bytes.fromhex(spec['code']), base)
    trace = []
    async_states = {}
    predication, guards = {}, {}

    @kernel.Step
    def step(index, thread, warp, message, size, progressed):
        try:
            if index not in lanes: start_group(index)
            lane = lanes[index]
            w = warp.contents
            context = dict(request.get('context', {}))
            if w.coordination: context['coordination'] = machine.Coordination(program.lib, w.coordination, index % block)
            if index not in async_states:
                async_states[index] = machine.Async(program.lib, w.async_state, lane)
            pending = async_states[index]
            context['async'] = pending
            if w.async_ready: pending.complete()
            if w.has_bar_result: context['barrier_result'] = w.bar_result
            if w.has_bar_states: context['barrier_states'] = list(w.bar_states)
            if scope != 'thread':
                context['synchronization'] = dict(context.get('synchronization', {}), bssy=True, bsync=True, bar=True, warpsync=True)
            if w.present:
                context['warp'] = dict(lane=w.lane, active=w.active, waiting=w.waiting,
                                       values=list(w.values), predicates=list(w.predicates),
                                       operand_groups={name: [list(row)[:w.groups.contents.spans[j]] for row in w.groups.contents.words[j]]
                                                       for j, name in enumerate(primitive.OPERAND_GROUPS)
                                                       if w.groups and w.groups.contents.spans[j]})
            t = thread.contents
            for part, uniforms in enumerate(w.uniform_updates):
                while uniforms:
                    low = uniforms & -uniforms
                    reg = 64 * part + low.bit_length() - 1
                    lane.seed(f'UR{reg}', t.ur[reg])
                    uniforms ^= low
            pc = t.pc
            decoded = program.instructions[(pc - base) // 16].decoded
            if decoded.klass.mnemonic == 'CCTL': context['cache'] = machine.Cache(program.lib, w.cache)
            if index not in predication:
                if pc not in guards:
                    if "Pg" in decoded.klass.operand_types:
                        guards[pc] = schedule.operand_location(arch, decoded, "Pg"), decoded.env.get(("Pg", "not"), 0)
                    else: guards[pc] = ("const", 1), 0
                location, negate = guards[pc]
                predication[index] = schedule.read_operand(lane, location) ^ negate
            taken = predication[index]
            status = lane.step(decoded, context)
            if status == ordered.Status.FAULT: raise schedule.Fault("instruction fault")
            if status not in (None, ordered.Status.COMPLETE, ordered.Status.SUSPENDED):
                raise schedule.Fault("invalid instruction status")
            progressed[0] = int(getattr(lane, "progressed", True))
            t.pc = lane.pc()
            writes = lane.writes(pc) if taken else {}
            if status != ordered.Status.SUSPENDED and spec.get("trace") and index < int(spec.get("trace_threads", 1)):
                trace.append(dict(thread=index, pc=pc - base, text=decoded.text, writes=writes))
            for name, value in writes.items():
                file, i = register(name)
                getattr(t, file)[i] = value
            if status != ordered.Status.SUSPENDED:
                del predication[index]
                if not width and not t.pc:
                    del lanes[index], async_states[index]
            return kernel.STEP_SUSPENDED if status == ordered.Status.SUSPENDED else kernel.STEP_COMPLETE
        except Exception as error:
            data = str(error).encode()[:size - 1] + b'\0'
            ctypes.memmove(message, data, len(data))
            return kernel.STEP_FAULT

    response = program.run(dict(request, kernel=dict(spec, trace=False)), step_lane=step, block_ids=block_ids)
    if spec.get('trace'): response['trace'] = trace
    if width:
        address, stride = int(out['address']), int(out.get('stride', 4))
        response['outputs'] = [engine.output(lanes[i], address + i * stride, width).hex() for i in range(count)]
    return response
