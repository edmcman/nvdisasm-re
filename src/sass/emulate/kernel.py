"""Native whole-kernel execution through the common C++ scheduler."""
import ctypes, os
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from sass.decode import ir
from sass import launch
from sass.emulate import metadata, machine, schedule

DONE, FAULTED, LIMITED, OUTSIDE, NO_EXIT, UNDECODABLE, UNMODELLED, OMITS, DISAGREE, STUCK = range(10)
NAMES = {v: k for k, v in metadata.FILE_IDS.items()}


class Seed(ctypes.Structure):
    _fields_ = [("file", ctypes.c_uint32), ("index", ctypes.c_uint32), ("value", ctypes.c_uint64)]


UNLIMITED = (1 << 64) - 1
STEP_COMPLETE, STEP_FAULT, STEP_SUSPENDED = range(3)
Step = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_uint64, ctypes.POINTER(machine.Thread),
                       ctypes.POINTER(machine.WarpContext), ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32))


class Launch(ctypes.Structure):
    _fields_ = [*((n, ctypes.c_uint64) for n in ("first", "last", "block", "max_steps", "traced")),
                ("image", ctypes.c_void_p), ("seeds", ctypes.POINTER(Seed)),
                ("nseeds", ctypes.c_uint32), ("block_dims", ctypes.c_uint32 * 3), ("grid_dims", ctypes.c_uint32 * 3),
                ("cluster_dims", ctypes.c_uint32 * 3),
                ("tid", ctypes.c_uint32 * 3), ("ctaid", ctypes.c_uint32 * 3),
                *((n, ctypes.c_uint32) for n in ("laneid", "scope", "reverse", "register_count")),
                ("env", ctypes.POINTER(machine.Environment)),
                *((n, ctypes.c_uint64) for n in ("count", "out_address", "out_size", "out_stride")),
                ("outputs", ctypes.POINTER(ctypes.c_uint8)), ("visited", ctypes.POINTER(ctypes.c_uint8)), ("trace", ctypes.c_void_p), ("step_lane", Step),
                ("max_total_steps", ctypes.c_uint64)]


class Result(ctypes.Structure):
    _fields_ = [("outcome", ctypes.c_uint32), ("pad", ctypes.c_uint32),
                *((n, ctypes.c_uint64) for n in ("group", "thread", "pc", "steps", "a", "b")), ("message", ctypes.c_char * 512)]


def location(arch, name):
    """(file id, index) of a register named R4, UR2, P0, UP1 or SR_*."""
    for file in ("UR", "UP", "R", "P"):
        if name.startswith(file) and name[len(file):].isdigit(): return metadata.FILE_IDS[file], int(name[len(file):])
    return metadata.FILE_IDS["SR"], ir.load(arch).enums["SpecialRegister"][name]


class Kernel(machine.Library):
    def __init__(self, arch, code, base, fp="exact", definition_calls=True, instrumentation=None, fusion=None, *, assertions=()):
        self.assertions, self.fp = assertions, fp
        from sass.emulate import codegen
        source, self.instructions = codegen.kernel(arch, code, base, fp, definition_calls, instrumentation, fusion, assertions)
        self.initialize(source, arch, code, base, headers=getattr(instrumentation, "headers", ()))

    def initialize(self, source, arch, code, base, *args, headers=()):
        super().__init__(source, "kernel", headers)
        self.arch, self.code, self.base = arch, code, base
        self.run_args = args
        lib = self.lib
        lib.sass_run.argtypes, lib.sass_run.restype = [ctypes.POINTER(Launch), ctypes.POINTER(Result), *map(type, args)], ctypes.c_uint32
        lib.sass_trace_new.restype = ctypes.c_void_p
        lib.sass_trace_free.argtypes = lib.sass_trace_size.argtypes = [ctypes.c_void_p]
        lib.sass_trace_size.restype = ctypes.c_size_t
        lib.sass_trace_step.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32),
                                        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.POINTER(ctypes.c_uint64)), ctypes.POINTER(ctypes.c_uint32)]

    def text(self, pc): return self.instructions[(pc - self.base) // 16].decoded.text

    def message(self, r, name, max_steps, max_total=UNLIMITED):
        text = lambda: self.text(r.pc)
        return {FAULTED: lambda: schedule.fault(name, r.thread, r.pc - self.base, r.message.decode()),
                LIMITED: lambda: schedule.total_limit(max_total, r.pc, r.thread) if r.a else schedule.limit(max_steps, r.pc, r.thread), OUTSIDE: lambda: schedule.outside(name, r.thread, r.pc),
                NO_EXIT: lambda: schedule.NO_EXIT, UNDECODABLE: lambda: r.message.decode(),
                UNMODELLED: lambda: schedule.unmodelled(name, text()), OMITS: lambda: schedule.omits(name, r.thread, text(), r.a),
                DISAGREE: lambda: schedule.disagree(name, r.a, r.b), STUCK: lambda: schedule.stuck(name)}[r.outcome]()

    def steps(self, trace):
        """The trace's steps as schedule records them."""
        from sass.emulate import codegen
        out, thread, index, taken, values, count = [], ctypes.c_uint64(), ctypes.c_uint32(), ctypes.c_uint32(), ctypes.POINTER(ctypes.c_uint64)(), ctypes.c_uint32()
        for k in range(self.lib.sass_trace_size(trace)):
            self.lib.sass_trace_step(trace, k, thread, index, taken, values, count)
            ins = self.instructions[index.value]
            dests = codegen.destinations(ins.semantics) if taken.value else []
            out.append(dict(thread=thread.value, pc=16 * index.value, text=ins.decoded.text,
                            writes={f"{file}{n}": values[j] for j, (file, n) in enumerate(dests)}))
        return out

    def run(self, request, workers=None, step_lane=None, block_ids=None, run_args=None):
        """The response to a kernel request; raises with the scheduler's message on failure."""
        kernel = request["kernel"]; code, base, count, block, max_steps = schedule.launch(kernel)
        metadata_key = assertion_key(request)
        if not step_lane and metadata_key != self.assertions:
            return compiled(self.arch, code, base, self.fp, metadata_key).run(request, workers, step_lane, block_ids, run_args)
        name, out = kernel.get("name"), request["output"]
        scope, reverse = schedule.options(kernel)
        interacting = scope != "thread"
        size, stride, address = int(out.get("size", 4)), int(out.get("stride", 4)), int(out["address"])
        traced = int(kernel.get("trace_threads", 1)) if kernel.get("trace") else 0
        sr = ir.load(self.arch).enums["SpecialRegister"]
        grid, dims, _ = launch.geometry(count, kernel.get("block", block), kernel.get("grid"))
        cluster = launch.cluster_dimensions(self.arch, kernel.get("cluster"), grid, dims, count, scope)
        indices = lambda name: (ctypes.c_uint32 * 3)(*(sr[f"SR_{name}.{axis}"] for axis in "XYZ"))
        named = kernel.get("registers", {})
        seeds = (Seed * max(len(named), 1))(*(Seed(*location(self.arch, k), v) for k, v in named.items()))
        regions = [(m["space"], int(m["address"]), bytes.fromhex(m["hex"])) for m in request.get("memory", [])] + [("ram", base, code)]
        image, env = self.memory(regions), machine.environment(request.get("context", {}))
        unit = block if interacting else 1   # chunks hold whole blocks
        units = -(-count // unit); work = units * (block if interacting else 1)
        chunks = max(1, min(units, work // 1024, 4 * (workers or os.cpu_count() or 1)))
        if scope == "launch" or step_lane: chunks = 1
        bounds = [(min(count, unit * (units * i // chunks)), min(count, unit * (units * (i + 1) // chunks))) for i in range(chunks)]

        def part(span, max_total=UNLIMITED):
            first, last = span
            outputs, visited, result = (ctypes.c_uint8 * ((last - first) * size or 1))(), (ctypes.c_uint8 * (len(code) // 16))(), Result()
            trace = self.lib.sass_trace_new() if traced else None
            run = Launch(first, last, block, max_steps, traced, image, seeds, len(named),
                            (ctypes.c_uint32 * 3)(*dims), (ctypes.c_uint32 * 3)(*grid),
                            (ctypes.c_uint32 * 3)(*(cluster or ())), indices("TID"), indices("CTAID"), sr["SR_LANEID"], {"thread": 0, "block": 1, "launch": 2}[scope], int(reverse), kernel.get("register_count", 0),
                            ctypes.pointer(env), count, address, size, stride, outputs, visited, trace, step_lane or Step(), max_total)
            self.lib.sass_run(ctypes.byref(run), ctypes.byref(result), *(self.run_args if run_args is None else run_args))
            return result, bytes(outputs)[:(last - first) * size], bytes(visited), trace

        parts = []
        try:
            if block_ids is not None:
                if not (step_lane or getattr(self, "block_selection", False)) or size or traced or scope != "launch":
                    raise ValueError("block selection requires a launch-scoped executor with no outputs or trace")
                steps, visited, max_total = 0, set(), int(kernel.get("max_total_steps", UNLIMITED))
                for j in block_ids:
                    result, _, flags, _ = part((j * block, (j + 1) * block), max_total - steps)
                    if result.outcome != DONE: raise RuntimeError(self.message(result, name, max_steps, max_total))
                    steps += result.steps
                    visited.update(16 * i for i, flag in enumerate(flags) if flag)
                return dict(outputs=[], threads=len(block_ids) * block, steps=steps, visited=sorted(visited), exit="EXIT")
            if chunks == 1: parts = [part(bounds[0])]
            else:
                with ThreadPoolExecutor(workers or os.cpu_count()) as pool: parts = list(pool.map(part, bounds))
            if failed := [r for r, _, _, _ in parts if r.outcome != DONE]:
                raise RuntimeError(self.message(min(failed, key=lambda r: r.group), name, max_steps))
            data = b"".join(o for _, o, _, _ in parts)
            visited = sorted(16 * i for i in range(len(code) // 16) if any(v[i] for _, _, v, _ in parts))
            response = dict(outputs=[data[i * size:(i + 1) * size].hex() for i in range(count)] if size else [""] * count, threads=count,
                            steps=sum(r.steps for r, _, _, _ in parts), visited=visited, exit="EXIT")
            if traced: response["trace"] = [s for _, _, _, t in parts for s in self.steps(t)]
            return response
        finally:
            self.free(image)
            for *_, t in parts:
                if t: self.lib.sass_trace_free(t)


@cache
def compiled(arch, code, base, fp, assertions=()): return Kernel(arch, code, base, fp, assertions=assertions)


def assertion_key(request):
    return tuple(tuple(map(int, values)) for values in request["kernel"].get("assertions", ()))


def key(request, arch, fp):
    kernel = request["kernel"]
    return arch, bytes.fromhex(kernel["code"]), int(kernel.get("address", 0x100000)), fp, assertion_key(request)


def run_kernel(request, arch, fp="exact"):
    """`schedule.run_kernel`'s response from the native emulator; a failure is {error}."""
    try: return compiled(*key(request, arch, fp)).run(request)
    except Exception as error: return {"error": str(error)}


def emulate_sharded(batches, workers=None):
    """`sass.ghidra_bridge.emulate_sharded`'s contract: the distinct kernels compile in parallel (the
    compiler runs outside the GIL), then each request runs its threads in parallel."""
    kernels = {key(r, arch, fp) for arch, fp, requests in batches.values() for r in requests}
    with ThreadPoolExecutor(workers or os.cpu_count()) as pool: list(pool.map(lambda k: compiled(*k), kernels))
    return {name: [run_kernel(r, arch, fp) for r in requests] for name, (arch, fp, requests) in batches.items()}
