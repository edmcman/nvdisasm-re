"""Inline discovery instrumentation on the native kernel scheduler."""
import ctypes, json
from collections import Counter
from functools import cache
from math import prod
from sass.emulate import codegen, discovery_dependencies, discovery_instrument, discovery_trace, kernel


ABI = r'''
extern "C" {
sass::discovery::State *sass_discovery_new(const char *seed, uint64_t limit, uint32_t pattern, bool generate, bool tracking) {
  auto *state = new sass::discovery::State(seed,limit,pattern,generate);
  state->tracking = tracking;
  return state;
}
void sass_discovery_free(sass::discovery::State *state) { delete state; }
void sass_discovery_region(sass::discovery::State *state, uint64_t start, uint64_t stop) {
  state->regions.emplace_back(start,stop);
}
void sass_discovery_seed(sass::discovery::State *state, uint64_t address, const uint8_t *data, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    const uint64_t a = address+i;
    state->pages[a>>8].initialized[a&255] = true;
    state->memory.write(sass::Ram,a,data[i]);
  }
}
size_t sass_discovery_bytes(const sass::discovery::State *state, sass::discovery::Byte *out, size_t size) {
  auto bytes = state->bytes();
  if (size >= bytes.size()) std::copy(bytes.begin(),bytes.end(),out);
  return bytes.size();
}
struct DiscoveryBranch { uint64_t pc; uint32_t position, taken; uint64_t count; };
size_t sass_discovery_branches(const sass::discovery::State *state, DiscoveryBranch *out, size_t size) {
  if (size >= state->branches.size()) {
    size_t i = 0;
    for (const auto &[key,count] : state->branches) {
      const auto &[pc,position,taken] = key;
      out[i++] = {pc,position,uint32_t(taken),count};
    }
  }
  return state->branches.size();
}
void sass_discovery_stats(const sass::discovery::State *state, uint64_t *out) {
  out[0] = state->used; out[1] = state->accesses; out[2] = state->branches.size();
}
void sass_discovery_parameter(sass::discovery::State *state, uint64_t address, uint32_t index, uint32_t offset) {
  auto &d = state->dependencies;
  d.parameters[address] = d.pool.source({0,index,offset,offset+1});
}
void sass_discovery_repair(sass::discovery::State *state, uint32_t offset, uint32_t width, uint32_t size,
    uint64_t base, uint64_t low, uint64_t high) {
  state->repairs.push_back({offset,width,size,base,sass::u128(low)|(sass::u128(high)<<64),{}});
}
void sass_discovery_repair_source(sass::discovery::State *state, uint32_t kind, uint64_t index, uint64_t start, uint64_t stop) {
  state->repairs.back().group.push_back({kind,index,start,stop});
}
const char *sass_discovery_dependencies(sass::discovery::State *state) {
  state->report = state->dependencies.json();
  return state->report.c_str();
}
uint32_t sass_run(const sass::Launch *launch, sass::Result *result, sass::discovery::State *state) {
  auto *previous = sass::discovery::current;
  sass::discovery::current = state;
  if (state->tracking) {
    auto &d = state->dependencies;
    d.compact();
    for (int i = 0; i < 3; ++i) {
      d.tid[i] = launch->tid[i]; d.ctaid[i] = launch->ctaid[i];
      d.block[i] = launch->block_dims[i]; d.grid[i] = launch->grid_dims[i];
      d.thread_registers.insert(launch->tid[i]); d.thread_registers.insert(launch->ctaid[i]);
    }
  }
  const uint32_t outcome = sass_run_memory(launch,result,&state->memory);
  sass::discovery::current = previous;
  return outcome;
}
}
'''


class Byte(ctypes.Structure):
    _fields_ = [("address", ctypes.c_uint64), *((n, ctypes.c_uint8) for n in ("initial", "final", "flags"))]


class Branch(ctypes.Structure):
    _fields_ = [("pc", ctypes.c_uint64), ("position", ctypes.c_uint32), ("taken", ctypes.c_uint32), ("count", ctypes.c_uint64)]


class Program(kernel.Kernel):
    block_selection = True

    def __init__(self, arch, code, base, provenance, fusion):
        hooks = discovery_instrument.Provenance() if provenance else discovery_instrument.Accesses()
        source, self.instructions = codegen.kernel(arch, code, base, instrumentation=hooks, fusion=fusion)
        self.initialize(source.replace('uint32_t sass_run(', 'uint32_t sass_native_run(') + ABI,
                        arch, code, base, ctypes.c_void_p())
        lib = self.lib
        lib.sass_discovery_new.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_bool, ctypes.c_bool]
        lib.sass_discovery_new.restype = ctypes.c_void_p
        lib.sass_discovery_free.argtypes = [ctypes.c_void_p]
        lib.sass_discovery_region.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
        lib.sass_discovery_seed.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t]
        lib.sass_discovery_bytes.argtypes = [ctypes.c_void_p, ctypes.POINTER(Byte), ctypes.c_size_t]
        lib.sass_discovery_bytes.restype = ctypes.c_size_t
        lib.sass_discovery_branches.argtypes = [ctypes.c_void_p, ctypes.POINTER(Branch), ctypes.c_size_t]
        lib.sass_discovery_branches.restype = ctypes.c_size_t
        lib.sass_discovery_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        lib.sass_discovery_parameter.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32]
        lib.sass_discovery_repair.argtypes = [ctypes.c_void_p, *([ctypes.c_uint32] * 3), *([ctypes.c_uint64] * 3)]
        lib.sass_discovery_repair_source.argtypes = [ctypes.c_void_p, ctypes.c_uint32, *([ctypes.c_uint64] * 3)]
        lib.sass_discovery_dependencies.argtypes = [ctypes.c_void_p]
        lib.sass_discovery_dependencies.restype = ctypes.c_char_p

    def execute(self, image, request, case, trace):
        generate = trace.generate
        if not isinstance(trace.limit, int) or trace.limit >= 1 << 64:
            raise ValueError('native discovery requires a 64-bit integer memory budget')
        state = self.lib.sass_discovery_new(str(case.seed).encode(), trace.limit,
                                           ('small', 'random', 'boundary').index(generate.pattern) if generate else 0,
                                           generate is not None, trace.tracking)
        try:
            if trace.tracking:
                for i, p in enumerate(image['parameters']):
                    for j in range(p['size']):
                        self.lib.sass_discovery_parameter(state, image['parameter_base']+p['offset']+j, i, j)
            for repair in getattr(generate, 'repairs', ()):
                self.lib.sass_discovery_repair(state, repair.offset, repair.width, repair.size, repair.base,
                                               repair.value & ((1<<64)-1), repair.value>>64)
                for source in repair.group:
                    self.lib.sass_discovery_repair_source(state, ('arg', 'mem').index(source.kind), source.index, source.start, source.stop)
            for lo, hi in trace.regions:
                # ctypes cannot represent the exclusive end of the 64-bit address space.
                if hi == 1 << 64: raise ValueError('native discovery cannot represent allocation end')
                self.lib.sass_discovery_region(state, lo, hi)
            for region in case.memory:
                if region['space'] != 'ram': raise ValueError('native discovery requires global initial memory')
                data = bytes.fromhex(region['hex'])
                self.lib.sass_discovery_seed(state, region['address'], data, len(data))
            try:
                result = self.run(request, block_ids=case.blocks(), run_args=(state,))
            finally:
                if trace.tracking: dependencies(self.lib.sass_discovery_dependencies(state), trace, self.base)
            records = (Byte * self.lib.sass_discovery_bytes(state, None, 0))()
            self.lib.sass_discovery_bytes(state, records, len(records))
            stats = (ctypes.c_uint64 * 3)()
            self.lib.sass_discovery_stats(state, stats)
            trace.used, trace.accesses = stats[:2]
            branches = (Branch * stats[2])()
            self.lib.sass_discovery_branches(state, branches, len(branches))
            trace.branches = Counter({(b.pc-self.base, b.position, bool(b.taken)): b.count for b in branches})
            trace.initial = {r.address: r.initial for r in records if r.flags & 1}
            trace.reads = {r.address for r in records if r.flags & 2}
            trace.writes = {r.address for r in records if r.flags & 4}
            return result, {r.address: r.final for r in records if r.flags & 4}
        finally:
            self.lib.sass_discovery_free(state)


@cache
def compiled(arch, code, base, provenance, fusion): return Program(arch, code, base, provenance, fusion)


def execute(image, request, case, trace):
    return compiled(image['arch'], image['code'], int(request['kernel'].get('address', 0x100000)), trace.tracking, getattr(trace, 'fusion', False) and not trace.tracking and prod(case.block) <= 32).execute(image, request, case, trace)


def dependencies(data, trace, base):
    report = json.loads(data)
    pool, ids = discovery_dependencies.Pool(), [0]
    for node in report['nodes'][1:]:
        match node:
            case [a, b]: ids.append(pool.union(ids[a], ids[b]))
            case [kind, index, start, stop]:
                ids.append(pool.source(discovery_trace.Source(('arg', 'mem')[kind], index, start, stop)))
    resolve = lambda index: pool.resolve(ids[index])
    trace.addresses, trace.control, trace.stored, failure, decision = map(resolve, report['roots'])
    for index, mask in report['roles']:
        for role, name in enumerate(('address', 'control', 'stored', 'stride', 'offset', 'count')):
            if mask >> role & 1: trace.use(resolve(index), name)
    for index, whole in report['fields']:
        trace.fields.update(s for s in resolve(index) if not whole or s.kind == 'arg' and s.stop-s.start == 8)
    for index in report['widths']:
        trace.widths.update((s.start, s.stop-s.start) for s in resolve(index) if s.kind == 'mem')
    trace.loads = {a: (pc-base, start, size, tuple(sorted(resolve(group))))
                   for a, pc, start, size, group in report['loads']}
    if report['failure_kind']: trace.failure = ('address' if report['failure_kind'] == 1 else 'budget', failure)
    if decision: trace.first_decision = report['first_lane'], decision
