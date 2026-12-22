// One-thread blocks; block 0 outlives block 1. Bits of `early` and `repeat` select blocks that trigger.
struct State {
  unsigned prepared, finished;             // producer progress
  unsigned start_prepared, start_finished; // progress seen when the dependent grid starts
  unsigned wait_prepared, wait_finished;   // progress seen after its ACQBULK
  unsigned long long finish_time, start_time, wait_time;
};

static __device__ unsigned long long now() {
  unsigned long long time;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
  return time;
}

static __device__ void spin(unsigned nanoseconds) {
  for (unsigned long long start = now(); now() - start < nanoseconds;);
}

static __device__ void trigger(unsigned enabled) {
  asm volatile("{ .reg .pred p; setp.ne.u32 p, %0, 0; @p griddepcontrol.launch_dependents; }" :: "r"(enabled) : "memory");
}

extern "C" __global__ void producer(State *state, unsigned early, unsigned repeat, unsigned late, unsigned delay) {
  unsigned block = 1u << blockIdx.x;
  trigger(early & block);
  trigger(repeat & block);
  if (blockIdx.x) return;
  spin(delay);
  atomicExch(&state->prepared, 1);
  __threadfence_system();
  trigger(late & block);
  spin(delay);
  state->finish_time = now();
  atomicExch(&state->finished, 1);
}

extern "C" __global__ void producer_without_trigger(State *state, unsigned delay) {
  if (blockIdx.x) return;
  spin(delay);
  atomicExch(&state->prepared, 1);
  spin(delay);
  state->finish_time = now();
  atomicExch(&state->finished, 1);
}

extern "C" __global__ void consumer(State *state) {
  state->start_time = now();
  state->start_finished = atomicAdd(&state->finished, 0);
  state->start_prepared = atomicAdd(&state->prepared, 0);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  state->wait_finished = state->finished;
  state->wait_prepared = state->prepared;
  state->wait_time = now();
}
