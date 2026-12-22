extern "C" __global__ void grid_trigger(const unsigned *input, unsigned *output) {
  unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  output[index] = input[3 * index];
}
