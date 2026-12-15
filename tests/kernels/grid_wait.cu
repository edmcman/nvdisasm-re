extern "C" __global__ void grid_wait(const unsigned *input, unsigned *output) {
  unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  output[index] = input[3 * index];
}
