// Launch metadata probe (docs/launch-config.md). Built for sm_90 by:
//   nvcc -arch=sm_90 -ptx bounds.cu -o bounds.ptx
//   sed -i '/\.entry required(/,/^{/ s/^{/.reqntid 32, 4, 2\n{/' bounds.ptx
//   ptxas -arch=sm_90 bounds.ptx -o bounds.cubin
extern "C" __global__ void __launch_bounds__(256) bounded(float *out) {
    out[blockIdx.x * 256 + threadIdx.x] = 1.0f;
}

extern "C" __global__ void required(float *out) {
    out[threadIdx.x + 32 * (threadIdx.y + 4 * threadIdx.z)] = 2.0f;
}

extern "C" __global__ void shared(float *out) {
    __shared__ float tile[128];
    tile[threadIdx.x] = out[threadIdx.x];
    __syncthreads();
    out[threadIdx.x] = tile[127 - threadIdx.x];
}

extern "C" __global__ void deep(float *out) {
    out[blockIdx.z * 65536 + blockIdx.y * 256 + threadIdx.x] = 3.0f;
}

extern "C" __global__ void __cluster_dims__(2, 1, 1) clustered(float *out) {
    out[blockIdx.x * blockDim.x + threadIdx.x] = 4.0f;
}
