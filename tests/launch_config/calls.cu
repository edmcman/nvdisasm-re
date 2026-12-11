// Helper calls (docs/symbolic.md, Calls). Built for sm_89 by:
//   nvcc -arch=sm_89 -cubin calls.cu -o calls.cubin
// fp32 division, sqrtf and 64-bit division call ptxas's slowpath helpers.
extern "C" __global__ void __launch_bounds__(256) divide(float *out, const float *a, const float *b) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < 1000) out[i] = a[i] / b[i];
}

extern "C" __global__ void __launch_bounds__(128) root(float *out, const float *a) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i < 500) out[i] = sqrtf(a[i]);
}

extern "C" __global__ void __launch_bounds__(64) quotient(long long *out, const long long *a, const long long *b) {
    int i = blockIdx.x * 64 + threadIdx.x;
    if (i < 300) out[i] = a[i] / b[i];
}
