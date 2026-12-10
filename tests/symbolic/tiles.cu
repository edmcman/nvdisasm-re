struct Gemm {
    float *out;
    const float *a, *b;
    int m, n, k;
};

extern "C" __global__ void tiled_gemm(Gemm p) {
    __shared__ float a[16][16], b[16][16];
    int x = threadIdx.x, y = threadIdx.y;
    int row = 16 * blockIdx.x + x, col = 16 * blockIdx.y + y;
    float sum = 0;
    for (int t = 0; t < (p.k + 15) / 16; ++t) {
        int ak = 16 * t + y, bk = 16 * t + x;
        a[x][y] = row < p.m && ak < p.k ? p.a[row + ak * p.m] : 0;
        b[x][y] = bk < p.k && col < p.n ? p.b[bk + col * p.k] : 0;
        __syncthreads();
        for (int i = 0; i < 16; ++i) sum += a[x][i] * b[i][y];
        __syncthreads();
    }
    if (row < p.m && col < p.n) p.out[row + col * p.m] = sum;
}

extern "C" __global__ void tile_copy(const float *in, float *out, int w, int h) {
    __shared__ float tile[8][8];
    int x = blockIdx.x * 8 + threadIdx.x, y = blockIdx.y * 8 + threadIdx.y;
    if (x < w && y < h) tile[threadIdx.y][threadIdx.x] = in[y * w + x];
    __syncthreads();
    if (x < w && y < h) out[y * w + x] = tile[threadIdx.y][threadIdx.x];
}
