
#ifdef __CUDACC_RTC__
  #include <cuda/std/cstdint>
  using cuda::std::uint8_t;
  using cuda::std::uint16_t;
  using cuda::std::uint32_t;
  using cuda::std::uint64_t;
  using cuda::std::int8_t;
  using cuda::std::int16_t;
  using cuda::std::int32_t;
  using cuda::std::int64_t;

  #include <cuda/std/type_traits>
  namespace std {
    using cuda::std::is_same;
    using cuda::std::is_same_v;
    using cuda::std::is_integral;
    using cuda::std::is_signed;
    using cuda::std::is_unsigned;
    using cuda::std::is_floating_point;
    using cuda::std::enable_if;
    using cuda::std::conditional;
  }

  // NVRTC uses asm/volatile instead of __asm__/__volatile__ (gcc extension).
  #ifndef __asm__
  #define __asm__ asm
  #endif
  #ifndef __volatile__
  #define __volatile__ volatile
  #endif
#else
  #include <cstdint>
  #include <type_traits>
  #include <cuda.h>
#endif

#if (((__CUDACC_VER_MAJOR__ == 11) && (__CUDACC_VER_MINOR__ >= 4)) || \
     (__CUDACC_VER_MAJOR__ > 11))
#define TVM_ENABLE_L2_PREFETCH 1
#else
#define TVM_ENABLE_L2_PREFETCH 0
#endif

#ifdef _WIN32
  using uint = unsigned int;
  using uchar = unsigned char;
  using ushort = unsigned short;
  using int64_t = long long;
  using uint64_t = unsigned long long;
#else
  #define uint unsigned int
  #define uchar unsigned char
  #define ushort unsigned short
#endif
extern "C" __global__ void __launch_bounds__(1024) add_kernel(float* __restrict__ B_ptr, float* __restrict__ T_add_ptr, float* __restrict__ lv1_ptr);
extern "C" __global__ void __launch_bounds__(1024) matmul_kernel(float* __restrict__ input0_ptr, float* __restrict__ lv_ptr, float* __restrict__ matmul_ptr);
extern "C" __global__ void __launch_bounds__(1024) transpose_kernel(float* __restrict__ A_ptr, float* __restrict__ T_transpose_ptr);
extern "C" __global__ void __launch_bounds__(1024) add_kernel(float* __restrict__ B_ptr, float* __restrict__ T_add_ptr, float* __restrict__ lv1_ptr) {
  if (((int)threadIdx.x) < 256) {
    T_add_ptr[((int)threadIdx.x)] = (lv1_ptr[((int)threadIdx.x)] + B_ptr[((int)threadIdx.x)]);
  }
}

extern "C" __global__ void __launch_bounds__(1024) matmul_kernel(float* __restrict__ input0_ptr, float* __restrict__ lv_ptr, float* __restrict__ matmul_ptr) {
  if (((int)threadIdx.x) < 256) {
    matmul_ptr[((int)threadIdx.x)] = 0x0p+0f/*0.000000e+00*/;
  }
  for (int ax1 = 0; ax1 < 64; ++ax1) {
    if (((int)threadIdx.x) < 256) {
      matmul_ptr[((int)threadIdx.x)] = (matmul_ptr[((int)threadIdx.x)] + (input0_ptr[ax1] * lv_ptr[((ax1 * 256) + ((int)threadIdx.x))]));
    }
  }
}

extern "C" __global__ void __launch_bounds__(1024) transpose_kernel(float* __restrict__ A_ptr, float* __restrict__ T_transpose_ptr) {
  T_transpose_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = A_ptr[((((((int)threadIdx.x) & 255) * 64) + (((int)blockIdx.x) * 4)) + (((int)threadIdx.x) >> 8))];
}

