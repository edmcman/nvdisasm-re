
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
extern "C" __global__ void __launch_bounds__(1024) conv3d_kernel(float* __restrict__ B_ptr, float* __restrict__ conv3d_ncdhw_ptr, float* __restrict__ input0_ptr);
extern "C" __global__ void __launch_bounds__(1024) fused_reshape_add_kernel(float* __restrict__ T_reshape_intermediate_ptr, float* __restrict__ param_0_ptr);
extern "C" __global__ void __launch_bounds__(1024) fused_reshape_add_kernel_1(float* __restrict__ T_add_intermediate_ptr, float* __restrict__ T_reshape_intermediate_ptr, float* __restrict__ lv_ptr);
extern "C" __global__ void __launch_bounds__(1024) conv3d_kernel(float* __restrict__ B_ptr, float* __restrict__ conv3d_ncdhw_ptr, float* __restrict__ input0_ptr) {
  int cse_v2 = ((((int)blockIdx.x) * 1024) + ((int)threadIdx.x));
  conv3d_ncdhw_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = 0x0p+0f/*0.000000e+00*/;
  for (int ax4 = 0; ax4 < 8; ++ax4) {
    for (int ax5 = 0; ax5 < 3; ++ax5) {
      for (int ax6 = 0; ax6 < 3; ++ax6) {
        for (int ax7 = 0; ax7 < 3; ++ax7) {
          int cse_v1 = (((int)blockIdx.x) & 3);
          int cse_v3 = (ax7 + (((int)threadIdx.x) & 15));
          int cse_v4 = (((((int)threadIdx.x) & 255) >> 4) + ax6);
          int cse_v5 = ((((((int)blockIdx.x) & 3) * 4) + (((int)threadIdx.x) >> 8)) + ax5);
          float condval;
          if (((((((1 <= ((((((int)blockIdx.x) & 3) * 4) + (((int)threadIdx.x) >> 8)) + ax5)) && (((((((int)blockIdx.x) & 3) * 4) + (((int)threadIdx.x) >> 8)) + ax5) < 17)) && (1 <= (((((int)threadIdx.x) & 255) >> 4) + ax6))) && ((((((int)threadIdx.x) & 255) >> 4) + ax6) < 17)) && (1 <= (ax7 + (((int)threadIdx.x) & 15)))) && ((ax7 + (((int)threadIdx.x) & 15)) < 17))) {
            condval = input0_ptr[(((((((ax4 * 4096) + ((((int)blockIdx.x) & 3) * 1024)) + (ax5 * 256)) + (ax6 * 16)) + ((int)threadIdx.x)) + ax7) - 273)];
          } else {
            condval = 0x0p+0f/*0.000000e+00*/;
          }
          conv3d_ncdhw_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = (conv3d_ncdhw_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] + (condval * B_ptr[((((((((int)blockIdx.x) >> 2) * 216) + (ax4 * 27)) + (ax5 * 9)) + (ax6 * 3)) + ax7)]));
        }
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(1024) fused_reshape_add_kernel(float* __restrict__ T_reshape_intermediate_ptr, float* __restrict__ param_0_ptr) {
  if (((int)threadIdx.x) < 16) {
    T_reshape_intermediate_ptr[((int)threadIdx.x)] = param_0_ptr[((int)threadIdx.x)];
  }
}

extern "C" __global__ void __launch_bounds__(1024) fused_reshape_add_kernel_1(float* __restrict__ T_add_intermediate_ptr, float* __restrict__ T_reshape_intermediate_ptr, float* __restrict__ lv_ptr) {
  int cse_v1 = ((((int)blockIdx.x) * 1024) + ((int)threadIdx.x));
  T_add_intermediate_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] = (lv_ptr[((((int)blockIdx.x) * 1024) + ((int)threadIdx.x))] + T_reshape_intermediate_ptr[(((int)blockIdx.x) >> 2)]);
}

