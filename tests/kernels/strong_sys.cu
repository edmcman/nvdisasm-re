#include <stdint.h>

#if defined(SASS_TEST_CLUSTER)
#define SINGLE_CTA_CLUSTER __cluster_dims__(1, 1, 1)
#else
#define SINGLE_CTA_CLUSTER
#endif

template <bool SameBlock, bool Acquire>
__device__ void handoff(uint32_t *buffer, uint32_t *output, unsigned producer) {
    const unsigned index = SameBlock ? threadIdx.x : blockIdx.x;
    if (SameBlock && index != 0 && index != 32) {
        output[index] = 0;
        return;
    }
    if (index == producer) {
        buffer[0] = 0x12345678;
        if (SameBlock)
            asm volatile("st.release.cta.global.u32 [%0], 1;" :: "l"(buffer + 1) : "memory");
        else
            asm volatile("st.release.gpu.global.u32 [%0], 1;" :: "l"(buffer + 1) : "memory");
        output[index] = 0x12345678;
        return;
    }
    for (int attempt = 0; attempt < 16384; ++attempt) {
        uint32_t flag;
        if (Acquire)
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flag) : "l"(buffer + 1) : "memory");
        else
            asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(flag) : "l"(buffer + 1) : "memory");
        if (flag) {
            output[index] = Acquire ? buffer[0] : flag;
            return;
        }
    }
    output[index] = 0xdeadbeef;
}

extern "C" __global__ void sys_cta(uint32_t *buffer, uint32_t *output, unsigned producer) {
    handoff<true, true>(buffer, output, producer);
}

extern "C" __global__ void SINGLE_CTA_CLUSTER sys_gpu(uint32_t *buffer, uint32_t *output, unsigned producer) {
    handoff<false, true>(buffer, output, producer);
}

extern "C" __global__ void SINGLE_CTA_CLUSTER sys_relaxed(uint32_t *buffer, uint32_t *output, unsigned producer) {
    handoff<false, false>(buffer, output, producer);
}
