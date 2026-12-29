#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::kernels {
namespace {

// Use PRMT directly for 3-bit selectors (no extra 0x7777 mask) and for sign replication.
__device__ __forceinline__ uint32_t nib_prmt(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
#else
    return __byte_perm(a, b, sel);
#endif
}

#if !defined(__HIPCC__)
// Four IQ4_NL values in storage order. Bias the two halves of kvalues_iq4nl
// so PRMT sign-extends the unselected entry to 0x00 or 0xff.
// A low code gives (byte - 127) + 255, a high code 0 + (byte + 128).
// Subtracting 128 leaves every byte in 0..255 with no carry between bytes.
__device__ __forceinline__ int iq4_values(uint32_t q) {
    const uint32_t lo = nib_prmt(0xbfad9881u - 0x7f7f7f7fu, 0xf6eaddcfu - 0x7f7f7f7fu, q);
    const uint32_t hi = nib_prmt(0x26190d01u + 0x80808080u, 0x71594535u + 0x80808080u, q ^ 0x8888u);
    return lo + hi - 0x80808080u;
}
#endif

}  // namespace
}  // namespace strata::kernels
