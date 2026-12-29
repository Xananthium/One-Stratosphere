#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030 && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL) && !defined(STRATA_GPU_METAL)
#define STRATA_CUDA_DRAFT_EXIT 1
namespace strata::kernels {

struct DraftProgress;

// Begin capturing the body of an IF node. The caller ends stream capture,
// then instantiates and destroys the parent rather than its borrowed body.
cudaError_t begin_draft_step(cudaStream_t stream, const float* confidence, const int32_t* threshold_bits,
                            cudaGraph_t& parent, const DraftProgress* draft = nullptr, int step = 0);

}  // namespace strata::kernels
#endif
