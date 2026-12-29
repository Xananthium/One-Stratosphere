#pragma once

#include "strata/kernels/window_limits.hpp"

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL) && !defined(STRATA_GPU_METAL)
#define STRATA_CUDA_Q6_HEAD 1

namespace strata::kernels {

// Resolve once per verifier stage. NativeDense keeps Q6_K in raw GGUF order.
bool sm86_projection_supported(int device, int n_in);

// On a supported stage, try the exact GDN gate, GDN qkv or QSA q projection. False
// leaves output and scratch untouched. Use 16-byte aligned scratch, disjoint from
// input and output. Each column needs 5,120 bytes at widths 2 to 4 and
// 2,880 bytes (one Q8_1 image) for wider groups.
bool q6_mixer(int type, const void* weights, const void* x_q8_1, void* scratch, float* out,
              int rows, int ncols, void* stream);

// Try raw IQ4_XS on the same shapes. Requires 8-byte aligned weights and
// one Q8_1 image per column at 16-byte aligned scratch disjoint from the
// inputs and output. False leaves both output and scratch untouched.
bool iq4_mixer(int type, const void* weights, const void* x_q8_1, void* scratch, float* out,
               int rows, int ncols, void* stream);

// Raw IQ4_NL, 640 to 2560. Uses the existing Q8_1 input directly, disjoint
// from weights and output. Caller resolves SM86 support before capture.
bool iq4_shared_down(int type, const void* weights, const void* x_q8_1, float* out, int n_in, int n_out,
                     int ncols, void* stream);

// Exact 6144-input, 2560-output Q6_K projection on a supported stage.
// Uses 6912 bytes per column at 16-byte aligned scratch, disjoint from
// x_q8_1 and out. False leaves both output and scratch untouched.
bool q6_output(int type, const void* weights, const void* x_q8_1, void* scratch, float* out,
               int ncols, void* stream);

// Exact SM86 verifier projection of the native 248320 x 2560 Q6_K head.
// Query once at init. GGUF weights support 5..kWindowMaxT columns in exact mode.
bool q6_head_supported(int device, int type, int n_in, int n_out);

enum class Q6HeadLayout { Gguf, Striped, StripedDraft };

// After the draft gathers its original rows, convert a resident matrix in place.
// Returns false without changes when ineligible. A conversion error throws.
bool q6_head_stripe(void* weights, int device, int type, int n_in, int rows, Q6HeadLayout layout);

// Striped targets support 1..kWindowMaxT columns, drafts 1..4. T1 needs no scratch.
// One contiguous native Q8_1 image per column. Scratch is 16-byte aligned,
// at most ncols * n_in floats, disjoint from the input and logits.
void q6_head(const void* weights, const void* x_q8_1, void* scratch, float* logits, int ncols,
             void* stream, Q6HeadLayout layout = Q6HeadLayout::Gguf);

}  // namespace strata::kernels
#else
#define STRATA_CUDA_Q6_HEAD 0
#endif
