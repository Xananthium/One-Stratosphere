#pragma once

#include <cstddef>
#include <cstdint>

// Little endian. V1 fixes the geometry, the lane order and both planes.
// The file stores a shared float center, then two sets of half transforms,
// 128-bit sign tiles (tile-major), and (scale, offset) float pairs.
namespace strata::kernels::q6_lookup {
constexpr int width = 2560, vocab = 248320, rank = 1024, keep = 2048;
constexpr size_t raw_bytes = size_t(vocab) * (width / 256) * 210;
constexpr size_t transform_bytes = width * rank * 2;
constexpr size_t sign_bytes = vocab * (rank / 8);
constexpr size_t row_bytes = vocab * 2 * sizeof(float);
constexpr size_t plane_bytes = transform_bytes + sign_bytes + row_bytes;
constexpr size_t payload_bytes = width * sizeof(float) + 2 * plane_bytes;
struct Header {
    char magic[8] = "Q6DUAL1";
    uint64_t weights = 0;
    uint64_t payload = 0;
};
static_assert(sizeof(Header) == 24);

// FNV-1a catches an accidental table mix-up or a different quantization.
// Only use locally trusted packs.
inline uint64_t fingerprint(const void* data, size_t size) {
    auto p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < size; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}
}  // namespace strata::kernels::q6_lookup

namespace strata::kernels {
struct BatchSampleRow;
namespace q6_lookup {
struct Workspace;
// The head owns the immutable device pack. Each verifier owns one workspace.
void* upload(const char* path, const void* raw_head);
Workspace* create(void* stream);
void destroy(Workspace* w);
void set_bias(Workspace* w, bool any, void* stream);
void report(Workspace* w, int device);
void run(Workspace* w, const void* pack, const void* weights, const void* q8, float* logits,
         int cols, const BatchSampleRow* rows, void* stream);
void gather(const void* weights, const void* q8, const int* ids, float* logits, int cols,
            const BatchSampleRow* rows, const int* any_bias, unsigned long long* counts, void* stream);
}  // namespace q6_lookup
}  // namespace strata::kernels
