// Standalone CUDA graph regression. Link with verify_kernels.cu and build
// both translation units with STRATA_VERIFY_MAX_T=16 for all widths.
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
namespace k = strata::kernels;
constexpr int K = 10, experts = 512, rows = k::kVerifyMaxT, cap = rows * K;
constexpr int ptr_off = (6 + 3 * cap) & ~1;
constexpr int words = ptr_off + 5 * cap + 160;
static_assert(k::kSkippedGpuRoute == 0xfffe);

struct Data {
    int32_t ids[cap], resident[experts], kind[cap + 2], share;
    int mask[rows];
    const uint8_t* borrowed[experts];
    uint8_t arena[2 * experts];
    int32_t plan[words];
    uint16_t history[cap + 1];  // include a canary after the widest window
};

void check(cudaError_t error, int line) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "exit routes line %d: %s\n", line, cudaGetErrorString(error));
    std::exit(2);
}
#define CUDA_OK(call) check((call), __LINE__)

enum Mode { masked, ordinary, mixed };

// Independent serial reference. Order by the first *live* occurrence and
// scan the original route indices again to form each compact group.
void reference(Data& ref, const uint8_t* arena, int n, Mode mode) {
    bool seen[experts] = {};
    auto live = [&](int i) { return mode != masked || !ref.mask[i / K]; };
    int32_t* start = ref.plan + 4;
    int32_t* dst = start + cap + 1;
    int32_t* tok = dst + cap;
    int groups = 0, entries = 0;
    for (int i = 0; i < n; ++i) {
        if (!live(i)) {
            ref.history[i] = 0xfffe;
            continue;
        }
        const int e = ref.ids[i];
        const bool valid = e >= 0 && e < experts;
        const uint8_t* p = !valid ? nullptr : ref.resident[e] >= 0
            ? arena + ref.resident[e] : ref.borrowed[e];
        if (mode != mixed) ref.history[i] = p ? uint16_t(e) : UINT16_MAX;
        else ref.kind[2 + i] = 0;  // mixed control contains only resident experts
        if (!p || seen[e]) continue;
        seen[e] = true;
        std::memcpy(ref.plan + ptr_off + 2 * groups, &p, sizeof(p));
        start[groups++] = entries;
        for (int j = i; j < n; ++j) {
            if (!live(j) || ref.ids[j] != e) continue;
            dst[entries] = j;
            tok[entries++] = j / K;
        }
    }
    ref.plan[0] = groups;
    ref.plan[1] = start[groups] = ref.plan[ptr_off + 4 * cap] = entries;
    ref.plan[2] = 0;
    if (mode == mixed) ref.kind[0] = ref.kind[1] = 0;
}

template<class T, size_t N>
void compare(const T (&actual)[N], const T (&expected)[N], const char* name, int width, Mode mode, int pass) {
    for (size_t i = 0; i < N; ++i) {
        if (actual[i] == expected[i]) continue;
        std::fprintf(stderr, "width=%d mode=%d pass=%d %s[%zu] got %d expected %d\n",
                     width, int(mode), pass, name, i, int(actual[i]), int(expected[i]));
        std::exit(1);
    }
}
}  // namespace

int main() {
    Data* d = nullptr;
    cudaStream_t stream;
    CUDA_OK(cudaMalloc(&d, sizeof(Data)));
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int count = 0;
    for (int width = 1; width <= rows; ++width) {
        const int n = width * K;
        for (Mode mode : {masked, ordinary, mixed}) {
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            k::mapped_plan(d->ids, n, K, d->resident, experts, d->arena, nullptr, 1, d->plan, cap,
                           nullptr, &d->share, 0, false, 0, d->kind, stream, d->borrowed,
                           mode == mixed ? nullptr : d->history, mode == ordinary ? nullptr : d->mask);
            CUDA_OK(cudaStreamEndCapture(stream, &graph));
            CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int pass = 0; pass < 9; ++pass) {
                Data in{}, out{};
                std::memset(in.plan, 0xab, sizeof(in.plan));
                std::memset(in.history, 0xab, sizeof(in.history));
                std::memset(in.kind, 0xab, sizeof(in.kind));
                for (int e = 0; e < experts; ++e) {
                    // Change residency on every replay without recapturing.
                    const bool primary = (e + pass) % 2 == 0;
                    in.resident[e] = primary ? experts - 1 - e : -1;
                    if (!primary) in.borrowed[e] = d->arena + experts + e;
                }
                for (int t = 0; t < width; ++t) {
                    if (pass == 1) in.mask[t] = 1;
                    if (pass == 2 || pass == 5) in.mask[t] = t % 2 == 0 ? -3 : 0;
                    if (pass == 3) in.mask[t] = t % 2;
                    if (pass == 4) in.mask[t] = t != width - 1;
                    if (pass == 7) in.mask[t] = t == 0 || t == width - 1;
                }
                for (int i = 0; i < n; ++i)
                    in.ids[i] = pass == 4 ? 3 : pass == 8 ? i : (i * 7 + i / K) % 13;
                if (mode != mixed && (pass == 5 || pass == 6)) {
                    in.ids[0] = -1;
                    in.ids[1] = experts;
                    in.ids[n - 2] = INT32_MAX;
                    in.ids[n - 1] = experts - 1;
                    in.resident[experts - 1] = -1;
                    in.borrowed[experts - 1] = nullptr;
                }
                CUDA_OK(cudaMemcpyAsync(d, &in, sizeof(in), cudaMemcpyHostToDevice, stream));
                CUDA_OK(cudaGraphLaunch(exec, stream));
                CUDA_OK(cudaMemcpyAsync(&out, d, sizeof(out), cudaMemcpyDeviceToHost, stream));
                CUDA_OK(cudaStreamSynchronize(stream));
                reference(in, d->arena, n, mode);
                compare(out.plan, in.plan, "plan", width, mode, pass);
                compare(out.history, in.history, "history", width, mode, pass);
                compare(out.kind, in.kind, "kind", width, mode, pass);
                ++count;
            }
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(graph));
        }
    }
    CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(d));
    std::printf("exit routes: %d graph replays passed at widths 1..%d\n", count, rows);
}
