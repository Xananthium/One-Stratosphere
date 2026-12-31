#pragma once

#include <cuda_runtime.h>
#include <stdexcept>
#include "strata/kernels/exit_layout.hpp"

namespace strata::kernels::exit_learner {

// An ordered stream owns this layer. One lane owns a coordinate across the
// entire window. A skipped row never reads any of its uninitialized parts,
// and a later expert evaluation cannot affect an earlier prediction.
static __global__ void response_kernel(Response* state, const float* mixed, float* parts,
                                       const float* weights, const int* skipped, int n) {
    constexpr int ranks = 10;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= Width) return;
    double count = state->count[d], mx = state->mean_x[d], my = state->mean_y[d];
    double xx = state->xx[d], xy = state->xy[d];
    for (int t = 0; t < n; ++t) {
        const float* w = weights + t * ranks;
        float* p = parts + t * ranks * Width + d;
        const double x = mixed[t * Width + d];
        if (skipped && skipped[t]) {
            // Shrink the centered intercept and slope toward zero with two
            // observations' worth of penalty at this coordinate's RMS scale.
            float mass = w[0];
#pragma unroll
            for (int j = 1; j < ranks; ++j) mass += w[j];
            float value = 0.f;
            if (count > 0 && isfinite(x) && isfinite(mass) && mass != 0.f) {
                const double power = xx / count + mx * mx;
                const double slope = xy / (xx + 2. * fmax(power, 1.e-6));
                const double center = my * count / (count + 2.);
                const float part = float((center + slope * (x - mx)) / mass);
                if (isfinite(part)) value = part;
            }
#pragma unroll
            for (int j = 0; j < ranks; ++j) p[j * Width] = value;
        } else {
            // Match native_moe's ordered routed sum. The shared expert is
            // neither a training target nor a replacement and is added later.
            float y = p[0] * w[0];
#pragma unroll
            for (int j = 1; j < ranks; ++j) y = fmaf(p[j * Width], w[j], y);
            if (!isfinite(x) || !isfinite(y)) continue;
            const double dx = x - mx;
            const double inv = 1. / ++count;
            mx += dx * inv;
            my += (y - my) * inv;
            xx += dx * (x - mx);
            xy += dx * (y - my);
        }
    }
    state->count[d] = count;
    state->mean_x[d] = mx;
    state->mean_y[d] = my;
    state->xx[d] = xx;
    state->xy[d] = xy;
}

inline void respond(Response* state, const float* mixed, float* parts, const float* weights,
                    const int* skipped, int n, cudaStream_t s) {
    if (n == 0) return;
    if (n < 0 || n > MaxRows || !state || !mixed || !parts || !weights)
        throw std::invalid_argument("exit response: invalid window or buffers");
    response_kernel<<<(Width + 31) / 32, 32, 0, s>>>(state, mixed, parts, weights, skipped, n);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

} // namespace strata::kernels::exit_learner
