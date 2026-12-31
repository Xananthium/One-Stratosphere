#pragma once

#include <cuda_runtime.h>
#include <stdexcept>
#include "strata/kernels/exit_layout.hpp"

namespace strata::kernels::exit_learner {

constexpr int Warps = Width / 32;
static_assert(Width % 32 == 0);
struct Evidence { float2 partial[MaxRows][Warps]; };

// An ordered stream owns this layer. One lane owns a coordinate across the
// entire window. A skipped row never reads any of its uninitialized parts,
// and a later expert evaluation cannot affect an earlier prediction.
static __global__ void response_kernel(Response* state, Evidence* evidence, const float* mixed,
                                       float* parts, const float* weights, const int* skipped, int n) {
    constexpr int ranks = 10;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= Width) return;
    double count = state->count[d], mx = state->mean_x[d], my = state->mean_y[d];
    double xx = state->xx[d], xy = state->xy[d];
    for (int t = 0; t < n; ++t) {
        const float* w = weights + t * ranks;
        float* p = parts + t * ranks * Width + d;
        const double x = mixed[t * Width + d];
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
        if (skipped[t]) {
#pragma unroll
            for (int j = 0; j < ranks; ++j) p[j * Width] = value;
            continue;
        }
        // Measure the actual candidate before it sees this example. The shared
        // expert is unchanged and cancels in the difference.
        float y = p[0] * w[0], yhat = value * w[0];
#pragma unroll
        for (int j = 1; j < ranks; ++j) {
            y = fmaf(p[j * Width], w[j], y);
            yhat = fmaf(value, w[j], yhat);
        }
        float power = y * y, loss = (y - yhat) * (y - yhat);
#pragma unroll
        for (int j = 16; j; j /= 2) {
            power += __shfl_down_sync(~0u, power, j);
            loss += __shfl_down_sync(~0u, loss, j);
        }
        if (!threadIdx.x) evidence->partial[t][blockIdx.x] = make_float2(power, loss);
        if (!isfinite(x) || !isfinite(y)) continue;
        const double dx = x - mx;
        const double inv = 1. / ++count;
        mx += dx * inv;
        my += (y - my) * inv;
        xx += dx * (x - mx);
        xy += dx * (y - my);
    }
    state->count[d] = count;
    state->mean_x[d] = mx;
    state->mean_y[d] = my;
    state->xx[d] = xx;
    state->xy[d] = xy;
}

inline void respond(Response* state, Evidence* evidence, const float* mixed,
                    float* parts, const float* weights, const int* skipped, int n, cudaStream_t s) {
    if (n == 0) return;
    if (n < 0 || n > MaxRows || !state || !evidence || !skipped || !mixed || !parts || !weights)
        throw std::invalid_argument("exit response: invalid window or buffers");
    response_kernel<<<Warps, 32, 0, s>>>(state, evidence, mixed, parts, weights, skipped, n);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

} // namespace strata::kernels::exit_learner
