#pragma once

#include "strata/kernels/q6_lookup.hpp"
#include <type_traits>

namespace strata::kernels::exit_learner {

constexpr int Width = q6_lookup::width, Depths = 24, MaxRows = 16;
using Count = unsigned long long;

// The checkpoint stores this fixed-capacity record per stage. Only the first
// end-first entries in each layer array are active. The record uses little endian.
// Mean squared length of the observed routed writes, per layer. Version 2
// learns reconstruction quality from exact actions instead of a head margin.
struct Test {
    float w[Width], bias;
    double energy, observations;
};
struct Statistics {
    Count rows, proposed, accepted, layer[Depths], adjacent[Depths], histogram[Depths + 1];
};
// One lane owns each coordinate. FP64 lets persistent counts advance past 2^24.
struct Response {
    double count[Width], mean_x[Width], mean_y[Width], xx[Width], xy[Width];
};
struct Parameters {
    Statistics stats;
    Test test[Depths];
    Response response[Depths];
};
static_assert(std::is_trivially_copyable_v<Parameters> && std::is_standard_layout_v<Parameters>);
static_assert(Width == 2560 && sizeof(Count) == 8 && sizeof(Response) == 5 * Width * sizeof(double));
static_assert(sizeof(Statistics) == 608 && sizeof(Test) == 10264 && sizeof(Parameters) == 2704544);

inline uint64_t checkpoint_key(uint64_t gate, const q6_lookup::Header& header, int first, int end) {
    const uint64_t key[] = {2, gate, header.weights, header.payload, uint64_t(first), uint64_t(end)};
    return q6_lookup::fingerprint(key, sizeof(key));
}

} // namespace strata::kernels::exit_learner
