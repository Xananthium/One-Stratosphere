#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::core {

// With device offsets, all layouts of n tokens use the same kernels.
// Direct-address attention still captures a launch per contiguous run.
inline std::vector<int> replay_shape(const int* rows, int n, bool variant, bool indexed, bool shared = false) {
    // A single executable can switch its expert nodes between launches.
    if (indexed) return {-1, n, variant && !shared};
    std::vector<int> key;
    key.reserve(n + 2);
    key.push_back(-1);
    int lane = 0;
    for (int i = 0; i < n; ++i) {
        if (i && rows[i] != rows[i-1]) ++lane;
        key.push_back(lane);
    }
    key.push_back(variant);
    return key;
}

// Mapped stages differ only in the expert forward. Save and accepted-prefix
// replay belong to the shape and handoff buffer across both forward variants.
inline std::vector<int> replay_commit_key(std::vector<int> key, int hbase, bool mapped) {
    key.front() = -2 - hbase;
    if (mapped) key.back() = 0;
    return key;
}

} // namespace strata::core
