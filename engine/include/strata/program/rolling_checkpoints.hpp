#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::program {

// A slot accumulates one prefix chain across many prefill steps and turns.
// A boundary saved in an earlier step is identifiable by the next prompt token.
// Keep the shared root, the deepest progress and the latest message/turn pair
// as space permits. Other entries rotate by depth, including old turn cuts.
template<class Checkpoint, class Recycle>
inline void limit_rolling_checkpoints(std::vector<Checkpoint>& checks, size_t cap,
                                      const std::vector<int32_t>& prompt, int64_t turn, Recycle recycle) {
    if (checks.size() <= cap) return;
    size_t deepest = 0, last = 0, previous = 0;
    for (const auto& c : checks) {
        const size_t n = c.ids.size();
        deepest = std::max(deepest, n);
        if (turn < 0 || n >= prompt.size() || prompt[n] != turn) continue;
        if (n > last) { previous = last; last = n; }
        else if (n < last) previous = std::max(previous, n);
    }
    // A periodic save may precede the first message boundary of a long system prompt.
    const size_t root = last ? size_t(std::find(prompt.begin() + 1, prompt.end(), turn) - prompt.begin()) : 0;
    auto priority = [&](const Checkpoint& c) {
        const size_t n = c.ids.size();
        int rank = 0;
        if (cap > 1 && c.pinned) rank = 4;
        else if (cap > 1 && n == root) rank = 3;
        else if (n == deepest) rank = 2;
        else if (n == last || n == previous) rank = 1;
        return std::pair{rank, n};
    };
    while (checks.size() > cap) {
        auto victim = std::min_element(checks.begin(), checks.end(),
            [&](const auto& a, const auto& b) { return priority(a) < priority(b); });
        recycle(std::move(*victim));
        checks.erase(victim);
    }
}

} // namespace strata::program
