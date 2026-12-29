#pragma once

#include "strata/core/slot_blocks.hpp"
#include "strata/program/batch_read.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::program::slot_kv {

// The running request pays for the positions actually scheduled, including
// lookahead. Full input admission protects an unfinished prefill from churn.
inline int64_t target(int64_t pos, int64_t rows, int64_t context) {
    return std::min(context, pos + std::min(rows, context));
}
inline int64_t reserve(int64_t prompt, int64_t output, int64_t step, int64_t context) {
    return target(prompt, std::min(output, step), context);
}

// A renewable read holds its scratch until every stage drains. Leave a
// block per nominal 4K of input for each decoder, up to its last window.
// This limits the scratch loan only. Blocks are still allocated on demand.
inline int decode_growth(int64_t input, int64_t pos, int64_t backed, int64_t left,
                         int64_t step, int64_t context) {
    using Table = core::SlotBlockTable;
    if (left <= 0 || input <= 0) return 0;
    const auto blocks = (input + kMinPipelineRows - 1) / kMinPipelineRows;
    const auto advance = std::min(left, blocks * Table::cells);
    const auto end = target(pos, advance + step - 1, context);
    return std::max(0, Table::count(end) - Table::count(backed));
}

// Count missing blocks on one card. A resumed read transfers its reservation to
// the destination slot. Already mapped blocks are absent from the free pool.
template <class Slot, class Missing>
int64_t reserved(const std::vector<Slot>& slots, const std::vector<int64_t>& want,
                 int dest, int resumed, Missing missing) {
    int64_t blocks = 0;
    for (int b = 0; b < (int) slots.size(); ++b) {
        const Slot& s = slots[b];
        if (b == dest || (!s.active && !s.read_held && (!s.partial || b == resumed))) continue;
        if (want[b] > 0) blocks += missing(b, want[b]);
    }
    return blocks;
}

}  // namespace strata::program::slot_kv
