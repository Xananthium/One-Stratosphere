#pragma once

#include "strata/core/slot_blocks.hpp"

#include <tuple>

namespace strata::core {

// A second virtual view of the same physical KV pages. Each page lies
// wholly within one plane. Count block IDs from the high end of each plane
// so any loan between the expert and KV frontiers is a contiguous slice.
class KvScratchLayout {
    uint64_t page = 0;
    std::vector<int> before, through;
public:
    uint8_t* base = nullptr;

    // SlotCard orders planes by field, then layer. Ignore partial pages
    // at both ends, including the page shared with the device tables.
    std::vector<uint32_t> build(const SlotBlockPool& pool, int layers, uint64_t page_bytes) {
        *this = {};
        if (!page_bytes || page_bytes % 256 || pool.refs.empty()) return {};
        page = page_bytes;
        std::vector<std::tuple<int, int, uint32_t>> order;
        uint64_t begin = 0;
        for (uint64_t stride : pool.stride) {
            if (!stride) continue;
            for (int layer = 0; layer < layers; ++layer) {
                if (stride > (UINT64_MAX - begin) / pool.refs.size()) return {};
                const uint64_t end = begin + stride * pool.refs.size();
                if (end / page > UINT32_MAX) return {};
                for (uint64_t i = begin / page + (begin % page != 0); i < end / page; ++i) {
                    const uint64_t distance = end - i * page;
                    order.emplace_back(int((distance - page) / stride),
                                       1 + int((distance - 1) / stride), uint32_t(i));
                }
                begin = end;
            }
        }
        std::sort(order.begin(), order.end());
        std::vector<uint32_t> pages;
        int depth = 0;
        for (auto [skip, blocks, index] : order) {
            pages.push_back(index);
            before.push_back(skip);
            // A shorter stride can reach deeper than the following page.
            depth = std::max(depth, blocks);
            through.push_back(depth);
        }
        return pages;
    }

    uint64_t start(int previous) const {
        return page * (std::lower_bound(before.begin(), before.end(), previous) - before.begin());
    }
    uint64_t stop(int limit) const {
        return page * (std::upper_bound(through.begin(), through.end(), limit) - through.begin());
    }
    int blocks(uint64_t end) const { return through[(end - 1) / page]; }
};

} // namespace strata::core
