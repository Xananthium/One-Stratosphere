#pragma once

#include "strata/core/kv_scratch_layout.hpp"

#include <utility>

namespace strata::core {

// KV owns physical block ids. A block spans every layer's K, V and index
// planes. Pack whole native blobs backwards in those planes, using the
// fewest high block ids first so the most popular weights survive growth.
struct KvExperts {
    struct Plane {
        uint8_t* end;
        uint64_t stride, used = 0;
    };
    struct Copy {
        const uint8_t* src;
        uint8_t* dst;
        uint64_t bytes;
        int index, blocks;
    };
    std::vector<Copy> ordered;
    std::vector<const uint8_t*> pointers;
    size_t live = 0;

    static uint8_t* take(std::vector<Plane>& planes, int capacity, uint64_t bytes, int& blocks) {
        const auto room = (bytes + 255) & ~uint64_t(255);
        Plane* best = nullptr;
        uint64_t depth = uint64_t(capacity) + 1;
        for (auto& p : planes) {
            const auto n = (p.used + room + p.stride - 1) / p.stride;
            if (n < depth) {
                best = &p;
                depth = n;
            }
        }
        if (!best) return nullptr;
        best->used += room;
        blocks = int(depth);
        return best->end - best->used;
    }
    void place(std::vector<Plane>& planes, int capacity, int index, const uint8_t* src, uint64_t bytes) {
        int blocks;
        if (auto* dst = take(planes, capacity, bytes, blocks))
            ordered.push_back({src, dst, bytes, index, blocks});
    }
    void finish(int count) {
        // A smaller blob can finish closer to the end than its predecessor.
        std::stable_sort(ordered.begin(), ordered.end(), [](const Copy& a, const Copy& b) {
            return a.blocks < b.blocks;
        });
        pointers.resize(count);
    }
    int blocks() const { return live ? ordered[live - 1].blocks : 0; }
    // Check the two published maps, including experts which never fit in
    // ordered and permanent slots temporarily lent to the prompt workspace.
    bool covers(const int32_t* base, int64_t begin, int64_t end) const {
        if (!base) return false;
        for (int64_t i = begin; i < end; ++i)
            if (base[i] < 0 && (i >= (int64_t) pointers.size() || !pointers[i])) return false;
        return true;
    }
    // A promotion trades two same-layer experts. Keep the new cold expert
    // in the promoted one's place, even if that space is temporarily KV.
    Copy* exchange(int in, int out, const uint8_t* src) {
        auto it = std::find_if(ordered.begin(), ordered.end(), [in](const Copy& c) { return c.index == in; });
        if (it == ordered.end()) return nullptr;
        it->index = out;
        it->src = src;
        std::swap(pointers[in], pointers[out]);
        return pointers[out] ? &*it : nullptr;
    }
    template<class Upload, class Publish>
    bool resize(SlotBlockPool& pool, int limit, Upload upload, Publish publish) {
        if (ordered.empty()) return true;
        limit = std::min(limit, pool.free_tail(ordered.back().blocks));
        const size_t before = live;
        while (live && blocks() > limit) pointers[ordered[--live].index] = nullptr;
        while (live < ordered.size() && ordered[live].blocks <= limit) {
            const auto& c = ordered[live];
            if (!upload(c)) return false;
            pointers[c.index] = c.dst;
            ++live;
        }
        if (live == before) return true;
        // Complete both the copies and the map update before reusing a block.
        if (!publish()) return false;
        pool.lend(blocks());
        return true;
    }
};

std::vector<KvExperts::Plane> qsa_slot_kv_planes(int dev);
const KvScratchLayout* qsa_slot_kv_scratch(int dev);

// A single merged read can place independent work buffers below the published
// experts. Hold every block through the deepest buffer, even when a smaller
// allocation lands closer to the end. Only the scheduler changes this prefix.
class KvScratch {
    SlotBlockPool* pool = nullptr;
    std::vector<KvExperts::Plane> planes;
    const KvScratchLayout* alias = nullptr;
    uint64_t next = 0, stop = 0;
    int previous = 0, limit = 0, depth = 0;
public:
    KvScratch() = default;
    KvScratch(const KvScratch&) = delete;
    ~KvScratch() { release(); }

    uint64_t bytes = 0, cache_bytes = 0;
    int slots = 0;

    void prepare(SlotBlockPool& p, std::vector<KvExperts::Plane> space, int cap,
                 const KvScratchLayout* layout = nullptr) {
        bytes = cache_bytes = slots = 0;
        alias = nullptr;
        pool = &p;
        previous = depth = p.lent;
        limit = p.free_tail(std::min(cap, int(p.refs.size()) - 1));
        if (layout && layout->base) {
            next = layout->start(previous);
            stop = layout->stop(limit);
            if (next < stop) {
                alias = layout;
                return;
            }
        }
        planes = std::move(space);
        for (auto& plane : planes) plane.used = previous * plane.stride;
    }
    uint64_t alias_bytes() const { return alias ? stop - next : 0; }
    uint8_t* take(uint64_t size) {
        if (!size) return nullptr;
        // Never mix the two addresses for the same physical storage.
        if (alias) {
            if (size > stop - next) return nullptr;
            auto* dst = alias->base + next;
            next += (size + 255) & ~uint64_t(255);
            bytes += size;
            return dst;
        }
        int blocks;
        auto* dst = KvExperts::take(planes, limit, size, blocks);
        if (dst) {
            depth = std::max(depth, blocks);
            bytes += size;
        }
        return dst;
    }
    void reserve() { pool->lend(alias && bytes ? alias->blocks(next) : depth); }
    void release() {
        if (pool) pool->lend(previous);
        pool = nullptr;
    }
};

} // namespace strata::core
