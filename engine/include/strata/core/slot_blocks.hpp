#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace strata::core {

// One physical id covers all local QSA layers. Each plane stays contiguous
// across physical ids, so attention keeps its ordinary four-cell page table.
struct SlotBlockPool {
    static constexpr int cells = 128;
    static constexpr int pages = cells / 4;
    using Layout = std::array<uint64_t,5>; // K, V, K scales, V scales, pooled keys
    using Reclaim = std::unordered_map<const int*, int>;

    SlotBlockPool(int n, Layout bytes) : stride(bytes), refs(n), free(n), keys(n) {
        std::iota(free.rbegin(), free.rend(), 0);
    }

    // A verifier may borrow the high end of each plane for read-only weights.
    // Keep these ids at the front, highest first. Releasing them takes one store.
    // They remain free for admission, but acquire() must never hand one out
    // before the verifier retires its pointer. Only resize at a drained boundary.
    int lent = 0;
    int available() const { return int(free.size()) - lent; }
    int free_tail(int limit) const {
        int n = lent;
        while (n < limit && n < int(refs.size()) && !refs[refs.size() - n - 1]) ++n;
        return n;
    }
    void lend(int n) {
        if (n > lent) {
            const int first = int(refs.size()) - n;
            free.erase(std::remove_if(free.begin(), free.end(), [=](int id) { return id >= first; }), free.end());
            free.insert(free.begin(), n, 0);
            std::iota(free.rend() - n, free.rend(), first);
        }
        lent = n;
    }

    int acquire() {
        int id = free.back();
        free.pop_back();
        refs[id] = 1;
        keys[id] = ++generation;
        return id;
    }
    void retain(int id) { ++refs[id]; ++shared; }
    void release(int id) {
        if (--refs[id] == 0) free.push_back(id);
        else --shared;
    }
    // During a dry run a shared block becomes free only once, when the
    // last owner detaches. That owner can instead write the original.
    bool last(int id, Reclaim& claims) const {
        return refs[id] == 1 || ++claims[&refs[id]] == refs[id];
    }

    Layout stride;
    std::vector<int> refs, free;
    // Physical ids are recycled. A generation follows sealed data across
    // forks and RAM restores, never a replacement in the same physical id.
    std::vector<uint64_t> keys;
    uint64_t generation = 0;
    int64_t shared = 0;
};

struct SlotBlockTable {
    using Reclaim = SlotBlockPool::Reclaim;
    static constexpr int cells = SlotBlockPool::cells;
    static constexpr int pages = SlotBlockPool::pages;
    SlotBlockPool& pool;
    int dev;
    std::vector<int> ids;

    SlotBlockTable(SlotBlockPool& p, int device, int64_t context) : pool(p), dev(device) {
        ids.reserve(count(context));
    }
    // The indexer writes a private spare key after the last full page,
    // including at a block boundary. Position zero is also safe for pad rows.
    static int count(int64_t tokens) { return int(tokens / cells) + 1; }
    int64_t backed() const { return int64_t(ids.size()) * cells - 1; }
    int need(int64_t tokens, int64_t writable, Reclaim& seen) const {
        int n = count(tokens);
        int start = writable < 0 ? 0 : int(writable / cells);
        int missing = std::max(0, n - std::max(start, int(ids.size())));
        if (writable < 0) return missing;
        if (pool.shared)
            for (int i = start; i < std::min(n, int(ids.size())); ++i)
                missing += !pool.last(ids[i], seen);
        return missing;
    }
    bool grow(int64_t tokens) {
        int n = count(tokens);
        if (n > int(ids.size()) + pool.available()) return false;
        while (int(ids.size()) < n) ids.push_back(pool.acquire());
        return true;
    }
    int excess(int64_t tokens, Reclaim* seen = nullptr) const {
        int lo = count(tokens);
        if (!seen) return std::max(0, int(ids.size()) - lo);
        int n = 0;
        for (int i = int(ids.size()) - 1; i >= lo; --i)
            n += pool.last(ids[i], *seen);
        return n;
    }
    // A rewind restores the checkpoint's spare key in the first writable
    // block. If it is shared, pay for detaching it before promising space.
    int reclaim_at(int64_t tokens, Reclaim seen) const {
        int n = excess(tokens, &seen);
        const int i = int(tokens / cells);
        return n - (pool.refs[ids[i]] > 1);
    }
    int shrink(int64_t tokens) {
        int before = int(pool.free.size());
        // Return the suffix in reverse so a later extension gets adjacent ids.
        while (int(ids.size()) > count(tokens)) {
            pool.release(ids.back());
            ids.pop_back();
        }
        return int(pool.free.size()) - before;
    }
    // Link only sealed blocks. The destination's tail and the moving spare
    // are independent. Re-linking an existing hit is a no-op.
    int link(const SlotBlockTable& from, int64_t prefix) {
        const int n = int(prefix / cells);
        int first = n;
        for (int i = 0; i < n; ++i) {
            int id = from.ids[i];
            if (i < int(ids.size()) && ids[i] == id) continue;
            pool.retain(id);
            if (i == int(ids.size())) ids.push_back(id);
            else { pool.release(ids[i]); ids[i] = id; }
            first = std::min(first, i);
        }
        return first;
    }
    std::vector<uint64_t> sealed(int64_t tokens) const {
        const size_t n = tokens / cells;
        if (n > ids.size()) return {};
        std::vector<uint64_t> keys(n);
        for (size_t i = 0; i < n; ++i) keys[i] = pool.keys[ids[i]];
        return keys;
    }
    int64_t matching(const std::vector<uint64_t>& keys, int64_t tokens) const {
        const size_t n = std::min({keys.size(), ids.size(), size_t(tokens / cells)});
        size_t i = 0;
        while (i < n && keys[i] == pool.keys[ids[i]]) ++i;
        return int64_t(i) * cells;
    }
    void restored(const std::vector<uint64_t>& keys, int64_t tokens) {
        const size_t n = std::min(keys.size(), size_t(tokens / cells));
        for (size_t i = 0; i < n; ++i) pool.keys[ids[i]] = keys[i];
    }
    // Copy the one unsealed block only when rewinding into a shared prefix.
    // Other shared blocks in the overwritten suffix need no old bytes.
    template <class Copy>
    bool detach(int64_t prefix, Copy copy, int& first) {
        int start = int(prefix / cells);
        first = int(ids.size());
        for (int i = start; i < int(ids.size()); ++i) {
            int old = ids[i];
            if (pool.refs[old] == 1) {
                pool.keys[old] = ++pool.generation;
                continue;
            }
            if (!pool.available()) return false;
            int id = pool.acquire();
            if (i == start && prefix && !copy(id, old)) { pool.release(id); return false; }
            pool.release(old);
            ids[i] = id;
            first = std::min(first, i);
        }
        return true;
    }
    // Snapshots still use logical bytes. Coalesce physically adjacent ids,
    // splitting a transfer only at an actual discontinuity.
    uint64_t offset(int plane, uint64_t pos, uint64_t& size) const {
        const uint64_t bytes = pool.stride[plane];
        const size_t i = pos / bytes;
        uint64_t run = bytes - pos % bytes;
        for (size_t j = i + 1; run < size && j < ids.size() && ids[j] == ids[j-1]+1; ++j)
            run += bytes;
        size = std::min(size, run);
        return uint64_t(ids[i]) * bytes + pos % bytes;
    }
    void fill_pages(int32_t* out, int begin, int end) const {
        for (int i = begin; i < end; ++i)
            for (int j = 0; j < pages; ++j)
                *out++ = ids[i] * pages + j;
    }
};

}  // namespace strata::core
