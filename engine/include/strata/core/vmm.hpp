#pragma once
// CUDA virtual memory (the elastic K/V, --kv-grow): an address range reserved once, whose physical memory is mapped and
// unmapped in chunks of the device's granularity (2 MiB).  The K/V pools grow with the context by taking chunks the
// expert cache gives up, and neither moves: every captured graph and stored pointer stays valid.  The driver calls
// are reached through the runtime's entry-point query, so nothing links the driver library.  Not under HIP.

#include <cstdint>
#include <vector>
#include <memory>
#include <unordered_map>

namespace strata::core {

/// A physical chunk: the driver's allocation handle (CUmemGenericAllocationHandle); 0 = none.
using VmmChunk = unsigned long long;

/// The current device supports it and the entry points resolved.
bool vmm_available();
/// The chunk size (0 when not available).
uint64_t vmm_granularity();
/// A new physical chunk on the current device (0: out of memory), and its release.
VmmChunk vmm_chunk_new();
void vmm_chunk_free(VmmChunk h);
/// The same on a named device (a card of a layer split; the batch slots' elastic K/V).  The no-device forms above
/// keep the device that was current at the first VMM call, as before.
bool vmm_available_on(int dev);
uint64_t vmm_granularity_on(int dev);
VmmChunk vmm_chunk_new_on(int dev);

// A fixed slab with a second address range for a permutation of whole pages.
// Both views live together. Order uses of the same bytes through different
// views at operation boundaries and drain all users before destruction.
class VmmSlab {
public:
    VmmSlab() = default;
    ~VmmSlab() { release(); }
    VmmSlab(const VmmSlab&) = delete;
    VmmSlab& operator=(const VmmSlab&) = delete;

    static uint64_t granularity_on(int dev);  // 0 when unsupported
    // Alias page i maps to direct page pages[i], in units of granularity_on(dev).
    // Only distinct, complete pages of the slab may be selected.
    bool allocate(int dev, uint64_t bytes, const std::vector<uint32_t>& pages);
    uint8_t* base() const { return (uint8_t*) (uintptr_t) base_; }
    uint8_t* alias() const { return (uint8_t*) (uintptr_t) (base_ + bytes_); }
    void release();

private:
    int dev_ = -1;
    uint64_t base_ = 0, bytes_ = 0, reserved_ = 0, mapped_ = 0;
};

class VmmRange {
public:
    VmmRange() = default;
    ~VmmRange() { release(); }
    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    /// Reserves `bytes` (rounded up to whole chunks) of addresses, nothing mapped.
    bool reserve(uint64_t bytes);
    /// The same for device `dev`: every later map, access and unmap of this range is made for that device.
    bool reserve_on(int dev, uint64_t bytes);
    int device() const { return dev_; }
    uint64_t granularity() const;
    /// Unmaps and frees every chunk, then the addresses.
    void release();
    uint8_t* base() const { return (uint8_t*) (uintptr_t) base_; }
    int64_t chunks() const { return (int64_t) h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(std::size_t) i] != 0; }
    int64_t mapped_count() const;
    /// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns 0, to a new chunk.
    /// Readable and writable when it returns; false: out of memory (what was mapped stays mapped).
    template <class Take> bool map_range(int64_t lo, int64_t hi, Take take);
    /// As map_range, but only from `take()`: 0 from it fails the map (no new chunk is made).
    template <class Take> bool map_range_from(int64_t lo, int64_t hi, Take take);
    // Only full, sealed chunks may have aliases. The final unmap returns the
    // physical handle to the card. The scheduler serializes mapping changes.
    bool shared(int64_t i) const { return mapped(i) && !owners_.empty() && owners_[i].use_count() > 1; }
    // Count a physical chunk only when the eviction set contains every
    // owner. A still-active branch keeps its mapping and its backing.
    using Reclaim = std::unordered_map<const void*, long>;
    bool reclaimable(int64_t i, Reclaim& seen) const {
        if (!mapped(i)) return false;
        return !shared(i) || ++seen[owners_[i].get()] == owners_[i].use_count();
    }
    bool alias(int64_t i, VmmRange& from, VmmChunk& returned);
    bool detach(int64_t i, VmmChunk replacement, bool preserve);
    /// Unmaps chunk i. Returns zero if another range still holds it.
    VmmChunk unmap(int64_t i);

private:
    bool map_one(int64_t i, VmmChunk h);
    bool set_access(int64_t lo, int64_t hi);
    /// Readable and writable [lo, hi) (all newly mapped); when that fails they are unmapped and freed again, so no
    /// chunk counts as mapped without access.
    bool commit_run(int64_t lo, int64_t hi);
    template <class Take> bool map_impl(int64_t lo, int64_t hi, Take take, bool fresh);
    unsigned long long base_ = 0;
    int dev_ = -1;              // -1: the first VMM device (vmm_chunk_new's)
    std::vector<VmmChunk> h_;
    std::vector<std::shared_ptr<char>> owners_;   // per chunk: its physical chunk, 0 = unmapped
};

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, Take take) { return map_impl(lo, hi, take, true); }
template <class Take> bool VmmRange::map_range_from(int64_t lo, int64_t hi, Take take) { return map_impl(lo, hi, take, false); }
template <class Take> bool VmmRange::map_impl(int64_t lo, int64_t hi, Take take, bool fresh) {
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    int64_t run = -1;   // access is set once per run of newly mapped chunks (it costs as much as the map)
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !commit_run(run, i)) return false;
            run = -1;
            continue;
        }
        VmmChunk h = take();
        if (h == 0 && fresh) h = vmm_chunk_new_on(dev_);
        if (h == 0 || !map_one(i, h)) {
            if (h != 0) vmm_chunk_free(h);
            if (run >= 0) commit_run(run, i);
            return false;
        }
        if (run < 0) run = i;
    }
    return run < 0 || commit_run(run, hi);
}

}  // namespace strata::core
