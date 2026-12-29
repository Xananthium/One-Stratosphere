#pragma once

#include "strata/core/conversation_segment_pool.hpp"
#include "strata/core/conversation_alloc.hpp"
#include "strata/core/progress.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <new>
#include <utility>
#include <unordered_set>
#include <vector>

namespace strata::core {

namespace conversation_buffer_detail {
// Where a segment's bytes come from: the process-wide segment pool (STRATA_PARK_SEGPOOL_MIB, conversation_segment_pool.hpp)
// when one is installed and has a free run for it, else ConversationAllocator (conversation_alloc.hpp): with
// STRATA_CONV_MMAP=1 a segment of at least 64 KiB is its own mapping, munmap'ed when it is freed (#3115), else
// ::operator new as always.  The pool decides by pointer on the way back and the allocator by the size, which is the
// one allocate was given, so allocate and deallocate always agree.
inline void* segment_alloc(size_t bytes) {
    if (SegmentPool* pool = segment_pool())
        if (void* p = pool->allocate(bytes)) return p;
    return ConversationAllocator<uint8_t, false>().allocate(bytes);
}
inline void segment_free(void* p, size_t bytes) noexcept {
    if (SegmentPool* pool = segment_pool())
        if (pool->deallocate(p, bytes)) return;
    ConversationAllocator<uint8_t, false>().deallocate(static_cast<uint8_t*>(p), bytes);
}
/// The segment at `p` (of `capacity` bytes) is a fresh mapping of its own, zero already (STRATA_CONV_MMAP); a pool
/// range is not (a freed range goes back to the pool with its old bytes)
inline bool segment_fresh_zero(const void* p, size_t capacity) {
    if (!conversation_mmap_block(capacity)) return false;
    SegmentPool* pool = segment_pool();
    return pool == nullptr || !pool->contains(p);
}
}   // namespace conversation_buffer_detail

// Segments are immutable while shared. A branch keeps the prefix by reference,
// including a short view of the last segment. Its new tail starts in fresh RAM.
class ConversationBuffer {
public:
    static constexpr size_t segment_bytes = 16 * 1024 * 1024;
    ConversationBuffer() = default;
    ConversationBuffer(std::initializer_list<uint8_t> values) {
        resize(values.size());
        visit(0, size(), [&](uint8_t* p, size_t n, size_t at) {
            std::memcpy(p, values.begin() + at, n);
            return true;
        });
    }
    ConversationBuffer(const ConversationBuffer&) = default;
    ConversationBuffer& operator=(const ConversationBuffer&) = default;
    ConversationBuffer(ConversationBuffer&& other) noexcept
        : segments_(std::move(other.segments_)), size_(std::exchange(other.size_, 0)) {}
    ConversationBuffer& operator=(ConversationBuffer&& other) noexcept {
        if (this == &other) return *this;
        segments_ = std::move(other.segments_);
        size_ = std::exchange(other.size_, 0);
        return *this;
    }

    size_t size() const { return size_; }
    bool empty() const { return size_ == 0; }
    struct Seen {
        // A SAVE under memory pressure must reclaim without allocating.
        // Count just the storage released by dropping this owner in that case.
        bool exclusive_only = false;
        std::unordered_set<const void*> allocations;
        bool first(const void* p) { return !exclusive_only && allocations.insert(p).second; }
    };
    // Charge every directory, but charge a shared allocation only once.
    size_t bytes(Seen* seen = nullptr) const {
        size_t n = segments_.capacity() * sizeof(Segment);
        for (const auto& s : segments_)
            if (!seen || s.owner.use_count() == 1 || seen->first(s.data())) n += s.cap;
        return n;
    }
    // Includes the old directory and source segments while a capture forks.
    size_t allocation_peak(size_t n, size_t keep = SIZE_MAX, size_t limit = segment_bytes) const {
        size_t total = bytes();
        const bool split = keep < size_ && shared();
        const size_t held = split ? keep : size_;
        if (n <= held) return total;
        const size_t extra = n - held - std::min(n - held, split ? 0 : spare());
        const size_t full = extra / limit, tail = extra % limit;
        if (!add(total, full * limit)) return SIZE_MAX;
        if (tail && !add(total, segment_capacity(tail, full || split ? limit :
                segments_.empty() ? 0 : segments_.back().cap, size_ != 0, size_, limit))) return SIZE_MAX;
        size_t count = segments_.size();
        if (!add(count, full + (tail != 0))) return SIZE_MAX;
        if (count > segments_.capacity() &&
            (count > SIZE_MAX / sizeof(Segment) || !add(total, count * sizeof(Segment)))) return SIZE_MAX;
        return total;
    }
    void resize(size_t n, uint8_t value = 0) { resize_impl(n, &value); }
    void resize_impl(size_t n, const uint8_t* value, size_t limit = segment_bytes) {
        if (n <= size_) {
            while (!segments_.empty() && size_ - segments_.back().len >= n) {
                size_ -= segments_.back().len;
                segments_.pop_back();
            }
            if (size_ > n) segments_.back().len -= size_ - n;
            size_ = n;
            return;
        }
        const size_t held = size_, extend = std::min(n - held, spare()), extra = n - held - extend;
        segments_.reserve(segments_.size() + extra / limit + (extra % limit != 0));
        if (extend) {
            auto& s = segments_.back();
            if (value) std::memset(s.data() + s.len, *value, extend);
            s.len += extend;
            size_ += extend;
        }
        while (size_ < n) {
            const size_t count = std::min(limit, n - size_);
            const size_t previous = segments_.empty() ? 0 : segments_.back().cap;
            auto& s = segments_.emplace_back(count, segment_capacity(count, previous, held != 0, held, limit));
            if (value && (*value || !conversation_buffer_detail::segment_fresh_zero(s.data(), s.cap)))
                std::memset(s.data(), *value, count);
            size_ += count;
            progress_beat();
        }
    }
    void pop_back() { resize(size_ - 1); }
    // The caller fills [keep, n). Never clone a whole segment to replace its tail.
    void resize_for_overwrite(size_t n, size_t keep = SIZE_MAX, size_t limit = segment_bytes) {
        if (keep < size_ && shared()) resize_impl(keep, nullptr);
        resize_impl(n, nullptr, limit);
    }

    // fn(pointer, count, absolute_offset); false aborts a transfer immediately.
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) {
        return visit_impl(*this, offset, count, fn);
    }
    template<class Fn> bool visit(size_t offset, size_t count, Fn fn) const {
        return visit_impl(*this, offset, count, fn);
    }
    bool read(void* target, size_t offset, size_t count) const {
        return visit(offset, count, [&](const uint8_t* p, size_t n, size_t at) {
            std::memcpy(static_cast<uint8_t*>(target) + at - offset, p, n);
            return true;
        });
    }
    bool operator==(const ConversationBuffer& other) const {
        if (size_ != other.size_) return false;
        size_t a = 0, b = 0, x = 0, y = 0;
        while (a < segments_.size() && b < other.segments_.size()) {
            const auto& left = segments_[a];
            const auto& right = other.segments_[b];
            const size_t n = std::min(left.size() - x, right.size() - y);
            if (std::memcmp(left.data() + x, right.data() + y, n)) return false;
            x += n; y += n;
            if (x == left.size()) { ++a; x = 0; }
            if (y == right.size()) { ++b; y = 0; }
        }
        return true;
    }

private:
    struct Segment {
        std::shared_ptr<uint8_t> owner;
        size_t len, cap;
        Segment(size_t n, size_t capacity)
            : owner(static_cast<uint8_t*>(conversation_buffer_detail::segment_alloc(capacity)),
                    [capacity](uint8_t* p) { conversation_buffer_detail::segment_free(p, capacity); }),
              len(n), cap(capacity) {}
        size_t size() const { return len; }
        const uint8_t* data() const { return owner.get(); }
        uint8_t* data() {
            if (owner.use_count() > 1) {
                Segment next(len, cap);
                std::memcpy(next.owner.get(), owner.get(), len);
                *this = std::move(next);
            }
            return owner.get();
        }
    };
    size_t spare() const {
        if (segments_.empty() || segments_.back().owner.use_count() > 1) return 0;
        return segments_.back().cap - segments_.back().len;
    }
    bool shared() const {
        return std::any_of(segments_.begin(), segments_.end(), [](const auto& s) { return s.owner.use_count() > 1; });
    }
    // A fresh capture allocates exactly its payload. Later appends reserve
    // geometrically growing segments, bounded by 16 MiB. Small chat turns then
    // extend the final allocation instead of adding one transfer per turn.
    // The reserve is also bounded by an eighth of what the buffer held before
    // the append (at least 64 KiB): a parked conversation carries it in every
    // K/V buffer, and at up to 16 MiB each it came to 0.4-0.5 GB of a ~1 GB
    // conversation (Qwen3.8-Flash-Next), counted against the cache's budget.
    // STRATA_CONV_MMAP: a mapped segment's capacity is its whole pages (conversation_alloc_capacity), so the spare
    // bytes of its last page serve the next append and bytes() counts what is resident; without it, unchanged.
    static size_t segment_capacity(size_t count, size_t previous, bool growing, size_t held, size_t limit) {
        if (!growing) return conversation_alloc_capacity(count);
        const size_t geometric = std::min(limit, std::max<size_t>(65536, std::min(previous, limit/2)*2));
        return conversation_alloc_capacity(std::max(count, std::min(geometric, std::max<size_t>(65536, held / 8))));
    }
    static bool add(size_t& n, size_t extra) {
        if (extra > SIZE_MAX - n) return false;
        n += extra;
        return true;
    }
    template<class Self, class Fn> static bool visit_impl(Self& self, size_t offset, size_t count, Fn fn) {
        if (offset > self.size_ || count > self.size_ - offset) return false;
        size_t begin = 0;
        for (auto& segment : self.segments_) {
            if (!count) break;
            const size_t end = begin + segment.size();
            if (offset < end) {
                const size_t n = std::min(count, end - offset);
                if (!fn(segment.data() + offset - begin, n, offset)) return false;
                offset += n; count -= n;
            }
            begin = end;
        }
        return count == 0;
    }
    std::vector<Segment> segments_;
    size_t size_ = 0;
};

} // namespace strata::core
