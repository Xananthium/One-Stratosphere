#pragma once
// A streamed prompt uses a ring of expert slots. Positive depth bounds the number of outstanding physical
// copies, giving the router time to identify unused experts. A zero depth lets the issuer fill the ring eagerly.
// Only direct pinned transfers can be skipped. Stager jobs retire in order, and unknown routes always copy.
// Host grouping publishes counts. Fused grouping reads back a mask asynchronously.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

namespace strata::prefill::routed_stream {

constexpr int kDefaultDepth = 16;   // about 28 MB of 1.7 MB blobs, 2.4 ms of a PCIe 3.0 x16 link
constexpr int kMaxDepth = 256;

// One expert group computes while two more can be staged. Size the ring
// from the slots actually missing in the busiest group on this card.
// Taking more slots can displace more experts, so recount after growth.
template<class Take, class Missing>
int fit_ring(int cap, int group, int layers, int experts, Take take, Missing missing) {
    int have = 0, want = std::min(cap, group);
    while (want > have) {
        take(have, want);
        have = want;
        if (have == cap) break;
        int peak = 0;
        for (int l = 0; l < layers; ++l) {
            for (int first = 0; first < experts; first += group) {
                int count = 0;
                for (int e = first; e < std::min(experts, first + group); ++e)
                    count += missing(l, e);
                peak = std::max(peak, count);
            }
        }
        want = std::min(cap, 3 * peak);
    }
    return have;
}

// The default applies to a CUDA split streaming entirely from pinned memory.
inline int depth_from(const char* v, bool automatic) {
    if (!v || !*v) return automatic ? kDefaultDepth : 0;
    return (int) std::clamp(std::strtol(v, nullptr, 10), 0L, (long) kMaxDepth);
}

inline size_t mask_words(int64_t experts) { return (size_t) ((experts + 31) / 32); }
inline bool mask_routed(const uint32_t* mask, int32_t expert) {
    return (mask[expert / 32] & (uint32_t{1} << (expert % 32))) != 0;
}

// A prefix's last physical copy is encoded as its 1-based position, or 0 if none were issued. When its last copy
// belongs to an earlier batch, waiting for it here would use an already released event that may have been recycled.
inline bool batch_has_copy(size_t first, size_t copied_through) { return copied_through > first; }

// A fused launch is the last reader of every real copy in this range.
// Record one CUDA event, then publish its slot for reuse by the issuer.
// A dropped entry must keep its prior event, even across several wraps.
// Return the number of redundant records saved, or -1 on submission failure.
template<class Record>
int release_batch(size_t first, size_t through, size_t ring, const std::vector<size_t>& copied,
                  int* used_of, Record record) {
    if (!batch_has_copy(first, through)) return 0;
    const int event = int((through - 1) % ring);
    if (!record(event)) return -1;
    used_of[event] = event;
    int saved = 0;
    for (size_t k = first; k < through - 1; ++k) {
        if (!copied.empty() && !batch_has_copy(k, copied[k])) continue;
        used_of[k % ring] = event;
        ++saved;
    }
    return saved;
}

// Which experts each layer's tokens route to, published by the compute thread once the layer's router has run and
// read by the issuer thread.  One writer per layer per chunk: the routed bytes are written before the layer's flag
// is set (release), and the reader reads them only after it sees the flag (acquire).
class RouteGate {
public:
    void reset(int64_t n_layers, int32_t n_expert) {
        n_layers_ = n_layers > 0 ? n_layers : 0;
        n_expert_ = n_expert > 0 ? n_expert : 0;
        routed_.assign((size_t) n_layers_ * (size_t) n_expert_, 0);
        pub_.reset(new std::atomic<uint8_t>[(size_t) (n_layers_ > 0 ? n_layers_ : 1)]);
        for (int64_t l = 0; l < n_layers_; ++l) pub_[(size_t) l].store(0, std::memory_order_relaxed);
    }
    // `cnt[e]`: the tokens of the chunk that route to expert e in layer l (the host grouping's counts)
    void publish(int64_t l, const int32_t* cnt) {
        if (l < 0 || l >= n_layers_ || cnt == nullptr) return;
        uint8_t* row = routed_.data() + (size_t) l * (size_t) n_expert_;
        for (int32_t e = 0; e < n_expert_; ++e) row[e] = cnt[e] > 0 ? 1 : 0;
        pub_[(size_t) l].store(1, std::memory_order_release);
    }
    bool published(int64_t l) const {
        return l >= 0 && l < n_layers_ && pub_[(size_t) l].load(std::memory_order_acquire) != 0;
    }
    // true only when layer l is published and no token of the chunk routes to expert e
    bool unrouted(int64_t l, int32_t e) const {
        if (e < 0 || e >= n_expert_ || !published(l)) return false;
        return routed_[(size_t) l * (size_t) n_expert_ + (size_t) e] == 0;
    }

private:
    int64_t n_layers_ = 0;
    int32_t n_expert_ = 0;
    std::vector<uint8_t> routed_;
    std::unique_ptr<std::atomic<uint8_t>[]> pub_;
};

// The walk's operations as six callables (prefill.cpp passes lambdas; a test may pass any type with these members).
template <class C, class S, class L, class D, class I, class Y>
struct FnOps {
    C consumed;
    S stop;
    L landed;
    D droppable;
    I issue;
    Y idle;
};
template <class C, class S, class L, class D, class I, class Y>
FnOps<C, S, L, D, I, Y> make_ops(C c, S s, L l, D d, I i, Y y) {
    return FnOps<C, S, L, D, I, Y>{c, s, l, d, i, y};
}

struct WalkResult {
    bool stopped = false;   // the walk was told to stop before its end
    size_t issued = 0;      // entries copied
    size_t dropped = 0;     // entries not copied: published, unrouted and droppable
};

// The issuer's walk over a chunk's entries `seq` (each with members `l` and `e`), entry k going to ring slot
// k % ring as without the switch.  `a_issued` is advanced past every entry, copied or dropped (the consumer's
// wait_issued reads it).  Ops:
//   size_t consumed()            the consumer's give-back count (acquire load of a_consumed)
//   bool stop()                  the chunk is ending early
//   bool landed(int slot)        the copy last issued into `slot` has completed (a query, never a wait)
//   bool droppable(const E&)     the entry may be dropped (its blob is copied straight from the pinned arena)
//   void issue(size_t k, int sl) enqueue entry k's copy into slot sl exactly as the default walk does
//   void idle()                  nothing to do yet (yield)
// An entry is copied only when (1) the ring has room for it (k < consumed() + ring, as without the switch) and
// (2) fewer than `depth` copies are queued (the copy issued `depth` copies before it has landed).  While it waits for
// either, its layer's routing may be published; then an unrouted entry is dropped instead.
// After each decision returns, publish(k, copied_through, dropped) runs before the release-store of a_issued.
// The consumer therefore sees the copy record that actually covers its batch, even if its final entries were dropped.
template <class Entry, class Ops, class Unrouted, class Publish>
WalkResult issue_walk(const std::vector<Entry>& seq, size_t ring, int depth, std::atomic<size_t>& a_issued,
                      Ops& ops, Unrouted unrouted, Publish publish) {
    WalkResult r;
    if (ring == 0) return r;
    const size_t q = (size_t) std::clamp(depth, 1, kMaxDepth);
    int win[kMaxDepth];   // the slots of the last q copies, the n-th copy at n % q
    size_t n_out = 0, copied_through = 0;
    for (size_t k = 0; k < seq.size(); ++k) {
        const Entry& en = seq[k];
        const bool may_drop = ops.droppable(en);
        bool drop = false;
        for (;;) {
            if (ops.stop()) { r.stopped = true; return r; }
            if (may_drop && unrouted(en.l, en.e)) { drop = true; break; }
            if (k < ops.consumed() + ring && (n_out < q || ops.landed(win[n_out % q]))) break;
            ops.idle();
        }
        if (ops.stop()) { r.stopped = true; return r; }
        if (drop) {
            ++r.dropped;
        } else {
            const int sl = (int) (k % ring);
            ops.issue(k, sl);
            if (ops.stop()) { r.stopped = true; return r; }
            copied_through = k + 1;
            win[n_out % q] = sl;
            ++n_out;
            ++r.issued;
        }
        publish(k, copied_through, drop);
        a_issued.store(k + 1, std::memory_order_release);
    }
    return r;
}

template <class Entry, class Ops>
WalkResult issue_walk(const std::vector<Entry>& seq, size_t ring, int depth, const RouteGate& gate,
                      std::atomic<size_t>& a_issued, Ops& ops) {
    return issue_walk(seq, ring, depth, a_issued, ops, [&](int32_t l, int32_t e) { return gate.unrouted(l, e); },
                      [](size_t, size_t, bool) {});
}

}  // namespace strata::prefill::routed_stream
