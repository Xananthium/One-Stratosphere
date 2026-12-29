#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <iterator>
#include <span>
#include <string>

namespace strata::prefill {

// The last GPU can finish before its upstream workers have returned.
// The final acknowledgement sees the writes of every successful stage.
struct Completion {
    std::atomic<size_t> remaining{0};
    std::function<void()> publish;
    void arrive() {
        if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) publish();
    }
};

struct Handoff {
    std::future<bool>& worker;
    const std::string& error;
};
enum class Tail { busy, drained, failed };

// Append first, then rotate just the unissued suffix. Inserting in the
// middle of a deque could invalidate pieces still borrowed by other stages.
template<class Pieces>
size_t serve_next(Pieces& pieces, size_t issued, size_t first_new, size_t resume) {
    const size_t at = std::clamp(resume, issued, first_new);
    std::rotate(pieces.begin() + at, pieces.begin() + first_new, pieces.end());
    // A stream of short arrivals must leave a handoff for the interrupted work.
    return std::min(pieces.size(), at + (pieces.size() - first_new) + 1);
}

// Both pieces are unissued and use disjoint slots. Fit a checkpoint
// suffix alongside the next group's first pass if there is room.
template<class Pieces>
int64_t share_handoff(Pieces& pieces, size_t issued, int64_t capacity) {
    auto& tail = pieces[issued];
    auto& next = pieces[issued + 1];
    int64_t rows = 0;
    for (const auto& s : tail) rows += s.n;
    for (const auto& s : next) rows += s.n;
    if (rows > capacity) return 0;
    std::move(next.begin(), next.end(), std::back_inserter(tail));
    std::move(pieces.begin() + issued + 2, pieces.end(), pieces.begin() + issued + 1);
    pieces.pop_back();
    return rows;
}

// The next worker owns the following future until it returns. Start from
// the front each time because any new issue can refill the earlier stages.
inline Tail wait_tail(std::span<const Handoff> chain, bool closing, std::string& err) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
    for (const auto& stage : chain) {
        auto& worker = stage.worker;
        if (!worker.valid()) continue;
        if (!closing && worker.wait_until(until) == std::future_status::timeout) return Tail::busy;
        if (!worker.get()) {
            err = stage.error;
            return Tail::failed;
        }
    }
    return Tail::drained;
}

// Fill stage zero first, as in vLLM's step_with_batch_queue. A timeout
// reopens the offer for the same prefix. Only a successful drain commits it.
// The caller joins outstanding workers on any failure or exception.
template<class Pieces, class Launch, class Wait>
size_t run_pieces(const Pieces& pieces, Launch launch, const std::function<bool(size_t)>& reschedule, Wait wait) {
    size_t sent = 0;
    bool closing = false;
    for (;;) {
        if (sent && !closing && reschedule) closing = reschedule(sent);
        if (!closing && sent < pieces.size()) {
            if (!launch(sent)) return 0;
            ++sent;
            continue;
        }
        const auto tail = wait(closing || !reschedule);
        if (tail != Tail::busy) return tail == Tail::drained ? sent : 0;
    }
}

}  // namespace strata::prefill
