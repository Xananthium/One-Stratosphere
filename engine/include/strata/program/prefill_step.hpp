// A scheduler step for a pipeline with RAM-backed experts. No CUDA dependencies.
#pragma once

#include "strata/core/prompt_checkpoint_grid.hpp"
#include "strata/program/batch_read.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

namespace strata::program {

// Like vLLM V1 Scheduler.schedule and PPMicrobatchCap.apply, charge for running
// decode first and size prefill from the remaining, uncached work. Our split
// uses different kernels for the two, and shares expert memory for scratch.
// Finish short suffixes first. If even the shortest needs several grants,
// give it enough rows now to finish in the fewest grants at this budget.
inline std::vector<int64_t> prefill_step(const std::vector<int64_t>& remaining,
                                         int64_t capacity, int64_t decoding) {
    std::vector<int64_t> take(remaining.size());
    if (remaining.empty() || capacity <= decoding) return take;
    int64_t budget = capacity - decoding;
    std::vector<size_t> order(remaining.size());
    std::iota(order.begin(), order.end(), size_t{0});
    order.erase(std::remove_if(order.begin(), order.end(), [&](size_t i) { return remaining[i] <= 0; }), order.end());
    if (order.empty()) return take;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return remaining[a] < remaining[b];
    });
    // The prompt kernels tile by 256. With several short reads, fit all of
    // them plus at most one short tile per long reader before replanning.
    constexpr int64_t tile = 256;
    const int64_t fair = budget / (int64_t)order.size();
    const int64_t shortest = remaining[order.front()];
    if (shortest < fair) {
        const int64_t quantum = std::max(tile, ((shortest + tile - 1) / tile) * tile);
        int64_t early = 0;
        for (int64_t n : remaining) early += n <= fair ? n : quantum;
        budget = std::min(budget, early);
    }
    int64_t left = (int64_t)order.size();
    for (const size_t i : order) {
        const auto room = budget - (left - 1);  // at least one row per peer
        if (shortest > fair && remaining[i] <= room) {
            take[i] = remaining[i];
        } else if (i == order.front() && left > 1 && shortest > room && room > 0) {
            const auto turns = 1 + (shortest - 1) / room;
            take[i] = 1 + (shortest - 1) / turns;
        } else {
            take[i] = std::min(remaining[i], (budget + left - 1) / left);
        }
        budget -= take[i];
        --left;
    }
    return take;
}

// Charge at most one group's worth of known input to the verifier. The
// slot reads it in ordinary windows, without speculative verification.
// Keep a separate prompt pass if any stage must save again in that suffix.
// Evaluate the grid before stage workers start advancing their own cursors.
inline bool prompt_tail_fits(int64_t prompt, int64_t cut, int width,
                             int64_t every, std::span<const int64_t> due,
                             const std::vector<const float*>* image_rows = nullptr) {
    const auto end = prompt - 1;  // the last prompt token already goes to the verifier
    if (cut <= 0 || cut >= end || end - cut > width) return false;
    // The verifier reads token IDs. Even one image embedding needs prefill.
    if (image_rows) {
        if ((int64_t)image_rows->size() != prompt) return false;
        for (auto t = cut; t < prompt; ++t) if ((*image_rows)[t]) return false;
    }
    if (every > 0) for (auto next : due) {
        if (next <= cut) next = core::next_periodic_checkpoint(next - every, cut, every);
        if (next <= end) return false;
    }
    return true;
}

struct PrefillRange {
    int64_t pos, end;
    std::span<const int64_t> cuts;
};

// The next handoff stays available even on the last piece of a grant.
// Extra pieces use only its unspent rows.
inline int64_t prefill_offer(int64_t available, int64_t room, int stages, int64_t issued) {
    return std::min({available, stages * room, std::max(room, available - issued)});
}

// Keep a completion only within the handoffs before an arrival can finish.
template<class Pieces, class Ready>
size_t prefill_completion(const Pieces& pieces, size_t issued, size_t ahead, Ready ready) {
    for (size_t i = 0; i < pieces.size() && i < issued + ahead; ++i)
        if (std::any_of(pieces[i].begin(), pieces[i].end(), ready))
            return std::max(issued, i + 1);
    return 0;
}

// One pass over the grants. Each piece becomes one GPU pass per stage.
// A checkpoint must observe every stage before the slot writes beyond it.
// Distribute each slot over the remaining pieces so a new arrival can
// interrupt the pipeline without repeatedly skipping a late slot.
template<class Emit>
int64_t prefill_pieces(std::vector<PrefillRange> ranges, int stages, int64_t capacity, Emit emit) {
    int64_t left = 0, peak = 0;
    for (const auto& r : ranges) left += r.end - r.pos;
    if (!left) return 0;
    const auto divide = [](int64_t n, int64_t d) { return (n + d - 1) / d; };
    const int64_t cap = pipeline_prefill_cap(left, stages, capacity);
    int64_t count = divide(left, cap);
    struct Share { int64_t fair, fixed; };
    std::vector<Share> shares(ranges.size());
    for (size_t piece = 0; left > 0; ++piece) {
        // Each cut inside the grant needs a later pass. Bring forward
        // enough rows to reach the cut in time, using the real stage room.
        int64_t reserved = 0, flexible = 0, readers = 0;
        for (size_t i = 0; i < ranges.size(); ++i) {
            const auto& r = ranges[i];
            if (r.pos == r.end) continue;
            ++readers;
            const auto next = std::upper_bound(r.cuts.begin(), r.cuts.end(), r.pos);
            const auto last = std::lower_bound(next, r.cuts.end(), r.end);
            auto& s = shares[i];
            s = {divide(r.end - r.pos, count), 0};
            if (next != last) {
                const int64_t distance = *next - r.pos;
                const int64_t parts = std::max<int64_t>(1, count - (last - next));
                s.fair = std::min(s.fair, distance);
                s.fixed = std::max(s.fair, divide(distance, parts));
                reserved += s.fixed;
            } else {
                ++reserved;  // every flexible reader still advances before a possible interruption
                flexible += s.fair - 1;
            }
        }
        int64_t rows = 0, room = capacity - reserved;
        for (size_t i = 0; i < ranges.size() && rows < capacity; ++i) {
            auto& r = ranges[i];
            if (r.pos == r.end) continue;
            --readers;
            const auto& s = shares[i];
            int64_t n = s.fixed ? s.fixed : s.fair;
            if (reserved > capacity) {
                // The cuts cannot all fit. Keep fair progress and split again.
                n = std::min(s.fair, std::max<int64_t>(1, capacity - rows - readers));
            } else if (!s.fixed && flexible > room) {
                n = 1 + room * (s.fair - 1) / flexible;
                room -= n - 1;
                flexible -= s.fair - 1;
            }
            emit(piece, i, r.pos, n);
            r.pos += n;
            rows += n;
        }
        left -= rows;
        peak = std::max(peak, rows);
        count = std::max(count - 1, divide(left, capacity));
    }
    return peak;
}

struct PrefillShape {
    int parts;      // requested split, before checkpoints
    int64_t offer;  // original lease for rolling admissions
};

// Stage setup cost in equivalent prompt rows. Three 3090s measured 665–727
// on a 32K read beside seven decoders and a 98K read alone.
inline constexpr int64_t kPrefillSetup = 700;

// The old workspace is useful as long as extra passes on its narrower
// buffers cost less than filling an empty pipeline again. A tiny prompt
// should not trap an arriving long one in hundreds of tiny passes.
inline bool continue_prefill(int64_t rows, int stages, int64_t capacity, int64_t room) {
    const auto width = std::min({rows, room, kMinPipelineRows});
    if (width <= 0 || capacity <= 0) return false;
    const auto passes = [rows](int64_t w) { return (rows + w - 1) / w; };
    return (passes(capacity) - passes(width)) * kPrefillSetup <= (stages - 1) * (width + kPrefillSetup);
}

// The three-card runs measured 120 us per row alone and about 150 us
// beside decode. Convert each card's probed upload time to the same units.
inline double prefill_transfer_rows(uint64_t bytes, double gbps, bool decoding) {
    return gbps > 0 ? bytes / (gbps * (decoding ? 150000.0 : 120000.0)) : 0;
}

// Price actual packs through the first completion. Each card uploads
// experts alongside compute. The slower operation sets the steady rate.
// Add setup per pass and the peak once for each downstream stage.
template<class Sweep>
PrefillShape prefill_shape(const std::vector<PrefillRange>& first, const std::vector<int64_t>& remaining,
                           int stages, int64_t room, Sweep sweep) {
    PrefillShape best{stages, room};
    if (stages < 2 || room < kMinPipelineRows) return best;
    int64_t grant = 0;
    double cost = INT64_MAX;
    for (const auto& r : first) grant += r.end - r.pos;
    for (int n = stages; (n - 1) * kMinPipelineRows < grant; ++n) {
        auto ranges = first;
        auto left = remaining;
        int64_t passes = 0, rows = grant;
        auto measure = [&](int parts, int64_t cap) {
            const auto base = passes;
            return prefill_pieces(ranges, parts, cap, [&](size_t p, auto...) { passes = base + p + 1; });
        };
        auto peak = measure(n, room);
        const auto lease = std::min(room, (peak + 255) / 256 * 256);
        if (n == stages) best.offer = lease;
        if (lease < kMinPipelineRows || lease > best.offer) continue;
        // Renewals keep the initial grant after charging active decoders.
        while (!left.empty() && std::ranges::min(left) > 0) {
            const auto take = prefill_step(left, grant, 0);
            for (size_t i = 0; i < ranges.size(); ++i) {
                ranges[i].pos = ranges[i].end;
                ranges[i].end += take[i];
                left[i] -= take[i];
                rows += take[i];
            }
            peak = std::max(peak, measure(stages, lease));
        }
        const double upload = sweep(lease);
        if (upload < 0) break;
        const double work = std::max<double>(rows, passes * upload)
                          + (stages - 1) * peak + passes * kPrefillSetup;
        if (work >= cost) continue;
        best.parts = n;
        cost = work;
    }
    return best;
}

}  // namespace strata::program
