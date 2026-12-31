// Live Gate6 calibration. The producer only copies a complete, aligned
// row. The worker owns all numerical state and is the sole checkpoint writer.
#pragma once

#include "strata/core/gate6.hpp"

#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace strata::core {

namespace detail {

template<bool survey>
class Gate6Writer {
    static constexpr int gates = survey ? Gate6Set::survey_count : Gate6Set::count;
    static constexpr int low = Gate6Pack::low, width = Gate6Pack::width;
    static constexpr auto filename = survey ? "survey.bin" : "stats.bin";
    static constexpr auto signature = survey ? "OSG6SV01" : "OSG6STA1";
    static constexpr auto label = survey ? "Gate6 survey" : "Gate6 statistics";
    static constexpr uint64_t first_checkpoint = survey ? 256 : 128;
    static constexpr unsigned capacity = 8, stopped = 1u << 31;
    struct Sample { float gate[gates][low + width]; };
    struct Gate {
        double sum[low], outer[low][low], squares[width];
    };
    struct Totals {
        uint64_t binding, count;
        Gate gate[gates];
        double cross[gates - 1][low][low];
    };
    // Both checkpoint formats are little endian, like the engine's other binary profiles.
    static_assert(std::endian::native == std::endian::little && std::numeric_limits<double>::is_iec559);
    static_assert(sizeof(Totals) == 8 * (2 + gates * (low + width) + (2 * gates - 1) * low * low));

public:
    Gate6Writer(std::string directory, uint64_t binding)
        : path_(std::filesystem::path(directory) / filename), binding_(binding) {}

    // The larger survey file needs less frequent updates after the first 2,048 rows.
    static constexpr bool checkpoint_due(uint64_t count) {
        const uint64_t interval = survey && count > 2048 ? 2048 : first_checkpoint;
        return count && count % interval == 0;
    }

    bool start(std::string& err) {
        if (worker_.joinable()) { err = std::string(label) + " already running"; return false; }
        try {
            std::filesystem::create_directories(path_.parent_path());
            totals_ = std::make_unique<Totals>();
            totals_->binding = binding_;
            if (std::filesystem::exists(path_) && !load()) {
                err = std::string("invalid, unreadable or mismatched Gate6 ") + filename;
                return false;
            }
            // A stale temporary file left by a crash must not prevent a restart.
            tmp_ = path_.string() + ".tmp." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
            if (!save(/*probe=*/true)) {
                err = std::string("cannot create a private ") + label + " checkpoint";
                return false;
            }
            ring_ = std::make_unique<Sample[]>(capacity);
            pending_.store(0);
            worker_ = std::thread(&Gate6Writer::run, this);
            return true;
        } catch (const std::exception& e) {
            pending_.store(stopped);
            err = std::string("cannot start ") + label + ": " + e.what();
            return false;
        }
    }

    // Best effort. Only producers contend for this lock. The consumer keeps its
    // slot counted until it has finished reading, then releases it for reuse.
    bool offer(const float* const samples[gates]) {
        std::unique_lock lock(producers_, std::try_to_lock);
        if (!lock || pending_.load() >= capacity || !samples) return false;
        Sample& s = ring_[tail_];
        for (int g = 0; g < gates; ++g) if (!samples[g]) return false;
        for (int g = 0; g < gates; ++g)
            std::memcpy(s.gate[g], samples[g], sizeof(s.gate[g]));
        tail_ = (tail_ + 1) % capacity;
        if (pending_.fetch_add(1) == 0) pending_.notify_one();
        return true;
    }

protected:
    // The process owner stops producers first. Drain even a partial checkpoint.
    ~Gate6Writer() {
        if (!worker_.joinable()) return;
        pending_.fetch_or(stopped);
        pending_.notify_one();
        worker_.join();
    }

private:
    bool load() {
        if (!std::filesystem::is_regular_file(path_)) return false;
        std::ifstream f(path_, std::ios::binary);
        char magic[8];
        if (!f.read(magic, 8) || std::memcmp(magic, signature, 8) ||
            !f.read(reinterpret_cast<char*>(totals_.get()), sizeof(Totals)) ||
            f.peek() != std::char_traits<char>::eof() || f.bad() ||
            totals_->binding != binding_ || !totals_->count || totals_->count == UINT64_MAX)
            return false;

        // Symmetry is exact for binary32 products in binary64. Allow for
        // accumulation roundoff in the Cauchy-Schwarz bounds on dot products.
        const double n = double(totals_->count), max = std::numeric_limits<float>::max();
        auto square = [=](double x) { return x >= 0 && x <= n * max * max * 1.000001; };
        auto dot = [](double xy, double xx, double yy) { return xy * xy <= xx * yy * 1.000001; };
        for (int k = 0; k < gates; ++k) {
            const Gate& g = totals_->gate[k];
            for (double x : g.squares) if (!square(x)) return false;
            for (int i = 0; i < low; ++i) {
                const double xx = g.outer[i][i];
                if (!square(xx) || !dot(g.sum[i], xx, n)) return false;
                for (int j = 0; j < i; ++j)
                    if (g.outer[i][j] != g.outer[j][i] || !dot(g.outer[i][j], xx, g.outer[j][j])) return false;
                if (k + 1 < gates)
                    for (int j = 0; j < low; ++j)
                        if (!dot(totals_->cross[k][i][j], xx, totals_->gate[k + 1].outer[j][j])) return false;
            }
        }
        return true;
    }

    bool save(bool probe = false) const {
        std::error_code ec;
        std::FILE* f = std::fopen(tmp_.c_str(), "wbx");
        if (!f) return false;
        using P = std::filesystem::perms;
        std::filesystem::permissions(tmp_, P::owner_read | P::owner_write, ec);
        bool ok = !ec;
        if (ok && !probe)
            ok = std::fwrite(signature, 1, 8, f) == 8 && std::fwrite(totals_.get(), sizeof(Totals), 1, f) == 1;
        ok = std::fclose(f) == 0 && ok;
        if (ok && !probe) {
            std::filesystem::rename(tmp_, path_, ec);
            if (!ec) return true;
        }
        std::filesystem::remove(tmp_, ec);
        return probe && ok && !ec;
    }

    static void outer(double (&dst)[low][low], const float* a, const float* b) {
        for (int i = 0; i < low; ++i)
            for (int j = 0; j < low; ++j)
                dst[i][j] += double(a[i]) * b[j];
    }

    bool accumulate(const Sample& s) {
        // Reject the whole row before updating any gate or pair.
        if (totals_->count == UINT64_MAX) return false;
        for (const auto& gate : s.gate)
            for (float x : gate) if (!std::isfinite(x)) return false;
        for (int g = 0; g < gates; ++g) {
            Gate& dst = totals_->gate[g];
            const float* lo = s.gate[g];
            for (int i = 0; i < low; ++i) dst.sum[i] += lo[i];
            outer(dst.outer, lo, lo);
            if (g + 1 < gates) outer(totals_->cross[g], lo, s.gate[g + 1]);
            for (int i = 0; i < width; ++i) {
                const double x = lo[low + i];
                dst.squares[i] += x * x;
            }
        }
        ++totals_->count;
        return true;
    }

    void run() {
        unsigned head = 0;
        bool dirty = false;
        for (;;) {
            pending_.wait(0);
            if (pending_.load() == stopped) break;
            Sample& s = ring_[head];
            const bool accepted = accumulate(s);
            std::memset(&s, 0, sizeof(s));
            head = (head + 1) % capacity;
            pending_.fetch_sub(1);
            if (!accepted) continue;
            dirty = true;
            if (checkpoint_due(totals_->count)) {
                dirty = !save();
                if (dirty) std::fprintf(stderr, "strata: cannot checkpoint Gate6 %s\n", filename);
            }
        }
        // A single-row aggregate would disclose the original low vector.
        if (dirty && totals_->count >= first_checkpoint && !save())
            std::fprintf(stderr, "strata: cannot flush Gate6 %s\n", filename);
    }

    const std::filesystem::path path_;
    const uint64_t binding_;
    std::string tmp_;
    std::unique_ptr<Totals> totals_;
    std::unique_ptr<Sample[]> ring_;
    std::mutex producers_;
    unsigned tail_ = 0;
    std::atomic<unsigned> pending_{stopped};  // occupied slots plus shutdown bit
    std::thread worker_;
};

}  // namespace detail

class Gate6Stats final : public detail::Gate6Writer<false> {
public:
    using Gate6Writer::Gate6Writer;
};

class Gate6Survey final : public detail::Gate6Writer<true> {
public:
    using Gate6Writer::Gate6Writer;
};

}  // namespace strata::core
