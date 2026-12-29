#pragma once
#include "strata/core/progress.hpp"
#include <utility>

namespace strata::program {

// Owned by the serve thread. The last slot can finish inside a prompt read
// or an expert refill. Recompute outstanding work after all joins and KV
// changes, since restoring the busy bit from entry can leave it armed forever.
template<class Pending>
class ServeProgress {
    Pending pending_;
    const char* owner_ = nullptr;

    static void publish(const char* stage) {
        core::progress_allow(0);
        core::progress_at(stage ? stage : "idle");
        core::progress().busy.store(stage != nullptr);
    }

    struct Scope {
        ServeProgress& work;
        const char* parent;
        Scope(ServeProgress& w, const char* stage) : work(w), parent(std::exchange(w.owner_, stage)) {
            publish(stage);
        }
        Scope(const Scope&) = delete;
        ~Scope() {
            work.owner_ = parent;
            publish(parent ? parent : work.pending_() ? "decoding slots" : nullptr);
        }
    };

public:
    explicit ServeProgress(Pending pending) : pending_(std::move(pending)) {}
    [[nodiscard]] Scope watch(const char* stage) { return Scope(*this, stage); }
    void slots_drained() const {
        if (!owner_) publish(nullptr);
    }
};

}  // namespace strata::program
