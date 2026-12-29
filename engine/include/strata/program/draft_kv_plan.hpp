// include/strata/program/draft_kv_plan.hpp - which code computes the draft layer's prompt K/V for a chunk.
//
// The last prompt stage can batch K/V for a native draft layer on a RAM-backed pipeline,
// including when other slots decode. Its callback checks workspace and page geometry.
// The drafter's own pass handles short slices and layouts that need different storage.
//
// Pure (no GPU, no environment read): generate.cpp passes in what it knows.
#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::program::draft_kv {

/// `STRATA_SPLIT_MTP_BATCH`'s value: any whole number other than 0 turns it on; unset, empty, `0` and text
/// that is not a number leave it off.
inline bool split_env_on(const char* value) { return value != nullptr && std::atoi(value) != 0; }

// A one-shot prompt may still save a root checkpoint. Keep its prefix intact.
// At the window boundary skip only complete groups of the drafter's own pass.
inline int64_t skip_rows(int64_t pos, int64_t rows, int64_t first_needed, int max_t, int64_t last_cut) {
    if (pos < last_cut || pos >= first_needed) return 0;
    const int64_t old = first_needed - pos;
    return old >= rows ? rows : old / max_t * max_t;
}

/// The last stage's on_chunk callback runs on a worker. Set the flag before starting the reader and
/// restore it after the join, including on errors and BYIELD. Only the parent writes it.
class ConcurrentRead {
public:
    ConcurrentRead(bool& flag, bool decoding) : flag_(flag), previous_(flag) { flag_ = decoding; }
    ~ConcurrentRead() { flag_ = previous_; }
    ConcurrentRead(const ConcurrentRead&) = delete;
    ConcurrentRead& operator=(const ConcurrentRead&) = delete;
private:
    bool& flag_;
    bool previous_;
};

struct Plan {
    bool try_batched = false;      ///< call Prefill::draft_kv for this chunk
    const char* why = nullptr;     ///< when `try_batched` is false only because of a missing prerequisite: what is missing
};

/// A single card can gather from its own weights. The last stage of a split needs the native table.
inline Plan plan(bool use_mtp, bool multi_gpu, bool split_batch, bool has_native_embed) {
    if (!use_mtp || (multi_gpu && !split_batch)) return {};
    if (multi_gpu && !has_native_embed)
        return {false, "the split's last stage has no GGUF-form token embedding table (not --native)"};
    return {true, nullptr};
}

}  // namespace strata::program::draft_kv
