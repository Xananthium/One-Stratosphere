// Immutable Flash-Next calibration for five consecutive hyper-connection reads.
#pragma once
#include "strata/kernels/fused_gr.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace strata::core {
struct Gate6Pack {
    static constexpr int width = 10240, low = 320;
    static constexpr int rows = kernels::kGate6Rank * (low + width) + width;
    static constexpr int slots = rows + kernels::kGate6Keep;
    static constexpr size_t matrix_bytes = (low / 32) * 34 * width;
    uint64_t matrix = 0, identity = 0;
    std::vector<float> table;
    std::string error;

    // FNV-1a for accidental mismatches, consistent with the offline writer.
    static uint64_t fingerprint(const void* data, size_t n) {
        const auto* p = static_cast<const unsigned char*>(data);
        uint64_t h = 14695981039346656037ull;
        for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
        return h;
    }
    static Gate6Pack read(const char* path) {
        Gate6Pack out;
        if (!path || !*path) return out;
        std::ifstream f(path, std::ios::binary);
        char magic[8];
        out.table.resize(slots + width);
        if (!f.read(magic, 8) || std::memcmp(magic, "OSG6Q801", 8) ||
            !f.read(reinterpret_cast<char*>(&out.matrix), 8) ||
            !f.read(reinterpret_cast<char*>(&out.identity), 8) ||
            !f.read(reinterpret_cast<char*>(out.table.data()), slots * sizeof(float)) ||
            f.peek() != std::char_traits<char>::eof() ||
            fingerprint(out.table.data(), slots * sizeof(float)) != out.identity) {
            out.error = "invalid or unreadable Gate6 pack (format, length or checksum)";
            return out;
        }
        for (int i = 0; i < rows; ++i) {
            if (!std::isfinite(out.table[i])) {
                out.error = "non-finite Gate6 factor";
                return out;
            }
        }
        // Derive the reverse lookup from validated indices only.
        float last = -1;
        for (int j = 0; j < kernels::kGate6Keep; ++j) {
            float id = out.table[rows + j];
            if (!(id > last && id < width && std::floor(id) == id)) {
                out.error = "expected sorted, unique Gate6 row indices in [0, 10240)";
                return out;
            }
            out.table[slots + static_cast<int>(id)] = static_cast<float>(j + 1);
            last = id;
        }
        return out;
    }
};

struct Gate6Set {
    static constexpr int first = 45, last = 47, count = 5;
    // Survey both reads of each layer on the final stage of the 17,34 split.
    // The approximation remains confined to the original five reads.
    static constexpr int survey_first = 34, survey_count = 2 * (last - survey_first + 1);
    static constexpr int survey_offset = 2 * (first - survey_first);
    static_assert(survey_offset + count <= survey_count);
    static constexpr int sample_stride = 2 + Gate6Pack::low + Gate6Pack::width;
    static constexpr int index(int layer, int half) { return (layer - first) * 2 + half; }
    static constexpr size_t bytes = (Gate6Pack::slots + Gate6Pack::width) * sizeof(float);
    std::array<Gate6Pack, count> packs;
    std::string learn, survey, error;
    bool enabled = false;
    uint64_t identity = 0;

    int sample_first() const { return survey.empty() ? first : survey_first; }
    int sample_count() const { return survey.empty() ? count : survey_count; }
    int sample_index(int layer, int half) const { return 2 * (layer - sample_first()) + half; }
    int pack_offset() const { return survey.empty() ? 0 : survey_offset; }

    static Gate6Set read(const char* dir, const char* train, const char* observe = nullptr) {
        Gate6Set out;
        if (train) out.learn = train;
        if (observe) out.survey = observe;
        if (!dir || !*dir) return out;
        std::array<uint64_t, count> ids{};
        for (int i = 0; i < count; ++i) {
            auto name = std::to_string(first + i / 2) + (i % 2 ? "-ffn.g6" : "-attn.g6");
            out.packs[i] = Gate6Pack::read((std::string(dir) + "/" + name).c_str());
            if (!out.packs[i].error.empty()) {
                out.error = name + ": " + out.packs[i].error;
                return out;
            }
            ids[i] = out.packs[i].identity;
        }
        out.identity = Gate6Pack::fingerprint(ids.data(), sizeof(ids));
        out.enabled = true;
        return out;
    }
    static const Gate6Set& configured() {
        static const auto set = read(std::getenv("STRATA_HC_GATE6"), std::getenv("STRATA_HC_GATE6_LEARN"),
                                     std::getenv("STRATA_HC_GATE6_SURVEY"));
        return set;
    }
};
}  // namespace strata::core
