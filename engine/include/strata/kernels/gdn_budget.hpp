#pragma once
// Aggregate feedback per GDN ordinal and value head. Sequence state, including
// the outstanding expiry reserve, always belongs to the request.
#include "strata/core/geometry.hpp"
#include <array>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace strata::kernels::gdn_budget {

constexpr int max_capacity = 48;
using Count = unsigned long long;
struct Counter {
    Count visits, committed, live, skipped, overflows, audits, misses, guard, avoided, cold, dense;
};
static_assert(sizeof(Counter) == 11 * sizeof(Count) && sizeof(Count) == 8);

#if defined(__CUDACC__) || defined(__CUDA__)
#define STRATA_GDN_HD __host__ __device__
#else
#define STRATA_GDN_HD
#endif

struct View {
    Counter* heads = nullptr;
    float tolerance = 0.01f;
    int capacity = max_capacity;
    unsigned audit_stride = 64;
    unsigned first_head = 0;
    int width = 48;

    STRATA_GDN_HD View offset(int delta) const {
        View v = *this;
        if (v.heads) v.heads += delta * width;
        v.first_head += delta * width;
        return v;
    }
};
struct Plan {
    float tolerance;
    int capacity;
    bool audit;
};

// A near miss halves the budget, an out-of-budget or invalid measurement
// tightens it twice. It takes eight low-error, productive audits to undo one
// halving. Never grant more than the configured local error limit.
constexpr Count max_guard = 24;
constexpr Count max_cold = 4;
// A full cycle without a matrix skip earns one cycle of dense work.
// Repeated failures extend it. A productive trial cancels the backoff.
STRATA_GDN_HD inline Count next_cold(Count cold, bool useful) {
    return useful ? 0 : (cold < max_cold ? cold + 1 : max_cold);
}
STRATA_GDN_HD inline float budget(float limit, Count guard) {
    const unsigned level = static_cast<unsigned>((guard + 7) / 8);
    return limit * (1.f / static_cast<float>(1u << level));
}
STRATA_GDN_HD inline Count next_guard(Count guard, float limit, float rms, int skipped) {
    const float target = budget(limit, guard);
    if (!(rms >= 0.f && rms <= target * 0.5f)) {
        const Count raised = guard + ((rms >= 0.f && rms <= target) ? 8 : 16);
        return raised < max_guard ? raised : max_guard;
    }
    return guard && skipped > 0 && rms <= target * 0.25f ? guard - 1 : guard;
}
STRATA_GDN_HD inline Plan choose(View v, int h, Count visits, Count guard) {
    return {budget(v.tolerance, guard), v.capacity,
            (visits + v.first_head + static_cast<unsigned>(h)) % v.audit_stride == 0};
}
#undef STRATA_GDN_HD

inline bool enabled() {
    static const bool on = [] {
        const char* p = std::getenv("STRATA_GDN_EXPIRY");
        return p && !std::strcmp(p, "1");
    }();
    return on;
}

inline bool settings(View& out, std::string& err) {
    View v;
    if (const char* p = std::getenv("STRATA_GDN_TOLERANCE")) {
        char* end = nullptr;
        errno = 0;
        v.tolerance = std::strtof(p, &end);
        if (errno || end == p || *end || !(v.tolerance > 0 && v.tolerance <= 2)) {
            err = "STRATA_GDN_TOLERANCE must be a finite number in (0, 2]";
            return false;
        }
    }
    auto integer = [&](const char* name, int& dst, int hi) {
        const char* p = std::getenv(name);
        if (!p) return true;
        char* end = nullptr;
        errno = 0;
        const long n = std::strtol(p, &end, 10);
        if (errno || end == p || *end || n < 1 || n > hi) {
            err = std::string(name) + " must be an integer from 1 to " + std::to_string(hi);
            return false;
        }
        dst = static_cast<int>(n);
        return true;
    };
    int stride = static_cast<int>(v.audit_stride);
    if (!integer("STRATA_GDN_CAPACITY", v.capacity, max_capacity) ||
        !integer("STRATA_GDN_AUDIT", stride, INT32_MAX)) return false;
    v.audit_stride = static_cast<unsigned>(stride);
    out = v;
    return true;
}

namespace history {

enum class Read { Missing, Loaded, Invalid };

// The caller chooses a model-specific prefix. Distinguish equal-sized stage
// ranges by their global ordinal, and reject incompatible geometry/settings.
struct Profile {
    std::string path;
    std::array<Count, 16> header;
    std::size_t count;

    Profile(const char* base, int device, int first, int layers, View v,
            const core::ModelGeometry& g = core::kCompiledGeometry)
        : count(static_cast<std::size_t>(layers) * v.width) {
        if (base && *base && device >= 0)
            path = std::string(base) + ".gpu" + std::to_string(device) +
                   ".gdn" + std::to_string(first) + "-" + std::to_string(first + layers);
        std::uint32_t tolerance;
        std::memcpy(&tolerance, &v.tolerance, sizeof tolerance);
        header = {0x504e4447, 1, count, Count(device), Count(first), Count(layers),
                  Count(g.family), Count(g.n_layers), Count(g.n_embd), Count(g.qsa_interval),
                  Count(g.ssm_k_heads), Count(g.ssm_v_heads), Count(g.ssm_state_size),
                  tolerance, Count(v.capacity), v.audit_stride};
    }

    Count checksum(const Counter* counters) const {
        const auto* bytes = reinterpret_cast<const unsigned char*>(counters);
        Count sum = 14695981039346656037ull;
        for (std::size_t i = 0; i < count * sizeof(Counter); ++i)
            sum = (sum ^ bytes[i]) * 1099511628211ull;
        return sum;
    }

    Read read(Counter* out) const {
        if (path.empty()) return Read::Missing;
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return errno == ENOENT ? Read::Missing : Read::Invalid;
        // Do not allocate from, or partially apply, untrusted file dimensions.
        std::vector<Counter> tmp(count);
        decltype(header) hdr{};
        Count sum = 0;
        const bool ok = std::fread(hdr.data(), sizeof hdr, 1, f) == 1 && hdr == header &&
            std::fread(tmp.data(), sizeof(Counter), count, f) == count &&
            std::fread(&sum, sizeof sum, 1, f) == 1 && std::fgetc(f) == EOF && !std::ferror(f);
        if (std::fclose(f) || !ok || sum != checksum(tmp.data())) return Read::Invalid;
        for (const Counter& c : tmp)
            if (c.guard > max_guard || c.cold > max_cold) return Read::Invalid;
        std::memcpy(out, tmp.data(), count * sizeof(Counter));
        return Read::Loaded;
    }

    bool write(const Counter* data) const {
        namespace fs = std::filesystem;
        if (path.empty() || !count || !data) return false;
        std::error_code ec;
        const auto parent = fs::path(path).parent_path();
        if (!parent.empty()) fs::create_directories(parent, ec);
        if (ec) return false;
#ifdef _WIN32
        const auto tmp = path + ".tmp." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        std::FILE* f = std::fopen(tmp.c_str(), "wbx");
        if (!f) return false;
#else
        // mkstemp creates the file with mode 0600 on the destination volume.
        auto tmp = path + ".tmp.XXXXXX";
        const int fd = ::mkstemp(tmp.data());
        if (fd < 0) return false;
        std::FILE* f = ::fdopen(fd, "wb");
        if (!f) { ::close(fd); std::remove(tmp.c_str()); return false; }
#endif
        const Count sum = checksum(data);
        bool ok = std::fwrite(header.data(), sizeof header, 1, f) == 1 &&
                  std::fwrite(data, sizeof(Counter), count, f) == count &&
                  std::fwrite(&sum, sizeof sum, 1, f) == 1;
#ifndef _WIN32
        ok = ok && std::fflush(f) == 0 && ::fsync(fd) == 0;
#endif
        if (std::fclose(f) || !ok) { std::remove(tmp.c_str()); return false; }
        fs::rename(tmp, path, ec);
        if (ec) std::remove(tmp.c_str());
        return !ec;
    }
};

}  // namespace history

// Initialize before graph capture. The stage allocation outlives every graph
// referencing it. Call destroy after draining the verifier's streams.
struct Policy;
bool init(Policy*& policy, int first_gdn, int n_gdn, std::string& err);
View layer(Policy* policy, int global_gdn);
void destroy(Policy*& policy);

}  // namespace strata::kernels::gdn_budget
