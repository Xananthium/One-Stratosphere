#pragma once
// Host-only persistence for aggregate QSA selection counters. The caller supplies
// a model- and layout-specific base path. Each CUDA device owns a separate file.
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <string>
#include <vector>

namespace strata::kernels::two_pass {

enum class ProfileRead { Missing, Loaded, Invalid };

inline std::string profile_path(const std::string& base, int device) {
    if (base.empty() || device < 0) return {};
    return base + ".gpu" + std::to_string(device);
}

namespace profile_detail {
using Counter = unsigned long long;
static_assert(sizeof(Counter) == 8);
using Header = std::array<std::uint32_t, 3>;

// Little-endian as in the expert profile. A different byte order fails the magic check.
inline Header header(std::size_t count) {
    return {0x50415351u, 1u, static_cast<std::uint32_t>(count)};  // "QSAP", version, count
}

inline bool valid(const std::string& path, const Counter* data, std::size_t count) {
    return !path.empty() && path.find('\0') == std::string::npos && data && count &&
           count <= UINT32_MAX && count <= SIZE_MAX / sizeof(Counter);
}

// FNV-1a over the payload detects corruption even when the length is unchanged.
inline std::uint64_t checksum(const Counter* data, std::size_t count) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(data);
    std::uint64_t sum = 14695981039346656037ULL;
    for (std::size_t i = 0; i < count * sizeof(Counter); ++i)
        sum = (sum ^ bytes[i]) * 1099511628211ULL;
    return sum;
}

// As for expert routes, retain the first successful save of each UTC day.
// Use an independent copy so damage to the live file cannot affect the baseline.
inline void snapshot(const std::string& path) {
    namespace fs = std::filesystem;
    const auto now = std::time(nullptr);
    std::tm utc{};
#ifdef _WIN32
    if (gmtime_s(&utc, &now) != 0) return;
#else
    if (!gmtime_r(&now, &utc)) return;
#endif
    char day[16]{};
    if (!std::strftime(day, sizeof day, "%Y-%m-%d.bin", &utc)) return;
    const fs::path dir = path + ".history", dst = dir / day;
    std::error_code ec;
    if (fs::exists(dst, ec)) return;
    fs::create_directory(dir, ec);
    if (!ec) fs::copy_file(path, dst, fs::copy_options::skip_existing, ec);
    if (ec) std::fprintf(stderr, "strata: daily QSA snapshot failed: %s\n", ec.message().c_str());
}
}  // namespace profile_detail

inline ProfileRead read_profile(const std::string& path, unsigned long long* data, std::size_t count) {
    if (!profile_detail::valid(path, data, count)) return ProfileRead::Invalid;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return errno == ENOENT ? ProfileRead::Missing : ProfileRead::Invalid;

    // Allocate from the caller's known layout only. Commit after validating the whole file.
    profile_detail::Header hdr{};
    if (std::fread(hdr.data(), sizeof hdr[0], hdr.size(), f) != hdr.size() || hdr != profile_detail::header(count)) {
        std::fclose(f);
        return ProfileRead::Invalid;
    }
    std::vector<unsigned long long> tmp(count);
    std::uint64_t sum = 0;
    const bool ok = std::fread(tmp.data(), sizeof *data, count, f) == count &&
                    std::fread(&sum, sizeof sum, 1, f) == 1 && std::fgetc(f) == EOF && !std::ferror(f);
    if (std::fclose(f) != 0 || !ok || sum != profile_detail::checksum(tmp.data(), count))
        return ProfileRead::Invalid;
    std::memcpy(data, tmp.data(), count * sizeof *data);
    return ProfileRead::Loaded;
}

inline bool write_profile(const std::string& path, const unsigned long long* data, std::size_t count) {
    namespace fs = std::filesystem;
    if (!profile_detail::valid(path, data, count)) return false;
    const auto hdr = profile_detail::header(count);
    const auto sum = profile_detail::checksum(data, count);
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto tmp = path + ".tmp." + std::to_string(id);
    std::error_code ec;
    std::FILE* f = std::fopen(tmp.c_str(), "wbx");
    if (!f && errno == ENOENT) {
        fs::create_directories(fs::path(path).parent_path(), ec);
        if (!ec) f = std::fopen(tmp.c_str(), "wbx");
    }
    if (!f) return false;
    const bool ok = std::fwrite(hdr.data(), sizeof hdr[0], hdr.size(), f) == hdr.size() &&
                    std::fwrite(data, sizeof *data, count, f) == count && std::fwrite(&sum, sizeof sum, 1, f) == 1;
    const bool closed = std::fclose(f) == 0;
    if (ok && closed) fs::rename(tmp, path, ec);
    if (!ok || !closed || ec) {
        fs::remove(tmp, ec);
        return false;
    }
    profile_detail::snapshot(path);
    return true;
}

}  // namespace strata::kernels::two_pass
