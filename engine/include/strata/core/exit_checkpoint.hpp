// A single worker owns the aggregate snapshot. The caller owns the payload layout.
#pragma once

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace strata::core::exit_checkpoint {
namespace detail {

// Magic and format version, then little-endian model binding, byte count and
// FNV-1a checksum over the preceding 24 bytes and the opaque payload.
using Header = std::array<unsigned char, 32>;
inline void put64(unsigned char* dst, uint64_t x) {
    for (int i = 0; i < 8; ++i) dst[i] = static_cast<unsigned char>(x >> (8 * i));
}

inline Header header(uint64_t model, size_t bytes) {
    Header h{};
    std::memcpy(h.data(), "OSEXIT01", 8);
    put64(h.data() + 8, model);
    put64(h.data() + 16, bytes);
    return h;
}

inline void seal(Header& h, const void* payload, size_t bytes) {
    uint64_t hash = 14695981039346656037ULL;
    auto add = [&](const unsigned char* p, size_t n) {
        for (size_t i = 0; i < n; ++i) hash = (hash ^ p[i]) * 1099511628211ULL;
    };
    add(h.data(), 24);
    add(static_cast<const unsigned char*>(payload), bytes);
    put64(h.data() + 24, hash);
}

inline void validate(const std::string& path, const void* payload, size_t bytes) {
    if (path.empty() || path.find('\0') != std::string::npos || (bytes && !payload))
        throw std::invalid_argument("invalid exit checkpoint path or buffer");
}

[[noreturn]] inline void fail(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

struct File {
    int fd;
    explicit File(int fd) : fd(fd) {}
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() { if (fd >= 0) ::close(fd); }

    template<class Byte, class Operation>
    void transfer(Byte* p, size_t n, Operation op) const {
        while (n) {
            const ssize_t done = op(fd, p, n);
            if (done < 0 && errno == EINTR) continue;
            if (done < 0) fail("exit checkpoint I/O");
            if (!done) throw std::runtime_error("short exit checkpoint I/O");
            p += done;
            n -= static_cast<size_t>(done);
        }
    }
};

}  // namespace detail

// Validate into scratch space so a failed restore never changes live aggregates.
inline bool load(const std::string& path, uint64_t model, void* payload, size_t bytes) {
    detail::validate(path, payload, bytes);
    detail::File file(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
    if (file.fd < 0) {
        if (errno == ENOENT) return false;
        detail::fail("open exit checkpoint");
    }
    struct stat st{};
    if (::fstat(file.fd, &st)) detail::fail("inspect exit checkpoint");
    detail::Header actual{}, expected = detail::header(model, bytes);
    if (!S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(actual.size()) ||
        static_cast<uint64_t>(st.st_size) - actual.size() != bytes)
        throw std::runtime_error("invalid exit checkpoint file or size");
    file.transfer(actual.data(), actual.size(), ::read);
    if (std::memcmp(actual.data(), expected.data(), 24))
        throw std::runtime_error("exit checkpoint format, version, model or size mismatch");
    std::vector<unsigned char> buffer(bytes);
    file.transfer(buffer.data(), bytes, ::read);
    detail::seal(expected, buffer.data(), bytes);
    if (actual != expected) throw std::runtime_error("exit checkpoint checksum mismatch");
    if (bytes) std::memcpy(payload, buffer.data(), bytes);
    return true;
}

inline void save(const std::string& path, uint64_t model, const void* payload, size_t bytes) {
    detail::validate(path, payload, bytes);
    struct stat st{};
    if (::lstat(path.c_str(), &st) == 0) {
        if (!S_ISREG(st.st_mode)) throw std::runtime_error("exit checkpoint must be a regular file");
    } else if (errno != ENOENT) {
        detail::fail("inspect exit checkpoint destination");
    }
    auto h = detail::header(model, bytes);
    detail::seal(h, payload, bytes);
    std::string tmp = path + ".tmp.XXXXXX";
    detail::File file(::mkstemp(tmp.data()));
    if (file.fd < 0) detail::fail("create exit checkpoint");
    try {
        if (::fchmod(file.fd, 0600)) detail::fail("set exit checkpoint permissions");
        file.transfer(h.data(), h.size(), ::write);
        file.transfer(static_cast<const unsigned char*>(payload), bytes, ::write);
        if (::fsync(file.fd)) detail::fail("sync exit checkpoint");
        if (::close(std::exchange(file.fd, -1))) detail::fail("close exit checkpoint");
        if (::rename(tmp.c_str(), path.c_str())) detail::fail("publish exit checkpoint");
    } catch (...) {
        ::unlink(tmp.c_str());
        throw;
    }
}

}  // namespace strata::core::exit_checkpoint
