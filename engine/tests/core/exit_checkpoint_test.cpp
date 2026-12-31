#include "strata/core/exit_checkpoint.hpp"

#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace fs = std::filesystem;
namespace checkpoint = strata::core::exit_checkpoint;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); ++failures; } } while (0)

template<class F> static bool rejected(F fn) {
    try { fn(); }
    catch (const std::exception&) { return true; }
    return false;
}

int main() {
    std::string name = (fs::temp_directory_path() / "exit-checkpoint.XXXXXX").string();
    if (!::mkdtemp(name.data())) return 1;
    const fs::path dir(name);
    const std::string path = (dir / "stats.bin").string();
    constexpr uint64_t model = 0x0102030405060708ULL;
    using Bytes = std::array<unsigned char, 5>;
    const Bytes first{0, 255, 128, 19, 7}, second{9, 8, 7, 6, 5};
    Bytes out = second;
    auto restore = [&] { return checkpoint::load(path, model, out.data(), out.size()); };
    CHECK(!restore() && out == second);
    checkpoint::save(path, model, first.data(), first.size());
    CHECK(restore() && out == first);
    using P = fs::perms;
    CHECK((fs::status(path).permissions() & P::mask) == (P::owner_read | P::owner_write));

    // Independent golden bytes pin the version, byte order and checksum.
    const unsigned char fixture[]{
        'O','S','E','X','I','T','0','1', 8,7,6,5,4,3,2,1, 5,0,0,0,0,0,0,0,
        0x1e,0xe1,0x83,0x0a,0x05,0x15,0x70,0xfb, 0,255,128,19,7
    };
    const std::string golden(reinterpret_cast<const char*>(fixture), sizeof(fixture));
    std::ifstream previous(path, std::ios::binary);
    checkpoint::save(path, model, second.data(), second.size());
    CHECK(restore() && out == second);
    // An open reader still sees the complete original inode after replacement.
    CHECK(std::string(std::istreambuf_iterator<char>(previous), {}) == golden);
    CHECK(rejected([&] { checkpoint::save(path, model, nullptr, 1); }));
    CHECK(restore() && out == second);
    CHECK(rejected([&] { checkpoint::load(path, model + 1, out.data(), out.size()); }));
    CHECK(rejected([&] { checkpoint::load(path, model, out.data(), out.size() - 1); }));
    CHECK(out == second);

    auto malformed = [&](const std::string& data) {
        std::ofstream(path, std::ios::binary) << data;
        CHECK(rejected(restore));
        CHECK(out == second);
    };
    for (size_t i = 0; i < golden.size(); ++i) {
        std::string changed = golden;
        changed[i] ^= 1;
        malformed(changed);
        malformed(golden.substr(0, i));
    }
    malformed(golden + 'x');
    checkpoint::save(path, model, nullptr, 0);
    CHECK(checkpoint::load(path, model, nullptr, 0));
    for (const auto& entry : fs::directory_iterator(dir)) CHECK(entry.path() == path);

    fs::remove(path);
    fs::create_symlink(dir / "missing", path);
    CHECK(rejected(restore));
    CHECK(rejected([&] { checkpoint::save(path, model, first.data(), first.size()); }));
    CHECK(fs::is_symlink(path) && !fs::exists(dir / "missing"));
    fs::remove(path);
    fs::create_directory(path);
    CHECK(rejected(restore));
    CHECK(rejected([&] { checkpoint::save(path, model, first.data(), first.size()); }));
    fs::remove_all(dir);
    if (!failures) std::puts("exit_checkpoint_test: OK");
    return failures ? 1 : 0;
}
