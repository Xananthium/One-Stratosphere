// Move a stopped learner's stage snapshots between the 24 and 17,34 splits.
// c++ -O2 -std=c++17 -Iengine/include tools/repartition_exits.cpp -o /tmp/repartition_exits
#include "strata/core/exit_checkpoint.hpp"
#include "strata/core/gate6.hpp"
#include "strata/kernels/exit_layout.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <vector>

namespace {
namespace cp = strata::core::exit_checkpoint;
namespace q6 = strata::kernels::q6_lookup;
namespace fs = std::filesystem;
using namespace strata::kernels::exit_learner;
using std::string;

constexpr auto usage =
    "repartition_exits --from lab|home --src PREFIX --dst NEW_PREFIX --q6 PACK "
    "--source-gate DIR|none [--target-gate DIR|none --allow-gate-change]";
const std::vector<int> lab{0, 24, 48}, home{0, 17, 34, 48};

string hex64(uint64_t value) {
    std::ostringstream s;
    s << std::hex << std::setfill('0') << std::setw(16) << value;
    return s.str();
}

uint64_t gate_id(const string& dir) {
    if (dir == "none") return 0;
    auto gate = strata::core::Gate6Set::read(dir.c_str(), nullptr);
    if (!gate.enabled) throw std::runtime_error("Gate6: " + gate.error);
    return gate.identity;
}

q6::Header read_pack(const string& path) {
    q6::Header h, expected;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (f.tellg() != std::streamoff(sizeof(h) + q6::payload_bytes) ||
        !f.seekg(0).read(reinterpret_cast<char*>(&h), sizeof(h)) ||
        std::memcmp(h.magic, expected.magic, sizeof(h.magic)))
        throw std::runtime_error("invalid Q6 lookup header or length");
    std::vector<char> payload(q6::payload_bytes);
    if (!f.read(payload.data(), payload.size()) ||
        q6::fingerprint(payload.data(), payload.size()) != h.payload)
        throw std::runtime_error("Q6 lookup payload mismatch");
    return h;
}

void validate(const Parameters& p, int layers) {
    const auto& stats = p.stats;
    Count rows = stats.rows;
    for (int i = 0; i <= Depths; ++i) {
        const auto n = stats.histogram[i];
        if (n > rows || (i > layers && n)) throw std::runtime_error("invalid histogram");
        rows -= n;
    }
    if (rows || stats.accepted > stats.proposed) throw std::runtime_error("invalid stage totals");
    for (int i = 0; i < layers; ++i) {
        const auto& t = p.test[i];
        const auto& r = p.response[i];
        if (!std::isfinite(t.bias) || !std::isfinite(t.energy) || t.energy < 0 ||
            !std::isfinite(t.observations) || t.observations < 0 || std::floor(t.observations) != t.observations)
            throw std::runtime_error("invalid action learner");
        for (int d = 0; d < Width; ++d) {
            if (!std::isfinite(t.w[d]) || !std::isfinite(r.count[d]) ||
                r.count[d] < 0 || std::floor(r.count[d]) != r.count[d] ||
                !std::isfinite(r.mean_x[d]) || !std::isfinite(r.mean_y[d]) ||
                !std::isfinite(r.xx[d]) || r.xx[d] < 0 || !std::isfinite(r.xy[d]))
                throw std::runtime_error("invalid response or action coefficient");
        }
    }
}

string suffix(int first, int end) {
    return "." + std::to_string(first) + "-" + std::to_string(end - 1);
}

// Write privately first. link(2) refuses any existing target, including
// symlinks. The manifest is the last file published and marks a complete set.
struct Output {
    string dst, tmp;
    std::vector<string> names;
    explicit Output(const string& prefix) : dst(prefix), tmp(prefix + ".tmp.XXXXXX") {
        if (!::mkdtemp(tmp.data())) throw std::system_error(errno, std::generic_category(), "create workspace");
    }
    ~Output() {
        std::error_code ec;
        fs::remove_all(tmp, ec);
    }
    string stage(const string& name) {
        names.push_back(name);
        return tmp + "/" + name;
    }
    void publish() const {
        for (const auto& name : names) {
            if (::link((tmp + "/" + name).c_str(), (dst + name).c_str()) == 0) continue;
            const int err = errno;
            for (const auto& prior : names) {
                if (prior == name) break;
                struct stat a{}, b{};
                const string file = dst + prior;
                if (!::lstat((tmp + "/" + prior).c_str(), &a) && !::lstat(file.c_str(), &b) &&
                    a.st_dev == b.st_dev && a.st_ino == b.st_ino)
                    ::unlink(file.c_str());
            }
            throw std::system_error(err, std::generic_category(), "publish " + dst + name);
        }
    }
};
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && string(argv[1]) == "--help") {
        std::cout << usage << '\n';
        return 0;
    }
    const uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
        throw std::runtime_error("little-endian host required");
    bool allow = false;
    std::map<string, string> args;
    for (int i = 1; i < argc; ++i) {
        const string flag = argv[i];
        if (flag == "--allow-gate-change" && !allow) { allow = true; continue; }
        if ((flag != "--src" && flag != "--dst" && flag != "--q6" && flag != "--from" &&
             flag != "--source-gate" && flag != "--target-gate") ||
            ++i >= argc || !*argv[i] || !args.emplace(flag, argv[i]).second)
            throw std::invalid_argument(usage);
    }
    const bool from_lab = args["--from"] == "lab";
    if ((!from_lab && args["--from"] != "home") || !args.count("--src") || !args.count("--dst") ||
        !args.count("--source-gate") || !args.count("--q6") || args["--src"] == args["--dst"])
        throw std::invalid_argument(usage);
    const auto& src = from_lab ? lab : home;
    const auto& dst = from_lab ? home : lab;
    const auto before = gate_id(args["--source-gate"]);
    const auto after = args.count("--target-gate") ? gate_id(args["--target-gate"]) : before;
    if (before != after && !allow) throw std::runtime_error("gate change requires --allow-gate-change");
    const auto header = read_pack(args["--q6"]);
    std::ostringstream record;
    record << "format=OSEXIT01\nlearner=2\nfrom=" << args["--from"] << "\nweights=" << hex64(header.weights)
           << "\nq6_payload=" << hex64(header.payload) << "\nsource_gate=" << hex64(before)
           << "\ntarget_gate=" << hex64(after) << "\nchanged_gate=" << (before != after)
           << "\nallow_gate_change=" << allow << "\ntelemetry=reset\n";
    auto p = std::make_unique<Parameters>();
    std::vector<Test> tests(48);
    std::vector<Response> responses(48);
    for (size_t i = 1; i < src.size(); ++i) {
        const int a = src[i-1], b = src[i];
        const auto name = suffix(a, b);
        const auto key = checkpoint_key(before, header, a, b);
        if (!cp::load(args["--src"] + name, key, p.get(), sizeof(*p)))
            throw std::runtime_error("missing source " + name);
        validate(*p, b-a);
        std::memcpy(&tests[a], p->test, (b-a) * sizeof(Test));
        std::memcpy(&responses[a], p->response, (b-a) * sizeof(Response));
        record << "input" << name << "=" << hex64(q6::fingerprint(p.get(), sizeof(*p)))
               << " rows=" << p->stats.rows << '\n';
    }
    Output out(args["--dst"]);
    auto readback = std::make_unique<Parameters>();
    for (size_t i = 1; i < dst.size(); ++i) {
        const int a = dst[i-1], b = dst[i];
        const auto name = suffix(a, b);
        const auto key = checkpoint_key(after, header, a, b);
        // A stage-wide histogram cannot be split across new boundaries.
        std::memset(p.get(), 0, sizeof(*p));
        std::memcpy(p->test, &tests[a], (b-a) * sizeof(Test));
        std::memcpy(p->response, &responses[a], (b-a) * sizeof(Response));
        const auto file = out.stage(name);
        cp::save(file, key, p.get(), sizeof(*p));
        if (!cp::load(file, key, readback.get(), sizeof(*p)) || std::memcmp(p.get(), readback.get(), sizeof(*p)))
            throw std::runtime_error("readback failed " + name);
        record << "output" << name << "=" << hex64(q6::fingerprint(p.get(), sizeof(*p))) << '\n';
    }
    std::ofstream manifest(out.stage(".provenance"));
    manifest.exceptions(std::ios::badbit | std::ios::failbit);
    manifest << record.str();
    manifest.close();
    out.publish();
    std::cout << record.str();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "repartition_exits: " << e.what() << '\n';
    return 1;
}
