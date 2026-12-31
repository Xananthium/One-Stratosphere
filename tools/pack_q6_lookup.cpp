// c++ -O3 -std=c++17 -Iengine/include tools/pack_q6_lookup.cpp -o /tmp/pack_q6_lookup
#include "strata/kernels/q6_lookup.hpp"

#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::kernels::q6_lookup;

static std::vector<char> read(const std::string& path, size_t n, bool shard = false, size_t offset = 0) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> bytes(n);
    if (!f.seekg(offset).read(bytes.data(), n) || (!shard && f.peek() != EOF))
        throw std::runtime_error("bad input size or read error: " + path);
    return bytes;
}

int main(int argc, char** argv) try {
    if (argc != 6) {
        std::cerr << "usage: pack_q6_lookup SHARD OUTPUT_WEIGHT_BYTE_OFFSET BASE_DIR RESIDUAL_DIR OUTPUT\n";
        return 2;
    }
    Header header;
    header.weights = fingerprint(read(argv[1], raw_bytes, true, std::stoull(argv[2])).data(), raw_bytes);
    std::vector<char> payload;
    payload.reserve(payload_bytes);
    auto append = [&](const std::vector<char>& x) { payload.insert(payload.end(), x.begin(), x.end()); };
    append(read(std::string(argv[3]) + "/base.bin", width * sizeof(float)));
    for (int i : {3, 4}) {
        const std::string dir = argv[i];
        append(read(dir + "/transform.bin", transform_bytes));
        const auto codes = read(dir + "/codes.bin", sign_bytes);
        const size_t start = payload.size();
        payload.resize(start + sign_bytes);
        constexpr int tiles = rank / 128;
        for (int t = 0; t < tiles; ++t)
            for (int r = 0; r < vocab; ++r)
                std::memcpy(payload.data() + start + (t * vocab + r) * 16,
                            codes.data() + (r * tiles + t) * 16, 16);
        append(read(dir + "/row.bin", row_bytes));
    }
    header.payload = fingerprint(payload.data(), payload.size());
    std::ofstream out(argv[5], std::ios::binary);
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));
    out.write(payload.data(), payload.size());
    out.close();
    if (!out) throw std::runtime_error("failed to write pack");
    std::cout << payload.size() << " bytes, head " << std::hex << header.weights << ", pack " << header.payload << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
