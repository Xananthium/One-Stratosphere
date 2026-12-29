#pragma once

// A captured window owns its kernel topology. Only the arguments referring to
// a live session or pipeline transfer change. Index them once at capture so
// replays never walk the graph, clone a graph, or move a session.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include <cstring>
#include <string>

namespace strata::core {

// STRATA_GRAPH_PRIO: the capture and graph queries by CUDA version (13 renamed the edge-data forms: the same split as
// verify_kernels.cu's and the PDL edge check above).  Nothing is returned for the edge data.
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
inline cudaError_t prio_capture_deps(cudaStream_t s, cudaStreamCaptureStatus* st, const cudaGraphNode_t** deps, size_t* n) {
#if CUDART_VERSION >= 13000
    return cudaStreamGetCaptureInfo(s, st, nullptr, nullptr, deps, nullptr, n);
#elif CUDART_VERSION >= 12030
    return cudaStreamGetCaptureInfo_v3(s, st, nullptr, nullptr, deps, nullptr, n);
#else
    return cudaStreamGetCaptureInfo_v2(s, st, nullptr, nullptr, deps, n);
#endif
}
inline cudaError_t prio_node_deps(cudaGraphNode_t node, cudaGraphNode_t* deps, size_t* n) {
#if CUDART_VERSION >= 13000
    return cudaGraphNodeGetDependencies(node, deps, nullptr, n);
#elif CUDART_VERSION >= 12030
    return cudaGraphNodeGetDependencies_v2(node, deps, nullptr, n);
#else
    return cudaGraphNodeGetDependencies(node, deps, n);
#endif
}
#endif

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040 && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL) && !defined(STRATA_GPU_METAL)
#define STRATA_REPLAY_BINDINGS 1

// Index only straight-line optional sections. A section can start after a join,
// but no fork or join may occur inside one. Keep all boundary dependencies.
struct ExpertReplay {
    std::vector<cudaGraphNode_t> nodes[2];
    int active = -1;

    template<class Launch>
    bool section(cudaStream_t stream, bool gpu, Launch launch, std::string& err) {
        auto frontier = [&](std::vector<cudaGraphNode_t>& out) {
            cudaStreamCaptureStatus status{};
            const cudaGraphNode_t* deps = nullptr;
            size_t n = 0;
            if (prio_capture_deps(stream, &status, &deps, &n) != cudaSuccess ||
                status != cudaStreamCaptureStatusActive || !n) return false;
            out.assign(deps, deps + n);
            return true;
        };
        auto fail = [&] { err = "verify: invalid CUDA expert graph section"; return false; };
        std::vector<cudaGraphNode_t> before, tail;
        if (!frontier(before)) return fail();
        launch();
        if (!frontier(tail) || before == tail) return fail();
        do {
            if (tail.size() != 1) return fail();
            auto node = tail.front();
            cudaGraphNodeType type;
            if (cudaGraphNodeGetType(node, &type) != cudaSuccess ||
                (type != cudaGraphNodeTypeKernel && type != cudaGraphNodeTypeMemcpy)) return fail();
            nodes[gpu].push_back(node);
            size_t n = 0;
            if (prio_node_deps(node, nullptr, &n) != cudaSuccess || !n) return fail();
            tail.resize(n);
            if (prio_node_deps(node, tail.data(), &n) != cudaSuccess) return fail();
        } while (!std::is_permutation(before.begin(), before.end(), tail.begin(), tail.end()));
        return true;
    }

    cudaError_t configure(cudaGraphExec_t exec, bool gpu) {
        if (nodes[0].empty() || nodes[1].empty()) return cudaErrorInvalidValue;
        active = -1;  // a partial switch must never appear usable
        for (int arm : {0, 1})
            for (auto node : nodes[arm])
                if (auto e = cudaGraphNodeSetEnabled(exec, node, arm == gpu); e != cudaSuccess) return e;
        active = gpu;
        return cudaSuccess;
    }

    bool select(cudaGraphExec_t exec, bool gpu, std::string& err) {
        if (active == gpu) return true;
        const auto e = configure(exec, gpu);
        if (e == cudaSuccess) return true;
        err = std::string("verify: switching CUDA expert mode: ") + cudaGetErrorString(e);
        return false;
    }
};

struct ReplayBindings {
    ExpertReplay experts;
    using Word = uintptr_t;
    using Table = std::vector<std::vector<Word>>;
    struct Field { int arg; size_t offset; int row; size_t column; };
    struct Node {
        cudaGraphNode_t handle;
        cudaKernelNodeParams kernel{};
        std::vector<void*> args;
        std::vector<std::vector<Word>> owned;
        std::vector<Field> fields;
        int rope_arg = -1, rope_row = -1;
    };
    cudaGraph_t graph = nullptr;
    std::vector<Node> changes;
    std::vector<int> last;
    int base = -1;
    ~ReplayBindings() { if (graph) cudaGraphDestroy(graph); }

    // Source nodes must remain alive for cudaGraphExecKernelNodeSetParams.
    // CUDA owns their argument arrays. Only copy the few mutable arguments.
    bool index(cudaGraph_t source, const Table& table, const int* rows, int n, int hand,
               const std::vector<int>& rope, std::string& err) {
        graph = source;
        last.assign(rows, rows+n);
        base = hand;
        struct Location { int row; size_t column; };
        std::unordered_map<Word, Location> loc;
        for (int i = 0; i <= n; ++i) {
            if (i && i < n && rows[i] == rows[i-1]) continue;
            const auto& values = table[i == n ? hand : rows[i]];
            for (size_t j = 0; j < values.size(); ++j)
                if (values[j]) loc.emplace(values[j], Location{i,j});
        }
        size_t count = 0;
        if (cudaGraphGetNodes(graph, nullptr, &count) != cudaSuccess) return false;
        std::vector<cudaGraphNode_t> nodes(count);
        if (cudaGraphGetNodes(graph, nodes.data(), &count) != cudaSuccess) return false;
        std::unordered_map<void*,std::vector<size_t>> sizes;
        for (auto handle : nodes) {
            cudaGraphNodeType type;
            if (cudaGraphNodeGetType(handle, &type) != cudaSuccess) return false;
            if (type != cudaGraphNodeTypeKernel) continue;
            Node node{};
            node.handle = handle;
            auto& k = node.kernel;
            if (cudaGraphKernelNodeGetParams(handle, &k) != cudaSuccess || k.extra) {
                err = "verify: CUDA graph kernel argument layout unavailable";
                return false;
            }
            auto ins = sizes.try_emplace(k.func);
            auto& sz = ins.first->second;
            if (ins.second) {
                size_t off, bytes;
                while (cudaFuncGetParamInfo(k.func, sz.size(), &off, &bytes) == cudaSuccess)
                    sz.push_back(bytes);
                const auto ce = cudaGetLastError(); // end of signature
                if (sz.empty() && k.kernelParams) {
                    err = std::string("verify: CUDA kernel parameter metadata: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
            for (int a = 0; a < (int)sz.size(); ++a) {
                const auto* data = static_cast<const unsigned char*>(k.kernelParams[a]);
                for (size_t o = 0; o + sizeof(Word) <= sz[a]; o += sizeof(Word)) {
                    Word ptr;
                    std::memcpy(&ptr, data+o, sizeof ptr);
                    const auto found = loc.find(ptr);
                    if (found == loc.end()) continue;
                    const auto field = found->second;
                    if (node.fields.empty() || node.fields.back().arg != a) {
                        if (node.args.empty()) node.args.assign(k.kernelParams, k.kernelParams + sz.size());
                        auto& storage = node.owned.emplace_back((sz[a] + sizeof(Word)-1)/sizeof(Word));
                        std::memcpy(storage.data(), data, sz[a]);
                        node.args[a] = storage.data();
                    }
                    node.fields.push_back({a,o,field.row,field.column});
                }
            }
            if (node.fields.empty()) continue;
            // native_qsa_indexer_append_steps is the only slot kernel taking
            // an M-RoPE region as a scalar. Match its tail and the exact ABI.
            if (sz.size() > 10 && sz[4] == sizeof(int32_t)) {
                for (const auto& f : node.fields) {
                    if (f.row >= n || f.arg != 7 || f.offset || !rope[rows[f.row]]) continue;
                    int32_t arg;
                    std::memcpy(&arg, k.kernelParams[4], sizeof arg);
                    if (arg != rope[rows[f.row]]) continue;
                    node.rope_arg = 4;
                    node.rope_row = f.row;
                    node.args[4] = node.owned.emplace_back(1).data();
                }
            }
            changes.push_back(std::move(node));
        }
        if (changes.empty()) err = "verify: no bindable CUDA session arguments";
        return !changes.empty();
    }

    bool bind(cudaGraphExec_t exec, const Table& table, const int* rows, int n, int hand,
              const std::vector<int>& rope, std::string& err) {
        if (base == hand && std::equal(last.begin(), last.end(), rows)) return true;
        for (auto& nd : changes) {
            bool changed = false;
            for (auto f : nd.fields) {
                int slot = f.row == n ? hand : rows[f.row];
                if (slot == (f.row == n ? base : last[f.row])) continue;
                const Word value = table[slot][f.column];
                std::memcpy(static_cast<unsigned char*>(nd.args[f.arg]) + f.offset, &value, sizeof value);
                changed = true;
            }
            if (!changed) continue;
            if (nd.rope_arg >= 0) {
                int arg = rope[rows[nd.rope_row]];
                std::memcpy(nd.args[nd.rope_arg], &arg, sizeof arg);
            }
            nd.kernel.kernelParams = nd.args.data();
            const auto ce = cudaGraphExecKernelNodeSetParams(exec, nd.handle, &nd.kernel);
            if (ce != cudaSuccess) {
                err = std::string("verify: rebinding a CUDA graph: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        base = hand;
        last.assign(rows, rows+n);
        return true;
    }
};
#endif
} // namespace strata::core
