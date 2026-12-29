// Exercise real stream capture, slot changes and VMM ownership together.
// Run on a CUDA device with the same toolkit as the engine.
#include "strata/core/vmm.hpp"
#include "replay_bindings.hpp"
#include <cstdio>
using namespace strata::core;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"line %d: %s (%s)\n",__LINE__, #x, err.c_str()); return 1; } } while (0)
struct Input { const unsigned* values; };
__global__ void move_value(Input in, unsigned* out) { *out = *in.values + 1; }
int main() {
    std::string err;
    if (cudaSetDevice(0) != cudaSuccess || !vmm_available_on(0)) return 77;
    const auto bytes = vmm_granularity_on(0);
    VmmRange a, b, output;
    auto next = [] { return vmm_chunk_new_on(0); };
    for (auto* p : {&a,&b,&output}) {
        CHECK(p->reserve_on(0,bytes) && p->map_range_from(0,1,next));
    }
    unsigned x = 17, y = 0;
    CHECK(cudaMemcpy(a.base(), &x, sizeof(x), cudaMemcpyHostToDevice) == cudaSuccess);
    VmmChunk spare = 0;
    CHECK(b.alias(0,a,spare) && spare && b.shared(0) && a.shared(0));
    strata::core::VmmRange::Reclaim candidates;
    CHECK(!a.reclaimable(0,candidates) && b.reclaimable(0,candidates));
    CHECK(b.detach(0,spare,true) && !a.shared(0) && !b.shared(0));
    x = 83;
    CHECK(cudaMemcpy(a.base(), &x, sizeof(x), cudaMemcpyHostToDevice) == cudaSuccess);
    cudaStream_t stream;
    cudaGraph_t g;
    cudaGraphExec_t exec;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    move_value<<<1,1,0,stream>>>({(unsigned*)a.base()}, (unsigned*)output.base());
    CHECK(cudaStreamEndCapture(stream,&g) == cudaSuccess);
    CHECK(cudaGraphInstantiate(&exec,g,0) == cudaSuccess);
    ReplayBindings::Table table{{uintptr_t(a.base())},{uintptr_t(b.base())},{uintptr_t(output.base())}};
    ReplayBindings binding;
    const std::vector<int> rope{0,0};
    int row = 0;
    CHECK(binding.index(g,table,&row,1,2,rope,err));
    for (int i = 0; i < 8; ++i) {
        row = i%2;
        CHECK(binding.bind(exec,table,&row,1,2,rope,err));
        CHECK(cudaGraphLaunch(exec,stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(cudaMemcpy(&y,output.base(),sizeof(y),cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(y == (row ? 18 : 84));
    }
    cudaGraphExecDestroy(exec);
    // One executable, alternating expert paths. A disabled copy leaves the sentinel intact.
    ExpertReplay modes;
    unsigned* host = nullptr;
    CHECK(cudaMallocHost(&host, sizeof(*host)) == cudaSuccess);
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    move_value<<<1,1,0,stream>>>({(unsigned*)b.base()}, (unsigned*)output.base());
    CHECK(modes.section(stream, true, [&] {
        move_value<<<1,1,0,stream>>>({(unsigned*)a.base()}, (unsigned*)output.base());
        cudaMemcpyAsync(host, output.base(), sizeof(*host), cudaMemcpyDeviceToHost, stream);
    }, err));
    CHECK(modes.section(stream, false, [&] {
        move_value<<<1,1,0,stream>>>({(unsigned*)output.base()}, (unsigned*)output.base());
    }, err));
    CHECK(cudaStreamEndCapture(stream, &g) == cudaSuccess);
    CHECK(cudaGraphInstantiate(&exec, g, 0) == cudaSuccess);
    CHECK(modes.configure(exec, false) == cudaSuccess);
    for (bool covered : {false, true, true, false, false, true}) {
        *host = 0;
        CHECK(modes.select(exec, covered, err));
        CHECK(cudaGraphLaunch(exec, stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        CHECK(cudaMemcpy(&y, output.base(), sizeof(y), cudaMemcpyDeviceToHost) == cudaSuccess);
        CHECK(y == (covered ? 84 : 19) && *host == (covered ? 84 : 0));
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(g);
    cudaFreeHost(host);
    cudaStreamDestroy(stream);
    CHECK(b.alias(0,a,spare) && spare);
    vmm_chunk_free(spare);
    candidates.clear();
    CHECK(!a.reclaimable(0,candidates));
    CHECK(a.unmap(0) == 0 && !b.shared(0));
    CHECK(b.reclaimable(0,candidates) && !a.reclaimable(0,candidates));
    CHECK(cudaMemcpy(&y,b.base(),sizeof(y),cudaMemcpyDeviceToHost) == cudaSuccess && y == 83);
    std::puts("CUDA shape replay, alias, rewind and owner release passed");
}
