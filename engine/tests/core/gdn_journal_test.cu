// Compare captured indexed windows with and without the journal. The output
// may change within tolerance, but publishing the same accepted raw inputs
// must reproduce the dense state, including convolution history.
#include "strata/kernels/indexed_gdn.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;
static void require(bool ok, const char* msg) {
    if (!ok) { std::fprintf(stderr, "gdn_journal_test: %s\n", msg); std::exit(1); }
}
static void ck(cudaError_t rc) { require(rc == cudaSuccess, cudaGetErrorString(rc)); }
template<class T> static T* alloc(size_t n) {
    T* p;
    ck(cudaMalloc(&p,n*sizeof(T)));
    ck(cudaMemset(p,0,n*sizeof(T)));
    return p;
}
template<class T> static std::vector<T> get(const T* p, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
    return v;
}
template<class T> static void put(T* p, const std::vector<T>& v) {
    ck(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
}

int main() {
    constexpr int HK = 16, HV = 48, D = 128, V = HV*D, C = 2*HK*D + V;
    constexpr int L = 2, B = 2, T = kWindowMaxT, rows = T*2;
    constexpr int stride = V*D + 3*C, size = L*B*stride;
    std::mt19937 gen(994);
    std::uniform_real_distribution<float> uniform(-1.f,1.f);
    auto random = [&](size_t n, float gain = 1.f, float bias = 0.f) {
        auto* dst = alloc<float>(n);
        std::vector<float> x(n);
        for (float& f : x) f = uniform(gen)*gain + bias;
        put(dst,x);
        return dst;
    };
    auto* state = random(size,.08f);
    auto* ref = alloc<float>(size);
    ck(cudaMemcpy(ref,state,size*4,cudaMemcpyDeviceToDevice));
    auto* journal = alloc<GdnJournal>(B*L);
    auto* keep = alloc<int>(B);
    auto* table = alloc<GdnSlot>(B*2);
    std::vector<GdnSlot> slots;
    for (int mode=0; mode<2; ++mode)
        for (int b=0; b<B; ++b)
            slots.push_back({(mode ? state : ref)+b*L*stride, keep+b, nullptr, mode ? journal+b*L : nullptr});
    put(table,slots);
    auto* layout = alloc<int>(GdnIndex::words(T));
    auto* x = random(T*C);
    auto* w = random(4*C,.5f);
    auto* h = alloc<float>(T*C);
    auto* gate = alloc<float>(T*HV);
    auto* beta = random(T*HV,.5f,.5f);
    auto* z = random(T*V,0.f,45.f);
    auto* gamma = random(D,0.f,1.f);
    auto* y = alloc<float>(2*L*T*V);
    auto* counters = alloc<gdn_budget::Counter>(L*HV);
    constexpr auto floats = GdnReplay::floats(L*rows,C,HK,HV);
    auto* updates = alloc<float>(floats*2);
    auto* measure = alloc<GdnMeasure>(L*rows*HV);
    cudaStream_t stream;
    ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    for (int mode=0; mode<2; ++mode) {
        auto idx = GdnIndex::view(table+mode*B,layout,T);
        auto saved = GdnReplay::view(updates+mode*floats,L,rows,C,HK,HV);
        saved.commit_single_matrix = true;
        if (mode) {
            saved.measure = measure;
            saved.budget.heads = counters;
            saved.budget.audit_stride = 3;
        }
        for (int l=0; l<L; ++l) {
            idx.layer = l*stride;
            auto s = saved.layer(l,C,HK,HV);
            gdn_indexed_conv(idx,x,w,h,C,HK,HV,1e-6f,stream,s);
            gdn_indexed_step(idx,h,C,gate,beta,z,gamma,1e-6f,y+(mode*L+l)*T*V,HK,HV,stream,s);
        }
        idx.layer = 0;
        gdn_indexed_commit_layers(idx,saved,L,stride,C,HK,HV,stream);
    }
    ck(cudaStreamEndCapture(stream,&graph));
    ck(cudaGraphInstantiate(&exec,graph,0));
    ck(cudaGraphDestroy(graph));
    double peak = 0;
    int near = 0, changed = 0, tightened = 0;
    std::vector<double> error;
    long long expected = 0;
    std::vector<float> gates(T*HV), inputs(T*C);
    std::vector<int> offsets(GdnIndex::words(T)), ids(T);
    int length[B]{};
    bool observed_dense = false, reprobed = false;
    int folds = 0;
    for (int turn=0; turn<96; ++turn) {
        const int split = turn%4 ? 1+gen()%(T-1) : 1;
        const int first = turn%2;
        for (int t=0; t<T; ++t) ids[t] = t<split ? first : 1-first;
        GdnIndex::pack(offsets.data(),ids.data(),T,turn%2 ? T : 0);
        put(layout,offsets);
        std::vector<int> accepted(B);
        for (int b=0; b<B; ++b) {
            int count = b == first ? split : T-split;
            accepted[b] = count == 1 || turn%96 == 0 ? count : gen()%(count+1);
            expected += accepted[b]*L*HV;
            if (turn%96) {
                length[b] += accepted[b];
                if (length[b] > 48) { length[b] = 0; ++folds; }
            }
        }
        put(keep,accepted);
        for (auto& f : inputs) f = uniform(gen);
        put(x,inputs);
        for (int t=0; t<T; ++t)
            for (int i=0; i<HV; ++i)
                gates[t*HV+i] = i == 0 ? 0.f : turn%96 == 0 ? -float(i%13)
                    : (turn%7 == 0 ? -110.f : ids[t] ? -1.3f + uniform(gen) : -.001f);
        put(gate,gates);
        ck(cudaDeviceSynchronize());
        ck(cudaGraphLaunch(exec,stream));
        ck(cudaStreamSynchronize(stream));
        auto out = get(y,2*L*T*V);
        for (int i=0; i<L*T*V; i+=D) {
            double sq = 0;
            for (int j=i; j<i+D; ++j) {
                const double d = out[j]-out[j+L*T*V];
                sq += d*d;
            }
            require(sq/D <= .01*.01,"local RMS beyond tolerance");
            if (turn%96) {
                error.push_back(std::sqrt(sq/D));
                near += error.back() > .009;
                changed += sq > 0;
            }
            peak = std::max(peak,std::sqrt(sq/D));
        }
        auto logs = get(journal,B*L);
        int active = 0;
        for (const auto& c : get(counters,L*HV)) active += c.guard > 0;
        tightened = std::max(tightened,active);
        for (int b=0; b<B; ++b)
            for (int l=0; l<L; ++l)
                for (int i=0; i<HV; ++i) {
                    const auto& log = logs[b*L+l].log[i];
                    if (log.head < 0) {
                        if (!i) observed_dense = true;
                        require(log.count>0 && log.count<=192,"invalid dense cooldown");
                    } else {
                        require(log.head == i+1 && log.count>=0 && log.count<=48,"invalid history");
                        if (i==0 && observed_dense && turn%96 && log.count==0) reprobed = true;
                        if (!turn || (turn<6 && i>0)) require(log.count == length[b],"unaccepted writes");
                    }
                }
        if (turn%96 == 95) {
            for (int b=0; b<B; ++b) {
                gdn_journal_flush(state+b*L*stride,journal+b*L,L,stride,stream);
                length[b] = 0;
            }
            ck(cudaStreamSynchronize(stream));
            const auto a=get(state,size), r=get(ref,size);
            require(!std::memcmp(a.data(),r.data(),size*4),"dense state after flush");
        }
    }
    long long dense = 0, committed = 0, skipped = 0, audits = 0, avoided = 0;
    for (const auto& c : get(counters,L*HV)) {
        dense += c.dense;
        committed += c.committed;
        skipped += c.skipped;
        audits += c.audits;
        avoided += c.avoided;
        require(!c.misses,"audit miss");
    }
    require(observed_dense && reprobed,"no cooldown or recovery");
    require(committed+dense == expected && skipped && audits && folds && avoided,"accepted history coverage");
    std::printf("GDN journal: %lld dense, %lld committed, %lld skipped values, %lld audits, %d folds, max RMS %g\n",
                dense,committed,skipped,audits,folds,peak);
    std::sort(error.begin(),error.end());
    std::printf("GDN journal: %lld matrix reads avoided, peak %d heads tightened, "
                "%d/%zu over .009, %d changed, p99 %g\n",
                avoided,tightened,near,error.size(),changed,error[error.size()*99/100]);
    ck(cudaGraphExecDestroy(exec));
    ck(cudaStreamDestroy(stream));
    ck(cudaDeviceReset());
}
