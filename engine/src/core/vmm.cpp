#include "strata/core/vmm.hpp"

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include <cuda.h>
#include <cuda_runtime.h>

#include <mutex>

namespace strata::core {
namespace {

struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
};

template <class F> bool resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else   // the versioned query arrived in CUDA 12.5
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = (F) p;
    return true;
}

// never destroyed: the K/V pools and the cache release their chunks from static destructors at exit.  One per device:
// api() is the device that was current at the first call (what --kv-grow and the expert cache have always used),
// api_on(d) any card of a layer split (the batch slots' elastic K/V).
Api make_api(int dev) {
    Api a;
    a.dev = dev;
    decltype(&cuDeviceGetAttribute) attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
    if (!resolve("cuDeviceGetAttribute", attr) || !resolve("cuMemGetAllocationGranularity", granularity) ||
        !resolve("cuMemAddressReserve", a.reserve) || !resolve("cuMemAddressFree", a.free_va) ||
        !resolve("cuMemCreate", a.create) || !resolve("cuMemRelease", a.release) || !resolve("cuMemMap", a.map) ||
        !resolve("cuMemUnmap", a.unmap) || !resolve("cuMemSetAccess", a.access))
        return a;
    int vmm = 0;
    if (attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) a.dev) != CUDA_SUCCESS || !vmm)
        return a;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = a.dev;
    size_t g = 0;
    if (granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return a;
    a.gran = g;
    a.ok = true;
    return a;
}
constexpr int kMaxDev = 64;
const Api& api_on(int dev) {
    static Api* per[kMaxDev] = {};
    static std::mutex mu;
    if (dev < 0 || dev >= kMaxDev) { static Api none; return none; }
    std::lock_guard<std::mutex> lk(mu);
    if (per[dev] == nullptr) per[dev] = new Api(make_api(dev));
    return *per[dev];
}
const Api& api() {
    static const Api* a = [] {
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess) { static Api none; return (const Api*) &none; }
        return &api_on(dev);
    }();
    return *a;
}
const Api& api_of(int dev) { return dev < 0 ? api() : api_on(dev); }

/// The range's device current while the driver call runs (the runtime call keeps the primary context), and back.
struct DevScope {
    int prev = -1;
    explicit DevScope(int dev) {
        if (dev < 0 || cudaGetDevice(&prev) != cudaSuccess || prev == dev) { prev = -1; return; }
        if (cudaSetDevice(dev) != cudaSuccess) prev = -1;
    }
    ~DevScope() { if (prev >= 0) (void) cudaSetDevice(prev); }
};

}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }
bool vmm_available_on(int dev) { return api_on(dev).ok; }
uint64_t vmm_granularity_on(int dev) { return api_on(dev).ok ? api_on(dev).gran : 0; }

VmmChunk vmm_chunk_new() { return vmm_chunk_new_on(-1); }
VmmChunk vmm_chunk_new_on(int dev) {
    const Api& a = api_of(dev);
    if (!a.ok) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = a.dev;
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t) a.gran, &prop, 0) != CUDA_SUCCESS) return 0;
    return (VmmChunk) h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h != 0 && api().ok) api().release((CUmemGenericAllocationHandle) h);
}

bool VmmRange::reserve(uint64_t bytes) { return reserve_on(-1, bytes); }
bool VmmRange::reserve_on(int dev, uint64_t bytes) {
    release();
    dev_ = dev;
    const Api& a = api_of(dev_);
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    CUdeviceptr p = 0;
    if (a.reserve(&p, (size_t) (n * a.gran), 0, 0, 0) != CUDA_SUCCESS) return false;
    base_ = (unsigned long long) p;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const Api& a = api_of(dev_);
    DevScope on(dev_);
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    a.free_va((CUdeviceptr) base_, (size_t) ((uint64_t) h_.size() * a.gran));
    base_ = 0;
    h_.clear();
    owners_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api_of(dev_);
    DevScope on(dev_);
    if (a.map((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0, (CUmemGenericAllocationHandle) h, 0) !=
        CUDA_SUCCESS)
        return false;
    h_[(size_t) i] = h;
    return true;
}

static bool grant_access(const Api& a, CUdeviceptr base, uint64_t bytes) {
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = a.dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return a.access(base, (size_t) bytes, &d, 1) == CUDA_SUCCESS;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api_of(dev_);
    DevScope on(dev_);
    return grant_access(a, base_ + lo * a.gran, (hi - lo) * a.gran);
}

uint64_t VmmSlab::granularity_on(int dev) { return vmm_granularity_on(dev); }

bool VmmSlab::allocate(int dev, uint64_t bytes, const std::vector<uint32_t>& pages) {
    const Api& a = api_on(dev);
    if (base_ || !a.ok || pages.empty() || pages.size() > bytes / a.gran) return false;
    const uint64_t count = 1 + (bytes - 1) / a.gran;
    if (count > UINT32_MAX || count + pages.size() > SIZE_MAX / a.gran) return false;
    std::vector<bool> seen(bytes / a.gran);
    for (auto p : pages) {
        if (p >= seen.size() || seen[p]) return false;
        seen[p] = true;
    }

    // cuMemMap requires offset zero. Give each page its own handle, then
    // map those handles again in scratch order after the direct view.
    std::vector<VmmChunk> chunks(count);
    DevScope on(dev);
    const uint64_t total = (count + pages.size()) * a.gran;
    CUdeviceptr ptr = 0;
    if (a.reserve(&ptr, total, 0, 0, 0) != CUDA_SUCCESS) return false;
    dev_ = dev;
    base_ = ptr;
    bytes_ = count * a.gran;
    reserved_ = total;
    auto map = [&](VmmChunk h) {
        if (!h || a.map(ptr + mapped_, a.gran, 0, h, 0) != CUDA_SUCCESS) return false;
        mapped_ += a.gran;
        return true;
    };
    for (auto& h : chunks) {
        h = vmm_chunk_new_on(dev);
        if (!map(h)) break;
    }
    if (mapped_ == bytes_)
        for (auto p : pages) if (!map(chunks[p])) break;

    // The mappings retain the backing until the last unmap. Grant access
    // once, only when the entire reservation is mapped.
    for (auto h : chunks) if (h) a.release(h);
    if (mapped_ == total && grant_access(a, ptr, total)) return true;
    release();
    return false;
}

void VmmSlab::release() {
    if (!base_) return;
    const Api& a = api_on(dev_);
    DevScope on(dev_);
    // Unmap exactly the successful prefix, alias first.
    while (mapped_) {
        mapped_ -= a.gran;
        a.unmap(base_ + mapped_, a.gran);
    }
    a.free_va(base_, reserved_);
    base_ = bytes_ = 0;
}

uint64_t VmmRange::granularity() const { return api_of(dev_).ok ? api_of(dev_).gran : 0; }

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

bool VmmRange::alias(int64_t i, VmmRange& from, VmmChunk& returned) {
    returned = 0;
    if (dev_ != from.dev_ || i >= chunks() || !from.mapped(i)) return false;
    if (h_[i] == from.h_[i]) return true;
    if (owners_.empty()) owners_.resize(h_.size());
    if (from.owners_.empty()) from.owners_.resize(from.h_.size());
    if (!from.owners_[i]) from.owners_[i] = std::make_shared<char>();
    returned = unmap(i);
    if (mapped(i) || !map_one(i, from.h_[i])) return false;
    owners_[i] = from.owners_[i];
    if (set_access(i, i+1)) return true;
    unmap(i);
    return false;
}

bool VmmRange::detach(int64_t i, VmmChunk replacement, bool preserve) {
    if (!shared(i) || !replacement) return false;
    const uint64_t bytes = granularity();
    if (preserve) {
        // A rewind into the middle of a shared chunk is the only copy on write.
        VmmRange scratch;
        if (!scratch.reserve_on(dev_, bytes) || !scratch.map_one(0, replacement)) return false;
        bool ok = scratch.set_access(0, 1) &&
                  cudaMemcpy(scratch.base(), base() + bytes*i, bytes, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                  cudaStreamSynchronize(nullptr) == cudaSuccess;
        if (scratch.unmap(0) != replacement || !ok) return false;
    }
    unmap(i);
    if (mapped(i) || !map_one(i, replacement)) return false;
    if (set_access(i, i+1)) return true;
    unmap(i);
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api_of(dev_);
    DevScope on(dev_);
    const VmmChunk h = h_[(size_t) i];
    if (a.unmap((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != CUDA_SUCCESS) return 0;
    h_[(size_t) i] = 0;
    if (!owners_.empty()) {
        const bool last = owners_[i].use_count() <= 1;
        owners_[i].reset();
        if (!last) return 0;
    }
    return h;
}

}  // namespace strata::core

#else  // not CUDA
namespace strata::core {
uint64_t VmmSlab::granularity_on(int) { return 0; }
bool VmmSlab::allocate(int, uint64_t, const std::vector<uint32_t>&) { return false; }
void VmmSlab::release() {}
}  // namespace strata::core

// HIP (ROCm 6+): the same elastic range through hipMemAddressReserve / hipMemCreate / hipMemMap / hipMemSetAccess.  Available
// only where the device reports virtual memory management support (STRATA_HIP_VMM=0 turns it off): --kv-grow stays off
// otherwise, as before.  Everything else (Metal, gfx906, ROCm older than 6): no virtual memory, the elastic K/V stays off.
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#endif

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
namespace strata::core {
namespace {
struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
};
void fail(const char* what, hipError_t e) {
    static int n = 0;
    if (n++ < 8) std::fprintf(stderr, "strata: HIP virtual memory: %s failed: %s\n", what, hipGetErrorString(e));
    (void) hipGetLastError();
}
hipMemAllocationProp alloc_prop(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.requestedHandleType = hipMemHandleTypeNone;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}
const Api& api() {
    static Api& a = *new Api;   // never destroyed: the K/V pools and the cache release their chunks from static destructors
    static std::once_flag once;
    std::call_once(once, [] {
        const char* off = std::getenv("STRATA_HIP_VMM");
        if (off != nullptr && off[0] == '0') return;
        if (hipGetDevice(&a.dev) != hipSuccess) { (void) hipGetLastError(); return; }
        int vmm = 0;
        if (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, a.dev) != hipSuccess || !vmm) {
            (void) hipGetLastError();
            return;
        }
        const hipMemAllocationProp prop = alloc_prop(a.dev);
        size_t g = 0;
        if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || g == 0) {
            (void) hipGetLastError();
            return;
        }
        // gfx1201 reports a 4 KiB minimum granularity; the elastic range works in 2 MiB chunks like CUDA's (any multiple of the minimum)
        const uint64_t want = 2ull << 20;
        a.gran = g >= want ? g : (want + g - 1) / g * g;
        a.ok = true;
    });
    return a;
}
}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }
bool vmm_available_on(int dev) { return api().ok && dev == api().dev; }
uint64_t vmm_granularity_on(int dev) { return vmm_available_on(dev) ? api().gran : 0; }
VmmChunk vmm_chunk_new_on(int dev) { return dev < 0 || dev == api().dev ? vmm_chunk_new() : 0; }
bool VmmRange::reserve_on(int dev, uint64_t bytes) { return dev < 0 || dev == api().dev ? reserve(bytes) : false; }
uint64_t VmmRange::granularity() const { return api().ok ? api().gran : 0; }

VmmChunk vmm_chunk_new() {
    const Api& a = api();
    if (!a.ok) return 0;
    const hipMemAllocationProp prop = alloc_prop(a.dev);
    hipMemGenericAllocationHandle_t h = nullptr;
    if (const hipError_t e = hipMemCreate(&h, (size_t) a.gran, &prop, 0); e != hipSuccess) { fail("hipMemCreate", e); return 0; }
    return (VmmChunk) (uintptr_t) h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h != 0 && api().ok) (void) hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    void* p = nullptr;
    if (const hipError_t e = hipMemAddressReserve(&p, (size_t) (n * a.gran), 0, nullptr, 0); e != hipSuccess) { fail("hipMemAddressReserve", e); return false; }
    base_ = (unsigned long long) (uintptr_t) p;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const Api& a = api();
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    (void) hipMemAddressFree((void*) (uintptr_t) base_, (size_t) ((uint64_t) h_.size() * a.gran));
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (const hipError_t e = hipMemMap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0,
                                      (hipMemGenericAllocationHandle_t) (uintptr_t) h, 0);
        e != hipSuccess) {
        fail("hipMemMap", e);
        return false;
    }
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = a.dev;
    d.flags = hipMemAccessFlagsProtReadWrite;
    const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) lo * a.gran), (size_t) ((uint64_t) (hi - lo) * a.gran),
                                         &d, 1);
    const bool ok = e == hipSuccess;
    if (!ok) fail("hipMemSetAccess", e);
    return ok;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api();
    const VmmChunk h = h_[(size_t) i];
    if (hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != hipSuccess) { (void) hipGetLastError(); return 0; }
    h_[(size_t) i] = 0;
    return h;
}
}  // namespace strata::core
#else


namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
bool vmm_available_on(int) { return false; }
uint64_t vmm_granularity_on(int) { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
VmmChunk vmm_chunk_new_on(int) { return 0; }
bool VmmRange::reserve_on(int, uint64_t) { return false; }
uint64_t VmmRange::granularity() const { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
int64_t VmmRange::mapped_count() const { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
}  // namespace strata::core

#endif
#endif
