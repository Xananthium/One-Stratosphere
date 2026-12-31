#pragma once
// Merge four nonincreasing survival chains, each padded to eight entries
// with zeros. Each warp lane receives one key in request-major order.
// The result is in descending rank order. All 32 lanes participate.
//
// Based on the gap-order and multiset lemmas in constantterm/gln,
// ForMathlib/Circuit/Shellsort.lean (9924a353): a pass at gap h keeps
// earlier orders and establishes h-order given 2h- and 3h-order. After
// transposition every multiple of 4 is ordered, as is any gap >= 32.
namespace strata::kernels::draft_rank {

template<int Gap>
__device__ __forceinline__ int pass(int x, int lane) {
    const int prev = __shfl_up_sync(0xffffffffu, x, Gap);
    const int next = __shfl_down_sync(0xffffffffu, x, Gap);
    // Dual of max(left, min(x, right)), for descending order.
    return min(lane < Gap ? 0x7fffffff : prev, max(x, lane + Gap >= 32 ? 0 : next));
}

__device__ __forceinline__ int merge(int key) {
    const int lane = threadIdx.x & 31;
    int x = __shfl_sync(0xffffffffu, key, (lane % 4) * 8 + lane / 4);
    x = pass<27>(x, lane);   // 54, 81
    x = pass<18>(x, lane);   // 36, 54
    x = pass<9>(x, lane);    // 18, 27
    x = pass<6>(x, lane);    // 12, 18
    x = pass<3>(x, lane);    // 6, 9
    x = pass<2>(x, lane);    // 4, 6
    return pass<1>(x, lane); // 2, 3
}

}  // namespace strata::kernels::draft_rank
