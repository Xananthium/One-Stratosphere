#pragma once
#include <cstdint>

namespace strata::kernels::exit_learner {
struct Learner;
Learner* create(const char* path, uint64_t model, int slots, int first, int end, void* stream);
void destroy(Learner*);
// Each decision bypasses the ten routed experts of one row and one layer.
const int* decide(Learner*, int layer, const float* x, const int* slots, const int* begin, int n, void* stream);
void replace(Learner*, int layer, const float* x, float* parts, const float* weights, int n, void* stream);
void settle(Learner*, const float* logits, const int* slots, const int* begin, int n, void* stream, bool covered);
void relay(Learner*, const Learner* last, const int* slots, int n);
void commit(Learner*, const int* slots, const int* begin, const int* verdict, int stride, int n, void* stream);
void checkpoint(Learner*, int n, void* stream);
}  // namespace strata::kernels::exit_learner
