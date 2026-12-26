// nvcc: reject without --expt-relaxed-constexpr (guide 13.0.2, 18.8)
#include <algorithm>
__global__ void kernel(double* const v) { v[threadIdx.x] = std::max(v[threadIdx.x], 0.0); }
