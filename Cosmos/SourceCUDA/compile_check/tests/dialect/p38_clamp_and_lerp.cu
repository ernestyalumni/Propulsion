// nvcc: reject without --expt-relaxed-constexpr (constexpr host functions)
#include <algorithm>
#include <cmath>
__global__ void kernel(double* const v) { v[threadIdx.x] = std::clamp(std::lerp(v[0], v[1], 0.5), 0.0, 1.0); }
