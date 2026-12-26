// nvcc: reject without --expt-relaxed-constexpr (constexpr host member function)
#include <limits>
__global__ void kernel(double* const v) { v[threadIdx.x] = std::numeric_limits<double>::infinity(); }
