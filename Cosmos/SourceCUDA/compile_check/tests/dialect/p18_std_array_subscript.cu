// nvcc: reject without --expt-relaxed-constexpr (constexpr host member function)
#include <array>
__global__ void kernel(double* const v) { std::array<double, 3> a {1.0, 2.0, 3.0}; v[threadIdx.x] = a[threadIdx.x % 3]; }
