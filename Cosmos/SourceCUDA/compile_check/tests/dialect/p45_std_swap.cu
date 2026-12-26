// Error in nvcc by default: std::swap is a constexpr host function (18.5.22.4).
#include <cuda_runtime.h>
#include <utility>
__global__ void pivot(double* y) { std::swap(y[0], y[1]); }
