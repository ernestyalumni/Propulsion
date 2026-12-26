// Error in nvcc: a __global__ function cannot be constexpr (guide 18.5.22.8).
#include <cuda_runtime.h>
constexpr __global__ void kernel(double* y) { y[0] = 1.0; }
