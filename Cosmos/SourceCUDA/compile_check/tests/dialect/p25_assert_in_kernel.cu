// nvcc: accept
#include <cassert>
__global__ void kernel(double* const v) { assert(v[threadIdx.x] > 0.0); v[threadIdx.x] = 1.0; }
