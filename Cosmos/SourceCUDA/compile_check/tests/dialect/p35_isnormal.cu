// nvcc: reject, not declared for the device (crt/math_functions.h 13.0)
#include <cmath>
__global__ void kernel(double* const v) { v[threadIdx.x] = std::isnormal(v[threadIdx.x]) ? 1.0 : 0.0; }
