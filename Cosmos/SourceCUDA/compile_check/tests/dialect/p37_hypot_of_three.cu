// nvcc: reject, a host function of libstdc++ (not in crt/math_functions.h 13.0)
#include <cmath>
__global__ void kernel(double* const v) { v[threadIdx.x] = std::hypot(v[0], v[1], v[2]); }
