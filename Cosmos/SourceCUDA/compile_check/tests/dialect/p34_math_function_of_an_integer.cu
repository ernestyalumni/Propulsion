// nvcc: reject, no std::sqrt(int) (LLVM CompileCudaWithLLVM, <math.h>; crt/math_functions.h 13.0)
#include <cmath>
__global__ void kernel(double* const v, const int n) { v[threadIdx.x] = std::sqrt(n); }
