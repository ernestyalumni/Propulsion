// nvcc: accept with a stack-size warning; the library's contract forbids it
__device__ __noinline__ double sum_to(const int n, const double* const v) { return n < 0 ? 0.0 : v[n] + 0.5 * sum_to(n - 1, v) * sum_to(n - 2, v); }
__global__ void kernel(double* const v, const int n) { v[threadIdx.x] = sum_to(n, v); }
