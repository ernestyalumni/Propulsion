// nvcc: accept (guide 13.0.2, 10.2.2: __constant__)
__constant__ constexpr double coefficients[3] {1.0, 2.0, 3.0};
__device__ constexpr double scales[2] {1.0, 2.0};
__global__ void kernel(double* const v) { v[threadIdx.x] = coefficients[threadIdx.x % 3] * scales[threadIdx.x % 2]; }
