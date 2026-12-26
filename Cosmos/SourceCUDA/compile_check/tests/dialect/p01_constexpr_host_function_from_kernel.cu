// nvcc: reject (guide 13.0.2, 18.5.22.4 and 18.8)
constexpr double square(const double x) { return x * x; }
__global__ void kernel(double* const v) { v[threadIdx.x] = square(v[threadIdx.x]); }
