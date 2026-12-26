// nvcc: undefined behaviour, diagnosed as a warning (guide 13.0.2, 10.1.4 and 18.5.22.4)
constexpr double square(const double x) { return x * x; }
__host__ __device__ double twice_square(const double x) { return 2.0 * square(x); }
__global__ void kernel(double* const v) { v[threadIdx.x] = twice_square(v[threadIdx.x]); }
