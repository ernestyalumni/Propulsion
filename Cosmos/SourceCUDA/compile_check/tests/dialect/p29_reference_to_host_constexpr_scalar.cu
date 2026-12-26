// nvcc: reject (guide 13.0.2, 18.5.22.5: reference to host constexpr variable)
inline constexpr double limit {2.0};
__host__ __device__ double smaller(const double& a, const double& b) { return a < b ? a : b; }
__global__ void kernel(double* const v) { v[threadIdx.x] = smaller(v[threadIdx.x], limit); }
