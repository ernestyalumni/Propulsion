// nvcc: accept (guide 13.0.2, 18.5.10.4: implicit __device__ static)
__host__ __device__ double coefficient(const int i)
{
  static constexpr double coefficients[3] {1.0, 2.0, 3.0};
  return coefficients[i % 3];
}
__global__ void kernel(double* const v) { v[threadIdx.x] = coefficient(threadIdx.x); }
