// nvcc: accept (an automatic variable)
__host__ __device__ double coefficient(const int i)
{
  const double coefficients[3] {1.0, 2.0, 3.0};
  return coefficients[i % 3];
}
__global__ void kernel(double* const v) { v[threadIdx.x] = coefficient(threadIdx.x); }
