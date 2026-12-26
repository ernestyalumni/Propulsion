// nvcc: exceptions are not supported in device code (guide 13.0.2, 18.5.7)
#include <stdexcept>
__host__ __device__ double positive(const double x)
{
  if (!(x > 0.0)) { throw 1; }
  return x;
}
__global__ void kernel(double* const v) { v[threadIdx.x] = positive(v[threadIdx.x]); }
