//------------------------------------------------------------------------------
/// \file host_only_call.cu
/// \brief Negative control: device code calls an unmarked (host) function.
//------------------------------------------------------------------------------
#include <cuda_runtime.h>

double host_only_square(const double x)
{
  return x * x;
}

__global__ void square(double* const values)
{
  values[threadIdx.x] = host_only_square(values[threadIdx.x]);
}
