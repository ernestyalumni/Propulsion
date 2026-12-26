// Allowed: the cuda::std library of the toolkit works on both sides. nvcc adds
// include/cccl to the path itself (bin/nvcc.profile). CUDA 13.0 ships no
// <cuda/std/algorithm>, so there is no public header for cuda::std::max here.
#include "Utilities/HostDevice.h"
#include <cuda/std/array>
#include <cuda/std/cmath>
#include <cuda/std/complex>
#include <cuda/std/limits>
#include <cuda/std/utility>
#include <cuda_runtime.h>
template <class F>
COSMOS_HOST_DEVICE F limited(F x, F low, F high)
{
  cuda::std::array<F, 2> pair {cuda::std::fmax(x, low), high};
  cuda::std::swap(pair[0], pair[1]);
  const cuda::std::complex<F> z {pair[0], pair[1]};
  return (z * z).real() +
    cuda::std::numeric_limits<F>::epsilon() * cuda::std::sqrt(x);
}
__global__ void clip(double* y) { y[0] = limited(y[0], -1.0, 1.0); }
