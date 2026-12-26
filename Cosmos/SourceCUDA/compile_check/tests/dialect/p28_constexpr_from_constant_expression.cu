// nvcc: documented as supported only with --expt-relaxed-constexpr (guide 13.0.2, 18.8)
#include <limits>
__global__ void kernel(double* const v)
{
  constexpr double largest {std::numeric_limits<double>::max()};
  v[threadIdx.x] = largest;
}
