// Allowed: CUDA's sincos on the device, two calls on the host. Only the body
// depends on __CUDA_ARCH__, not a signature (guide 18.5.2.1).
#include "Utilities/HostDevice.h"
#include <cmath>
#include <concepts>
#include <cuda_runtime.h>
template <std::floating_point F>
COSMOS_HOST_DEVICE void sine_and_cosine(const F angle, F& sine, F& cosine)
{
#if defined(__CUDA_ARCH__)
  ::sincos(angle, &sine, &cosine);
#else
  sine = std::sin(angle);
  cosine = std::cos(angle);
#endif
}
__global__ void kernel(double* y, float* z)
{
  sine_and_cosine(y[0], y[1], y[2]);
  sine_and_cosine(z[0], z[1], z[2]);
}
double on_the_host(double x)
{
  double s {}, c {};
  sine_and_cosine(x, s, c);
  return s + c;
}
