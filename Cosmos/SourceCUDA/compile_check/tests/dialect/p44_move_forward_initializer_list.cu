// Allowed: nvcc makes std::move, std::forward and the members of
// std::initializer_list host/device by default (guide 18.5.22.2, 18.5.22.3).
#include "Algebra/FixedSize/FixedSize.h"
#include <cuda_runtime.h>
#include <initializer_list>
#include <utility>
template <class T>
COSMOS_HOST_DEVICE T pass(T&& x) { return std::forward<T>(x); }
COSMOS_HOST_DEVICE double sum(std::initializer_list<double> terms)
{
  double total {0.0};
  for (const double term : terms) { total += term; }
  return total + static_cast<double>(terms.size());
}
__global__ void use(double* y)
{
  double x {y[0]};
  y[0] = pass(std::move(x)) + sum({1.0, y[1], 3.0});
}
double on_the_host(double x) { return pass(std::move(x)) + sum({x, 2.0}); }
