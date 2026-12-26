// Allowed: every use below reads the value of a scalar constexpr variable or
// uses it as a template argument, a bound, a case label or in a static_assert
// (guide 18.5.22.5).
#include "Algebra/FixedSize/FixedSize.h"
#include <cuda_runtime.h>

inline constexpr int kN {4};
inline constexpr double kScale {2.5};
template <class F> inline constexpr F kHalf {F(0.5)};

struct Limits
{
  static constexpr int count {3};
  static constexpr double gain {1.5};
};

template <int N, class F>
COSMOS_HOST_DEVICE F repeat(F x)
{
  F sum {};
  for (int i {0}; i < N; ++i)
  {
    sum += x;
  }
  return sum;
}

template <int N>
struct Box
{
  double value[N];
  template <int M>
  COSMOS_HOST_DEVICE double at() const { return value[M]; }
};

template <int N> concept Small = N < 10;

template <int N> requires Small<N>
COSMOS_HOST_DEVICE int small() { return N; }

template <class F>
COSMOS_HOST_DEVICE F dependent(F x, bool flag)
{
  Box<kN> box {};
  F local[kN] {};
  local[kN - 1] = x * kScale + kHalf<F> * F(Limits::gain);
  if constexpr (Small<kN>)
  {
    x += repeat<kN>(x) + repeat<Limits::count, F>(x);
  }
  x += (kHalf<F>) * x + (flag ? kHalf<F> : F{1});
  return x + local[Limits::count] + box.template at<Limits::count>() +
    small<kN>() + F{kScale};
}

__global__ void contexts(double* y, int n)
{
  const int i {static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x)};
  if (i >= n) { return; }
  Box<kN> box {{1.0, 2.0, 3.0, 4.0}};
  static_assert(sizeof(box) == kN * sizeof(double));
  y[i] = repeat<kN>(y[i]) + box.at<Limits::count>() + dependent(y[i], i > 2) +
    small<kN>() + kHalf<double> + (kScale) * (i > 1 ? kScale : Limits::gain);
  switch (i)
  {
    case kN: y[i] = kScale; break;
    default: break;
  }
}
