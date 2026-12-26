// Allowed: the patterns CUDA-NOTES.md recommends. A scalar constant used by its
// value (guide 18.5.22.5), a table inside the function (18.5.10.4), a table
// carried in the aggregate that is passed to the kernel.
#include "Utilities/HostDevice.h"
#include <cmath>
#include <concepts>
#include <cuda_runtime.h>
#include <limits>
#include <type_traits>

template <std::floating_point F>
inline constexpr F machine_epsilon {std::numeric_limits<F>::epsilon()};

template <std::floating_point F>
struct Table
{
  static constexpr int capacity {4};
  F altitude[capacity];
  F temperature[capacity];
};
static_assert(std::is_trivially_copyable_v<Table<double>>);

template <std::floating_point F>
COSMOS_HOST_DEVICE F interpolate(const Table<F>& table, const F altitude)
{
  int i {0};
  while (i < Table<F>::capacity - 2 && altitude > table.altitude[i + 1])
  {
    ++i;
  }
  const F fraction {(altitude - table.altitude[i]) /
    (table.altitude[i + 1] - table.altitude[i])};
  return table.temperature[i] +
    fraction * (table.temperature[i + 1] - table.temperature[i]);
}

template <std::floating_point F>
COSMOS_HOST_DEVICE F polynomial(const F x)
{
  static constexpr F coefficient[] {F(1), F(-0.5), F(0.25)};
  F sum {0};
  for (int i {2}; i >= 0; --i)
  {
    sum = sum * x + coefficient[i];
  }
  return std::fabs(sum) < machine_epsilon<F> ? F(0) : sum;
}

template <std::floating_point F>
__global__ void evaluate(const Table<F> table, F* const y, const int count)
{
  const int i {static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x)};
  if (i < count)
  {
    y[i] = interpolate(table, y[i]) * polynomial(y[i]);
  }
}

template __global__ void evaluate(Table<double>, double*, int);
template __global__ void evaluate(Table<float>, float*, int);
