// nvcc: accept (guide 13.0.2, 18.5.22.5: a scalar constexpr variable)
#include <concepts>
#include <limits>
#include <numbers>
template <std::floating_point Field>
inline constexpr Field machine_epsilon {std::numeric_limits<Field>::epsilon()};
__global__ void kernel(double* const v)
{
  v[threadIdx.x] = std::numbers::pi_v<double> + machine_epsilon<double>;
}
