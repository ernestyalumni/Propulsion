// a deliberate finding; NOLINT must silence this one line and nothing else
inline constexpr double coefficients[3] {1.0, 2.0, 3.0};
__global__ void kernel(double* const v)
{
  v[threadIdx.x] = coefficients[threadIdx.x % 3]; // NOLINT(custom-nvcc-host-variable)
}
