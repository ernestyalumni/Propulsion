// nvcc: accept (crt/math_functions.h 13.0 with libstdc++ 13)
#include <cmath>
#include <concepts>
template <std::floating_point Field>
__host__ __device__ Field all(const Field x, const Field y)
{
  Field s {std::sqrt(x) + std::cbrt(x) + std::exp(x) + std::expm1(x) + std::log(x) + std::log1p(x) + std::log10(x) + std::log2(x)};
  s += std::sin(x) + std::cos(x) + std::tan(x) + std::asin(x) + std::acos(x) + std::atan(x) + std::atan2(x, y);
  s += std::sinh(x) + std::cosh(x) + std::tanh(x) + std::asinh(x) + std::acosh(x) + std::atanh(x);
  s += std::pow(x, y) + std::pow(x, 3) + std::hypot(x, y) + std::fma(x, y, s) + std::fmod(x, y) + std::copysign(x, y);
  s += std::abs(x) + std::fabs(x) + std::fmin(x, y) + std::fmax(x, y) + std::floor(x) + std::ceil(x) + std::round(x) + std::trunc(x);
  s += std::erf(x) + std::erfc(x) + std::tgamma(x) + std::lgamma(x) + std::fdim(x, y) + std::nextafter(x, y);
  return std::isfinite(s) && !std::isnan(s) && !std::isinf(s) && !std::signbit(s) ? s : x;
}
__global__ void kernel(double* const v, float* const w) { v[threadIdx.x] = all(v[0], v[1]); w[threadIdx.x] = all(w[0], w[1]); }
