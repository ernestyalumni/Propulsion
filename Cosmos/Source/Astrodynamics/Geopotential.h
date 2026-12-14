#ifndef ASTRODYNAMICS_GEOPOTENTIAL_H
#define ASTRODYNAMICS_GEOPOTENTIAL_H

#include "Algebra/Modules/Vectors/Vector3.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <concepts>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <vector>

namespace Astrodynamics
{
namespace Geopotential
{

template <std::floating_point Field = double>
using Vector3 = Algebra::Modules::Vectors::Vector3<Field>;

/// Fully normalized Stokes coefficient Cbar_nm, Sbar_nm.
struct NormalizedStokes
{
  int degree;
  int order;
  double c_bar;
  double s_bar;
};

namespace detail
{

inline constexpr int kDegreeLimit {70};
/// Pairs (n, m) with 2 <= n <= 70 and 0 <= m <= n.
inline constexpr int kCoefficientCount {2553};

inline std::string_view trim(std::string_view text)
{
  while (!text.empty() &&
    (text.front() == ' ' || text.front() == '\t' || text.front() == '\r'))
  {
    text.remove_prefix(1);
  }
  while (!text.empty() &&
    (text.back() == ' ' || text.back() == '\t' || text.back() == '\r'))
  {
    text.remove_suffix(1);
  }
  return text;
}

inline void reject_unparsed(std::string_view token, const char* end)
{
  if (end != token.data() + token.size())
  {
    throw std::invalid_argument("EGM96 coefficient table could not be parsed");
  }
}

inline int parse_int(std::string_view token)
{
  int value {0};
  const std::from_chars_result parsed {
    std::from_chars(token.data(), token.data() + token.size(), value)};
  if (parsed.ec != std::errc())
  {
    throw std::invalid_argument("EGM96 coefficient table could not be parsed");
  }
  reject_unparsed(token, parsed.ptr);
  return value;
}

inline double parse_double(std::string_view token)
{
  double value {0.0};
  const std::from_chars_result parsed {
    std::from_chars(token.data(), token.data() + token.size(), value)};
  if (parsed.ec != std::errc())
  {
    throw std::invalid_argument("EGM96 coefficient table could not be parsed");
  }
  reject_unparsed(token, parsed.ptr);
  return value;
}

inline int clamp_harmonic(int value)
{
  if (value < 0)
  {
    return 0;
  }
  if (value > kDegreeLimit)
  {
    return kDegreeLimit;
  }
  return value;
}

inline int stokes_index(int degree, int order)
{
  return (((degree - 2) * (degree + 2) + degree) / 2) - 1 + order;
}

/// N_nm = sqrt( (n+m)! / ((n-m)! k (2n+1)) ), k = 1 for m = 0 and 2 otherwise.
inline double normalization_factor(int degree, int order)
{
  const double k {(order == 0) ? 1.0 : 2.0};
  double rising {1.0};
  for (int term {degree - order + 1}; term <= degree + order; ++term)
  {
    rising *= static_cast<double>(term);
  }
  return std::sqrt(rising / (k * (2.0 * static_cast<double>(degree) + 1.0)));
}

inline void validate_coefficient(const NormalizedStokes& coefficient)
{
  if (coefficient.degree < 2 ||
    coefficient.degree > kDegreeLimit ||
    coefficient.order < 0 ||
    coefficient.order > coefficient.degree)
  {
    throw std::invalid_argument(
      "Stokes coefficient is outside degree and order 2 through 70");
  }
  if (!std::isfinite(coefficient.c_bar) || !std::isfinite(coefficient.s_bar))
  {
    throw std::invalid_argument("Stokes coefficient is not finite");
  }
}

} // namespace detail

/// Parse `n,m,Cbar,Sbar` rows. Blank lines and `#` comments are ignored.
inline std::vector<NormalizedStokes> parse_normalized_stokes(
  std::string_view text)
{
  std::vector<NormalizedStokes> rows;
  std::size_t cursor {0};
  while (cursor <= text.size())
  {
    const std::size_t end {text.find('\n', cursor)};
    const std::size_t stop {(end == std::string_view::npos) ? text.size() : end};
    const std::string_view line {detail::trim(text.substr(cursor, stop - cursor))};
    if (end == std::string_view::npos)
    {
      cursor = text.size() + 1;
    }
    else
    {
      cursor = end + 1;
    }
    if (line.empty() || line.front() == '#')
    {
      continue;
    }
    if (line.front() == 'n' || line.front() == 'N')
    {
      continue;
    }
    const std::size_t first {line.find(',')};
    const std::size_t second {
      (first == std::string_view::npos) ? std::string_view::npos
        : line.find(',', first + 1)};
    const std::size_t third {
      (second == std::string_view::npos) ? std::string_view::npos
        : line.find(',', second + 1)};
    if (first == std::string_view::npos ||
      second == std::string_view::npos ||
      third == std::string_view::npos ||
      line.find(',', third + 1) != std::string_view::npos)
    {
      throw std::invalid_argument(
        "EGM96 coefficient table could not be parsed");
    }
    rows.push_back(NormalizedStokes{
      detail::parse_int(detail::trim(line.substr(0, first))),
      detail::parse_int(detail::trim(line.substr(first + 1, second - first - 1))),
      detail::parse_double(detail::trim(line.substr(second + 1, third - second - 1))),
      detail::parse_double(detail::trim(line.substr(third + 1)))});
  }
  return rows;
}

//------------------------------------------------------------------------------
/// Earth-fixed EGM96 acceleration from fully normalized Stokes coefficients.
///
/// `position_earth_fixed` is already in the Earth-fixed frame. This function
/// does not rotate between inertial and Earth-fixed coordinates. The
/// acceleration uses the length unit implied by `gravitational_parameter`
/// (length^3/time^2) and `reference_radius`.
///
/// Degree and order clamp to [0, 70]. Degree 0 or 1 returns only the
/// point-mass acceleration. From degree 2 the aspherical part is Pines'
/// unnormalized direction-cosine recurrence (derived Legendre functions of
/// z/r, longitude carried by powers of (x + i y)/r), the form in pious_squid's
/// Dart EarthGravity. C_nm = Cbar_nm / N_nm with
/// N_nm = sqrt((n+m)! / ((n-m)! k (2n+1))), k = 1 when m = 0 and k = 2
/// otherwise. The recurrence does not divide by the cylindrical radius, so
/// the polar axis is not singular.
//------------------------------------------------------------------------------
template <std::floating_point Field>
Vector3<Field> acceleration(
  Field gravitational_parameter,
  Field reference_radius,
  int degree,
  int order,
  const std::vector<NormalizedStokes>& coefficients,
  const Vector3<Field>& position_earth_fixed)
{
  if (!std::isfinite(gravitational_parameter) ||
    !std::isfinite(reference_radius) ||
    reference_radius < static_cast<Field>(0))
  {
    throw std::invalid_argument(
      "geopotential mu and reference radius must be finite and the radius non-negative");
  }
  if (!std::isfinite(position_earth_fixed.x()) ||
    !std::isfinite(position_earth_fixed.y()) ||
    !std::isfinite(position_earth_fixed.z()))
  {
    throw std::invalid_argument("geopotential position is singular");
  }
  const Field radius {position_earth_fixed.norm()};
  if (!(radius > static_cast<Field>(0)))
  {
    throw std::invalid_argument("geopotential position is singular");
  }
  for (const NormalizedStokes& coefficient : coefficients)
  {
    detail::validate_coefficient(coefficient);
  }

  const int harmonic_degree {detail::clamp_harmonic(degree)};
  const int harmonic_order {detail::clamp_harmonic(order)};
  const Field inverse_radius {static_cast<Field>(1) / radius};
  const Field x_hat {position_earth_fixed.x() * inverse_radius};
  const Field y_hat {position_earth_fixed.y() * inverse_radius};
  const Field z_hat {position_earth_fixed.z() * inverse_radius};
  if (harmonic_degree < 2)
  {
    const Field scale {
      -gravitational_parameter * inverse_radius * inverse_radius * inverse_radius};
    return position_earth_fixed * scale;
  }

  std::vector<Field> c_un(
    static_cast<std::size_t>(detail::kCoefficientCount),
    static_cast<Field>(0));
  std::vector<Field> s_un(
    static_cast<std::size_t>(detail::kCoefficientCount),
    static_cast<Field>(0));
  for (const NormalizedStokes& coefficient : coefficients)
  {
    const double scale {
      detail::normalization_factor(coefficient.degree, coefficient.order)};
    const std::size_t index {static_cast<std::size_t>(
      detail::stokes_index(coefficient.degree, coefficient.order))};
    c_un[index] = static_cast<Field>(coefficient.c_bar / scale);
    s_un[index] = static_cast<Field>(coefficient.s_bar / scale);
  }

  Field radial_power {reference_radius * inverse_radius};
  const Field radius_ratio {radial_power};
  const Field mu_over_r2 {
    gravitational_parameter * inverse_radius * inverse_radius};
  Field sum_h {0};
  Field sum_gm {0};
  Field sum_j {0};
  Field sum_k {0};
  const std::size_t slots {static_cast<std::size_t>(
    std::max(harmonic_degree, harmonic_order) + 4)};
  std::vector<Field> c_til(slots, static_cast<Field>(0));
  std::vector<Field> s_til(slots, static_cast<Field>(0));
  std::vector<Field> p_n(slots, static_cast<Field>(0));
  std::vector<Field> p_nm1(slots, static_cast<Field>(0));
  std::vector<Field> p_nm2(slots, static_cast<Field>(0));
  p_nm2[0] = static_cast<Field>(1);
  p_nm1[0] = z_hat;
  p_nm1[1] = static_cast<Field>(1);
  c_til[0] = static_cast<Field>(1);
  c_til[1] = x_hat;
  s_til[1] = y_hat;

  for (int n {2}; n <= harmonic_degree; ++n)
  {
    const Field n_f {static_cast<Field>(n)};
    const Field two_n_minus_1 {static_cast<Field>(2) * n_f - static_cast<Field>(1)};
    radial_power *= radius_ratio;
    const Field c_n0 {c_un[static_cast<std::size_t>(detail::stokes_index(n, 0))]};
    p_n[0] = (two_n_minus_1 * z_hat * p_nm1[0]
      - (n_f - static_cast<Field>(1)) * p_nm2[0]) / n_f;
    p_n[1] = p_nm2[1] + two_n_minus_1 * p_nm1[0];
    p_n[2] = p_nm2[2] + two_n_minus_1 * p_nm1[1];
    Field sum_hn {p_n[1] * c_n0};
    Field sum_gmn {p_n[0] * c_n0 * (n_f + static_cast<Field>(1))};
    if (harmonic_order > 0)
    {
      Field sum_jn {0};
      Field sum_kn {0};
      const std::size_t n_index {static_cast<std::size_t>(n)};
      c_til[n_index] = c_til[1] * c_til[n_index - 1] - s_til[1] * s_til[n_index - 1];
      s_til[n_index] = s_til[1] * c_til[n_index - 1] + c_til[1] * s_til[n_index - 1];
      const int lim {(n < harmonic_order) ? n : harmonic_order};
      for (int m {1}; m <= lim; ++m)
      {
        const Field m_f {static_cast<Field>(m)};
        const std::size_t m_index {static_cast<std::size_t>(m)};
        p_n[m_index + 1] = p_nm2[m_index + 1] + two_n_minus_1 * p_nm1[m_index];
        const std::size_t index {static_cast<std::size_t>(detail::stokes_index(n, m))};
        const Field c_nm {c_un[index]};
        const Field s_nm {s_un[index]};
        const Field b_nm {c_nm * c_til[m_index] + s_nm * s_til[m_index]};
        const Field b_nm_prev {
          c_nm * c_til[m_index - 1] + s_nm * s_til[m_index - 1]};
        const Field a_nm_prev {
          c_nm * s_til[m_index - 1] - s_nm * c_til[m_index - 1]};
        sum_hn += p_n[m_index + 1] * b_nm;
        sum_gmn += (n_f + m_f + static_cast<Field>(1)) * p_n[m_index] * b_nm;
        sum_jn += m_f * p_n[m_index] * b_nm_prev;
        sum_kn -= m_f * p_n[m_index] * a_nm_prev;
      }
      sum_j += radial_power * sum_jn;
      sum_k += radial_power * sum_kn;
    }
    sum_h += radial_power * sum_hn;
    sum_gm += radial_power * sum_gmn;
    if (n < harmonic_degree)
    {
      for (int i {0}; i <= n; ++i)
      {
        const std::size_t index {static_cast<std::size_t>(i)};
        p_nm2[index] = p_nm1[index];
        p_nm1[index] = p_n[index];
      }
    }
  }

  // The leading 1 is the point mass. lambda and the sums are aspherical.
  const Field lambda {sum_gm + z_hat * sum_h};
  const Field scale {-mu_over_r2};
  return Vector3<Field>{
    scale * ((static_cast<Field>(1) + lambda) * x_hat - sum_j),
    scale * ((static_cast<Field>(1) + lambda) * y_hat - sum_k),
    scale * ((static_cast<Field>(1) + lambda) * z_hat - sum_h)};
}

} // namespace Geopotential
} // namespace Astrodynamics

#endif // ASTRODYNAMICS_GEOPOTENTIAL_H
