//------------------------------------------------------------------------------
/// \file MonotoneCubic.h
/// \brief A smooth curve through knots that rises and falls only where the data
///   do, after Fritsch and Carlson.
///
/// An enthalpy table that is inverted for temperature must not get a second
/// root. On each interval, with the secant slope D and t = (x - x_i) / h,
///   p  = y_i + (x - x_i) (m_i + t (c + t d)),
///   c  = 3 D - 2 m_i - m_{i+1},   d = m_i + m_{i+1} - 2 D.
/// The curve is monotone when 0 <= m_i / D <= 3 at both ends. The slopes come
/// from parabolas through three knots and are shortened until that holds.
///
/// Third order on smooth data, exact for a parabola with no extremum inside.
/// The ends are held constant, as in PiecewiseLinear.
///
/// Derivation: documents/derivations/NumericalFoundations.md, section 7.4.
/// Rust twin: cosmos_numerical::interpolation::monotone_cubic.
//------------------------------------------------------------------------------
#ifndef NUMERICAL_INTERPOLATION_MONOTONE_CUBIC_H
#define NUMERICAL_INTERPOLATION_MONOTONE_CUBIC_H

#include "Numerical/Interpolation/Knots.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace Numerical
{
namespace Interpolation
{

template <std::floating_point Field = double>
class MonotoneCubic
{
  public:

    /// \throws std::invalid_argument for the knots PiecewiseLinear refuses, for
    ///   fewer than two, and for a step so steep that a coefficient overflows.
    MonotoneCubic(
      std::vector<Field> abscissae,
      std::vector<Field> ordinates
      ):
      abscissae_{std::move(abscissae)},
      ordinates_{std::move(ordinates)}
    {
      check_knots(abscissae_, ordinates_, 2);
      slopes_ = limited_slopes();
      for (std::size_t i {0}; i + 1 < abscissae_.size(); ++i)
      {
        const Coefficients of_interval {coefficients(i)};
        if (!std::isfinite(of_interval.quadratic) ||
          !std::isfinite(of_interval.cubic))
        {
          throw std::invalid_argument(
            "MonotoneCubic: interval " + std::to_string(i) + " is too steep");
        }
      }
    }

    const std::vector<Field>& abscissae() const
    {
      return abscissae_;
    }

    const std::vector<Field>& ordinates() const
    {
      return ordinates_;
    }

    /// The derivative at each knot.
    const std::vector<Field>& slopes() const
    {
      return slopes_;
    }

    Field value(const Field x) const
    {
      const Location<Field> at {
        locate(abscissae_.data(), static_cast<int>(abscissae_.size()), x)};
      const std::size_t i {static_cast<std::size_t>(at.lower)};
      if (at.lower == at.upper)
      {
        // An end knot. The fraction is 0, or NaN for a NaN.
        return ordinates_[i] + at.fraction;
      }
      const Coefficients of_interval {coefficients(i)};
      const Field t {at.fraction};
      return ordinates_[i] + (x - abscissae_[i]) *
        (slopes_[i] + t * (of_interval.quadratic + t * of_interval.cubic));
    }

    /// At an end the slope of the end knot, beyond it zero.
    Field derivative(const Field x) const
    {
      if (std::isnan(x))
      {
        return x;
      }
      if (x < abscissae_.front() || x > abscissae_.back())
      {
        return static_cast<Field>(0);
      }
      const Location<Field> at {
        locate(abscissae_.data(), static_cast<int>(abscissae_.size()), x)};
      const std::size_t i {static_cast<std::size_t>(at.lower)};
      if (at.lower == at.upper)
      {
        return slopes_[i];
      }
      const Coefficients of_interval {coefficients(i)};
      const Field two {static_cast<Field>(2)};
      const Field three {static_cast<Field>(3)};
      const Field t {at.fraction};
      return slopes_[i] + t *
        (two * of_interval.quadratic + three * t * of_interval.cubic);
    }

  private:

    /// c and d of p = y_i + (x - x_i) (m_i + t (c + t d)). Both are slopes.
    struct Coefficients
    {
      Field quadratic;
      Field cubic;
    };

    Field width(const std::size_t interval) const
    {
      return abscissae_[interval + 1] - abscissae_[interval];
    }

    Field secant(const std::size_t interval) const
    {
      return (ordinates_[interval + 1] - ordinates_[interval]) /
        width(interval);
    }

    Coefficients coefficients(const std::size_t i) const
    {
      const Field two {static_cast<Field>(2)};
      const Field three {static_cast<Field>(3)};
      const Field delta {secant(i)};
      return Coefficients {
        three * delta - two * slopes_[i] - slopes_[i + 1],
        slopes_[i] + slopes_[i + 1] - two * delta};
    }

    static bool have_one_sign(const Field a, const Field b)
    {
      const Field zero {static_cast<Field>(0)};
      return (a > zero && b > zero) || (a < zero && b < zero);
    }

    /// The slope at an end knot of the parabola through the last three knots.
    /// near is the interval next to the end.
    static Field end_slope(
      const Field near_width,
      const Field near_secant,
      const Field far_width,
      const Field far_secant)
    {
      const Field two {static_cast<Field>(2)};
      const Field slope {
        ((two * near_width + far_width) * near_secant -
          near_width * far_secant) / (near_width + far_width)};
      return have_one_sign(slope, near_secant) ? slope : static_cast<Field>(0);
    }

    std::vector<Field> parabola_slopes() const
    {
      const std::size_t last {abscissae_.size() - 1};
      std::vector<Field> slopes(abscissae_.size(), static_cast<Field>(0));
      if (last == 1)
      {
        slopes[0] = secant(0);
        slopes[1] = secant(0);
        return slopes;
      }
      slopes[0] = end_slope(width(0), secant(0), width(1), secant(1));
      slopes[last] = end_slope(
        width(last - 1),
        secant(last - 1),
        width(last - 2),
        secant(last - 2));
      for (std::size_t i {1}; i < last; ++i)
      {
        const Field left {secant(i - 1)};
        const Field right {secant(i)};
        if (have_one_sign(left, right))
        {
          slopes[i] = (width(i) * left + width(i - 1) * right) /
            (width(i - 1) + width(i));
        }
      }
      return slopes;
    }

    /// Each knot takes the smaller factor of its two intervals, so the curve of
    /// a mirrored table is the mirrored curve.
    std::vector<Field> limited_slopes() const
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field radius {static_cast<Field>(3)};
      std::vector<Field> slopes {parabola_slopes()};
      std::vector<Field> factors(slopes.size(), one);
      for (std::size_t i {0}; i + 1 < slopes.size(); ++i)
      {
        const Field delta {secant(i)};
        if (delta == zero)
        {
          continue;
        }
        const Field a {slopes[i] / delta};
        const Field b {slopes[i + 1] / delta};
        const Field norm_squared {a * a + b * b};
        if (norm_squared > radius * radius)
        {
          const Field factor {radius / std::sqrt(norm_squared)};
          factors[i] = std::min(factors[i], factor);
          factors[i + 1] = std::min(factors[i + 1], factor);
        }
      }
      for (std::size_t i {0}; i < slopes.size(); ++i)
      {
        slopes[i] *= factors[i];
      }
      return slopes;
    }

    std::vector<Field> abscissae_;
    std::vector<Field> ordinates_;
    std::vector<Field> slopes_;
};

} // namespace Interpolation
} // namespace Numerical

#endif // NUMERICAL_INTERPOLATION_MONOTONE_CUBIC_H
