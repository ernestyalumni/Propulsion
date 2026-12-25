//------------------------------------------------------------------------------
/// \file PiecewiseLinear.h
/// \brief A function known at knots, straight in between and held at its ends.
///
/// Between two knots a distance h apart the error is at most h^2 max|f''| / 8.
/// Holding the ends suits a drag coefficient above the last Mach number and is
/// wrong for an enthalpy: the caller has to know which.
///
/// Derivation: documents/derivations/NumericalFoundations.md, section 7.1.
/// Rust twin: cosmos_numerical::interpolation::piecewise_linear.
//------------------------------------------------------------------------------
#ifndef NUMERICAL_INTERPOLATION_PIECEWISE_LINEAR_H
#define NUMERICAL_INTERPOLATION_PIECEWISE_LINEAR_H

#include "Numerical/Interpolation/Knots.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>

namespace Numerical
{
namespace Interpolation
{

template <std::floating_point Field = double>
class PiecewiseLinear
{
  public:

    /// One knot is a constant.
    /// \throws std::invalid_argument if the lengths differ, there is no knot,
    ///   the abscissae do not increase, or a number is not finite.
    PiecewiseLinear(
      std::vector<Field> abscissae,
      std::vector<Field> ordinates
      ):
      abscissae_{std::move(abscissae)},
      ordinates_{std::move(ordinates)}
    {
      check_knots(abscissae_, ordinates_, 1);
    }

    const std::vector<Field>& abscissae() const
    {
      return abscissae_;
    }

    const std::vector<Field>& ordinates() const
    {
      return ordinates_;
    }

    Field value(const Field x) const
    {
      const Location<Field> at {
        locate(abscissae_.data(), static_cast<int>(abscissae_.size()), x)};
      return between(
        ordinates_[static_cast<std::size_t>(at.lower)],
        ordinates_[static_cast<std::size_t>(at.upper)],
        at.fraction);
    }

    /// The slope of the interval to the right of x. At the last knot the slope
    /// from inside, beyond the ends zero.
    Field derivative(const Field x) const
    {
      if (std::isnan(x))
      {
        return x;
      }
      const std::size_t last {abscissae_.size() - 1};
      if (last == 0 || x < abscissae_[0] || x > abscissae_[last])
      {
        return static_cast<Field>(0);
      }
      const Location<Field> at {
        locate(abscissae_.data(), static_cast<int>(abscissae_.size()), x)};
      std::size_t i {static_cast<std::size_t>(at.lower)};
      if (i == last)
      {
        --i;
      }
      return (ordinates_[i + 1] - ordinates_[i]) /
        (abscissae_[i + 1] - abscissae_[i]);
    }

  private:

    std::vector<Field> abscissae_;
    std::vector<Field> ordinates_;
};

} // namespace Interpolation
} // namespace Numerical

#endif // NUMERICAL_INTERPOLATION_PIECEWISE_LINEAR_H
