//------------------------------------------------------------------------------
/// \file ShaftLimit.h
/// \brief The limit of a turbine that has to lift its own gas: closed form for
///   one shaft and constant properties.
///
/// In a closed cycle a higher turbine inlet pressure asks for more pump power,
/// in proportion, while the work of the gas grows ever more slowly. With the
/// pressure ratio pi, kappa = (gamma - 1) / gamma, the loading A and the relief
/// b by the tank pressure the balance is
///   A pi - b = 1 - pi^(-kappa),
/// which has two roots up to a largest A and none above.
///
/// Derivation: documents/derivations/EngineCycles.md, section 7.
/// Rust twin: cosmos_propulsion::liquid_engine::cycle::shaft_limit.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_SHAFT_LIMIT_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_SHAFT_LIMIT_H

#include "Numerical/RootFinding/BracketedRoot.h"
#include "Propulsion/LiquidRocketEngine/Cycle/CycleError.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <optional>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cycle
{

/// The two numbers a closed shaft depends on beside its loading.
template <std::floating_point Field = double>
class ClosedShaft
{
  public:

    /// \param exponent (gamma - 1) / gamma, in (0, 1].
    /// \param relief The part of the pump power that the pressure at the pump
    ///   inlet saves, over the largest power of the gas, m_t c_p T eta_t.
    ///   Negative if the shaft also drives a pump whose power does not rise
    ///   with the turbine inlet pressure, and above -1: the gas has no more
    ///   power than that.
    /// \throws CycleError<Field>::InvalidInput
    ClosedShaft(const Field exponent, const Field relief):
      exponent_{Details::fraction("isentropic temperature exponent", exponent)},
      relief_{relief}
    {
      if (!(relief > -static_cast<Field>(1)) || !std::isfinite(relief))
      {
        throw typename CycleError<Field>::InvalidInput {
          "relief by the inlet pressure",
          relief};
      }
    }

    /// Turbine power less pump power over the largest power of the gas.
    Field surplus(const Field loading, const Field pressure_ratio) const
    {
      return static_cast<Field>(1) - std::pow(pressure_ratio, -exponent_) -
        loading * pressure_ratio + relief_;
    }

    /// The turbine pressure ratio at the largest loading, Eq. (7.2), at least
    /// one.
    Field pressure_ratio_at_limit() const
    {
      const Field one {static_cast<Field>(1)};
      return std::max(
        std::pow((one + exponent_) / (one + relief_), one / exponent_),
        one);
    }

    /// The largest loading that a turbine can carry, Eq. (7.2). At a pressure
    /// ratio of 1 the gas does no work, so for b >= kappa the limit is b.
    Field largest_loading() const
    {
      const Field one {static_cast<Field>(1)};
      if (relief_ >= exponent_)
      {
        return relief_;
      }
      return exponent_ * std::pow(
        (one + relief_) / (one + exponent_),
        (one + exponent_) / exponent_);
    }

    /// The smaller of the two pressure ratios that balance the shaft, or
    /// nothing above the largest loading.
    /// \throws CycleError<Field>::InvalidInput for a loading that is not
    ///   positive and finite.
    std::optional<Field> pressure_ratio(const Field loading) const
    {
      const Field one {static_cast<Field>(1)};
      Details::positive("shaft loading", loading);
      if (loading > largest_loading())
      {
        return std::nullopt;
      }
      if (loading <= relief_)
      {
        return one;
      }
      // The surplus is concave in the logarithm x of the pressure ratio, so
      // the smaller root lies between 0 and the summit.
      const Field summit {
        std::pow(exponent_ / loading, one / (one + exponent_))};
      const auto root = attempt([this, loading, summit]()
      {
        return Numerical::RootFinding::brent_root(
          [this, loading](const Field x)
          {
            return surplus(loading, std::exp(x));
          },
          static_cast<Field>(0),
          std::log(summit),
          std::numeric_limits<Field>::epsilon(),
          maximum_iterations);
      });
      // At the limit itself round-off may leave no change of sign.
      return root.value ? std::exp(*root.value) : summit;
    }

  private:

    static constexpr int maximum_iterations {200};

    Field exponent_;
    Field relief_;
};

} // namespace Cycle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_SHAFT_LIMIT_H
