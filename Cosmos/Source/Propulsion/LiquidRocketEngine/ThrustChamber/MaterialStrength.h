//------------------------------------------------------------------------------
/// \file MaterialStrength.h
/// \brief Yield strength as data over temperature, and the margin it leaves.
///
/// Derivation: documents/derivations/ThrustChamberAndInjector.md, section 8.5.
/// Rust twin:
/// cosmos_propulsion::liquid_engine::thrust_chamber::material_strength.
///
/// Linear between the points and refused outside them: an extrapolated strength
/// at a high wall temperature is the number that must not be made up.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_MATERIAL_STRENGTH_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_MATERIAL_STRENGTH_H

#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"

#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace ThrustChamber
{

/// strength / stress - 1. Negative where the stress exceeds the strength.
template <std::floating_point Field>
Field margin_of_safety(const Field strength, const Field effective_stress)
{
  return strength / effective_stress - static_cast<Field>(1);
}

template <std::floating_point Field = double>
struct StrengthPoint
{
  Field temperature; ///< K
  Field strength; ///< Pa
};

template <std::floating_point Field = double>
class TemperatureDependentStrength
{
  public:

    /// Throws std::invalid_argument unless there are at least two points, all
    /// numbers are positive and the temperatures increase.
    explicit TemperatureDependentStrength(
      std::vector<StrengthPoint<Field>> points
      ):
      points_{std::move(points)}
    {
      require(
        points_.size() >= 2,
        "a strength table needs at least two points");
      for (std::size_t i {0}; i < points_.size(); ++i)
      {
        require_positive(
          points_[i].temperature,
          "a temperature of a strength table");
        require_positive(points_[i].strength, "a strength of a strength table");
        require(
          i == 0 || points_[i - 1].temperature < points_[i].temperature,
          "the temperatures of a strength table must increase");
      }
    }

    const std::vector<StrengthPoint<Field>>& points() const
    {
      return points_;
    }

    /// Pa at a temperature in K. Throws std::invalid_argument outside the data.
    Field at(const Field temperature) const
    {
      require(
        temperature >= points_.front().temperature &&
          temperature <= points_.back().temperature,
        "the temperature is outside the strength data");
      std::size_t upper {1};
      while (points_[upper].temperature < temperature)
      {
        ++upper;
      }
      const StrengthPoint<Field>& below {points_[upper - 1]};
      const StrengthPoint<Field>& above {points_[upper]};
      const Field weight {(temperature - below.temperature) /
        (above.temperature - below.temperature)};
      // Two products, so that the value is exact at both points.
      return (static_cast<Field>(1) - weight) * below.strength +
        weight * above.strength;
    }

    /// Margin of safety of a stress in Pa at a temperature in K.
    Field margin(const Field temperature, const Field effective_stress) const
    {
      return margin_of_safety(at(temperature), effective_stress);
    }

  private:

    std::vector<StrengthPoint<Field>> points_;
};

} // namespace ThrustChamber
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_MATERIAL_STRENGTH_H
