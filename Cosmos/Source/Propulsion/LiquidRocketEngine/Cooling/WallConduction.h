//------------------------------------------------------------------------------
/// \file WallConduction.h
/// \brief Conductivity of a wall that depends on temperature, and conduction
///   across it.
///
/// The integral of the conductivity over temperature, Kirchhoff's transform,
/// turns the problem into a linear one: heat flux times thickness is the
/// difference of the integral between the two faces.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, section 6.
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::wall_conduction.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_WALL_CONDUCTION_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_WALL_CONDUCTION_H

#include "Propulsion/LiquidRocketEngine/Cooling/CoolingError.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cooling
{

/// Lowest and highest temperature of the data behind grcop_84, K.
inline constexpr std::array<double, 2> GRCOP_84_TEMPERATURE_RANGE {
  90.0, 1173.0};

/// Spacing of the points of grcop_84, K.
inline constexpr double GRCOP_84_TEMPERATURE_STEP {10.0};

/// Eq. (6.3): k = 6893 - 3466 L + 599.5 L^2 - 34.18 L^3 with L = ln T, W/(m K).
inline constexpr std::array<double, 4> GRCOP_84_COEFFICIENTS {
  6893.0, -3466.0, 599.5, -34.18};

/// Thermal conductivity, linear between measured points.
template <std::floating_point Field = double>
class WallConductivity
{
  public:

    /// At least two points of temperature in K, increasing, and conductivity
    /// in W/(m K). A constant conductivity is two equal points at the ends of
    /// the range where the material may be used.
    explicit WallConductivity(
      const std::vector<std::array<Field, 2>>& points
      ):
      temperatures_{},
      conductivities_{},
      integrals_{}
    {
      if (points.size() < 2)
      {
        throw typename CoolingError<Field>::InvalidInput {
          "number of conductivity points",
          static_cast<Field>(points.size())};
      }
      temperatures_.reserve(points.size());
      conductivities_.reserve(points.size());
      integrals_.reserve(points.size());
      Field integral {static_cast<Field>(0)};
      for (const auto& [temperature, conductivity] : points)
      {
        positive("wall temperature", temperature);
        positive("wall conductivity", conductivity);
        if (!temperatures_.empty())
        {
          const Field step {positive(
            "step of the wall temperature",
            temperature - temperatures_.back())};
          integral += step * (conductivities_.back() + conductivity) /
            static_cast<Field>(2);
        }
        temperatures_.push_back(temperature);
        conductivities_.push_back(conductivity);
        integrals_.push_back(integral);
      }
    }

    /// K, where the data begin and end.
    std::array<Field, 2> temperature_range() const
    {
      return {temperatures_.front(), temperatures_.back()};
    }

    /// Throws WallTemperatureOutsideData unless the conductivity is known at
    /// this temperature in K, which it returns.
    Field check_temperature(const Field temperature) const
    {
      if (!(temperature >= temperatures_.front()) ||
        !(temperature <= temperatures_.back()))
      {
        throw typename CoolingError<Field>::WallTemperatureOutsideData {
          temperature, temperatures_.front(), temperatures_.back()};
      }
      return temperature;
    }

    /// W/(m K) at a temperature in K. Beyond the data it is the value at the
    /// nearer end; only a search for the solution may go there.
    Field at(const Field temperature) const
    {
      if (temperature <= temperatures_.front())
      {
        return conductivities_.front();
      }
      if (temperature >= temperatures_.back())
      {
        return conductivities_.back();
      }
      const std::size_t j {interval(temperatures_, temperature)};
      return conductivities_[j] +
        slope(j) * (temperature - temperatures_[j]);
    }

    /// Heat flux times thickness, W/m, between a cold and a hot face in K: the
    /// integral of the conductivity between them, Eq. (6.1).
    Field conducted(
      const Field cold_temperature,
      const Field hot_temperature) const
    {
      return integral_to(hot_temperature) - integral_to(cold_temperature);
    }

    /// The temperature in K of the hot face, from that of the cold face and
    /// the heat flux times the thickness, W/m, Eq. (6.2).
    Field hot_side_temperature(
      const Field cold_temperature,
      const Field conducted) const
    {
      const Field integral {integral_to(cold_temperature) + conducted};
      if (integral <= static_cast<Field>(0))
      {
        return temperatures_.front() + integral / conductivities_.front();
      }
      if (integral >= integrals_.back())
      {
        return temperatures_.back() +
          (integral - integrals_.back()) / conductivities_.back();
      }
      const std::size_t j {interval(integrals_, integral)};
      const Field two {static_cast<Field>(2)};
      const Field rest {integral - integrals_[j]};
      const Field k {conductivities_[j]};
      return temperatures_[j] +
        two * rest / (k + std::sqrt(k * k + two * slope(j) * rest));
    }

  private:

    /// Zero at the first point, W/m.
    Field integral_to(const Field temperature) const
    {
      if (temperature <= temperatures_.front())
      {
        return conductivities_.front() * (temperature - temperatures_.front());
      }
      if (temperature >= temperatures_.back())
      {
        return integrals_.back() +
          conductivities_.back() * (temperature - temperatures_.back());
      }
      const std::size_t j {interval(temperatures_, temperature)};
      const Field above {temperature - temperatures_[j]};
      return integrals_[j] + above *
        (conductivities_[j] + slope(j) * above / static_cast<Field>(2));
    }

    /// W/(m K^2) between points j and j + 1.
    Field slope(const std::size_t j) const
    {
      return (conductivities_[j + 1] - conductivities_[j]) /
        (temperatures_[j + 1] - temperatures_[j]);
    }

    /// j with values[j] <= value < values[j + 1], for a value inside the list.
    static std::size_t interval(
      const std::vector<Field>& values,
      const Field value)
    {
      return static_cast<std::size_t>(
        std::upper_bound(values.begin(), values.end(), value) -
          values.begin()) - 1;
    }

    std::vector<Field> temperatures_; ///< K, increasing
    std::vector<Field> conductivities_; ///< W/(m K)
    /// Integral of the conductivity from the first temperature, W/m.
    std::vector<Field> integrals_;
};

/// GRCop-84, copper with 8 % chromium and 4 % niobium, 90 to 1173 K. NASA
/// CR-2000-210055 Eq. 17, a fit to five powder lots with a scatter of
/// 6.6 W/(m K), tabulated every 10 K.
template <std::floating_point Field = double>
WallConductivity<Field> grcop_84()
{
  const auto [lowest, highest] = GRCOP_84_TEMPERATURE_RANGE;
  std::vector<std::array<Field, 2>> points {};
  const auto add = [&points](const double temperature)
  {
    const double logarithm {std::log(temperature)};
    double conductivity {0.0};
    for (std::size_t j {GRCOP_84_COEFFICIENTS.size()}; j-- > 0;)
    {
      conductivity = conductivity * logarithm + GRCOP_84_COEFFICIENTS[j];
    }
    points.push_back({
      static_cast<Field>(temperature),
      static_cast<Field>(conductivity)});
  };
  for (int j {0}; lowest + GRCOP_84_TEMPERATURE_STEP * j < highest; ++j)
  {
    add(lowest + GRCOP_84_TEMPERATURE_STEP * j);
  }
  add(highest);
  return WallConductivity<Field> {points};
}

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_WALL_CONDUCTION_H
