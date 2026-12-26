//------------------------------------------------------------------------------
/// \file StagnationHeating.h
/// \brief Convective heating of the stagnation point of a blunt body and the
///   temperature of a wall that radiates it away. Note, section 10.
///
/// Derivation: documents/derivations/StripAerodynamics.md. Equation numbers are
/// the note's. Rust twin: cosmos_aerodynamics::stagnation_heating.
//------------------------------------------------------------------------------
#ifndef AERODYNAMICS_STAGNATION_HEATING_H
#define AERODYNAMICS_STAGNATION_HEATING_H

#include "Aerodynamics/Blending.h"
#include "Aerodynamics/CompressibleFlow.h"
#include "Atmosphere/Gas.h"
#include "Atmosphere/PlanetaryAtmosphere.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <stdexcept>
#include <type_traits>

namespace Aerodynamics
{

/// K of eq. (38) in kg/(s m^(3/2) atm^(1/2)). Sutton and Graves, NASA TR R-376,
/// Table II (p. 39).
inline constexpr double air_heating_coefficient {0.1113};
inline constexpr double carbon_dioxide_heating_coefficient {0.1210};
inline constexpr double nitrogen_heating_coefficient {0.1112};

/// Pa in a standard atmosphere, exact.
inline constexpr double standard_atmosphere {101325.0};

/// sigma = 2 pi^5 k^4 / (15 h^3 c^2), W/(m^2 K^4). CODATA, exact since 2019.
inline constexpr double stefan_boltzmann_constant {5.670374419e-8};

/// Newton's method reaches round-off from within a factor of 2 in 6 steps.
inline constexpr int maximum_radiation_iterations {12};

/// The stagnation point of a spherical nose.
template <std::floating_point Field = double>
struct StagnationPoint
{
  /// K / sqrt(101325), kg/(s m^(3/2) Pa^(1/2)).
  Field coefficient_;
  Field nose_radius_;  // m
  Field emissivity_;

  /// Host only. From K in kg/(s m^(3/2) atm^(1/2)), the radius of curvature in
  /// m and the emissivity of the wall.
  /// \throws std::invalid_argument unless K and the radius are positive and the
  ///   emissivity is in (0, 1].
  static StagnationPoint create(
    const Field heating_coefficient,
    const Field nose_radius,
    const Field emissivity)
  {
    const Field zero {static_cast<Field>(0)};
    if (!(heating_coefficient > zero) || !std::isfinite(heating_coefficient))
    {
      throw std::invalid_argument("StagnationPoint: coefficient not positive");
    }
    if (!(nose_radius > zero) || !std::isfinite(nose_radius))
    {
      throw std::invalid_argument("StagnationPoint: radius not positive");
    }
    if (!(emissivity > zero) || !(emissivity <= static_cast<Field>(1)))
    {
      throw std::invalid_argument("StagnationPoint: emissivity out of range");
    }
    return StagnationPoint {
      heating_coefficient /
        std::sqrt(static_cast<Field>(standard_atmosphere)),
      nose_radius,
      emissivity};
  }

  /// Eq. (38), W/m^2, into a wall at wall_temperature in K.
  COSMOS_HOST_DEVICE Field heat_flux(
    const Atmosphere::AtmosphereState<Field>& air,
    const Field airspeed,
    const Field wall_temperature) const
  {
    return conductance(air, airspeed) *
      (static_cast<Field>(0.5) * airspeed * airspeed +
        heat_capacity(air) * (air.temperature - wall_temperature));
  }

  /// Eq. (40), K: where the wall radiates all it receives.
  COSMOS_HOST_DEVICE Field equilibrium_wall_temperature(
    const Atmosphere::AtmosphereState<Field>& air,
    const Field airspeed) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field transfer {conductance(air, airspeed)};
    const Field slope {transfer * heat_capacity(air)};
    const Field supply {transfer *
      (static_cast<Field>(0.5) * airspeed * airspeed +
        heat_capacity(air) * air.temperature)};
    if (!(supply > zero))
    {
      return zero;
    }
    const Field radiation {
      emissivity_ * static_cast<Field>(stefan_boltzmann_constant)};
    // Each term alone gives a temperature that is not below the root.
    Field temperature {minimum(
      supply / slope,
      std::sqrt(std::sqrt(supply / radiation)))};
    for (int i {0}; i < maximum_radiation_iterations; ++i)
    {
      const Field cube {radiation * temperature * temperature * temperature};
      const Field next {temperature -
        (cube * temperature + slope * temperature - supply) /
          (static_cast<Field>(4) * cube + slope)};
      if (!(next < temperature))
      {
        break;
      }
      temperature = next;
    }
    return temperature;
  }

  /// K sqrt(p_s / r_n), kg/(m^2 s).
  COSMOS_HOST_DEVICE Field conductance(
    const Atmosphere::AtmosphereState<Field>& air,
    const Field airspeed) const
  {
    const Field mach {airspeed / air.speed_of_sound};
    const Field stagnation_pressure {air.pressure +
      static_cast<Field>(0.5) * air.density * airspeed * airspeed *
        stagnation_pressure_coefficient(mach, air.heat_capacity_ratio)};
    return coefficient_ * std::sqrt(stagnation_pressure / nose_radius_);
  }

  /// c_p = gamma R / ((gamma - 1) M), J/(kg K).
  COSMOS_HOST_DEVICE static Field heat_capacity(
    const Atmosphere::AtmosphereState<Field>& air)
  {
    const Field gamma {air.heat_capacity_ratio};
    return gamma / (gamma - static_cast<Field>(1)) *
      static_cast<Field>(Atmosphere::molar_gas_constant) / air.molar_mass;
  }
};

static_assert(std::is_trivially_copyable_v<StagnationPoint<double>>);

} // namespace Aerodynamics

#endif // AERODYNAMICS_STAGNATION_HEATING_H
