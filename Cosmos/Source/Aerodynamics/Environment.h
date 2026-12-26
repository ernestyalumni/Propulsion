//------------------------------------------------------------------------------
/// \file Environment.h
/// \brief The air around the vehicle and the temperature of its wall.
///
/// Derivation: documents/derivations/StripAerodynamics.md, section 5.
/// Rust twin: cosmos_aerodynamics::environment.
//------------------------------------------------------------------------------
#ifndef AERODYNAMICS_ENVIRONMENT_H
#define AERODYNAMICS_ENVIRONMENT_H

#include "Atmosphere/PlanetaryAtmosphere.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <stdexcept>
#include <type_traits>

namespace Aerodynamics
{

/// Share of the kinetic energy that a turbulent boundary layer returns to an
/// insulated wall as temperature. Hopkins, NASA TN D-6945, 1972.
inline constexpr double turbulent_recovery_factor {0.88};

/// The undisturbed air and the wall.
template <std::floating_point Field = double>
struct AerodynamicEnvironment
{
  /// The air far from the vehicle.
  Atmosphere::AtmosphereState<Field> atmosphere;
  /// K. It enters the skin friction and the momentum of re-emitted molecules.
  Field wall_temperature;

  /// Host only. From the state of the air and the wall temperature in K.
  /// \throws std::invalid_argument unless the temperature is positive and
  ///   finite.
  static AerodynamicEnvironment create(
    const Atmosphere::AtmosphereState<Field>& atmosphere,
    const Field wall_temperature)
  {
    if (!(wall_temperature > static_cast<Field>(0)) ||
      !std::isfinite(wall_temperature))
    {
      throw std::invalid_argument("wall temperature not positive");
    }
    return AerodynamicEnvironment {atmosphere, wall_temperature};
  }

  /// With a wall that takes no heat from a turbulent boundary layer at the
  /// airspeed given in m/s. For ascent; at entry speeds the wall radiates, and
  /// StagnationHeating.h gives its temperature.
  COSMOS_HOST_DEVICE static AerodynamicEnvironment with_insulated_wall(
    const Atmosphere::AtmosphereState<Field>& atmosphere,
    const Field airspeed)
  {
    const Field one {static_cast<Field>(1)};
    const Field mach {airspeed / atmosphere.speed_of_sound};
    const Field rise {static_cast<Field>(0.5 * turbulent_recovery_factor) *
      (atmosphere.heat_capacity_ratio - one) * mach * mach};
    return AerodynamicEnvironment {
      atmosphere,
      atmosphere.temperature * (one + rise)};
  }

  /// Wall temperature over air temperature.
  COSMOS_HOST_DEVICE Field wall_temperature_ratio() const
  {
    return wall_temperature / atmosphere.temperature;
  }
};

static_assert(std::is_trivially_copyable_v<AerodynamicEnvironment<double>>);

} // namespace Aerodynamics

#endif // AERODYNAMICS_ENVIRONMENT_H
