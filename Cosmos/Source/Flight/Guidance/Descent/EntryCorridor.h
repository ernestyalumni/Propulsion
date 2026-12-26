//------------------------------------------------------------------------------
/// \file EntryCorridor.h
/// \brief Closed forms for entry: limits as densities, heating, equilibrium
///   glide, ballistic entry.
///
/// The glide formulas are for a sphere at rest, a small flight-path angle and
/// constant lift and drag coefficients.
///
/// Derivation: documents/derivations/EntryAndLandingGuidance.md, section 4.
/// Rust twin: cosmos_flight::guidance::descent::entry_corridor.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_DESCENT_ENTRY_CORRIDOR_H
#define FLIGHT_GUIDANCE_DESCENT_ENTRY_CORRIDOR_H

#include "Atmosphere/Planet.h"
#include "Flight/Guidance/Descent/Common.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>

namespace Flight
{
namespace Guidance
{
namespace Descent
{

/// K of q sqrt(R / p) = K (h_s - h_w) for air, in kg / (s m^(3/2) atm^(1/2)).
/// Sutton and Graves, NASA TR R-376, Table II.
inline constexpr double AIR_HEAT_TRANSFER_COEFFICIENT {0.1113};
/// The same for carbon dioxide, Table II. The nitrogen and argon of the Mars
/// atmosphere change it by 0.2 percent.
inline constexpr double CARBON_DIOXIDE_HEAT_TRANSFER_COEFFICIENT {0.1210};
/// Pa per atm, as TR R-376 uses it (list of symbols).
inline constexpr double STANDARD_ATMOSPHERE {101325.0};

/// k = K / (2 sqrt(atm)) in kg^(1/2) / m, for q = k sqrt(rho / R) V^3: equation
/// (4.4), with p_s = rho V^2, h_s = V^2 / 2 and a cold wall.
/// `heat_transfer_coefficient` is K in the unit of TR R-376.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field heat_flux_coefficient(
  const Field heat_transfer_coefficient)
{
  return heat_transfer_coefficient / (static_cast<Field>(2) *
    std::sqrt(static_cast<Field>(STANDARD_ATMOSPHERE)));
}

/// W/m^2, convective, at the stagnation point of a blunt nose with a cold wall:
/// equation (4.4). `coefficient` from heat_flux_coefficient in kg^(1/2)/m,
/// `nose_radius` in m, `density` in kg/m^3, `speed` in m/s.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field stagnation_point_heat_flux(
  const Field coefficient,
  const Field nose_radius,
  const Field density,
  const Field speed)
{
  return coefficient * std::sqrt(density / nose_radius) *
    speed * speed * speed;
}

/// What the vehicle can bear on the way in.
template <std::floating_point Field = double>
struct EntryLimits
{
  Field dynamic_pressure; ///< Pa
  /// Aerodynamic force over the mass times 9.80665 m/s^2, on every planet:
  /// structures and passengers do not count in local gravity.
  Field load_factor;
  Field heat_flux; ///< W/m^2, by stagnation_point_heat_flux
  Field nose_radius; ///< m
  Field heat_flux_coefficient; ///< kg^(1/2)/m, from the function of that name

  /// All above zero, in the units of the fields. Host only.
  /// \throws std::invalid_argument for other numbers.
  static EntryLimits create(
    const Field dynamic_pressure,
    const Field load_factor,
    const Field heat_flux,
    const Field nose_radius,
    const Field heat_flux_coefficient)
  {
    return EntryLimits {
      Details::checked_positive(dynamic_pressure, "dynamic_pressure"),
      Details::checked_positive(load_factor, "load_factor"),
      Details::checked_positive(heat_flux, "heat_flux"),
      Details::checked_positive(nose_radius, "nose_radius"),
      Details::checked_positive(
        heat_flux_coefficient, "heat_flux_coefficient")};
  }

  /// kg/m^3, the greatest density at which none of the limits is passed:
  /// equations (4.1) to (4.3). `speed` in m/s and above zero, `lift` and `drag`
  /// per dynamic pressure and mass in m^2/kg.
  COSMOS_HOST_DEVICE Field greatest_density(
    const Field speed,
    const Field lift,
    const Field drag) const
  {
    const Field two {static_cast<Field>(2)};
    const Field square {speed * speed};
    const Field by_pressure {two * dynamic_pressure / square};
    const Field by_load {
      two * load_factor *
        static_cast<Field>(Atmosphere::earth_standard_gravity) /
        (square * std::sqrt(lift * lift + drag * drag))};
    const Field root {heat_flux / (heat_flux_coefficient * square * speed)};
    const Field by_heat {nose_radius * root * root};
    return Details::smaller(Details::smaller(by_pressure, by_load), by_heat);
  }
};

/// cos(bank) with which a vehicle glides in equilibrium at a density in kg/m^3:
/// equation (4.6). Flying deeper than that density takes a smaller cosine, so
/// this is the least cosine that keeps the density as a limit. It is negative
/// above circular speed, and above one when no bank angle will do. `speed` in
/// m/s, `radius` from the centre of the planet in m, `gravity` in m/s^2, `lift`
/// per dynamic pressure and mass in m^2/kg.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field glide_lift_fraction(
  const Field density,
  const Field speed,
  const Field radius,
  const Field gravity,
  const Field lift)
{
  const Field square {speed * speed};
  return (gravity - square / radius) * static_cast<Field>(2) /
    (density * square * lift);
}

/// kg/m^3, where a vehicle glides in equilibrium: equation (4.5).
/// `vertical_lift` is lift cos(bank) in m^2/kg.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field equilibrium_glide_density(
  const Field speed,
  const Field radius,
  const Field gravity,
  const Field vertical_lift)
{
  return glide_lift_fraction(
    static_cast<Field>(1), speed, radius, gravity, vertical_lift);
}

/// A glide in equilibrium between two speeds below circular speed.
template <std::floating_point Field = double>
struct EquilibriumGlide
{
  Field radius; ///< m, of the orbit at whose height the vehicle glides
  Field gravity; ///< m/s^2, at that radius
  /// lift cos(bank) per dynamic pressure and mass, m^2/kg
  Field vertical_lift;
  Field drag; ///< per dynamic pressure and mass, m^2/kg

  /// m/s, of a circular orbit at the radius of the glide.
  COSMOS_HOST_DEVICE Field circular_speed() const
  {
    return std::sqrt(gravity * radius);
  }

  /// m, along the ground at the radius of the glide, from one speed in m/s down
  /// to another: equation (4.7).
  COSMOS_HOST_DEVICE Field range(
    const Field from_speed,
    const Field to_speed) const
  {
    const Field one {static_cast<Field>(1)};
    const Field circular {circular_speed()};
    const Field start {from_speed / circular};
    const Field end {to_speed / circular};
    return vertical_lift / drag * radius / static_cast<Field>(2) *
      std::log((one - end * end) / (one - start * start));
  }

  /// s, between the same speeds: equation (4.8).
  COSMOS_HOST_DEVICE Field duration(
    const Field from_speed,
    const Field to_speed) const
  {
    const Field circular {circular_speed()};
    return vertical_lift / drag * std::sqrt(radius / gravity) *
      (inverse_hyperbolic_tangent(from_speed / circular) -
        inverse_hyperbolic_tangent(to_speed / circular));
  }

  /// J/m^2 at the stagnation point between the same speeds: equation (4.9).
  /// `coefficient` in kg^(1/2)/m, `nose_radius` in m.
  COSMOS_HOST_DEVICE Field heat_load(
    const Field from_speed,
    const Field to_speed,
    const Field coefficient,
    const Field nose_radius) const
  {
    const Field two {static_cast<Field>(2)};
    const Field circular {circular_speed()};
    return coefficient * vertical_lift / drag *
      std::sqrt(two / (vertical_lift * nose_radius * gravity)) *
      circular * circular * circular *
      (heat_integral(from_speed / circular) -
        heat_integral(to_speed / circular));
  }

  /// rad, negative: the slope of the glide in air whose density falls by e in
  /// every `scale_height`, m: equation (4.10). The closed forms hold while it
  /// is small.
  COSMOS_HOST_DEVICE Field flight_path_angle(
    const Field speed,
    const Field scale_height) const
  {
    return -static_cast<Field>(2) * scale_height * gravity * drag /
      (vertical_lift * speed * speed);
  }

  private:

    COSMOS_HOST_DEVICE static Field inverse_hyperbolic_tangent(const Field y)
    {
      const Field one {static_cast<Field>(1)};
      return std::log((one + y) / (one - y)) / static_cast<Field>(2);
    }

    /// The integral of y^2 / sqrt(1 - y^2) from zero.
    COSMOS_HOST_DEVICE static Field heat_integral(const Field y)
    {
      return (std::asin(y) - y * std::sqrt(static_cast<Field>(1) - y * y)) /
        static_cast<Field>(2);
    }
};

/// m/s, of a body without lift that enters at `entry_speed` in m/s and
/// `entry_angle` in rad below the horizontal, where the density is `density` in
/// kg/m^3: equation (4.11). `drag` per dynamic pressure and mass in m^2/kg,
/// `scale_height` in m. Gravity is neglected.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field ballistic_entry_speed(
  const Field entry_speed,
  const Field entry_angle,
  const Field density,
  const Field scale_height,
  const Field drag)
{
  return entry_speed * std::exp(-density * scale_height * drag /
    (static_cast<Field>(2) * std::sin(entry_angle)));
}

} // namespace Descent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_DESCENT_ENTRY_CORRIDOR_H
