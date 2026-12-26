//------------------------------------------------------------------------------
/// \file AxialForce.h
/// \brief Coefficients of the axial force: pressure on slopes and faces, skin
///   friction, and the engines on an end. Note, section 5.
///
/// Derivation: documents/derivations/StripAerodynamics.md. Equation numbers are
/// the note's. Rust twin: cosmos_aerodynamics::axial_force.
//------------------------------------------------------------------------------
#ifndef AERODYNAMICS_AXIAL_FORCE_H
#define AERODYNAMICS_AXIAL_FORCE_H

#include "Aerodynamics/Blending.h"
#include "Aerodynamics/CompressibleFlow.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <stdexcept>
#include <type_traits>

namespace Aerodynamics
{

/// Reference temperature of a turbulent boundary layer, eq. (19): the weights
/// of the Mach number squared and of the wall temperature. Sommer & Short,
/// NACA TN 3391, eq. (2), p. 17.
inline constexpr double reference_temperature_mach_weight {0.035};
inline constexpr double reference_temperature_wall_weight {0.45};
/// Sutherland's temperature of air, K: 216 degrees Rankine in TN 3391, p. 28.
/// Used for every gas; for carbon dioxide it changes the friction by 3 %.
inline constexpr double friction_sutherland_temperature {120.0};
/// Prandtl's and Schlichting's mean friction of a turbulent boundary layer,
/// 0.46 / (log10 Re)^2.6: TN 3391, eq. (C5), p. 29.
inline constexpr double turbulent_friction_factor {0.46};
inline constexpr double turbulent_friction_exponent {2.6};
/// Mean friction of Blasius' laminar boundary layer times the root of the
/// Reynolds number: four times the wall slope 0.332057 of f''' + f f''/2 = 0.
inline constexpr double laminar_friction_factor {1.328229};
/// The turbulent law has a pole at Re = 1 and is not used up to this value,
/// where the laminar friction is the larger one anyway.
inline constexpr double turbulent_law_start {1.0e3};

/// Pressure on a blunt face over the stagnation pressure: 0.75 below Mach 0.9,
/// from Polhamus, NACA RM L57F25; 0.90 from Mach 1.5, from the cylinder of
/// NASA TM X-1658, Fig. 3. Eq. (21).
inline constexpr double subsonic_face_share {0.75};
inline constexpr double supersonic_face_share {0.90};
inline constexpr double face_share_start_mach {0.9};
inline constexpr double face_share_end_mach {1.5};
/// The load on a blunt face stays constant until the cosine of the angle of
/// attack falls below the reciprocal of this number. Same cylinder.
inline constexpr double face_incidence_factor {1.15};

/// Below this axial Mach number the formula for a cone is evaluated at this
/// one, eq. (18). The ogives of NASA TM X-3128 have nearly the same pressure
/// drag at Mach 1.2 as at 1.5 and 2, while the formula would go on rising.
inline constexpr double cone_pressure_start_mach {1.5};

/// What the engines on one end do to the air there.
template <std::floating_point Field = double>
struct EngineExhaust
{
  /// Thrust of the engines on that end, N, with the ambient pressure on their
  /// exits counted.
  Field thrust;
  /// Area of their nozzle exits, m^2.
  Field exit_area;

  COSMOS_HOST_DEVICE static EngineExhaust none()
  {
    return EngineExhaust {static_cast<Field>(0), static_cast<Field>(0)};
  }

  /// Host only.
  /// \throws std::invalid_argument unless both are finite and not negative.
  static EngineExhaust create(const Field thrust, const Field exit_area)
  {
    const Field zero {static_cast<Field>(0)};
    if (!(thrust >= zero) || !std::isfinite(thrust))
    {
      throw std::invalid_argument("EngineExhaust: thrust negative");
    }
    if (!(exit_area >= zero) || !std::isfinite(exit_area))
    {
      throw std::invalid_argument("EngineExhaust: exit area negative");
    }
    return EngineExhaust {thrust, exit_area};
  }

  /// C_T = thrust / (q S), from the dynamic pressure in Pa and the area of the
  /// end in m^2. Zero without thrust, infinite with thrust at rest.
  COSMOS_HOST_DEVICE Field thrust_coefficient(
    const Field dynamic_pressure,
    const Field area) const
  {
    const Field zero {static_cast<Field>(0)};
    if (!(thrust > zero))
    {
      return zero;
    }
    return thrust / (dynamic_pressure * area);
  }
};

/// C_p of eq. (18) on a slope that faces the stream, from the axial Mach number
/// and the sine s = |r'| / tau of the angle between wall and axis.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field windward_slope_pressure_coefficient(
  const Field axial_mach,
  const Field sine,
  const Field heat_capacity_ratio)
{
  const Field one {static_cast<Field>(1)};
  const Field rise {smooth_step(
    axial_mach,
    static_cast<Field>(wave_drag_start_mach),
    static_cast<Field>(wave_drag_end_mach))};
  if (!(rise > static_cast<Field>(0)))
  {
    return static_cast<Field>(0);
  }
  const Field mach {
    maximum(axial_mach, static_cast<Field>(cone_pressure_start_mach))};
  const Field beta_sine {std::sqrt(mach * mach - one) * sine};
  const Field cone {
    static_cast<Field>(4) * sine * sine *
      (static_cast<Field>(2.5) + static_cast<Field>(8) * beta_sine) /
      (one + static_cast<Field>(16) * beta_sine)};
  return rise * minimum(
    cone,
    stagnation_pressure_coefficient(axial_mach, heat_capacity_ratio));
}

/// C_F of eq. (19), the mean over the length of the body, from the axial Mach
/// and Reynolds numbers, the wall temperature over that of the air, and the
/// temperature of the air in K.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field skin_friction_coefficient(
  const Field axial_mach,
  const Field axial_reynolds,
  const Field wall_temperature_ratio,
  const Field temperature)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  if (!(axial_reynolds > zero))
  {
    return zero;
  }
  // T* / T, mu* / mu and R* at the reference temperature.
  const Field reference {
    one + static_cast<Field>(reference_temperature_mach_weight) *
      axial_mach * axial_mach +
      static_cast<Field>(reference_temperature_wall_weight) *
      (wall_temperature_ratio - one)};
  const Field sutherland {
    static_cast<Field>(friction_sutherland_temperature) / temperature};
  const Field viscosity {
    reference * std::sqrt(reference) * (one + sutherland) /
      (reference + sutherland)};
  const Field reynolds {axial_reynolds / (reference * viscosity)};
  const Field laminar {
    static_cast<Field>(laminar_friction_factor) / std::sqrt(reynolds)};
  if (reynolds <= static_cast<Field>(turbulent_law_start))
  {
    return laminar / reference;
  }
  const Field turbulent {static_cast<Field>(turbulent_friction_factor) /
    std::pow(
      std::log10(reynolds),
      static_cast<Field>(turbulent_friction_exponent))};
  return maximum(turbulent, laminar) / reference;
}

/// F / (q S_e) of eq. (21) on a flat face that meets the stream, from the Mach
/// number and cosine = |u| / V.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field leading_face_pressure_coefficient(
  const Field mach,
  const Field cosine,
  const Field heat_capacity_ratio)
{
  const Field level {
    static_cast<Field>(subsonic_face_share) +
      static_cast<Field>(supersonic_face_share - subsonic_face_share) *
      smooth_step(
        mach,
        static_cast<Field>(face_share_start_mach),
        static_cast<Field>(face_share_end_mach))};
  return level * stagnation_pressure_coefficient(mach, heat_capacity_ratio) *
    minimum(static_cast<Field>(1),
      static_cast<Field>(face_incidence_factor) * cosine);
}

static_assert(std::is_trivially_copyable_v<EngineExhaust<double>>);

} // namespace Aerodynamics

#endif // AERODYNAMICS_AXIAL_FORCE_H
