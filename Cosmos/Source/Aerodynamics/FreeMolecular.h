//------------------------------------------------------------------------------
/// \file FreeMolecular.h
/// \brief Molecules that hit the wall without having met one another, and the
///   bridge from there to the continuum. Note, section 7.
///
/// Derivation: documents/derivations/StripAerodynamics.md. Equation numbers are
/// the note's. Rust twin: cosmos_aerodynamics::free_molecular.
//------------------------------------------------------------------------------
#ifndef AERODYNAMICS_FREE_MOLECULAR_H
#define AERODYNAMICS_FREE_MOLECULAR_H

#include "Aerodynamics/Blending.h"
#include "Aerodynamics/Environment.h"
#include "Aerodynamics/Strip.h"
#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <type_traits>

namespace Aerodynamics
{

/// Intervals of the trapezoidal rule on the half circle, eq. (26).
inline constexpr int half_circumference_intervals {24};

/// Fit of the Space Shuttle's flight data, eq. (28): exp(-factor
/// (limit - log10 Kn)^exponent). NASA TM-107698, PDF p. 9.
///
/// ESTIMATE for another shape: the Knudsen number of the source was formed with
/// a mean chord of 12.058 m; here the diameter of the body takes its place.
inline constexpr double normal_bridge_factor {0.2998};
inline constexpr double normal_bridge_limit {1.3849};
inline constexpr double normal_bridge_exponent {1.7128};
inline constexpr double axial_bridge_factor {0.2262};
inline constexpr double axial_bridge_limit {1.2042};
inline constexpr double axial_bridge_exponent {1.8410};

namespace Details
{

/// chi(S) of eq. (24): the flux of molecules to a wall that moves into the gas
/// with speed ratio S, over the flux to one at rest.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field number_flux(const Field s)
{
  return std::exp(-s * s) + std::sqrt(std::numbers::pi_v<Field>) * s *
    (static_cast<Field>(1) + std::erf(s));
}

/// P(S) of eq. (25): normal pressure over the ambient one, minus one.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field normal_pressure(const Field s, const Field wall_root)
{
  const Field half {static_cast<Field>(0.5)};
  const Field one {static_cast<Field>(1)};
  return s * std::exp(-s * s) / std::sqrt(std::numbers::pi_v<Field>) +
    (half + s * s) * (one + std::erf(s)) +
    half * wall_root * number_flux(s) - one;
}

/// exp(-factor (limit - log10 Kn)^exponent), and 1 from the limit on.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field bridge(
  const Field decades,
  const double factor,
  const double limit,
  const double exponent)
{
  const Field below {static_cast<Field>(limit) - decades};
  if (below <= static_cast<Field>(0))
  {
    return static_cast<Field>(1);
  }
  return std::exp(-static_cast<Field>(factor) *
    std::pow(below, static_cast<Field>(exponent)));
}

} // namespace Details

/// Share of the free-molecular load, for the axial force and for the lateral
/// force with the moment.
template <std::floating_point Field = double>
struct BridgingWeights
{
  Field axial;
  Field normal;
};

/// Eq. (28) with its switch, from the Knudsen number on the diameter.
template <std::floating_point Field>
COSMOS_HOST_DEVICE BridgingWeights<Field> bridging_weights(const Field knudsen)
{
  const Field zero {static_cast<Field>(0)};
  const Field rise {logarithmic_smooth_step(
    knudsen,
    static_cast<Field>(continuum_knudsen_number),
    static_cast<Field>(bridged_knudsen_number))};
  if (rise == zero)
  {
    return BridgingWeights<Field> {zero, zero};
  }
  const Field decades {std::log10(knudsen)};
  return BridgingWeights<Field> {
    rise * Details::bridge(
      decades,
      axial_bridge_factor,
      axial_bridge_limit,
      axial_bridge_exponent),
    rise * Details::bridge(
      decades,
      normal_bridge_factor,
      normal_bridge_limit,
      normal_bridge_exponent)};
}

/// The gas as a wall sees it: a Maxwellian that drifts with minus the velocity
/// of the wall. Diffuse reflection at the temperature of the wall.
template <std::floating_point Field = double>
struct MolecularStream
{
  /// S = V / sqrt(2 R T), body components.
  Vector3<Field> speed_ratio;
  /// Of the undisturbed gas, Pa.
  Field pressure;
  /// sqrt(T_w / T).
  Field wall_root;

  /// From the velocity of the wall relative to the air, m/s.
  COSMOS_HOST_DEVICE static MolecularStream create(
    const Vector3<Field>& velocity,
    const AerodynamicEnvironment<Field>& environment)
  {
    const Atmosphere::AtmosphereState<Field>& air {environment.atmosphere};
    // 1 / sqrt(2 R T) = sqrt(gamma / 2) / a.
    const Field scale {
      std::sqrt(static_cast<Field>(0.5) * air.heat_capacity_ratio) /
        air.speed_of_sound};
    return MolecularStream {
      Algebra::FixedSize::scale(velocity, scale),
      air.pressure,
      std::sqrt(environment.wall_temperature_ratio())};
  }

  /// Eq. (25), Pa: force per area on the side of a wall with this outward unit
  /// normal, less the ambient pressure.
  COSMOS_HOST_DEVICE Vector3<Field> traction(const Vector3<Field>& normal) const
  {
    using namespace Algebra::FixedSize;
    const Field s {dot(speed_ratio, normal)};
    const Vector3<Field> tangential {add_scaled(speed_ratio, -s, normal)};
    const Field shear {Details::number_flux(s) /
      std::sqrt(std::numbers::pi_v<Field>)};
    return add_scaled(
      scale(normal, -pressure * Details::normal_pressure(s, wall_root)),
      -pressure * shear,
      tangential);
  }

  /// Eq. (34), Pa: force per area on a thin plate, both sides together.
  COSMOS_HOST_DEVICE Vector3<Field> plate_traction(
    const Vector3<Field>& normal) const
  {
    using namespace Algebra::FixedSize;
    const Field two {static_cast<Field>(2)};
    const Field half {static_cast<Field>(0.5)};
    const Field pi {std::numbers::pi_v<Field>};
    const Field s {dot(speed_ratio, normal)};
    const Vector3<Field> tangential {add_scaled(speed_ratio, -s, normal)};
    const Field gauss {two * std::exp(-s * s) / std::sqrt(pi)};
    const Field error {std::erf(s)};
    const Field push {s * gauss + two * (half + s * s) * error +
      std::sqrt(pi) * wall_root * s};
    const Field drag {gauss + two * s * error};
    return add_scaled(scale(normal, -pressure * push), -pressure * drag,
      tangential);
  }

  /// Eq. (27): the load on a strip about the axis at its station.
  COSMOS_HOST_DEVICE AerodynamicLoad<Field> strip_load(
    const AerodynamicStrip<Field>& strip) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    const Field two {static_cast<Field>(2)};
    const Field pi {std::numbers::pi_v<Field>};
    const Field crossflow {std::sqrt(
      speed_ratio[1] * speed_ratio[1] + speed_ratio[2] * speed_ratio[2])};
    // At crossflow zero the lateral integral vanishes in any direction.
    const Field direction_y {
      crossflow > zero ? speed_ratio[1] / crossflow : zero};
    const Field direction_z {
      crossflow > zero ? speed_ratio[2] / crossflow : zero};
    const Field slant {std::sqrt(strip.slant_squared())};
    const Field normal_x {-strip.radius_slope / slant};

    Field axial {zero};
    Field lateral {zero};
    Field turning {zero};
    for (int i {0}; i <= half_circumference_intervals; ++i)
    {
      const Field cosine {std::cos(
        pi * static_cast<Field>(i) /
          static_cast<Field>(half_circumference_intervals))};
      const Field weight {
        i == 0 || i == half_circumference_intervals ? one : two};
      const Field normal_psi {cosine / slant};
      const Field s {speed_ratio[0] * normal_x + crossflow * normal_psi};
      const Field push {Details::normal_pressure(s, wall_root)};
      const Field shear {Details::number_flux(s) / std::sqrt(pi)};
      const Field along {-weight *
        (push * normal_x + shear * (speed_ratio[0] - s * normal_x))};
      const Field across {-weight *
        (push * normal_psi + shear * (crossflow - s * normal_psi))};
      axial = axial + along;
      lateral = lateral + across;
      turning = turning - cosine * along;
    }
    // The whole circle: weights 1, 2, ..., 2, 1 times the interval.
    const Field scale {pressure * slant * pi /
      static_cast<Field>(half_circumference_intervals)};
    const Field wall {scale * strip.radius * strip.length};
    const Field force {wall * lateral};
    const Field cubed {strip.length * strip.length * strip.length};
    const Field moment {scale * (
      turning * strip.length * strip.mean_radius_squared() +
        lateral * strip.radius_slope * cubed / static_cast<Field>(12))};
    // e_m = e_x x e_psi = (0, -direction_z, direction_y).
    return AerodynamicLoad<Field> {
      Vector3<Field> {{
        wall * axial,
        force * direction_y,
        force * direction_z}},
      Vector3<Field> {{
        zero,
        -moment * direction_z,
        moment * direction_y}}};
  }
};

static_assert(std::is_trivially_copyable_v<BridgingWeights<double>>);
static_assert(std::is_trivially_copyable_v<MolecularStream<double>>);

} // namespace Aerodynamics

#endif // AERODYNAMICS_FREE_MOLECULAR_H
