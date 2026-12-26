//------------------------------------------------------------------------------
/// \file Impeller.h
/// \brief Euler's turbomachine equation for a centrifugal impeller, with slip.
///
/// Derivation: documents/derivations/Turbopumps.md, section 4. Slip: Wiesner's
/// correlation as NASA TN D-7487 Eq. B51 and TP-2199 Eq. B71 print it. Rotor
/// efficiency: NASA TM-106745 Eqs. 24 and 25 (pp. 7, 8).
/// Rust twin: cosmos_propulsion::liquid_engine::turbopump::impeller.
///
/// Blade angles are measured from the tangential direction, so a radial blade
/// stands at pi/2. The NASA reports measure from the meridional direction.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_IMPELLER_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_IMPELLER_H

#include "Propulsion/LiquidRocketEngine/Turbopump/Requirements.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Similarity.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Turbopump
{

/// Z^0.7 and 8.16 of Wiesner's correlation.
inline constexpr double wiesner_blade_count_exponent {0.7};
inline constexpr double wiesner_limiting_radius_constant {8.16};

/// 0.41989 + 2.1524 x - 3.1434 x^2 + 1.5673 x^3, TM-106745 Eq. 24.
inline constexpr double centrifugal_rotor_efficiency[] {
  0.41989, 2.1524, -3.1434, 1.5673};

/// 1.020 - 0.120 x, TM-106745 Eq. 25.
inline constexpr double mixed_flow_rotor_efficiency[] {1.020, -0.120};

/// The specific speed at which Eq. 25 takes over from Eq. 24.
inline constexpr double mixed_flow_specific_speed {0.8};

/// The specific speeds that TM-106745 Fig. 4 spans.
inline constexpr double minimum_correlated_specific_speed {0.1};
inline constexpr double maximum_correlated_specific_speed {3.5};

/// sigma of c_u2 = sigma u_2 - c_m2 cot(beta_2), Wiesner's correlation.
/// diameter_ratio is the mean inlet diameter of the blades over the exit
/// diameter. Throws std::invalid_argument unless there is a blade, the exit
/// angle is in (0, pi/2], the ratio is in [0, 1), and the result is positive.
template <std::floating_point Field>
Field slip_factor(
  const std::size_t blade_count,
  const Field exit_blade_angle,
  const Field diameter_ratio)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  require(blade_count >= 1, "an impeller needs a blade");
  require(
    exit_blade_angle > zero &&
      exit_blade_angle <= std::numbers::pi_v<Field> / static_cast<Field>(2),
    "the exit blade angle must lie in (0, pi/2]");
  require(
    diameter_ratio >= zero && diameter_ratio < one,
    "the ratio of inlet to exit diameter must lie in [0, 1)");

  const Field blades {static_cast<Field>(blade_count)};
  const Field sine {std::sin(exit_blade_angle)};
  const Field long_blades {one - std::sqrt(sine) / std::pow(
    blades,
    static_cast<Field>(wiesner_blade_count_exponent))};
  const Field limiting_ratio {std::exp(
    -static_cast<Field>(wiesner_limiting_radius_constant) * sine / blades)};
  Field slip {long_blades};
  if (diameter_ratio > limiting_ratio)
  {
    const Field excess {
      (diameter_ratio - limiting_ratio) / (one - limiting_ratio)};
    slip = long_blades * (one - excess * excess * excess);
  }
  require(slip > zero, "these blades are too few or too short to do work");
  return slip;
}

/// The hydraulic efficiency, total to total, of a rotor alone at its best
/// point. It is not the efficiency of a pump: on eight rocket pumps it lies
/// 0.09 to 0.21 above that (section 4). Throws std::invalid_argument outside
/// [0.1, 3.5].
template <std::floating_point Field>
Field rotor_hydraulic_efficiency(const Field specific_speed)
{
  require(
    specific_speed >= static_cast<Field>(minimum_correlated_specific_speed) &&
      specific_speed <= static_cast<Field>(maximum_correlated_specific_speed),
    "the rotor efficiency is correlated for specific speeds of 0.1 to 3.5");
  if (specific_speed < static_cast<Field>(mixed_flow_specific_speed))
  {
    const auto& k = centrifugal_rotor_efficiency;
    return static_cast<Field>(k[0]) + specific_speed *
      (static_cast<Field>(k[1]) + specific_speed *
        (static_cast<Field>(k[2]) + specific_speed *
          static_cast<Field>(k[3])));
  }
  return static_cast<Field>(mixed_flow_rotor_efficiency[0]) +
    static_cast<Field>(mixed_flow_rotor_efficiency[1]) * specific_speed;
}

/// The flow at the exit of an impeller and what it costs.
template <std::floating_point Field = double>
struct ImpellerFlow
{
  Field tip_speed; ///< m/s, u_2
  Field meridional_velocity; ///< m/s, c_m2
  Field tangential_velocity; ///< m/s, c_u2, in the fixed frame
  Field euler_head; ///< m, the shaft work per weight of liquid
  Field torque; ///< N m
};

template <std::floating_point Field = double>
class Impeller
{
  public:

    /// Radius in m; exit_flow_area in m^2, less the blockage by the blades;
    /// angle in rad from the tangential direction. Throws std::invalid_argument
    /// unless radius and area are positive, the angle is in (0, pi/2] and the
    /// slip factor is in (0, 1].
    Impeller(
      const Field exit_radius,
      const Field exit_flow_area,
      const Field exit_blade_angle,
      const Field slip_factor
      ):
      exit_radius_{exit_radius},
      exit_flow_area_{exit_flow_area},
      exit_blade_angle_{exit_blade_angle},
      slip_factor_{slip_factor}
    {
      require(
        is_positive_and_finite(exit_radius),
        "the exit radius must be positive and finite");
      require(
        is_positive_and_finite(exit_flow_area),
        "the exit flow area must be positive and finite");
      require(
        exit_blade_angle > static_cast<Field>(0) && exit_blade_angle <=
          std::numbers::pi_v<Field> / static_cast<Field>(2),
        "the exit blade angle must lie in (0, pi/2]");
      require(
        is_positive_fraction(slip_factor),
        "the slip factor must lie in (0, 1]");
    }

    Field exit_radius() const
    {
      return exit_radius_;
    }

    Field exit_flow_area() const
    {
      return exit_flow_area_;
    }

    Field exit_blade_angle() const
    {
      return exit_blade_angle_;
    }

    Field slip_factor() const
    {
      return slip_factor_;
    }

    /// inlet_swirl is r_1 c_u1 in m^2/s, zero for an axial inlet. The torque is
    /// the flux of angular momentum, rho Q (r_2 c_u2 - r_1 c_u1), and
    /// g_0 H_E = u_2 c_u2 - omega r_1 c_u1.
    ImpellerFlow<Field> flow(
      const Field speed,
      const Field volumetric_flow,
      const Field inlet_swirl,
      const Field density) const
    {
      const Field tip_speed {speed * exit_radius_};
      const Field meridional_velocity {volumetric_flow / exit_flow_area_};
      const Field cotangent {
        std::cos(exit_blade_angle_) / std::sin(exit_blade_angle_)};
      const Field tangential_velocity {
        slip_factor_ * tip_speed - meridional_velocity * cotangent};
      const Field gain_of_swirl {
        exit_radius_ * tangential_velocity - inlet_swirl};
      return ImpellerFlow<Field>{
        tip_speed,
        meridional_velocity,
        tangential_velocity,
        speed * gain_of_swirl / static_cast<Field>(standard_gravity),
        density * volumetric_flow * gain_of_swirl};
    }

  private:

    Field exit_radius_;
    Field exit_flow_area_;
    Field exit_blade_angle_;
    Field slip_factor_;
};

} // namespace Turbopump
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_IMPELLER_H
