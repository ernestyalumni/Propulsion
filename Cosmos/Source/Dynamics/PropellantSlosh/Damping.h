//------------------------------------------------------------------------------
/// \file Damping.h
/// \brief Damping of lateral slosh by the viscous boundary layer and by ring
///   baffles, as ratios to critical damping.
///
/// Each correlation says whether it is used inside the range of the tests
/// behind it. A tank of 9 m diameter in flight is outside for the viscous part:
/// the tests stop at a viscous group five times larger.
///
/// Derivation: documents/derivations/PropellantSlosh.md, section 12.
///
/// Rust twin: cosmos_dynamics::propellant_slosh::damping.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_PROPELLANT_SLOSH_DAMPING_H
#define DYNAMICS_PROPELLANT_SLOSH_DAMPING_H

#include "Dynamics/PropellantSlosh/Cylinder.h"
#include "Dynamics/PropellantSlosh/Tank.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <stdexcept>

namespace Dynamics
{
namespace PropellantSlosh
{

/// Smallest viscous group in the data behind eq. (53): water in a tank of
/// radius 1.525 m. NASA SP-106, Fig. 4.6 (p. 111), last data point.
inline constexpr double tested_viscous_group_minimum {4.0e-4};

/// Largest viscous group in the same data: oil in a tank of radius 0.152 m.
inline constexpr double tested_viscous_group_maximum {2.1e-2};

/// Period parameters between which C_D = 15 K^(-1/2) was measured. NASA SP-106,
/// p. 122.
inline constexpr double tested_period_parameter_minimum {2.0};
inline constexpr double tested_period_parameter_maximum {20.0};

/// Largest share of the cross-section covered by a ring in the tests. NASA
/// SP-106, p. 124.
inline constexpr double tested_ring_area_fraction {0.25};

/// A damping ratio and how well it is supported.
template <std::floating_point Field = double>
struct DampingEstimate
{
  /// Fraction of critical damping.
  Field damping_ratio;
  /// False if the value is an extrapolation, or theory without a test.
  bool within_tested_range;
};

/// The fourth root as two square roots, which every target rounds correctly.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field fourth_root(const Field x)
{
  return std::sqrt(std::sqrt(x));
}

/// beta = nu^(1/2) R^(-3/4) a^(-1/4), dimensionless, eq. (51): the thickness of
/// the viscous layer over the radius, up to a factor. Kinematic viscosity in
/// m^2/s, radius in m, acceleration in m/s^2.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field viscous_group(
  const Field kinematic_viscosity,
  const Field radius,
  const Field axial_acceleration)
{
  return std::sqrt(kinematic_viscosity)
    / (std::sqrt(radius) * fourth_root(radius)
      * fourth_root(axial_acceleration));
}

/// Damping ratio over the viscous group for the first mode, measured by
/// Mikishev and Dorozhkin; eq. (53), NASA SP-106 Eq. (4.8a) (p. 109).
///
/// Below a depth of about a quarter radius this falls under
/// laminar_damping_factor(), which it cannot do, so it is on the low side
/// there.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field measured_fundamental_damping_factor(
  const Field depth_over_radius)
{
  const Field one {static_cast<Field>(1)};
  const Field argument {static_cast<Field>(1.84) * depth_over_radius};
  const Field logarithmic_decrement {
    static_cast<Field>(4.98)
      * (one
        + static_cast<Field>(0.318) / std::sinh(argument)
          * (one + (one - depth_over_radius) / std::cosh(argument)))};
  return logarithmic_decrement
    / (static_cast<Field>(2) * std::numbers::pi_v<Field>);
}

/// Damping ratio over the viscous group from the dissipation in a laminar
/// boundary layer under the potential flow, eq. (52), for any root of J1'. For
/// the first mode in deep liquid this is 0.5575; tests give 0.793.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field laminar_damping_factor(
  const Field root,
  const Field depth_over_radius)
{
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field root_squared {root * root};
  const Field argument {root * depth_over_radius};
  const Field frequency {std::sqrt(root * std::tanh(argument))};
  const Field wall {(root_squared + one) / (two * (root_squared - one))};
  const Field depth_term {
    root * (one - depth_over_radius) / std::sinh(two * argument)};
  return (wall + depth_term) / std::sqrt(two * frequency);
}

/// A flat rigid ring on the barrel wall, normal to the axis. Build one with
/// make_ring_baffle(), which validates.
template <std::floating_point Field = double>
struct RingBaffle
{
  /// Height above the lowest point of the tank, m.
  Field station;
  /// Radial width, m.
  Field width;
};

/// A ring on the barrel of `tank`, station and width in metres. Host only.
template <std::floating_point Field>
RingBaffle<Field> make_ring_baffle(
  const TankGeometry<Field>& tank,
  const Field station,
  const Field width)
{
  if (!(width > static_cast<Field>(0)) || !(width < tank.radius))
  {
    throw std::invalid_argument("ring width must be between 0 and the radius");
  }
  if (!(station >= tank.barrel_base_station())
    || !(station <= tank.barrel_top_station()))
  {
    throw std::invalid_argument("ring is not on the barrel");
  }
  return RingBaffle<Field> {station, width};
}

/// Amplitude of the vertical flow at the wall, `submergence` below the surface,
/// over the wave height, for the first mode. Eq. (54), in the form that neither
/// overflows nor cancels.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field vertical_flow_decay(
  const Field radius,
  const Field depth,
  const Field submergence)
{
  const Field one {static_cast<Field>(1)};
  const Field wave_number {lateral_mode_root<Field>(0) / radius};
  const Field ring {std::tanh(wave_number * (depth - submergence))};
  const Field surface {std::tanh(wave_number * depth)};
  return std::exp(-wave_number * submergence) * ring * (one + surface)
    / (surface * (one + ring));
}

/// Damping of the first mode by one ring in an upright cylinder, eq. (56):
/// Miles' theory in liquid of finite depth. It reduces to NASA SP-106 Eq.
/// (4.16) in deep liquid. All lengths in metres.
///
/// The damping grows with the square root of `wave_height`, the amplitude at
/// the wall. Its sign does not matter: the wave is as high on one side of the
/// tank as it is low on the other. A ring closer to the surface or to the
/// bottom than its own width or the wave height gets no credit: the damping
/// ratio is zero there, and also for a wave height that is not a number.
/// Measurements scatter by 30 % about the formula, and newer tests with rigid
/// rings lie below it (note, D6).
template <std::floating_point Field>
COSMOS_HOST_DEVICE DampingEstimate<Field> ring_damping(
  const Field radius,
  const Field depth,
  const Field submergence,
  const Field width,
  const Field wave_height)
{
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field amplitude {std::abs(wave_height)};
  const Field height_above_bottom {depth - submergence};
  if (!(submergence >= width) || !(height_above_bottom >= width)
    || !(submergence >= amplitude) || !(height_above_bottom >= amplitude))
  {
    return DampingEstimate<Field> {static_cast<Field>(0), false};
  }
  const Field root {lateral_mode_root<Field>(0)};
  const Field root_squared {root * root};
  const Field relative_width {width / radius};
  const Field area_fraction {relative_width * (two - relative_width)};
  const Field relative_wave_height {amplitude / radius};
  const Field decay {vertical_flow_decay(radius, depth, submergence)};
  const Field period_parameter {
    two * std::numbers::pi_v<Field> * relative_wave_height * decay
      / area_fraction};

  // Mean of |cos^3| over a period; once for time, once for the circumference.
  const Field mean_cube {
    static_cast<Field>(4)
      / (static_cast<Field>(3) * std::numbers::pi_v<Field>)};
  const Field mode_factor {
    two * root_squared * root / (root_squared - one)
      * std::tanh(root * depth / radius)};
  const Field damping_ratio {
    static_cast<Field>(15) * mean_cube * mean_cube
      / std::sqrt(static_cast<Field>(8) * std::numbers::pi_v<Field>)
      * mode_factor
      * (area_fraction * std::sqrt(area_fraction))
      * std::sqrt(relative_wave_height)
      * (decay * decay * std::sqrt(decay))};
  const bool within_tested_range {
    period_parameter >= static_cast<Field>(tested_period_parameter_minimum)
    && period_parameter <= static_cast<Field>(tested_period_parameter_maximum)
    && area_fraction <= static_cast<Field>(tested_ring_area_fraction)};
  return DampingEstimate<Field> {damping_ratio, within_tested_range};
}

} // namespace PropellantSlosh
} // namespace Dynamics

#endif // DYNAMICS_PROPELLANT_SLOSH_DAMPING_H
