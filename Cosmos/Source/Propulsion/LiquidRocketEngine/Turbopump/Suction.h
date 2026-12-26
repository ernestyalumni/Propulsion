//------------------------------------------------------------------------------
/// \file Suction.h
/// \brief Cavitation: the suction head there is, the head a pump needs, and the
///   shaft speed that follows.
///
/// Derivation: documents/derivations/Turbopumps.md, section 3. Net positive
/// suction head: Sutton 9e Eq. 10-15, Humble Eq. 5.60 (p. 253). Suction
/// specific speed: Sutton Eq. 10-14 without the units. Inducer: NASA SP-8052,
/// p. 12.
/// Rust twin: cosmos_propulsion::liquid_engine::turbopump::suction.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_SUCTION_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_SUCTION_H

#include "Propulsion/LiquidRocketEngine/Turbopump/Requirements.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Similarity.h"

#include <cmath>
#include <concepts>
#include <numbers>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Turbopump
{

/// NPSH = (p_01 - p_v) / (rho g_0), m. The total pressure at the pump inlet
/// holds the tank pressure, the liquid column and the line loss.
template <std::floating_point Field>
Field net_positive_suction_head(
  const Field inlet_total_pressure,
  const Field vapor_pressure,
  const Field density)
{
  return head_from_pressure_rise(
    inlet_total_pressure - vapor_pressure,
    density);
}

/// Sigma = omega sqrt(Q) / (g_0 NPSH)^(3/4), dimensionless.
template <std::floating_point Field>
Field suction_specific_speed(
  const Field speed,
  const Field volumetric_flow,
  const Field net_positive_suction_head)
{
  return specific_speed(speed, volumetric_flow, net_positive_suction_head);
}

/// The suction head, m, below which an inlet of this suction specific speed
/// begins to lose head: (omega sqrt(Q) / Sigma)^(4/3) / g_0.
template <std::floating_point Field>
Field required_net_positive_suction_head(
  const Field speed,
  const Field volumetric_flow,
  const Field suction_specific_speed)
{
  return std::pow(
    speed * std::sqrt(volumetric_flow) / suction_specific_speed,
    static_cast<Field>(4) / static_cast<Field>(3)) /
    static_cast<Field>(standard_gravity);
}

/// The greatest speed, rad/s, that this suction head allows:
/// Sigma (g_0 NPSH)^(3/4) / sqrt(Q). Zero when the liquid already boils at the
/// inlet.
template <std::floating_point Field>
Field cavitation_limited_speed(
  const Field net_positive_suction_head,
  const Field volumetric_flow,
  const Field suction_specific_speed)
{
  if (net_positive_suction_head <= static_cast<Field>(0))
  {
    return static_cast<Field>(0);
  }
  return suction_specific_speed * std::pow(
    static_cast<Field>(standard_gravity) * net_positive_suction_head,
    static_cast<Field>(0.75)) / std::sqrt(volumetric_flow);
}

/// The inlet of an inducer without swirl in the incoming flow. Head breaks down
/// when the pressure on the blade at the tip reaches the vapor pressure.
template <std::floating_point Field = double>
class Inducer
{
  public:

    /// hub_to_tip_ratio is the ratio of the inlet diameters.
    /// blade_cavitation_coefficient is K = (p_1 - p_min) / (rho w_1^2 / 2) on
    /// the blade at the tip. Throws std::invalid_argument unless the first is
    /// in [0, 1) and the second is positive.
    Inducer(
      const Field hub_to_tip_ratio,
      const Field blade_cavitation_coefficient
      ):
      hub_to_tip_ratio_{hub_to_tip_ratio},
      blade_cavitation_coefficient_{blade_cavitation_coefficient}
    {
      require(
        hub_to_tip_ratio >= static_cast<Field>(0) &&
          hub_to_tip_ratio < static_cast<Field>(1),
        "the hub-to-tip ratio must lie in [0, 1)");
      require(
        is_positive_and_finite(blade_cavitation_coefficient),
        "the blade cavitation coefficient must be positive and finite");
    }

    Field hub_to_tip_ratio() const
    {
      return hub_to_tip_ratio_;
    }

    Field blade_cavitation_coefficient() const
    {
      return blade_cavitation_coefficient_;
    }

    /// The suction specific speed at which head breaks down, at the inlet flow
    /// coefficient phi = c_m / u of the blade tip.
    Field suction_specific_speed(const Field flow_coefficient) const
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      // 2 g_0 NPSH / u^2: the inlet velocity head and the dip on the blade.
      const Field cavitation_number {blade_cavitation_coefficient_ +
        flow_coefficient * flow_coefficient *
          (one + blade_cavitation_coefficient_)};
      return std::sqrt(
        std::numbers::pi_v<Field> * open_area_fraction() * flow_coefficient) *
        std::pow(two / cavitation_number, static_cast<Field>(0.75));
    }

    /// phi* = sqrt(K / (2 (1 + K))), where the suction specific speed is
    /// greatest: Brumfield's criterion, SP-8052 Eq. 6.
    Field best_flow_coefficient() const
    {
      return std::sqrt(blade_cavitation_coefficient_ /
        (static_cast<Field>(2) *
          (static_cast<Field>(1) + blade_cavitation_coefficient_)));
    }

    /// D_1 = (8 Q / (pi phi omega (1 - nu_h^2)))^(1/3), m: continuity through
    /// the annulus between hub and tip.
    Field inlet_tip_diameter(
      const Field volumetric_flow,
      const Field speed,
      const Field flow_coefficient) const
    {
      const Field cube {static_cast<Field>(8) * volumetric_flow /
        (std::numbers::pi_v<Field> * flow_coefficient * speed *
          open_area_fraction())};
      return std::pow(cube, static_cast<Field>(1) / static_cast<Field>(3));
    }

  private:

    /// 1 - nu_h^2, the share of the tip circle that the hub leaves open.
    Field open_area_fraction() const
    {
      return static_cast<Field>(1) - hub_to_tip_ratio_ * hub_to_tip_ratio_;
    }

    Field hub_to_tip_ratio_;
    Field blade_cavitation_coefficient_;
};

} // namespace Turbopump
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_SUCTION_H
