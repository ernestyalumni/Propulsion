//------------------------------------------------------------------------------
/// \file TurbineStage.h
/// \brief One stage of an axial turbine from its velocity triangles: torque and
///   efficiency as functions of the velocity ratio U/C_0, from rest to runaway.
///
/// Derivation: documents/derivations/Turbopumps.md, section 7. Reaction as a
/// share of the isentropic drop: NASA SP-8110, p. 28. Incidence: NASA TN D-7487
/// Eqs. B43 and B44, SP-8110 Fig. 17.
/// Rust twin: cosmos_propulsion::liquid_engine::turbopump::turbine_stage.
///
/// Angles are measured from the direction of blade motion. The blade exit angle
/// is measured against it. The efficiency is total to static: what the gas
/// carries away is lost.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_TURBINE_STAGE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_TURBINE_STAGE_H

#include "Propulsion/LiquidRocketEngine/Turbopump/Requirements.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/SignChange.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <numbers>
#include <optional>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Turbopump
{

/// Where the isentropic drop of a stage goes, as fractions that add to one.
template <std::floating_point Field = double>
struct StageEnergy
{
  Field work; ///< to the blades; negative beyond runaway
  Field nozzle_loss; ///< friction in the nozzles
  Field incidence_loss; ///< the velocity across the blade inlet
  Field blade_loss; ///< friction in the blades
  Field leaving_energy; ///< kinetic energy of the gas that leaves
};

template <std::floating_point Field = double>
class TurbineStage
{
  public:

    /// Angles in rad. Throws std::invalid_argument unless the nozzle angle and
    /// the blade exit angle are in (0, pi/2), the blade inlet angle in (0, pi),
    /// the reaction in [0, 1) and the velocity coefficients in (0, 1], and
    /// unless the torque falls with speed fast enough for a runaway ratio.
    TurbineStage(
      const Field nozzle_angle,
      const Field blade_inlet_angle,
      const Field blade_exit_angle,
      const Field degree_of_reaction,
      const Field nozzle_velocity_coefficient,
      const Field blade_velocity_coefficient
      ):
      nozzle_angle_{nozzle_angle},
      blade_inlet_angle_{blade_inlet_angle},
      blade_exit_angle_{blade_exit_angle},
      degree_of_reaction_{degree_of_reaction},
      nozzle_velocity_coefficient_{nozzle_velocity_coefficient},
      blade_velocity_coefficient_{blade_velocity_coefficient},
      runaway_velocity_ratio_{static_cast<Field>(0)}
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field right_angle {
        std::numbers::pi_v<Field> / static_cast<Field>(2)};
      require(
        nozzle_angle > zero && nozzle_angle < right_angle,
        "the nozzle angle must lie in (0, pi/2)");
      require(
        blade_inlet_angle > zero &&
          blade_inlet_angle < std::numbers::pi_v<Field>,
        "the blade inlet angle must lie in (0, pi)");
      require(
        blade_exit_angle > zero && blade_exit_angle < right_angle,
        "the blade exit angle must lie in (0, pi/2)");
      require(
        degree_of_reaction >= zero && degree_of_reaction < one,
        "the degree of reaction must lie in [0, 1)");
      require(
        is_positive_fraction(nozzle_velocity_coefficient),
        "the nozzle velocity coefficient must lie in (0, 1]");
      require(
        is_positive_fraction(blade_velocity_coefficient),
        "the blade velocity coefficient must lie in (0, 1]");
      // Far beyond runaway the torque coefficient falls with this slope.
      const Field final_slope {one - blade_velocity_coefficient *
        std::cos(blade_exit_angle) *
        std::max(zero, -std::cos(blade_inlet_angle))};
      require(
        final_slope > std::sqrt(std::numeric_limits<Field>::epsilon()),
        "these blades are too flat to have a runaway speed");
      const std::optional<Field> runaway {sign_change(
        [this](const Field velocity_ratio)
        {
          return torque_coefficient(velocity_ratio);
        },
        one)};
      require(runaway.has_value(), "this stage has no runaway speed");
      runaway_velocity_ratio_ = *runaway;
    }

    /// An impulse stage with symmetric blades, cut so that the gas enters
    /// without incidence at the design velocity ratio. Throws
    /// std::invalid_argument unless the gas overtakes the blades there.
    static TurbineStage impulse(
      const Field nozzle_angle,
      const Field design_velocity_ratio,
      const Field nozzle_velocity_coefficient,
      const Field blade_velocity_coefficient)
    {
      require(
        is_positive_and_finite(design_velocity_ratio),
        "the design velocity ratio must be positive and finite");
      const Field along {
        nozzle_velocity_coefficient * std::cos(nozzle_angle) -
          design_velocity_ratio};
      const Field across {nozzle_velocity_coefficient * std::sin(nozzle_angle)};
      require(
        along > static_cast<Field>(0),
        "an impulse stage needs gas that overtakes its blades");
      const Field blade_angle {std::atan2(across, along)};
      return TurbineStage{
        nozzle_angle,
        blade_angle,
        blade_angle,
        static_cast<Field>(0),
        nozzle_velocity_coefficient,
        blade_velocity_coefficient};
    }

    /// A stage of 50 percent reaction whose blades leave at the nozzle angle,
    /// without incidence at the design velocity ratio.
    static TurbineStage half_reaction(
      const Field nozzle_angle,
      const Field design_velocity_ratio,
      const Field nozzle_velocity_coefficient,
      const Field blade_velocity_coefficient)
    {
      require(
        is_positive_and_finite(design_velocity_ratio),
        "the design velocity ratio must be positive and finite");
      const Field half {static_cast<Field>(0.5)};
      const Field entering {nozzle_velocity_coefficient * std::sqrt(half)};
      return TurbineStage{
        nozzle_angle,
        std::atan2(
          entering * std::sin(nozzle_angle),
          entering * std::cos(nozzle_angle) - design_velocity_ratio),
        nozzle_angle,
        half,
        nozzle_velocity_coefficient,
        blade_velocity_coefficient};
    }

    Field nozzle_angle() const
    {
      return nozzle_angle_;
    }

    Field blade_inlet_angle() const
    {
      return blade_inlet_angle_;
    }

    Field blade_exit_angle() const
    {
      return blade_exit_angle_;
    }

    Field degree_of_reaction() const
    {
      return degree_of_reaction_;
    }

    Field nozzle_velocity_coefficient() const
    {
      return nozzle_velocity_coefficient_;
    }

    Field blade_velocity_coefficient() const
    {
      return blade_velocity_coefficient_;
    }

    /// c_u1 - c_u2 = w_u + w_2 cos(beta_2), m/s: the torque per unit mass flow
    /// and radius, for a spouting velocity and a blade speed in m/s.
    Field tangential_velocity_change(
      const Field spouting_velocity,
      const Field blade_speed) const
    {
      const Triangles at {triangles(spouting_velocity, blade_speed)};
      return at.along + at.leaving * std::cos(blade_exit_angle_);
    }

    /// lambda(nu) = tau / (mdot r_m C_0). It is finite at nu = 0, the starting
    /// torque.
    Field torque_coefficient(const Field velocity_ratio) const
    {
      return tangential_velocity_change(static_cast<Field>(1), velocity_ratio);
    }

    /// 2 nu lambda(nu): blade work over the isentropic drop.
    Field diagram_efficiency(const Field velocity_ratio) const
    {
      return static_cast<Field>(2) * velocity_ratio *
        torque_coefficient(velocity_ratio);
    }

    /// The ledger of the isentropic drop. Each entry is computed on its own;
    /// that they add to one is a theorem (section 7) and a test.
    StageEnergy<Field> energy(const Field velocity_ratio) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Triangles at {triangles(one, velocity_ratio)};
      const Field across_the_blade {
        at.along * std::sin(blade_inlet_angle_) -
          at.across * std::cos(blade_inlet_angle_)};
      const Field incidence_loss {at.entering > zero ?
        across_the_blade * across_the_blade :
        at.along * at.along + at.across * at.across};
      const Field leaving_swirl {
        velocity_ratio - at.leaving * std::cos(blade_exit_angle_)};
      const Field leaving_axially {at.leaving * std::sin(blade_exit_angle_)};
      const Field nozzle_square {
        nozzle_velocity_coefficient_ * nozzle_velocity_coefficient_};
      const Field blade_square {
        blade_velocity_coefficient_ * blade_velocity_coefficient_};
      return StageEnergy<Field>{
        diagram_efficiency(velocity_ratio),
        (one - nozzle_square) * (one - degree_of_reaction_),
        incidence_loss,
        (one - blade_square) *
          (at.entering * at.entering + degree_of_reaction_),
        leaving_swirl * leaving_swirl + leaving_axially * leaving_axially};
    }

    /// nu at which the torque is zero. A free turbine runs up to it.
    Field runaway_velocity_ratio() const
    {
      return runaway_velocity_ratio_;
    }

    /// nu at which the diagram efficiency is greatest: the root of
    /// lambda + nu lambda'.
    Field best_velocity_ratio() const
    {
      // The slope of nu lambda is positive at rest and negative at runaway, so
      // the first upper bound already brackets the root.
      return sign_change(
        [this](const Field velocity_ratio)
        {
          return torque_coefficient(velocity_ratio) +
            velocity_ratio * torque_coefficient_slope(velocity_ratio);
        },
        runaway_velocity_ratio_).value();
    }

  private:

    /// Velocities relative to the blades, in the unit of the arguments.
    struct Triangles
    {
      Field along; ///< w_u, along the motion of the blades
      Field across; ///< w_a, along the axis
      Field entering; ///< e, along the blade at its inlet, not negative
      Field leaving; ///< w_2
    };

    Triangles triangles(
      const Field spouting_velocity,
      const Field blade_speed) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field from_nozzle {nozzle_velocity_coefficient_ *
        std::sqrt(static_cast<Field>(1) - degree_of_reaction_) *
        spouting_velocity};
      const Field along {from_nozzle * std::cos(nozzle_angle_) - blade_speed};
      const Field across {from_nozzle * std::sin(nozzle_angle_)};
      const Field entering {std::max(
        zero,
        along * std::cos(blade_inlet_angle_) +
          across * std::sin(blade_inlet_angle_))};
      return Triangles{
        along,
        across,
        entering,
        blade_velocity_coefficient_ * std::sqrt(entering * entering +
          degree_of_reaction_ * spouting_velocity * spouting_velocity)};
    }

    /// d lambda / d nu = -1 - phi_b cos(beta_2) cos(beta_1) e / sqrt(e^2 + R).
    Field torque_coefficient_slope(const Field velocity_ratio) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field entering {triangles(one, velocity_ratio).entering};
      const Field share {entering > zero ?
        entering / std::sqrt(entering * entering + degree_of_reaction_) :
        zero};
      return -one - blade_velocity_coefficient_ * std::cos(blade_exit_angle_) *
        std::cos(blade_inlet_angle_) * share;
    }

    Field nozzle_angle_;
    Field blade_inlet_angle_;
    Field blade_exit_angle_;
    Field degree_of_reaction_;
    Field nozzle_velocity_coefficient_;
    Field blade_velocity_coefficient_;
    Field runaway_velocity_ratio_;
};

} // namespace Turbopump
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_TURBINE_STAGE_H
