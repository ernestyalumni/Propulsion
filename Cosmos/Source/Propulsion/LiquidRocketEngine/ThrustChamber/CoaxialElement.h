//------------------------------------------------------------------------------
/// \file CoaxialElement.h
/// \brief An injector element with one propellant in a post and the other in
///   the annulus around it.
///
/// Derivation: documents/derivations/ThrustChamberAndInjector.md, section 7.1.
/// Rust twin:
/// cosmos_propulsion::liquid_engine::thrust_chamber::coaxial_element.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_COAXIAL_ELEMENT_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_COAXIAL_ELEMENT_H

#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"

#include <cmath>
#include <concepts>
#include <numbers>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace ThrustChamber
{

template <std::floating_point Field = double>
class CoaxialElement
{
  public:

    /// Lengths in m. The gap is stored and not the radius of the sleeve,
    /// because a thin gap would lose its digits as a difference of radii.
    /// Throws std::invalid_argument unless 0 < inner < outer and the gap is
    /// positive.
    CoaxialElement(
      const Field post_inner_radius,
      const Field post_outer_radius,
      const Field annulus_gap
      ):
      post_inner_radius_{
        require_positive(post_inner_radius, "the inner radius of the post")},
      post_outer_radius_{
        require_positive(post_outer_radius, "the outer radius of the post")},
      annulus_gap_{require_positive(annulus_gap, "the gap of the annulus")}
    {
      require(
        post_inner_radius < post_outer_radius,
        "the post needs a wall: its inner radius must be the smaller one");
    }

    /// From the two flow areas in m^2 and the wall of the post in m.
    static CoaxialElement from_areas(
      const Field post_area,
      const Field post_wall_thickness,
      const Field annulus_area)
    {
      require_positive(post_area, "the area of the post");
      require_positive(post_wall_thickness, "the wall of the post");
      require_positive(annulus_area, "the area of the annulus");
      const Field pi {std::numbers::pi_v<Field>};
      const Field inner {std::sqrt(post_area / pi)};
      const Field outer {inner + post_wall_thickness};
      const Field square {annulus_area / pi};
      return CoaxialElement{
        inner,
        outer,
        square / (std::sqrt(outer * outer + square) + outer)};
    }

    Field post_inner_radius() const
    {
      return post_inner_radius_;
    }

    Field post_outer_radius() const
    {
      return post_outer_radius_;
    }

    Field annulus_gap() const
    {
      return annulus_gap_;
    }

    /// m^2
    Field post_area() const
    {
      return std::numbers::pi_v<Field> * post_inner_radius_ *
        post_inner_radius_;
    }

    /// m^2
    Field annulus_area() const
    {
      return std::numbers::pi_v<Field> * annulus_gap_ *
        (static_cast<Field>(2) * post_outer_radius_ + annulus_gap_);
    }

  private:

    Field post_inner_radius_;
    Field post_outer_radius_;
    Field annulus_gap_;
};

/// J = (rho v^2 of the annulus) / (rho v^2 of the post).
template <std::floating_point Field>
Field momentum_flux_ratio(
  const Field annulus_density,
  const Field annulus_velocity,
  const Field post_density,
  const Field post_velocity)
{
  return (annulus_density * annulus_velocity * annulus_velocity) /
    (post_density * post_velocity * post_velocity);
}

} // namespace ThrustChamber
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_COAXIAL_ELEMENT_H
