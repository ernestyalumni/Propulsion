//------------------------------------------------------------------------------
/// \file ChamberGeometry.h
/// \brief Throat area, stay time, and the cylinder and cone that hold a
///   characteristic length.
///
/// Derivation: documents/derivations/ThrustChamberAndInjector.md, sections 2
/// and 3. Throat: Sutton 9e Eq. 3-31 (p. 62). Volume: Sutton Eq. 8-8 (p. 285)
/// with the factor 1/3 of the cone that the book leaves out. L* and stay time:
/// Sutton Eqs. 8-9 and 8-10 (pp. 286-287).
/// Rust twin:
/// cosmos_propulsion::liquid_engine::thrust_chamber::chamber_geometry.
///
/// Sharp corners. The volume runs from the injector face to the throat.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_CHAMBER_GEOMETRY_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_CHAMBER_GEOMETRY_H

#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"
#include "Propulsion/SolidRocketMotor/CombustionProducts.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <numbers>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace ThrustChamber
{

/// A_t = F / (C_F p_c) in m^2, with C_F at the ambient pressure of the thrust.
template <std::floating_point Field>
Field throat_area_for_thrust(
  const Field thrust,
  const Field thrust_coefficient,
  const Field chamber_pressure)
{
  require_positive(thrust, "the thrust");
  require_positive(thrust_coefficient, "the thrust coefficient");
  require_positive(chamber_pressure, "the chamber pressure");
  return thrust / (thrust_coefficient * chamber_pressure);
}

/// t_s = L* / (Gamma^2 c*) in s: the burnt gas in the chamber over the flow
/// through it.
template <std::floating_point Field>
Field stay_time(
  const Field characteristic_length,
  const Field characteristic_velocity,
  const Field heat_capacity_ratio)
{
  const Field gamma_function {
    SolidRocketMotor::flow_function(heat_capacity_ratio)};
  return characteristic_length /
    (gamma_function * gamma_function * characteristic_velocity);
}

/// A cylinder and a straight cone that ends at the throat.
template <std::floating_point Field = double>
class ChamberGeometry
{
  public:

    /// Throat area in m^2, chamber area over throat area, half-angle of the
    /// cone in rad and length of the cylinder in m. Throws
    /// std::invalid_argument unless they are positive, at least 1, in (0, pi/2)
    /// and not negative.
    ChamberGeometry(
      const Field throat_area,
      const Field contraction_ratio,
      const Field convergent_half_angle,
      const Field cylinder_length
      ):
      throat_area_{require_positive(throat_area, "the throat area")},
      contraction_ratio_{contraction_ratio},
      convergent_half_angle_{convergent_half_angle},
      cylinder_length_{cylinder_length}
    {
      require(
        contraction_ratio >= static_cast<Field>(1) &&
          std::isfinite(contraction_ratio),
        "the contraction ratio must be finite and at least 1");
      require(
        convergent_half_angle > static_cast<Field>(0) &&
          convergent_half_angle <
            std::numbers::pi_v<Field> / static_cast<Field>(2),
        "the half-angle of the convergent cone must lie in (0, pi/2) rad");
      require(
        cylinder_length >= static_cast<Field>(0) &&
          std::isfinite(cylinder_length),
        "the length of the cylinder must be finite and not negative");
    }

    /// The chamber whose volume is `characteristic_length` in m times the
    /// throat area. Throws std::invalid_argument also when the cone alone is
    /// bigger than that.
    static ChamberGeometry from_characteristic_length(
      const Field throat_area,
      const Field contraction_ratio,
      const Field convergent_half_angle,
      const Field characteristic_length)
    {
      require_positive(characteristic_length, "the characteristic length");
      const ChamberGeometry cone {
        throat_area,
        contraction_ratio,
        convergent_half_angle,
        static_cast<Field>(0)};
      const Field cylinder_volume {
        characteristic_length * throat_area - cone.convergent_volume()};
      require(
        cylinder_volume >= static_cast<Field>(0),
        "the characteristic length is too short: the cone alone is bigger");
      return ChamberGeometry{
        throat_area,
        contraction_ratio,
        convergent_half_angle,
        cylinder_volume / cone.chamber_area()};
    }

    Field throat_area() const
    {
      return throat_area_;
    }

    Field contraction_ratio() const
    {
      return contraction_ratio_;
    }

    Field convergent_half_angle() const
    {
      return convergent_half_angle_;
    }

    Field cylinder_length() const
    {
      return cylinder_length_;
    }

    Field throat_radius() const
    {
      return std::sqrt(throat_area_ / std::numbers::pi_v<Field>);
    }

    Field chamber_radius() const
    {
      return throat_radius() * std::sqrt(contraction_ratio_);
    }

    Field chamber_area() const
    {
      return throat_area_ * contraction_ratio_;
    }

    /// Length of the cone in m.
    Field convergent_length() const
    {
      return (chamber_radius() - throat_radius()) /
        std::tan(convergent_half_angle_);
    }

    Field cylinder_volume() const
    {
      return chamber_area() * cylinder_length_;
    }

    /// Volume of the cone in m^3, from the shoulder to the throat.
    Field convergent_volume() const
    {
      return convergent_length() *
        (chamber_area() + std::sqrt(chamber_area() * throat_area_) +
          throat_area_) /
        static_cast<Field>(3);
    }

    Field volume() const
    {
      return cylinder_volume() + convergent_volume();
    }

    /// L* = V_c / A_t in m.
    Field characteristic_length() const
    {
      return volume() / throat_area_;
    }

    /// From the injector face to the throat, in m.
    Field length() const
    {
      return cylinder_length_ + convergent_length();
    }

    /// Wall in m^2 that hot gas wets up to the throat. The injector face adds
    /// `chamber_area()`.
    Field wall_area() const
    {
      const Field pi {std::numbers::pi_v<Field>};
      const Field chamber {chamber_radius()};
      const Field throat {throat_radius()};
      return static_cast<Field>(2) * pi * chamber * cylinder_length_ +
        pi * (chamber - throat) * (chamber + throat) /
          std::sin(convergent_half_angle_);
    }

    /// Radius of the wall in m at a distance from the injector face in
    /// [0, length()]. Outside, the radius of the nearer end.
    Field radius_at(const Field distance_from_face) const
    {
      if (distance_from_face <= cylinder_length_)
      {
        return chamber_radius();
      }
      const Field radius {chamber_radius() -
        (distance_from_face - cylinder_length_) *
          std::tan(convergent_half_angle_)};
      return std::max(radius, throat_radius());
    }

  private:

    Field throat_area_;
    Field contraction_ratio_;
    Field convergent_half_angle_;
    Field cylinder_length_;
};

} // namespace ThrustChamber
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_CHAMBER_GEOMETRY_H
