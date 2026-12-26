//------------------------------------------------------------------------------
/// \file Outline.h
/// \brief The outside of the ship's nose: a tangent ogive.
///
/// Derivation: documents/derivations/StarshipConfiguration.md, section 2.
/// Rust twin: cosmos_flight::starship::outline.
//------------------------------------------------------------------------------
#ifndef FLIGHT_STARSHIP_OUTLINE_H
#define FLIGHT_STARSHIP_OUTLINE_H

#include "Flight/Starship/StarshipError.h"

#include <cmath>
#include <concepts>
#include <numbers>

namespace Flight
{
namespace Starship
{

/// An arc of a circle turned about the axis, tangent to the cylinder at the
/// base and pointed at the tip.
template <std::floating_point Field = double>
class TangentOgive
{
  public:

    /// From the radius of the cylinder and the length of the nose, m. The nose
    /// may not be shorter than the radius: equation (2.1) would then not
    /// describe a pointed nose.
    /// \throws StarshipException.
    TangentOgive(const Field base_radius, const Field length):
      base_radius_{base_radius},
      length_{length},
      arc_radius_{(base_radius * base_radius + length * length) /
        (static_cast<Field>(2) * base_radius)}
    {
      if (!(base_radius > static_cast<Field>(0)) ||
        !(length >= base_radius) || !std::isfinite(length))
      {
        throw StarshipException {StarshipError::InvalidOutline};
      }
    }

    /// m.
    Field length() const { return length_; }

    /// Of the generating circle, m, equation (2.1).
    Field arc_radius() const { return arc_radius_; }

    /// At a distance ahead of the base, m, equation (2.2): that of the base
    /// behind it and zero beyond the tip. Written as a quotient, it is positive
    /// and accurate up to the tip.
    Field radius(const Field distance) const
    {
      if (distance <= static_cast<Field>(0))
      {
        return base_radius_;
      }
      if (distance >= length_)
      {
        return static_cast<Field>(0);
      }
      const Field height {std::sqrt(
        (arc_radius_ - distance) * (arc_radius_ + distance))};
      return (length_ - distance) * (length_ + distance) /
        (height + (arc_radius_ - base_radius_));
    }

    /// Of the side, m^2, equation (2.3).
    Field lateral_area() const
    {
      return static_cast<Field>(2) * std::numbers::pi_v<Field> * arc_radius_ *
        (length_ -
          (arc_radius_ - base_radius_) * std::asin(length_ / arc_radius_));
    }

    /// How far ahead of the base a sphere of `radius` m touches the wall all
    /// around, m, equation (2.4). It is the place farthest forward for it.
    ///
    /// The squares are factored: a fused multiply-add would otherwise leave a
    /// negative number under the root for a sphere as wide as the cylinder.
    /// \throws StarshipException.
    Field distance_of_inscribed_sphere(const Field radius) const
    {
      if (!(radius > static_cast<Field>(0)) || !(radius <= base_radius_))
      {
        throw StarshipException {StarshipError::InvalidOutline};
      }
      const Field reach {arc_radius_ - radius};
      return std::sqrt((base_radius_ - radius) *
        (reach + (arc_radius_ - base_radius_)));
    }

  private:

    Field base_radius_;
    Field length_;
    Field arc_radius_;
};

} // namespace Starship
} // namespace Flight

#endif // FLIGHT_STARSHIP_OUTLINE_H
