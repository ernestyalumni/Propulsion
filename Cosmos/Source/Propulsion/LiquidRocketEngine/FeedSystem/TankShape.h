//------------------------------------------------------------------------------
/// \file TankShape.h
/// \brief A barrel closed by two half ellipsoids: volume, level, free surface
///   and wall against each other.
///
/// A dome height is positive when the dome bulges out of the tank, negative
/// when it bulges into it (the far side of a common bulkhead), zero for a flat
/// plate. Levels count from the lowest point of the tank.
///
/// Derivation: documents/derivations/PropellantFeedSystem.md, section 2.
/// Rust twin: cosmos_propulsion::liquid_engine::feed_system::tank_shape.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_TANK_SHAPE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_TANK_SHAPE_H

#include "Propulsion/LiquidRocketEngine/FeedSystem/FeedSystemError.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <numbers>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace FeedSystem
{

template <std::floating_point Field = double>
class TankShape
{
  public:

    /// All in m.
    /// \throws FeedSystemError<Field>::InvalidArgument, ::DomesDoNotFit.
    TankShape(
      const Field radius,
      const Field lower_dome_height,
      const Field barrel_length,
      const Field upper_dome_height
      ):
      radius_{Details::positive("tank radius", radius)},
      lower_dome_height_{
        Details::finite("lower dome height", lower_dome_height)},
      barrel_length_{Details::not_negative("barrel length", barrel_length)},
      upper_dome_height_{
        Details::finite("upper dome height", upper_dome_height)}
    {
      const Field zero {static_cast<Field>(0)};
      const Field needed {
        std::max(zero, -lower_dome_height) +
        std::max(zero, -upper_dome_height)};
      if (barrel_length < needed)
      {
        throw typename FeedSystemError<Field>::DomesDoNotFit {
          barrel_length,
          needed};
      }
      Details::positive("tank capacity", capacity());
    }

    /// The tank whose barrel is as long as the capacity asks for.
    /// \param capacity m^3.
    /// \throws as the constructor.
    static TankShape with_capacity(
      const Field capacity,
      const Field radius,
      const Field lower_dome_height,
      const Field upper_dome_height)
    {
      Details::positive("tank capacity", capacity);
      Details::positive("tank radius", radius);
      const Field section {std::numbers::pi_v<Field> * radius * radius};
      return TankShape {
        radius,
        lower_dome_height,
        capacity / section -
          two_thirds * (lower_dome_height + upper_dome_height),
        upper_dome_height};
    }

    Field radius() const
    {
      return radius_;
    }

    Field lower_dome_height() const
    {
      return lower_dome_height_;
    }

    Field barrel_length() const
    {
      return barrel_length_;
    }

    Field upper_dome_height() const
    {
      return upper_dome_height_;
    }

    /// Of the barrel, m^2.
    Field cross_section() const
    {
      return std::numbers::pi_v<Field> * radius_ * radius_;
    }

    /// Level of the lower end of the barrel, m.
    Field barrel_base() const
    {
      return std::max(lower_dome_height_, static_cast<Field>(0));
    }

    /// Level of the upper end of the barrel, m.
    Field barrel_top() const
    {
      return barrel_base() + barrel_length_;
    }

    /// From the lowest to the highest point, m.
    Field height() const
    {
      return barrel_top() + std::max(upper_dome_height_, static_cast<Field>(0));
    }

    /// m^3.
    Field capacity() const
    {
      return cross_section() * (barrel_length_ +
        two_thirds * (lower_dome_height_ + upper_dome_height_));
    }

    /// Volume of the liquid that stands up to a level, m^3.
    Field volume_below(const Field level) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field total {height()};
      const Field z {std::clamp(level, zero, total)};
      if (z <= total - std::abs(upper_dome_height_))
      {
        return volume_above_end(z, lower_dome_height_);
      }
      return capacity() - volume_above_end(total - z, upper_dome_height_);
    }

    /// The inverse of volume_below, m.
    Field level_at_volume(const Field volume) const
    {
      const Field total {capacity()};
      const Field liquid {std::clamp(volume, static_cast<Field>(0), total)};
      if (liquid <= total - volume_beside(upper_dome_height_))
      {
        return depth_from_end(liquid, lower_dome_height_);
      }
      return height() - depth_from_end(total - liquid, upper_dome_height_);
    }

    /// The level under a volume of gas, m. It keeps its digits in a nearly full
    /// tank, where the volume of the liquid has lost them.
    Field level_under_gas(const Field gas_volume) const
    {
      const TankShape upside_down {
        radius_,
        upper_dome_height_,
        barrel_length_,
        lower_dome_height_};
      return height() - upside_down.level_at_volume(gas_volume);
    }

    /// Of the liquid at a level, m^2. Zero outside the tank.
    Field free_surface_area(const Field level) const
    {
      const Field below_top {height() - level};
      if (!(level >= static_cast<Field>(0)) ||
        !(below_top >= static_cast<Field>(0)))
      {
        return static_cast<Field>(0);
      }
      // Beside one dome the other leaves all of the section open.
      return cross_section() *
        open_fraction(level, lower_dome_height_) *
        open_fraction(below_top, upper_dome_height_);
    }

    /// Of the barrel and both domes, m^2.
    Field wall_area() const
    {
      const Field one {static_cast<Field>(1)};
      return dome_area(lower_dome_height_, one) +
        dome_area(upper_dome_height_, one) + barrel_area(barrel_length_);
    }

    /// Wall that touches the liquid at a level, m^2.
    Field wetted_wall_area(const Field level) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field total {height()};
      const Field z {std::clamp(level, zero, total)};
      const Field one {static_cast<Field>(1)};
      const Field barrel {
        barrel_area(std::clamp(z - barrel_base(), zero, barrel_length_))};
      // The lower dome is wetted from its lowest point, the upper one too.
      const Field lower {
        lower_dome_height_ > zero ?
          dome_area(lower_dome_height_, one) - dome_area(
            lower_dome_height_,
            one - std::min(z / lower_dome_height_, one)) :
          dome_area(
            lower_dome_height_,
            lower_dome_height_ < zero ?
              std::min(-z / lower_dome_height_, one) :
              (z > zero ? one : zero))};
      const Field gas {total - z};
      const Field upper {
        upper_dome_height_ > zero ?
          dome_area(
            upper_dome_height_,
            one - std::min(gas / upper_dome_height_, one)) :
          dome_area(upper_dome_height_, one) - dome_area(
            upper_dome_height_,
            upper_dome_height_ < zero ?
              std::min(-gas / upper_dome_height_, one) :
              (gas > zero ? one : zero))};
      return lower + barrel + upper;
    }

  private:

    static constexpr Field two_thirds {
      static_cast<Field>(2) / static_cast<Field>(3)};

    /// Below this |e| s^2 the length of the ellipse comes from its series. The
    /// first term left out is 21 y^6 / 13312.
    static constexpr double series_limit {1.0e-2};

    /// Volume within a distance of the end that a dome closes, not beyond the
    /// barrel, (2.1) and (2.3).
    Field volume_above_end(const Field z, const Field dome) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field three {static_cast<Field>(3)};
      const Field section {cross_section()};
      if (dome > zero)
      {
        if (z < dome)
        {
          const Field x {z / dome};
          return section * dome * x * x * (one - x / three);
        }
        return section * (z - dome / three);
      }
      if (z < -dome)
      {
        const Field x {-z / dome};
        return section * z * x * x / three;
      }
      return section * (z + two_thirds * dome);
    }

    /// Volume of the tank at the levels that a dome takes up.
    Field volume_beside(const Field dome) const
    {
      return volume_above_end(std::abs(dome), dome);
    }

    /// The inverse of volume_above_end, (2.2) and (2.3).
    Field depth_from_end(const Field volume, const Field dome) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field three {static_cast<Field>(3)};
      const Field section {cross_section()};
      if (volume >= volume_beside(dome))
      {
        return volume / section +
          (dome > zero ? dome / three : -two_thirds * dome);
      }
      if (dome > zero)
      {
        const Field two {static_cast<Field>(2)};
        const Field theta {std::asin(std::sqrt(
          volume / (two * two_thirds * section * dome)))};
        const Field sine {std::sin(theta / three)};
        return dome * (two * sine * sine +
          std::numbers::sqrt3_v<Field> * std::sin(two * theta / three));
      }
      return std::cbrt(three * dome * dome * volume / section);
    }

    /// Part of the cross section that is open at a distance from the end that a
    /// dome closes.
    static Field open_fraction(const Field distance, const Field dome)
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      if (distance >= std::abs(dome))
      {
        return one;
      }
      const Field x {distance / std::abs(dome)};
      return dome > static_cast<Field>(0) ? x * (two - x) : x * x;
    }

    Field barrel_area(const Field length) const
    {
      return static_cast<Field>(2) * std::numbers::pi_v<Field> * radius_ *
        length;
    }

    /// Area of an ellipsoidal dome from its rim to a fraction s of its height,
    /// (2.4). A flat plate counts from s = 1.
    Field dome_area(const Field dome, const Field s) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field height {std::abs(dome)};
      if (height == zero)
      {
        return s < one ? zero : cross_section();
      }
      const Field ratio {radius_ / height};
      const Field e {(ratio - one) * (ratio + one)};
      return two * std::numbers::pi_v<Field> * radius_ * height *
        ellipse_integral(e, s);
    }

    /// The integral of sqrt(1 + e u^2) from 0 to s.
    static Field ellipse_integral(const Field e, const Field s)
    {
      const Field one {static_cast<Field>(1)};
      const Field half {static_cast<Field>(1.0 / 2.0)};
      const Field y {e * s * s};
      if (std::abs(y) < static_cast<Field>(series_limit))
      {
        const Field c5 {static_cast<Field>(7.0 / 2816.0)};
        const Field c4 {static_cast<Field>(-5.0 / 1152.0)};
        const Field c3 {static_cast<Field>(1.0 / 112.0)};
        const Field c2 {static_cast<Field>(-1.0 / 40.0)};
        const Field c1 {static_cast<Field>(1.0 / 6.0)};
        return s * (one + y * (c1 + y * (c2 + y * (c3 + y * (c4 + y * c5)))));
      }
      const Field root {std::sqrt(std::abs(e))};
      const Field arc {
        y > static_cast<Field>(0) ?
          std::asinh(root * s) :
          std::asin(root * s)};
      return half * (s * std::sqrt(one + y) + arc / root);
    }

    Field radius_;
    Field lower_dome_height_;
    Field barrel_length_;
    Field upper_dome_height_;
};

} // namespace FeedSystem
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_TANK_SHAPE_H
