//------------------------------------------------------------------------------
/// \file Tank.h
/// \brief The tank, a barrel between two ellipsoidal domes, and where a volume
///   of liquid stands in it.
///
/// The geometry is exact. Derivation: documents/derivations/PropellantSlosh.md,
/// section 11.1.
///
/// Rust twin: cosmos_dynamics::propellant_slosh::tank.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_PROPELLANT_SLOSH_TANK_H
#define DYNAMICS_PROPELLANT_SLOSH_TANK_H

#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace Dynamics
{
namespace PropellantSlosh
{

/// The machine epsilon as a constant. std::numeric_limits has it as a function,
/// and that is a host function.
template <std::floating_point Field>
inline constexpr Field machine_epsilon {std::numeric_limits<Field>::epsilon()};

/// Where the free surface is.
enum class SurfaceLocation
{
  /// No liquid, to round-off.
  Empty,
  /// Beside an inverted lower dome, below its apex: the surface is a ring.
  Annulus,
  LowerDome,
  Barrel,
  UpperDome,
  /// No void, to round-off.
  Full
};

/// The undisturbed free surface and the liquid below it.
template <std::floating_point Field = double>
struct FreeSurface
{
  SurfaceLocation location;
  /// Height above the lowest point of the tank, m.
  Field station;
  /// Outer radius of the surface, m; zero if the tank is empty or full.
  Field radius;
  /// Station of the centre of gravity of the liquid, m.
  Field centroid_station;
};

/// Depth over height, measured from the apex, of a dome that holds
/// `volume_fraction` pi R^2 b, for a fraction from 0 to 2/3. Eq. (44): every
/// term is positive, so an almost empty dome keeps its digits.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field dome_depth_fraction(const Field volume_fraction)
{
  const Field two {static_cast<Field>(2)};
  const Field three {static_cast<Field>(3)};
  const Field angle {
    two / three * std::asin(std::sqrt(three * volume_fraction) / two)};
  const Field half_sine {std::sin(angle / two)};
  return two * half_sine * half_sine + std::sqrt(three) * std::sin(angle);
}

/// Volume over pi R^2 b of liquid of relative depth `eta` in a dome, eq. (43).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field dome_volume_fraction(const Field eta)
{
  const Field three {static_cast<Field>(3)};
  return eta * eta * (three - eta) / three;
}

/// Distance of its centre of gravity from the apex, over b, eq. (43).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field dome_centroid_fraction(const Field eta)
{
  const Field three {static_cast<Field>(3)};
  return eta * (static_cast<Field>(8) - three * eta)
    / (static_cast<Field>(4) * (three - eta));
}

/// Radius of its surface over R, eq. (43).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field dome_radius_fraction(const Field eta)
{
  return std::sqrt(eta * (static_cast<Field>(2) - eta));
}

/// An axisymmetric tank: lower dome, barrel, upper dome.
///
/// A dome is half an ellipsoid of revolution on the radius of the barrel. A
/// height equal to the radius is a hemisphere and zero is a flat plate. Build
/// one with make_tank_geometry() or make_upright_cylinder(), which validate.
template <std::floating_point Field = double>
struct TankGeometry
{
  /// Inner radius of the barrel, m.
  Field radius;
  /// Signed height of the lower dome, m. Positive bulges out of the tank;
  /// negative is a common bulkhead that bulges up into it.
  Field lower_dome_height;
  /// Length of the barrel, m.
  Field barrel_length;
  /// Height of the upper dome, m.
  Field upper_dome_height;

  /// Cross-section of the barrel, m^2.
  COSMOS_HOST_DEVICE Field cross_section() const
  {
    return std::numbers::pi_v<Field> * radius * radius;
  }

  /// Station of the lower rim of the barrel, m.
  COSMOS_HOST_DEVICE Field barrel_base_station() const
  {
    const Field zero {static_cast<Field>(0)};
    return zero > lower_dome_height ? zero : lower_dome_height;
  }

  /// Station of the upper rim of the barrel, m.
  COSMOS_HOST_DEVICE Field barrel_top_station() const
  {
    return barrel_base_station() + barrel_length;
  }

  /// From the lowest point of the tank to the highest, m.
  COSMOS_HOST_DEVICE Field height() const
  {
    return barrel_top_station() + upper_dome_height;
  }

  /// Volume of the tank, m^3.
  COSMOS_HOST_DEVICE Field capacity() const
  {
    const Field two_thirds {static_cast<Field>(2) / static_cast<Field>(3)};
    return cross_section()
      * (two_thirds * lower_dome_height + barrel_length
        + two_thirds * upper_dome_height);
  }

  /// Volume below a level in metres above the lowest point, m^3. A level
  /// outside the tank counts as the nearest end.
  COSMOS_HOST_DEVICE Field volume_below(const Field level) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field area {cross_section()};
    const Field dome {lower_dome_height};
    if (level <= zero)
    {
      return zero;
    }
    if (level >= height())
    {
      return capacity();
    }
    if (level < dome)
    {
      return area * dome * dome_volume_fraction(level / dome);
    }
    if (level < -dome)
    {
      return area * level * level * level
        / (static_cast<Field>(3) * dome * dome);
    }
    if (level > barrel_top_station())
    {
      const Field eta {(height() - level) / upper_dome_height};
      return capacity() - area * upper_dome_height * dome_volume_fraction(eta);
    }
    return area * (level - level_over_mean_depth());
  }

  /// Level minus volume over cross-section, for a level in the barrel, m.
  COSMOS_HOST_DEVICE Field level_over_mean_depth() const
  {
    const Field three {static_cast<Field>(3)};
    return lower_dome_height < static_cast<Field>(0) ?
      -static_cast<Field>(2) * lower_dome_height / three :
      lower_dome_height / three;
  }

  /// First moment of the liquid volume about the lowest point, over pi R^2, for
  /// a level in the barrel, m^2.
  COSMOS_HOST_DEVICE Field first_moment_up_to(const Field level) const
  {
    const Field two {static_cast<Field>(2)};
    const Field dome {lower_dome_height};
    if (dome < static_cast<Field>(0))
    {
      return level * level / two - dome * dome / static_cast<Field>(4);
    }
    return static_cast<Field>(5) / static_cast<Field>(12) * dome * dome
      + (level - dome) * (level + dome) / two;
  }

  /// First moment of the whole tank about the lowest point, over pi R^2, m^2.
  COSMOS_HOST_DEVICE Field first_moment_of_capacity() const
  {
    const Field dome {upper_dome_height};
    const Field top {barrel_top_station()};
    return first_moment_up_to(top)
      + static_cast<Field>(2) / static_cast<Field>(3) * dome
        * (top + static_cast<Field>(3.0 / 8.0) * dome);
  }

  /// The surface of `volume` cubic metres of liquid settled toward the lowest
  /// point. A volume above the capacity counts as a full tank, and one below
  /// zero as an empty tank.
  COSMOS_HOST_DEVICE FreeSurface<Field> free_surface(const Field volume) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field three {static_cast<Field>(3)};
    const Field two_thirds {static_cast<Field>(2) / three};
    const Field area {cross_section()};
    const Field total {capacity()};
    const Field negligible {machine_epsilon<Field> * total};
    const Field lower {lower_dome_height};
    const Field upper {upper_dome_height};
    if (volume <= negligible)
    {
      return FreeSurface<Field> {SurfaceLocation::Empty, zero, zero, zero};
    }
    const Field empty_volume {total - volume};
    if (empty_volume <= negligible)
    {
      return FreeSurface<Field> {
        SurfaceLocation::Full,
        height(),
        zero,
        first_moment_of_capacity() * area / total};
    }
    if (lower > zero && volume <= two_thirds * area * lower)
    {
      const Field eta {dome_depth_fraction(volume / (area * lower))};
      return FreeSurface<Field> {
        SurfaceLocation::LowerDome,
        lower * eta,
        radius * dome_radius_fraction(eta),
        lower * dome_centroid_fraction(eta)};
    }
    if (lower < zero && volume < -lower * area / three)
    {
      const Field station {std::pow(
        three * volume * lower * lower / area, static_cast<Field>(1) / three)};
      return FreeSurface<Field> {
        SurfaceLocation::Annulus,
        station,
        radius,
        static_cast<Field>(0.75) * station};
    }
    if (upper > zero && empty_volume < two_thirds * area * upper)
    {
      const Field eta {dome_depth_fraction(empty_volume / (area * upper))};
      const Field empty_centroid {
        height() - upper * dome_centroid_fraction(eta)};
      return FreeSurface<Field> {
        SurfaceLocation::UpperDome,
        height() - upper * eta,
        radius * dome_radius_fraction(eta),
        (first_moment_of_capacity() * area - empty_volume * empty_centroid)
          / volume};
    }
    const Field station {volume / area + level_over_mean_depth()};
    return FreeSurface<Field> {
      SurfaceLocation::Barrel,
      station,
      radius,
      first_moment_up_to(station) * area / volume};
  }
};

/// All lengths in metres; see the fields for the sign of `lower_dome_height`.
/// Host only.
template <std::floating_point Field>
TankGeometry<Field> make_tank_geometry(
  const Field radius,
  const Field lower_dome_height,
  const Field barrel_length,
  const Field upper_dome_height)
{
  const Field zero {static_cast<Field>(0)};
  if (!(radius > zero) || !std::isfinite(radius))
  {
    throw std::invalid_argument("radius must be positive");
  }
  if (!(barrel_length >= zero) || !std::isfinite(barrel_length)
    || !(upper_dome_height >= zero) || !std::isfinite(upper_dome_height)
    || !std::isfinite(lower_dome_height))
  {
    throw std::invalid_argument("tank lengths must not be negative");
  }
  if (!(barrel_length + lower_dome_height >= zero))
  {
    throw std::invalid_argument("inverted dome is taller than the barrel");
  }
  const TankGeometry<Field> tank {
    radius,
    lower_dome_height,
    barrel_length,
    upper_dome_height};
  if (!(tank.capacity() > zero))
  {
    throw std::invalid_argument("tank has no volume");
  }
  return tank;
}

/// An upright cylinder with flat ends, for which the slosh model is exact.
/// Radius and length in metres. Host only.
template <std::floating_point Field>
TankGeometry<Field> make_upright_cylinder(
  const Field radius,
  const Field length)
{
  return make_tank_geometry(
    radius, static_cast<Field>(0), length, static_cast<Field>(0));
}

} // namespace PropellantSlosh
} // namespace Dynamics

#endif // DYNAMICS_PROPELLANT_SLOSH_TANK_H
