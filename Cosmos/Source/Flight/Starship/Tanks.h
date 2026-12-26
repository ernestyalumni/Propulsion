//------------------------------------------------------------------------------
/// \file Tanks.h
/// \brief Where the tanks are, from what they hold.
///
/// No public drawing gives the domes. The wall, the upper dome and the volumes
/// of the propellants do: the common dome and the bottom follow from them.
///
/// Derivation: documents/derivations/StarshipConfiguration.md, section 4.
/// Rust twin: cosmos_flight::starship::tanks.
//------------------------------------------------------------------------------
#ifndef FLIGHT_STARSHIP_TANKS_H
#define FLIGHT_STARSHIP_TANKS_H

#include "Dynamics/PropellantSlosh/Tank.h"
#include "Flight/Starship/Data.h"
#include "Flight/Starship/Outline.h"
#include "Flight/Starship/StarshipError.h"

#include <array>
#include <cmath>
#include <concepts>
#include <numbers>

namespace Flight
{
namespace Starship
{

/// A tank between two flat or domed ends in the frame of its stage.
template <std::floating_point Field = double>
struct PlacedTank
{
  /// Of the lowest point, m.
  Field bottom_station;
  Dynamics::PropellantSlosh::TankGeometry<Field> geometry;
  /// At lift-off, kg.
  Field propellant_mass;
};

/// A sphere on the axis, filled.
template <std::floating_point Field = double>
struct HeaderTank
{
  /// Of the centre, m.
  Field station;
  /// m.
  Field radius;
  /// kg.
  Field propellant_mass;
};

namespace Details
{

template <std::floating_point Field>
Field cylinder_area(const Field radius)
{
  return std::numbers::pi_v<Field> * radius * radius;
}

/// Volume of half an ellipsoid of revolution, m^3.
template <std::floating_point Field>
Field dome_volume(const Field radius, const Field depth)
{
  return static_cast<Field>(2.0 / 3.0) * cylinder_area(radius) * depth;
}

template <std::floating_point Field>
Field sphere_radius(const Field volume)
{
  return std::pow(
    static_cast<Field>(0.75) * volume / std::numbers::pi_v<Field>,
    static_cast<Field>(1.0 / 3.0));
}

} // namespace Details

/// Oxygen and methane of `mass` kg at the mixture ratio, equation (4.1).
template <std::floating_point Field>
std::array<Field, 2> split_propellant(
  const Field mass,
  const Field mixture_ratio)
{
  const Field methane {mass / (static_cast<Field>(1) + mixture_ratio)};
  return {mass - methane, methane};
}

/// The tanks of the ship, stations in its own frame.
template <std::floating_point Field = double>
struct ShipTanks
{
  /// Of the edge of the aft dome, m.
  Field aft_dome_station;
  /// Of the edge of the dome between the liquids, m.
  Field common_dome_station;
  /// The dome that hangs into the top of the oxygen is replaced by a flat lid
  /// that leaves the same volume: equation (4.4).
  PlacedTank<Field> oxygen;
  PlacedTank<Field> methane;
  HeaderTank<Field> oxygen_header;
  HeaderTank<Field> methane_header;

  /// Equations (4.1) to (4.5).
  /// \throws std::invalid_argument, a StarshipException when the propellant
  ///   does not fit.
  static ShipTanks make(
    const ShipData<Field>& ship,
    const MaterialData<Field>& materials)
  {
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    const Field two_thirds {static_cast<Field>(2.0 / 3.0)};
    if (!(ship.ullage_fraction >= zero && ship.ullage_fraction < one) ||
      !(ship.dome_depth >= zero) || !(ship.header_propellant_mass >= zero))
    {
      throw StarshipException {StarshipError::InvalidTankData};
    }
    ShipTanks tanks {};

    // The header tanks are filled to one level: equation (4.2).
    const Field full_oxygen {
      ship.oxygen_header_volume * materials.oxygen_density};
    const Field full_methane {
      ship.methane_header_volume * materials.methane_density};
    const Field fill {
      ship.header_propellant_mass / (full_oxygen + full_methane)};
    if (!(fill <= one))
    {
      throw StarshipException {StarshipError::PropellantDoesNotFit};
    }
    const TangentOgive<Field> nose {ship.radius, ship.nose_length};
    const Field nose_base {ship.station(ship.length - ship.nose_length)};
    const Field oxygen_radius {
      Details::sphere_radius(ship.oxygen_header_volume)};
    tanks.oxygen_header = HeaderTank<Field> {
      nose_base + nose.distance_of_inscribed_sphere(oxygen_radius),
      oxygen_radius,
      fill * full_oxygen};
    const Field methane_radius {
      Details::sphere_radius(ship.methane_header_volume)};
    tanks.methane_header = HeaderTank<Field> {
      tanks.oxygen_header.station - oxygen_radius - methane_radius,
      methane_radius,
      fill * full_methane};

    const std::array<Field, 2> both {split_propellant(
      ship.propellant_mass, RaptorData<Field>::sea_level().mixture_ratio)};
    const Field oxygen_mass {both[0] - tanks.oxygen_header.propellant_mass};
    const Field methane_mass {both[1] - tanks.methane_header.propellant_mass};

    const Field area {Details::cylinder_area(ship.radius)};
    const Field filled {one - ship.ullage_fraction};
    const Field oxygen_volume {
      oxygen_mass / materials.oxygen_density / filled};
    const Field methane_volume {
      methane_mass / materials.methane_density / filled};
    const Field depth {ship.dome_depth};
    // Two domes and a barrel hold the methane, equation (4.3); the oxygen
    // gains below what it loses above.
    const Field methane_barrel {
      methane_volume / area - static_cast<Field>(2) * two_thirds * depth};
    const Field oxygen_barrel {oxygen_volume / area - two_thirds * depth};
    tanks.common_dome_station =
      ship.station(ship.forward_dome_height) - methane_barrel;
    tanks.aft_dome_station = tanks.common_dome_station - oxygen_volume / area;
    if (!(tanks.aft_dome_station - depth > ship.station(zero)))
    {
      throw StarshipException {StarshipError::PropellantDoesNotFit};
    }
    using Dynamics::PropellantSlosh::make_tank_geometry;
    tanks.oxygen = PlacedTank<Field> {
      tanks.aft_dome_station - depth,
      make_tank_geometry(ship.radius, depth, oxygen_barrel, zero),
      oxygen_mass};
    tanks.methane = PlacedTank<Field> {
      tanks.common_dome_station - depth,
      make_tank_geometry(ship.radius, depth, methane_barrel, depth),
      methane_mass};
    return tanks;
  }
};

/// The tanks of the booster, stations in its own frame.
template <std::floating_point Field = double>
struct BoosterTanks
{
  /// Of the plate on which the oxygen stands, m.
  Field bottom_station;
  /// Of the edge of the dome between the liquids, m.
  Field common_dome_station;
  /// Radii of the ring of oxygen around the tube, m.
  std::array<Field, 2> oxygen_radii;
  /// Of a flat lid that leaves the volume of the oxygen tank, over the bottom,
  /// m: equation (4.7).
  Field oxygen_height;
  /// At lift-off, kg.
  Field oxygen_mass;
  /// The tank above the common dome.
  PlacedTank<Field> methane;
  /// Length of the tube that holds as much as is below the methane tank, m.
  Field tube_length;
  /// In the full tube, kg.
  Field tube_mass;
  /// Share left free in both tanks at lift-off.
  Field ullage_fraction;

  /// Equations (4.6) to (4.9): the dome is where both tanks are equally full.
  /// \throws std::invalid_argument, a StarshipException when the propellant
  ///   does not fit.
  static BoosterTanks make(
    const BoosterData<Field>& booster,
    const MaterialData<Field>& materials)
  {
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    const Field outer {booster.radius};
    const Field inner {booster.transfer_tube_radius};
    if (!(inner >= zero && inner < outer) ||
      !(booster.common_dome_depth >= zero))
    {
      throw StarshipException {StarshipError::InvalidTankData};
    }
    BoosterTanks tanks {};
    const std::array<Field, 2> both {split_propellant(
      booster.propellant_mass, RaptorData<Field>::sea_level().mixture_ratio)};
    tanks.oxygen_mass = both[0];
    const Field oxygen_volume {both[0] / materials.oxygen_density};
    const Field methane_volume {both[1] / materials.methane_density};

    tanks.bottom_station = booster.station(booster.thrust_plate_height);
    const Field wall_top {booster.station(booster.wall_top_height)};
    const Field area {Details::cylinder_area(outer)};
    const Field tube_area {Details::cylinder_area(inner)};
    const Field ring_area {area - tube_area};
    const Field common_dome {
      Details::dome_volume(outer, booster.common_dome_depth)};
    // The part of the common dome outside the tube, equation (4.6).
    const Field open {one - tube_area / area};
    const Field common_dome_ring {common_dome * open * std::sqrt(open)};
    const Field capacity {area * (wall_top - tanks.bottom_station) +
      Details::dome_volume(outer, booster.forward_dome_depth)};
    // Equation (4.8).
    const Field filled {(oxygen_volume + methane_volume) / capacity};
    if (!(filled <= one))
    {
      throw StarshipException {StarshipError::PropellantDoesNotFit};
    }
    const Field edge_height {
      (oxygen_volume / filled + common_dome_ring) / ring_area};
    tanks.common_dome_station = tanks.bottom_station + edge_height;
    tanks.oxygen_radii = {inner, outer};
    tanks.oxygen_height = oxygen_volume / filled / ring_area;
    // Equation (4.9).
    tanks.tube_length = inner > zero ?
      edge_height - (common_dome - common_dome_ring) / tube_area : zero;
    tanks.tube_mass =
      tube_area * tanks.tube_length * materials.methane_density;
    tanks.methane = PlacedTank<Field> {
      tanks.common_dome_station - booster.common_dome_depth,
      Dynamics::PropellantSlosh::make_tank_geometry(
        outer, booster.common_dome_depth,
        wall_top - tanks.common_dome_station, booster.forward_dome_depth),
      both[1] - tanks.tube_mass};
    tanks.ullage_fraction = one - filled;
    return tanks;
  }
};

} // namespace Starship
} // namespace Flight

#endif // FLIGHT_STARSHIP_TANKS_H
