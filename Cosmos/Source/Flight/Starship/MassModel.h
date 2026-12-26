//------------------------------------------------------------------------------
/// \file MassModel.h
/// \brief What each stage weighs and where: walls as rings, everything else as
///   rings or points on a section.
///
/// The same description gives the particles of the flexible body and the line
/// masses of the beam its shapes come from, so the two cannot differ.
///
/// Derivation: documents/derivations/StarshipConfiguration.md, section 5.
/// Rust twin: cosmos_flight::starship::mass_model.
//------------------------------------------------------------------------------
#ifndef FLIGHT_STARSHIP_MASS_MODEL_H
#define FLIGHT_STARSHIP_MASS_MODEL_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Dynamics/FlexibleBody/BeamSection.h"
#include "Dynamics/FlexibleBody/Particle.h"
#include "Flight/Starship/Data.h"
#include "Flight/Starship/Outline.h"
#include "Flight/Starship/StarshipError.h"
#include "Flight/Starship/Tanks.h"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <optional>
#include <vector>

namespace Flight
{
namespace Starship
{

using Algebra::FixedSize::Vector3;
using Dynamics::FlexibleBody::BeamSection;
using Dynamics::FlexibleBody::MassParticle;

/// Longest slice of wall that two rings of particles stand for, m. A choice:
/// the integrals of a shape with wave number k err by about (k l)^4 / 4320.
inline constexpr double LONGEST_SLICE {2.5};
/// Particles in a ring. Three are enough for the integrals; four keep both
/// planes of symmetry.
inline constexpr int RING_PARTICLES {4};
/// Particles across the heat shield.
inline constexpr int SHIELD_PARTICLES {7};
/// Frusta that the nose is made of.
inline constexpr int NOSE_SEGMENTS {8};
/// kg of thrust structure per N of thrust: University of Maryland, ENAE 483,
/// lecture 8 (2024). ESTIMATE: its data are stages an order of magnitude
/// smaller.
inline constexpr double THRUST_STRUCTURE_PER_NEWTON {2.55e-4};
/// From the edge of a dome to the centroid of its shell, over its depth.
inline constexpr double DOME_CENTROID {0.57};
/// Mean square distance of the shell of a dome from the axis over the radius
/// squared.
inline constexpr double DOME_MEAN_SQUARE_RADIUS {0.6};

/// A frustum of wall with what is spread over it.
template <std::floating_point Field = double>
struct WallSegment
{
  /// m.
  Field aft_station;
  /// m.
  Field forward_station;
  /// m.
  Field aft_radius;
  /// m.
  Field forward_radius;
  /// Of the wall and of all that is spread evenly around it, kg/m^2.
  Field mass_per_area;
  /// Of the heat shield where it covers the wall, kg/m^2.
  Field shield_mass_per_area;
  /// How far the heat shield reaches to either side of azimuth zero, rad.
  Field shield_half_angle;
  /// Whether the wall is as cold as a filled tank.
  bool is_cold;

  /// m.
  Field length() const
  {
    return forward_station - aft_station;
  }

  /// Slant length over axial length.
  Field slant() const
  {
    const Field slope {(forward_radius - aft_radius) / length()};
    return std::sqrt(static_cast<Field>(1) + slope * slope);
  }

  /// Of the side, m^2.
  Field area() const
  {
    return std::numbers::pi_v<Field> * (aft_radius + forward_radius) *
      slant() * length();
  }

  /// All around where the radius is `radius` m, kg/m.
  Field mass_per_length(const Field radius) const
  {
    const Field shield {
      shield_mass_per_area * shield_half_angle / std::numbers::pi_v<Field>};
    return static_cast<Field>(2) * std::numbers::pi_v<Field> * radius *
      slant() * (mass_per_area + shield);
  }

  /// kg.
  Field mass() const
  {
    return static_cast<Field>(0.5) * length() *
      (mass_per_length(aft_radius) + mass_per_length(forward_radius));
  }
};

/// A mass at one station.
template <std::floating_point Field = double>
struct Part
{
  /// kg.
  Field mass;
  /// Of its centre, m.
  Vector3<Field> position;
  /// Of the ring around `position` on which it lies, m; zero for a point. A
  /// disk is a ring of its radius over the square root of two.
  Field ring_radius;
};

/// y and z of a point `radius` m from the axis, equation (1.1).
template <std::floating_point Field>
std::array<Field, 2> lateral_position(const Field radius, const Field azimuth)
{
  return {-radius * std::sin(azimuth), radius * std::cos(azimuth)};
}

/// A stage without its propellant, or a load on it.
template <std::floating_point Field = double>
struct StageMassModel
{
  /// From aft to forward, end to end.
  std::vector<WallSegment<Field>> walls;
  std::vector<Part<Field>> parts;

  /// kg.
  Field mass() const
  {
    Field sum {static_cast<Field>(0)};
    for (const WallSegment<Field>& wall : walls)
    {
      sum += wall.mass();
    }
    for (const Part<Field>& part : parts)
    {
      sum += part.mass;
    }
    return sum;
  }

  /// The same stage with its origin `distance` m farther forward.
  StageMassModel moved_forward(const Field distance) const
  {
    StageMassModel moved {*this};
    for (WallSegment<Field>& wall : moved.walls)
    {
      wall.aft_station += distance;
      wall.forward_station += distance;
    }
    for (Part<Field>& part : moved.parts)
    {
      part.position[0] += distance;
    }
    return moved;
  }

  /// Particles with the shapes of the section they belong to. `section_at`
  /// gives a std::optional<BeamSection<Field, N>> for a station in m, empty
  /// where there are no shapes.
  ///
  /// Mass, first moment, inertia and all integrals of the shapes are those of
  /// the description, except for the choices of section 5.1.
  /// \throws std::invalid_argument, a StarshipException for missing shapes.
  template <int N, typename SectionAt>
  std::vector<MassParticle<Field, N>> particles(
    const SectionAt& section_at) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    const Field half {static_cast<Field>(0.5)};
    const Field pi {std::numbers::pi_v<Field>};
    std::vector<MassParticle<Field, N>> result;
    const auto place = [&](
      const Field station,
      const Field mass,
      const Field y,
      const Field z,
      const Field radius,
      const int count)
    {
      const std::optional<BeamSection<Field, N>> section {section_at(station)};
      if (!section.has_value())
      {
        throw StarshipException {StarshipError::ShapesUndefined};
      }
      for (int k {0}; k < count; ++k)
      {
        const Field angle {static_cast<Field>(2) * pi *
          static_cast<Field>(k) / static_cast<Field>(count)};
        result.push_back(MassParticle<Field, N>::make(
          mass / static_cast<Field>(count),
          section->point(
            y + radius * std::sin(angle), z + radius * std::cos(angle))));
      }
    };
    // The two points of the Gauss rule on (0, 1).
    const Field offset {half / std::sqrt(static_cast<Field>(3))};
    for (const WallSegment<Field>& wall : walls)
    {
      const Field length {wall.length()};
      const int slices {std::max(1, static_cast<int>(
        std::ceil(static_cast<double>(length) / LONGEST_SLICE)))};
      const Field slice {length / static_cast<Field>(slices)};
      const Field covering {wall.shield_mass_per_area * wall.shield_half_angle};
      for (int i {0}; i < slices; ++i)
      {
        for (const Field at : {half - offset, half + offset})
        {
          const Field along {slice * (static_cast<Field>(i) + at)};
          const Field radius {wall.aft_radius +
            along / length * (wall.forward_radius - wall.aft_radius)};
          const Field station {wall.aft_station + along};
          const Field all {half * slice * wall.mass_per_length(radius)};
          const Field shield {
            all * covering / (covering + wall.mass_per_area * pi)};
          place(station, all - shield, zero, zero, radius, RING_PARTICLES);
          if (!(shield > zero))
          {
            continue;
          }
          const Field count {static_cast<Field>(SHIELD_PARTICLES)};
          for (int k {0}; k < SHIELD_PARTICLES; ++k)
          {
            const std::array<Field, 2> lateral {lateral_position(
              radius,
              wall.shield_half_angle *
                (static_cast<Field>(2 * k + 1) / count - one))};
            place(station, shield / count, lateral[0], lateral[1], zero, 1);
          }
        }
      }
    }
    for (const Part<Field>& part : parts)
    {
      place(
        part.position[0], part.mass, part.position[1], part.position[2],
        part.ring_radius, part.ring_radius > zero ? RING_PARTICLES : 1);
    }
    return result;
  }
};

/// Side of half an ellipsoid of revolution, m^2: equation (5.2).
template <std::floating_point Field>
Field dome_area(const Field radius, const Field depth)
{
  const Field one {static_cast<Field>(1)};
  const Field pi {std::numbers::pi_v<Field>};
  const Field ratio {depth / radius};
  if (ratio >= one - static_cast<Field>(1.0e-6))
  {
    return static_cast<Field>(2) * pi * radius * radius;
  }
  const Field eccentricity {std::sqrt(one - ratio * ratio)};
  return pi * radius * radius * (one +
    ratio * ratio / eccentricity * std::log((one + eccentricity) / ratio));
}

/// Where a flap sits on its hinge.
template <std::floating_point Field = double>
struct HingeFoot
{
  /// Height and radius of the point of the hinge line abreast of the centroid,
  /// m.
  std::array<Field, 2> point;
  /// From there to the centroid, m.
  Field distance;
};

/// Equation (7.2), in the plane of height and radius.
template <std::floating_point Field>
HingeFoot<Field> hinge_foot(const FlapData<Field>& flap)
{
  const std::array<Field, 2> along {
    flap.hinge_forward[0] - flap.hinge_aft[0],
    flap.hinge_forward[1] - flap.hinge_aft[1]};
  const std::array<Field, 2> to_centroid {
    flap.centroid[0] - flap.hinge_aft[0],
    flap.centroid[1] - flap.hinge_aft[1]};
  const Field length {
    std::sqrt(along[0] * along[0] + along[1] * along[1])};
  const Field share {
    (to_centroid[0] * along[0] + to_centroid[1] * along[1]) /
      (length * length)};
  return HingeFoot<Field> {
    {flap.hinge_aft[0] + share * along[0],
      flap.hinge_aft[1] + share * along[1]},
    (to_centroid[1] * along[0] - to_centroid[0] * along[1]) / length};
}

/// Stations and radii, m, from the tail to the nose.
template <std::floating_point Field = double>
struct Outline
{
  std::vector<Field> stations;
  std::vector<Field> radii;
};

/// The ship without its flaps in its own frame, the nose in `nose_segments`
/// pieces.
/// \throws StarshipException.
template <std::floating_point Field>
Outline<Field> ship_outline(
  const ShipData<Field>& ship,
  const int nose_segments)
{
  const TangentOgive<Field> nose {ship.radius, ship.nose_length};
  const Field base {ship.station(ship.length - ship.nose_length)};
  Outline<Field> outline {
    {ship.station(static_cast<Field>(0))}, {ship.radius}};
  for (int i {0}; i <= nose_segments; ++i)
  {
    const Field distance {ship.nose_length *
      static_cast<Field>(static_cast<double>(i) / nose_segments)};
    outline.stations.push_back(base + distance);
    outline.radii.push_back(nose.radius(distance));
  }
  return outline;
}

namespace Details
{

template <std::floating_point Field>
Part<Field> on_axis(
  const Field mass,
  const Field station,
  const Field ring_radius)
{
  const Field zero {static_cast<Field>(0)};
  return Part<Field> {
    mass, Vector3<Field> {{station, zero, zero}}, ring_radius};
}

/// A dome as one ring at its centroid with its mean square radius.
template <std::floating_point Field>
Part<Field> dome(
  const Field mass_per_area,
  const Field radius,
  const Field depth,
  const Field edge_station,
  const bool toward_nose)
{
  const Field distance {static_cast<Field>(DOME_CENTROID) * depth};
  return on_axis(
    mass_per_area * dome_area(radius, depth),
    toward_nose ? edge_station + distance : edge_station - distance,
    radius * std::sqrt(static_cast<Field>(DOME_MEAN_SQUARE_RADIUS)));
}

/// A wall of bare skin.
template <std::floating_point Field>
WallSegment<Field> bare_wall(
  const Field aft_station,
  const Field forward_station,
  const Field aft_radius,
  const Field forward_radius,
  const Field mass_per_area,
  const bool is_cold)
{
  const Field zero {static_cast<Field>(0)};
  return WallSegment<Field> {
    aft_station,
    forward_station,
    aft_radius,
    forward_radius,
    mass_per_area,
    zero,
    zero,
    is_cold};
}

/// Spreads what is left of the dry mass over the walls: equation (5.1).
/// \throws StarshipException.
template <std::floating_point Field>
void spread_the_rest(StageMassModel<Field>& model, const Field dry_mass)
{
  const Field rest {dry_mass - model.mass()};
  if (!(rest >= static_cast<Field>(0)))
  {
    throw StarshipException {StarshipError::PartsHeavierThanStage};
  }
  Field area {static_cast<Field>(0)};
  for (const WallSegment<Field>& wall : model.walls)
  {
    area += wall.area();
  }
  for (WallSegment<Field>& wall : model.walls)
  {
    wall.mass_per_area += rest / area;
  }
}

/// Adds the engines as points; returns their thrust in vacuum, N.
template <std::floating_point Field, std::size_t COUNT, typename StationOf>
Field add_engines(
  const std::array<EnginePlace<Field>, COUNT>& places,
  const RaptorData<Field>& engine,
  const StationOf& station_of,
  std::vector<Part<Field>>& parts)
{
  Field thrust {static_cast<Field>(0)};
  for (const EnginePlace<Field>& place : places)
  {
    const std::array<Field, 2> lateral {
      lateral_position(place.radius, place.azimuth)};
    parts.push_back(Part<Field> {
      engine.installed_mass,
      Vector3<Field> {{
        station_of(place.exit_height + engine.center_of_mass_height),
        lateral[0],
        lateral[1]}},
      static_cast<Field>(0)});
    thrust += engine.vacuum_thrust;
  }
  return thrust;
}

} // namespace Details

/// The ship without propellant and payload, stations in its own frame.
/// \throws std::invalid_argument, a StarshipException when the parts weigh more
///   than the stage.
template <std::floating_point Field>
StageMassModel<Field> ship_mass_model(
  const ShipData<Field>& ship,
  const MaterialData<Field>& materials)
{
  using Details::bare_wall;
  using Details::dome;
  using Details::on_axis;
  const Field zero {static_cast<Field>(0)};
  const Field pi {std::numbers::pi_v<Field>};
  const Field radius {ship.radius};
  const ShipTanks<Field> tanks {ShipTanks<Field>::make(ship, materials)};
  const Field skin {materials.wall_thickness * materials.steel_density};
  const Outline<Field> outline {ship_outline(ship, NOSE_SEGMENTS)};
  const Field forward_dome {ship.station(ship.forward_dome_height)};

  StageMassModel<Field> model;
  // The barrel is cold from the aft dome to the forward one.
  model.walls.push_back(bare_wall(
    outline.stations[0], tanks.aft_dome_station, radius, radius, skin, false));
  model.walls.push_back(bare_wall(
    tanks.aft_dome_station, forward_dome, radius, radius, skin, true));
  model.walls.push_back(bare_wall(
    forward_dome, outline.stations[1], radius, radius, skin, false));
  for (std::size_t i {2}; i < outline.stations.size(); ++i)
  {
    model.walls.push_back(bare_wall(
      outline.stations[i - 1], outline.stations[i],
      outline.radii[i - 1], outline.radii[i], skin, false));
  }
  Field side {zero};
  for (const WallSegment<Field>& wall : model.walls)
  {
    side += wall.area();
  }
  const Field covered {side * ship.heat_shield_half_angle / pi};
  for (WallSegment<Field>& wall : model.walls)
  {
    wall.shield_mass_per_area = ship.heat_shield_mass / covered;
    wall.shield_half_angle = ship.heat_shield_half_angle;
  }

  const Field depth {ship.dome_depth};
  model.parts.push_back(
    dome(skin, radius, depth, tanks.aft_dome_station, false));
  model.parts.push_back(
    dome(skin, radius, depth, tanks.common_dome_station, false));
  model.parts.push_back(dome(skin, radius, depth, forward_dome, true));
  for (const HeaderTank<Field>& header :
    {tanks.oxygen_header, tanks.methane_header})
  {
    // A spherical shell: 2/3 r^2 about every diameter.
    model.parts.push_back(on_axis(
      skin * (static_cast<Field>(4) * pi * header.radius * header.radius),
      header.station,
      header.radius * std::sqrt(static_cast<Field>(2.0 / 3.0))));
  }

  const auto station_of = [&ship](const Field height)
  {
    return ship.station(height);
  };
  const Field sea_level_thrust {Details::add_engines(
    ship.sea_level_engines, RaptorData<Field>::sea_level(), station_of,
    model.parts)};
  const Field vacuum_thrust {Details::add_engines(
    ship.vacuum_engines, RaptorData<Field>::vacuum(), station_of,
    model.parts)};
  model.parts.push_back(on_axis(
    static_cast<Field>(THRUST_STRUCTURE_PER_NEWTON) *
      (sea_level_thrust + vacuum_thrust),
    tanks.aft_dome_station - depth,
    ship.vacuum_engines[0].radius));

  // The flaps half folded, both sides.
  for (const FlapData<Field>& flap : {ship.forward_flaps, ship.aft_flaps})
  {
    const HingeFoot<Field> foot {hinge_foot(flap)};
    const std::array<Field, 2> hinge {
      lateral_position(foot.point[1], flap.hinge_azimuth)};
    const std::array<Field, 2> outward {lateral_position(
      foot.distance,
      flap.plane_azimuth +
        static_cast<Field>(0.5) * flap.largest_deflection)};
    for (const int side_sign : {1, -1})
    {
      model.parts.push_back(Part<Field> {
        flap.mass,
        Vector3<Field> {{
          ship.station(foot.point[0]),
          static_cast<Field>(side_sign) * (hinge[0] + outward[0]),
          hinge[1] + outward[1]}},
        zero});
    }
  }
  Details::spread_the_rest(model, ship.dry_mass);
  return model;
}

/// The payload as two solid disks that have the inertia of a cylinder which
/// fills the payload bay. Stations of the ship.
template <std::floating_point Field>
StageMassModel<Field> payload_mass_model(const ShipData<Field>& ship)
{
  const Field half {static_cast<Field>(0.5)};
  const Field top {ship.length - ship.nose_length};
  const Field middle {ship.station(half * (ship.payload_bay_height + top))};
  const Field offset {half * (top - ship.payload_bay_height) /
    std::sqrt(static_cast<Field>(3))};
  StageMassModel<Field> model;
  // A beam has no points without mass.
  if (ship.payload_mass == static_cast<Field>(0))
  {
    return model;
  }
  for (const Field station : {middle - offset, middle + offset})
  {
    model.parts.push_back(Details::on_axis(
      half * ship.payload_mass, station, ship.radius * std::sqrt(half)));
  }
  return model;
}

/// What the header tanks hold, as points: a sphere of liquid does not turn with
/// its tank. Stations of the ship.
template <std::floating_point Field>
StageMassModel<Field> header_propellant_mass_model(
  const ShipTanks<Field>& tanks)
{
  StageMassModel<Field> model;
  for (const HeaderTank<Field>& tank :
    {tanks.oxygen_header, tanks.methane_header})
  {
    model.parts.push_back(Details::on_axis(
      tank.propellant_mass, tank.station, static_cast<Field>(0)));
  }
  return model;
}

/// The booster without propellant, stations in its own frame.
/// \throws std::invalid_argument, a StarshipException when the parts weigh more
///   than the stage.
template <std::floating_point Field>
StageMassModel<Field> booster_mass_model(
  const BoosterData<Field>& booster,
  const MaterialData<Field>& materials)
{
  using Details::bare_wall;
  using Details::dome;
  using Details::on_axis;
  const Field zero {static_cast<Field>(0)};
  const Field radius {booster.radius};
  const BoosterTanks<Field> tanks {
    BoosterTanks<Field>::make(booster, materials)};
  const Field skin {materials.wall_thickness * materials.steel_density};
  const Field wall_top {booster.station(booster.wall_top_height)};
  const Field truss_top {booster.station(booster.truss_top_height)};

  StageMassModel<Field> model;
  model.walls.push_back(
    bare_wall(tanks.bottom_station, wall_top, radius, radius, skin, true));
  model.parts.push_back(dome(
    skin, radius, booster.common_dome_depth, tanks.common_dome_station,
    false));
  model.parts.push_back(
    dome(skin, radius, booster.forward_dome_depth, wall_top, true));
  const Field thrust {Details::add_engines(
    booster.engines, RaptorData<Field>::sea_level(),
    [&booster](const Field height) { return booster.station(height); },
    model.parts)};
  // A plate, so a disk.
  model.parts.push_back(on_axis(
    static_cast<Field>(THRUST_STRUCTURE_PER_NEWTON) * thrust,
    tanks.bottom_station,
    radius * std::sqrt(static_cast<Field>(0.5))));
  for (const GridFinData<Field>& fin : booster.grid_fins)
  {
    const std::array<Field, 2> lateral {
      lateral_position(fin.radius, fin.azimuth)};
    model.parts.push_back(Part<Field> {
      fin.mass,
      Vector3<Field> {{booster.station(fin.height), lateral[0], lateral[1]}},
      zero});
  }
  // The tube, on two Gauss points of either half.
  const Field quarter {static_cast<Field>(0.25)};
  const Field three_quarters {static_cast<Field>(0.75)};
  const Field tube_mass {skin * static_cast<Field>(2) *
    std::numbers::pi_v<Field> * booster.transfer_tube_radius *
    tanks.tube_length};
  const Field offset {quarter / std::sqrt(static_cast<Field>(3))};
  for (const Field share :
    {quarter - offset, quarter + offset,
      three_quarters - offset, three_quarters + offset})
  {
    model.parts.push_back(on_axis(
      quarter * tube_mass,
      tanks.bottom_station + share * tanks.tube_length,
      booster.transfer_tube_radius));
  }
  // The truss carries nothing but itself, so the rest goes to the tank wall.
  Details::spread_the_rest(model, booster.dry_mass - booster.truss_mass);
  WallSegment<Field> truss {
    bare_wall(wall_top, truss_top, radius, radius, zero, false)};
  truss.mass_per_area = booster.truss_mass / truss.area();
  model.walls.push_back(truss);
  return model;
}

} // namespace Starship
} // namespace Flight

#endif // FLIGHT_STARSHIP_MASS_MODEL_H
