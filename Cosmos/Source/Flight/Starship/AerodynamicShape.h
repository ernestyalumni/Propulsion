//------------------------------------------------------------------------------
/// \file AerodynamicShape.h
/// \brief The outside of a vehicle for Aerodynamics: strips from the outline,
///   end faces, flaps and grid fins.
///
/// Derivation: documents/derivations/StarshipConfiguration.md, section 7.
/// Rust twin: cosmos_flight::starship::aerodynamic_shape.
//------------------------------------------------------------------------------
#ifndef FLIGHT_STARSHIP_AERODYNAMIC_SHAPE_H
#define FLIGHT_STARSHIP_AERODYNAMIC_SHAPE_H

#include "Aerodynamics/AxialForce.h"
#include "Aerodynamics/BodyLoads.h"
#include "Aerodynamics/Coefficients.h"
#include "Aerodynamics/Environment.h"
#include "Aerodynamics/Flap.h"
#include "Aerodynamics/GridFin.h"
#include "Aerodynamics/Strip.h"
#include "Algebra/FixedSize/FixedSize.h"
#include "Flight/Simulation/FlightVehicle.h"
#include "Flight/Simulation/SurfaceActuator.h"
#include "Flight/Starship/Data.h"
#include "Flight/Starship/MassModel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace Flight
{
namespace Starship
{

using Aerodynamics::AerodynamicEnvironment;
using Aerodynamics::AerodynamicLoad;
using Aerodynamics::BodyAerodynamics;
using Simulation::AerodynamicParts;
using Simulation::ControlSurface;
using Simulation::ControlSurfaceGeometry;
using Simulation::ControlSurfaceKind;

/// Longest strip of the cylinder, m: about one radius. Halving it changes the
/// loads by less than a percent.
inline constexpr double LONGEST_STRIP {4.8};
/// Strips of the nose.
inline constexpr int NOSE_STRIPS {8};

/// Station of the ship's gimbal plane in the frame of the stack, m: the ship
/// stands with its skirt on the truss.
template <std::floating_point Field>
Field ship_origin(
  const BoosterData<Field>& booster,
  const ShipData<Field>& ship)
{
  return booster.station(booster.truss_top_height) -
    ship.station(static_cast<Field>(0));
}

/// One flap of the pair as a plate on a hinge, moved `distance` m forward. The
/// flap at `side` = 1 is the one of the data, that at -1 its mirror image.
///
/// Zero deflection is the extended flap. A positive one folds it toward the
/// leeward side, on both sides of the ship: equation (7.1).
/// \throws std::invalid_argument.
template <std::floating_point Field>
Aerodynamics::FlapSurface<Field> flap_surface(
  const ShipData<Field>& ship,
  const FlapData<Field>& flap,
  const Field side,
  const Field distance)
{
  using namespace Algebra::FixedSize;
  const HingeFoot<Field> foot {hinge_foot(flap)};
  const auto point = [&](const std::array<Field, 2>& height_and_radius)
  {
    const std::array<Field, 2> lateral {
      lateral_position(height_and_radius[1], flap.hinge_azimuth)};
    return Vector3<Field> {{
      ship.station(height_and_radius[0]) + distance,
      side * lateral[0],
      lateral[1]}};
  };
  const Vector3<Field> axis {scale(
    subtract(point(flap.hinge_forward), point(flap.hinge_aft)), side)};
  const std::array<Field, 2> plane {
    lateral_position(static_cast<Field>(1), flap.plane_azimuth)};
  const Vector3<Field> outward {
    {static_cast<Field>(0), side * plane[0], plane[1]}};
  // The part of the outward direction that is perpendicular to the hinge.
  const Vector3<Field> chord {add_scaled(
    outward, -(dot(outward, axis) / dot(axis, axis)), axis)};
  return Aerodynamics::FlapSurface<Field>::create(
    flap.area, flap.reach, flap.area / flap.reach, foot.distance,
    point(foot.point), axis, chord);
}

namespace Details
{

/// Adds the cylinder from the last station to `end`, m.
template <std::floating_point Field>
void extend_cylinder(Outline<Field>& outline, const Field end)
{
  const Field start {outline.stations.back()};
  const Field radius {outline.radii.back()};
  const int pieces {static_cast<int>(
    std::ceil(static_cast<double>(end - start) / LONGEST_STRIP))};
  for (int i {1}; i <= pieces; ++i)
  {
    const Field share {
      static_cast<Field>(static_cast<double>(i) / pieces)};
    outline.stations.push_back(start + share * (end - start));
    outline.radii.push_back(radius);
  }
}

/// Surfaces in the order forward -y, forward +y, aft -y, aft +y.
template <std::floating_point Field>
void add_flaps(
  const ShipData<Field>& ship,
  const UnpublishedData<Field>& unpublished,
  const Field distance,
  std::vector<ControlSurface<Field>>& surfaces)
{
  for (const FlapData<Field>& flap : {ship.forward_flaps, ship.aft_flaps})
  {
    for (const int side : {1, -1})
    {
      const Aerodynamics::FlapSurface<Field> surface {
        flap_surface(ship, flap, static_cast<Field>(side), distance)};
      surfaces.push_back(ControlSurface<Field> {
        ControlSurfaceGeometry<Field>::from(surface),
        surface.hinge_position[0],
        Simulation::SurfaceActuator<Field>::make(
          unpublished.surface_time_constant, unpublished.surface_rate_limit,
          static_cast<Field>(0), flap.largest_deflection)});
    }
  }
}

template <std::floating_point Field>
void add_grid_fins(
  const BoosterData<Field>& booster,
  const UnpublishedData<Field>& unpublished,
  std::vector<ControlSurface<Field>>& surfaces)
{
  for (const GridFinData<Field>& fin : booster.grid_fins)
  {
    const std::array<Field, 2> lateral {
      lateral_position(fin.radius, fin.azimuth)};
    const Field station {booster.station(fin.height)};
    surfaces.push_back(ControlSurface<Field> {
      ControlSurfaceGeometry<Field>::from(Aerodynamics::GridFin<Field>::create(
        fin.area,
        Vector3<Field> {{station, lateral[0], lateral[1]}},
        Vector3<Field> {{static_cast<Field>(0), lateral[0], lateral[1]}})),
      station,
      Simulation::SurfaceActuator<Field>::make(
        unpublished.surface_time_constant, unpublished.surface_rate_limit,
        -fin.largest_deflection, fin.largest_deflection)});
  }
}

/// The first station is that of the lower edge of the skirt; the engines behind
/// it have their gimbal points at station zero.
template <std::floating_point Field>
AerodynamicParts<Field> assembled(
  const Outline<Field>& outline,
  const bool has_blunt_top,
  std::vector<ControlSurface<Field>> surfaces,
  const UnpublishedData<Field>& unpublished)
{
  using Aerodynamics::EndFace;
  using Aerodynamics::Facing;
  const std::vector<Field>& stations {outline.stations};
  const std::vector<Field>& radii {outline.radii};
  std::vector<Simulation::EndFaceInstallation<Field>> end_faces;
  end_faces.push_back({
    EndFace<Field>::create(stations.front(), radii.front(), Facing::Aft),
    static_cast<Field>(0)});
  if (has_blunt_top)
  {
    end_faces.push_back({
      EndFace<Field>::create(stations.back(), radii.back(), Facing::Forward),
      std::nullopt});
  }
  return AerodynamicParts<Field> {
    BodyAerodynamics<Field>::create(
      static_cast<Field>(2) * radii.front(),
      stations.back() - stations.front(),
      Aerodynamics::AerodynamicCoefficients<Field>::published()),
    Aerodynamics::strips_along_profile(
      std::span<const Field> {stations}, std::span<const Field> {radii}),
    std::move(end_faces),
    std::move(surfaces),
    std::nullopt,
    unpublished.maximum_wall_temperature};
}

} // namespace Details

/// The ship alone. Surfaces in the order forward -y, forward +y, aft -y,
/// aft +y.
/// \throws std::invalid_argument.
template <std::floating_point Field>
AerodynamicParts<Field> ship_aerodynamics(
  const ShipData<Field>& ship,
  const UnpublishedData<Field>& unpublished)
{
  const Outline<Field> whole {ship_outline(ship, NOSE_STRIPS)};
  Outline<Field> outline {{whole.stations[0]}, {whole.radii[0]}};
  Details::extend_cylinder(outline, whole.stations[1]);
  for (std::size_t i {2}; i < whole.stations.size(); ++i)
  {
    outline.stations.push_back(whole.stations[i]);
    outline.radii.push_back(whole.radii[i]);
  }
  std::vector<ControlSurface<Field>> surfaces;
  Details::add_flaps(ship, unpublished, static_cast<Field>(0), surfaces);
  return Details::assembled(outline, false, std::move(surfaces), unpublished);
}

/// The booster alone. Its truss is taken as closed: section 7.3. Surfaces in
/// the order of the data.
/// \throws std::invalid_argument.
template <std::floating_point Field>
AerodynamicParts<Field> booster_aerodynamics(
  const BoosterData<Field>& booster,
  const UnpublishedData<Field>& unpublished)
{
  Outline<Field> outline {
    {booster.station(booster.skirt_height)}, {booster.radius}};
  Details::extend_cylinder(
    outline, booster.station(booster.truss_top_height));
  std::vector<ControlSurface<Field>> surfaces;
  Details::add_grid_fins(booster, unpublished, surfaces);
  return Details::assembled(outline, true, std::move(surfaces), unpublished);
}

/// Both stages, in the frame of the booster. First the grid fins, then the
/// flaps.
/// \throws std::invalid_argument.
template <std::floating_point Field>
AerodynamicParts<Field> stack_aerodynamics(
  const BoosterData<Field>& booster,
  const ShipData<Field>& ship,
  const UnpublishedData<Field>& unpublished)
{
  const Field distance {ship_origin(booster, ship)};
  Outline<Field> outline {
    {booster.station(booster.skirt_height)}, {booster.radius}};
  Details::extend_cylinder(
    outline, booster.station(booster.truss_top_height));
  const Outline<Field> upper {ship_outline(ship, NOSE_STRIPS)};
  Details::extend_cylinder(outline, upper.stations[1] + distance);
  for (std::size_t i {2}; i < upper.stations.size(); ++i)
  {
    outline.stations.push_back(upper.stations[i] + distance);
    outline.radii.push_back(upper.radii[i]);
  }
  std::vector<ControlSurface<Field>> surfaces;
  Details::add_grid_fins(booster, unpublished, surfaces);
  Details::add_flaps(ship, unpublished, distance, surfaces);
  return Details::assembled(outline, false, std::move(surfaces), unpublished);
}

/// The load on a flap or a grid fin about O.
template <std::floating_point Field>
AerodynamicLoad<Field> surface_load(
  const BodyAerodynamics<Field>& body,
  const ControlSurfaceGeometry<Field>& geometry,
  const Field deflection,
  const Vector3<Field>& velocity,
  const AerodynamicEnvironment<Field>& environment)
{
  if (geometry.kind == ControlSurfaceKind::Flap)
  {
    return body.flap_load(geometry.flap, deflection, velocity, environment)
      .load.about(geometry.flap.hinge_position);
  }
  return AerodynamicLoad<Field> {
    body.grid_fin_force(geometry.grid_fin, deflection, velocity, environment),
    Algebra::FixedSize::zero_vector<Field>()}.about(
      geometry.grid_fin.position);
}

/// The load of the air on the rigid vehicle, moving without turning, about O.
/// `velocity` is that of the vehicle relative to the air, m/s; `deflections`
/// are those of its surfaces, rad. No engine fires.
template <std::floating_point Field>
AerodynamicLoad<Field> rigid_load(
  const AerodynamicParts<Field>& parts,
  const Vector3<Field>& velocity,
  const std::vector<Field>& deflections,
  const AerodynamicEnvironment<Field>& environment)
{
  const BodyAerodynamics<Field>& body {parts.body};
  AerodynamicLoad<Field> total {AerodynamicLoad<Field>::zero()};
  for (const Aerodynamics::AerodynamicStrip<Field>& strip : parts.strips)
  {
    total = total.add(body.strip_load(
      strip, Aerodynamics::LocalFlow<Field>::uniform(velocity), environment)
        .about_origin(strip.station));
  }
  for (const Simulation::EndFaceInstallation<Field>& end : parts.end_faces)
  {
    total = total.add(body.end_face_load(
      end.face, velocity, Aerodynamics::EngineExhaust<Field>::none(),
      environment).about_origin(end.face.station));
  }
  const std::size_t count {std::min(parts.surfaces.size(), deflections.size())};
  for (std::size_t i {0}; i < count; ++i)
  {
    total = total.add(surface_load(
      body, parts.surfaces[i].geometry, deflections[i], velocity,
      environment));
  }
  return total;
}

/// Pitching moment about the centre of mass (m) at an angle of attack in rad
/// and a speed in m/s, N m. A positive one raises the angle.
template <std::floating_point Field>
Field pitching_moment(
  const AerodynamicParts<Field>& parts,
  const Vector3<Field>& center_of_mass,
  const Field angle_of_attack,
  const Field speed,
  const std::vector<Field>& deflections,
  const AerodynamicEnvironment<Field>& environment)
{
  const Vector3<Field> velocity {{
    speed * std::cos(angle_of_attack),
    static_cast<Field>(0),
    speed * std::sin(angle_of_attack)}};
  return rigid_load(parts, velocity, deflections, environment)
    .about(Algebra::FixedSize::scale(center_of_mass, static_cast<Field>(-1)))
    .moment[1];
}

/// The angles of attack between `lowest` and `highest`, rad, at which `moment`
/// vanishes and falls with the angle: where the vehicle comes to rest in the
/// stream by itself. Found on a grid of half a degree, then by bisection.
template <std::floating_point Field, typename Moment>
std::vector<Field> stable_trim_angles(
  const Moment& moment,
  const Field lowest,
  const Field highest)
{
  const Field zero {static_cast<Field>(0)};
  const Field half {static_cast<Field>(0.5)};
  const double range {static_cast<double>(highest - lowest)};
  const int count {std::max(1, static_cast<int>(
    std::ceil(range * (180.0 / std::numbers::pi) * 2.0)))};
  std::vector<Field> angles;
  Field below {lowest};
  Field moment_below {moment(below)};
  for (int i {1}; i <= count; ++i)
  {
    const Field above {lowest +
      static_cast<Field>(static_cast<double>(i) / count) * (highest - lowest)};
    const Field moment_above {moment(above)};
    if (moment_below > zero && moment_above <= zero)
    {
      Field low {below};
      Field high {above};
      for (int k {0}; k < 40; ++k)
      {
        const Field middle {half * (low + high)};
        (moment(middle) > zero ? low : high) = middle;
      }
      angles.push_back(half * (low + high));
    }
    below = above;
    moment_below = moment_above;
  }
  return angles;
}

} // namespace Starship
} // namespace Flight

#endif // FLIGHT_STARSHIP_AERODYNAMIC_SHAPE_H
