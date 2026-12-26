//------------------------------------------------------------------------------
/// \file FlightVehicle.h
/// \brief One flexible vehicle: what it is made of, checked once, and arranged
///   so that a step of the flight reads it without repeating work.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, sections 2 to
/// 4. Rust twin: cosmos_flight::simulation::vehicle.
///
/// A vehicle is plain data of fixed size, a megabyte with twelve coordinates.
/// The builder puts it on the heap; a kernel reads it through a pointer. Unlike
/// the Rust twin it does not keep the particles of the structure, which only
/// separation needs: Separation.h takes them from the parts.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_FLIGHT_VEHICLE_H
#define FLIGHT_SIMULATION_FLIGHT_VEHICLE_H

#include "Aerodynamics/BodyLoads.h"
#include "Aerodynamics/Flap.h"
#include "Aerodynamics/GridFin.h"
#include "Aerodynamics/StagnationHeating.h"
#include "Aerodynamics/Strip.h"
#include "Dynamics/AttitudeControl/Allocation.h"
#include "Dynamics/AttitudeControl/ReactionControl.h"
#include "Dynamics/FlexibleBody/EquationsOfMotion.h"
#include "Dynamics/FlexibleBody/StructuralModel.h"
#include "Dynamics/Gimbal/GimbalActuator.h"
#include "Flight/Guidance/EngineCapability.h"
#include "Flight/Simulation/Capacities.h"
#include "Flight/Simulation/SectionLoad.h"
#include "Flight/Simulation/SurfaceActuator.h"
#include "Flight/Simulation/Tank.h"
#include "Flight/Simulation/VehicleShapes.h"
#include "Propulsion/LiquidRocketEngine/FlightEngine.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace Flight
{
namespace Simulation
{

using Dynamics::FlexibleBody::StructuralModel;
using Dynamics::Gimbal::GimbalActuator;
using Dynamics::Gimbal::GimbalAngles;
using Propulsion::LiquidRocketEngine::FlightEngine;

/// The tanks an engine draws from.
struct PropellantFeed
{
  /// Index into the tanks of the vehicle.
  int oxidizer_tank;
  int fuel_tank;
};

/// An engine and how it is mounted, as given to the builder.
template <std::floating_point Field = double>
struct EngineInstallation
{
  FlightEngine<Field> engine;
  /// From O in the undeformed vehicle, m. The thrust acts here.
  Vector3<Field> gimbal_point;
  /// None for an engine that does not turn.
  std::optional<GimbalActuator<Field>> actuator;
  /// The direction of an engine that does not turn; ignored for one that does.
  GimbalAngles<Field> fixed_angles;
  /// From the gimbal point back to the exit plane, m.
  Field exit_distance;
  /// The tanks used unless the settings of a phase ask for the landing tanks.
  PropellantFeed main_feed;
  /// Header tanks, or the main tanks again.
  PropellantFeed landing_feed;
};

enum class ControlSurfaceKind : int
{
  Flap,
  GridFin
};

/// One of the surfaces the aerodynamics know; `kind` says which member counts.
template <std::floating_point Field = double>
struct ControlSurfaceGeometry
{
  ControlSurfaceKind kind;
  Aerodynamics::FlapSurface<Field> flap;
  Aerodynamics::GridFin<Field> grid_fin;

  static ControlSurfaceGeometry from(
    const Aerodynamics::FlapSurface<Field>& flap)
  {
    ControlSurfaceGeometry geometry {};
    geometry.kind = ControlSurfaceKind::Flap;
    geometry.flap = flap;
    return geometry;
  }

  static ControlSurfaceGeometry from(
    const Aerodynamics::GridFin<Field>& grid_fin)
  {
    ControlSurfaceGeometry geometry {};
    geometry.kind = ControlSurfaceKind::GridFin;
    geometry.grid_fin = grid_fin;
    return geometry;
  }
};

/// A flap or a fin with its actuator and the section that carries it.
template <std::floating_point Field = double>
struct ControlSurface
{
  ControlSurfaceGeometry<Field> geometry;
  /// Station of the section that takes its load and carries it along, m.
  Field attachment_station;
  SurfaceActuator<Field> actuator;
};

/// A flat face, and the engines that fire through it, if any.
template <std::floating_point Field = double>
struct EndFaceInstallation
{
  Aerodynamics::EndFace<Field> face;
  /// The gimbal station of the engines whose jets leave through this face. The
  /// pressure on a base changes with their thrust.
  std::optional<Field> engine_station;
};

/// The outer surface, as given to the builder.
template <std::floating_point Field = double>
struct AerodynamicParts
{
  Aerodynamics::BodyAerodynamics<Field> body;
  /// From the tail to the nose, without overlap.
  std::vector<Aerodynamics::AerodynamicStrip<Field>> strips;
  std::vector<EndFaceInstallation<Field>> end_faces;
  std::vector<ControlSurface<Field>> surfaces;
  /// The hottest point, for the record of heating. It acts on nothing.
  std::optional<Aerodynamics::StagnationPoint<Field>> stagnation_point;
  /// K. The skin has the temperature of an insulated wall, but not more.
  Field maximum_wall_temperature;
};

/// Thrusters for attitude in coast, as a pure couple on one section. The jets
/// must be made for the control period of the phases that use them.
template <std::floating_point Field = double>
struct ReactionJets
{
  /// m.
  Field station;
  Dynamics::AttitudeControl::PulsedJets<Field> jets;
};

/// Everything a vehicle is made of. Stations are measured from O along the
/// undeformed axis, positive toward the nose.
template <std::floating_point Field, int N>
struct FlightVehicleParts
{
  /// All that is not propellant, with the shapes at its place. Every one of the
  /// N coordinates must move some mass, of these or of a slosh mass.
  std::vector<MassParticle<Field, N>> structure;
  StructuralModel<Field, N> structural_model;
  std::vector<TankParts<Field>> tanks;
  std::vector<EngineInstallation<Field>> engines;
  std::optional<AerodynamicParts<Field>> aerodynamics;
  std::optional<ReactionJets<Field>> reaction_jets;
  /// Where attitude and rate are measured, m.
  Field sensor_station;
  /// Where the bending moment is recorded, ascending, from behind the last mass
  /// to ahead of the first; or empty for no record.
  std::vector<Field> load_stations;
};

/// A section with the geometric stiffness of one kilogram on the axis there.
template <std::floating_point Field, int N>
struct EngineSection
{
  BeamSection<Field, N> section;
  /// S_ij(x), m/([eta_i][eta_j]).
  Field slope_products[N][N];
};

/// An engine in the arrangement a step reads.
template <std::floating_point Field = double>
struct InstalledEngine
{
  FlightEngine<Field> engine;
  /// False for an engine that does not turn.
  bool has_actuator;
  GimbalActuator<Field> actuator;
  GimbalAngles<Field> fixed_angles;
  /// Index into the engine sections.
  int section;
  /// From the axis to the gimbal point along y and z, m.
  Field lateral_position[2];
  Field exit_distance;
  PropellantFeed main_feed;
  PropellantFeed landing_feed;
};

/// A strip with the shapes at its middle.
template <std::floating_point Field, int N>
struct StripSection
{
  Aerodynamics::AerodynamicStrip<Field> strip;
  BeamSection<Field, N> section;
  /// Mean of v_i'' and w_i'' along the strip, 1/(m [eta_i]).
  Field curvature_y[N];
  Field curvature_z[N];
  /// The length of axis that the load ahead of this strip shortens, m. It adds
  /// up to the distance from O.
  Field compressed_length;
};

/// Index of an end face through which no engine fires.
inline constexpr int NO_ENGINE_SECTION {-1};

/// A flat face with the shapes at its station.
template <std::floating_point Field, int N>
struct EndFaceSection
{
  Aerodynamics::EndFace<Field> face;
  BeamSection<Field, N> section;
  /// The engine section that fires through the face, or NO_ENGINE_SECTION.
  int engine_section;
  /// How many strips have their middle behind the face. Its axial load goes
  /// through all of them.
  int strips_behind;
};

/// A flap or fin with the shapes where it is attached.
template <std::floating_point Field, int N>
struct SurfaceSection
{
  ControlSurfaceGeometry<Field> geometry;
  SurfaceActuator<Field> actuator;
  BeamSection<Field, N> section;
  /// How many strips have their middle behind the attachment.
  int strips_behind;
};

/// The outer surface in the arrangement a step reads.
template <std::floating_point Field, int N>
struct VehicleAerodynamics
{
  Aerodynamics::BodyAerodynamics<Field> body;
  int strip_count;
  StripSection<Field, N> strips[STRIP_CAPACITY];
  int end_face_count;
  EndFaceSection<Field, N> end_faces[END_FACE_CAPACITY];
  int surface_count;
  SurfaceSection<Field, N> surfaces[SURFACE_CAPACITY];
  bool has_stagnation_point;
  Aerodynamics::StagnationPoint<Field> stagnation_point;
  Field maximum_wall_temperature;
};

/// Where a bending moment is recorded, with the dry mass that is lumped there.
template <std::floating_point Field, int N>
struct LoadStation
{
  BeamSection<Field, N> section;
  /// kg.
  Field structure_mass;
  /// See StationMasses::rotary_inertia, kg m^2.
  Field structure_rotary_inertia;
  /// Of the structure about the axis, kg m^2. Liquid has none.
  Field structure_axial_inertia;
};

/// A vehicle ready to fly. make_flight_vehicle builds it; the fields are public
/// to be read, not to be changed one by one.
template <std::floating_point Field, int N>
requires (N >= 1)
struct FlightVehicle
{
  /// Of the structure without propellant.
  ShapeIntegrals<Field, N> structure_integrals;
  /// G of the structure without propellant, kg m/([eta_i][eta_j]).
  Field structure_geometric_stiffness[N][N];
  StructuralModel<Field, N> structural_model;
  int tank_count;
  FlightTank<Field, N> tanks[TANK_CAPACITY];
  int engine_section_count;
  EngineSection<Field, N> engine_sections[ENGINE_SECTION_CAPACITY];
  int engine_count;
  InstalledEngine<Field> engines[ENGINE_CAPACITY];
  /// For the allocation of torque. Only with engines.
  Dynamics::AttitudeControl::EngineCluster<Field> cluster;
  bool has_aerodynamics;
  VehicleAerodynamics<Field, N> aerodynamics;
  bool has_reaction_jets;
  Dynamics::AttitudeControl::PulsedJets<Field> reaction_jets;
  BeamSection<Field, N> jet_section;
  BeamSection<Field, N> sensor_section;
  int load_station_count;
  LoadStation<Field, N> load_stations[LOAD_STATION_CAPACITY];

  /// The engines that `burns` marks, added up for a guidance law: thrust in
  /// vacuum, exit area and flow at the design chamber pressure, and the range
  /// of throttle that all of them have. False, and `result` left alone, if
  /// there are none or no throttle suits them all.
  [[nodiscard]] COSMOS_HOST_DEVICE bool engine_capability(
    const bool (&burns)[ENGINE_CAPACITY],
    Guidance::EngineCapability<Field>& result) const
  {
    const Field zero {static_cast<Field>(0)};
    bool found {false};
    Guidance::EngineCapability<Field> total {zero, zero, zero, zero, zero};
    for (int i {0}; i < engine_count; ++i)
    {
      if (!burns[i])
      {
        continue;
      }
      const FlightEngine<Field>& engine {engines[i].engine};
      const auto output = Propulsion::LiquidRocketEngine::engine_output(
        engine, engine.design_chamber_pressure, zero);
      if (!found)
      {
        total.minimum_throttle = engine.minimum_throttle;
        total.maximum_throttle = engine.maximum_throttle;
        found = true;
      }
      total.vacuum_thrust += output.thrust;
      total.exit_area += engine.exit_area;
      total.mass_flow += output.mass_flow;
      total.minimum_throttle = Aerodynamics::maximum(
        total.minimum_throttle, engine.minimum_throttle);
      total.maximum_throttle = Aerodynamics::minimum(
        total.maximum_throttle, engine.maximum_throttle);
    }
    if (!found || !(total.minimum_throttle <= total.maximum_throttle))
    {
      return false;
    }
    result = total;
    return true;
  }

  /// Propellant that fills every tank to its last knot, kg.
  COSMOS_HOST_DEVICE void full_tanks(Field (&propellant)[TANK_CAPACITY]) const
  {
    for (int k {0}; k < TANK_CAPACITY; ++k)
    {
      propellant[k] =
        k < tank_count ? tanks[k].greatest_mass() : static_cast<Field>(0);
    }
  }

  /// Propellant that the engines cannot use, kg.
  COSMOS_HOST_DEVICE void dry_tanks(Field (&propellant)[TANK_CAPACITY]) const
  {
    for (int k {0}; k < TANK_CAPACITY; ++k)
    {
      propellant[k] =
        k < tank_count ? tanks[k].least_mass() : static_cast<Field>(0);
    }
  }
};

/// Checks behind make_flight_vehicle. Host only: they throw
/// std::invalid_argument.
namespace Details
{

inline void require(const bool condition, const char* const message)
{
  if (!condition)
  {
    throw std::invalid_argument(message);
  }
}

template <typename Item>
int checked_count(
  const std::vector<Item>& items,
  const int capacity,
  const char* const message)
{
  require(items.size() <= static_cast<std::size_t>(capacity), message);
  return static_cast<int>(items.size());
}

template <std::floating_point Field, int N>
BeamSection<Field, N> section_at(
  const VehicleShapes<Field, N>& shapes,
  const Field station)
{
  require(std::isfinite(station), "a station is not finite");
  BeamSection<Field, N> section;
  require(shapes.section(station, section), "no shapes at a station");
  return section;
}

/// Each slosh coordinate belongs to one slosh mass and to nothing else: no
/// particle of the structure moves with it and no structural spring holds it.
template <std::floating_point Field, int N>
void check_slosh_coordinates(const FlightVehicleParts<Field, N>& parts)
{
  constexpr const char* message {
    "a slosh coordinate is out of range or belongs to something else"};
  const Field zero {static_cast<Field>(0)};
  bool taken[N] {};
  for (const TankParts<Field>& tank : parts.tanks)
  {
    if (!tank.slosh.has_value())
    {
      continue;
    }
    for (const int coordinate : {tank.slosh->y, tank.slosh->z})
    {
      require(coordinate >= 0 && coordinate < N && !taken[coordinate], message);
      taken[coordinate] = true;
      for (int j {0}; j < N; ++j)
      {
        require(
          parts.structural_model.stiffness[coordinate][j] == zero &&
            parts.structural_model.damping[coordinate][j] == zero,
          message);
      }
      for (const MassParticle<Field, N>& particle : parts.structure)
      {
        const Vector3<Field>& shape {particle.mode_shapes[coordinate]};
        require(
          shape[0] == zero && shape[1] == zero && shape[2] == zero, message);
      }
    }
  }
}

template <std::floating_point Field, int N>
void check_load_stations(const FlightVehicleParts<Field, N>& parts)
{
  const std::vector<Field>& stations {parts.load_stations};
  if (stations.empty())
  {
    return;
  }
  require(stations.size() >= 2, "one load station is not enough");
  for (std::size_t j {1}; j < stations.size(); ++j)
  {
    require(
      stations[j] > stations[j - 1], "the load stations are out of order");
  }
  const auto covers = [&stations](const Field lower, const Field upper)
  {
    return lower >= stations.front() && upper <= stations.back();
  };
  constexpr const char* message {"some mass lies outside the load stations"};
  for (const MassParticle<Field, N>& particle : parts.structure)
  {
    require(covers(particle.position[0], particle.position[0]), message);
  }
  for (const TankParts<Field>& tank : parts.tanks)
  {
    require(
      covers(tank.base_station, tank.base_station + tank.geometry.height()),
      message);
  }
}

template <std::floating_point Field, int N>
void arrange_engines(
  const FlightVehicleParts<Field, N>& parts,
  const VehicleShapes<Field, N>& shapes,
  FlightVehicle<Field, N>& vehicle)
{
  using Dynamics::AttitudeControl::EngineMount;
  const Field zero {static_cast<Field>(0)};
  std::vector<EngineMount<Field>> mounts;
  vehicle.engine_count = 0;
  vehicle.engine_section_count = 0;
  for (const EngineInstallation<Field>& installation : parts.engines)
  {
    const Vector3<Field>& point {installation.gimbal_point};
    require(
      Dynamics::FlexibleBody::is_finite_vector(point) &&
        std::isfinite(installation.fixed_angles.pitch) &&
        std::isfinite(installation.fixed_angles.yaw),
      "an engine mount is not finite");
    require(
      installation.exit_distance >= zero &&
        std::isfinite(installation.exit_distance),
      "the exit of an engine must not lie ahead of its gimbal point");
    for (const PropellantFeed& feed :
      {installation.main_feed, installation.landing_feed})
    {
      require(
        feed.oxidizer_tank >= 0 && feed.oxidizer_tank < vehicle.tank_count &&
          feed.fuel_tank >= 0 && feed.fuel_tank < vehicle.tank_count &&
          feed.oxidizer_tank != feed.fuel_tank,
        "an engine draws from a tank that does not exist, or from one twice");
    }
    int section {0};
    while (section < vehicle.engine_section_count &&
      vehicle.engine_sections[section].section.station != point[0])
    {
      ++section;
    }
    if (section == vehicle.engine_section_count)
    {
      require(
        section < ENGINE_SECTION_CAPACITY, "too many stations with engines");
      EngineSection<Field, N>& added {vehicle.engine_sections[section]};
      added.section = section_at(shapes, point[0]);
      require(
        shapes.slope_products(point[0], added.slope_products),
        "no shapes between O and an engine");
      ++vehicle.engine_section_count;
    }
    InstalledEngine<Field>& engine {vehicle.engines[vehicle.engine_count]};
    engine.engine = installation.engine;
    engine.has_actuator = installation.actuator.has_value();
    if (installation.actuator.has_value())
    {
      engine.actuator = *installation.actuator;
      mounts.push_back(EngineMount<Field>::gimbaled(
        point, installation.actuator->angle_limit()));
    }
    else
    {
      mounts.push_back(
        EngineMount<Field>::fixed(point, installation.fixed_angles));
    }
    engine.fixed_angles = installation.fixed_angles;
    engine.section = section;
    engine.lateral_position[0] = point[1];
    engine.lateral_position[1] = point[2];
    engine.exit_distance = installation.exit_distance;
    engine.main_feed = installation.main_feed;
    engine.landing_feed = installation.landing_feed;
    ++vehicle.engine_count;
  }
  if (!mounts.empty())
  {
    vehicle.cluster =
      Dynamics::AttitudeControl::EngineCluster<Field>::make(mounts);
  }
}

template <std::floating_point Field, int N>
void arrange_aerodynamics(
  const AerodynamicParts<Field>& parts,
  const VehicleShapes<Field, N>& shapes,
  FlightVehicle<Field, N>& vehicle)
{
  const Field zero {static_cast<Field>(0)};
  const Field half {static_cast<Field>(0.5)};
  VehicleAerodynamics<Field, N>& result {vehicle.aerodynamics};
  result.body = parts.body;
  result.strip_count =
    checked_count(parts.strips, STRIP_CAPACITY, "too many strips");
  result.end_face_count =
    checked_count(parts.end_faces, END_FACE_CAPACITY, "too many end faces");
  result.surface_count = checked_count(
    parts.surfaces, SURFACE_CAPACITY, "too many control surfaces");
  require(
    parts.maximum_wall_temperature > zero &&
      std::isfinite(parts.maximum_wall_temperature),
    "the greatest temperature of the wall must be positive and finite");
  result.maximum_wall_temperature = parts.maximum_wall_temperature;
  result.has_stagnation_point = parts.stagnation_point.has_value();
  if (parts.stagnation_point.has_value())
  {
    result.stagnation_point = *parts.stagnation_point;
  }

  // Strips given by their neighbours' ends touch within rounding.
  const Field slack {static_cast<Field>(1.0e-6) * parts.body.length()};
  Field reached {zero};
  Field previous_end {zero};
  for (int k {0}; k < result.strip_count; ++k)
  {
    const Aerodynamics::AerodynamicStrip<Field>& strip {
      parts.strips[static_cast<std::size_t>(k)]};
    const Field aft_end {strip.station - half * strip.length};
    const Field forward_end {strip.station + half * strip.length};
    require(
      k == 0 || !(aft_end < previous_end - slack),
      "the strips do not run from the tail to the nose");
    previous_end = forward_end;
    const BeamSection<Field, N> aft {section_at(shapes, aft_end)};
    const BeamSection<Field, N> forward {section_at(shapes, forward_end)};
    StripSection<Field, N>& arranged {result.strips[k]};
    arranged.strip = strip;
    arranged.section = section_at(shapes, strip.station);
    for (int i {0}; i < N; ++i)
    {
      arranged.curvature_y[i] =
        (forward.slope_y[i] - aft.slope_y[i]) / strip.length;
      arranged.curvature_z[i] =
        (forward.slope_z[i] - aft.slope_z[i]) / strip.length;
    }
    arranged.compressed_length =
      Aerodynamics::maximum(forward_end - reached, zero);
    reached = Aerodynamics::maximum(reached, forward_end);
  }

  const auto strips_behind = [&parts](const Field station)
  {
    int count {0};
    for (const Aerodynamics::AerodynamicStrip<Field>& strip : parts.strips)
    {
      count += strip.station < station ? 1 : 0;
    }
    return count;
  };
  for (int k {0}; k < result.end_face_count; ++k)
  {
    const EndFaceInstallation<Field>& installation {
      parts.end_faces[static_cast<std::size_t>(k)]};
    EndFaceSection<Field, N>& arranged {result.end_faces[k]};
    arranged.face = installation.face;
    arranged.section = section_at(shapes, installation.face.station);
    arranged.engine_section = NO_ENGINE_SECTION;
    if (installation.engine_station.has_value())
    {
      for (int j {0}; j < vehicle.engine_section_count; ++j)
      {
        if (vehicle.engine_sections[j].section.station ==
          *installation.engine_station)
        {
          arranged.engine_section = j;
        }
      }
      require(
        arranged.engine_section != NO_ENGINE_SECTION,
        "an end face names a station where no engine is");
    }
    arranged.strips_behind = strips_behind(installation.face.station);
  }
  for (int k {0}; k < result.surface_count; ++k)
  {
    const ControlSurface<Field>& surface {
      parts.surfaces[static_cast<std::size_t>(k)]};
    SurfaceSection<Field, N>& arranged {result.surfaces[k]};
    arranged.geometry = surface.geometry;
    arranged.actuator = surface.actuator;
    arranged.section = section_at(shapes, surface.attachment_station);
    arranged.strips_behind = strips_behind(surface.attachment_station);
  }
}

/// The mass matrix must have an inverse from full to dry. Positive masses are
/// positive in every blend between, so the two ends are enough.
template <std::floating_point Field, int N>
void check_mass_matrix(const FlightVehicle<Field, N>& vehicle)
{
  using Factorization =
    Dynamics::FlexibleBody::MassMatrixFactorization<Field, N>;
  for (const bool full : {true, false})
  {
    ShapeIntegrals<Field, N> integrals {vehicle.structure_integrals};
    for (int k {0}; k < vehicle.tank_count; ++k)
    {
      const FlightTank<Field, N>& tank {vehicle.tanks[k]};
      integrals =
        integrals.add(tank.knots[full ? tank.knot_count - 1 : 0].integrals);
    }
    const Field straight[N] {};
    Factorization factorization;
    require(
      Factorization::factorize(
        integrals, integrals.at(straight), factorization),
      "a coordinate moves no mass, or a shape repeats a rigid motion");
  }
}

} // namespace Details

/// All of make_flight_vehicle but the check of the mass matrix. A test needs it
/// for shapes that no vehicle can use.
template <std::floating_point Field, int N>
std::unique_ptr<FlightVehicle<Field, N>> arrange_flight_vehicle(
  const FlightVehicleParts<Field, N>& parts,
  const VehicleShapes<Field, N>& shapes)
{
  using namespace Details;
  const Field zero {static_cast<Field>(0)};
  // Value-initialized: what a vehicle does not have is zero.
  auto vehicle = std::make_unique<FlightVehicle<Field, N>>();
  vehicle->tank_count =
    checked_count(parts.tanks, TANK_CAPACITY, "too many tanks");
  checked_count(parts.engines, ENGINE_CAPACITY, "too many engines");
  vehicle->load_station_count = checked_count(
    parts.load_stations, LOAD_STATION_CAPACITY, "too many load stations");
  check_slosh_coordinates(parts);
  check_load_stations(parts);

  vehicle->structure_integrals = ShapeIntegrals<Field, N>::from_particles(
    parts.structure.data(), static_cast<int>(parts.structure.size()));
  for (const MassParticle<Field, N>& particle : parts.structure)
  {
    add_slope_products_of_mass(
      particle.mass, particle.position[0], shapes,
      vehicle->structure_geometric_stiffness);
  }
  vehicle->structural_model = parts.structural_model;
  for (int k {0}; k < vehicle->tank_count; ++k)
  {
    FlightTank<Field, N>::make(
      parts.tanks[static_cast<std::size_t>(k)], k, shapes, parts.load_stations,
      vehicle->tanks[k]);
  }

  StationMasses<Field> lumped {StationMasses<Field>::zero()};
  // Inertia about the axis is shared like a mass.
  StationMasses<Field> about_axis {StationMasses<Field>::zero()};
  if (!parts.load_stations.empty())
  {
    for (const MassParticle<Field, N>& particle : parts.structure)
    {
      const Vector3<Field>& at {particle.position};
      const Field axial {particle.mass * (at[1] * at[1] + at[2] * at[2])};
      lumped.add(
        particle.mass, axial / static_cast<Field>(2), at[0],
        parts.load_stations.data(), vehicle->load_station_count);
      about_axis.add(
        axial, zero, at[0], parts.load_stations.data(),
        vehicle->load_station_count);
    }
  }
  for (int j {0}; j < vehicle->load_station_count; ++j)
  {
    LoadStation<Field, N>& station {vehicle->load_stations[j]};
    station.section = section_at(
      shapes, parts.load_stations[static_cast<std::size_t>(j)]);
    station.structure_mass = lumped.mass[j];
    station.structure_rotary_inertia = lumped.rotary_inertia[j];
    station.structure_axial_inertia = about_axis.mass[j];
  }

  arrange_engines(parts, shapes, *vehicle);
  vehicle->has_aerodynamics = parts.aerodynamics.has_value();
  if (parts.aerodynamics.has_value())
  {
    arrange_aerodynamics(*parts.aerodynamics, shapes, *vehicle);
  }
  vehicle->sensor_section = section_at(shapes, parts.sensor_station);
  vehicle->jet_section = vehicle->sensor_section;
  vehicle->has_reaction_jets = parts.reaction_jets.has_value();
  if (parts.reaction_jets.has_value())
  {
    vehicle->jet_section = section_at(shapes, parts.reaction_jets->station);
    vehicle->reaction_jets = parts.reaction_jets->jets;
  }
  return vehicle;
}

/// Checks the parts and arranges them. `shapes` gives the assumed shapes at any
/// station of the vehicle, the same ones the particles of the structure were
/// made with. Host only. Throws std::invalid_argument, whose message names what
/// does not fit.
template <std::floating_point Field, int N>
std::unique_ptr<FlightVehicle<Field, N>> make_flight_vehicle(
  const FlightVehicleParts<Field, N>& parts,
  const VehicleShapes<Field, N>& shapes)
{
  auto vehicle = arrange_flight_vehicle(parts, shapes);
  Details::check_mass_matrix(*vehicle);
  return vehicle;
}

static_assert(std::is_trivially_copyable_v<FlightVehicle<double, 3>>);
static_assert(std::is_aggregate_v<FlightVehicle<double, 3>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_FLIGHT_VEHICLE_H
