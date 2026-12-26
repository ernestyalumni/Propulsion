//------------------------------------------------------------------------------
/// \file Vehicle.h
/// \brief The full stack, the booster and the ship as flight vehicles.
///
/// Derivation: documents/derivations/StarshipConfiguration.md, section 9.
/// Rust twin: cosmos_flight::starship::vehicle.
//------------------------------------------------------------------------------
#ifndef FLIGHT_STARSHIP_VEHICLE_H
#define FLIGHT_STARSHIP_VEHICLE_H

#include "Dynamics/Gimbal/GimbalActuator.h"
#include "Dynamics/PropellantSlosh/Tank.h"
#include "Flight/Simulation/FlightVehicle.h"
#include "Flight/Simulation/Tank.h"
#include "Flight/Starship/AerodynamicShape.h"
#include "Flight/Starship/AnnularSlosh.h"
#include "Flight/Starship/Data.h"
#include "Flight/Starship/MassModel.h"
#include "Flight/Starship/Raptor.h"
#include "Flight/Starship/StarshipError.h"
#include "Flight/Starship/Structure.h"
#include "Flight/Starship/Tanks.h"
#include "Propulsion/LiquidRocketEngine/FlightEngine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <memory>
#include <numbers>
#include <optional>
#include <utility>
#include <vector>

namespace Flight
{
namespace Starship
{

using Propulsion::LiquidRocketEngine::FlightEngine;
using Simulation::EngineInstallation;
using Simulation::FlightVehicle;
using Simulation::PropellantFeed;
using Simulation::SloshCoordinates;
using Simulation::TankParts;

/// Coordinates of the full stack: two bending modes in each plane, one axial
/// mode, slosh in four tanks.
inline constexpr int STACK_COORDINATES {STRUCTURAL_COORDINATES + 8};
/// Coordinates of a stage alone, with slosh in two tanks.
inline constexpr int STAGE_COORDINATES {STRUCTURAL_COORDINATES + 4};
/// Stations at which the bending moment is recorded.
inline constexpr int LOAD_STATIONS {32};
/// Share of the booster's propellant in the loading that gives the stack its
/// shapes. A choice: section 8.3.
inline constexpr double STACK_REFERENCE_SHARE {0.6};
/// The same for a stage alone.
inline constexpr double STAGE_REFERENCE_SHARE {0.4};
/// Methane left in the booster's upper tank when it runs dry into the tube, kg.
/// A choice: slosh needs some mass.
inline constexpr double LEAST_UPPER_METHANE {1.0e3};

/// Indices of the tanks of the full stack. The booster alone has the first
/// three.
struct StackTanks
{
  static constexpr int BOOSTER_OXYGEN {0};
  /// The tank above the common dome.
  static constexpr int BOOSTER_METHANE {1};
  /// The tube through the oxygen: what is left when the tank above is empty.
  static constexpr int BOOSTER_TUBE {2};
  static constexpr int SHIP_OXYGEN {3};
  static constexpr int SHIP_METHANE {4};
};

/// Indices of the tanks of the ship alone.
struct ShipTankIndices
{
  static constexpr int OXYGEN {0};
  static constexpr int METHANE {1};
  static constexpr int OXYGEN_HEADER {2};
  static constexpr int METHANE_HEADER {3};
};

/// What one vehicle consists of.
enum class Configuration
{
  /// Booster and ship with payload and full header tanks, in the frame of the
  /// booster.
  FullStack,
  Booster,
  /// The header tanks of a ship alone are tanks of the vehicle, not part of its
  /// structure.
  Ship,
  ShipWithPayload
};

/// A vehicle with the shapes it was built on.
template <std::floating_point Field, int N>
struct ShapedVehicle
{
  std::unique_ptr<FlightVehicle<Field, N>> vehicle;
  StarshipShapes<Field, N> shapes;
};

/// The data with all that follows from them, in the frames of the stages.
template <std::floating_point Field = double>
struct Starship
{
  ShipData<Field> ship;
  BoosterData<Field> booster;
  MaterialData<Field> materials;
  UnpublishedData<Field> unpublished;
  ShipTanks<Field> ship_tanks;
  BoosterTanks<Field> booster_tanks;
  FlightEngine<Field> sea_level_engine;
  FlightEngine<Field> vacuum_engine;
  /// Without propellant and payload.
  StageMassModel<Field> ship_structure;
  StageMassModel<Field> booster_structure;

  /// \throws std::invalid_argument, a StarshipException where the data
  ///   contradict each other.
  static Starship make(
    const ShipData<Field>& ship,
    const BoosterData<Field>& booster,
    const MaterialData<Field>& materials,
    const UnpublishedData<Field>& unpublished)
  {
    const Field lag {unpublished.throttle_time_constant};
    return Starship {
      ship,
      booster,
      materials,
      unpublished,
      ShipTanks<Field>::make(ship, materials),
      BoosterTanks<Field>::make(booster, materials),
      raptor_flight_engine(RaptorData<Field>::sea_level(), lag),
      raptor_flight_engine(RaptorData<Field>::vacuum(), lag),
      ship_mass_model(ship, materials),
      booster_mass_model(booster, materials)};
  }

  /// Version 3 with UnpublishedData::estimates().
  static Starship version_3()
  {
    return make(
      ShipData<Field>::version_3(),
      BoosterData<Field>::version_3(),
      MaterialData<Field>::published(),
      UnpublishedData<Field>::estimates());
  }

  /// All main tanks as at lift-off.
  MainPropellant<Field> full_propellant() const
  {
    return MainPropellant<Field> {
      booster_tanks.oxygen_mass,
      booster_tanks.methane.propellant_mass + booster_tanks.tube_mass,
      ship_tanks.oxygen.propellant_mass,
      ship_tanks.methane.propellant_mass};
  }

  /// Oxygen and methane of the booster when it separates, the residuals
  /// included, kg.
  std::array<Field, 2> return_propellant() const
  {
    const std::array<Field, 2> kept {split_propellant(
      booster.return_propellant_mass,
      RaptorData<Field>::sea_level().mixture_ratio)};
    return {
      kept[0] + booster.residual_masses[0],
      kept[1] + booster.residual_masses[1]};
  }

  /// Where the ship's origin is in the frame of the stack, m.
  Field ship_origin() const
  {
    return Flight::Starship::ship_origin(booster, ship);
  }

  /// All that is not propellant of a tank of the vehicle.
  StageMassModel<Field> structure(const Configuration configuration) const
  {
    using Model = StageMassModel<Field>;
    switch (configuration)
    {
      case Configuration::Booster:
        return booster_structure;
      case Configuration::Ship:
        return ship_structure;
      case Configuration::ShipWithPayload:
        return joined(
          std::vector<Model> {ship_structure, payload_mass_model(ship)});
      case Configuration::FullStack:
        break;
    }
    const Field origin {ship_origin()};
    return joined(std::vector<Model> {
      booster_structure,
      ship_structure.moved_forward(origin),
      payload_mass_model(ship).moved_forward(origin),
      header_propellant_mass_model(ship_tanks).moved_forward(origin)});
  }

  /// The liquid columns of the tanks in the order of the vehicle's tanks.
  /// \throws std::invalid_argument.
  std::vector<TankColumn<Field>> columns(
    const Configuration configuration,
    const MainPropellant<Field>& propellant) const
  {
    std::vector<TankColumn<Field>> result;
    if (!is_ship(configuration))
    {
      for (const TankColumn<Field>& column :
        booster_columns(booster_tanks, materials, propellant))
      {
        result.push_back(column);
      }
    }
    if (configuration != Configuration::Booster)
    {
      const Field distance {configuration == Configuration::FullStack ?
        ship_origin() : static_cast<Field>(0)};
      for (const TankColumn<Field>& column :
        ship_columns(ship_tanks, materials, propellant, distance))
      {
        result.push_back(column);
      }
    }
    return result;
  }

  /// The vehicle as a beam in one loading, the ship's header tanks full.
  /// \throws std::invalid_argument.
  VehicleBeam<Field> beam(
    const Configuration configuration,
    const MainPropellant<Field>& propellant) const
  {
    StageMassModel<Field> model {structure(configuration)};
    if (is_ship(configuration))
    {
      for (const Part<Field>& part :
        header_propellant_mass_model(ship_tanks).parts)
      {
        model.parts.push_back(part);
      }
    }
    std::vector<LiquidColumn<Field>> filled;
    for (const TankColumn<Field>& column : columns(configuration, propellant))
    {
      if (column.has_value())
      {
        filled.push_back(*column);
      }
    }
    return vehicle_beam(
      model, materials, unpublished.stiffness_factor, std::move(filled));
  }

  /// The loading whose modes become the assumed shapes of a vehicle: for the
  /// stack the booster 60 % full, for a stage alone 40 % of what it has when it
  /// begins to fly alone. Section 8.3 compares others.
  MainPropellant<Field> reference_propellant(
    const Configuration configuration) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field alone {static_cast<Field>(STAGE_REFERENCE_SHARE)};
    MainPropellant<Field> propellant {full_propellant()};
    if (configuration == Configuration::FullStack)
    {
      const Field share {static_cast<Field>(STACK_REFERENCE_SHARE)};
      propellant.booster_oxygen = share * propellant.booster_oxygen;
      propellant.booster_methane = share * propellant.booster_methane;
      return propellant;
    }
    if (configuration == Configuration::Booster)
    {
      const std::array<Field, 2> kept {return_propellant()};
      return MainPropellant<Field> {
        alone * kept[0], alone * kept[1], zero, zero};
    }
    return MainPropellant<Field> {
      zero, zero, alone * propellant.ship_oxygen,
      alone * propellant.ship_methane};
  }

  /// Both stages with payload.
  ///
  /// The main feed draws methane from the tank above the common dome, the
  /// landing feed from the tube below it. In an ascent that keeps the return
  /// propellant the upper tank runs dry before cut-off: end the phase there and
  /// go on with the landing feed (section 9.1).
  /// \throws std::invalid_argument.
  ShapedVehicle<Field, STACK_COORDINATES> full_stack() const
  {
    std::vector<TankParts<Field>> tanks {booster_tank_parts()};
    for (const TankParts<Field>& tank :
      ship_tank_parts(ship_origin(), STRUCTURAL_COORDINATES + 4))
    {
      tanks.push_back(tank);
    }
    return assembled<STACK_COORDINATES>(
      Configuration::FullStack, std::move(tanks), booster_engines(),
      stack_aerodynamics(booster, ship, unpublished),
      booster.station(unpublished.booster_sensor_height));
  }

  /// The booster without the ship.
  /// \throws std::invalid_argument.
  ShapedVehicle<Field, STAGE_COORDINATES> booster_alone() const
  {
    return assembled<STAGE_COORDINATES>(
      Configuration::Booster, booster_tank_parts(), booster_engines(),
      booster_aerodynamics(booster, unpublished),
      booster.station(unpublished.booster_sensor_height));
  }

  /// The ship without the booster. Engines draw from the main tanks, and from
  /// the header tanks when the landing feed is asked for.
  /// \throws std::invalid_argument.
  ShapedVehicle<Field, STAGE_COORDINATES> ship_alone(
    const bool with_payload) const
  {
    const Field zero {static_cast<Field>(0)};
    std::vector<TankParts<Field>> tanks {
      ship_tank_parts(zero, STRUCTURAL_COORDINATES)};
    for (const bool is_oxygen : {true, false})
    {
      const HeaderTank<Field>& header {
        is_oxygen ? ship_tanks.oxygen_header : ship_tanks.methane_header};
      tanks.push_back(tank_parts(
        Dynamics::PropellantSlosh::make_tank_geometry(
          header.radius, header.radius, zero, header.radius),
        header.station - header.radius, is_oxygen, std::nullopt, zero,
        header.propellant_mass));
    }
    constexpr PropellantFeed main_feed {
      ShipTankIndices::OXYGEN, ShipTankIndices::METHANE};
    constexpr PropellantFeed landing_feed {
      ShipTankIndices::OXYGEN_HEADER, ShipTankIndices::METHANE_HEADER};
    std::vector<EngineInstallation<Field>> engines;
    add_installations(
      ship.sea_level_engines, sea_level_engine, ship.gimbal_plane_height,
      main_feed, landing_feed, engines);
    add_installations(
      ship.vacuum_engines, vacuum_engine, ship.gimbal_plane_height, main_feed,
      landing_feed, engines);
    return assembled<STAGE_COORDINATES>(
      with_payload ? Configuration::ShipWithPayload : Configuration::Ship,
      std::move(tanks), std::move(engines),
      ship_aerodynamics(ship, unpublished),
      ship.station(unpublished.ship_sensor_height));
  }

  private:

    static bool is_ship(const Configuration configuration)
    {
      return configuration == Configuration::Ship ||
        configuration == Configuration::ShipWithPayload;
    }

    template <std::size_t COUNT>
    void add_installations(
      const std::array<EnginePlace<Field>, COUNT>& places,
      const FlightEngine<Field>& engine,
      const Field gimbal_plane_height,
      const PropellantFeed& main_feed,
      const PropellantFeed& landing_feed,
      std::vector<EngineInstallation<Field>>& engines) const
    {
      const Field zero {static_cast<Field>(0)};
      const auto actuator = Dynamics::Gimbal::GimbalActuator<Field>::make(
        unpublished.gimbal_natural_frequency,
        unpublished.gimbal_damping_ratio,
        unpublished.gimbal_angle_limit,
        unpublished.gimbal_rate_limit);
      for (const EnginePlace<Field>& place : places)
      {
        const std::array<Field, 2> lateral {
          lateral_position(place.radius, place.azimuth)};
        engines.push_back(EngineInstallation<Field> {
          engine,
          Vector3<Field> {{zero, lateral[0], lateral[1]}},
          place.gimballed ? std::optional {actuator} : std::nullopt,
          Dynamics::Gimbal::GimbalAngles<Field> {zero, zero},
          gimbal_plane_height - place.exit_height,
          main_feed,
          landing_feed});
      }
    }

    std::vector<EngineInstallation<Field>> booster_engines() const
    {
      std::vector<EngineInstallation<Field>> engines;
      add_installations(
        booster.engines, sea_level_engine, booster.gimbal_plane_height,
        {StackTanks::BOOSTER_OXYGEN, StackTanks::BOOSTER_METHANE},
        {StackTanks::BOOSTER_OXYGEN, StackTanks::BOOSTER_TUBE}, engines);
      return engines;
    }

    /// Twelve knots at equal steps of mass from `least` to `greatest`, kg.
    TankParts<Field> tank_parts(
      const Dynamics::PropellantSlosh::TankGeometry<Field>& geometry,
      const Field base_station,
      const bool is_oxygen,
      const std::optional<SloshCoordinates>& slosh,
      const Field least,
      const Field greatest) const
    {
      TankParts<Field> parts {
        geometry,
        base_station,
        is_oxygen ? materials.oxygen_density : materials.methane_density,
        is_oxygen ? materials.oxygen_kinematic_viscosity :
          materials.methane_kinematic_viscosity,
        is_oxygen ? materials.oxygen_surface_tension :
          materials.methane_surface_tension,
        slosh,
        {}};
      constexpr int count {Simulation::TANK_KNOT_CAPACITY};
      for (int i {0}; i < count; ++i)
      {
        const Field share {
          static_cast<Field>(i) / static_cast<Field>(count - 1)};
        parts.knots.push_back({
          least + share * (greatest - least),
          unpublished.slosh_damping_ratio});
      }
      return parts;
    }

    /// Oxygen, methane above the common dome and methane in the tube.
    std::vector<TankParts<Field>> booster_tank_parts() const
    {
      using Dynamics::PropellantSlosh::make_upright_cylinder;
      constexpr int first {STRUCTURAL_COORDINATES};
      const Field inner {booster_tanks.oxygen_radii[0]};
      const Field outer {booster_tanks.oxygen_radii[1]};
      // A cylinder with the cross-section of the ring: correct_for_the_tube
      // makes the wave right.
      const Field same_area {std::sqrt(outer * outer - inner * inner)};
      return {
        tank_parts(
          make_upright_cylinder(same_area, booster_tanks.oxygen_height),
          booster_tanks.bottom_station, true,
          SloshCoordinates {first, first + 1}, booster.residual_masses[0],
          booster_tanks.oxygen_mass),
        tank_parts(
          booster_tanks.methane.geometry, booster_tanks.methane.bottom_station,
          false, SloshCoordinates {first + 2, first + 3},
          static_cast<Field>(LEAST_UPPER_METHANE),
          booster_tanks.methane.propellant_mass),
        tank_parts(
          make_upright_cylinder(inner, booster_tanks.tube_length),
          booster_tanks.bottom_station, false, std::nullopt,
          booster.residual_masses[1], booster_tanks.tube_mass)};
    }

    /// Oxygen and methane of the main tanks; `first` is the first coordinate of
    /// their slosh.
    std::vector<TankParts<Field>> ship_tank_parts(
      const Field distance,
      const int first) const
    {
      return {
        tank_parts(
          ship_tanks.oxygen.geometry,
          ship_tanks.oxygen.bottom_station + distance, true,
          SloshCoordinates {first, first + 1}, ship.residual_masses[0],
          ship_tanks.oxygen.propellant_mass),
        tank_parts(
          ship_tanks.methane.geometry,
          ship_tanks.methane.bottom_station + distance, false,
          SloshCoordinates {first + 2, first + 3}, ship.residual_masses[1],
          ship_tanks.methane.propellant_mass)};
    }

    template <int N>
    ShapedVehicle<Field, N> assembled(
      const Configuration configuration,
      std::vector<TankParts<Field>> tanks,
      std::vector<EngineInstallation<Field>> engines,
      AerodynamicParts<Field> aerodynamics,
      const Field sensor_station) const
    {
      const Field zero {static_cast<Field>(0)};
      const MainPropellant<Field> reference {
        reference_propellant(configuration)};
      StarshipShapes<Field, N> shapes {
        beam(configuration, reference), columns(configuration, reference)};
      const auto section_at = [&shapes](const Field station)
      {
        BeamSection<Field, N> section;
        return shapes.section(station, section) ?
          std::optional {section} : std::nullopt;
      };
      Field damping[N] {};
      for (int i {0}; i < STRUCTURAL_COORDINATES; ++i)
      {
        damping[i] = unpublished.structural_damping_ratio;
      }
      Simulation::FlightVehicleParts<Field, N> parts {
        structure(configuration).template particles<N>(section_at),
        shapes.basis().structural_model(damping),
        std::move(tanks),
        std::move(engines),
        std::move(aerodynamics),
        std::nullopt,
        sensor_station,
        {}};
      // From behind the engines to the tip.
      Field first {zero};
      for (const MassParticle<Field, N>& particle : parts.structure)
      {
        first = std::min(first, particle.position[0]);
      }
      const Field last {shapes.forward_station()};
      for (int i {0}; i < LOAD_STATIONS; ++i)
      {
        const Field share {static_cast<Field>(
          static_cast<double>(i) / (LOAD_STATIONS - 1))};
        parts.load_stations.push_back(first + share * (last - first));
      }
      std::unique_ptr<FlightVehicle<Field, N>> vehicle {
        Simulation::make_flight_vehicle(parts, shapes)};
      if (!is_ship(configuration))
      {
        correct_for_the_tube(*vehicle);
      }
      return ShapedVehicle<Field, N> {std::move(vehicle), std::move(shapes)};
    }

    /// Gives the spring and the dampers of the booster's oxygen the wave of a
    /// ring instead of that of the cylinder in the table: equation (6.8). The
    /// slosh mass of the two differs by 4 % and stays.
    template <int N>
    void correct_for_the_tube(FlightVehicle<Field, N>& vehicle) const
    {
      const Field inner {booster_tanks.oxygen_radii[0]};
      const Field outer {booster_tanks.oxygen_radii[1]};
      const AnnularSlosh<Field> ring {AnnularSlosh<Field>::make(inner, outer)};
      const Field area {
        std::numbers::pi_v<Field> * (outer * outer - inner * inner)};
      Simulation::FlightTank<Field, N>& tank {
        vehicle.tanks[StackTanks::BOOSTER_OXYGEN]};
      for (int k {0}; k < tank.knot_count; ++k)
      {
        Simulation::TankKnot<Field, N>& knot {tank.knots[k]};
        const Field depth {knot.mass / materials.oxygen_density / area};
        const Field in_table {
          knot.slosh_stiffness_per_acceleration / knot.slosh_mass};
        const Field ratio {
          ring.frequency_squared_per_acceleration(depth) / in_table};
        knot.slosh_stiffness_per_acceleration *= ratio;
        knot.viscous_damping *= std::sqrt(ratio);
        knot.baffle_damping *= std::sqrt(ratio);
      }
    }
};

} // namespace Starship
} // namespace Flight

#endif // FLIGHT_STARSHIP_VEHICLE_H
