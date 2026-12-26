//------------------------------------------------------------------------------
/// \file Data.h
/// \brief What is known about Starship and Super Heavy, version 3 (Flights 12
///   to 16, 2026), as plain data.
///
/// Heights are counted as the sources count them: for the ship from the lower
/// edge of its skirt, for the booster from the exits of its outer nozzles. The
/// stations of the body frame, whose origin is the gimbal plane, follow from
/// gimbal_plane_height. Azimuths count from the windward side,
/// counterclockwise seen from above.
///
/// Section 1 of documents/derivations/StarshipConfiguration.md names the source
/// of every value and says how firm it is; its section 12 says what hangs on
/// the estimates. Sizes marked GH-DIM are from "Starship and Super Heavy
/// dimensions", github.com/spacecraft-models/starship, CC BY-SA 4.0.
///
/// Rust twin: cosmos_flight::starship::data.
//------------------------------------------------------------------------------
#ifndef FLIGHT_STARSHIP_DATA_H
#define FLIGHT_STARSHIP_DATA_H

#include <array>
#include <concepts>
#include <cstddef>
#include <numbers>

namespace Flight
{
namespace Starship
{

/// One tonne-force, N.
inline constexpr double TONNE_FORCE {9806.65};
/// m/s^2.
inline constexpr double STANDARD_GRAVITY {9.80665};
/// Of the U.S. Standard Atmosphere, Pa.
inline constexpr double SEA_LEVEL_PRESSURE {101'325.0};

/// rad.
constexpr double from_degrees(const double angle)
{
  return angle * (std::numbers::pi / 180.0);
}

/// A Raptor by its published numbers and the two that thermochemistry adds.
template <std::floating_point Field = double>
struct RaptorData
{
  /// In vacuum at full throttle, N.
  Field vacuum_thrust;
  /// Delivered in vacuum, s.
  Field vacuum_specific_impulse;
  /// Of the nozzle, m.
  Field exit_diameter;
  /// At full throttle, Pa.
  Field chamber_pressure;
  /// Oxygen over methane, by mass.
  Field mixture_ratio;
  /// c* of the liquids burnt to equilibrium at chamber_pressure, m/s.
  Field ideal_characteristic_velocity;
  /// Delivered over ideal c*.
  Field characteristic_velocity_efficiency;
  /// C_F in vacuum of the expansion in equilibrium to the area ratio of the
  /// nozzle.
  Field ideal_vacuum_thrust_coefficient;
  /// Fraction of chamber_pressure.
  Field minimum_throttle;
  /// With what the vehicle adds for it, kg.
  Field installed_mass;
  /// From the exit to the top plate, about which a gimballed engine turns, m.
  Field mount_height;
  /// From the exit to the centre of mass, m.
  Field center_of_mass_height;

  /// Raptor 3 for sea level.
  static RaptorData sea_level()
  {
    const auto f = [](const double x) { return static_cast<Field>(x); };
    return RaptorData {
      // Official: 250 tf at sea level [SX-VEHICLE], and the pressure of the air
      // on the exit area.
      f(250.0 * TONNE_FORCE + SEA_LEVEL_PRESSURE * 1.327'323),
      f(350.0),     // official [X-R3SPEC], read as in vacuum: section 3.2
      f(1.3),       // official [SX-VEHICLE]
      f(326.5e5),   // from 350 bar with 269 tf [X-350BAR]: section 3.1
      f(3.6),       // official [FAA-PEA2022]
      f(1850.0),    // equilibrium, section 3.3
      f(0.986),     // official for the engine of 2019 [NASA-EA2019]
      f(1.9391),    // equilibrium, section 3.3
      f(0.431),     // 40 % of the thrust at sea level [X-THROTTLE]
      f(1720.0),    // official [X-R3SPEC]
      f(2.58),      // measured [GH-DIM]
      f(1.6)};      // ESTIMATE
  }

  /// Raptor 3 Vacuum.
  static RaptorData vacuum()
  {
    const auto f = [](const double x) { return static_cast<Field>(x); };
    return RaptorData {
      f(275.0 * TONNE_FORCE),  // official [SX-VEHICLE]
      f(375.0),     // ESTIMATE between 365 and 380 s: section 3.4
      f(2.3),       // official [SX-VEHICLE]
      f(317.8e5),   // ESTIMATE: the throat of the sea-level engine
      f(3.6),
      f(1849.5),
      f(0.986),
      f(2.0484),
      f(0.4),       // official for 2020 [X-THROTTLE]
      f(1720.0),    // ESTIMATE: that of the sea-level engine
      f(4.1),       // ESTIMATE
      f(2.6)};      // ESTIMATE
  }
};

/// Where an engine sits.
template <std::floating_point Field = double>
struct EnginePlace
{
  /// Of the nozzle exit, in the heights of its stage, m.
  Field exit_height;
  /// From the axis of the vehicle, m.
  Field radius;
  /// rad.
  Field azimuth;
  bool gimballed;
};

/// A pair of flaps, mirror images in the plane of symmetry. The one described
/// is on the -y side, at an azimuth below 180 degrees.
template <std::floating_point Field = double>
struct FlapData
{
  /// Of one flap, m^2.
  Field area;
  /// From the hinge to the outer edge, m.
  Field reach;
  /// Height and radius of the aft end of the hinge, m.
  std::array<Field, 2> hinge_aft;
  /// Height and radius of the forward end of the hinge, m.
  std::array<Field, 2> hinge_forward;
  /// rad.
  Field hinge_azimuth;
  /// Of the direction in which the extended flap points, rad.
  Field plane_azimuth;
  /// Height and radius of the centroid of the extended flap, m.
  std::array<Field, 2> centroid;
  /// Largest folding toward the leeward side, rad. Zero is extended.
  Field largest_deflection;
  /// Of one flap, kg.
  Field mass;
};

template <std::floating_point Field = double>
struct ShipData
{
  /// Of the hull, m.
  Field radius;
  /// From the skirt edge to the tip, m.
  Field length;
  /// Of the ogive, m.
  Field nose_length;
  /// Of the engines' top plates over the skirt edge, m.
  Field gimbal_plane_height;
  /// Of the edge of the methane tank's upper dome, m.
  Field forward_dome_height;
  /// Where the payload bay begins, m.
  Field payload_bay_height;
  /// Depth of a dome from its edge, m.
  Field dome_depth;
  /// Both liquids, all tanks, kg.
  Field propellant_mass;
  /// Both liquids in the header tanks, kg.
  Field header_propellant_mass;
  /// m^3.
  Field oxygen_header_volume;
  /// m^3.
  Field methane_header_volume;
  /// Of oxygen and methane that stay in the main tanks, kg.
  std::array<Field, 2> residual_masses;
  /// Share of a main tank left free at lift-off.
  Field ullage_fraction;
  /// Without propellant and payload, kg.
  Field dry_mass;
  /// Design payload, kg.
  Field payload_mass;
  /// On the windward side, kg.
  Field heat_shield_mass;
  /// Azimuth to which the tiles reach on either side, rad.
  Field heat_shield_half_angle;
  std::array<EnginePlace<Field>, 3> sea_level_engines;
  std::array<EnginePlace<Field>, 3> vacuum_engines;
  FlapData<Field> forward_flaps;
  FlapData<Field> aft_flaps;

  static ShipData version_3()
  {
    const auto f = [](const double x) { return static_cast<Field>(x); };
    const auto degrees = [](const double angle)
    {
      return static_cast<Field>(from_degrees(angle));
    };
    ShipData ship {};
    ship.radius = f(4.5);                   // official [SX-VEHICLE]
    ship.length = f(52.1);                  // 52 m official; [GH-DIM]
    ship.nose_length = f(13.7);             // measured [GH-DIM]
    ship.gimbal_plane_height = f(2.58);     // ESTIMATE, +0.6/-0.2 m
    ship.forward_dome_height = f(31.4);     // ESTIMATE, 0.4 m either way
    ship.payload_bay_height = f(32.9);      // measured [GH-DIM]
    ship.dome_depth = f(2.25);              // ESTIMATE [RW-TANKS]
    ship.propellant_mass = f(1.6e6);        // official [SX-VEHICLE]
    ship.header_propellant_mass = f(30'650.0);  // official [FAA-EA2024, p. 13]
    ship.oxygen_header_volume = f(19.0);    // published estimate [DLR-2022]
    ship.methane_header_volume = f(17.0);   // the same
    ship.residual_masses = {f(10.0e3), f(4.0e3)};  // official [FAA-WR2023A]
    ship.ullage_fraction = f(0.03);         // ESTIMATE, section 4.1
    ship.dry_mass = f(126.0e3);             // published estimate [DLR-2025]
    ship.payload_mass = f(100.0e3);         // official [SX-VEHICLE]
    ship.heat_shield_mass = f(10.4e3);      // published estimate [DLR-2025]
    ship.heat_shield_half_angle = degrees(105.0);  // photographs [GH-DIM]
    for (int i {0}; i < 3; ++i)
    {
      const auto k = static_cast<std::size_t>(i);
      // Count and gimbals official, places ESTIMATES.
      ship.sea_level_engines[k] = EnginePlace<Field> {
        f(0.0), f(1.1), degrees(120.0 * i), true};
      ship.vacuum_engines[k] = EnginePlace<Field> {
        f(0.0), f(3.2), degrees(60.0 + 120.0 * i), false};
    }
    // Outlines measured [GH-DIM]; largest deflections and masses ESTIMATES.
    ship.forward_flaps = FlapData<Field> {
      f(15.1),
      f(3.7),
      {f(43.3), f(4.0)},
      {f(48.6), f(2.2)},
      degrees(98.0),
      degrees(112.0),
      {f(44.9), f(5.2)},
      degrees(80.0),
      f(910.0)};
    ship.aft_flaps = FlapData<Field> {
      f(42.0),
      f(3.85),
      {f(0.75), f(4.5)},
      {f(15.0), f(4.5)},
      degrees(90.0),
      degrees(90.0),
      {f(6.5), f(6.2)},
      degrees(80.0),
      f(2520.0)};
    return ship;
  }

  /// In the frame of the ship, whose origin is its gimbal plane, m.
  Field station(const Field height) const
  {
    return height - gimbal_plane_height;
  }
};

template <std::floating_point Field = double>
struct GridFinData
{
  /// Seen along the cells, m^2.
  Field area;
  /// Of the middle, m.
  Field height;
  /// Of the middle from the axis of the vehicle, m.
  Field radius;
  /// rad.
  Field azimuth;
  /// Either way, rad.
  Field largest_deflection;
  /// kg.
  Field mass;
};

template <std::floating_point Field = double>
struct BoosterData
{
  /// Of the hull, m.
  Field radius;
  /// Of the lower edge of the skirt, m.
  Field skirt_height;
  /// Of the plate that carries the engines and closes the oxygen tank, m.
  Field thrust_plate_height;
  /// Mean height of the points about which the thirteen inner engines turn, m.
  /// The origin of the body frame of the booster and of the full stack.
  Field gimbal_plane_height;
  /// Of the edge of the methane tank's upper dome, where the wall ends, m.
  Field wall_top_height;
  /// Of the top of the truss, on which the ship stands, m.
  Field truss_top_height;
  /// Depth of the common dome from its edge, m.
  Field common_dome_depth;
  /// Height of the upper dome over its edge, m.
  Field forward_dome_depth;
  /// Of the tube that leads methane through the oxygen tank, m.
  Field transfer_tube_radius;
  /// Both liquids, kg.
  Field propellant_mass;
  /// Of oxygen and methane that stay in the tanks, kg.
  std::array<Field, 2> residual_masses;
  /// Kept for the way back, kg.
  Field return_propellant_mass;
  /// With the truss, without propellant, kg.
  Field dry_mass;
  /// Of the truss, kg.
  Field truss_mass;
  /// Of the three engines around the axis, the ten around them and the twenty
  /// that do not gimbal.
  std::array<EnginePlace<Field>, 33> engines;
  std::array<GridFinData<Field>, 3> grid_fins;

  static BoosterData version_3()
  {
    const auto f = [](const double x) { return static_cast<Field>(x); };
    const auto degrees = [](const double angle)
    {
      return static_cast<Field>(from_degrees(angle));
    };
    BoosterData booster {};
    booster.radius = f(4.5);              // official [SX-VEHICLE]
    booster.skirt_height = f(2.75);       // measured [GH-DIM]
    booster.thrust_plate_height = f(2.7); // ESTIMATE between 2.8 and 2.5 m
    // Top plates 2.58 m over exits at -0.2 m (ten) and -0.5 m (three).
    booster.gimbal_plane_height =
      f(2.58 - (10.0 * 0.2 + 3.0 * 0.5) / 13.0);
    booster.wall_top_height = f(69.3);    // measured [GH-DIM], 0.3 m
    booster.truss_top_height = f(72.3);   // 72 m official; [GH-DIM]
    booster.common_dome_depth = f(2.25);  // ESTIMATE
    booster.forward_dome_depth = f(1.9);  // measured [GH-DIM], 0.3 m
    booster.transfer_tube_radius = f(1.5);  // reported [GH-DIM]
    booster.propellant_mass = f(3.65e6);  // official [SX-VEHICLE]
    booster.residual_masses = {f(22.0e3), f(14.0e3)};  // [FAA-EIS39A-C2]
    booster.return_propellant_mass = f(330.0e3);  // ESTIMATE, section 9.3
    booster.dry_mass = f(319.0e3);        // published estimate [DLR-2025]
    booster.truss_mass = f(9.0e3);        // ESTIMATE [FAA-WR2023B]
    // Count and gimbals official; places measured [GH-DIM], 0.1 m, 3 degrees.
    constexpr double centre_azimuths[] {0.0, 108.0, 252.0};
    for (int i {0}; i < 33; ++i)
    {
      const double exit_height {i < 3 ? -0.5 : (i < 13 ? -0.2 : 0.0)};
      const double radius {i < 3 ? 1.1 : (i < 13 ? 2.5 : 4.4)};
      const double azimuth {i < 3 ? centre_azimuths[i] :
        (i < 13 ? 18.0 + 36.0 * (i - 3) : 9.0 + 18.0 * (i - 13))};
      booster.engines[static_cast<std::size_t>(i)] = EnginePlace<Field> {
        f(exit_height), f(radius), degrees(azimuth), i < 13};
    }
    // Measured [GH-DIM]; travel and mass ESTIMATES.
    constexpr double fin_azimuths[] {0.0, 90.0, 270.0};
    for (std::size_t i {0}; i < 3; ++i)
    {
      booster.grid_fins[i] = GridFinData<Field> {
        f(11.7),
        f(65.35),
        f(6.8),
        degrees(fin_azimuths[i]),
        degrees(45.0),
        f(4.5e3)};
    }
    return booster;
  }

  /// In the frame of the booster and of the stack, m.
  Field station(const Field height) const
  {
    return height - gimbal_plane_height;
  }
};

/// Steel and propellants.
template <std::floating_point Field = double>
struct MaterialData
{
  /// Of the hull and domes, m.
  Field wall_thickness;
  /// kg/m^3.
  Field steel_density;
  /// Of the walls of filled tanks, Pa.
  Field cold_youngs_modulus;
  /// Of everything else, Pa.
  Field warm_youngs_modulus;
  Field poisson_ratio;
  /// kg/m^3.
  Field oxygen_density;
  /// kg/m^3.
  Field methane_density;
  /// rho c^2, Pa.
  Field oxygen_bulk_modulus;
  /// rho c^2, Pa.
  Field methane_bulk_modulus;
  /// m^2/s.
  Field oxygen_kinematic_viscosity;
  /// m^2/s.
  Field methane_kinematic_viscosity;
  /// N/m.
  Field oxygen_surface_tension;
  /// N/m.
  Field methane_surface_tension;

  /// 304L steel and subcooled liquids: section 1.3.
  static MaterialData published()
  {
    const auto f = [](const double x) { return static_cast<Field>(x); };
    return MaterialData {
      f(3.97e-3),  // reported [WP-SHIP]
      f(7900.0),   // assumed; a ring of 1.83 m then has the reported 1622 kg
      f(214.1e9),  // [NIST-304] at 90 K
      f(199.5e9),  // the same at 293 K
      f(0.3),      // assumed
      f(1237.8),   // CoolProp 8.1.0 at 6 bar and 70 K, as all of oxygen
      f(446.1),    // the same at 95 K, as all of methane
      f(1.412e9),
      f(1.008e9),
      f(3.02e-7),
      f(4.03e-7),
      f(0.0184),
      f(0.0162)};
  }
};

/// What nobody has published and geometry does not give: one struct, so that a
/// study can vary it. All ESTIMATES; reasons in sections 1.4 and 12.
template <std::floating_point Field = double>
struct UnpublishedData
{
  /// Bending, shear and axial stiffness of hull and truss over those of the
  /// bare skin. One leaves the stringers out: a lower bound.
  Field stiffness_factor;
  /// Of every structural mode.
  Field structural_damping_ratio;
  /// Height in the ship at which it measures its attitude, m.
  Field ship_sensor_height;
  /// Height in the booster at which the booster and the stack measure their
  /// attitude, m.
  Field booster_sensor_height;
  /// Of the first slosh mode in every main tank, with baffles.
  Field slosh_damping_ratio;
  /// First-order lag of the chamber pressure, s.
  Field throttle_time_constant;
  /// Of the closed loop of a gimbal actuator, rad/s.
  Field gimbal_natural_frequency;
  Field gimbal_damping_ratio;
  /// Reported, not estimated [EDA-R1R2], rad.
  Field gimbal_angle_limit;
  /// rad/s.
  Field gimbal_rate_limit;
  /// First-order lag of a flap or grid fin behind its command, s.
  Field surface_time_constant;
  /// rad/s.
  Field surface_rate_limit;
  /// Hottest skin, K. Rarefied flow and friction feel it.
  Field maximum_wall_temperature;

  /// Values to begin a study with.
  static UnpublishedData estimates()
  {
    const auto f = [](const double x) { return static_cast<Field>(x); };
    return UnpublishedData {
      f(1.0),
      f(0.005),
      f(33.0),
      f(60.0),
      f(0.01),
      f(0.2),
      f(30.0),
      f(0.7),
      f(from_degrees(15.0)),
      f(from_degrees(20.0)),
      f(0.2),
      f(from_degrees(20.0)),
      f(1200.0)};
  }
};

/// Attitude gains and the low-pass filter on the commanded deflection for one
/// phase of flight. SpaceX has published none: these are designed here,
/// section 10.4.
template <std::floating_point Field = double>
struct ControlData
{
  /// Of the rigid vehicle in the closed loop, rad/s.
  Field natural_frequency;
  Field damping_ratio;
  /// rad/s.
  Field low_pass_frequency;
  Field low_pass_damping;

  static ControlData from_numbers(
    const double natural_frequency,
    const double damping_ratio,
    const double low_pass_frequency,
    const double low_pass_damping)
  {
    return ControlData {
      static_cast<Field>(natural_frequency),
      static_cast<Field>(damping_ratio),
      static_cast<Field>(low_pass_frequency),
      static_cast<Field>(low_pass_damping)};
  }

  /// The corner lies below the first bending mode, which the filter turns by
  /// half a turn.
  static ControlData stack_at_lift_off()
  {
    return from_numbers(0.3, 0.72, 1.5, 0.43);
  }

  /// Where the air turns the stack over.
  static ControlData stack_at_greatest_dynamic_pressure()
  {
    return from_numbers(0.6, 0.75, 4.5, 0.65);
  }

  /// Before the booster's engines shut down.
  static ControlData stack_at_burnout()
  {
    return from_numbers(0.3, 0.65, 9.0, 1.2);
  }

  static ControlData booster_alone()
  {
    return from_numbers(0.6, 0.8, 12.0, 0.8);
  }

  /// Slow, because the two slosh waves of the ship have one frequency and as a
  /// pair do not bear more.
  static ControlData ship_in_ascent()
  {
    return from_numbers(0.3, 0.7, 12.0, 0.8);
  }

  /// On the three centre engines or fewer, drawing from the header tanks.
  static ControlData ship_at_landing()
  {
    return from_numbers(1.0, 0.8, 20.0, 0.7);
  }
};

} // namespace Starship
} // namespace Flight

#endif // FLIGHT_STARSHIP_DATA_H
