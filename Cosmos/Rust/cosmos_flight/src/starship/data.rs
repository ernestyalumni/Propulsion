//! What is known about Starship and Super Heavy, version 3 (Flights 12 to 16,
//! 2026), as plain data.
//!
//! Heights are counted as the sources count them: for the ship from the lower
//! edge of its skirt, for the booster from the exits of its outer nozzles. The
//! stations of the body frame, whose origin is the gimbal plane, follow from
//! `gimbal_plane_height`. Azimuths count from the windward side,
//! counterclockwise seen from above.
//!
//! Every value names its source by the key of the note's table of sources and
//! says how firm it is: *official* (SpaceX or a public government document),
//! *measured* (by third parties on photographs), *published estimate*, or
//! *estimate* (ours; section 12 of the note lists them with what hangs on
//! them). Sizes marked GH-DIM are from "Starship and Super Heavy dimensions",
//! github.com/spacecraft-models/starship, CC BY-SA 4.0.
//!
//! Derivation: `documents/derivations/StarshipConfiguration.md`. C++ twin:
//! `Cosmos/Source/Flight/Starship/Data.h`.

use cosmos_numerical::field::RealField;

/// One tonne-force, N.
pub const TONNE_FORCE: f64 = 9806.65;
/// Standard gravity, m/s^2.
pub const STANDARD_GRAVITY: f64 = 9.80665;
/// Sea-level pressure of the U.S. Standard Atmosphere, Pa.
pub const SEA_LEVEL_PRESSURE: f64 = 101_325.0;

/// A Raptor by its published numbers and the two that thermochemistry adds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaptorData<T>
{
  /// In vacuum at full throttle, N.
  pub vacuum_thrust: T,
  /// Delivered in vacuum, s.
  pub vacuum_specific_impulse: T,
  /// Of the nozzle, m.
  pub exit_diameter: T,
  /// At full throttle, Pa.
  pub chamber_pressure: T,
  /// Oxygen over methane, by mass.
  pub mixture_ratio: T,
  /// c* of the liquids burnt to equilibrium at `chamber_pressure`, m/s.
  pub ideal_characteristic_velocity: T,
  /// Delivered over ideal c*.
  pub characteristic_velocity_efficiency: T,
  /// C_F in vacuum of the expansion in equilibrium to the area ratio of the
  /// nozzle.
  pub ideal_vacuum_thrust_coefficient: T,
  /// Fraction of `chamber_pressure`.
  pub minimum_throttle: T,
  /// With what the vehicle adds for it, kg.
  pub installed_mass: T,
  /// From the exit to the top plate, about which a gimballed engine turns, m.
  pub mount_height: T,
  /// From the exit to the centre of mass, m.
  pub center_of_mass_height: T,
}

impl<T: RealField> RaptorData<T>
{
  /// Raptor 3 for sea level.
  pub fn sea_level() -> Self
  {
    let f = T::from_f64;
    Self
    {
      // Official: 250 tf at sea level [SX-VEHICLE], and the pressure of the
      // air on the exit area.
      vacuum_thrust: f(250.0 * TONNE_FORCE + SEA_LEVEL_PRESSURE * 1.327_323),
      // Official [X-R3SPEC]; not said to be in vacuum, but the ideal value at
      // sea level is 349 s.
      vacuum_specific_impulse: f(350.0),
      // Official [SX-VEHICLE].
      exit_diameter: f(1.3),
      // Estimate from the one official pair, 350 bar with 269 tf [X-350BAR]:
      // section 3.1. Wikipedia has about 330 bar.
      chamber_pressure: f(326.5e5),
      // Official [FAA-PEA2022, p. 24 of the PDF]; 3.5 to 3.7 [EDA-TOUR].
      mixture_ratio: f(3.6),
      // `thermochemistry` at the pressure and area ratio of the engine, for
      // the subcooled liquids of `MaterialData`; checked by a test.
      ideal_characteristic_velocity: f(1850.0),
      // Official for the engine of 2019 [NASA-EA2019, p. 175 of the PDF].
      characteristic_velocity_efficiency: f(0.986),
      ideal_vacuum_thrust_coefficient: f(1.9391),
      // Official for the Raptor of 2020: 90 of 225 tf [X-THROTTLE]. At sea
      // level 40 % of 250 tf are 43.1 % of the chamber pressure.
      minimum_throttle: f(0.431),
      // Official [X-R3SPEC].
      installed_mass: f(1720.0),
      // Measured, 2.56 to 2.60 m [GH-DIM].
      mount_height: f(2.58),
      // Estimate: half of the official height of 2.9 m. The powerhead is
      // heavier than the nozzle, so rather more.
      center_of_mass_height: f(1.6),
    }
  }

  /// Raptor 3 Vacuum.
  pub fn vacuum() -> Self
  {
    let f = T::from_f64;
    Self
    {
      // Official [SX-VEHICLE].
      vacuum_thrust: f(275.0 * TONNE_FORCE),
      // Estimate between 365 and 380 s: section 3.4.
      vacuum_specific_impulse: f(375.0),
      // Official [SX-VEHICLE].
      exit_diameter: f(2.3),
      // Estimate: what the throat of the sea-level engine needs for this flow.
      chamber_pressure: f(317.8e5),
      mixture_ratio: f(3.6),
      ideal_characteristic_velocity: f(1849.5),
      characteristic_velocity_efficiency: f(0.986),
      ideal_vacuum_thrust_coefficient: f(2.0484),
      // Official for the Raptor of 2020 [X-THROTTLE]. In vacuum the thrust
      // follows the chamber pressure.
      minimum_throttle: f(0.4),
      // Not public. Estimate: that of the sea-level engine.
      installed_mass: f(1720.0),
      // Estimate: 0.3 m below the official height of 4.4 m, as on the
      // sea-level engine.
      mount_height: f(4.1),
      // Estimate.
      center_of_mass_height: f(2.6),
    }
  }
}

/// Where an engine sits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnginePlace<T>
{
  /// Of the nozzle exit, in the heights of its stage, m.
  pub exit_height: T,
  /// From the axis of the vehicle, m.
  pub radius: T,
  /// rad.
  pub azimuth: T,
  pub gimballed: bool,
}

/// A pair of flaps, mirror images in the plane of symmetry. The one described
/// is on the `-y` side, at an azimuth below 180 degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlapData<T>
{
  /// Of one flap, m^2.
  pub area: T,
  /// From the hinge to the outer edge, m.
  pub reach: T,
  /// Height and radius of the aft end of the hinge, m.
  pub hinge_aft: [T; 2],
  /// Height and radius of the forward end of the hinge, m.
  pub hinge_forward: [T; 2],
  /// rad.
  pub hinge_azimuth: T,
  /// Of the direction in which the extended flap points, rad.
  pub plane_azimuth: T,
  /// Height and radius of the centroid of the extended flap, m.
  pub centroid: [T; 2],
  /// Largest folding toward the leeward side, rad. Zero is extended.
  pub largest_deflection: T,
  /// Of one flap, kg.
  pub mass: T,
}

/// The ship.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShipData<T>
{
  /// Of the hull, m.
  pub radius: T,
  /// From the skirt edge to the tip, m.
  pub length: T,
  /// Of the ogive, m.
  pub nose_length: T,
  /// Of the engines' top plates over the skirt edge, m.
  pub gimbal_plane_height: T,
  /// Of the edge of the methane tank's upper dome, m.
  pub forward_dome_height: T,
  /// Where the payload bay ends and the nose begins to hold the header tanks,
  /// m.
  pub payload_bay_height: T,
  /// Depth of a dome from its edge, m.
  pub dome_depth: T,
  /// Both liquids, all tanks, kg.
  pub propellant_mass: T,
  /// Both liquids in the header tanks, kg.
  pub header_propellant_mass: T,
  /// m^3.
  pub oxygen_header_volume: T,
  /// m^3.
  pub methane_header_volume: T,
  /// Of oxygen and methane that stay in the main tanks, kg.
  pub residual_masses: [T; 2],
  /// Share of a main tank left free at lift-off.
  pub ullage_fraction: T,
  /// Without propellant and payload, kg.
  pub dry_mass: T,
  /// Design payload, kg.
  pub payload_mass: T,
  /// On the windward side, kg.
  pub heat_shield_mass: T,
  /// Azimuth to which the tiles reach on either side, rad.
  pub heat_shield_half_angle: T,
  pub sea_level_engines: [EnginePlace<T>; 3],
  pub vacuum_engines: [EnginePlace<T>; 3],
  pub forward_flaps: FlapData<T>,
  pub aft_flaps: FlapData<T>,
}

impl<T: RealField> ShipData<T>
{
  /// Version 3.
  pub fn version_3() -> Self
  {
    let f = T::from_f64;
    let degrees = |angle: f64| f(angle.to_radians());
    Self
    {
      // Official [SX-VEHICLE].
      radius: f(4.5),
      // Official to the metre (52 m); 52.1 m [GH-DIM].
      length: f(52.1),
      // Measured [GH-DIM].
      nose_length: f(13.7),
      // Estimate, +0.6/-0.2 m: the exits level with the skirt edge [RW-TANKS]
      // and the top plate 2.58 m above them [GH-DIM].
      gimbal_plane_height: f(2.58),
      // Estimate, 0.4 m either way: near the lower edge of the uppermost ring
      // of the section that ends at 32.9 m [RW-TANKS, GH-DIM].
      forward_dome_height: f(31.4),
      // Measured [GH-DIM]: where that section ends.
      payload_bay_height: f(32.9),
      // Estimate: ellipsoids [RW-TANKS] twice as wide as deep.
      dome_depth: f(2.25),
      // Official [SX-VEHICLE].
      propellant_mass: f(1.6e6),
      // Official for version 1 [FAA-EA2024, p. 13 of the PDF]; "approximately
      // 31 metric tons" in 2026 [FAA-DEA2026, p. 88 of the PDF].
      header_propellant_mass: f(30_650.0),
      // Published estimates [DLR-2022].
      oxygen_header_volume: f(19.0),
      methane_header_volume: f(17.0),
      // Official for the ship of Flight 1 at impact [FAA-WR2023A, p. 6 of the
      // PDF].
      residual_masses: [f(10.0e3), f(4.0e3)],
      // Estimate: the 3 % that Sutton's range begins with and Humble's ends
      // with (section 4.1).
      ullage_fraction: f(0.03),
      // Published estimate, 15 t either way [DLR-2025].
      dry_mass: f(126.0e3),
      // Official [SX-VEHICLE]; 34 to 38 t flown.
      payload_mass: f(100.0e3),
      // Published estimate for version 1 [DLR-2025].
      heat_shield_mass: f(10.4e3),
      // Estimate from photographs [GH-DIM].
      heat_shield_half_angle: degrees(105.0),
      // Count and gimbals official. Radius estimated from the centre trio of
      // the booster, azimuths assumed: neither has been measured.
      sea_level_engines: [0.0, 120.0, 240.0].map(|azimuth| EnginePlace
      {
        exit_height: f(0.0),
        radius: f(1.1),
        azimuth: degrees(azimuth),
        gimballed: true,
      }),
      // At most 3.2 m, or the nozzle would not fit [GH-DIM].
      vacuum_engines: [60.0, 180.0, 300.0].map(|azimuth| EnginePlace
      {
        exit_height: f(0.0),
        radius: f(3.2),
        azimuth: degrees(azimuth),
        gimballed: false,
      }),
      // Outlines measured [GH-DIM], areas and centroids from them. Largest
      // deflections and masses (60 kg/m^2) are estimates.
      forward_flaps: FlapData
      {
        area: f(15.1),
        reach: f(3.7),
        hinge_aft: [f(43.3), f(4.0)],
        hinge_forward: [f(48.6), f(2.2)],
        hinge_azimuth: degrees(98.0),
        plane_azimuth: degrees(112.0),
        centroid: [f(44.9), f(5.2)],
        largest_deflection: degrees(80.0),
        mass: f(910.0),
      },
      aft_flaps: FlapData
      {
        area: f(42.0),
        reach: f(3.85),
        hinge_aft: [f(0.75), f(4.5)],
        hinge_forward: [f(15.0), f(4.5)],
        hinge_azimuth: degrees(90.0),
        plane_azimuth: degrees(90.0),
        centroid: [f(6.5), f(6.2)],
        largest_deflection: degrees(80.0),
        mass: f(2520.0),
      },
    }
  }

  /// Station in the frame of the ship, whose origin is its gimbal plane, m.
  pub fn station(&self, height: T) -> T
  {
    height - self.gimbal_plane_height
  }
}

/// A grid fin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridFinData<T>
{
  /// Seen along the cells, m^2.
  pub area: T,
  /// Of the middle, m.
  pub height: T,
  /// Of the middle from the axis of the vehicle, m.
  pub radius: T,
  /// rad.
  pub azimuth: T,
  /// Either way, rad.
  pub largest_deflection: T,
  /// kg.
  pub mass: T,
}

/// The booster.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoosterData<T>
{
  /// Of the hull, m.
  pub radius: T,
  /// Of the lower edge of the skirt, m.
  pub skirt_height: T,
  /// Of the plate that carries the engines and closes the oxygen tank, m.
  pub thrust_plate_height: T,
  /// Mean height of the points about which the thirteen inner engines turn, m.
  /// The origin of the body frame of the booster and of the full stack.
  pub gimbal_plane_height: T,
  /// Of the edge of the methane tank's upper dome, where the wall ends, m.
  pub wall_top_height: T,
  /// Of the top of the truss, on which the ship stands, m.
  pub truss_top_height: T,
  /// Depth of the common dome from its edge, m.
  pub common_dome_depth: T,
  /// Height of the upper dome over its edge, m.
  pub forward_dome_depth: T,
  /// Of the tube that leads methane through the oxygen tank, m.
  pub transfer_tube_radius: T,
  /// Both liquids, kg.
  pub propellant_mass: T,
  /// Of oxygen and methane that stay in the tanks, kg.
  pub residual_masses: [T; 2],
  /// Kept for the way back, kg.
  pub return_propellant_mass: T,
  /// With the truss, without propellant, kg.
  pub dry_mass: T,
  /// Of the truss, kg.
  pub truss_mass: T,
  /// Of the three engines around the axis, the ten around them and the twenty
  /// that do not gimbal.
  pub engines: [EnginePlace<T>; 33],
  pub grid_fins: [GridFinData<T>; 3],
}

impl<T: RealField> BoosterData<T>
{
  /// Version 3.
  pub fn version_3() -> Self
  {
    let f = T::from_f64;
    let degrees = |angle: f64| f(angle.to_radians());
    // Count and gimbals official [SX-VEHICLE, EDA-R1R2]; radii, azimuths and
    // steps of the exits measured, 0.1 m and 3 degrees either way [GH-DIM].
    let engines = core::array::from_fn(|i| {
      let (exit_height, radius, azimuth) = match i
      {
        0 => (-0.5, 1.1, 0.0),
        1 => (-0.5, 1.1, 108.0),
        2 => (-0.5, 1.1, 252.0),
        3..=12 => (-0.2, 2.5, 18.0 + 36.0 * (i - 3) as f64),
        _ => (0.0, 4.4, 9.0 + 18.0 * (i - 13) as f64),
      };
      EnginePlace
      {
        exit_height: f(exit_height),
        radius: f(radius),
        azimuth: degrees(azimuth),
        gimballed: i < 13,
      }
    });
    Self
    {
      // Official [SX-VEHICLE].
      radius: f(4.5),
      // Measured [GH-DIM].
      skirt_height: f(2.75),
      // Estimate between the 2.8 m measured at the inner ring and the 2.5 m at
      // the centre [GH-DIM].
      thrust_plate_height: f(2.7),
      // The top plates are 2.58 m above exits at -0.2 m (ten) and -0.5 m
      // (three) [GH-DIM].
      gimbal_plane_height: f(2.58 - (10.0 * 0.2 + 3.0 * 0.5) / 13.0),
      // Measured, 0.3 m either way: 3.0 m below the top of the truss [GH-DIM].
      wall_top_height: f(69.3),
      // Official to the metre (72 m); 72.3 m [GH-DIM].
      truss_top_height: f(72.3),
      // Estimate, as on the ship.
      common_dome_depth: f(2.25),
      // Measured, 0.3 m either way [GH-DIM].
      forward_dome_depth: f(1.9),
      // Reported, 3 m wide [NSF, through GH-DIM].
      transfer_tube_radius: f(1.5),
      // Official [SX-VEHICLE].
      propellant_mass: f(3.65e6),
      // Official, from an example of 2026 [FAA-EIS39A-C2, p. 5 of the PDF].
      residual_masses: [f(22.0e3), f(14.0e3)],
      // Estimate from the webcasts, 310 to 355 t (section 9).
      return_propellant_mass: f(330.0e3),
      // Published estimate, 45 t either way [DLR-2025].
      dry_mass: f(319.0e3),
      // Estimate: that of the ring it replaces, 9072 kg [FAA-WR2023B].
      truss_mass: f(9.0e3),
      engines,
      // Measured [GH-DIM]; the area is that of its outline. Mass estimated:
      // 3 t of the earlier fins and half as much again.
      grid_fins: [0.0, 90.0, 270.0].map(|azimuth| GridFinData
      {
        area: f(11.7),
        height: f(65.35),
        radius: f(6.8),
        azimuth: degrees(azimuth),
        largest_deflection: degrees(45.0),
        mass: f(4.5e3),
      }),
    }
  }

  /// Station in the frame of the booster and of the stack, m.
  pub fn station(&self, height: T) -> T
  {
    height - self.gimbal_plane_height
  }
}

/// Steel and propellants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialData<T>
{
  /// Of the hull and domes, m.
  pub wall_thickness: T,
  /// kg/m^3.
  pub steel_density: T,
  /// Of the walls of filled tanks, Pa.
  pub cold_youngs_modulus: T,
  /// Of everything else, Pa.
  pub warm_youngs_modulus: T,
  pub poisson_ratio: T,
  /// kg/m^3.
  pub oxygen_density: T,
  /// kg/m^3.
  pub methane_density: T,
  /// `rho c^2`, Pa.
  pub oxygen_bulk_modulus: T,
  /// `rho c^2`, Pa.
  pub methane_bulk_modulus: T,
  /// m^2/s.
  pub oxygen_kinematic_viscosity: T,
  /// m^2/s.
  pub methane_kinematic_viscosity: T,
  /// N/m.
  pub oxygen_surface_tension: T,
  /// N/m.
  pub methane_surface_tension: T,
}

impl<T: RealField> MaterialData<T>
{
  /// 304L steel and subcooled liquids.
  pub fn published() -> Self
  {
    let f = T::from_f64;
    Self
    {
      // Reported [WP-SHIP].
      wall_thickness: f(3.97e-3),
      // Assumed for 304L: it gives a ring of 1.83 m the reported 1622 kg.
      steel_density: f(7900.0),
      // NIST's fit for 304 at 90 K and at 293 K [NIST-304].
      cold_youngs_modulus: f(214.1e9),
      warm_youngs_modulus: f(199.5e9),
      // Assumed; textbooks give 0.27 to 0.30 for austenitic steel.
      poisson_ratio: f(0.3),
      // CoolProp 8.1.0 at 6 bar and 70 K and 95 K. The temperatures are
      // estimates from "10 to 12 % denser than at the boiling point"
      // [SX-MARS2017T].
      oxygen_density: f(1237.8),
      methane_density: f(446.1),
      oxygen_bulk_modulus: f(1.412e9),
      methane_bulk_modulus: f(1.008e9),
      oxygen_kinematic_viscosity: f(3.02e-7),
      methane_kinematic_viscosity: f(4.03e-7),
      oxygen_surface_tension: f(0.0184),
      methane_surface_tension: f(0.0162),
    }
  }
}

/// What nobody has published and geometry does not give: one struct, so that a
/// study can vary it. All estimates; reasons in section 12 of the note.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnpublishedData<T>
{
  /// Bending, shear and axial stiffness of hull and truss over those of the
  /// bare skin. One leaves the stringers out: a lower bound.
  pub stiffness_factor: T,
  /// Of every structural mode.
  pub structural_damping_ratio: T,
  /// Height in the ship at which it measures its attitude, m.
  pub ship_sensor_height: T,
  /// Height in the booster at which the booster and the stack measure their
  /// attitude, m.
  pub booster_sensor_height: T,
  /// Of the first slosh mode in every main tank, with baffles.
  pub slosh_damping_ratio: T,
  /// First-order lag of the chamber pressure, s.
  pub throttle_time_constant: T,
  /// Of the closed loop of a gimbal actuator, rad/s.
  pub gimbal_natural_frequency: T,
  pub gimbal_damping_ratio: T,
  /// Reported, not estimated: 15 degrees [EDA-R1R2], rad.
  pub gimbal_angle_limit: T,
  /// rad/s.
  pub gimbal_rate_limit: T,
  /// First-order lag of a flap or grid fin behind its command, s.
  pub surface_time_constant: T,
  /// rad/s.
  pub surface_rate_limit: T,
  /// Hottest skin, K. Rarefied flow and friction feel it.
  pub maximum_wall_temperature: T,
}

impl<T: RealField> UnpublishedData<T>
{
  /// Values to begin a study with.
  pub fn estimates() -> Self
  {
    let f = T::from_f64;
    Self
    {
      stiffness_factor: f(1.0),
      // NASA's assumption for SLS when structure and control interact; one
      // percent for loads (NTRS 20190033320). A model of Saturn V had 0.4 to
      // 0.8 % (NASA TN D-4872, tables II and III: g = 2 zeta).
      structural_damping_ratio: f(0.005),
      // The ship: near the payload bay. The booster: on the wall of its upper
      // tank, near the middle of the stack, where the slope of the first
      // bending mode is small. Section 10.4 shows what else would come of it.
      ship_sensor_height: f(33.0),
      booster_sensor_height: f(60.0),
      // Ring baffles as wide as in section 6.3 of the note.
      slosh_damping_ratio: f(0.01),
      // The turbopumps set it; full power takes them a few tenths of a second.
      throttle_time_constant: f(0.2),
      // The Space Shuttle main engine was built for 30 rad/s^2 and 20
      // degrees/s (Sutton, table 18-2, p. 679). A step of 1.9 degrees asks
      // that acceleration of an actuator of 30 rad/s.
      gimbal_natural_frequency: f(30.0),
      gimbal_damping_ratio: f(0.7),
      gimbal_angle_limit: f(15.0_f64.to_radians()),
      gimbal_rate_limit: f(20.0_f64.to_radians()),
      // Electric motors turn flaps of 2.5 t: slower than an engine.
      surface_time_constant: f(0.2),
      surface_rate_limit: f(20.0_f64.to_radians()),
      // Between bare steel and the 1650 K of a glassy tile.
      maximum_wall_temperature: f(1200.0),
    }
  }
}

/// Attitude gains and the low-pass filter on the commanded deflection for one
/// phase of flight. SpaceX has published none: these are designed here, note,
/// section 10.4.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ControlData<T>
{
  /// Of the rigid vehicle in the closed loop, rad/s.
  pub natural_frequency: T,
  pub damping_ratio: T,
  /// rad/s.
  pub low_pass_frequency: T,
  pub low_pass_damping: T,
}

impl<T: RealField> ControlData<T>
{
  fn from_numbers(numbers: [f64; 4]) -> Self
  {
    let [w, z, corner, corner_damping] = numbers.map(T::from_f64);
    Self
    {
      natural_frequency: w,
      damping_ratio: z,
      low_pass_frequency: corner,
      low_pass_damping: corner_damping,
    }
  }

  /// The stack at lift-off. The corner lies below the first bending mode, which
  /// the filter turns by half a turn.
  pub fn stack_at_lift_off() -> Self
  {
    Self::from_numbers([0.3, 0.72, 1.5, 0.43])
  }

  /// The stack at the greatest dynamic pressure, where the air turns it over.
  pub fn stack_at_greatest_dynamic_pressure() -> Self
  {
    Self::from_numbers([0.6, 0.75, 4.5, 0.65])
  }

  /// The stack before the booster's engines shut down.
  pub fn stack_at_burnout() -> Self
  {
    Self::from_numbers([0.3, 0.65, 9.0, 1.2])
  }

  /// The booster alone.
  pub fn booster_alone() -> Self
  {
    Self::from_numbers([0.6, 0.8, 12.0, 0.8])
  }

  /// The ship alone on its way up. Slow, because its two slosh waves have one
  /// frequency and as a pair do not bear more: note, section 10.4.
  pub fn ship_in_ascent() -> Self
  {
    Self::from_numbers([0.3, 0.7, 12.0, 0.8])
  }

  /// The ship alone on its three centre engines or fewer, drawing from the
  /// header tanks.
  pub fn ship_at_landing() -> Self
  {
    Self::from_numbers([1.0, 0.8, 20.0, 0.7])
  }
}
