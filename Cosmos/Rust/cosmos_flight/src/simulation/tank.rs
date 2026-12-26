//! A propellant tank of a flight vehicle, as a table over the mass of the
//! propellant in it. Note, section 4.
//!
//! C++ twin: `Flight/Simulation/Tank.h`.

use cosmos_dynamics::flexible_body::{MassParticle, ShapeIntegrals};
use cosmos_dynamics::propellant_slosh::{
  LateralSlosh, LiquidState, SurfaceLocation, TankGeometry, LATERAL_MODE_ROOTS,
};
use cosmos_numerical::field::RealField;

use super::vehicle::{
  slope_products_of_mass, StationMasses,
};
use super::vehicle_shapes::VehicleShapes;
use super::FlightVehicleError;

/// Most knots of the table of one tank.
pub const TANK_KNOT_CAPACITY: usize = 12;

/// Particles that stand for the liquid at one knot: two for the part that is
/// fixed to the tank, then the slosh mass.
pub const TANK_PARTICLE_COUNT: usize = 3;

/// The slosh mass where there is no free surface, over the mass of the liquid.
/// A coordinate that moves no mass makes the mass matrix singular, so a full
/// tank keeps this much. A choice, not physics: small against every mass and
/// large against rounding.
pub const LEAST_SLOSH_FRACTION: f64 = 1.0e-6;

/// Slices of liquid behind the masses at the load stations. A choice.
const LIQUID_SLICES: usize = 64;

/// The two generalized coordinates of a slosh mass: its displacement from the
/// axis of the tank along body `y` and `z`, m.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SloshCoordinates
{
  pub y: usize,
  pub z: usize,
}

/// One knot of the table of a tank, as given.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TankKnotParts<T>
{
  /// Mass of the liquid, kg.
  pub mass: T,
  /// Damping of the first slosh mode by baffles at this level, relative to
  /// critical. `LateralSlosh::ring_baffle_damping` gives it.
  pub baffle_damping_ratio: T,
}

/// A tank and what is in it, as given to the builder.
#[derive(Clone, Debug, PartialEq)]
pub struct TankParts<T: RealField>
{
  pub geometry: TankGeometry<T>,
  /// Station of the lowest point of the tank, m.
  pub base_station: T,
  /// kg/m^3.
  pub density: T,
  /// m^2/s.
  pub kinematic_viscosity: T,
  /// N/m.
  pub surface_tension: T,
  /// The coordinates of the first slosh mode, or none for liquid that is taken
  /// as fixed to the tank.
  pub slosh: Option<SloshCoordinates>,
  /// In order of increasing mass, 2 to [`TANK_KNOT_CAPACITY`]. The first mass
  /// is what the engines cannot use: the tank counts as dry there. With slosh it
  /// must be positive. The last is the most the tank will hold.
  pub knots: Vec<TankKnotParts<T>>,
}

/// The contents of a tank at one mass. Every field but the last two is a sum
/// over particles, so a blend of two knots describes a possible distribution of
/// mass.
#[derive(Clone, Debug, PartialEq)]
pub struct TankKnot<T, const N: usize>
{
  /// kg.
  pub mass: T,
  /// Of the liquid alone.
  pub integrals: ShapeIntegrals<T, N>,
  /// `G` of the liquid, with the coupling `m_s v_i'(x_s)` between slosh and
  /// bending: equation (4.5) of the note, `kg m/([eta_i][eta_j])`.
  pub geometric_stiffness: [[T; N]; N],
  /// kg.
  pub slosh_mass: T,
  /// Slosh mass times its station, kg m.
  pub slosh_moment: T,
  /// `m_s Lambda`, kg/m: the spring constant per unit axial acceleration.
  pub slosh_stiffness_per_acceleration: T,
  /// `m_s max(Lambda, 1/R)`, kg/m: the same for liquid that is held because it
  /// is outside the range of the slosh model, equation (4.7). Held sideways, it
  /// rests no farther from the axis than the wall.
  pub holding_stiffness_per_acceleration: T,
  /// `2 m_s zeta_v sqrt(Lambda) a^(1/4)`: damping by viscosity per
  /// `a^(1/4)`, equation (4.8) of the note.
  pub viscous_damping: T,
  /// `2 m_s zeta_b sqrt(Lambda)`: damping by baffles per `a^(1/2)`.
  pub baffle_damping: T,
  /// All of the liquid, slosh mass included, at the load stations.
  pub load_stations: StationMasses<T>,
  /// The particles behind the sums. Host only: separation needs them.
  pub particles: [MassParticle<T, N>; TANK_PARTICLE_COUNT],
  /// Axial acceleration below which surface tension matters, m/s^2.
  pub minimum_axial_acceleration: T,
  /// The surface is so close to an inverted lower dome that the slosh model
  /// does not hold.
  pub bulkhead_near_surface: bool,
}

/// The table of one tank.
#[derive(Clone, Debug, PartialEq)]
pub struct FlightTank<T, const N: usize>
{
  pub knots: Vec<TankKnot<T, N>>,
  pub slosh: Option<SloshCoordinates>,
}

impl<T: RealField, const N: usize> FlightTank<T, N>
{
  /// The mass that the engines cannot use, kg.
  pub fn least_mass(&self) -> T { self.knots[0].mass }

  /// kg.
  pub fn greatest_mass(&self) -> T { self.knots[self.knots.len() - 1].mass }

  /// The knot below `mass` (kg) and the fraction of the way to the next one:
  /// equation (4.1) of the note. A mass outside the table counts as the
  /// nearest end.
  pub fn locate(&self, mass: T) -> (usize, T)
  {
    let last = self.knots.len() - 2;
    let mut index = 0;
    while index < last && mass >= self.knots[index + 1].mass
    {
      index += 1;
    }
    let (lower, upper) = (self.knots[index].mass, self.knots[index + 1].mass);
    let fraction = (mass - lower) / (upper - lower);
    (index, fraction.maximum(T::zero()).minimum(T::one()))
  }

  /// The particles that stand for `mass` kilograms of propellant: those of the
  /// two knots around it, with their shares. Host only.
  pub fn particles(&self, mass: T) -> Vec<MassParticle<T, N>>
  {
    let (index, fraction) = self.locate(mass);
    let share = [T::one() - fraction, fraction];
    let mut particles = Vec::new();
    for (offset, &share) in share.iter().enumerate()
    {
      for particle in &self.knots[index + offset].particles
      {
        particles.push(MassParticle
        {
          mass: particle.mass * share,
          ..*particle
        });
      }
    }
    particles
  }

  pub(super) fn new(
    parts: &TankParts<T>,
    index: usize,
    shapes: &impl VehicleShapes<T, N>,
    load_stations: &[T]) -> Result<Self, FlightVehicleError>
  {
    let count = parts.knots.len();
    if count < 2 || count > TANK_KNOT_CAPACITY
    {
      return Err(FlightVehicleError::TankKnotCount { tank: index });
    }
    let ascending = parts.knots.windows(2)
      .all(|pair| pair[1].mass > pair[0].mass);
    let first = parts.knots[0].mass;
    if !ascending || !(first >= T::zero())
      || (parts.slosh.is_some() && !(first > T::zero()))
    {
      return Err(FlightVehicleError::TankKnotsOutOfOrder { tank: index });
    }
    if !parts.base_station.is_finite()
    {
      return Err(FlightVehicleError::NotFinite("base_station"));
    }
    let knots = parts.knots.iter()
      .map(|knot| TankKnot::new(parts, knot, index, shapes, load_stations))
      .collect::<Result<Vec<_>, _>>()?;
    Ok(Self { knots, slosh: parts.slosh })
  }
}

impl<T: RealField, const N: usize> TankKnot<T, N>
{
  fn new(
    parts: &TankParts<T>,
    knot: &TankKnotParts<T>,
    tank: usize,
    shapes: &impl VehicleShapes<T, N>,
    load_stations: &[T]) -> Result<Self, FlightVehicleError>
  {
    let zero = T::zero();
    let two = T::one() + T::one();
    if !(knot.baffle_damping_ratio >= zero
      && knot.baffle_damping_ratio.is_finite())
    {
      return Err(FlightVehicleError::NegativeBaffleDamping { tank });
    }
    let liquid = LiquidState::with_mass(
      &parts.geometry, parts.density, parts.kinematic_viscosity,
      parts.surface_tension, knot.mass)
      .map_err(FlightVehicleError::PropellantSlosh)?;
    let slosh = LateralSlosh::<T, 1>::evaluate(&parts.geometry, &liquid);
    let mode = &slosh.modes[0];

    // The slosh mass, or its token where nothing sloshes.
    let has_surface = mode.mass > zero;
    let (mut slosh_mass, slosh_station, reciprocal_length) = if has_surface
    {
      (mode.mass, mode.station, mode.frequency_squared_per_acceleration)
    }
    else
    {
      (
        T::from_f64(LEAST_SLOSH_FRACTION) * knot.mass,
        slosh.surface.centroid_station,
        T::from_f64(LATERAL_MODE_ROOTS[0]) / parts.geometry.radius,
      )
    };
    if parts.slosh.is_none()
    {
      slosh_mass = zero;
    }

    // The rest, fixed to the tank, with the inertia that is left: (4.2).
    let fixed_mass = knot.mass - slosh_mass;
    let share = |value: T| {
      if fixed_mass > zero { value / fixed_mass } else { zero }
    };
    let fixed_station = share(knot.mass * slosh.surface.centroid_station
      - slosh_mass * slosh_station);
    let from_mean = |mass: T, station: T| {
      let distance = station - slosh.surface.centroid_station;
      mass * distance * distance
    };
    let liquid_inertia = slosh.rigid_mass_inertia
      + from_mean(slosh.rigid_mass, slosh.rigid_mass_station)
      + from_mean(mode.mass, mode.station);
    let fixed_inertia = liquid_inertia - from_mean(slosh_mass, slosh_station)
      - from_mean(fixed_mass, fixed_station);
    let spread = share(fixed_inertia.maximum(zero)).square_root();

    // A particle at a height above the bottom rides on the tank as on a rigid
    // lever where it stands outside.
    let height = parts.geometry.height();
    let section_at = |level: T| {
      let inside = level.maximum(zero).minimum(height);
      let station = parts.base_station + inside;
      let mut section = shapes.liquid_section(tank, station)
        .ok_or(FlightVehicleError::ShapesUndefined(station.to_f64()))?;
      let beyond = level - inside;
      section.station = section.station + beyond;
      for i in 0..N
      {
        section.lateral_y[i] =
          section.lateral_y[i] + beyond * section.slope_y[i];
        section.lateral_z[i] =
          section.lateral_z[i] + beyond * section.slope_z[i];
      }
      Ok(section)
    };
    let make = |mass: T, point: &_| {
      MassParticle::new(mass, point).map_err(FlightVehicleError::FlexibleBody)
    };
    let slosh_section = section_at(slosh_station)?;
    let slosh_point = match &parts.slosh
    {
      Some(coordinates) =>
        slosh_section.slosh_point(coordinates.y, coordinates.z)
          .map_err(FlightVehicleError::FlexibleBody)?,
      None => slosh_section.point(zero, zero),
    };
    let half_mass = fixed_mass / two;
    let particles = [
      make(half_mass,
        &section_at(fixed_station - spread)?.point(zero, zero))?,
      make(half_mass,
        &section_at(fixed_station + spread)?.point(zero, zero))?,
      make(slosh_mass, &slosh_point)?,
    ];

    let mut geometric_stiffness = [[zero; N]; N];
    for particle in &particles
    {
      slope_products_of_mass(
        &mut geometric_stiffness, particle.mass, particle.position[0], shapes)?;
    }
    if let Some(coordinates) = &parts.slosh
    {
      for i in 0..N
      {
        for (coordinate, slope) in [
          (coordinates.y, slosh_section.slope_y[i]),
          (coordinates.z, slosh_section.slope_z[i])]
        {
          let coupling = slosh_mass * slope;
          geometric_stiffness[i][coordinate] =
            geometric_stiffness[i][coordinate] + coupling;
          geometric_stiffness[coordinate][i] =
            geometric_stiffness[coordinate][i] + coupling;
        }
      }
    }

    let integrals = ShapeIntegrals::from_particles(&particles);
    let mut lumped = StationMasses::zero();
    if !load_stations.is_empty()
    {
      let surface = slosh.surface.station;
      let slice = surface / T::from_f64(LIQUID_SLICES as f64);
      let half = T::from_f64(0.5);
      let mut second_moment = zero;
      for i in 0..LIQUID_SLICES
      {
        let lower = slice * T::from_f64(i as f64);
        let volume = parts.geometry.volume_below(lower + slice)
          - parts.geometry.volume_below(lower);
        let mass = parts.density * volume;
        let station = parts.base_station + lower + half * slice;
        second_moment = second_moment + mass * station * station;
        lumped.add(mass, zero, station, load_stations);
      }
      // Liquid turns with less than its rigid inertia. The particles know. An
      // empty tank has none.
      let excess = if knot.mass > zero
      {
        (integrals.inertia[1][1] - second_moment) / knot.mass
      }
      else
      {
        zero
      };
      for j in 0..load_stations.len()
      {
        lumped.rotary_inertia[j] =
          lumped.rotary_inertia[j] + excess * lumped.mass[j];
      }
    }

    let per_root = two * slosh_mass * reciprocal_length.square_root();
    Ok(Self
    {
      mass: knot.mass,
      integrals,
      geometric_stiffness,
      slosh_mass,
      slosh_moment: slosh_mass * particles[2].position[0],
      slosh_stiffness_per_acceleration: slosh_mass * reciprocal_length,
      holding_stiffness_per_acceleration: slosh_mass
        * reciprocal_length.maximum(T::one() / parts.geometry.radius),
      viscous_damping: per_root * mode.viscous_damping_factor
        * slosh.viscous_group_coefficient,
      baffle_damping: per_root * knot.baffle_damping_ratio,
      load_stations: lumped,
      particles,
      minimum_axial_acceleration: slosh.minimum_axial_acceleration,
      bulkhead_near_surface: slosh.bulkhead_near_surface
        && slosh.surface.location != SurfaceLocation::Full,
    })
  }
}
