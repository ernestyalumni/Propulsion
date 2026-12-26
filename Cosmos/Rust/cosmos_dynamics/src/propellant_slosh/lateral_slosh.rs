//! The equivalent system of a tank of liquid: slosh masses, a fixed mass, the
//! springs at an instant, and the report when no spring describes the liquid.
//!
//! Note, sections 5, 11, 13 and 14. C++ twin:
//! `Dynamics/PropellantSlosh/LateralSlosh.h`.

use cosmos_numerical::field::RealField;

use super::cylinder::{self, LATERAL_MODE_COUNT, LATERAL_MODE_ROOTS};
use super::damping::{self, DampingEstimate, RingBaffle};
use super::tank::{FreeSurface, SurfaceLocation, TankGeometry};
use super::PropellantSloshError;

/// Smallest Bond number `rho a r_s^2 / sigma` at which surface tension is left
/// out. NASA SP-8009, section 2.3: it has some effect near 100 and must be
/// considered near 10.
pub const BOND_NUMBER_LIMIT: f64 = 100.0;

/// Largest lateral over axial acceleration, which is the slope of the settled
/// surface. NASA tests found the frequency down by more than 5 % at wave
/// heights near a quarter radius (NTRS 20220013819, slide 11). To apply that
/// to the slope is this module's step.
pub const SURFACE_TILT_LIMIT: f64 = 0.25;

/// Smallest height of the surface above the apex of an inverted lower dome,
/// in tank radii. An estimate, chosen from the comparison in the note, section
/// 11.4: lambda of the first mode is 12 to 17 % too high there, as wrong as in
/// a lower dome, and the error grows quickly below.
pub const BULKHEAD_CLEARANCE_LIMIT: f64 = 0.25;

/// The liquid in a tank.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidState<T: RealField>
{
  /// kg/m^3.
  pub density: T,
  /// m^2/s; zero leaves out viscous damping.
  pub kinematic_viscosity: T,
  /// N/m; zero leaves out the check of the Bond number.
  pub surface_tension: T,
  /// kg. A simulation updates it as the tank drains.
  pub mass: T,
}

impl<T: RealField> LiquidState<T>
{
  /// `mass` kilograms of liquid in `tank`.
  pub fn with_mass(
    tank: &TankGeometry<T>,
    density: T,
    kinematic_viscosity: T,
    surface_tension: T,
    mass: T,
  ) -> Result<Self, PropellantSloshError>
  {
    let zero = T::zero();
    if !(density > zero) || !density.is_finite()
    {
      return Err(PropellantSloshError::NonPositiveDensity);
    }
    if !(kinematic_viscosity >= zero) || !kinematic_viscosity.is_finite()
    {
      return Err(PropellantSloshError::NegativeKinematicViscosity);
    }
    if !(surface_tension >= zero) || !surface_tension.is_finite()
    {
      return Err(PropellantSloshError::NegativeSurfaceTension);
    }
    let round_off = T::one() + T::from_f64(2.0) * T::machine_epsilon();
    if !(mass >= zero) || !(mass / density <= tank.capacity() * round_off)
    {
      return Err(PropellantSloshError::MassOutsideTank);
    }
    Ok(Self { density, kinematic_viscosity, surface_tension, mass })
  }

  /// Liquid up to `level` metres above the lowest point of `tank`.
  pub fn with_level(
    tank: &TankGeometry<T>,
    density: T,
    kinematic_viscosity: T,
    surface_tension: T,
    level: T,
  ) -> Result<Self, PropellantSloshError>
  {
    if !(level >= T::zero()) || !(level <= tank.height())
    {
      return Err(PropellantSloshError::LevelOutsideTank);
    }
    let mass = density * tank.volume_below(level);
    Self::with_mass(tank, density, kinematic_viscosity, surface_tension, mass)
  }
}

/// One lateral mode as a mass that slides across the tank on a spring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SloshMode<T: RealField>
{
  /// kg, eq. (47).
  pub mass: T,
  /// Station at which the spring attaches, m above the lowest point of the
  /// tank, eq. (48).
  pub station: T,
  /// `omega^2 / a`, 1/m, eq. (46). The spring stiffness is this times the slosh
  /// mass times the axial acceleration of the moment.
  pub frequency_squared_per_acceleration: T,
  /// Height of the wave at the wall per unit displacement of the mass,
  /// eq. (47).
  pub wave_height_per_displacement: T,
  /// Viscous damping ratio over the viscous group, eqs. (53), (52).
  pub viscous_damping_factor: T,
  /// Damping ratio by baffles. Zero until the caller sets it, for example from
  /// [`LateralSlosh::ring_baffle_damping`], which needs a wave height.
  pub baffle_damping_ratio: T,
}

impl<T: RealField> SloshMode<T>
{
  fn zero() -> Self
  {
    let zero = T::zero();
    Self {
      mass: zero,
      station: zero,
      frequency_squared_per_acceleration: zero,
      wave_height_per_displacement: zero,
      viscous_damping_factor: zero,
      baffle_damping_ratio: zero,
    }
  }

  /// Length of the equivalent pendulum, m: `1 / lambda`, at every
  /// acceleration.
  pub fn pendulum_length(&self) -> T
  {
    T::one() / self.frequency_squared_per_acceleration
  }

  /// Station of the hinge of the equivalent pendulum, m, eq. (40). The bob
  /// hangs at `station`.
  pub fn pendulum_hinge_station(&self) -> T
  {
    self.station + self.pendulum_length()
  }
}

/// Whether the linear model describes the liquid, and if not, why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SloshRegime
{
  /// The model holds.
  Linear,
  /// The tank is empty or full, to round-off. Also reported for a liquid mass
  /// that is not a number.
  NoFreeSurface,
  /// The surface is below the apex of an inverted lower dome, or less than
  /// [`BULKHEAD_CLEARANCE_LIMIT`] radii above it.
  BulkheadNearSurface,
  /// The axial acceleration does not press the liquid onto the lower end:
  /// coast, or reversed acceleration. Also reported for one that is not finite.
  Unsettled,
  /// The Bond number is below [`BOND_NUMBER_LIMIT`].
  CapillaryInfluenced,
  /// The lateral acceleration exceeds [`SURFACE_TILT_LIMIT`] times the axial
  /// one, as in a belly flop.
  LargeSurfaceTilt,
}

/// The spring and damper of one mode at the axial acceleration of the moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SloshSpring<T: RealField>
{
  /// Undamped natural frequency, rad/s.
  pub natural_frequency: T,
  /// Fraction of critical damping, viscous plus baffles.
  pub damping_ratio: T,
  /// N/m.
  pub stiffness: T,
  /// N s/m.
  pub damping: T,
}

/// Liquid in a tank as `MODES` slosh masses and one fixed mass, eq. (24).
///
/// The masses add up to the liquid mass and their first moment is that of the
/// liquid, for every number of modes: the modes left out are part of the fixed
/// mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LateralSlosh<T: RealField, const MODES: usize>
{
  /// First mode first.
  pub modes: [SloshMode<T>; MODES],
  /// Mass fixed to the tank, kg.
  pub rigid_mass: T,
  /// Its station, m. In shallow liquid this is above the surface, and that is
  /// right (note, section 10).
  pub rigid_mass_station: T,
  /// Its transverse inertia about its own centre, kg m^2. The liquid has no
  /// roll inertia: a smooth axisymmetric tank turns about it freely.
  pub rigid_mass_inertia: T,
  /// kg.
  pub liquid_mass: T,
  /// The undisturbed surface.
  pub surface: FreeSurface<T>,
  /// Depth of the cylinder with the same volume, m, eq. (45).
  pub equivalent_depth: T,
  /// The viscous group times the fourth root of the axial acceleration,
  /// (m/s^2)^(1/4).
  pub viscous_group_coefficient: T,
  /// Axial acceleration at which the Bond number is [`BOND_NUMBER_LIMIT`],
  /// m/s^2.
  pub minimum_axial_acceleration: T,
  /// See [`SloshRegime::BulkheadNearSurface`].
  pub bulkhead_near_surface: bool,
  /// True unless the liquid fills an upright cylinder, for which the model is
  /// exact. Errors: note, section 11.4.
  pub equal_volume_approximation: bool,
}

impl<T: RealField, const MODES: usize> LateralSlosh<T, MODES>
{
  /// The equivalent system of `liquid` in `tank`, eqs. (45) to (50).
  ///
  /// Cheap enough to call at every step of a simulation. The result is finite
  /// for finite input. An empty tank gives zeros. A full tank, or a level
  /// beside an inverted dome, gives a fixed mass and slosh masses of zero.
  pub fn evaluate(tank: &TankGeometry<T>, liquid: &LiquidState<T>) -> Self
  {
    const {
      assert!(
        MODES >= 1 && MODES <= LATERAL_MODE_COUNT,
        "between one and LATERAL_MODE_COUNT modes"
      )
    };
    let zero = T::zero();
    let volume = liquid.mass / liquid.density;
    let surface = tank.free_surface(volume);
    let mut slosh = Self {
      modes: [SloshMode::zero(); MODES],
      rigid_mass: zero,
      rigid_mass_station: zero,
      rigid_mass_inertia: zero,
      liquid_mass: zero,
      surface,
      equivalent_depth: zero,
      viscous_group_coefficient: zero,
      minimum_axial_acceleration: zero,
      bulkhead_near_surface: false,
      equal_volume_approximation: false,
    };
    let location = surface.location;
    if location == SurfaceLocation::Empty
    {
      return slosh;
    }

    // The widest wetted radius, eq. (45).
    let radius =
      if location == SurfaceLocation::LowerDome { surface.radius } else { tank.radius };
    let depth = volume / (T::pi() * radius * radius);
    let inertia = liquid.mass * cylinder::contained_liquid_inertia(radius, depth);
    let flat_top =
      location != SurfaceLocation::Full || tank.upper_dome_height == zero;
    let upright_cylinder = tank.lower_dome_height == zero
      && location != SurfaceLocation::UpperDome
      && flat_top;
    slosh.liquid_mass = liquid.mass;
    slosh.rigid_mass = liquid.mass;
    slosh.rigid_mass_station = surface.centroid_station;
    slosh.rigid_mass_inertia = inertia;
    slosh.equivalent_depth = depth;
    slosh.equal_volume_approximation = !upright_cylinder;
    slosh.bulkhead_near_surface = tank.lower_dome_height < zero
      && surface.station + tank.lower_dome_height
        < T::from_f64(BULKHEAD_CLEARANCE_LIMIT) * tank.radius;
    if location == SurfaceLocation::Full || location == SurfaceLocation::Annulus
    {
      return slosh;
    }

    let surface_radius = surface.radius;
    let relative_radius = surface_radius / tank.radius;
    let depth_over_radius = depth / surface_radius;
    // Zeroth, first and second moments of the slosh masses about the centre of
    // gravity of the liquid. Distances from there keep the digits of the
    // inertia, which squares of stations would lose.
    let (mut mass_sum, mut first_moment, mut second_moment) = (zero, zero, zero);
    for n in 0..MODES
    {
      let root = T::from_f64(LATERAL_MODE_ROOTS[n]);
      let mut lambda =
        cylinder::frequency_squared_per_acceleration(root, surface_radius, depth);
      if location == SurfaceLocation::UpperDome
      {
        lambda = lambda * cylinder::constriction_factor(n, relative_radius * relative_radius);
      }
      let mass = liquid.density * cylinder::slosh_volume(root, surface_radius, lambda);
      let station = surface.station - cylinder::slosh_mass_submergence(root, radius, depth);
      let viscous_damping_factor = if n == 0
      {
        damping::measured_fundamental_damping_factor(depth_over_radius)
      }
      else
      {
        damping::laminar_damping_factor(root, depth_over_radius)
      };
      slosh.modes[n] = SloshMode {
        mass,
        station,
        frequency_squared_per_acceleration: lambda,
        wave_height_per_displacement:
          cylinder::wave_height_per_displacement(root, surface_radius, lambda),
        viscous_damping_factor,
        baffle_damping_ratio: zero,
      };
      let distance = station - surface.centroid_station;
      mass_sum = mass_sum + mass;
      first_moment = first_moment + mass * distance;
      second_moment = second_moment + mass * distance * distance;
    }

    let rigid_mass = liquid.mass - mass_sum;
    let rigid_distance = -first_moment / rigid_mass;
    slosh.rigid_mass = rigid_mass;
    slosh.rigid_mass_station = surface.centroid_station + rigid_distance;
    slosh.rigid_mass_inertia =
      inertia - second_moment - rigid_mass * rigid_distance * rigid_distance;
    slosh.viscous_group_coefficient =
      damping::viscous_group(liquid.kinematic_viscosity, surface_radius, T::one());
    slosh.minimum_axial_acceleration = T::from_f64(BOND_NUMBER_LIMIT) * liquid.surface_tension
      / (liquid.density * surface_radius * surface_radius);
    slosh
  }

  /// Whether the model holds, note, section 13. Both arguments are components
  /// of the specific acceleration of the tank in body axes, m/s^2, without
  /// gravity: axial, positive toward the nose, and the magnitude or either sign
  /// of the lateral one.
  pub fn regime(&self, axial_acceleration: T, lateral_acceleration: T) -> SloshRegime
  {
    // The comparisons are written so that a value that is not a number fails.
    if self.surface.location == SurfaceLocation::Empty
      || self.surface.location == SurfaceLocation::Full
      || !(self.liquid_mass > T::zero())
    {
      return SloshRegime::NoFreeSurface;
    }
    if self.bulkhead_near_surface
    {
      return SloshRegime::BulkheadNearSurface;
    }
    if !(axial_acceleration > T::zero()) || !axial_acceleration.is_finite()
    {
      return SloshRegime::Unsettled;
    }
    if !(axial_acceleration >= self.minimum_axial_acceleration)
    {
      return SloshRegime::CapillaryInfluenced;
    }
    let limit = T::from_f64(SURFACE_TILT_LIMIT) * axial_acceleration;
    if !(lateral_acceleration.absolute_value() <= limit)
    {
      return SloshRegime::LargeSurfaceTilt;
    }
    SloshRegime::Linear
  }

  /// Damping by viscosity at a positive axial acceleration in m/s^2, mode by
  /// mode. At zero or below the ratio is infinite or not a number. Only the
  /// first mode has been measured; for the others the value is laminar theory
  /// and is reported as untested. In a 9 m tank of liquid oxygen at 1 g the
  /// first is an extrapolation too, by a factor of five in the viscous group.
  pub fn viscous_damping(&self, axial_acceleration: T) -> [DampingEstimate<T>; MODES]
  {
    let group = self.viscous_group_coefficient / damping::fourth_root(axial_acceleration);
    let tested = group >= T::from_f64(damping::TESTED_VISCOUS_GROUP_MINIMUM)
      && group <= T::from_f64(damping::TESTED_VISCOUS_GROUP_MAXIMUM);
    let mut estimates =
      [DampingEstimate { damping_ratio: T::zero(), within_tested_range: false }; MODES];
    for n in 0..MODES
    {
      estimates[n] = DampingEstimate {
        damping_ratio: self.modes[n].viscous_damping_factor * group,
        within_tested_range: n == 0 && tested,
      };
    }
    estimates
  }

  /// The springs at the acceleration of the moment, or the regime that rules
  /// them out. Arguments as in [`LateralSlosh::regime`].
  ///
  /// In a flexible body the spring of mode n acts on the displacement of the
  /// slosh mass relative to the tank, in both lateral directions.
  pub fn springs(
    &self,
    axial_acceleration: T,
    lateral_acceleration: T,
  ) -> Result<[SloshSpring<T>; MODES], SloshRegime>
  {
    let regime = self.regime(axial_acceleration, lateral_acceleration);
    if regime != SloshRegime::Linear
    {
      return Err(regime);
    }
    let zero = T::zero();
    let viscous = self.viscous_damping(axial_acceleration);
    let mut springs = [SloshSpring {
      natural_frequency: zero,
      damping_ratio: zero,
      stiffness: zero,
      damping: zero,
    }; MODES];
    for n in 0..MODES
    {
      let mode = &self.modes[n];
      let frequency_squared = mode.frequency_squared_per_acceleration * axial_acceleration;
      let natural_frequency = frequency_squared.square_root();
      let damping_ratio = viscous[n].damping_ratio + mode.baffle_damping_ratio;
      springs[n] = SloshSpring {
        natural_frequency,
        damping_ratio,
        stiffness: mode.mass * frequency_squared,
        damping: T::from_f64(2.0) * damping_ratio * mode.mass * natural_frequency,
      };
    }
    Ok(springs)
  }

  /// Damping of the first mode by the rings of a tank at a wave height in
  /// metres, for `modes[0].baffle_damping_ratio`. The damping is nonlinear, so
  /// the wave height is an input: choose the largest one the design allows, at
  /// most a fifth of the radius (Dodge, p. 33).
  ///
  /// Contributions are added, which is common practice and not rigorously
  /// verified (NASA SP-8009, section 4.5). Rings that the wave can uncover and
  /// surfaces in a dome give nothing. The estimate counts as tested if every
  /// ring is inside the tested range.
  pub fn ring_baffle_damping(
    &self,
    rings: &[RingBaffle<T>],
    wave_height: T,
  ) -> DampingEstimate<T>
  {
    let mut total = DampingEstimate { damping_ratio: T::zero(), within_tested_range: true };
    for ring in rings
    {
      if self.surface.location != SurfaceLocation::Barrel
      {
        total.within_tested_range = false;
        break;
      }
      let one = damping::ring_damping(
        self.surface.radius,
        self.equivalent_depth,
        self.surface.station - ring.station,
        ring.width,
        wave_height,
      );
      total.damping_ratio = total.damping_ratio + one.damping_ratio;
      total.within_tested_range = total.within_tested_range && one.within_tested_range;
    }
    total
  }

  /// Stations at which two particles of half the fixed mass each have its
  /// centre and its transverse inertia, m, eq. (41). They have no roll inertia,
  /// as inviscid liquid in a smooth tank. They may lie outside the tank.
  pub fn rigid_mass_particle_stations(&self) -> [T; 2]
  {
    if !(self.rigid_mass > T::zero())
    {
      return [self.rigid_mass_station; 2];
    }
    let distance = (self.rigid_mass_inertia / self.rigid_mass).square_root();
    [self.rigid_mass_station - distance, self.rigid_mass_station + distance]
  }
}
