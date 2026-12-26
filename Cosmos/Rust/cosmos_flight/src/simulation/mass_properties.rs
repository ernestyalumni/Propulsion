//! The vehicle at given propellant masses: integrals, geometric stiffness,
//! slosh, and what drain and exhaust do. Note, section 4.
//!
//! C++ twin: `Flight/Simulation/MassProperties.h`.

use cosmos_dynamics::attitude_control::ENGINE_CAPACITY;
use cosmos_dynamics::flexible_body::{
  FlexibleBodyError, InternalFlow, ShapeIntegrals,
};
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::add_scaled;

use super::tank::SloshCoordinates;
use super::vehicle::{FlightVehicle, TANK_CAPACITY};

/// The slosh mass of one tank at one fill.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SloshParameters<T>
{
  pub coordinates: SloshCoordinates,
  /// kg.
  pub mass: T,
  /// m.
  pub station: T,
  /// The coefficients of [`super::TankKnot`], blended.
  pub stiffness_per_acceleration: T,
  pub holding_stiffness_per_acceleration: T,
  pub viscous_damping: T,
  pub baffle_damping: T,
  /// m/s^2.
  pub minimum_axial_acceleration: T,
  pub bulkhead_near_surface: bool,
}

/// Everything about the mass of the vehicle that a step needs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassProperties<T, const N: usize>
{
  pub integrals: ShapeIntegrals<T, N>,
  /// `G`, `kg m/([eta_i][eta_j])`.
  pub geometric_stiffness: [[T; N]; N],
  /// None for a tank that is not there or does not slosh.
  pub slosh: [Option<SloshParameters<T>>; TANK_CAPACITY],
}

fn add_scaled_matrix<T: RealField, const N: usize>(
  total: &mut [[T; N]; N],
  factor: T,
  matrix: &[[T; N]; N])
{
  for i in 0..N
  {
    for j in 0..N
    {
      total[i][j] = total[i][j] + factor * matrix[i][j];
    }
  }
}

/// At propellant masses in kg per tank and a factor on the dry mass: equations
/// (4.1), (4.4), (4.7) and (4.8) of the note.
pub fn mass_properties<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  dry_mass_factor: T,
  propellant: &[T; TANK_CAPACITY]) -> MassProperties<T, N>
{
  let mut integrals = vehicle.structure_integrals.scale(dry_mass_factor);
  let mut geometric_stiffness = [[T::zero(); N]; N];
  add_scaled_matrix(
    &mut geometric_stiffness, dry_mass_factor,
    &vehicle.structure_geometric_stiffness);
  let mut slosh = [None; TANK_CAPACITY];
  for (k, tank) in vehicle.tanks.iter().enumerate()
  {
    let (index, fraction) = tank.locate(propellant[k]);
    let (lower, upper) = (&tank.knots[index], &tank.knots[index + 1]);
    let rest = T::one() - fraction;
    integrals = integrals.add_scaled(rest, &lower.integrals)
      .add_scaled(fraction, &upper.integrals);
    add_scaled_matrix(
      &mut geometric_stiffness, rest, &lower.geometric_stiffness);
    add_scaled_matrix(
      &mut geometric_stiffness, fraction, &upper.geometric_stiffness);
    let Some(coordinates) = tank.slosh else { continue };
    let blend = |a: T, b: T| rest * a + fraction * b;
    let mass = blend(lower.slosh_mass, upper.slosh_mass);
    let (lower_counts, upper_counts) =
      (rest > T::zero(), fraction > T::zero());
    let bound = |counts: bool, value: T| {
      if counts { value } else { T::zero() }
    };
    slosh[k] = Some(SloshParameters
    {
      coordinates,
      mass,
      station: blend(lower.slosh_moment, upper.slosh_moment) / mass,
      stiffness_per_acceleration: blend(
        lower.slosh_stiffness_per_acceleration,
        upper.slosh_stiffness_per_acceleration),
      holding_stiffness_per_acceleration: blend(
        lower.holding_stiffness_per_acceleration,
        upper.holding_stiffness_per_acceleration),
      viscous_damping: blend(lower.viscous_damping, upper.viscous_damping),
      baffle_damping: blend(lower.baffle_damping, upper.baffle_damping),
      minimum_axial_acceleration:
        bound(lower_counts, lower.minimum_axial_acceleration).maximum(
          bound(upper_counts, upper.minimum_axial_acceleration)),
      bulkhead_near_surface: (lower_counts && lower.bulkhead_near_surface)
        || (upper_counts && upper.bulkhead_near_surface),
    });
  }
  MassProperties { integrals, geometric_stiffness, slosh }
}

/// Drain and exhaust at propellant masses in kg, flows out of the tanks and
/// through the engines in kg/s, none negative: equation (4.6) of the note. What
/// leaves the tanks must be what the engines burn. An error for a flow that is
/// not finite.
pub fn internal_flow<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  propellant: &[T; TANK_CAPACITY],
  tank_flow: &[T; TANK_CAPACITY],
  engine_flow: &[T; ENGINE_CAPACITY])
  -> Result<InternalFlow<T>, FlexibleBodyError>
{
  let mut flow = InternalFlow::zero();
  for (k, tank) in vehicle.tanks.iter().enumerate()
  {
    if tank_flow[k] == T::zero()
    {
      continue;
    }
    let (index, _) = tank.locate(propellant[k]);
    let (lower, upper) = (&tank.knots[index], &tank.knots[index + 1]);
    let rate = -tank_flow[k] / (upper.mass - lower.mass);
    flow.net_mass_rate = flow.net_mass_rate - tank_flow[k];
    let change = |a: &[T; 3], b: &[T; 3]| -> [T; 3] {
      core::array::from_fn(|i| b[i] - a[i])
    };
    flow.relative_momentum = add_scaled(
      &flow.relative_momentum, rate,
      &change(&lower.integrals.first_moment, &upper.integrals.first_moment));
    for i in 0..3
    {
      flow.inertia_rate[i] = add_scaled(
        &flow.inertia_rate[i], rate,
        &change(&lower.integrals.inertia[i], &upper.integrals.inertia[i]));
    }
  }
  for (i, engine) in vehicle.engines.iter().enumerate()
  {
    let station = vehicle.engine_sections[engine.section].section.station;
    let [y, z] = engine.lateral_position;
    flow = flow.add_exhaust(
      engine_flow[i], &[station - engine.exit_distance, y, z])?;
  }
  Ok(flow)
}
