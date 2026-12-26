//! One vehicle becomes two. Host only. Note, section 12.
//!
//! C++ twin: `Flight/Simulation/Separation.h`.

use core::ops::Range;

use cosmos_dynamics::flexible_body::{
  separated_state, FlexibleBodyError, MassParticle,
};
use cosmos_numerical::field::RealField;

use super::state::VehicleState;
use super::vehicle::FlightVehicle;

/// How a vehicle that flies on its own was a part of another one. The axes of
/// both must be parallel in the undeformed vehicle; their origins may differ.
#[derive(Clone, Debug, PartialEq)]
pub struct SeparatedPart<'a, T: RealField, const M: usize>
{
  /// The part, built on its own with its own O.
  pub vehicle: &'a FlightVehicle<T, M>,
  /// The particles of the structure of the whole vehicle that are those of the
  /// part, in the same order and with the same masses.
  pub structure: Range<usize>,
  /// For each tank of the part, the index of the same tank in the whole
  /// vehicle, with the same knots.
  pub tanks: &'a [usize],
  /// The same for engines, and for flaps and fins.
  pub engines: &'a [usize],
  pub surfaces: &'a [usize],
}

/// Why a part has no state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeparationError
{
  /// A list with another length than the part has members, or an index beyond
  /// the members of the whole vehicle.
  PartsDoNotMatch,
  /// Two tanks that should be one have different knots.
  TanksDiffer { tank: usize },
  FlexibleBody(FlexibleBodyError),
}

/// The particles of a vehicle at given propellant masses, kg: structure first,
/// then six for each tank.
fn particles<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  structure: Range<usize>,
  dry_mass_factor: T,
  tanks: impl Iterator<Item = (usize, T)>) -> Vec<MassParticle<T, N>>
{
  let mut result: Vec<_> = vehicle.structure[structure].iter()
    .map(|particle| MassParticle
    {
      mass: dry_mass_factor * particle.mass,
      ..*particle
    })
    .collect();
  for (tank, mass) in tanks
  {
    result.extend(vehicle.tanks[tank].particles(mass));
  }
  result
}

/// The state of `part` at the moment it lets go of `whole`, without an impulse
/// at the joint. Its filters start anew.
///
/// The part keeps the linear and angular momentum its particles had. See
/// [`separated_state`] for what happens to the energy.
pub fn separate<T: RealField, const N: usize, const M: usize>(
  whole: &FlightVehicle<T, N>,
  state: &VehicleState<T, N>,
  dry_mass_factor: T,
  part: &SeparatedPart<T, M>) -> Result<VehicleState<T, M>, SeparationError>
{
  let vehicle = part.vehicle;
  let surface_count = |surfaces: Option<usize>| surfaces.unwrap_or(0);
  let part_surfaces =
    surface_count(vehicle.aerodynamics.as_ref().map(|a| a.surfaces.len()));
  let whole_surfaces =
    surface_count(whole.aerodynamics.as_ref().map(|a| a.surfaces.len()));
  let fits = |indices: &[usize], count: usize, of: usize| {
    indices.len() == count && indices.iter().all(|&index| index < of)
  };
  if part.structure.len() != vehicle.structure.len()
    || part.structure.end > whole.structure.len()
    || !fits(part.tanks, vehicle.tanks.len(), whole.tanks.len())
    || !fits(part.engines, vehicle.engines.len(), whole.engines.len())
    || !fits(part.surfaces, part_surfaces, whole_surfaces)
  {
    return Err(SeparationError::PartsDoNotMatch);
  }
  for (own, &index) in part.tanks.iter().enumerate()
  {
    let (a, b) = (&vehicle.tanks[own].knots, &whole.tanks[index].knots);
    if a.len() != b.len() || a.iter().zip(b).any(|(a, b)| a.mass != b.mass)
    {
      return Err(SeparationError::TanksDiffer { tank: own });
    }
  }

  let before = particles(
    whole, part.structure.clone(), dry_mass_factor,
    part.tanks.iter().map(|&index| (index, state.propellant[index])));
  let after = particles(
    vehicle, 0..vehicle.structure.len(), dry_mass_factor,
    part.tanks.iter().enumerate()
      .map(|(own, &index)| (own, state.propellant[index])));
  let motion = separated_state(&state.motion, &before, &after)
    .map_err(SeparationError::FlexibleBody)?;

  let mut result =
    VehicleState::new(state.time, motion, vehicle.dry_tanks());
  for (own, &index) in part.tanks.iter().enumerate()
  {
    result.propellant[own] = state.propellant[index];
    result.tank_is_dry[own] = state.tank_is_dry[index];
  }
  for (own, &index) in part.engines.iter().enumerate()
  {
    result.chamber_pressure[own] = state.chamber_pressure[index];
    result.engine_is_lost[own] = state.engine_is_lost[index];
    result.gimbal[own] = state.gimbal[index];
  }
  for (own, &index) in part.surfaces.iter().enumerate()
  {
    result.deflection[own] = state.deflection[index];
  }
  result.turbulence = state.turbulence;
  result.turbulence_draws = state.turbulence_draws;
  result.control_periods = state.control_periods;
  Ok(result)
}
