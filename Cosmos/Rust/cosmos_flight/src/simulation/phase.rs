//! One phase of a flight: guidance, control and integration until the end
//! condition holds. Note, section 10.
//!
//! C++ twin: `Flight/Simulation/FlyPhase.h`.

use cosmos_atmosphere::flight_condition::{aerodynamic_angles, FlightCondition};
use cosmos_atmosphere::wind::{turbulence_normals, DrydenState};
use cosmos_dynamics::attitude_control::ENGINE_CAPACITY;
use cosmos_dynamics::flexible_body::accelerations;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  norm, rotation_matrix, scale, transpose_vector_product,
};
use cosmos_propulsion::liquid_engine::flight_engine::engine_output;

use super::bending_moment::{bending_moments, LoadsBetweenStations};
use super::control::{
  control, navigation_is_finite, navigation_state, AttitudeController,
  ControlInputs, EffectorSettings, FlightCommand,
};
use super::dispersions::FlightDispersions;
use super::effectors::{
  effectors_now, extinguish_engines, update_engines, EffectorCommand,
};
use super::environment::FlightEnvironment;
use super::loads::{center_of_mass, vehicle_loads, StepConditions};
use super::mass_properties::{internal_flow, mass_properties, MassProperties};
use super::record::{FlightRecorder, FlightSample, FlightSummary};
use super::state::{FeedSelection, VehicleState};
use super::step::{flight_step, StepFailure};
use super::vehicle::{FlightVehicle, LOAD_STATION_CAPACITY, TANK_CAPACITY};
use crate::guidance::navigation_state::NavigationState;

/// How a phase is flown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseSettings<T: RealField>
{
  /// s, between two commands.
  pub control_period: T,
  /// Integration steps in one control period, at least one. The step must stay
  /// below 2.8 over the highest frequency of the vehicle, rad/s.
  pub steps_per_period: usize,
  pub controller: AttitudeController<T>,
  pub effectors: EffectorSettings<T>,
  pub feed: FeedSelection,
  /// Mission time at which the phase ends whatever else happens, s.
  pub latest_time: T,
}

impl<T: RealField> PhaseSettings<T>
{
  /// A positive period, at least one step, filters made for that period, and a
  /// latest time that is a number.
  pub fn is_valid(&self) -> bool
  {
    let filters_fit = self.controller.filters.iter().flatten().flatten()
      .all(|filter| filter.sample_time() == self.control_period);
    self.control_period > T::zero() && self.control_period.is_finite()
      && self.steps_per_period > 0 && filters_fit
      && (self.latest_time > T::zero() || self.latest_time <= T::zero())
      && self.effectors.neutral_deflection.iter().all(|x| x.is_finite())
  }
}

/// Why [`fly_phase`] came back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseStatus
{
  /// The end condition holds.
  Ended,
  /// The latest time has come.
  TimeLimit,
  /// The allowed number of control periods is flown. Call again to go on.
  Paused,
  /// Settings, dispersions, or the propellant of a tank outside their domain.
  /// Nothing was flown. A tank holds what its first knot has or more, at most
  /// what its last has.
  InvalidSettings,
  NavigationNotFinite,
  CommandNotFinite,
  /// The equations of motion have no solution. A vehicle that passed its
  /// builder gets here only with displacements that have run away.
  SingularMassMatrix,
  StateNotFinite,
}

impl From<StepFailure> for PhaseStatus
{
  fn from(failure: StepFailure) -> Self
  {
    match failure
    {
      StepFailure::SingularMassMatrix => Self::SingularMassMatrix,
      StepFailure::StateNotFinite => Self::StateNotFinite,
    }
  }
}

/// The vehicle at the start of a control period.
struct Instant<T: RealField, const N: usize>
{
  mass: MassProperties<T, N>,
  condition: FlightCondition<T>,
  navigation: NavigationState<T>,
  air_velocity: [T; 3],
  position: [T; 3],
  velocity: [T; 3],
}

fn observe<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  environment: &FlightEnvironment<T>,
  dispersions: &FlightDispersions<T>,
  state: &VehicleState<T, N>) -> Instant<T, N>
{
  let mass =
    mass_properties(vehicle, dispersions.dry_mass, &state.propellant);
  let rotation = rotation_matrix(&state.motion.quaternion);
  let center = center_of_mass(&mass, &state.motion, &rotation);
  let turbulence =
    dispersions.turbulence.as_ref().map(|_| &state.turbulence);
  let condition = environment.condition_at(
    dispersions, turbulence, &center.position, &center.velocity);
  let navigation = navigation_state(
    vehicle, state, mass.integrals.mass, &center, &condition,
    &dispersions.navigation_errors);
  Instant
  {
    air_velocity:
      transpose_vector_product(&rotation, &condition.air_relative_velocity),
    position: center.position,
    velocity: center.velocity,
    mass,
    condition,
    navigation,
  }
}

/// Loads, accelerations and bending moments at the start of a period, under
/// its commands.
fn sample<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  environment: &FlightEnvironment<T>,
  dispersions: &FlightDispersions<T>,
  feed: FeedSelection,
  instant: &Instant<T, N>,
  state: &VehicleState<T, N>,
  command: &FlightCommand<T>,
  effectors: &EffectorCommand<T>)
  -> Result<(FlightSample<T, N>, [T; LOAD_STATION_CAPACITY]), StepFailure>
{
  let zero = T::zero();
  let mut node = effectors_now(vehicle, state);
  let mut engine_flow = [zero; ENGINE_CAPACITY];
  let mut tank_flow = [zero; TANK_CAPACITY];
  let mut mass_flow = zero;
  for (i, engine) in vehicle.engines.iter().enumerate()
  {
    if !state.engine_can_run(vehicle, feed, i)
    {
      node.chamber_pressure[i] = zero;
    }
    let flow = engine_output(
      &engine.engine, dispersions.thrust * node.chamber_pressure[i],
      instant.condition.atmosphere.pressure).mass_flow
      / dispersions.specific_impulse;
    let tanks = feed.of(engine);
    let fuel = flow / (T::one() + engine.engine.mixture_ratio);
    engine_flow[i] = flow;
    tank_flow[tanks.oxidizer_tank] =
      tank_flow[tanks.oxidizer_tank] + (flow - fuel);
    tank_flow[tanks.fuel_tank] = tank_flow[tanks.fuel_tank] + fuel;
    mass_flow = mass_flow + flow;
  }
  let conditions = StepConditions
  {
    vehicle,
    environment,
    dispersions,
    mass: &instant.mass,
    internal_flow: internal_flow(
      vehicle, &state.propellant, &tank_flow, &engine_flow)
      .map_err(|_| StepFailure::StateNotFinite)?,
    jet_couple: effectors.jet_couple,
    turbulence: dispersions.turbulence.map(|_| state.turbulence),
  };
  let mut items = LoadsBetweenStations::new(&vehicle.load_stations);
  let loads =
    vehicle_loads(&conditions, &node, &state.motion, None, &mut items);
  let mut moments = [zero; LOAD_STATION_CAPACITY];
  if !vehicle.load_stations.is_empty()
  {
    let acceleration = accelerations(
      &instant.mass.integrals, &state.motion, &loads.total)
      .ok_or(StepFailure::SingularMassMatrix)?;
    moments = bending_moments(
      vehicle, dispersions.dry_mass, &state.propellant, &instant.mass,
      &state.motion, &acceleration, &loads.gravity, &items);
  }
  let mut bending_moment = zero;
  let mut bending_moment_station = zero;
  for (station, &moment) in vehicle.load_stations.iter().zip(&moments)
  {
    if moment > bending_moment
    {
      bending_moment = moment;
      bending_moment_station = station.section.station;
    }
  }
  let point = vehicle.aerodynamics.as_ref()
    .and_then(|aerodynamics| aerodynamics.stagnation_point.as_ref());
  let heat_flux = match point
  {
    Some(point) if instant.condition.dynamic_pressure > zero =>
    {
      let air = &instant.condition.atmosphere;
      let airspeed = instant.condition.airspeed;
      let temperature = point.equilibrium_wall_temperature(air, airspeed);
      point.heat_flux(air, airspeed, temperature)
    }
    _ => zero,
  };
  let sample = FlightSample
  {
    state: *state,
    navigation: instant.navigation,
    command: *command,
    effectors: *effectors,
    mass: instant.mass.integrals.mass,
    position: instant.position,
    velocity: instant.velocity,
    aerodynamic_angles: aerodynamic_angles(&loads.air_velocity),
    thrust: loads.thrust,
    mass_flow,
    specific_force:
      scale(&loads.external_force, T::one() / instant.mass.integrals.mass),
    bending_moment,
    bending_moment_station,
    heat_flux,
    slosh_is_held: loads.slosh_is_held.iter().any(|&held| held),
  };
  Ok((sample, moments))
}

/// Flies until `end` holds, the latest time has come, or `maximum_periods`
/// control periods are flown.
///
/// `law(navigation, state, memory)` gives the command of a period. It may read
/// from the state what gauges and health monitoring tell: propellant, failed
/// engines, deflections. Where the vehicle is comes from navigation.
/// `end(navigation, state, memory)` is asked before every period, before the
/// law. Neither is asked when navigation is not finite.
///
/// State, memory and summary hold everything that lasts: a flight cut into any
/// number of calls has the same bits as one call.
#[allow(clippy::too_many_arguments)]
pub fn fly_phase<T, Memory, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  environment: &FlightEnvironment<T>,
  settings: &PhaseSettings<T>,
  dispersions: &FlightDispersions<T>,
  state: &mut VehicleState<T, N>,
  law: impl Fn(
    &NavigationState<T>, &VehicleState<T, N>, &mut Memory) -> FlightCommand<T>,
  end: impl Fn(&NavigationState<T>, &VehicleState<T, N>, &Memory) -> bool,
  memory: &mut Memory,
  recorder: &mut impl FlightRecorder<T, N>,
  summary: &mut FlightSummary<T>,
  maximum_periods: usize) -> PhaseStatus
where
  T: RealField,
{
  let tanks_are_valid = vehicle.tanks.iter().zip(&state.propellant)
    .all(|(tank, &mass)| {
      mass >= tank.least_mass() && mass <= tank.greatest_mass()
    });
  if !settings.is_valid() || !dispersions.is_valid(vehicle.engines.len())
    || !tanks_are_valid
  {
    return PhaseStatus::InvalidSettings;
  }
  let step = settings.control_period
    / T::from_f64(settings.steps_per_period as f64);
  if let (Some(stream), Some(_), 0) = (
    &dispersions.turbulence, &environment.turbulence, state.turbulence_draws)
  {
    state.turbulence = DrydenState::stationary(&turbulence_normals(stream, 0));
    state.turbulence_draws = 1;
  }
  let mut flown = 0;
  loop
  {
    update_engines(vehicle, state, dispersions);
    let instant = observe(vehicle, environment, dispersions, state);
    if !navigation_is_finite(&instant.navigation)
    {
      return PhaseStatus::NavigationNotFinite;
    }
    if end(&instant.navigation, state, memory)
    {
      return PhaseStatus::Ended;
    }
    if state.time >= settings.latest_time
    {
      return PhaseStatus::TimeLimit;
    }
    if flown == maximum_periods
    {
      return PhaseStatus::Paused;
    }

    let command = law(&instant.navigation, state, memory);
    if !command.is_finite()
    {
      return PhaseStatus::CommandNotFinite;
    }
    extinguish_engines(vehicle, state, &command.throttle);
    let effectors = control(
      &ControlInputs
      {
        vehicle,
        controller: &settings.controller,
        settings: &settings.effectors,
        feed: settings.feed,
        control_period: settings.control_period,
        mass: &instant.mass,
        navigation: &instant.navigation,
        air_velocity: instant.air_velocity,
        condition: &instant.condition,
      },
      &command, state);

    match sample(
      vehicle, environment, dispersions, settings.feed, &instant, state,
      &command, &effectors)
    {
      Ok((sample, moments)) =>
      {
        summary.add_sample(&sample, &moments);
        recorder.record(&sample);
      }
      Err(failure) => return failure.into(),
    }
    summary.jet_impulse = summary.jet_impulse
      + settings.control_period * norm(&effectors.jet_couple);
    if instant.condition.altitude > environment.atmosphere.last_node_altitude()
      && instant.condition.dynamic_pressure > T::zero()
    {
      summary.extrapolated_atmosphere_time =
        summary.extrapolated_atmosphere_time + settings.control_period;
    }

    for _ in 0..settings.steps_per_period
    {
      match flight_step(
        vehicle, environment, dispersions, &effectors, settings.feed,
        instant.condition.atmosphere.pressure, step, state)
      {
        Ok(report) =>
        {
          summary.propellant_used =
            summary.propellant_used + report.propellant_used;
          if report.slosh_was_held
          {
            summary.slosh_held_time = summary.slosh_held_time + step;
          }
        }
        Err(failure) => return failure.into(),
      }
    }
    state.control_periods += 1;
    flown += 1;
  }
}
