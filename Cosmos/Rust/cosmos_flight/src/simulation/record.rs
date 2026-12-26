//! What a flight leaves behind: samples on the host, a summary everywhere.
//!
//! C++ twin: `Flight/Simulation/FlightRecord.h`.

use cosmos_atmosphere::flight_condition::AerodynamicAngles;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::Vector3;

use super::control::FlightCommand;
use super::effectors::EffectorCommand;
use super::state::VehicleState;
use super::vehicle::LOAD_STATION_CAPACITY;
use crate::guidance::navigation_state::NavigationState;

/// The flight at the start of one control period, under the commands of that
/// period.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlightSample<T: RealField, const N: usize>
{
  pub state: VehicleState<T, N>,
  /// What guidance was told.
  pub navigation: NavigationState<T>,
  pub command: FlightCommand<T>,
  pub effectors: EffectorCommand<T>,
  /// kg.
  pub mass: T,
  /// The centre of mass, inertial components, m and m/s, without errors.
  pub position: Vector3<T>,
  pub velocity: Vector3<T>,
  pub aerodynamic_angles: AerodynamicAngles<T>,
  /// Of all engines, N, body components.
  pub thrust: Vector3<T>,
  /// kg/s.
  pub mass_flow: T,
  /// Force of engines and air over the mass, m/s^2, body components: what an
  /// accelerometer reads.
  pub specific_force: Vector3<T>,
  /// The greatest along the vehicle, N m.
  pub bending_moment: T,
  /// Where, m.
  pub bending_moment_station: T,
  /// At the stagnation point when its skin radiates as much as it receives,
  /// W/m^2.
  pub heat_flux: T,
  pub slosh_is_held: bool,
}

/// Receives a sample at the start of every control period.
pub trait FlightRecorder<T: RealField, const N: usize>
{
  fn record(&mut self, sample: &FlightSample<T, N>);
}

/// Keeps nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoRecorder;

impl<T: RealField, const N: usize> FlightRecorder<T, N> for NoRecorder
{
  fn record(&mut self, _: &FlightSample<T, N>) {}
}

/// Keeps every k-th sample. Host only.
#[derive(Clone, Debug, PartialEq)]
pub struct TimeHistory<T: RealField, const N: usize>
{
  every: usize,
  seen: usize,
  pub samples: Vec<FlightSample<T, N>>,
}

impl<T: RealField, const N: usize> TimeHistory<T, N>
{
  /// `every` control periods; zero counts as one.
  pub fn new(every: usize) -> Self
  {
    Self { every: every.max(1), seen: 0, samples: Vec::new() }
  }
}

impl<T: RealField, const N: usize> FlightRecorder<T, N> for TimeHistory<T, N>
{
  fn record(&mut self, sample: &FlightSample<T, N>)
  {
    if self.seen % self.every == 0
    {
      self.samples.push(*sample);
    }
    self.seen += 1;
  }
}

/// The greatest value of a quantity and when it occurred.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Peak<T>
{
  pub value: T,
  /// Mission time, s.
  pub time: T,
}

impl<T: RealField> Peak<T>
{
  fn none() -> Self { Self { value: T::zero(), time: T::zero() } }

  fn update(&mut self, value: T, time: T) -> bool
  {
    let is_greater = value > self.value;
    if is_greater
    {
      *self = Self { value, time };
    }
    is_greater
  }
}

/// Peaks and integrals of a flight. It goes from phase to phase like the state.
/// Peaks are taken at the control periods; altitude starts from zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlightSummary<T: RealField>
{
  /// Pa.
  pub dynamic_pressure: Peak<T>,
  pub mach: Peak<T>,
  /// Force of engines and air over the mass, m/s^2: along the axis and across.
  pub axial_specific_force: Peak<T>,
  pub lateral_specific_force: Peak<T>,
  /// W/m^2.
  pub heat_flux: Peak<T>,
  /// N m.
  pub bending_moment: Peak<T>,
  /// m, of the bending moment above.
  pub bending_moment_station: T,
  /// N m, the greatest at each load station.
  pub bending_moment_envelope: [T; LOAD_STATION_CAPACITY],
  /// m.
  pub altitude: Peak<T>,
  /// J/m^2, by the trapezoidal rule over the control periods.
  pub heat_load: T,
  /// kg.
  pub propellant_used: T,
  /// N m s: magnitude of the couple of the jets over time.
  pub jet_impulse: T,
  /// s, during which some slosh mass was held because the slosh model did not
  /// describe its liquid.
  pub slosh_held_time: T,
  /// s, in air above the last altitude of the atmosphere's table.
  pub extrapolated_atmosphere_time: T,
  /// The last sample, for the trapezoids.
  last_heat_flux: Option<Peak<T>>,
}

impl<T: RealField> FlightSummary<T>
{
  /// Before the flight.
  pub fn new() -> Self
  {
    let zero = T::zero();
    Self
    {
      dynamic_pressure: Peak::none(),
      mach: Peak::none(),
      axial_specific_force: Peak::none(),
      lateral_specific_force: Peak::none(),
      heat_flux: Peak::none(),
      bending_moment: Peak::none(),
      bending_moment_station: zero,
      bending_moment_envelope: [zero; LOAD_STATION_CAPACITY],
      altitude: Peak::none(),
      heat_load: zero,
      propellant_used: zero,
      jet_impulse: zero,
      slosh_held_time: zero,
      extrapolated_atmosphere_time: zero,
      last_heat_flux: None,
    }
  }

  /// Takes one sample in, with the moments at all load stations, N m.
  pub fn add_sample<const N: usize>(
    &mut self,
    sample: &FlightSample<T, N>,
    bending_moments: &[T; LOAD_STATION_CAPACITY])
  {
    let time = sample.state.time;
    let navigation = &sample.navigation;
    let [x, y, z] = sample.specific_force;
    self.dynamic_pressure.update(navigation.dynamic_pressure, time);
    self.mach.update(navigation.mach, time);
    self.altitude.update(navigation.altitude, time);
    self.axial_specific_force.update(x.absolute_value(), time);
    self.lateral_specific_force.update((y * y + z * z).square_root(), time);
    self.heat_flux.update(sample.heat_flux, time);
    if self.bending_moment.update(sample.bending_moment, time)
    {
      self.bending_moment_station = sample.bending_moment_station;
    }
    for (greatest, &moment) in
      self.bending_moment_envelope.iter_mut().zip(bending_moments)
    {
      *greatest = greatest.maximum(moment);
    }
    if let Some(last) = &self.last_heat_flux
    {
      self.heat_load = self.heat_load + T::from_f64(0.5)
        * (last.value + sample.heat_flux) * (time - last.time);
    }
    self.last_heat_flux = Some(Peak { value: sample.heat_flux, time });
  }
}

impl<T: RealField> Default for FlightSummary<T>
{
  fn default() -> Self { Self::new() }
}
