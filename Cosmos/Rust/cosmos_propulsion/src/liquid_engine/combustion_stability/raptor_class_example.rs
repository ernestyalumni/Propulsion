//! A chamber of the class of SpaceX's Raptor 3, as an example of how the
//! modules work together (note, §11). Not data of that engine: chamber pressure
//! and throat are estimates, and contraction, L*, nozzle angle, burning length
//! and injector streams are assumptions of ordinary size.

use super::absorber::{AbsorberGas, HelmholtzResonator, ModalAbsorber};
use super::acoustic_modes::{AcousticMode, CylindricalCavity};
use super::chug::{ChugModel, PropellantLoop};
use super::complex_number::ComplexNumber;
use super::nozzle_admittance::ConvergentNozzle;
use super::screech::{ChamberFlow, CombustionResponse, ModalStability};
use crate::liquid_engine::thermochemistry::equilibrium::CarbonPhase;
use crate::liquid_engine::thermochemistry::reactants::PropellantStream;
use crate::liquid_engine::thermochemistry::rocket_performance::{
  rocket_performance, ExpansionChemistry, NozzleExit, RocketPerformance};
use crate::liquid_engine::thermochemistry::species::ThermodynamicTable;
use crate::liquid_engine::thrust_chamber::chamber_geometry::{
  stay_time, ChamberGeometry};
use crate::liquid_engine::thrust_chamber::finite_contraction::{
  nozzle_entrance_state};
use crate::liquid_engine::thrust_chamber::orifice::InjectedFluid;
use crate::solid_rocket_motor::combustion_products::CombustionProducts;

/// Pa; an estimate for the class.
const CHAMBER_PRESSURE: f64 = 326.5e5;
/// Oxygen over methane, whole engine.
const MIXTURE_RATIO: f64 = 3.6;
/// m^2; an estimate for the class.
const THROAT_AREA: f64 = 0.04211;
/// Assumed.
const CONTRACTION_RATIO: f64 = 2.5;
/// m, assumed.
const CHARACTERISTIC_LENGTH: f64 = 1.0;
/// rad, assumed.
const CONVERGENT_HALF_ANGLE: f64 = 30.0 * core::f64::consts::PI / 180.0;
/// Radius of the wall at the throat over that of the throat, upstream; assumed.
const THROAT_CURVATURE: f64 = 1.5;
/// m, assumed.
const BURNING_LENGTH: f64 = 0.10;

fn combustion(mixture_ratio: f64) -> RocketPerformance<f64>
{
  let mixture = PropellantStream::mixed(
    &PropellantStream::liquid_oxygen(),
    &PropellantStream::liquid_methane(),
    mixture_ratio).unwrap();
  rocket_performance(
    &ThermodynamicTable::new(),
    &mixture,
    CHAMBER_PRESSURE,
    NozzleExit::AreaRatio(35.0),
    ExpansionChemistry::Shifting,
    CarbonPhase::GasOnly)
}

/// Oxidizer over fuel by mass of the two streams that enter the chamber, both
/// already burnt in part; assumed.
const STREAM_RATIO: f64 = 2.0;
/// Oxygen over methane in the oxidizer-rich stream, assumed. That of the other
/// stream follows from the whole.
const OXIDIZER_STREAM_MIXTURE: f64 = 60.0;

struct Example
{
  performance: RocketPerformance<f64>,
  geometry: ChamberGeometry<f64>,
  mach: f64,
}

impl Example
{
  fn new() -> Self
  {
    let performance = combustion(MIXTURE_RATIO);
    let geometry = ChamberGeometry::from_characteristic_length(
      THROAT_AREA, CONTRACTION_RATIO, CONVERGENT_HALF_ANGLE,
      CHARACTERISTIC_LENGTH).unwrap();
    let entrance = nozzle_entrance_state(
      CHAMBER_PRESSURE, performance.characteristic_velocity,
      performance.chamber.isentropic_exponent, CONTRACTION_RATIO);
    Self { performance, geometry, mach: entrance.mach }
  }

  fn gamma(&self) -> f64 { self.performance.chamber.isentropic_exponent }

  fn transverse(&self, mode: AcousticMode) -> ModalStability<f64>
  {
    let cavity = CylindricalCavity::new(
      self.geometry.chamber_radius(),
      self.geometry.cylinder_length(),
      self.performance.chamber.speed_of_sound).unwrap();
    let flow = ChamberFlow
    {
      mach: self.mach,
      heat_capacity_ratio: self.gamma(),
      burning_length: BURNING_LENGTH,
    };
    ModalStability::new(
      &cavity.mode(mode).unwrap(), &flow, ComplexNumber::zero()).unwrap()
  }
}

fn close(found: f64, expected: f64)
{
  assert!((found / expected - 1.0).abs() < 1.0e-3, "{found} {expected}");
}

#[test]
fn sound_in_a_raptor_class_chamber()
{
  let example = Example::new();
  let gas = &example.performance.chamber;
  close(gas.speed_of_sound, 1254.1);
  close(example.gamma(), 1.1355);
  close(example.mach, 0.24648);
  close(2.0 * example.geometry.chamber_radius(), 0.3661);
  close(example.geometry.cylinder_length(), 0.32105);
  // Frozen reactions would raise all frequencies by 2.3 percent.
  let frozen = (gas.frozen_heat_capacity_ratio() / example.gamma()).sqrt();
  close(frozen, 1.0234);

  for (mode, frequency) in [
    (AcousticMode::FIRST_TANGENTIAL, 2007.5),
    (AcousticMode::SECOND_TANGENTIAL, 3330.1),
    (AcousticMode::FIRST_RADIAL, 4177.8)]
  {
    let stability = example.transverse(mode);
    close(stability.angular_frequency() / core::f64::consts::TAU, frequency);
    close(stability.damping_rate(), 1028.0);
    close(stability.minimum_interaction_index(), 0.94033);
  }
  let nozzle = ConvergentNozzle::of_chamber(
    &example.geometry, example.gamma(),
    THROAT_CURVATURE * example.geometry.throat_radius()).unwrap();
  let longitudinal = ModalStability::longitudinal(
    example.geometry.cylinder_length(), gas.speed_of_sound, BURNING_LENGTH,
    &nozzle, 1).unwrap();
  close(longitudinal.angular_frequency() / core::f64::consts::TAU, 1553.2);
  close(longitudinal.damping_rate(), 1769.2);
  close(longitudinal.minimum_interaction_index(), 1.2390);
  close(longitudinal.mode().cavity().length(), 0.40371);
}

#[test]
fn cavities_hold_an_excited_mode_of_a_raptor_class_chamber()
{
  let example = Example::new();
  let tangential = example.transverse(AcousticMode::FIRST_TANGENTIAL);
  let excited = CombustionResponse
  {
    interaction_index: 1.5 * tangential.minimum_interaction_index(),
    sensitive_lag: tangential.most_sensitive_lag(),
  };
  let growth = tangential.dominant_root(&excited, None).unwrap().real;
  close(growth, 434.89);
  // Thirty cavities, one percent of the chamber together, with gas of 900 m/s,
  // assumed, at the pressure and gamma of the chamber.
  let omega = tangential.angular_frequency();
  let speed_of_sound = 900.0;
  let gas = AbsorberGas
  {
    density: example.gamma() * CHAMBER_PRESSURE
      / (speed_of_sound * speed_of_sound),
    speed_of_sound,
  };
  let (count, length) = (30, 0.015);
  let volume = 0.01 * example.geometry.volume() / count as f64;
  let area = volume * length * (omega / speed_of_sound).powi(2);
  let ring = |resistance: f64|
  {
    let cavity =
      HelmholtzResonator::new(area, length, volume, gas, resistance).unwrap();
    ModalAbsorber::around_the_face(
      &cavity, count, tangential.mode(), example.performance.chamber.density)
      .unwrap()
  };
  close(volume * 1.0e6, 14.037);
  close(area * 1.0e6, 41.356);
  close(ring(0.0).greatest_added_damping(), 838.40);
  let decay = |bandwidth: f64|
  {
    let absorber = ring(bandwidth * gas.density * length);
    -tangential.dominant_root(&excited, Some(&absorber)).unwrap().real
  };
  let bandwidth = ring(0.0).best_bandwidth(-growth).unwrap();
  close(bandwidth, 2483.8);
  close(decay(bandwidth), 73.28);
  // The lag makes the drive depend on the growth rate, as if the mode were
  // heavier by 1 + G n tau, so a lower resistance is better (note, §6.2).
  let heavier = 1.0 + tangential.driving_rate() * excited.interaction_index
    * excited.sensitive_lag;
  let coupling = ring(0.0).coupling() / heavier.sqrt();
  let lower = 2.0 * (coupling - growth);
  close(heavier, 1.19203);
  close(lower, 2201.8);
  close(decay(lower), 330.87);
  for step in 1..30
  {
    assert!(decay(100.0 * step as f64) < 1.01 * decay(lower));
  }
}

#[test]
fn chug_of_a_raptor_class_chamber()
{
  let example = Example::new();
  let change = 0.01;
  let velocity = |factor: f64|
    combustion(factor * MIXTURE_RATIO).characteristic_velocity;
  let slope = (velocity(1.0 + change) / velocity(1.0 - change)).ln()
    / ((1.0 + change) / (1.0 - change)).ln();
  close(slope, -0.16439);
  // From the ratio of the whole to that of the streams (note, §7.1).
  let whole = MIXTURE_RATIO / (1.0 + MIXTURE_RATIO);
  let share = STREAM_RATIO / (1.0 + STREAM_RATIO);
  let in_oxidizer = OXIDIZER_STREAM_MIXTURE / (1.0 + OXIDIZER_STREAM_MIXTURE);
  let in_fuel = (whole - share * in_oxidizer) / (1.0 - share);
  let factor = share * (1.0 - share) * (in_oxidizer - in_fuel)
    / (whole * (1.0 - whole));
  close(factor, 0.78758);

  let theta = stay_time(
    CHARACTERISTIC_LENGTH, example.performance.characteristic_velocity,
    example.gamma());
  close(theta, 1.3358e-3);
  // Hot turbine gas of the size of `ThrustChamberAndInjector.md`, case B.
  let stream = |temperature, molar_mass, gamma, stiffness, lag|
    PropellantLoop::from_manifold(
      &InjectedFluid::Gas(CombustionProducts::new(
        temperature, molar_mass, gamma, 8.314462618).unwrap()),
      stiffness,
      lag).unwrap();
  let model = |lag: f64| ChugModel::new(
    theta,
    STREAM_RATIO,
    factor * slope,
    stream(750.0, 0.032, 1.33, 0.15, lag),
    stream(850.0, 0.018, 1.20, 0.20, lag)).unwrap();
  let neutral = model(0.0).neutral_common_lag().unwrap().unwrap();
  close(model(0.0).oxidizer_gain(), 1.4848);
  close(model(0.0).fuel_gain(), 0.86434);
  close(neutral.combustion_lag, 1.2635e-3);
  // A lag of a tenth of a millisecond, as gas jets may have, is far below.
  let root = model(1.0e-4).dominant_root().unwrap();
  assert!(root.real < -1.0 / theta);
}
