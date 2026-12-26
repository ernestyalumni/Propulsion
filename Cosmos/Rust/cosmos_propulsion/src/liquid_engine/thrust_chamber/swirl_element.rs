//! A pressure-swirl injection element: tangential inlets spin the liquid into a
//! free vortex, which leaves the nozzle as a film around a gas core (note,
//! §7.2).
//!
//! Inviscid. The flow is critical in the nozzle: the film moves at the speed of
//! its own long centrifugal waves, which is the same as Abramovich's maximum
//! flow (Vasques et al. 2010, Eqs. 9-13; Chen & Yang 2014, Eqs. 6, 7, 31, 32).
//! The spray angle comes from the axial momentum balance. Two measured elements
//! passed 7 and 16 % more than this and had half-angles 9 degrees smaller, so
//! use a measured discharge coefficient for the flow.
//! C++ twin: `Propulsion/LiquidRocketEngine/ThrustChamber/SwirlElement.h`.

use cosmos_numerical::field::RealField;

use super::bisection::bisect;
use super::orifice::IncompressibleLiquid;
use super::{positive, ThrustChamberError};

/// A_g = sqrt(2) (1 - phi) / phi^(3/2), the geometric characteristic
/// pi r_n R_in / A_in of the element whose nozzle is filled to the fraction phi
/// = 1 - (r_core / r_nozzle)^2.
pub fn geometric_characteristic<T: RealField>(filling_coefficient: T) -> T
{
  T::from_f64(2.0).square_root() * (T::one() - filling_coefficient)
    / (filling_coefficient * filling_coefficient.square_root())
}

/// mu = sqrt(phi^3 / (2 - phi)), on the nozzle area.
pub fn swirl_discharge_coefficient<T: RealField>(filling_coefficient: T) -> T
{
  filling_coefficient * axial_velocity_ratio(filling_coefficient)
}

/// The half-angle of the spray cone far from the element, rad, from the axial
/// momentum the nozzle section carries. Good to about 1e-8 rad at the ends of
/// the range, where the cosine tends to one or to zero.
pub fn spray_half_angle<T: RealField>(filling_coefficient: T) -> T
{
  let one = T::one();
  let empty = one - filling_coefficient;
  if empty <= T::zero()
  {
    return T::zero();
  }
  let logarithm = logarithm_of_complement(filling_coefficient);
  let pressure_and_swirl = empty
    * (filling_coefficient + empty * logarithm)
    / (filling_coefficient * filling_coefficient);
  let cosine =
    axial_velocity_ratio(filling_coefficient) * (one + pressure_and_swirl);
  cosine.minimum(one).arccosine()
}

/// phi in (0, 1] for a geometric characteristic A_g >= 0: the inverse of
/// [`geometric_characteristic`], which falls strictly from infinity to zero.
/// NaN for anything else.
pub fn filling_coefficient<T: RealField>(geometric_characteristic: T) -> T
{
  if !(geometric_characteristic >= T::zero())
  {
    return T::from_f64(f64::NAN);
  }
  let one = T::one();
  let root_of_two = T::from_f64(2.0).square_root();
  bisect(T::zero(), one, |filling|
  {
    geometric_characteristic * filling * filling.square_root()
      < root_of_two * (one - filling)
  })
}

/// ln(1 - x) for x in [0, 1) with the digits of a small x: the rounding error
/// of 1 - x is divided out again (Kahan). Without it the spray angle of a very
/// thin film is wrong, because x + (1 - x) ln(1 - x) is of second order in x.
fn logarithm_of_complement<T: RealField>(value: T) -> T
{
  let one = T::one();
  let complement = one - value;
  let rounded_value = one - complement;
  if !(rounded_value > T::zero())
  {
    return -value;
  }
  complement.natural_logarithm() * value / rounded_value
}

/// u_x / V = sqrt(phi / (2 - phi)): axial speed of the film in the nozzle over
/// the speed of a loss-free jet.
fn axial_velocity_ratio<T: RealField>(filling_coefficient: T) -> T
{
  (filling_coefficient / (T::from_f64(2.0) - filling_coefficient)).square_root()
}

/// The dimensions that fix the flow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwirlElement<T: RealField>
{
  nozzle_radius: T,
  swirl_arm: T,
  inlet_area: T,
}

/// The film in the nozzle and the spray it becomes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwirlFlow<T: RealField>
{
  /// kg/s.
  pub mass_flow: T,
  /// phi, the wetted fraction of the nozzle area.
  pub filling_coefficient: T,
  /// mu, on the nozzle area.
  pub discharge_coefficient: T,
  /// m.
  pub gas_core_radius: T,
  /// Radial thickness of the film in the nozzle, m.
  pub film_thickness: T,
  /// Uniform over the film, m/s.
  pub axial_velocity: T,
  /// Circumferential speed at the free surface, m/s.
  pub core_swirl_velocity: T,
  /// rad.
  pub spray_half_angle: T,
}

impl<T: RealField> SwirlElement<T>
{
  /// Nozzle radius, m; distance of the inlet axes from the axis of the element,
  /// m; and the total area of the tangential inlets, m^2.
  pub fn new(
    nozzle_radius: T,
    swirl_arm: T,
    inlet_area: T) -> Result<Self, ThrustChamberError>
  {
    use ThrustChamberError::{NonPositiveArea, NonPositiveLength};
    Ok(Self
    {
      nozzle_radius: positive(nozzle_radius, NonPositiveLength)?,
      swirl_arm: positive(swirl_arm, NonPositiveLength)?,
      inlet_area: positive(inlet_area, NonPositiveArea)?,
    })
  }

  /// m.
  pub fn nozzle_radius(&self) -> T { self.nozzle_radius }
  /// Distance of the inlet axes from the axis of the element, m.
  pub fn swirl_arm(&self) -> T { self.swirl_arm }
  /// Of all tangential inlets together, m^2.
  pub fn inlet_area(&self) -> T { self.inlet_area }

  /// A_g = pi r_n R_in / A_in.
  pub fn geometric_characteristic(&self) -> T
  {
    T::pi() * self.nozzle_radius * self.swirl_arm / self.inlet_area
  }

  /// The flow of `liquid` under a pressure drop in Pa from the feed to the gas
  /// core. At rest for a drop that is not positive.
  pub fn flow(
    &self,
    liquid: &IncompressibleLiquid<T>,
    pressure_drop: T) -> SwirlFlow<T>
  {
    let one = T::one();
    let two = T::from_f64(2.0);
    let filling = filling_coefficient(self.geometric_characteristic());
    let discharge = swirl_discharge_coefficient(filling);
    let loss_free_speed =
      (two * pressure_drop.maximum(T::zero()) / liquid.density()).square_root();
    let core_ratio = (one - filling).square_root();
    SwirlFlow
    {
      mass_flow: discharge * T::pi() * self.nozzle_radius * self.nozzle_radius
        * liquid.density() * loss_free_speed,
      filling_coefficient: filling,
      discharge_coefficient: discharge,
      gas_core_radius: self.nozzle_radius * core_ratio,
      film_thickness: self.nozzle_radius * filling / (one + core_ratio),
      axial_velocity: loss_free_speed * axial_velocity_ratio(filling),
      core_swirl_velocity: loss_free_speed
        * (two * (one - filling) / (two - filling)).square_root(),
      spray_half_angle: spray_half_angle(filling),
    }
  }
}

/// The nozzle radius, m, that passes `mass_flow`, kg/s, of `liquid` under
/// `pressure_drop`, Pa, at a chosen geometric characteristic.
pub fn swirl_nozzle_radius<T: RealField>(
  mass_flow: T,
  liquid: &IncompressibleLiquid<T>,
  pressure_drop: T,
  geometric_characteristic: T) -> Result<T, ThrustChamberError>
{
  positive(mass_flow, ThrustChamberError::NonPositiveMassFlow)?;
  positive(pressure_drop, ThrustChamberError::NonPositivePressure)?;
  positive(
    geometric_characteristic,
    ThrustChamberError::NonPositiveGeometricCharacteristic)?;
  let discharge =
    swirl_discharge_coefficient(filling_coefficient(geometric_characteristic));
  let loss_free_flux =
    (T::from_f64(2.0) * liquid.density() * pressure_drop).square_root();
  Ok((mass_flow / (T::pi() * discharge * loss_free_flux)).square_root())
}

#[cfg(test)]
mod tests
{
  use super::super::test_support::{assert_close, simpson};
  use super::*;

  const PI: f64 = core::f64::consts::PI;

  /// An element of the given characteristic: 3 mm nozzle, 5 mm arm.
  fn element(characteristic: f64) -> SwirlElement<f64>
  {
    let (radius, arm) = (3.0e-3, 5.0e-3);
    SwirlElement::new(radius, arm, PI * radius * arm / characteristic).unwrap()
  }

  /// C = Q R_in / A_in, m^2/s: r u_theta as the inlets supply it.
  fn circulation(element: &SwirlElement<f64>, volume_flow: f64) -> f64
  {
    volume_flow * element.swirl_arm() / element.inlet_area()
  }

  #[test]
  fn two_elements_have_an_exact_solution()
  {
    let half = filling_coefficient(2.0_f64);
    assert_close(half, 0.5, 1.0e-15);
    assert_close(
      swirl_discharge_coefficient(half), 0.5 / 3.0_f64.sqrt(), 1.0e-15);
    assert_close(filling_coefficient(0.5_f64), 3.0 - 5.0_f64.sqrt(), 1.0e-15);
  }

  #[test]
  fn the_filling_inverts_the_characteristic_over_seven_decades()
  {
    let mut previous = 1.0;
    for exponent in -3..=4
    {
      let characteristic = 10.0_f64.powi(exponent);
      let filling = filling_coefficient(characteristic);
      assert!(filling > 0.0 && filling < previous);
      assert_close(geometric_characteristic(filling), characteristic, 1.0e-12);
      previous = filling;
    }
  }

  /// The condition the code never states: the film moves at the speed of long
  /// centrifugal waves, c^2 = C^2 (r_n^2 - r_a^2) / (2 r_a^4).
  #[test]
  fn the_film_is_critical_in_the_nozzle()
  {
    let water = IncompressibleLiquid::new(998.0).unwrap();
    for characteristic in [0.05, 0.5, 2.0, 8.0, 300.0]
    {
      let element = element(characteristic);
      let flow = element.flow(&water, 4.0e5);
      let circulation = circulation(&element, flow.mass_flow / 998.0);
      let core = flow.gas_core_radius;
      // r_n^2 - r_a^2 from the film, which keeps its digits when it is thin.
      let ring = flow.film_thickness * (element.nozzle_radius() + core);
      let wave_speed = circulation * (ring / 2.0).sqrt() / (core * core);
      assert_close(flow.axial_velocity, wave_speed, 1.0e-11);
      assert_close(flow.core_swirl_velocity, circulation / core, 1.0e-12);
      // The two coefficients it reports, by their definitions.
      let nozzle = element.nozzle_radius().powi(2);
      let loss_free_flow = PI * nozzle * (2.0 * 998.0 * 4.0e5_f64).sqrt();
      assert_close(flow.filling_coefficient, ring / nozzle, 1.0e-14);
      assert_close(
        flow.discharge_coefficient, flow.mass_flow / loss_free_flow, 1.0e-14);
    }
  }

  /// Bernoulli alone allows any core radius, with
  /// 1 / mu^2 = 1 / phi^2 + A_g^2 / (1 - phi). None passes more flow.
  #[test]
  fn no_other_core_radius_passes_more_flow()
  {
    for characteristic in [0.05_f64, 0.5, 2.0, 8.0, 300.0]
    {
      let largest =
        swirl_discharge_coefficient(filling_coefficient(characteristic));
      let discharge = |filling: f64|
        1.0 / (1.0 / (filling * filling)
          + characteristic * characteristic / (1.0 - filling)).sqrt();
      let best = (1..20_000)
        .map(|i| discharge(i as f64 / 20_000.0))
        .fold(0.0, f64::max);
      assert!(best <= largest * (1.0 + 1.0e-14));
      assert_close(best, largest, 1.0e-4);
    }
  }

  /// Mass and axial momentum through the nozzle section by quadrature of the
  /// local state: a free vortex, radial equilibrium, Bernoulli. The momentum is
  /// what the far spray carries, m_dot V cos(alpha).
  #[test]
  fn the_nozzle_section_carries_the_flow_and_the_spray_momentum()
  {
    let (density, drop) = (998.0, 4.0e5);
    let water = IncompressibleLiquid::new(density).unwrap();
    for characteristic in [0.5, 2.0, 8.0]
    {
      let element = element(characteristic);
      let flow = element.flow(&water, drop);
      let circulation = circulation(&element, flow.mass_flow / density);
      let (core, wall) = (flow.gas_core_radius, element.nozzle_radius());
      let gauge_pressure = |radius: f64| simpson(
        |r| density * circulation * circulation / r.powi(3), core, radius, 60);
      let axial_speed = |radius: f64|
        (2.0 * (drop - gauge_pressure(radius)) / density
          - (circulation / radius).powi(2)).sqrt();
      let mass = simpson(
        |r| 2.0 * PI * r * density * axial_speed(r), core, wall, 60);
      let momentum_flux = |r: f64|
        gauge_pressure(r) + density * axial_speed(r).powi(2);
      let momentum = simpson(
        |r| 2.0 * PI * r * momentum_flux(r), core, wall, 60);
      assert_close(mass, flow.mass_flow, 1.0e-6);
      let speed = (2.0 * drop / density).sqrt();
      assert_close(
        momentum, flow.mass_flow * speed * flow.spray_half_angle.cos(), 1.0e-6);
    }
  }

  /// Direct maximization and quadrature with SciPy 1.18.1 (minimize_scalar on
  /// the Bernoulli relation, quad on the momentum integral), for A_g = 0.5, 5
  /// and 1000: phi, mu, far-field half-angle in degrees.
  #[test]
  fn agrees_with_an_independent_maximization()
  {
    for (characteristic, filling, discharge, degrees) in
    [
      (0.5, 0.763932022500, 0.600566212002, 22.9697997),
      (5.0, 0.329942376074, 0.146653157611, 52.1813559),
      (1000.0, 0.012494047327, 0.000990604966, 83.1888043),
    ]
    {
      let phi = filling_coefficient(characteristic);
      assert_close(phi, filling, 1.0e-10);
      assert_close(swirl_discharge_coefficient(phi), discharge, 1.0e-9);
      assert_close(spray_half_angle(phi).to_degrees(), degrees, 1.0e-8);
    }
  }

  #[test]
  fn the_limits_are_a_plain_jet_and_a_flat_sheet()
  {
    // No swirl: a full nozzle without losses and a jet that does not spread.
    let weak = filling_coefficient(1.0e-6_f64);
    assert_close(swirl_discharge_coefficient(weak), 1.0, 2.0e-6);
    assert!(spray_half_angle(weak) < 1.0e-5);
    assert_eq!(spray_half_angle(1.0_f64), 0.0);
    // Strong swirl: mu A_g -> 1, the whole drop turns into swirl, 90 degrees.
    let strong = filling_coefficient(1.0e9_f64);
    assert_close(swirl_discharge_coefficient(strong) * 1.0e9, 1.0, 2.0e-6);
    assert!(PI / 2.0 - spray_half_angle(strong) < 1.0e-2);
  }

  /// cos(alpha) = sqrt(phi / (2 - phi)) (1 + (1 - phi) S) with the series
  /// S = sum phi^k / ((k + 1)(k + 2)), which has no cancellation. The last of
  /// these films are so thin that 1 - phi rounds to one.
  #[test]
  fn the_spray_angle_keeps_its_digits_for_a_very_thin_film()
  {
    for exponent in 1..=20
    {
      let filling = 0.5 * 10.0_f64.powi(1 - exponent);
      let series: f64 = (0..60)
        .map(|k| filling.powi(k) / f64::from((k + 1) * (k + 2)))
        .sum();
      let cosine =
        (filling / (2.0 - filling)).sqrt() * (1.0 + (1.0 - filling) * series);
      assert!((spray_half_angle(filling) - cosine.acos()).abs() < 1.0e-8);
    }
  }

  #[test]
  fn sizing_inverts_the_flow()
  {
    let oxygen = IncompressibleLiquid::new(1141.0).unwrap();
    let radius = swirl_nozzle_radius(0.35, &oxygen, 2.0e6, 3.0).unwrap();
    let arm = 1.5 * radius;
    let element =
      SwirlElement::new(radius, arm, PI * radius * arm / 3.0).unwrap();
    let flow = element.flow(&oxygen, 2.0e6);
    assert_close(flow.mass_flow, 0.35, 1.0e-13);
    assert_close(flow.gas_core_radius + flow.film_thickness, radius, 1.0e-15);
    assert_eq!(element.flow(&oxygen, -1.0).mass_flow, 0.0);
  }

  #[test]
  fn a_nan_is_not_taken_for_rest()
  {
    let water = IncompressibleLiquid::new(1000.0).unwrap();
    let flow = element(2.0).flow(&water, f64::NAN);
    assert!(flow.mass_flow.is_nan());
    assert!(flow.axial_velocity.is_nan());
    assert!(flow.core_swirl_velocity.is_nan());
    assert!(spray_half_angle(f64::NAN).is_nan());
    assert!(filling_coefficient(f64::NAN).is_nan());
    assert!(filling_coefficient(-1.0_f64).is_nan());
    assert_eq!(filling_coefficient(0.0_f64), 1.0);
  }

  #[test]
  fn refuses_impossible_elements()
  {
    use ThrustChamberError::*;
    let make = SwirlElement::<f64>::new;
    assert_eq!(make(0.0, 1.0e-3, 1.0e-6), Err(NonPositiveLength));
    assert_eq!(make(1.0e-3, -1.0e-3, 1.0e-6), Err(NonPositiveLength));
    assert_eq!(make(1.0e-3, 1.0e-3, f64::NAN), Err(NonPositiveArea));
    let water = IncompressibleLiquid::new(998.0).unwrap();
    let radius = |flow: f64, drop: f64, characteristic: f64|
      swirl_nozzle_radius(flow, &water, drop, characteristic);
    assert_eq!(radius(0.0, 1.0e6, 2.0), Err(NonPositiveMassFlow));
    assert_eq!(radius(1.0, 0.0, 2.0), Err(NonPositivePressure));
    assert_eq!(
      radius(1.0, 1.0e6, 0.0), Err(NonPositiveGeometricCharacteristic));
  }
}
