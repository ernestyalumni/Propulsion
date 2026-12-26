//! Two impinging jets: where the spray goes, how fast, and how much kinetic
//! power the collision leaves for atomization (note, §6).
//!
//! Sutton 9e Eqs. 8-6 and 8-7 (p. 283), from the momentum balance in both
//! directions; the text there names the axial one only.
//! C++ twin: `Propulsion/LiquidRocketEngine/ThrustChamber/ImpingingJets.h`.

use cosmos_numerical::field::RealField;

use super::{inclination_from_axis, positive, ThrustChamberError};

/// A jet that crosses the chamber axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jet<T: RealField>
{
  mass_flow: T,
  velocity: T,
  inclination: T,
}

impl<T: RealField> Jet<T>
{
  /// Mass flow in kg/s, speed in m/s, and the angle between the jet and the
  /// chamber axis in [0, pi/2) rad.
  pub fn new(
    mass_flow: T,
    velocity: T,
    inclination: T) -> Result<Self, ThrustChamberError>
  {
    Ok(Self
    {
      mass_flow: positive(mass_flow, ThrustChamberError::NonPositiveMassFlow)?,
      velocity: positive(velocity, ThrustChamberError::NonPositiveVelocity)?,
      inclination: inclination_from_axis(inclination)?,
    })
  }

  /// kg/s.
  pub fn mass_flow(&self) -> T { self.mass_flow }
  /// m/s.
  pub fn velocity(&self) -> T { self.velocity }
  /// rad from the chamber axis.
  pub fn inclination(&self) -> T { self.inclination }

  /// Momentum flow m_dot v, N.
  pub fn momentum(&self) -> T { self.mass_flow * self.velocity }
}

/// The spray that leaves the point of impact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JetResultant<T: RealField>
{
  /// Momentum flow along the chamber axis, N.
  pub axial_momentum: T,
  /// Momentum flow across it, N, positive the way the oxidizer jet was heading.
  pub transverse_momentum: T,
  /// Angle of the resultant from the axis, rad, same sign convention.
  pub deflection: T,
  /// Speed of the centre of mass of the two streams, m/s.
  pub mean_velocity: T,
  /// Kinetic power that does not survive the impact as mean motion, W.
  pub kinetic_power_lost: T,
}

/// The resultant of two coplanar jets that meet from opposite sides of the
/// axis, at uniform pressure.
pub fn impinge<T: RealField>(
  oxidizer: &Jet<T>,
  fuel: &Jet<T>) -> JetResultant<T>
{
  let (oxidizer_axial, oxidizer_transverse) = velocity_components(oxidizer);
  let (fuel_axial, fuel_transverse) = velocity_components(fuel);
  let axial_momentum =
    oxidizer.mass_flow * oxidizer_axial + fuel.mass_flow * fuel_axial;
  let transverse_momentum =
    oxidizer.mass_flow * oxidizer_transverse - fuel.mass_flow * fuel_transverse;
  let mass_flow = oxidizer.mass_flow + fuel.mass_flow;

  // Koenig: the power that is not in the mean motion belongs to the reduced
  // mass flow and the velocity difference. The jets cross, so their transverse
  // speeds add.
  let axial_difference = oxidizer_axial - fuel_axial;
  let transverse_difference = oxidizer_transverse + fuel_transverse;
  let reduced_mass_flow = oxidizer.mass_flow * fuel.mass_flow / mass_flow;
  JetResultant
  {
    axial_momentum,
    transverse_momentum,
    deflection: transverse_momentum.arctangent_2(axial_momentum),
    mean_velocity: (axial_momentum * axial_momentum
      + transverse_momentum * transverse_momentum).square_root() / mass_flow,
    kinetic_power_lost: reduced_mass_flow
      * (axial_difference * axial_difference
        + transverse_difference * transverse_difference)
      / T::from_f64(2.0),
  }
}

/// The inclinations (oxidizer, fuel) in rad that send the resultant along the
/// axis, from the momentum flows in N and the angle in (0, pi) rad between the
/// jets. NASA SP-8089 (p. 78) recommends 60 degrees for unlike jets. Refused
/// when a jet would have to point back at the face.
pub fn axial_impingement_angles<T: RealField>(
  oxidizer_momentum: T,
  fuel_momentum: T,
  included_angle: T) -> Result<(T, T), ThrustChamberError>
{
  positive(oxidizer_momentum, ThrustChamberError::NonPositiveMomentum)?;
  positive(fuel_momentum, ThrustChamberError::NonPositiveMomentum)?;
  if !(included_angle > T::zero() && included_angle < T::pi())
  {
    return Err(ThrustChamberError::ImpingementAngleOutOfRange);
  }
  let (sine, cosine) = (included_angle.sine(), included_angle.cosine());
  let oxidizer = (fuel_momentum * sine)
    .arctangent_2(oxidizer_momentum + fuel_momentum * cosine);
  let fuel = (oxidizer_momentum * sine)
    .arctangent_2(fuel_momentum + oxidizer_momentum * cosine);
  Ok((inclination_from_axis(oxidizer)?, inclination_from_axis(fuel)?))
}

/// Axial and transverse speed, both non-negative.
fn velocity_components<T: RealField>(jet: &Jet<T>) -> (T, T)
{
  (
    jet.velocity * jet.inclination.cosine(),
    jet.velocity * jet.inclination.sine(),
  )
}

#[cfg(test)]
mod tests
{
  use super::super::orifice::{IncompressibleLiquid, InjectedFluid};
  use super::super::test_support::assert_close;
  use super::*;

  /// (oxidizer, fuel) over a decade in flow and speed and all legal angles.
  fn pairs() -> Vec<(Jet<f64>, Jet<f64>)>
  {
    let mut pairs = Vec::new();
    for (flow, speed) in [(0.2, 30.0), (1.0, 55.0), (2.6, 12.0)]
    {
      for (first, second) in [(0.0, 0.7), (0.4, 0.4), (1.2, 0.1), (1.5, 1.5)]
      {
        pairs.push((
          Jet::new(flow, speed, first).unwrap(),
          Jet::new(0.9, 41.0, second).unwrap(),
        ));
      }
    }
    pairs
  }

  /// Momentum as plane vectors, turned by +inclination and -inclination.
  fn momentum_vector(jet: &Jet<f64>, side: f64) -> (f64, f64)
  {
    let (sine, cosine) = (side * jet.inclination()).sin_cos();
    (jet.momentum() * cosine, jet.momentum() * sine)
  }

  #[test]
  fn momentum_is_conserved_as_a_vector()
  {
    for (oxidizer, fuel) in pairs()
    {
      let resultant = impinge(&oxidizer, &fuel);
      let (x1, y1) = momentum_vector(&oxidizer, 1.0);
      let (x2, y2) = momentum_vector(&fuel, -1.0);
      let scale = oxidizer.momentum() + fuel.momentum();
      let agree = |actual: f64, expected: f64|
        assert!((actual - expected).abs() < 1.0e-14 * scale);
      agree(resultant.axial_momentum, x1 + x2);
      agree(resultant.transverse_momentum, y1 + y2);
      // The spray, as one stream at the reported speed and angle, carries it.
      let flow = oxidizer.mass_flow() + fuel.mass_flow();
      let (sine, cosine) = resultant.deflection.sin_cos();
      let speed = resultant.mean_velocity;
      agree(flow * speed * cosine, x1 + x2);
      agree(flow * speed * sine, y1 + y2);
    }
  }

  #[test]
  fn kinetic_power_is_lost_and_never_gained()
  {
    for (oxidizer, fuel) in pairs()
    {
      let power = |flow: f64, speed: f64| 0.5 * flow * speed * speed;
      let resultant = impinge(&oxidizer, &fuel);
      let before = power(oxidizer.mass_flow(), oxidizer.velocity())
        + power(fuel.mass_flow(), fuel.velocity());
      let after =
        power(oxidizer.mass_flow() + fuel.mass_flow(), resultant.mean_velocity);
      let lost = resultant.kinetic_power_lost;
      assert!((before - after - lost).abs() < 1.0e-13 * before);
      assert!(lost >= 0.0);
    }
    // Parallel jets of equal speed do not collide.
    let jet = Jet::new(1.0, 30.0, 0.0).unwrap();
    assert_eq!(impinge(&jet, &jet).kinetic_power_lost, 0.0);
  }

  #[test]
  fn exchanging_the_jets_mirrors_the_spray()
  {
    for (oxidizer, fuel) in pairs()
    {
      let (one, other) = (impinge(&oxidizer, &fuel), impinge(&fuel, &oxidizer));
      assert_eq!(one.deflection, -other.deflection);
      assert_eq!(one.axial_momentum, other.axial_momentum);
      assert_eq!(one.kinetic_power_lost, other.kinetic_power_lost);
    }
  }

  #[test]
  fn the_axial_angles_give_no_deflection()
  {
    for momentum_ratio in [0.01, 0.7, 1.0, 1.5, 30.0]
    {
      for included in [0.1, 0.5, 1.0472, 1.57]
      {
        let (oxidizer_angle, fuel_angle) = axial_impingement_angles(
          momentum_ratio * 40.0, 40.0, included).unwrap();
        assert_close(oxidizer_angle + fuel_angle, included, 1.0e-14);
        let oxidizer = Jet::new(momentum_ratio, 40.0, oxidizer_angle).unwrap();
        let fuel = Jet::new(1.0, 40.0, fuel_angle).unwrap();
        assert!(impinge(&oxidizer, &fuel).deflection.abs() < 1.0e-14);
      }
    }
    // Equal jets split the angle.
    let (first, second) = axial_impingement_angles(3.0_f64, 3.0, 2.0).unwrap();
    assert_close(first, 1.0, 1.0e-15);
    assert_close(second, 1.0, 1.0e-15);
  }

  #[test]
  fn refuses_impossible_jets()
  {
    use ThrustChamberError::*;
    let right_angle = core::f64::consts::FRAC_PI_2;
    assert_eq!(Jet::new(0.0, 30.0, 0.4), Err(NonPositiveMassFlow));
    assert_eq!(Jet::new(1.0, f64::NAN, 0.4), Err(NonPositiveVelocity));
    assert_eq!(Jet::new(1.0, 30.0, right_angle), Err(JetInclinationOutOfRange));
    assert_eq!(Jet::new(1.0, 30.0, -0.1), Err(JetInclinationOutOfRange));
    // 25 degrees given as 25 rad.
    assert_eq!(Jet::new(1.0, 30.0, 25.0), Err(JetInclinationOutOfRange));
    // 60 degrees given as 60 rad, parallel jets, and jets head on.
    for included in [60.0, 0.0, core::f64::consts::PI]
    {
      assert_eq!(
        axial_impingement_angles(1.0, 1.0, included),
        Err(ImpingementAngleOutOfRange)
      );
    }
    assert!(axial_impingement_angles(1.0, 1.0, 3.1).is_ok());
    for (oxidizer, fuel) in [(1.0, 0.0), (0.0, 1.0)]
    {
      assert_eq!(
        axial_impingement_angles(oxidizer, fuel, 1.0),
        Err(NonPositiveMomentum)
      );
    }
    // Weak oxidizer jet at 120 degrees: it would have to point at the face.
    assert_eq!(
      axial_impingement_angles(0.1, 1.0, 2.0944),
      Err(JetInclinationOutOfRange)
    );
  }

  /// Sutton 9e chapter 8, problem 8, as a check only: oxygen at 71 lb/ft^3 and
  /// alcohol at 51 lb/ft^3, C_d 0.87 and 0.91, manifolds at 380 and 400 psi
  /// against 300 psi, mixture ratio 1.20, 250 lbf at 218 s, four pairs at 60
  /// degrees. The printed angles 32.3 and 27.7 degrees follow; the printed hole
  /// diameters 0.0214 and 0.0197 in are too small by a factor sqrt(10).
  #[test]
  fn sutton_problem_8()
  {
    const POUND_PER_CUBIC_FOOT: f64 = 0.45359237 / (0.3048 * 0.3048 * 0.3048);
    const PSI: f64 = 6894.757293168;
    const POUND_FORCE: f64 = 4.4482216152605;
    let flow = 250.0 * POUND_FORCE / (218.0 * 9.80665);
    let (oxidizer_flow, fuel_flow) = (flow * 1.2 / 2.2, flow / 2.2);
    let liquid = |density: f64| InjectedFluid::Liquid(
      IncompressibleLiquid::new(density * POUND_PER_CUBIC_FOOT).unwrap());
    let (oxygen, alcohol) = (liquid(71.0), liquid(51.0));
    let face = 300.0 * PSI;
    let oxygen_speed = oxygen.jet_velocity(0.87, 380.0 * PSI, face).unwrap();
    let alcohol_speed = alcohol.jet_velocity(0.91, 400.0 * PSI, face).unwrap();
    let (oxidizer_angle, fuel_angle) = axial_impingement_angles(
      oxidizer_flow * oxygen_speed,
      fuel_flow * alcohol_speed,
      60.0_f64.to_radians(),
    )
    .unwrap();
    assert!((oxidizer_angle.to_degrees() - 32.3).abs() < 0.05);
    assert!((fuel_angle.to_degrees() - 27.7).abs() < 0.05);

    let inches = |flow: f64, flux: f64|
      (4.0 * flow / (4.0 * flux) / core::f64::consts::PI).sqrt() / 0.0254;
    let oxygen_hole =
      inches(oxidizer_flow, oxygen.mass_flux(0.87, 380.0 * PSI, face));
    let alcohol_hole =
      inches(fuel_flow, alcohol.mass_flux(0.91, 400.0 * PSI, face));
    assert_close(oxygen_hole, 0.0674, 2.0e-3);
    assert_close(alcohol_hole, 0.0618, 2.0e-3);
    assert_close(oxygen_hole / 0.0214, 10.0_f64.sqrt(), 1.0e-2);
    assert_close(alcohol_hole / 0.0197, 10.0_f64.sqrt(), 1.0e-2);
  }
}
