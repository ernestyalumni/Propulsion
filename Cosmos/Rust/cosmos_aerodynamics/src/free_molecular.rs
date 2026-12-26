//! Free-molecular flow with diffuse reflection, on a strip, an end and a plate,
//! and the bridge between it and the continuum. Note, section 7.
//!
//! All pressures are relative to the ambient one, so a load on a closed body is
//! the load of the flow alone.
//! C++ twin: `Aerodynamics/FreeMolecular.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, dot, scale, Vector3};

use crate::blending::{
  logarithmic_smooth_step, BRIDGED_KNUDSEN_NUMBER, CONTINUUM_KNUDSEN_NUMBER};
use crate::environment::AerodynamicEnvironment;
use crate::error_function::error_function;
use crate::strip::{AerodynamicLoad, AerodynamicStrip};

/// Intervals of the trapezoidal rule on half the circumference. The integrand
/// is even and periodic, so the rule is exact to 0.3 % of `rho V^2 r L / 2` at
/// any speed ratio up to 35.
pub const HALF_CIRCUMFERENCE_INTERVALS: usize = 24;

/// Scale, offset and exponent of the two bridging functions, eq. (28):
/// `exp(-scale (offset - log10 Kn)^exponent)`. Blanchard, Larman & Moats, NASA
/// TM-107698, 1993, PDF p. 9, from Shuttle flights with the Knudsen number on
/// the mean chord.
pub const NORMAL_BRIDGE: [f64; 3] = [0.2998, 1.3849, 1.7128];
pub const AXIAL_BRIDGE: [f64; 3] = [0.2262, 1.2042, 1.8410];

/// Velocity in units of the most probable molecular speed `sqrt(2 R T)`, the
/// ambient pressure in Pa, and the root of wall over air temperature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MolecularStream<T>
{
  pub speed_ratio: Vector3<T>,
  pub pressure: T,
  pub wall_root: T,
}

impl<T: RealField> MolecularStream<T>
{
  /// From the velocity of the surface relative to the air, m/s.
  pub fn new(velocity: &Vector3<T>, environment: &AerodynamicEnvironment<T>)
    -> Self
  {
    let air = &environment.atmosphere;
    let factor = (air.heat_capacity_ratio / T::from_f64(2.0)).square_root()
      / air.speed_of_sound;
    Self {
      speed_ratio: scale(velocity, factor),
      pressure: air.pressure,
      wall_root: environment.wall_temperature_ratio().square_root(),
    }
  }

  /// Pressure and shear of eq. (25) over the ambient pressure, for the speed
  /// ratio normal to the wall: `P(S)`, and what multiplies the tangential speed
  /// ratio.
  fn pressure_and_shear(&self, normal: T) -> (T, T)
  {
    let one = T::one();
    let half = T::from_f64(0.5);
    let root_pi = T::pi().square_root();
    let gaussian = (-normal * normal).exponential();
    let hit = one + error_function(normal);
    let flux = gaussian + root_pi * normal * hit;
    let pressure = normal * gaussian / root_pi
      + (half + normal * normal) * hit + half * self.wall_root * flux - one;
    (pressure, flux / root_pi)
  }

  /// Force per area on a surface with the given unit normal, eq. (25), Pa.
  pub fn traction(&self, normal: &Vector3<T>) -> Vector3<T>
  {
    let speed = dot(&self.speed_ratio, normal);
    let (pressure, shear) = self.pressure_and_shear(speed);
    let along_normal = shear * speed - pressure;
    let sum = add_scaled(
      &scale(&self.speed_ratio, -shear), along_normal, normal);
    scale(&sum, self.pressure)
  }

  /// Force per area on a thin plate, both sides together, eq. (34), Pa. The
  /// sign of the unit normal does not matter.
  pub fn plate_traction(&self, normal: &Vector3<T>) -> Vector3<T>
  {
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let root_pi = T::pi().square_root();
    let speed = dot(&self.speed_ratio, normal);
    let gaussian = (-speed * speed).exponential();
    let error = error_function(speed);
    let pressure = two * speed * gaussian / root_pi
      + two * (half + speed * speed) * error + root_pi * self.wall_root * speed;
    let shear = two * gaussian / root_pi + two * speed * error;
    let sum = add_scaled(
      &scale(&self.speed_ratio, -shear), shear * speed - pressure, normal);
    scale(&sum, self.pressure)
  }

  /// The load on a strip about the point of the axis at its station, eqs. (26)
  /// and (27).
  pub fn strip_load(&self, strip: &AerodynamicStrip<T>) -> AerodynamicLoad<T>
  {
    let zero = T::zero();
    let [axial, y, z] = self.speed_ratio;
    let crossflow = (y * y + z * z).square_root();
    // the direction of the crossflow; any will do when there is none
    let direction = if crossflow > zero
    {
      [y / crossflow, z / crossflow]
    }
    else
    {
      [zero, T::one()]
    };
    let slant = strip.slant_squared().square_root();
    let slope = strip.radius_slope;
    let intervals = T::from_f64(HALF_CIRCUMFERENCE_INTERVALS as f64);
    let (mut axial_sum, mut lateral_sum, mut moment_sum) = (zero, zero, zero);
    for i in 0..=HALF_CIRCUMFERENCE_INTERVALS
    {
      let cosine = (T::pi() * T::from_f64(i as f64) / intervals).cosine();
      let (normal_x, normal_r) = (-slope / slant, cosine / slant);
      let speed = axial * normal_x + crossflow * normal_r;
      let (pressure, shear) = self.pressure_and_shear(speed);
      let along_normal = shear * speed - pressure;
      // the ends of the half circle count half, and the sum counts twice
      let weight = if i == 0 || i == HALF_CIRCUMFERENCE_INTERVALS
      {
        T::one()
      }
      else
      {
        T::from_f64(2.0)
      };
      let traction_x = weight * (along_normal * normal_x - shear * axial);
      axial_sum = axial_sum + traction_x;
      lateral_sum = lateral_sum
        + weight * (along_normal * normal_r - shear * crossflow);
      moment_sum = moment_sum - cosine * traction_x;
    }
    let area = self.pressure * T::pi() / intervals * slant;
    let (length, radius) = (strip.length, strip.radius);
    let force_x = area * axial_sum * radius * length;
    let lateral = area * lateral_sum * radius * length;
    let moment = area * length * (moment_sum * strip.mean_radius_squared()
      + lateral_sum * slope * length * length / T::from_f64(12.0));
    AerodynamicLoad {
      force: [force_x, lateral * direction[0], lateral * direction[1]],
      moment: [zero, -moment * direction[1], moment * direction[0]],
    }
  }
}

/// How much of the free-molecular load enters, eq. (29): 0 in a continuum and
/// 1 where molecules do not meet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BridgingWeights<T>
{
  /// For the force along the axis, or in the plane of a plate.
  pub axial: T,
  /// For the lateral force and the moment, or the force normal to a plate.
  pub normal: T,
}

/// The weights at a Knudsen number, the mean free path over the diameter of the
/// body, eqs. (28) and (29). Infinity is allowed.
///
/// ESTIMATE: the source formed the Knudsen number with the 12.06 m mean chord
/// of a winged vehicle at 40 degrees angle of attack.
pub fn bridging_weights<T: RealField>(knudsen: T) -> BridgingWeights<T>
{
  let switch = logarithmic_smooth_step(
    knudsen, T::from_f64(CONTINUUM_KNUDSEN_NUMBER),
    T::from_f64(BRIDGED_KNUDSEN_NUMBER));
  if switch == T::zero()
  {
    return BridgingWeights { axial: switch, normal: switch };
  }
  let decades =
    knudsen.natural_logarithm() / T::from_f64(10.0).natural_logarithm();
  let weight = |[factor, offset, exponent]: [f64; 3]|
  {
    let distance = T::from_f64(offset) - decades;
    if distance <= T::zero()
    {
      return T::one();
    }
    switch * (-T::from_f64(factor) * distance.power(T::from_f64(exponent)))
      .exponential()
  };
  BridgingWeights { axial: weight(AXIAL_BRIDGE), normal: weight(NORMAL_BRIDGE) }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::strip::strips_along_profile;
  use core::f64::consts::PI;
  use cosmos_numerical::linear_algebra::fixed_size::{add, norm};
  use cosmos_numerical::quadrature::gauss_legendre::GaussLegendreRule;

  fn stream(speed_ratio: Vector3<f64>, wall_ratio: f64) -> MolecularStream<f64>
  {
    MolecularStream { speed_ratio, pressure: 1.0, wall_root: wall_ratio.sqrt() }
  }

  /// Traction from the velocity distribution itself: momentum brought by the
  /// molecules that reach the wall, and taken by those that leave. Units of the
  /// ambient pressure and of `sqrt(2RT)`.
  #[test]
  fn the_traction_is_the_momentum_of_the_molecules()
  {
    let rule = GaussLegendreRule::new(60).unwrap();
    for (normal, tangential) in
      [(0.0, 0.0), (0.0, 2.0), (1.3, 0.7), (-0.8, 1.5), (4.0, 3.0), (-3.0, 1.0)]
    {
      let wall_ratio: f64 = 0.3;
      // The wall stands still at x = 0 with its normal along +x; the gas drifts
      // with -normal. Molecules with c_x < 0 arrive.
      let density = |c: f64| (-(c + normal) * (c + normal)).exp() / PI.sqrt();
      let mut moment = [0.0; 2];
      for i in 0..30
      {
        let (low, high) = (-15.0 + 0.5 * i as f64, -14.5 + 0.5 * i as f64);
        moment[0] += rule.integrate(|c| -c * density(c), low, high);
        moment[1] += rule.integrate(|c| c * c * density(c), low, high);
      }
      // p = rho R T, so rho (2RT) is 2 p
      let arriving = 2.0 * moment[1];
      let shear = 2.0 * moment[0] * tangential;
      // the same number leaves as half a Maxwellian at the wall temperature:
      // flux n sqrt(RT_w / 2 pi) and pressure n k T_w / 2
      let leaving = PI.sqrt() * moment[0] * wall_ratio.sqrt();
      let traction = stream([normal, tangential, 0.0], wall_ratio)
        .traction(&[1.0, 0.0, 0.0]);
      let expected = -(arriving + leaving - 1.0);
      assert!((traction[0] - expected).abs() < 1.0e-12 * (1.0 + arriving),
        "{normal} {tangential}: {} {expected}", traction[0]);
      assert!((traction[1] + shear).abs() < 1.0e-12 * (1.0 + shear));
    }
  }

  #[test]
  fn a_plate_has_two_sides()
  {
    let stream = stream([0.6, -0.2, 1.1], 0.5);
    let normal = [0.48, 0.6, 0.64];
    let both = add(&stream.traction(&normal),
      &stream.traction(&scale(&normal, -1.0)));
    let plate = stream.plate_traction(&normal);
    let turned = stream.plate_traction(&scale(&normal, -1.0));
    for i in 0..3
    {
      assert!((both[i] - plate[i]).abs() < 1.0e-14);
      assert_eq!(plate[i], turned[i]);
    }
  }

  /// Drag of a sphere and of a cylinder broadside on the projected area for
  /// `T_w/T = 0.4`, at speed ratios 0.5, 3 and 10: the closed forms of the
  /// note, evaluated with SciPy 1.18.1 (`erf`, `ive`).
  const SPHERE: [(f64, f64); 3] =
    [(0.5, 7.8083595536), (3.0, 2.4651601463), (10.0, 2.0946832162)];
  const CYLINDER: [(f64, f64); 3] =
    [(0.5, 7.4038427195), (3.0, 2.4577554907), (10.0, 2.1030241988)];

  #[test]
  fn a_cylinder_broadside_has_its_known_drag()
  {
    let strip = AerodynamicStrip::new(0.0, 2.0, 0.5, 0.0).unwrap();
    for (speed, expected) in CYLINDER
    {
      let load =
        stream([0.0, 0.6 * speed, 0.8 * speed], 0.4).strip_load(&strip);
      // q is s^2 times the pressure; the projected area is 2
      let drag = norm(&load.force) / (2.0 * speed * speed);
      assert!((drag - expected).abs() < 3.0e-4 * expected, "{speed}: {drag}");
      assert!(load.moment.iter().all(|m| m.abs() < 1.0e-13));
      assert!((0.8 * load.force[1] - 0.6 * load.force[2]).abs() < 1.0e-12);
    }
  }

  fn sphere(count: usize) -> Vec<AerodynamicStrip<f64>>
  {
    let angle = |i: usize| PI * i as f64 / count as f64;
    let stations: Vec<f64> = (0..=count).map(|i| -angle(i).cos()).collect();
    let mut radii: Vec<f64> = (0..=count).map(|i| angle(i).sin()).collect();
    radii[count] = 0.0;
    strips_along_profile(&stations, &radii).unwrap()
  }

  #[test]
  fn a_sphere_has_its_known_drag_from_every_side()
  {
    for (speed, expected) in SPHERE
    {
      for degrees in [0.0_f64, 35.0, 90.0, 160.0]
      {
        let direction =
          [degrees.to_radians().cos(), 0.0, degrees.to_radians().sin()];
        let stream = stream(scale(&direction, speed), 0.4);
        let total = sphere(300).iter()
          .fold(AerodynamicLoad::zero(), |sum: AerodynamicLoad<f64>, strip|
            sum.add(&stream.strip_load(strip).about_origin(strip.station)));
        let drag = -dot(&total.force, &direction) / (PI * speed * speed);
        assert!((drag - expected).abs() < 6.0e-4 * expected,
          "{speed} {degrees}: {drag}");
        // no lift, and no moment about the centre
        let lift = add_scaled(&total.force, -dot(&total.force, &direction),
          &direction);
        assert!(norm(&lift) < 2.0e-3 * PI * speed * speed);
        assert!(norm(&total.moment) < 2.0e-3 * PI * speed * speed);
      }
    }
  }

  #[test]
  fn fast_molecules_lose_all_their_momentum()
  {
    // s to infinity: a surface that is hit takes rho V (V.n) per area
    let normal = [0.6, 0.0, 0.8];
    let speed = 4.0e3;
    let traction = stream([speed, 0.0, 0.0], 1.0e-6).traction(&normal);
    let expected = -2.0 * speed * speed * 0.6;
    assert!((traction[0] / expected - 1.0).abs() < 1.0e-3);
    assert!(traction[2].abs() < 1.0e-3 * expected.abs());
    let lee = stream([-speed, 0.0, 0.0], 1.0).traction(&normal);
    assert!((lee[0] - 0.6).abs() < 1.0e-14 && (lee[2] - 0.8).abs() < 1.0e-14,
      "an empty lee side pulls with the ambient pressure");
  }

  /// The moment of a strip from its thin parts, for a slope and an oblique
  /// stream.
  #[test]
  fn the_moment_does_not_depend_on_how_a_frustum_is_cut()
  {
    let stream = stream([2.0, 0.5, 1.5], 0.3);
    let whole = AerodynamicStrip::between(0.0, 2.0, 3.0, 0.5).unwrap();
    let mut total = AerodynamicLoad::zero();
    let count = 25;
    for i in 0..count
    {
      let at = |k: usize| 3.0 * k as f64 / count as f64;
      let part = AerodynamicStrip::between(
        at(i), 2.0 - 0.5 * at(i), at(i + 1), 2.0 - 0.5 * at(i + 1)).unwrap();
      total = total.add(&stream.strip_load(&part).about_origin(part.station));
    }
    let load = stream.strip_load(&whole).about_origin(whole.station);
    for i in 0..3
    {
      assert!((load.force[i] - total.force[i]).abs() < 1.0e-11);
      assert!((load.moment[i] - total.moment[i]).abs() < 1.0e-11);
    }
  }

  #[test]
  fn the_bridge_runs_from_continuum_to_free_flight()
  {
    let weights = |kn: f64| bridging_weights(kn);
    assert_eq!(weights(1.0e-9), BridgingWeights { axial: 0.0, normal: 0.0 });
    assert_eq!(weights(0.0), BridgingWeights { axial: 0.0, normal: 0.0 });
    assert_eq!(weights(100.0), BridgingWeights { axial: 1.0, normal: 1.0 });
    assert_eq!(
      weights(f64::INFINITY), BridgingWeights { axial: 1.0, normal: 1.0 });
    // TM-107698 at Kn = 0.01
    let at = weights(0.01);
    let normal = (-0.2998 * 3.3849_f64.powf(1.7128)).exp();
    let axial = (-0.2262 * 3.2042_f64.powf(1.8410)).exp();
    assert!((at.normal - normal).abs() < 1.0e-15);
    assert!((at.axial - axial).abs() < 1.0e-15);
    let mut previous = weights(1.0e-6);
    for i in 1..=900
    {
      let next = weights(10.0_f64.powf(-6.0 + 0.01 * i as f64));
      assert!(next.normal >= previous.normal && next.axial >= previous.axial);
      assert!(next.normal - previous.normal < 0.01, "no jump");
      assert!(next.axial - previous.axial < 0.01, "no jump");
      previous = next;
    }
  }
}
