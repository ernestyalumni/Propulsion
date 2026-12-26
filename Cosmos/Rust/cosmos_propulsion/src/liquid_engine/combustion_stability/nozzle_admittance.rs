//! The choked nozzle as the end of the chamber for longitudinal waves (note,
//! §3).
//!
//! The specific admittance Y = rho a u'/p' at the nozzle entrance says how much
//! of a wave the nozzle takes. Linearized isentropic flow of plane waves
//! through the converging part, a cone with a rounded throat, gives a Riccati
//! equation for Y, integrated from the throat to the entrance. For plane waves
//! only: see §3.2 of the note for what is known about transverse modes. C++
//! twin: `CombustionStability/NozzleAdmittance.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::ode::runge_kutta::classical_4::runge_kutta_4_step;
use cosmos_numerical::root_finding::bracketed::brent_root;

use super::complex_number::ComplexNumber;
use super::{heat_capacity_ratio, positive, CombustionStabilityError};
use crate::liquid_engine::thrust_chamber::chamber_geometry::ChamberGeometry;
use crate::liquid_engine::thrust_chamber::finite_contraction::{
  subsonic_mach_at_area_ratio};

/// Distance from the throat, over the length of the throat arc, at which the
/// integration starts. The error of the start is of its square (note, §3.3).
pub const STARTING_DISTANCE: f64 = 1.0e-5;

/// Runge-Kutta steps from there to the end of the arc, for each radian of
/// [`MAXIMUM_PHASE`] and at least for one; the cone is integrated with steps of
/// the same size in the logarithm of the distance.
pub const STEPS_PER_RADIAN: f64 = 400.0;

/// The largest phase, rad, for which the admittance is computed: the angular
/// frequency times the time that the gas needs for the length of the nozzle at
/// its entrance speed, or over the velocity gradient at the throat. An estimate
/// that catches a frequency in the wrong unit; a plane wave this short does not
/// exist in a nozzle.
pub const MAXIMUM_PHASE: f64 = 1000.0;

/// The largest attenuation with which the chamber is said to have a
/// longitudinal mode: a wave then returns from the nozzle with the share e^{-2}
/// of its amplitude. A convention.
pub const MAXIMUM_ATTENUATION: f64 = 1.0;

/// The phase of the echo is followed in steps of the angular frequency that turn
/// a wave by this much, rad, over the lengths of cylinder and nozzle. Small
/// against the quarter turn at which half turns could be miscounted.
pub const FREQUENCY_STEP: f64 = 0.25;

const MAXIMUM_ROOT_ITERATIONS: usize = 100;

/// Y = (gamma - 1) M / 2, the admittance of a choked nozzle that is short
/// compared with the wave (note, §3.1).
pub fn compact_nozzle_admittance<T: RealField>(
  entrance_mach: T,
  heat_capacity_ratio: T) -> T
{
  (heat_capacity_ratio - T::one()) * entrance_mach / T::from_f64(2.0)
}

/// The converging part of a choked nozzle: a cone, and a circular arc that ends
/// it at the throat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvergentNozzle<T: RealField>
{
  heat_capacity_ratio: T,
  entrance_radius: T,
  throat_radius: T,
  half_angle: T,
  throat_curvature_radius: T,
  entrance_mach: T,
}

/// What a nozzle does to a plane wave at its entrance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NozzleEnd<T: RealField>
{
  /// Y = rho a u'/p'.
  pub admittance: ComplexNumber<T>,
}

impl<T: RealField> NozzleEnd<T>
{
  /// artanh of Y, real part: minus the logarithm of the amplitude with which a
  /// wave returns, over two. Equal to the real part of a small admittance.
  pub fn attenuation(&self) -> T
  {
    let one = ComplexNumber::one();
    ((one + self.admittance).modulus() / (one - self.admittance).modulus())
      .natural_logarithm() / T::from_f64(2.0)
  }

  /// artanh of Y, imaginary part, rad, in (-pi/2, pi/2]: the wave returns as if
  /// it had travelled farther by this phase each way. One admittance does not
  /// tell whole half turns; [`ConvergentNozzle::longitudinal_end`] counts them
  /// by following the phase from rest (note, §3.4).
  pub fn reflection_phase(&self) -> T
  {
    let one = T::one();
    let two = T::from_f64(2.0);
    let Self { admittance: ComplexNumber { real, imaginary } } = *self;
    ComplexNumber::new(
      (one + real) * (one - real) - imaginary * imaginary, two * imaginary)
      .argument() / two
  }
}

/// The wall at one place of the converging part.
struct Station<T>
{
  /// m.
  radius: T,
  /// d radius / d distance from the throat.
  slope: T,
}

impl<T: RealField> ConvergentNozzle<T>
{
  /// Isentropic exponent; radii of chamber and throat, m; half-angle of the
  /// cone, rad, in (0, pi/2); radius of the wall curvature at the throat, m.
  /// Arc and cone must fit between the two radii.
  pub fn new(
    gamma: T,
    entrance_radius: T,
    throat_radius: T,
    half_angle: T,
    throat_curvature_radius: T) -> Result<Self, CombustionStabilityError>
  {
    use CombustionStabilityError::*;
    heat_capacity_ratio(gamma)?;
    positive(entrance_radius, NonPositiveLength)?;
    positive(throat_radius, NonPositiveLength)?;
    positive(throat_curvature_radius, NonPositiveLength)?;
    if !(half_angle > T::zero()
      && half_angle < T::pi() / T::from_f64(2.0))
    {
      return Err(ConeAngleOutOfRange);
    }
    let end_of_arc = throat_radius
      + throat_curvature_radius * (T::one() - half_angle.cosine());
    if !(end_of_arc <= entrance_radius)
    {
      return Err(ContourDoesNotFit);
    }
    let ratio = entrance_radius / throat_radius;
    let entrance_mach = subsonic_mach_at_area_ratio(ratio * ratio, gamma);
    super::subsonic_mach(entrance_mach)?;
    Ok(Self
    {
      heat_capacity_ratio: gamma,
      entrance_radius,
      throat_radius,
      half_angle,
      throat_curvature_radius,
      entrance_mach,
    })
  }

  /// The nozzle of a chamber whose throat is rounded with this radius, m. The
  /// rounding moves the throat downstream by the radius times the tangent of
  /// half the cone angle.
  pub fn of_chamber(
    geometry: &ChamberGeometry<T>,
    gamma: T,
    throat_curvature_radius: T) -> Result<Self, CombustionStabilityError>
  {
    Self::new(
      gamma,
      geometry.chamber_radius(),
      geometry.throat_radius(),
      geometry.convergent_half_angle(),
      throat_curvature_radius,
    )
  }

  /// Of the mean flow.
  pub fn entrance_mach(&self) -> T { self.entrance_mach }
  pub fn heat_capacity_ratio(&self) -> T { self.heat_capacity_ratio }
  /// m.
  pub fn entrance_radius(&self) -> T { self.entrance_radius }

  /// Of the arc along the axis, m.
  fn arc_length(&self) -> T
  {
    self.throat_curvature_radius * self.half_angle.sine()
  }

  /// Where arc and cone meet, m.
  fn arc_end_radius(&self) -> T
  {
    self.throat_radius
      + self.throat_curvature_radius * (T::one() - self.half_angle.cosine())
  }

  /// From the entrance to the throat, m.
  pub fn length(&self) -> T
  {
    self.arc_length()
      + (self.entrance_radius - self.arc_end_radius())
        / self.half_angle.tangent()
  }

  /// The wall at a distance from the throat, m.
  fn station(&self, distance: T, on_arc: bool) -> Station<T>
  {
    if on_arc
    {
      let curvature = self.throat_curvature_radius;
      let root = ((curvature - distance) * (curvature + distance))
        .square_root();
      // R_c - root without cancellation.
      Station
      {
        radius: self.throat_radius
          + distance * distance / (curvature + root),
        slope: distance / root,
      }
    }
    else
    {
      let slope = self.half_angle.tangent();
      Station
      {
        radius: self.arc_end_radius()
          + (distance - self.arc_length()) * slope,
        slope,
      }
    }
  }

  /// The end condition for plane waves e^{i omega t}. The angular frequency in
  /// rad/s may be zero; the speed of sound, m/s, is that at the entrance.
  pub fn end_condition(
    &self,
    angular_frequency: T,
    speed_of_sound: T)
    -> Result<NozzleEnd<T>, CombustionStabilityError>
  {
    positive(
      speed_of_sound, CombustionStabilityError::NonPositiveSpeedOfSound)?;
    let zero = T::zero();
    let one = T::one();
    let two = T::from_f64(2.0);
    let gamma = self.heat_capacity_ratio;
    let half_excess = (gamma - one) / two;
    let length = self.length();
    let arc_length = self.arc_length();
    // omega / a, 1/m. Velocities are in units of a.
    let wavenumber = angular_frequency / speed_of_sound;
    let entrance_mach = self.entrance_mach;
    let total = one + half_excess * entrance_mach * entrance_mach;
    // At the throat: dM/dx = sqrt((gamma + 1)/(2 R_t R_c)), and dU/dx.
    let mach_slope = ((gamma + one)
      / (two * self.throat_radius * self.throat_curvature_radius))
      .square_root();
    let throat_gradient = (total / (one + half_excess)).square_root()
      * two / (gamma + one) * mach_slope;
    let phase = wavenumber
      * (length / entrance_mach).maximum(one / throat_gradient);
    if !(phase >= zero && phase <= T::from_f64(MAXIMUM_PHASE))
    {
      return Err(CombustionStabilityError::AngularFrequencyOutOfRange);
    }

    let start = T::from_f64(STARTING_DISTANCE);
    let at_throat = ComplexNumber::new(
      (gamma - one) * throat_gradient, wavenumber)
      / ComplexNumber::new(two * throat_gradient, wavenumber);
    // The state: nu/P with nu = u'/u, and 1 - M, which keeps its digits near
    // the throat.
    let mut state =
      [at_throat.real, at_throat.imaginary, mach_slope * start * arc_length];

    // The independent variable is the logarithm of the distance from the throat
    // over the length of the arc.
    let start_logarithm = start.natural_logarithm();
    let steps = T::from_f64(STEPS_PER_RADIAN) * phase.maximum(one);
    let entrance = (length / arc_length).natural_logarithm();
    for (from, to, on_arc) in
      [(start_logarithm, zero, true), (zero, entrance, false)]
    {
      let count = (steps * (to - from) / (zero - start_logarithm))
        .to_f64().ceil().max(1.0);
      let step = (to - from) / T::from_f64(count);
      let rate = |logarithm: T, state: &[T; 3]| -> [T; 3]
      {
        let distance = arc_length * logarithm.exponential();
        let wall = self.station(distance, on_arc);
        let ratio = ComplexNumber::new(state[0], state[1]);
        let mach = one - state[2];
        let temperature = one + half_excess * mach * mach;
        let sound_squared = total / temperature;
        let sound = sound_squared.square_root();
        let velocity = mach * sound;
        // 1 - M^2.
        let gap = state[2] * (two - state[2]);
        let mach_loss =
          mach * temperature / gap * two * wall.slope / wall.radius;
        let gradient = sound / temperature * mach_loss;
        let bracket = ComplexNumber::new(zero, wavenumber)
          * (ratio - ComplexNumber::one())
          + (ratio.scaled(two) - ComplexNumber::from_real(gamma - one))
            .scaled(gradient);
        let pressure_slope =
          bracket.scaled(zero - velocity / (sound_squared * gap));
        let upstream = (ComplexNumber::new(zero, wavenumber / velocity)
          + (ComplexNumber::one() + ratio) * pressure_slope)
          .scaled(distance);
        [upstream.real, upstream.imaginary, distance * mach_loss]
      };
      for i in 0..count as usize
      {
        let logarithm = from + T::from_f64(i as f64) * step;
        state = runge_kutta_4_step(&rate, logarithm, &state, step);
      }
    }
    // The Mach number of the area ratio is exact, the integrated one is not.
    let admittance =
      ComplexNumber::new(state[0], state[1]).scaled(entrance_mach);
    if admittance.is_finite()
    {
      Ok(NozzleEnd { admittance })
    }
    else
    {
      Err(CombustionStabilityError::NonFiniteAdmittance)
    }
  }

  /// The longitudinal mode with `half_waves` >= 1 of a chamber with a cylinder
  /// of this length, m, and this nozzle: its frequency, the length of the
  /// closed cylinder that sounds the same, and the damping by the nozzle (note,
  /// §3.4). The half waves are counted by following the echo from rest up to
  /// the mode, which takes some 13 `half_waves` evaluations of the end
  /// condition. An error if so little of the wave returns that there is no such
  /// mode.
  pub fn longitudinal_end(
    &self,
    cylinder_length: T,
    speed_of_sound: T,
    half_waves: usize)
    -> Result<LongitudinalEnd<T>, CombustionStabilityError>
  {
    positive(cylinder_length, CombustionStabilityError::NonPositiveLength)?;
    positive(
      speed_of_sound, CombustionStabilityError::NonPositiveSpeedOfSound)?;
    if half_waves == 0
    {
      return Err(CombustionStabilityError::NotALongitudinalMode);
    }
    let turns = T::from_f64(half_waves as f64) * T::pi();
    // The phase at a frequency, with as many half turns as bring it next to
    // the phase at a neighbouring one.
    let phase = |angular_frequency: T, neighbour: T|
    {
      let end = self.end_condition(angular_frequency, speed_of_sound)?;
      let phase = end.reflection_phase();
      let half_turns = ((neighbour - phase) / T::pi()).to_f64().round();
      Ok(phase + T::from_f64(half_turns) * T::pi())
    };
    let phase_error = |angular_frequency: T, phase: T|
      angular_frequency * cylinder_length / speed_of_sound + phase - turns;

    let step = T::from_f64(FREQUENCY_STEP) * speed_of_sound
      / (cylinder_length + self.length());
    // The nozzle delays the echo by a third of its length or more, so the mode
    // comes before three times q pi.
    let most = (4.0 * turns.to_f64() / FREQUENCY_STEP).ceil() as usize;
    let mut below = T::zero();
    let mut phase_below = T::zero();
    let mut above = None;
    for i in 1..=most
    {
      let next = T::from_f64(i as f64) * step;
      let phase_next = phase(next, phase_below)?;
      if phase_error(next, phase_next) >= T::zero()
      {
        above = Some(next);
        break;
      }
      below = next;
      phase_below = phase_next;
    }
    let above = above.ok_or(CombustionStabilityError::NoStandingWave)?;
    let angular_frequency = brent_root(
      |omega| match phase(omega, phase_below)
      {
        Ok(phase) => phase_error(omega, phase),
        Err::<T, CombustionStabilityError>(_) => T::from_f64(f64::NAN),
      },
      below, above, T::zero(), MAXIMUM_ROOT_ITERATIONS)
      .map_err(|_| CombustionStabilityError::AngularFrequencyOutOfRange)?;
    let end = self.end_condition(angular_frequency, speed_of_sound)?;
    if !(end.attenuation() <= T::from_f64(MAXIMUM_ATTENUATION))
    {
      return Err(CombustionStabilityError::NoStandingWave);
    }
    Ok(LongitudinalEnd
    {
      angular_frequency,
      acoustic_length: turns * speed_of_sound / angular_frequency,
      attenuation: end.attenuation(),
    })
  }
}

/// What a nozzle makes of a longitudinal mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LongitudinalEnd<T: RealField>
{
  /// Of the mode without damping, rad/s.
  pub angular_frequency: T,
  /// Length of the closed cylinder with the same frequency, m.
  pub acoustic_length: T,
  /// [`NozzleEnd::attenuation`] at that frequency: it takes the place of the
  /// real part of the admittance in the damping rate.
  pub attenuation: T,
}

#[cfg(test)]
mod tests
{
  use super::*;
  use core::f64::consts::PI;

  type Complex = ComplexNumber<f64>;

  /// Contraction 4 to 1, 30 degrees, throat rounded with its own radius.
  fn nozzle() -> ConvergentNozzle<f64>
  {
    ConvergentNozzle::new(1.2, 0.2, 0.1, PI / 6.0, 0.1).unwrap()
  }

  #[test]
  fn arc_and_cone_join_smoothly_and_span_the_radii()
  {
    let nozzle = nozzle();
    let junction = nozzle.arc_length();
    let (arc, cone) =
      (nozzle.station(junction, true), nozzle.station(junction, false));
    assert!((arc.radius - cone.radius).abs() < 1.0e-16);
    assert!((arc.slope - cone.slope).abs() < 1.0e-15);
    assert_eq!(nozzle.station(0.0, true).radius, 0.1);
    let entrance = nozzle.station(nozzle.length(), false).radius;
    assert!((entrance - 0.2).abs() < 1.0e-16);
    // The chamber geometry has a sharp throat; rounding adds R tan(angle/2).
    let geometry =
      ChamberGeometry::new(PI * 0.01, 4.0, PI / 6.0, 0.4).unwrap();
    let same = ConvergentNozzle::of_chamber(&geometry, 1.2, 0.1).unwrap();
    assert!((same.length() / nozzle.length() - 1.0).abs() < 1.0e-14);
    let added = same.length() - geometry.convergent_length();
    assert!((added - 0.1 * (PI / 12.0).tan()).abs() < 1.0e-15);
    let mach = subsonic_mach_at_area_ratio(4.0, 1.2);
    assert!((nozzle.entrance_mach() - mach).abs() < 1.0e-14);
  }

  #[test]
  fn a_long_wave_sees_a_compact_nozzle()
  {
    for (gamma, entrance) in [(1.14, 0.3), (1.2, 0.2), (1.4, 0.13)]
    {
      let nozzle =
        ConvergentNozzle::new(gamma, entrance, 0.1, PI / 6.0, 0.05).unwrap();
      let steady = nozzle.end_condition(0.0, 1200.0).unwrap();
      let compact = compact_nozzle_admittance(nozzle.entrance_mach(), gamma);
      let error = steady.admittance.real / compact - 1.0;
      assert!(error.abs() < 1.0e-14, "{gamma} {error}");
      assert_eq!(steady.admittance.imaginary, 0.0);
      assert_eq!(steady.reflection_phase(), 0.0);
      // The real part rises with the square of a small frequency.
      let excess = |omega: f64| nozzle.end_condition(omega, 1200.0).unwrap()
        .admittance.real - steady.admittance.real;
      let ratio = excess(200.0) / excess(100.0);
      assert!((ratio - 4.0).abs() < 0.05, "{gamma} {ratio}");
    }
  }

  #[test]
  fn at_low_frequency_the_nozzle_stores_gas_like_a_spring()
  {
    // Im Y = omega V/(a S), nearly; V from the wall by the trapezoidal rule.
    let volume = |nozzle: &ConvergentNozzle<f64>|
    {
      let points = 20_000;
      let step = nozzle.length() / points as f64;
      (0..points).map(|i|
      {
        let distance = (i as f64 + 0.5) * step;
        let on_arc = distance < nozzle.arc_length();
        nozzle.station(distance, on_arc).radius.powi(2) * step
      }).sum::<f64>() / nozzle.entrance_radius().powi(2)
    };
    for (entrance, tolerance) in [(0.2, 0.06), (0.3, 0.03), (0.5, 0.01)]
    {
      let nozzle =
        ConvergentNozzle::new(1.2, entrance, 0.1, PI / 4.0, 0.1).unwrap();
      let omega = 1.0e-2;
      let end = nozzle.end_condition(omega, 1.0).unwrap();
      let ratio = end.admittance.imaginary / (omega * volume(&nozzle));
      assert!((ratio - 1.0).abs() < tolerance, "{entrance} {ratio}");
      assert!((end.reflection_phase() / end.admittance.imaginary - 1.0)
        .abs() < 1.0e-3);
    }
  }

  #[test]
  fn a_short_wave_leaves_without_an_echo()
  {
    let nozzle = nozzle();
    let echo = |omega: f64|
      (nozzle.end_condition(omega, 1.0).unwrap().admittance - Complex::one())
        .modulus();
    assert!(echo(50.0) < 0.1 && echo(100.0) < 0.05 && echo(400.0) < 0.012);
  }

  #[test]
  fn a_wave_that_returns_has_seen_the_volume_of_the_nozzle()
  {
    // V/(pi R^2) = 0.108050859 m, from the contour with SciPy 1.18.1. The
    // reflected wave turns through a half turn on the way.
    let nozzle = nozzle();
    let mut previous = 0.0;
    let mut phase = 0.0;
    for i in 1..53
    {
      let omega = 0.25 * i as f64;
      let end = nozzle.end_condition(omega, 1.0).unwrap();
      let half_turns = ((phase - end.reflection_phase()) / PI).round();
      phase = end.reflection_phase() + half_turns * PI;
      let ratio = phase / (omega * 0.108050859);
      assert!((0.94..1.04).contains(&ratio), "{omega} {ratio}");
      assert!(end.attenuation() > previous);
      previous = end.attenuation();
    }
    assert!(previous < 1.0);
    assert!(nozzle.end_condition(12.0, 1.0).unwrap().admittance.real > 1.0);
  }

  #[test]
  fn values_agree_with_an_independent_integration()
  {
    // SciPy 1.18.1, solve_ivp DOP853 at rtol 1e-10, on the two linear equations
    // for velocity and pressure, with the Mach number from the local area by
    // brentq. Gamma, entrance radius, angle in degrees, curvature radius over a
    // throat of radius 1, omega R_t / a.
    let table = [
      (1.2, 2.0, 30.0, 1.0, 0.5, 0.12355890840, 0.57935847092),
      (1.2, 2.0, 30.0, 1.0, 1.5, 1.11997908535, -0.01721388525),
      (1.1355, 1.5811388, 30.0, 1.5, 0.3, 0.04941174258, 0.24486600691),
      (1.1355, 1.5811388, 30.0, 1.5, 0.7, 0.21885331824, 0.55793031712),
      (1.25, 5.4, 45.0, 2.0, 0.3, 0.03712006921, 0.66858502170),
      (1.4, 1.2, 20.0, 0.5, 0.8, 0.22331071882, 0.44797553174)];
    for (gamma, entrance, degrees, curvature, omega, real, imaginary) in table
    {
      let angle: f64 = degrees * PI / 180.0;
      let nozzle =
        ConvergentNozzle::new(gamma, entrance, 1.0, angle, curvature).unwrap();
      let found = nozzle.end_condition(omega, 1.0).unwrap();
      let error =
        (found.admittance - Complex::new(real, imaginary)).modulus();
      assert!(error < 3.0e-9, "{gamma} {omega} {error}");
      // The logarithm of the reflection.
      let ratio = (Complex::one() + found.admittance)
        / (Complex::one() - found.admittance);
      let phase = ratio.argument() / 2.0;
      assert!((found.reflection_phase() - phase).abs() < 1.0e-14);
      assert!((found.attenuation() - ratio.modulus().ln() / 2.0).abs()
        < 1.0e-14);
      let narrow = ConvergentNozzle::new(
        gamma as f32, entrance as f32, 1.0, angle as f32, curvature as f32)
        .unwrap().end_condition(omega as f32, 1.0).unwrap().admittance;
      assert!((narrow.real as f64 - real).abs() < 1.0e-4, "{narrow:?}");
      assert!((narrow.imaginary as f64 - imaginary).abs() < 1.0e-4);
    }
  }

  #[test]
  fn only_the_frequency_times_length_over_the_speed_of_sound_matters()
  {
    let twice =
      ConvergentNozzle::new(1.2, 0.4, 0.2, PI / 6.0, 0.2).unwrap();
    let a = nozzle().end_condition(9000.0, 1250.0).unwrap();
    let b = twice.end_condition(9000.0, 2500.0).unwrap();
    assert!((a.admittance - b.admittance).modulus() < 1.0e-13);
  }

  #[test]
  fn the_mode_is_a_standing_wave_that_meets_the_nozzle()
  {
    let nozzle = nozzle();
    let (length, a) = (1.1, 1200.0);
    for half_waves in [1_usize, 2, 4]
    {
      let end = nozzle.longitudinal_end(length, a, half_waves).unwrap();
      let wavenumber = end.angular_frequency / a;
      // The wave cosh((attenuation + i phase) x/L), whose admittance at the end
      // is u'/(a P) = -tanh of the same, taken into the nozzle.
      let at_end =
        Complex::new(end.attenuation, 0.0 - wavenumber * length);
      let tangent = (at_end.exponential() - (-at_end).exponential())
        / (at_end.exponential() + (-at_end).exponential());
      let admittance =
        nozzle.end_condition(end.angular_frequency, a).unwrap().admittance;
      assert!((tangent - admittance).modulus() < 1.0e-9, "{half_waves}");
      let turns = end.acoustic_length * wavenumber / PI;
      assert!((turns - half_waves as f64).abs() < 1.0e-12);
      assert!(end.acoustic_length > length);
    }
  }

  #[test]
  fn no_mode_is_lost_where_the_echo_vanishes_inside_the_nozzle()
  {
    // e^{2ikL}(1 + Y)/(1 - Y) is real and positive for a standing wave and has
    // no half turns to count. A scan finds every one of them. A phase that is
    // followed along this nozzle, not in the frequency, loses the fourth. The
    // third returns too little.
    let nozzle = ConvergentNozzle::new(
      1.2083, 0.1888, 0.1, 56.1 * PI / 180.0, 0.0058).unwrap();
    let length = 0.14;
    let turned = |omega: f64|
    {
      let y = nozzle.end_condition(omega, 1.0).unwrap().admittance;
      Complex::new(0.0, 2.0 * omega * length).exponential()
        * (Complex::one() + y) * (Complex::one() - y).conjugate()
    };
    let step = 0.1;
    let mut scanned = Vec::new();
    for i in 1..700
    {
      let (low, high) = (i as f64 * step, (i as f64 + 1.0) * step);
      let (before, after) = (turned(low), turned(high));
      if after.real > 0.0 && before.imaginary * after.imaginary < 0.0
        && nozzle.end_condition(low, 1.0).unwrap().attenuation() < 1.0
      {
        scanned.push((low, high));
      }
    }
    assert_eq!(scanned.len(), 3, "{scanned:?}");
    for (half_waves, (low, high)) in [1, 2, 4].into_iter().zip(scanned)
    {
      let end = nozzle.longitudinal_end(length, 1.0, half_waves).unwrap();
      let omega = end.angular_frequency;
      assert!((low..high).contains(&omega), "{half_waves} {omega} {low}");
      assert!(turned(omega).imaginary.abs() < 1.0e-12);
    }
    assert_eq!(
      nozzle.longitudinal_end(length, 1.0, 3),
      Err(CombustionStabilityError::NoStandingWave));
  }

  #[test]
  fn sutton_chapter_9_problem_1_with_its_nozzle()
  {
    // 0.27 m by 0.5 m, throat of 0.05 m in diameter rounded with 0.05 m, 45
    // degrees. SciPy 1.18.1: omega/a = 5.7529 1/m, acoustic length 0.5461 m.
    let nozzle =
      ConvergentNozzle::new(1.2, 0.135, 0.025, PI / 4.0, 0.05).unwrap();
    let end = nozzle.longitudinal_end(0.5, 1181.8755, 1).unwrap();
    assert!((end.angular_frequency / 1181.8755 / 5.7529 - 1.0).abs() < 2e-5);
    assert!((end.acoustic_length - 0.5461).abs() < 5.0e-5);
  }

  #[test]
  fn impossible_nozzles_and_frequencies_are_refused()
  {
    use CombustionStabilityError::*;
    let new = ConvergentNozzle::<f64>::new;
    assert_eq!(
      new(1.0, 0.2, 0.1, 0.5, 0.1), Err(HeatCapacityRatioNotAboveOne));
    for bad in [0.0, -0.1, f64::NAN]
    {
      assert_eq!(new(1.2, bad, 0.1, 0.5, 0.1), Err(NonPositiveLength));
      assert_eq!(new(1.2, 0.2, bad, 0.5, 0.1), Err(NonPositiveLength));
      assert_eq!(new(1.2, 0.2, 0.1, 0.5, bad), Err(NonPositiveLength));
      assert_eq!(new(1.2, 0.2, 0.1, bad, 0.1), Err(ConeAngleOutOfRange));
    }
    // Degrees instead of radians, and a chamber as narrow as the throat.
    assert_eq!(new(1.2, 0.2, 0.1, 30.0, 0.1), Err(ConeAngleOutOfRange));
    assert_eq!(new(1.2, 0.1, 0.1, 0.5, 0.1), Err(ContourDoesNotFit));
    assert_eq!(new(1.2, 0.2, 0.1, 1.5, 0.2), Err(ContourDoesNotFit));
    let nozzle = nozzle();
    for omega in [-1.0, f64::NAN, 1.0e9]
    {
      let result = nozzle.end_condition(omega, 1200.0);
      assert_eq!(result, Err(AngularFrequencyOutOfRange));
    }
    assert_eq!(
      nozzle.end_condition(1.0, 0.0), Err(NonPositiveSpeedOfSound));
    assert_eq!(
      nozzle.longitudinal_end(1.0, 1200.0, 0), Err(NotALongitudinalMode));
    assert_eq!(
      nozzle.longitudinal_end(1.1, 1200.0, 6), Err(NoStandingWave));
    assert_eq!(
      nozzle.longitudinal_end(0.0, 1200.0, 1), Err(NonPositiveLength));
  }
}
