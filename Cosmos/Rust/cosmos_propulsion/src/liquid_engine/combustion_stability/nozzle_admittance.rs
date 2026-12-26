//! The choked nozzle as the end of the chamber for longitudinal waves (note,
//! §3).
//!
//! The specific admittance Y = rho a u'/p' at the nozzle entrance says how much
//! of a wave the nozzle takes: its real part damps, its imaginary part
//! lengthens the chamber. Linearized isentropic flow through a nozzle whose
//! velocity grows linearly gives a Riccati equation, integrated from the throat
//! to the entrance. For plane waves only: see §3.2 of the note for what is known
//! about transverse modes.
//! C++ twin: `CombustionStability/NozzleAdmittance.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::ode::runge_kutta::classical_4::runge_kutta_4_step;
use cosmos_numerical::root_finding::bracketed::brent_root;

use super::complex_number::ComplexNumber;
use super::{
  heat_capacity_ratio, positive, subsonic_mach, CombustionStabilityError};

/// Distance from the throat, over the nozzle length, at which the integration
/// starts. The error of the start is of its square (note, §3.2).
pub const STARTING_DISTANCE: f64 = 1.0e-4;

/// Runge-Kutta steps per radian that the slowest wave turns at the entrance.
pub const STEPS_PER_RADIAN: f64 = 400.0;

/// The largest phase omega l / (a M), rad, for which the admittance is
/// computed. An estimate that catches a frequency in the wrong unit; a plane
/// wave this short does not exist in a nozzle.
pub const MAXIMUM_PHASE: f64 = 1000.0;

const MAXIMUM_ROOT_ITERATIONS: usize = 100;

/// Y = (gamma - 1) M / 2, the admittance of a choked nozzle that is short
/// compared with the wave (note, §3.1).
pub fn compact_nozzle_admittance<T: RealField>(
  entrance_mach: T,
  heat_capacity_ratio: T) -> T
{
  (heat_capacity_ratio - T::one()) * entrance_mach / T::from_f64(2.0)
}

/// The converging part of a choked nozzle in which the velocity grows linearly
/// with distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvergentNozzle<T: RealField>
{
  entrance_mach: T,
  heat_capacity_ratio: T,
  length: T,
}

impl<T: RealField> ConvergentNozzle<T>
{
  /// Mach number at the entrance, isentropic exponent, and length from the
  /// entrance to the throat in m.
  pub fn new(
    entrance_mach: T,
    gamma: T,
    length: T) -> Result<Self, CombustionStabilityError>
  {
    subsonic_mach(entrance_mach)?;
    heat_capacity_ratio(gamma)?;
    positive(length, CombustionStabilityError::NonPositiveLength)?;
    Ok(Self { entrance_mach, heat_capacity_ratio: gamma, length })
  }

  pub fn entrance_mach(&self) -> T { self.entrance_mach }
  pub fn heat_capacity_ratio(&self) -> T { self.heat_capacity_ratio }
  /// m.
  pub fn length(&self) -> T { self.length }

  /// Velocity at the throat over the speed of sound at the entrance.
  fn throat_velocity(&self) -> T
  {
    let one = T::one();
    let gamma = self.heat_capacity_ratio;
    ((T::from_f64(2.0)
      + (gamma - one) * self.entrance_mach * self.entrance_mach)
      / (gamma + one)).square_root()
  }

  /// Y at the entrance for plane waves e^{i omega t}. The angular frequency in
  /// rad/s may be zero; the speed of sound, m/s, is that at the entrance.
  pub fn admittance(
    &self,
    angular_frequency: T,
    speed_of_sound: T)
    -> Result<ComplexNumber<T>, CombustionStabilityError>
  {
    positive(
      speed_of_sound, CombustionStabilityError::NonPositiveSpeedOfSound)?;
    let frequency = angular_frequency * self.length / speed_of_sound;
    let phase = frequency / self.entrance_mach;
    if !(phase >= T::zero() && phase <= T::from_f64(MAXIMUM_PHASE))
    {
      return Err(CombustionStabilityError::AngularFrequencyOutOfRange);
    }
    let one = T::one();
    let two = T::from_f64(2.0);
    let gamma = self.heat_capacity_ratio;
    let throat_velocity = self.throat_velocity();
    let slope = throat_velocity - self.entrance_mach;
    let complex = ComplexNumber::new;

    let at_throat = complex((gamma - one) * slope, frequency)
      / complex(two * slope, frequency);
    let slope_at_throat = complex(T::zero(), -frequency / throat_velocity)
      / (ComplexNumber::one()
        + (ComplexNumber::one() + at_throat)
          * complex(two * slope, frequency).scaled(
            one / ((gamma + one) * slope)));
    let start = T::from_f64(STARTING_DISTANCE);
    let ratio = at_throat - slope_at_throat.scaled(start);

    let rate = |logarithm: T, state: &[T; 2]| -> [T; 2]
    {
      let from_throat = start * logarithm.exponential();
      let ratio = complex(state[0], state[1]);
      let velocity = throat_velocity - slope * from_throat;
      let bracket =
        complex(T::zero(), frequency) * (ratio - ComplexNumber::one())
        + (ratio.scaled(two) - ComplexNumber::from_real(gamma - one))
          .scaled(slope);
      let gap = (gamma + one) / two
        * slope * from_throat * (throat_velocity + velocity);
      let pressure_slope = bracket.scaled(-velocity / gap);
      let toward_throat = complex(T::zero(), -frequency / velocity)
        - (ComplexNumber::one() + ratio) * pressure_slope;
      let upstream = toward_throat.scaled(-from_throat);
      [upstream.real, upstream.imaginary]
    };
    let steps = (T::from_f64(STEPS_PER_RADIAN) * phase.maximum(one))
      .to_f64()
      .ceil();
    let end = -start.natural_logarithm();
    let step = end / T::from_f64(steps);
    let mut state = [ratio.real, ratio.imaginary];
    for i in 0..steps as usize
    {
      let logarithm = T::from_f64(i as f64) * step;
      state = runge_kutta_4_step(&rate, logarithm, &state, step);
    }
    Ok(complex(state[0], state[1]).scaled(self.entrance_mach))
  }

  /// The longitudinal mode with `half_waves` >= 1 of a chamber with a cylinder
  /// of this length, m, and this nozzle: its frequency, the length of the closed
  /// cylinder that sounds the same, and the resistive part of the admittance
  /// there (note, §3.3).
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
    let half = T::from_f64(0.5);
    let unit = T::pi() * speed_of_sound / cylinder_length;
    let harmonic = T::from_f64(half_waves as f64);
    let highest = (harmonic + half) * unit;
    self.admittance(highest, speed_of_sound)?;
    // The admittance exists on the whole bracket, since it does at its top.
    let phase_error = |angular_frequency: T|
    {
      match self.admittance(angular_frequency, speed_of_sound)
      {
        Ok(admittance) =>
          angular_frequency * cylinder_length / speed_of_sound
            + admittance.imaginary.arctangent()
            - harmonic * T::pi(),
        Err(_) => T::from_f64(f64::NAN),
      }
    };
    let angular_frequency = brent_root(
      phase_error,
      (harmonic - half) * unit,
      highest,
      T::zero(),
      MAXIMUM_ROOT_ITERATIONS,
    ).map_err(|_| CombustionStabilityError::AngularFrequencyOutOfRange)?;
    let admittance = self.admittance(angular_frequency, speed_of_sound)?;
    Ok(LongitudinalEnd
    {
      angular_frequency,
      acoustic_length:
        harmonic * T::pi() * speed_of_sound / angular_frequency,
      resistive_admittance: admittance.real,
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
  /// Real part of the specific admittance at that frequency.
  pub resistive_admittance: T,
}

#[cfg(test)]
mod tests
{
  use super::*;
  use core::f64::consts::PI;
  use cosmos_numerical::quadrature::gauss_legendre::integrate;
  use crate::solid_rocket_motor::compressible_flow::area_ratio_at_mach;

  /// Nozzle volume over entrance area and length, by quadrature of the area.
  fn relative_volume(mach: f64, gamma: f64) -> f64
  {
    let nozzle = ConvergentNozzle::new(mach, gamma, 1.0).unwrap();
    let throat = nozzle.throat_velocity();
    let at = |xi: f64|
    {
      let velocity = mach + (throat - mach) * xi;
      let speed_of_sound_squared =
        1.0 + (gamma - 1.0) / 2.0 * (mach * mach - velocity * velocity);
      area_ratio_at_mach(velocity / speed_of_sound_squared.sqrt(), gamma)
    };
    integrate(at, 0.0, 1.0, 20).unwrap() / at(0.0)
  }

  #[test]
  fn a_long_wave_sees_a_compact_nozzle()
  {
    for (mach, gamma) in [(0.05_f64, 1.14), (0.25, 1.2), (0.6, 1.4)]
    {
      let nozzle = ConvergentNozzle::new(mach, gamma, 0.2).unwrap();
      let steady = nozzle.admittance(0.0, 1200.0).unwrap();
      let compact = compact_nozzle_admittance(mach, gamma);
      assert!((steady.real / compact - 1.0).abs() < 1.0e-12);
      assert_eq!(steady.imaginary, 0.0);
      // The real part rises with the square of a small frequency.
      let excess = |omega: f64|
        nozzle.admittance(omega, 1200.0).unwrap().real - compact;
      let ratio = excess(80.0) / excess(40.0);
      assert!((ratio - 4.0).abs() < 0.05, "{mach} {ratio}");
    }
  }

  #[test]
  fn at_low_frequency_the_nozzle_is_nearly_a_spring_with_its_volume()
  {
    // The volume is 4 to 11 percent too large, because the gas near the throat
    // follows with a delay (note, §3.2).
    for mach in [0.35, 0.25, 0.1, 0.05, 0.02]
    {
      let nozzle = ConvergentNozzle::new(mach, 1.2, 1.0).unwrap();
      let omega = 1.0e-3;
      let imaginary = nozzle.admittance(omega, 1.0).unwrap().imaginary;
      let ratio = imaginary / (omega * relative_volume(mach, 1.2));
      assert!((0.88..0.97).contains(&ratio), "{mach} {ratio}");
    }
  }

  #[test]
  fn a_short_wave_leaves_without_an_echo()
  {
    let nozzle = ConvergentNozzle::new(0.3, 1.2, 1.0).unwrap();
    let echo = |omega: f64| (nozzle.admittance(omega, 1.0).unwrap()
      - ComplexNumber::one()).modulus();
    for omega in [20.0, 40.0, 80.0]
    {
      // It falls as the wavelength.
      let ratio = echo(omega) / echo(2.0 * omega);
      assert!((ratio - 2.0).abs() < 0.05, "{omega} {ratio}");
    }
    assert!(echo(160.0) < 0.012, "{}", echo(160.0));
  }

  #[test]
  fn values_agree_with_an_independent_integration()
  {
    // SciPy 1.18.1, solve_ivp DOP853 at rtol 1e-10 on the same equations in
    // stagnation units, gamma = 1.2, length 0.5; frequencies are omega l / a0
    // with a0 the stagnation speed of sound.
    let table = [
      (0.15, 1.5, 0.23155, 0.36912),
      (0.25, 0.25, 0.04178, 0.12088),
      (0.25, 0.5, 0.08792, 0.22817),
      (0.25, 1.0, 0.22771, 0.37572),
      (0.25, 2.0, 0.49614, 0.45978),
      (0.35, 1.0, 0.33090, 0.43179),
      (0.35, 3.0, 0.78459, 0.38606),
    ];
    for (mach, frequency, real, imaginary) in table
    {
      let nozzle = ConvergentNozzle::new(mach, 1.2, 0.5).unwrap();
      let entrance = 1.0 / (1.0_f64 + 0.1 * mach * mach).sqrt();
      let found = nozzle.admittance(frequency / 0.5, entrance).unwrap();
      assert!((found.real - real).abs() < 1.0e-5, "{mach} {frequency}");
      assert!((found.imaginary - imaginary).abs() < 1.0e-5);
    }
  }

  #[test]
  fn only_the_frequency_times_length_over_the_speed_of_sound_matters()
  {
    let one = ConvergentNozzle::new(0.2, 1.15, 0.1).unwrap();
    let other = ConvergentNozzle::new(0.2, 1.15, 0.2).unwrap();
    let a = one.admittance(9000.0, 1250.0).unwrap();
    let b = other.admittance(9000.0, 2500.0).unwrap();
    assert!((a - b).modulus() < 1.0e-14);
  }

  #[test]
  fn the_reactive_end_matches_the_plane_wave_and_its_two_limits()
  {
    let nozzle = ConvergentNozzle::new(0.2, 1.2, 0.2).unwrap();
    for half_waves in [1_usize, 2, 5]
    {
      let end = nozzle.longitudinal_end(1.0, 1200.0, half_waves).unwrap();
      let admittance =
        nozzle.admittance(end.angular_frequency, 1200.0).unwrap();
      // The wave cos kx has u'/(a P) = -i tan kL at the end of the cylinder.
      let wavenumber: f64 = end.angular_frequency / 1200.0;
      assert!((wavenumber.tan() + admittance.imaginary).abs() < 1.0e-11);
      assert_eq!(end.resistive_admittance, admittance.real);
      let turns = end.acoustic_length * wavenumber / PI;
      assert!((turns - half_waves as f64).abs() < 1.0e-12);
      assert!(end.acoustic_length > 1.0 && end.acoustic_length < 1.2);
    }
    // A chamber much longer than the nozzle has nearly the length of equal
    // volume.
    let slow = ConvergentNozzle::new(0.02, 1.2, 0.2).unwrap();
    let end = slow.longitudinal_end(20.0, 1200.0, 1).unwrap();
    let added = end.acoustic_length - 20.0;
    let volume = 0.2 * relative_volume(0.02, 1.2);
    assert!((0.88..0.97).contains(&(added / volume)), "{added} {volume}");
  }

  #[test]
  fn a_longer_nozzle_damps_more()
  {
    let mut previous = 0.0;
    for length in [0.02, 0.05, 0.1, 0.2]
    {
      let nozzle = ConvergentNozzle::new(0.25, 1.2, length).unwrap();
      let end = nozzle.longitudinal_end(0.5, 1200.0, 1).unwrap();
      assert!(end.resistive_admittance > previous);
      previous = end.resistive_admittance;
    }
    assert!(previous > 4.0 * compact_nozzle_admittance(0.25, 1.2));
  }

  #[test]
  fn impossible_nozzles_and_frequencies_are_refused()
  {
    use CombustionStabilityError::*;
    let new = ConvergentNozzle::<f64>::new;
    for mach in [0.0, 1.0, -0.2, f64::NAN]
    {
      assert_eq!(new(mach, 1.2, 0.1), Err(MachNumberOutOfRange));
    }
    assert_eq!(new(0.2, 1.0, 0.1), Err(HeatCapacityRatioNotAboveOne));
    assert_eq!(new(0.2, 1.2, 0.0), Err(NonPositiveLength));
    let nozzle = new(0.2, 1.2, 0.1).unwrap();
    for omega in [-1.0, f64::NAN, 1.0e9]
    {
      let result = nozzle.admittance(omega, 1200.0);
      assert_eq!(result, Err(AngularFrequencyOutOfRange));
    }
    assert_eq!(nozzle.admittance(1.0, 0.0), Err(NonPositiveSpeedOfSound));
    assert_eq!(
      nozzle.longitudinal_end(1.0, 1200.0, 0), Err(NotALongitudinalMode));
    assert_eq!(
      nozzle.longitudinal_end(0.0, 1200.0, 1), Err(NonPositiveLength));
  }
}
