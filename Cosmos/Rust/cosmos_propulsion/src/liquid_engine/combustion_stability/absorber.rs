//! Acoustic absorbers: Helmholtz cavities and quarter-wave slots, and what they
//! do to a mode (note, §6).
//!
//! Resonance of a Helmholtz cavity: Sutton 9e Eq. 9-2 (pp. 359-360).
//! Impedances: NASA SP-8113, appendix A. The gas in an absorber is colder than
//! that in the chamber, and its resistance grows with the amplitude; both are
//! inputs. C++ twin: `CombustionStability/Absorber.h`.

use cosmos_numerical::field::RealField;

use super::acoustic_modes::{AcousticMode, CavityMode};
use super::complex_number::ComplexNumber;
use super::{not_negative, positive, CombustionStabilityError};

/// The gas that fills an absorber.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AbsorberGas<T: RealField>
{
  /// kg/m^3.
  pub density: T,
  /// m/s.
  pub speed_of_sound: T,
}

impl<T: RealField> AbsorberGas<T>
{
  fn checked(self) -> Result<Self, CombustionStabilityError>
  {
    positive(self.density, CombustionStabilityError::NonPositiveDensity)?;
    positive(
      self.speed_of_sound, CombustionStabilityError::NonPositiveSpeedOfSound)?;
    Ok(self)
  }
}

/// l + 0.85 d (1 - 0.7 sqrt(open area ratio)): the length of the gas that
/// swings in round holes of this length and diameter, m, both ends included.
/// Open area over wall area lies in [0, 1); zero is one hole alone. Empirical:
/// NASA SP-194 §8.3.2.
pub fn effective_opening_length<T: RealField>(
  length: T,
  diameter: T,
  open_area_ratio: T) -> Result<T, CombustionStabilityError>
{
  not_negative(length, CombustionStabilityError::NegativeLength)?;
  positive(diameter, CombustionStabilityError::NonPositiveLength)?;
  if !(open_area_ratio >= T::zero() && open_area_ratio < T::one())
  {
    return Err(CombustionStabilityError::OpenAreaRatioOutOfRange);
  }
  let crowding =
    T::one() - T::from_f64(0.7) * open_area_ratio.square_root();
  Ok(length + T::from_f64(0.85) * diameter * crowding)
}

/// 4 K rho u / (3 pi), Pa s/m: the resistance of an opening in which a velocity
/// of this amplitude, m/s, loses K rho u^2 / 2 to a jet in each direction. K is
/// 1/C_d^2 of the opening, an estimate; density in kg/m^3.
pub fn jet_resistance<T: RealField>(
  loss_coefficient: T,
  density: T,
  velocity_amplitude: T) -> Result<T, CombustionStabilityError>
{
  positive(
    loss_coefficient, CombustionStabilityError::NonPositiveLossCoefficient)?;
  positive(density, CombustionStabilityError::NonPositiveDensity)?;
  if !(velocity_amplitude >= T::zero() && velocity_amplitude.is_finite())
  {
    return Err(CombustionStabilityError::NegativeResistance);
  }
  Ok(T::from_f64(4.0) * loss_coefficient * density * velocity_amplitude
    / (T::from_f64(3.0) * T::pi()))
}

/// sqrt(4 K rho p / (3 pi)), Pa s/m: [`jet_resistance`] at resonance, where the
/// velocity is the pressure amplitude p, Pa, over the resistance.
pub fn resonant_jet_resistance<T: RealField>(
  loss_coefficient: T,
  density: T,
  pressure_amplitude: T) -> Result<T, CombustionStabilityError>
{
  positive(
    loss_coefficient, CombustionStabilityError::NonPositiveLossCoefficient)?;
  positive(density, CombustionStabilityError::NonPositiveDensity)?;
  not_negative(
    pressure_amplitude, CombustionStabilityError::NonPositivePressure)?;
  Ok((T::from_f64(4.0) * loss_coefficient * density * pressure_amplitude
    / (T::from_f64(3.0) * T::pi())).square_root())
}

/// A cavity behind an opening: a mass of gas on a spring of gas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HelmholtzResonator<T: RealField>
{
  opening_area: T,
  effective_length: T,
  volume: T,
  gas: AbsorberGas<T>,
  resistance: T,
}

impl<T: RealField> HelmholtzResonator<T>
{
  /// Area of the opening, m^2; its effective length, m, see
  /// [`effective_opening_length`]; volume of the cavity, m^3; and the
  /// resistance of the opening, Pa s/m.
  pub fn new(
    opening_area: T,
    effective_length: T,
    volume: T,
    gas: AbsorberGas<T>,
    resistance: T) -> Result<Self, CombustionStabilityError>
  {
    use CombustionStabilityError::*;
    positive(opening_area, NonPositiveArea)?;
    positive(effective_length, NonPositiveLength)?;
    positive(volume, NonPositiveVolume)?;
    not_negative(resistance, NegativeResistance)?;
    let gas = gas.checked()?;
    Ok(Self { opening_area, effective_length, volume, gas, resistance })
  }

  /// The cavity with the volume a_a^2 A / (l_e omega^2) that resonates at this
  /// angular frequency, rad/s.
  pub fn tuned(
    opening_area: T,
    effective_length: T,
    angular_frequency: T,
    gas: AbsorberGas<T>,
    resistance: T) -> Result<Self, CombustionStabilityError>
  {
    positive(
      angular_frequency,
      CombustionStabilityError::AngularFrequencyOutOfRange)?;
    positive(effective_length, CombustionStabilityError::NonPositiveLength)?;
    let ratio = gas.speed_of_sound / angular_frequency;
    Self::new(
      opening_area,
      effective_length,
      ratio * ratio * opening_area / effective_length,
      gas,
      resistance,
    )
  }

  /// m^2.
  pub fn opening_area(&self) -> T { self.opening_area }
  /// m.
  pub fn effective_length(&self) -> T { self.effective_length }
  /// m^3.
  pub fn volume(&self) -> T { self.volume }
  pub fn gas(&self) -> &AbsorberGas<T> { &self.gas }
  /// Pa s/m.
  pub fn resistance(&self) -> T { self.resistance }

  /// omega_r = a_a sqrt(A / (V l_e)), rad/s.
  pub fn angular_frequency(&self) -> T
  {
    self.gas.speed_of_sound
      * (self.opening_area / (self.volume * self.effective_length))
        .square_root()
  }

  /// r / (rho_a l_e), rad/s: the distance between the two angular frequencies
  /// at which the reactance equals the resistance, and twice the decay rate of
  /// the cavity left to itself.
  pub fn bandwidth(&self) -> T
  {
    self.resistance / (self.gas.density * self.effective_length)
  }

  /// z = p'/u' at the opening, Pa s/m, u' into the cavity, for an angular
  /// frequency > 0 in rad/s.
  pub fn impedance(&self, angular_frequency: T) -> ComplexNumber<T>
  {
    let mass = self.gas.density * self.effective_length;
    let resonance = self.angular_frequency();
    ComplexNumber::new(
      self.resistance,
      mass * (angular_frequency
        - resonance * resonance / angular_frequency),
    )
  }
}

/// A slot closed at its bottom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuarterWaveResonator<T: RealField>
{
  opening_area: T,
  depth: T,
  gas: AbsorberGas<T>,
  resistance: T,
}

impl<T: RealField> QuarterWaveResonator<T>
{
  /// Area of the opening, m^2; effective depth, m; resistance at the opening,
  /// Pa s/m.
  pub fn new(
    opening_area: T,
    depth: T,
    gas: AbsorberGas<T>,
    resistance: T) -> Result<Self, CombustionStabilityError>
  {
    use CombustionStabilityError::*;
    positive(opening_area, NonPositiveArea)?;
    positive(depth, NonPositiveLength)?;
    not_negative(resistance, NegativeResistance)?;
    let gas = gas.checked()?;
    Ok(Self { opening_area, depth, gas, resistance })
  }

  /// The slot with the depth pi a_a / (2 omega), a quarter of a wavelength.
  pub fn tuned(
    opening_area: T,
    angular_frequency: T,
    gas: AbsorberGas<T>,
    resistance: T) -> Result<Self, CombustionStabilityError>
  {
    positive(
      angular_frequency,
      CombustionStabilityError::AngularFrequencyOutOfRange)?;
    let depth = T::pi() * gas.speed_of_sound
      / (T::from_f64(2.0) * angular_frequency);
    Self::new(opening_area, depth, gas, resistance)
  }

  /// m^2.
  pub fn opening_area(&self) -> T { self.opening_area }
  /// m.
  pub fn depth(&self) -> T { self.depth }
  pub fn gas(&self) -> &AbsorberGas<T> { &self.gas }
  /// Pa s/m.
  pub fn resistance(&self) -> T { self.resistance }

  /// pi a_a / (2 d), rad/s.
  pub fn angular_frequency(&self) -> T
  {
    T::pi() * self.gas.speed_of_sound / (T::from_f64(2.0) * self.depth)
  }

  /// (2 a_a/d) arctan(r/(rho_a a_a)), rad/s: the distance between the two
  /// angular frequencies about the resonance at which the reactance equals the
  /// resistance.
  pub fn bandwidth(&self) -> T
  {
    let wave = self.gas.density * self.gas.speed_of_sound;
    T::from_f64(2.0) * self.gas.speed_of_sound / self.depth
      * (self.resistance / wave).arctangent()
  }

  /// z = r - i rho_a a_a cot(omega d / a_a), Pa s/m, for an angular frequency
  /// > 0 in rad/s that is not a multiple of twice the resonance.
  pub fn impedance(&self, angular_frequency: T) -> ComplexNumber<T>
  {
    let phase = angular_frequency * self.depth / self.gas.speed_of_sound;
    ComplexNumber::new(
      self.resistance,
      T::zero() - self.gas.density * self.gas.speed_of_sound
        * phase.cosine() / phase.sine(),
    )
  }

  /// The Helmholtz resonator with the same opening, resistance, resonance and
  /// slope of the impedance there: effective length d/2, volume 8 A d / pi^2.
  /// It stands for the slot near its first resonance only.
  pub fn equivalent_helmholtz(&self) -> HelmholtzResonator<T>
  {
    HelmholtzResonator
    {
      opening_area: self.opening_area,
      effective_length: self.depth / T::from_f64(2.0),
      volume: T::from_f64(8.0) * self.opening_area * self.depth
        / (T::pi() * T::pi()),
      gas: self.gas,
      resistance: self.resistance,
    }
  }
}

/// Equal absorbers as one mode of the chamber feels them: a second oscillator
/// that adds kappa^2 s^2/(s^2 + delta s + omega_r^2) to the equation of the
/// mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModalAbsorber<T: RealField>
{
  angular_frequency: T,
  bandwidth: T,
  coupling: T,
}

impl<T: RealField> ModalAbsorber<T>
{
  /// `count` >= 1 resonators at the corner of side wall and injector face,
  /// evenly around the circumference, and the density of the chamber gas,
  /// kg/m^3. The mode must not be the uniform one. For a mode with m nodal
  /// diameters the count must not divide 2 m: such a mode can turn until its
  /// nodes lie on every opening, and then nothing absorbs it (note, §6.2).
  pub fn around_the_face(
    resonator: &HelmholtzResonator<T>,
    count: usize,
    mode: &CavityMode<T>,
    chamber_density: T) -> Result<Self, CombustionStabilityError>
  {
    if mode.mode() == AcousticMode::new(0, 0, 0)
    {
      return Err(CombustionStabilityError::UniformMode);
    }
    positive(chamber_density, CombustionStabilityError::NonPositiveDensity)?;
    let area = positive(
      T::from_f64(count as f64) * resonator.opening_area,
      CombustionStabilityError::NonPositiveArea)?;
    let diameters = mode.mode().tangential;
    if diameters > 0 && (2 * diameters) % count == 0
    {
      return Err(CombustionStabilityError::AbsorbersOnNodes);
    }
    let cavity = mode.cavity();
    if area > cavity.cross_section()
    {
      return Err(CombustionStabilityError::AbsorberLargerThanChamber);
    }
    let speed = cavity.speed_of_sound();
    let mass = resonator.gas.density * resonator.effective_length;
    let coupling_squared = mode.wall_weight() / mode.axial_mean_square()
      * (area / cavity.volume())
      * (chamber_density * speed * speed / mass);
    Ok(Self
    {
      angular_frequency: resonator.angular_frequency(),
      bandwidth: resonator.bandwidth(),
      coupling: coupling_squared.square_root(),
    })
  }

  /// omega_r, rad/s.
  pub fn angular_frequency(&self) -> T { self.angular_frequency }
  /// delta, rad/s.
  pub fn bandwidth(&self) -> T { self.bandwidth }
  /// kappa, rad/s.
  pub fn coupling(&self) -> T { self.coupling }

  /// The change of the complex frequency of a mode with this undamped angular
  /// frequency, rad/s, to first order in the size of the absorber: a damping
  /// rate, 1/s, as a negative real part and a shift of the frequency. It
  /// needs `bandwidth` well above `coupling`.
  pub fn first_order_change(&self, angular_frequency: T) -> ComplexNumber<T>
  {
    let half_coupling_squared =
      self.coupling * self.coupling / T::from_f64(2.0);
    let numerator = ComplexNumber::new(
      T::zero(), T::zero() - half_coupling_squared * angular_frequency);
    numerator / ComplexNumber::new(
      self.angular_frequency * self.angular_frequency
        - angular_frequency * angular_frequency,
      self.bandwidth * angular_frequency)
  }

  /// 2 (kappa + D), rad/s: the bandwidth with which the slower of the two
  /// coupled oscillations decays fastest, for a mode at omega_0 = omega_r that
  /// by itself decays at the rate D, 1/s, or grows, D < 0. Times rho_a l_e it
  /// is the resistance to aim for. `None` if the mode grows faster than
  /// kappa/2: then no absorber of this size holds it (note, §6.2).
  pub fn best_bandwidth(&self, decay_rate: T) -> Option<T>
  {
    if decay_rate + self.greatest_added_damping() > T::zero()
    {
      Some(T::from_f64(2.0) * (self.coupling + decay_rate))
    }
    else
    {
      None
    }
  }

  /// kappa/2, 1/s: what the best absorber of this size adds to the decay rate
  /// of a mode, and none exceeds.
  pub fn greatest_added_damping(&self) -> T
  {
    self.coupling / T::from_f64(2.0)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use super::super::acoustic_modes::CylindricalCavity;
  use super::super::delay_characteristic::DelayCharacteristic;
  use core::f64::consts::PI;

  const GAS: AbsorberGas<f64> =
    AbsorberGas { density: 25.0, speed_of_sound: 900.0 };

  fn cavity() -> HelmholtzResonator<f64>
  {
    HelmholtzResonator::new(3.0e-5, 0.012, 1.0e-6, GAS, 4000.0).unwrap()
  }

  #[test]
  fn the_impedance_is_real_at_resonance_and_the_bandwidth_is_exact()
  {
    let cavity = cavity();
    let resonance = cavity.angular_frequency();
    let expected = 900.0 * (3.0e-5_f64 / (1.0e-6 * 0.012)).sqrt();
    assert!((resonance / expected - 1.0).abs() < 1.0e-14);
    assert_eq!(cavity.impedance(resonance).imaginary, 0.0);
    // The two edges have the product omega_r^2 and the difference delta.
    let half = cavity.bandwidth() / 2.0;
    let middle = resonance.hypot(half);
    for (edge, sign) in [(middle - half, -1.0), (middle + half, 1.0)]
    {
      let z = cavity.impedance(edge);
      assert!((z.imaginary / z.real - sign).abs() < 1.0e-12);
    }
    let slot = QuarterWaveResonator::new(3.0e-5, 0.07, GAS, 4000.0).unwrap();
    for sign in [-1.0, 1.0]
    {
      let edge = slot.angular_frequency() + sign * slot.bandwidth() / 2.0;
      let z = slot.impedance(edge);
      assert!((z.imaginary / z.real - sign).abs() < 1.0e-12);
    }
  }

  #[test]
  fn the_impedance_follows_from_the_motion_of_the_gas()
  {
    // A free oscillation of mass, spring and resistance, integrated in time,
    // answers a pressure cos(omega t) with the velocity Re(e^{i omega t}/z).
    use cosmos_numerical::ode::runge_kutta::classical_4::runge_kutta_4_step;
    let cavity = cavity();
    let omega = 0.8 * cavity.angular_frequency();
    let mass = GAS.density * cavity.effective_length();
    let stiffness = GAS.density * GAS.speed_of_sound.powi(2)
      * cavity.opening_area() / cavity.volume();
    let rate = |t: f64, y: &[f64; 2]| [
      y[1],
      ((omega * t).cos() - cavity.resistance() * y[1] - stiffness * y[0])
        / mass];
    let step = 2.0 * PI / omega / 200.0;
    let mut state = [0.0, 0.0];
    let steps = 200 * 60;
    for i in 0..steps
    {
      state = runge_kutta_4_step(&rate, i as f64 * step, &state, step);
    }
    // After a whole number of periods the phase is zero again.
    let velocity = ComplexNumber::one() / cavity.impedance(omega);
    assert!((state[1] / velocity.real - 1.0).abs() < 1.0e-5);
  }

  #[test]
  fn a_slot_and_its_equivalent_cavity_agree_near_resonance()
  {
    let slot = QuarterWaveResonator::tuned(4.0e-5, 2.0e4, GAS, 3000.0).unwrap();
    assert!((slot.depth() - PI * 900.0 / 4.0e4).abs() < 1.0e-15);
    let cavity = slot.equivalent_helmholtz();
    assert!((cavity.angular_frequency() / 2.0e4 - 1.0).abs() < 1.0e-14);
    let error = |detuning: f64|
    {
      let omega = 2.0e4 * (1.0 + detuning);
      (slot.impedance(omega) - cavity.impedance(omega)).modulus()
    };
    // The slopes agree, so the error is of second order.
    let ratio = error(0.02) / error(0.01);
    assert!((ratio - 4.0).abs() < 0.2, "{ratio}");
    // The cavity holds 8/pi^2 of the gas in the slot.
    let held = cavity.volume() / (4.0e-5 * slot.depth());
    assert!((held - 8.0 / (PI * PI)).abs() < 1.0e-14);
  }

  #[test]
  fn tuning_puts_the_resonance_where_it_was_asked()
  {
    let cavity =
      HelmholtzResonator::tuned(2.0e-5, 0.01, 1.7e4, GAS, 100.0).unwrap();
    assert!((cavity.angular_frequency() / 1.7e4 - 1.0).abs() < 1.0e-14);
  }

  #[test]
  fn sutton_chapter_9_problem_5()
  {
    // A slot 1 mm wide with L + dL = 6 mm on a cavity of 20 mm by 20 mm, 1050
    // m/s. The length around the chamber cancels.
    let around = 0.06;
    let gas = AbsorberGas { density: 1.0, speed_of_sound: 1050.0 };
    let cavity = HelmholtzResonator::new(
      0.001 * around, 0.006, 0.02 * 0.02 * around, gas, 0.0).unwrap();
    let frequency = cavity.angular_frequency() / (2.0 * PI);
    // By hand: 1050/(2 pi) sqrt(2.5/0.006).
    assert!((frequency / 3411.17 - 1.0).abs() < 1.0e-5, "{frequency}");
  }

  #[test]
  fn an_opening_alone_carries_most_of_its_diameter_along()
  {
    let alone = effective_opening_length(0.01, 0.004, 0.0).unwrap();
    // 8 / (3 pi) diameters for a piston in a wide wall, both ends.
    let theory = 0.01 + 8.0 / (3.0 * PI) * 0.004_f64;
    assert!((alone / theory - 1.0).abs() < 1.0e-3);
    let crowded: f64 = effective_opening_length(0.01, 0.004, 0.25).unwrap();
    assert!((crowded - (0.01 + 0.85 * 0.004 * 0.65)).abs() < 1.0e-16);
  }

  #[test]
  fn the_jet_resistance_dissipates_what_the_jet_loses()
  {
    // Energy over one period of K rho |u| u / 2 against u = U sin t.
    let (loss, density, amplitude) = (2.7, 25.0, 40.0);
    let steps = 100_000;
    let mut dissipated = 0.0;
    for i in 0..steps
    {
      let u = amplitude * (2.0 * PI * (i as f64 + 0.5) / steps as f64).sin();
      dissipated += 0.5 * loss * density * u.abs() * u * u / steps as f64;
    }
    let resistance = jet_resistance(loss, density, amplitude).unwrap();
    let linear = resistance * amplitude * amplitude / 2.0;
    assert!((dissipated / linear - 1.0).abs() < 1.0e-8);
    let pressure = resistance * amplitude;
    let resonant = resonant_jet_resistance(loss, density, pressure).unwrap();
    assert!((resonant / resistance - 1.0).abs() < 1.0e-14);
  }

  fn chamber_mode(mode: AcousticMode) -> CavityMode<f64>
  {
    CylindricalCavity::new(0.18, 0.3, 1250.0).unwrap().mode(mode).unwrap()
  }

  #[test]
  fn the_coupling_is_the_volume_of_the_cavities_over_that_of_the_chamber()
  {
    // Equal gamma p in chamber and cavity: rho a^2 = rho_a a_a^2.
    let chamber_density = 25.0 * 900.0 * 900.0 / (1250.0 * 1250.0);
    for (mode, weight) in [
      (AcousticMode::FIRST_LONGITUDINAL, 2.0),
      (AcousticMode::FIRST_RADIAL, 1.0),
      (AcousticMode::FIRST_TANGENTIAL, 1.0 / (1.0 - 1.84118378134066_f64
        .powi(-2)))]
    {
      let mode = chamber_mode(mode);
      let absorber = ModalAbsorber::around_the_face(
        &cavity(), 30, &mode, chamber_density).unwrap();
      let share = (absorber.coupling() / absorber.angular_frequency()).powi(2);
      let volume = 30.0 * 1.0e-6 / (PI * 0.18 * 0.18 * 0.3);
      assert!((share / (weight * volume) - 1.0).abs() < 1.0e-12);
    }
  }

  /// The decay rate of the slowest of the coupled oscillations, 1/s, for a mode
  /// that by itself decays at the rate `decay`.
  fn slowest_decay(
    omega: f64,
    decay: f64,
    resonance: f64,
    delta: f64,
    kappa: f64) -> f64
  {
    let (w, v) = (omega * omega, resonance * resonance);
    let friction = 2.0 * decay;
    -DelayCharacteristic::new(
      vec![
        w * v,
        friction * v + delta * w,
        w + v + friction * delta + kappa * kappa,
        friction + delta,
        1.0],
      vec![]).unwrap().dominant_root().unwrap().real
  }

  #[test]
  fn no_other_tuning_or_resistance_damps_the_slowest_oscillation_faster()
  {
    let (omega, kappa) = (1.0, 0.11);
    for decay in [0.0, 0.03, -0.03]
    {
      let absorber = ModalAbsorber
        { angular_frequency: omega, bandwidth: 0.0, coupling: kappa };
      let bandwidth = absorber.best_bandwidth(decay).unwrap();
      let best = decay + absorber.greatest_added_damping();
      // The root is double there.
      let there = slowest_decay(omega, decay, omega, bandwidth, kappa);
      assert!((there / best - 1.0).abs() < 1.0e-5, "{decay} {there} {best}");
      for i in 0..11
      {
        for j in 0..11
        {
          let resonance = omega * (0.7 + 0.06 * i as f64);
          let delta = bandwidth * (0.105 + 0.2 * j as f64);
          let found = slowest_decay(omega, decay, resonance, delta, kappa);
          assert!(found < best, "{decay} {resonance} {delta} {found}");
        }
      }
    }
    let small = ModalAbsorber
      { angular_frequency: 1.0, bandwidth: 0.0, coupling: 0.1 };
    assert_eq!(small.best_bandwidth(-0.0501), None);
    assert!(small.best_bandwidth(-0.0499).is_some());
  }

  #[test]
  fn a_mode_cannot_turn_away_from_enough_resonators()
  {
    // The mode may turn to any angle, so the ring damps it as the model says
    // only if the sum of cos^2 m(phi_j - angle) is the same for every angle.
    for diameters in 0..5
    {
      let radial = usize::from(diameters == 0);
      let mode = chamber_mode(AcousticMode::new(0, diameters, radial));
      for count in 1..=12
      {
        let work = |angle: f64| (0..count).map(|j|
        {
          let azimuth = 2.0 * PI * j as f64 / count as f64 - angle;
          (diameters as f64 * azimuth).cos().powi(2)
        }).sum::<f64>();
        let same = (1..40).all(|i|
          (work(0.08 * i as f64) - work(0.0)).abs() < 1.0e-9);
        let attached =
          ModalAbsorber::around_the_face(&cavity(), count, &mode, 8.0);
        assert_eq!(attached.is_ok(), same, "{diameters} {count}");
      }
    }
  }

  #[test]
  fn a_small_absorber_changes_the_frequency_to_first_order()
  {
    let (omega, resonance, delta) = (1.0, 1.05, 0.4);
    let error = |kappa: f64|
    {
      let absorber = ModalAbsorber
        { angular_frequency: resonance, bandwidth: delta, coupling: kappa };
      let change = absorber.first_order_change(omega);
      assert!(change.real < 0.0);
      (slowest_decay(omega, 0.0, resonance, delta, kappa) + change.real).abs()
        / change.real.abs()
    };
    assert!(error(0.01) < 1.0e-2);
    // The relative error goes with kappa^2.
    let ratio = error(0.02) / error(0.01);
    assert!((ratio - 4.0).abs() < 0.2, "{ratio}");
  }

  #[test]
  fn impossible_absorbers_are_refused()
  {
    use CombustionStabilityError::*;
    let new = HelmholtzResonator::<f64>::new;
    assert_eq!(new(0.0, 1.0, 1.0, GAS, 0.0), Err(NonPositiveArea));
    assert_eq!(new(1.0, 0.0, 1.0, GAS, 0.0), Err(NonPositiveLength));
    assert_eq!(new(1.0, 1.0, 0.0, GAS, 0.0), Err(NonPositiveVolume));
    assert_eq!(new(1.0, 1.0, 1.0, GAS, -1.0), Err(NegativeResistance));
    let empty = AbsorberGas { density: 0.0, speed_of_sound: 900.0 };
    let silent = AbsorberGas { density: 1.0, speed_of_sound: f64::NAN };
    assert_eq!(new(1.0, 1.0, 1.0, empty, 0.0), Err(NonPositiveDensity));
    assert_eq!(new(1.0, 1.0, 1.0, silent, 0.0), Err(NonPositiveSpeedOfSound));
    let slot = QuarterWaveResonator::<f64>::new;
    assert_eq!(slot(1.0, -0.1, GAS, 0.0), Err(NonPositiveLength));
    assert_eq!(
      QuarterWaveResonator::tuned(1.0, 0.0, GAS, 0.0),
      Err(AngularFrequencyOutOfRange));
    assert_eq!(
      effective_opening_length(0.01, 0.004, 1.0), Err(OpenAreaRatioOutOfRange));
    assert_eq!(
      effective_opening_length(-0.01, 0.004, 0.1), Err(NegativeLength));
    assert_eq!(
      jet_resistance(0.0, 1.0, 1.0), Err(NonPositiveLossCoefficient));
    let attach = |count: usize, mode| ModalAbsorber::around_the_face(
      &cavity(), count, &chamber_mode(mode), 8.0);
    let tangential = AcousticMode::FIRST_TANGENTIAL;
    assert_eq!(attach(0, tangential), Err(NonPositiveArea));
    let most = (chamber_mode(tangential).cavity().cross_section()
      / cavity().opening_area()).floor() as usize;
    assert!(attach(most, tangential).is_ok());
    assert_eq!(attach(most + 1, tangential), Err(AbsorberLargerThanChamber));
    assert_eq!(attach(3, AcousticMode::new(0, 0, 0)), Err(UniformMode));
  }
}
