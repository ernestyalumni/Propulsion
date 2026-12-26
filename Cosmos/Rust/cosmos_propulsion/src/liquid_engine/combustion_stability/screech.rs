//! Growth of an acoustic mode under combustion with a sensitive time lag (note,
//! §4 and §5), with or without absorbers (§6.2).
//!
//! Burning answers the pressure with W'/W = n [p'(t) - p'(t - tau)]/p, NASA
//! SP-194 Eqs. 4.2.1-1 to 4.2.1-4. Losses to first order in the Mach number:
//! the acceleration of new gas, the sound that leaves with the flow, and the
//! nozzle. A mode that is stable here is not proven stable: burning that
//! answers the velocity along the drops drives transverse modes too, and is not
//! in the model. C++ twin: `CombustionStability/Screech.h`.

use cosmos_numerical::field::RealField;

use super::absorber::ModalAbsorber;
use super::acoustic_modes::{AcousticMode, CavityMode, CylindricalCavity};
use super::complex_number::ComplexNumber;
use super::delay_characteristic::{DelayCharacteristic, DelayTerm};
use super::delay_integration::{integrate_delay_equation, DelayTrajectory};
use super::nozzle_admittance::ConvergentNozzle;
use super::{
  heat_capacity_ratio, not_negative, positive, subsonic_mach,
  CombustionStabilityError};

/// The mean flow that carries the sound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChamberFlow<T: RealField>
{
  /// Mach number at the nozzle entrance.
  pub mach: T,
  /// Isentropic exponent gamma of the chamber gas.
  pub heat_capacity_ratio: T,
  /// Distance from the injector face over which the propellant burns evenly, m;
  /// zero for a thin zone at the face.
  pub burning_length: T,
}

/// The answer of the burning rate to the pressure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CombustionResponse<T: RealField>
{
  /// n >= 0.
  pub interaction_index: T,
  /// The sensitive part tau of the combustion lag, s.
  pub sensitive_lag: T,
}

impl<T: RealField> CombustionResponse<T>
{
  fn checked(self) -> Result<Self, CombustionStabilityError>
  {
    not_negative(
      self.interaction_index,
      CombustionStabilityError::NegativeInteractionIndex)?;
    not_negative(self.sensitive_lag, CombustionStabilityError::NegativeLag)?;
    Ok(self)
  }
}

/// A combustion response at which a mode neither grows nor decays, and the
/// angular frequency, rad/s, at which it then rings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeutralResponse<T: RealField>
{
  pub response: CombustionResponse<T>,
  pub angular_frequency: T,
}

/// Driving and damping of one mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModalStability<T: RealField>
{
  mode: CavityMode<T>,
  angular_frequency: T,
  driving_rate: T,
  damping_rate: T,
}

impl<T: RealField> ModalStability<T>
{
  /// The specific admittance of the nozzle, rho a u'/p' at its entrance, damps
  /// with its real part and shifts the frequency with its imaginary part. For a
  /// transverse or mixed mode use zero unless a better value is known; for a
  /// longitudinal one prefer [`longitudinal`](Self::longitudinal).
  pub fn new(
    mode: &CavityMode<T>,
    flow: &ChamberFlow<T>,
    nozzle_admittance: ComplexNumber<T>)
    -> Result<Self, CombustionStabilityError>
  {
    use CombustionStabilityError::*;
    let zero = T::zero();
    let one = T::one();
    let two = T::from_f64(2.0);
    let mach = subsonic_mach(flow.mach)?;
    let gamma = heat_capacity_ratio(flow.heat_capacity_ratio)?;
    let burning_length = not_negative(flow.burning_length, NegativeLength)?;
    if !nozzle_admittance.is_finite()
    {
      return Err(NonFiniteAdmittance);
    }
    if mode.mode() == AcousticMode::new(0, 0, 0)
    {
      return Err(UniformMode);
    }
    let cavity = mode.cavity();
    if burning_length > cavity.length()
    {
      return Err(BurningZoneLongerThanChamber);
    }
    // The mean of cos^2(k_x x) over the burning zone.
    let phase = two * mode.axial_wavenumber() * burning_length;
    let overlap =
      if phase > zero { (one + phase.sine() / phase) / two } else { one };
    let axial = mode.axial_fraction();
    let rate = cavity.speed_of_sound()
      / (two * mode.axial_mean_square() * cavity.length());
    let driving_rate = rate * gamma * mach * overlap;
    let damping_rate = rate
      * (mach * (one + axial + (gamma - two * axial) * overlap)
        + nozzle_admittance.real);
    if !(damping_rate > zero)
    {
      return Err(NonPositiveDamping);
    }
    let angular_frequency = positive(
      mode.angular_frequency() - rate * nozzle_admittance.imaginary,
      AngularFrequencyOutOfRange)?;
    Ok(Self { mode: *mode, angular_frequency, driving_rate, damping_rate })
  }

  /// A longitudinal mode with `half_waves` >= 1 of a chamber whose cylinder has
  /// this length, m, and ends in this nozzle: its acoustic length and damping
  /// come from the nozzle's own admittance (note, §3.4).
  pub fn longitudinal(
    cylinder_length: T,
    speed_of_sound: T,
    burning_length: T,
    nozzle: &ConvergentNozzle<T>,
    half_waves: usize) -> Result<Self, CombustionStabilityError>
  {
    let end =
      nozzle.longitudinal_end(cylinder_length, speed_of_sound, half_waves)?;
    if burning_length > cylinder_length
    {
      return Err(CombustionStabilityError::BurningZoneLongerThanChamber);
    }
    let mode = CylindricalCavity::new(
      nozzle.entrance_radius(), end.acoustic_length, speed_of_sound)?
      .mode(AcousticMode::new(half_waves, 0, 0))?;
    let flow = ChamberFlow
    {
      mach: nozzle.entrance_mach(),
      heat_capacity_ratio: nozzle.heat_capacity_ratio(),
      burning_length,
    };
    Self::new(
      &mode, &flow, ComplexNumber::from_real(end.attenuation))
  }

  /// The mode, with the acoustic length of the cavity in use.
  pub fn mode(&self) -> &CavityMode<T> { &self.mode }
  /// omega_0, rad/s, nozzle included, before damping and driving.
  pub fn angular_frequency(&self) -> T { self.angular_frequency }
  /// G, 1/s: the growth rate per unit of relative burning response in phase
  /// with the pressure.
  pub fn driving_rate(&self) -> T { self.driving_rate }
  /// D, 1/s: the decay rate without a combustion response.
  pub fn damping_rate(&self) -> T { self.damping_rate }

  /// n_min = D/(2 G): below it the mode decays whatever the lag is.
  pub fn minimum_interaction_index(&self) -> T
  {
    self.damping_rate / (T::from_f64(2.0) * self.driving_rate)
  }

  /// pi/omega_0, s: the sensitive lag, half a period, at which
  /// [`minimum_interaction_index`](Self::minimum_interaction_index) is neutral.
  pub fn most_sensitive_lag(&self) -> T { T::pi() / self.angular_frequency }

  /// The response that lets the mode ring at this angular frequency > 0, rad/s,
  /// without growing or decaying. `branch` = 0 gives the shortest lag, and each
  /// further branch adds one period.
  pub fn neutral_response(
    &self,
    angular_frequency: T,
    branch: usize) -> Result<NeutralResponse<T>, CombustionStabilityError>
  {
    positive(
      angular_frequency,
      CombustionStabilityError::AngularFrequencyOutOfRange)?;
    let two = T::from_f64(2.0);
    let damping = self.damping_rate;
    let detuning = (angular_frequency - self.angular_frequency)
      * (angular_frequency + self.angular_frequency)
      / (two * angular_frequency);
    let interaction_index = (damping * damping + detuning * detuning)
      / (two * self.driving_rate * damping);
    let turns = two * T::pi() * T::from_f64(branch as f64);
    let sensitive_lag =
      (two * damping.arctangent_2(detuning) + turns) / angular_frequency;
    Ok(NeutralResponse
    {
      response: CombustionResponse { interaction_index, sensitive_lag },
      angular_frequency,
    })
  }

  /// G n (1 - e^{-i omega_0 tau}) - D: growth rate, 1/s, and shift of the
  /// angular frequency, rad/s, to first order.
  pub fn first_order_change(
    &self,
    response: &CombustionResponse<T>)
    -> Result<ComplexNumber<T>, CombustionStabilityError>
  {
    let response = response.checked()?;
    let phase = self.angular_frequency * response.sensitive_lag;
    let burning = ComplexNumber::one()
      - ComplexNumber::new(T::zero(), T::zero() - phase).exponential();
    Ok(burning.scaled(self.driving_rate * response.interaction_index)
      - ComplexNumber::from_real(self.damping_rate))
  }

  /// s^2 + 2 D s + omega_0^2 - 2 G n s (1 - e^{-s tau}), and with an absorber
  /// this plus kappa^2 s^2/(s^2 + delta s + omega_r^2), times that denominator.
  pub fn characteristic(
    &self,
    response: &CombustionResponse<T>,
    absorber: Option<&ModalAbsorber<T>>)
    -> Result<DelayCharacteristic<T>, CombustionStabilityError>
  {
    let response = response.checked()?;
    let zero = T::zero();
    let one = T::one();
    let two = T::from_f64(2.0);
    let burning = two * self.driving_rate * response.interaction_index;
    let friction = two * self.damping_rate - burning;
    let square = self.angular_frequency * self.angular_frequency;
    let (undelayed, delayed) = match absorber
    {
      None => (vec![square, friction, one], vec![zero, burning]),
      Some(absorber) =>
      {
        let delta = absorber.bandwidth();
        let resonance =
          absorber.angular_frequency() * absorber.angular_frequency();
        let coupling = absorber.coupling() * absorber.coupling();
        (
          vec![
            square * resonance,
            square * delta + friction * resonance,
            square + resonance + friction * delta + coupling,
            friction + delta,
            one],
          vec![zero, burning * resonance, burning * delta, burning],
        )
      }
    };
    DelayCharacteristic::new(
      undelayed,
      vec![DelayTerm
        { delay: response.sensitive_lag, coefficients: delayed }])
  }

  /// Growth rate, 1/s, and angular frequency, rad/s, of the oscillation that
  /// wins: the rightmost root of [`characteristic`](Self::characteristic).
  pub fn dominant_root(
    &self,
    response: &CombustionResponse<T>,
    absorber: Option<&ModalAbsorber<T>>)
    -> Result<ComplexNumber<T>, CombustionStabilityError>
  {
    self.characteristic(response, absorber)?.dominant_root()
  }

  /// The amplitude P of the mode in time, from P = `initial_pressure` and a
  /// history of rest, integrated without the characteristic equation. The state
  /// is P, dP/dt, and for the absorber w and dw/dt, where P = w'' + delta w' +
  /// omega_r^2 w. The step, s, must not exceed the lag nor 1 over any of the
  /// angular frequencies and rates; a twentieth of that is accurate.
  pub fn simulate(
    &self,
    response: &CombustionResponse<T>,
    absorber: Option<&ModalAbsorber<T>>,
    initial_pressure: T,
    step: T,
    steps: usize)
    -> Result<DelayTrajectory<T, 4>, CombustionStabilityError>
  {
    let response = response.checked()?;
    if !initial_pressure.is_finite()
    {
      return Err(CombustionStabilityError::NonFiniteInitialPressure);
    }
    let zero = T::zero();
    let two = T::from_f64(2.0);
    let burning = two * self.driving_rate * response.interaction_index;
    let damping = two * self.damping_rate;
    let square = self.angular_frequency * self.angular_frequency;
    let (delta, resonance, coupling) = absorber.map_or(
      (zero, zero, zero),
      |a| (a.bandwidth(), a.angular_frequency(), a.coupling()));
    let fastest = self.angular_frequency
      .maximum(damping + burning)
      .maximum(delta)
      .maximum(resonance)
      .maximum(coupling);
    if !(step * fastest <= T::one())
    {
      return Err(CombustionStabilityError::StepOutOfRange);
    }
    let lag = response.sensitive_lag;
    let rate = |_: T, state: &[T; 4], earlier: &dyn Fn(T) -> [T; 4]|
    {
      let [pressure, slope, cavity, cavity_slope] = *state;
      let cavity_acceleration =
        pressure - delta * cavity_slope - resonance * resonance * cavity;
      let acceleration = burning * (slope - earlier(lag)[1])
        - damping * slope
        - square * pressure
        - coupling * coupling * cavity_acceleration;
      [slope, acceleration, cavity_slope, cavity_acceleration]
    };
    let history = |time: T|
    {
      let pressure = if time < zero { zero } else { initial_pressure };
      [pressure, zero, zero, zero]
    };
    integrate_delay_equation(&history, &rate, &[lag], step, steps)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use super::super::absorber::{
    AbsorberGas, HelmholtzResonator, QuarterWaveResonator};
  use super::super::delay_integration::fit_oscillation;
  use super::super::nozzle_admittance::compact_nozzle_admittance;
  use core::f64::consts::PI;

  type Complex = ComplexNumber<f64>;

  fn flow(mach: f64, gamma: f64, burning_length: f64) -> ChamberFlow<f64>
  {
    ChamberFlow { mach, heat_capacity_ratio: gamma, burning_length }
  }

  fn response(interaction_index: f64, sensitive_lag: f64)
    -> CombustionResponse<f64>
  {
    CombustionResponse { interaction_index, sensitive_lag }
  }

  /// The first tangential mode of a chamber of 0.36 m by 0.3 m.
  fn tangential() -> ModalStability<f64>
  {
    let mode = CylindricalCavity::new(0.18, 0.3, 1250.0).unwrap()
      .mode(AcousticMode::FIRST_TANGENTIAL).unwrap();
    ModalStability::new(&mode, &flow(0.25, 1.2, 0.1), Complex::zero()).unwrap()
  }

  #[test]
  fn damping_agrees_with_the_linearized_equations_of_the_flow()
  {
    // Eigenvalues of the discretized equations of the note, §4.1, without a
    // combustion response, over the Mach number, at M = 0.01, gamma = 1.2, a =
    // 1, radius 1: NumPy 2.5.5 and SciPy 1.18.1, 60 Chebyshev points a zone.
    let table = [
      // q, m, length, burning length, growth rate / M
      (1, 0, 1.0, 0.3, -1.39810),
      (1, 0, 1.0, 1.0, -1.6),
      (0, 1, 1.2, 1.2, -0.91667),
      (1, 1, 1.2, 1.2, -1.33333),
      (1, 1, 1.2, 0.35, -1.30290),
    ];
    for (q, m, length, burning_length, growth) in table
    {
      let mode = CylindricalCavity::new(1.0, length, 1.0).unwrap()
        .mode(AcousticMode::new(q, m, 0)).unwrap();
      let stability = ModalStability::new(
        &mode, &flow(0.01, 1.2, burning_length), Complex::zero()).unwrap();
      let found = -stability.damping_rate() / 0.01;
      assert!((found / growth - 1.0).abs() < 2.0e-4, "{q} {m} {found}");
    }
  }

  #[test]
  fn a_wave_between_two_leaky_ends_decays_as_its_reflections_say()
  {
    // A thin flame returns (1 - gamma M)/(1 + gamma M), the nozzle
    // (1 - Y)/(1 + Y), each once in the time 2 L / a.
    let (mach, gamma, length, a) = (1.0e-3, 1.2, 0.7, 1250.0);
    let admittance = 4.0e-3_f64;
    let mode = CylindricalCavity::new(0.2, length, a).unwrap()
      .mode(AcousticMode::FIRST_LONGITUDINAL).unwrap();
    let stability = ModalStability::new(
      &mode, &flow(mach, gamma, 0.0), Complex::from_real(admittance)).unwrap();
    let product = (1.0 - gamma * mach) / (1.0 + gamma * mach)
      * (1.0 - admittance) / (1.0 + admittance);
    let expected = -product.ln() * a / (2.0 * length);
    assert!((stability.damping_rate() / expected - 1.0).abs() < 1.0e-5);
  }

  #[test]
  fn least_interaction_indices_have_their_closed_forms()
  {
    let gamma = 1.2;
    let least = tangential().minimum_interaction_index();
    assert!((least - (gamma + 1.0) / (2.0 * gamma)).abs() < 1.0e-14);
    let mode = CylindricalCavity::new(0.18, 0.3, 1250.0).unwrap()
      .mode(AcousticMode::FIRST_LONGITUDINAL).unwrap();
    let compact =
      Complex::from_real(compact_nozzle_admittance(0.25, gamma));
    let least = ModalStability::new(&mode, &flow(0.25, gamma, 0.0), compact)
      .unwrap().minimum_interaction_index();
    assert!((least - (3.0 * gamma - 1.0) / (4.0 * gamma)).abs() < 1.0e-14);
  }

  #[test]
  fn neutral_responses_put_a_root_on_the_axis()
  {
    let mode = tangential();
    let omega_0 = mode.angular_frequency();
    for detuning in [0.8, 0.95, 1.0, 1.02, 1.3]
    {
      for branch in [0, 1, 4]
      {
        let omega = detuning * omega_0;
        let neutral = mode.neutral_response(omega, branch).unwrap();
        let s = Complex::new(0.0, omega);
        let value =
          mode.characteristic(&neutral.response, None).unwrap().value(s);
        assert!(value.modulus() < 1.0e-12 * omega * omega);
        // The same, term by term, without the polynomial form.
        let burning = (Complex::one()
          - s.scaled(-neutral.response.sensitive_lag).exponential())
          .scaled(2.0 * mode.driving_rate()
            * neutral.response.interaction_index);
        let balance = s * s + s.scaled(2.0 * mode.damping_rate())
          + Complex::from_real(omega_0 * omega_0) - s * burning;
        assert!(balance.modulus() < 1.0e-12 * omega * omega);
        assert!(neutral.response.interaction_index
          >= mode.minimum_interaction_index());
      }
    }
    let worst = mode.neutral_response(omega_0, 0).unwrap().response;
    assert!((worst.interaction_index / mode.minimum_interaction_index()
      - 1.0).abs() < 1.0e-14);
    assert!((worst.sensitive_lag / mode.most_sensitive_lag() - 1.0).abs()
      < 1.0e-14);
  }

  #[test]
  fn below_the_least_index_every_lag_is_stable_and_above_it_some_are_not()
  {
    let mode = tangential();
    let least = mode.minimum_interaction_index();
    let half_period = mode.most_sensitive_lag();
    let count = |index: f64, lag: f64| mode
      .characteristic(&response(index, lag), None).unwrap()
      .roots_right_of(0.0).unwrap();
    for i in 1..60
    {
      let lag = half_period * 0.13 * i as f64;
      assert_eq!(count(0.999 * least, lag), 0, "{i}");
    }
    assert_eq!(count(1.001 * least, half_period), 2);
    // No lag, no response, whatever the index; nor with a lag of one period.
    assert_eq!(count(50.0 * least, 0.0), 0);
    assert_eq!(count(1.5 * least, 2.0 * half_period), 0);
  }

  #[test]
  fn the_first_order_growth_rate_is_the_limit_of_the_root()
  {
    let mode_at = |mach: f64|
    {
      let mode = CylindricalCavity::new(0.18, 0.3, 1250.0).unwrap()
        .mode(AcousticMode::FIRST_TANGENTIAL).unwrap();
      ModalStability::new(&mode, &flow(mach, 1.2, 0.1), Complex::zero())
        .unwrap()
    };
    let error = |mach: f64|
    {
      let mode = mode_at(mach);
      let response = response(1.4, 0.8 * mode.most_sensitive_lag());
      let first = mode.first_order_change(&response).unwrap();
      let root = mode.dominant_root(&response, None).unwrap();
      (root.real - first.real).abs() / mach
    };
    let ratio = error(0.004) / error(0.002);
    assert!((1.9..2.1).contains(&ratio), "{ratio}");
  }

  /// Growth rate and frequency read from the second half of a simulation.
  fn simulated(
    mode: &ModalStability<f64>,
    response: &CombustionResponse<f64>,
    absorber: Option<&ModalAbsorber<f64>>,
    periods: usize) -> Complex
  {
    let period = 2.0 * PI / mode.angular_frequency();
    let step = period / 160.0;
    let record = mode
      .simulate(response, absorber, 1.0e-3, step, 160 * periods).unwrap()
      .component(0);
    let late: Vec<f64> =
      record[80 * periods..].iter().step_by(20).copied().collect();
    fit_oscillation(&late, 20.0 * step).unwrap()
  }

  #[test]
  fn growth_in_time_equals_the_real_part_of_the_dominant_root()
  {
    let mode = tangential();
    let least = mode.minimum_interaction_index();
    let lag = mode.most_sensitive_lag();
    for (index, relative_lag) in
      [(0.0, 1.0), (0.8, 1.0), (1.3, 1.0), (1.6, 0.7), (1.6, 1.45),
       (3.0, 0.9)]
    {
      let response = response(index * least, relative_lag * lag);
      let root = mode.dominant_root(&response, None).unwrap();
      let found = simulated(&mode, &response, None, 60);
      let scale = mode.damping_rate();
      assert!((found.real - root.real).abs() < 1.0e-4 * scale,
        "{index} {relative_lag}: {} {}", found.real, root.real);
      assert!((found.imaginary / root.imaginary - 1.0).abs() < 1.0e-5);
    }
  }

  #[test]
  fn the_neutral_curve_separates_growing_from_decaying_records()
  {
    let mode = tangential();
    for detuning in [0.97, 1.0, 1.04]
    {
      let neutral = mode
        .neutral_response(detuning * mode.angular_frequency(), 0).unwrap()
        .response;
      for (factor, grows) in [(0.97, false), (1.03, true)]
      {
        let near = response(
          factor * neutral.interaction_index, neutral.sensitive_lag);
        let growth = simulated(&mode, &near, None, 200).real;
        assert_eq!(growth > 0.0, grows, "{detuning} {factor} {growth}");
      }
    }
  }

  /// Cavities with this share of the volume of the chamber, tuned to a mode
  /// that by itself decays at the rate `decay`, with the best resistance. Gamma
  /// times pressure is the same in both gases.
  fn absorbers(
    mode: &ModalStability<f64>,
    share: f64,
    decay: f64) -> ModalAbsorber<f64>
  {
    let gas = AbsorberGas { density: 25.0, speed_of_sound: 900.0 };
    let chamber_density = 25.0 * (900.0_f64 / 1250.0).powi(2);
    let omega = mode.angular_frequency();
    let length = 0.012;
    let volume = share * mode.mode().cavity().volume() / 40.0;
    let area = volume * length * (omega / 900.0).powi(2);
    let attach = |resistance: f64| ModalAbsorber::around_the_face(
      &HelmholtzResonator::tuned(area, length, omega, gas, resistance)
        .unwrap(),
      40,
      mode.mode(),
      chamber_density).unwrap();
    let bandwidth = attach(1.0).best_bandwidth(decay).unwrap();
    attach(bandwidth * 25.0 * length)
  }

  #[test]
  fn an_absorber_stabilizes_a_mode_and_the_record_agrees()
  {
    let mode = tangential();
    let excited = response(
      1.5 * mode.minimum_interaction_index(), mode.most_sensitive_lag());
    let growth = mode.dominant_root(&excited, None).unwrap().real;
    assert!(growth > 0.0);
    for share in [0.015, 0.03]
    {
      let absorber = absorbers(&mode, share, -growth);
      let root = mode.dominant_root(&excited, Some(&absorber)).unwrap();
      // The lag makes the drive depend on the frequency, so kappa/2 is not
      // reached in full.
      let hoped = absorber.greatest_added_damping() - growth;
      assert!(root.real < 0.0 && root.real > -hoped, "{share} {}", root.real);
    }
    // The resistance that is best for a neutral mode is too high for one that
    // is driven this hard.
    let absorber = absorbers(&mode, 0.02, 0.0);
    let root = mode.dominant_root(&excited, Some(&absorber)).unwrap();
    assert!(root.real > 0.0, "{}", root.real);
    for share in [0.001, 0.004]
    {
      let absorber = absorbers(&mode, share, 0.0);
      let root = mode.dominant_root(&excited, Some(&absorber)).unwrap();
      let found = simulated(&mode, &excited, Some(&absorber), 120);
      assert!((found.real - root.real).abs() < 1.0e-3 * mode.damping_rate(),
        "{share} {} {}", found.real, root.real);
    }
  }

  #[test]
  fn roots_with_an_absorber_agree_with_a_discretized_delay_equation()
  {
    // As for chug: 60 Chebyshev points of the history, NumPy 2.5.5, for a mode
    // with omega_0 = 1, D = 0.09, G = 0.098. Attached cavities follow as
    // bandwidth, resonance and coupling.
    let mode = ModalStability
      { angular_frequency: 1.0, damping_rate: 0.09, driving_rate: 0.098,
        ..tangential() };
    // Unit area ratio, density and speed of sound give any coupling wanted.
    let attach = |bandwidth: f64, resonance: f64, coupling: f64|
    {
      let cavity = CylindricalCavity::new((1.0 / PI).sqrt(), 1.0, 1.0).unwrap()
        .mode(AcousticMode::FIRST_RADIAL).unwrap();
      let gas = AbsorberGas { density: 1.0, speed_of_sound: 1.0 };
      let length = 2.0;
      let area = coupling * coupling * length;
      let resonator = HelmholtzResonator::tuned(
        area, length, resonance, gas, bandwidth * length).unwrap();
      ModalAbsorber::around_the_face(&resonator, 1, &cavity, 1.0).unwrap()
    };
    let table = [
      (1.375, PI, 0.2, 1.0, 0.12, 0.120819942782, 0.994440392623),
      (2.5, 0.7 * PI, 0.05, 0.9, 0.05, 0.272799817185, 1.070304157965),
      (1.0, 5.0, 0.3, 1.1, 0.2, 0.011177390062, 0.888923680286)];
    for (index, lag, bandwidth, resonance, coupling, real, imaginary) in table
    {
      let absorber = attach(bandwidth, resonance, coupling);
      let root =
        mode.dominant_root(&response(index, lag), Some(&absorber)).unwrap();
      let error = (root - Complex::new(real, imaginary)).modulus();
      assert!(error < 1.0e-11, "{index} {error}");
    }
  }

  #[test]
  fn the_polynomial_with_an_absorber_is_the_product_it_stands_for()
  {
    let mode = tangential();
    let absorber = absorbers(&mode, 0.01, 0.0);
    let response = response(1.1, 1.0e-4);
    let function = mode.characteristic(&response, Some(&absorber)).unwrap();
    let alone = mode.characteristic(&response, None).unwrap();
    let s = Complex::new(300.0, 9000.0);
    let cavity = s * s + s.scaled(absorber.bandwidth())
      + Complex::from_real(absorber.angular_frequency().powi(2));
    let expected = alone.value(s) * cavity
      + (s * s).scaled(absorber.coupling().powi(2));
    let error = (function.value(s) - expected).modulus();
    assert!(error < 1.0e-13 * expected.modulus());
  }

  #[test]
  fn longitudinal_modes_agree_with_the_equations_of_chamber_and_nozzle()
  {
    // Growth rate and angular frequency over a, 1/m, without a combustion
    // response: eigenvalues of the discretized equations of the chamber, joined
    // to those of the nozzle at the same complex frequency. NumPy 2.5.5 and
    // SciPy 1.18.1, 20 Chebyshev points a zone.
    let cases = [
      // gamma, R_t, angle, R_c, cylinder, burning, q, growth, frequency,
      // tolerances
      (0.135, 0.025, 45.0, 0.05, 0.5, 0.1, 1, -0.0585, 5.7510, 0.01, 0.001),
      (0.2, 0.1, 30.0, 0.1, 1.5, 0.1, 1, -0.1270, 1.9188, 0.02, 0.025),
      (0.2, 0.1, 30.0, 0.1, 1.5, 0.1, 3, -0.1910, 5.7463, 0.04, 0.025),
      (0.2, 0.1, 30.0, 0.1, 0.4, 0.1, 1, -0.6303, 6.0577, 0.05, 0.025)];
    for (radius, throat, degrees, curvature, cylinder, burning, half_waves,
      growth, frequency, growth_tolerance, frequency_tolerance) in cases
    {
      let angle: f64 = degrees * PI / 180.0;
      let nozzle =
        ConvergentNozzle::new(1.2, radius, throat, angle, curvature).unwrap();
      let mode = ModalStability::longitudinal(
        cylinder, 1.0, burning, &nozzle, half_waves).unwrap();
      let damping = -mode.damping_rate() / growth;
      assert!((damping - 1.0).abs() < growth_tolerance, "{damping}");
      let ratio = mode.angular_frequency() / frequency;
      assert!((ratio - 1.0).abs() < frequency_tolerance, "{ratio}");
    }
  }

  #[test]
  fn a_reactive_nozzle_as_admittance_or_as_length_gives_the_same_frequency()
  {
    // To first order in Im Y, with a long chamber.
    let cavity = |length: f64|
      CylindricalCavity::new(0.2, length, 1250.0).unwrap()
        .mode(AcousticMode::FIRST_LONGITUDINAL).unwrap();
    let imaginary = 1.0e-3_f64;
    let flow = flow(0.1, 1.2, 0.0);
    let shifted = ModalStability::new(
      &cavity(1.0), &flow, Complex::new(0.01, imaginary)).unwrap();
    let exact = (PI - imaginary.atan()) * 1250.0;
    assert!((shifted.angular_frequency() / exact - 1.0).abs() < 1.0e-9);
  }

  #[test]
  fn a_slot_stands_in_for_a_cavity()
  {
    let mode = tangential();
    let gas = AbsorberGas { density: 25.0, speed_of_sound: 900.0 };
    let slot = QuarterWaveResonator::tuned(
      2.0e-5, mode.angular_frequency(), gas, 3000.0).unwrap();
    let absorber = ModalAbsorber::around_the_face(
      &slot.equivalent_helmholtz(), 40, mode.mode(), 13.0).unwrap();
    assert!((absorber.angular_frequency() / mode.angular_frequency() - 1.0)
      .abs() < 1.0e-14);
    assert!(absorber.first_order_change(mode.angular_frequency()).real < 0.0);
  }

  #[test]
  fn impossible_flows_and_responses_are_refused()
  {
    use CombustionStabilityError::*;
    let cavity = CylindricalCavity::new(0.18, 0.3, 1250.0).unwrap();
    let mode = cavity.mode(AcousticMode::FIRST_TANGENTIAL).unwrap();
    let make = |flow: ChamberFlow<f64>, admittance: Complex|
      ModalStability::new(&mode, &flow, admittance).map(|_| ());
    let zero = Complex::zero();
    assert_eq!(make(flow(0.0, 1.2, 0.1), zero), Err(MachNumberOutOfRange));
    assert_eq!(
      make(flow(0.2, 1.0, 0.1), zero), Err(HeatCapacityRatioNotAboveOne));
    assert_eq!(make(flow(0.2, 1.2, -0.1), zero), Err(NegativeLength));
    assert_eq!(
      make(flow(0.2, 1.2, 0.31), zero), Err(BurningZoneLongerThanChamber));
    assert_eq!(
      make(flow(0.2, 1.2, 0.1), Complex::new(f64::NAN, 0.0)),
      Err(NonFiniteAdmittance));
    assert_eq!(
      make(flow(0.2, 1.2, 0.1), Complex::from_real(-1.0)),
      Err(NonPositiveDamping));
    let uniform = cavity.mode(AcousticMode::new(0, 0, 0)).unwrap();
    assert_eq!(
      ModalStability::new(&uniform, &flow(0.2, 1.2, 0.1), zero).map(|_| ()),
      Err(UniformMode));
    let good = tangential();
    let try_response = |n: f64, tau: f64|
      good.dominant_root(&response(n, tau), None).map(|_| ());
    assert_eq!(try_response(-0.1, 1.0e-4), Err(NegativeInteractionIndex));
    assert_eq!(try_response(1.0, f64::NAN), Err(NegativeLag));
    let unknown = good.simulate(&response(1.0, 1.0), None, f64::NAN, 1e-5, 5);
    assert_eq!(unknown.map(|_| ()), Err(NonFiniteInitialPressure));
    let coarse = good.simulate(&response(1.0, 1.0), None, 1.0, 1.0e-3, 5);
    assert_eq!(coarse.map(|_| ()), Err(StepOutOfRange));
  }
}
