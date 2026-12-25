//! Second-order notch and low-pass filters for bending and slosh, at a fixed
//! sample time and with an explicit state.
//!
//! The prototype is Wie (2.30). It is discretized with the prewarped bilinear
//! map, Wie (2.60), in the form of two trapezoidal integrators. The update is
//! exactly the discrete transfer function: the gain and the phase at the
//! design frequency are those of the prototype at any sample time.
//!
//! Derivation note, section 6. [`SecondOrderFilter::update`] is flight code;
//! the constructors and the frequency response are for the host.
//! C++ twin: `Dynamics/AttitudeControl/SecondOrderFilter.h`.

use cosmos_numerical::field::RealField;

use super::transfer_function::Complex;
use super::AttitudeControlError;

/// The memory of the two trapezoidal integrators, in the unit of the signal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SecondOrderFilterState<T: RealField>
{
  /// `m_1` of the note, the integrator of the band-pass signal.
  pub band_memory: T,
  /// `m_2` of the note, the integrator of the low-pass signal.
  pub low_memory: T,
}

/// The output of one sample and the state for the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilterUpdate<T: RealField>
{
  pub output: T,
  pub state: SecondOrderFilterState<T>,
}

/// A filter with unit gain at zero frequency,
///
/// ```text
///   s^2/wz^2 + 2 zeta_z s/wz + 1
///   ----------------------------
///   s^2/wp^2 + 2 zeta_p s/wp + 1
/// ```
///
/// or the same with numerator 1, sampled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SecondOrderFilter<T: RealField>
{
  /// `g = tan(wp Ts / 2)`.
  integrator_gain: T,
  /// `f = 2 zeta_p + g`.
  band_feedback: T,
  /// `D = 1 / (1 + 2 zeta_p g + g^2)`.
  loop_factor: T,
  /// `r^2` with `r = tan(wp Ts / 2) / tan(wz Ts / 2)`; zero for a low-pass.
  high_weight: T,
  /// `2 zeta_z r`; zero for a low-pass.
  band_weight: T,
  pole_damping: T,
  sample_time: T,
}

impl<T: RealField> SecondOrderFilter<T>
{
  /// The general filter. Frequencies in rad/s, `sample_time` in s.
  ///
  /// `pole_damping` must be positive. `zero_damping` may have any sign: a
  /// negative one makes a nonminimum-phase filter (Wie Figs. 2.11 to 2.13).
  pub fn new(
    zero_frequency: T,
    zero_damping: T,
    pole_frequency: T,
    pole_damping: T,
    sample_time: T) -> Result<Self, AttitudeControlError>
  {
    if !zero_damping.is_finite()
    {
      return Err(AttitudeControlError::InvalidDampingRatio);
    }
    let two = T::one() + T::one();
    let low_pass =
      Self::low_pass(pole_frequency, pole_damping, sample_time)?;
    let zero_tangent = half_sample_tangent(zero_frequency, sample_time)?;
    let ratio = low_pass.integrator_gain / zero_tangent;
    Ok(Self
    {
      high_weight: ratio * ratio,
      band_weight: two * zero_damping * ratio,
      ..low_pass
    })
  }

  /// A notch: gain `zero_damping / pole_damping` and no phase shift at
  /// `center_frequency` (rad/s), Wie (2.33).
  pub fn notch(
    center_frequency: T,
    zero_damping: T,
    pole_damping: T,
    sample_time: T) -> Result<Self, AttitudeControlError>
  {
    if !(zero_damping >= T::zero())
    {
      return Err(AttitudeControlError::InvalidDampingRatio);
    }
    Self::new(
      center_frequency,
      zero_damping,
      center_frequency,
      pole_damping,
      sample_time)
  }

  /// A low-pass filter: gain `1 / (2 damping_ratio)` and phase -90 degrees at
  /// `corner_frequency` (rad/s), and gain zero at the Nyquist frequency.
  pub fn low_pass(
    corner_frequency: T,
    damping_ratio: T,
    sample_time: T) -> Result<Self, AttitudeControlError>
  {
    if !(damping_ratio > T::zero()) || !damping_ratio.is_finite()
    {
      return Err(AttitudeControlError::InvalidDampingRatio);
    }
    let one = T::one();
    let two = one + one;
    let integrator_gain = half_sample_tangent(corner_frequency, sample_time)?;
    Ok(Self
    {
      integrator_gain,
      band_feedback: two * damping_ratio + integrator_gain,
      loop_factor: one
        / (one + two * damping_ratio * integrator_gain
          + integrator_gain * integrator_gain),
      high_weight: T::zero(),
      band_weight: T::zero(),
      pole_damping: damping_ratio,
      sample_time,
    })
  }

  /// s.
  pub fn sample_time(&self) -> T { self.sample_time }

  /// The state in which a constant `input` passes unchanged. Start here to
  /// avoid a transient.
  pub fn steady_state(&self, input: T) -> SecondOrderFilterState<T>
  {
    SecondOrderFilterState { band_memory: T::zero(), low_memory: input }
  }

  /// One sample, (6.8) of the note.
  pub fn update(
    &self,
    state: &SecondOrderFilterState<T>,
    input: T) -> FilterUpdate<T>
  {
    let g = self.integrator_gain;
    let high = (input
      - self.band_feedback * state.band_memory
      - state.low_memory) * self.loop_factor;
    let band = g * high + state.band_memory;
    let low = g * band + state.low_memory;
    FilterUpdate
    {
      output: self.high_weight * high + self.band_weight * band + low,
      state: SecondOrderFilterState
      {
        band_memory: band + g * high,
        low_memory: low + g * band,
      },
    }
  }

  /// The response of the sampled filter to a sine of `angular_frequency`
  /// (rad/s, below the Nyquist frequency), (6.9) of the note. Exact, with the
  /// frequency warping included. Host only.
  pub fn frequency_response(&self, angular_frequency: T) -> Complex<T>
  {
    let one = T::one();
    let two = one + one;
    let t = (angular_frequency * self.sample_time / two).tangent()
      / self.integrator_gain;
    let numerator = Complex
    {
      real: one - self.high_weight * t * t,
      imaginary: self.band_weight * t,
    };
    let denominator = Complex
    {
      real: one - t * t,
      imaginary: two * self.pole_damping * t,
    };
    numerator / denominator
  }
}

/// `tan(w Ts / 2)` for a frequency strictly between zero and Nyquist.
fn half_sample_tangent<T: RealField>(
  angular_frequency: T,
  sample_time: T) -> Result<T, AttitudeControlError>
{
  if !(sample_time > T::zero()) || !sample_time.is_finite()
  {
    return Err(AttitudeControlError::InvalidSampleTime);
  }
  let angle = angular_frequency * sample_time;
  if !(angle > T::zero()) || !(angle < T::pi())
  {
    return Err(AttitudeControlError::FilterFrequencyOutOfRange);
  }
  Ok((angle / (T::one() + T::one())).tangent())
}

#[cfg(test)]
mod tests
{
  use super::*;

  /// s, chosen for the tests.
  const SAMPLE_TIME: f64 = 0.02;

  fn response_from_samples(
    filter: &SecondOrderFilter<f64>,
    angular_frequency: f64) -> Complex<f64>
  {
    // Let the transient decay, then project the output on the input's sine
    // and cosine over a whole number of half turns of the phase.
    let phase = angular_frequency * filter.sample_time();
    let settle = 40_000;
    let measure = 200_000;
    let mut state = filter.steady_state(0.0);
    let (mut sine_sum, mut cosine_sum) = (0.0, 0.0);
    let (mut ss, mut cc, mut sc) = (0.0, 0.0, 0.0);
    for n in 0..settle + measure
    {
      let angle = phase * n as f64;
      let update = filter.update(&state, angle.sin());
      state = update.state;
      if n >= settle
      {
        let (s, c) = angle.sin_cos();
        sine_sum += update.output * s;
        cosine_sum += update.output * c;
        ss += s * s;
        cc += c * c;
        sc += s * c;
      }
    }
    // Least squares for output = a sin + b cos; the response is a + j b.
    let determinant = ss * cc - sc * sc;
    Complex
    {
      real: (sine_sum * cc - cosine_sum * sc) / determinant,
      imaginary: (cosine_sum * ss - sine_sum * sc) / determinant,
    }
  }

  fn close(a: Complex<f64>, b: Complex<f64>, tolerance: f64)
  {
    let distance = (a - b).magnitude();
    assert!(distance < tolerance, "{a:?} against {b:?}");
  }

  /// At the centre of a notch the gain is `zeta_z / zeta_p` and the phase is
  /// zero, measured on the samples, also close to the Nyquist frequency
  /// (157 rad/s here).
  #[test]
  fn notch_has_the_design_gain_and_no_phase_at_its_centre()
  {
    for center in [2.0, 20.0, 90.0, 140.0]
    {
      let filter =
        SecondOrderFilter::notch(center, 0.1, 0.7, SAMPLE_TIME).unwrap();
      let expected = Complex { real: 0.1 / 0.7, imaginary: 0.0 };
      close(response_from_samples(&filter, center), expected, 1.0e-9);
      close(filter.frequency_response(center), expected, 1.0e-14);
    }
    // Zero damping of the zeros removes the signal.
    let full =
      SecondOrderFilter::notch(20.0, 0.0, 1.0, SAMPLE_TIME).unwrap();
    assert!(response_from_samples(&full, 20.0).magnitude() < 1.0e-9);
  }

  /// At its corner a low-pass filter has gain `1 / (2 zeta)` and phase -90
  /// degrees.
  #[test]
  fn low_pass_has_the_design_gain_and_phase_at_its_corner()
  {
    for (corner, damping) in [(5.0, 0.7), (60.0, 0.5), (130.0, 1.0)]
    {
      let filter =
        SecondOrderFilter::low_pass(corner, damping, SAMPLE_TIME).unwrap();
      let expected = Complex { real: 0.0, imaginary: -0.5 / damping };
      close(response_from_samples(&filter, corner), expected, 1.0e-9);
      close(filter.frequency_response(corner), expected, 1.0e-13);
    }
  }

  /// The whole frequency axis: the samples follow (6.9), which is the
  /// prototype at the warped frequency.
  #[test]
  fn samples_follow_the_warped_prototype()
  {
    let (zero_frequency, zero_damping) = (12.0, 0.2);
    let (pole_frequency, pole_damping) = (25.0, 0.6);
    let filters = [
      SecondOrderFilter::new(
        zero_frequency,
        zero_damping,
        pole_frequency,
        pole_damping,
        SAMPLE_TIME)
      .unwrap(),
      // Nonminimum phase: the zeros in the right half plane.
      SecondOrderFilter::new(
        zero_frequency,
        -zero_damping,
        pole_frequency,
        pole_damping,
        SAMPLE_TIME)
      .unwrap(),
    ];
    for (filter, sign) in filters.iter().zip([1.0, -1.0])
    {
      for frequency in [0.5, 12.0, 25.0, 80.0, 150.0]
      {
        // The prototype, its corner frequencies prewarped, at the warped
        // frequency, from the s-domain definition.
        let warp = |w: f64| (0.5 * w * SAMPLE_TIME).tan();
        let ratio = |corner: f64| warp(frequency) / warp(corner);
        let (z, p) = (ratio(zero_frequency), ratio(pole_frequency));
        let prototype = Complex
        {
          real: 1.0 - z * z,
          imaginary: 2.0 * sign * zero_damping * z,
        } / Complex
        {
          real: 1.0 - p * p,
          imaginary: 2.0 * pole_damping * p,
        };
        close(filter.frequency_response(frequency), prototype, 1.0e-12);
        close(response_from_samples(filter, frequency), prototype, 1.0e-6);
      }
    }
  }

  /// Wie (2.34): the largest phase lag and lead of a notch lie at
  /// `x^2 = 1 + 2 zz zp -+ sqrt((1 + 2 zz zp)^2 - 1)` of the centre, on the
  /// warped axis.
  #[test]
  fn extreme_phase_of_a_notch_is_where_wie_puts_it()
  {
    let (zero_damping, pole_damping, center) = (0.1, 0.7, 40.0);
    let filter = SecondOrderFilter::notch(
      center, zero_damping, pole_damping, SAMPLE_TIME).unwrap();
    let s = 1.0 + 2.0 * zero_damping * pole_damping;
    let spread = (s * s - 1.0_f64).sqrt();
    for x in [(s - spread).sqrt(), (s + spread).sqrt()]
    {
      // The real frequency whose warped image is x times that of the centre.
      let warped = x * (0.5 * center * SAMPLE_TIME).tan();
      let frequency = 2.0 / SAMPLE_TIME * warped.atan();
      let phase = |w: f64| filter.frequency_response(w).argument().abs();
      let step = 1.0e-3 * frequency;
      assert!(phase(frequency) > phase(frequency - step));
      assert!(phase(frequency) > phase(frequency + step));
      // Its size, 2 atan(sqrt(zp / zz)) - 90 degrees.
      let size = 2.0 * (pole_damping / zero_damping).sqrt().atan()
        - std::f64::consts::FRAC_PI_2;
      assert!((phase(frequency) - size).abs() < 1.0e-12);
    }
  }

  /// The same recursion computed by an independent program.
  ///
  /// Reference: SciPy 1.18.1, `scipy.signal.bilinear` on the prototype with
  /// both corner frequencies prewarped, then `scipy.signal.lfilter` on
  /// `x_n = sin(0.7 n) + 0.3 (-1)^n + (n >= 3)`, zero initial state, sample
  /// time 0.02 s: a notch at 20 rad/s with damping 0.1 and 0.7, a low-pass at
  /// 30 rad/s with damping 0.6, and the filter with zeros at 12 rad/s, damping
  /// 0.2, and poles at 25 rad/s, damping 0.6.
  #[test]
  fn output_equals_scipys_bilinear_filter()
  {
    let references = [
      // notch
      [
        0.24491930220454095, 0.20128731111437034, 0.92910605062238194,
        0.90527813098211485, 0.82211806085533279, -0.22847890532126475,
        0.27834990121370329, -0.053506689170343187, 1.0418008300435051,
        0.94251001256313005, 1.8339198676753921, 1.2026753121874421,
      ],
      // low-pass
      [
        0.019569720523518734, 0.085722303444838319, 0.24435798896540262,
        0.55107853570857723, 0.9532234223810111, 1.2411756320590099,
        1.2396950988933888, 0.97574019064902573, 0.62549575095279919,
        0.40488330220228108, 0.45507969408351379, 0.77332812289723174,
      ],
      // zeros at 12 rad/s, poles at 25 rad/s
      [
        1.0423867303524161, 0.6837550346355179, 3.5515279636898018,
        2.6986656335783956, 1.3828508041991854, -3.9914674296444508,
        -1.8019770009005731, -2.8869032273682818, 2.5589605823798927,
        2.3742949435703578, 6.114216059134888, 2.5406728627967041,
      ],
    ];
    let filters = [
      SecondOrderFilter::notch(20.0, 0.1, 0.7, SAMPLE_TIME).unwrap(),
      SecondOrderFilter::low_pass(30.0, 0.6, SAMPLE_TIME).unwrap(),
      SecondOrderFilter::new(12.0, 0.2, 25.0, 0.6, SAMPLE_TIME).unwrap(),
    ];
    for (filter, reference) in filters.iter().zip(&references)
    {
      let mut state = filter.steady_state(0.0);
      for (n, expected) in reference.iter().enumerate()
      {
        let alternating = if n % 2 == 0 { 0.3 } else { -0.3 };
        let step = if n >= 3 { 1.0 } else { 0.0 };
        let update =
          filter.update(&state, (0.7 * n as f64).sin() + alternating + step);
        state = update.state;
        assert!((update.output - expected).abs() < 1.0e-13);
      }
    }
  }

  /// A constant passes unchanged from the first sample when the filter starts
  /// in its steady state, and the gain at zero frequency is one.
  #[test]
  fn constant_input_passes_unchanged()
  {
    for filter in [
      SecondOrderFilter::notch(20.0, 0.1, 0.7, SAMPLE_TIME).unwrap(),
      SecondOrderFilter::low_pass(30.0, 0.6, SAMPLE_TIME).unwrap(),
      SecondOrderFilter::new(12.0, 0.2, 25.0, 0.6, SAMPLE_TIME).unwrap(),
    ]
    {
      let level = -3.7;
      let mut state = filter.steady_state(level);
      for _ in 0..100
      {
        let update = filter.update(&state, level);
        assert_eq!(update.output, level);
        state = update.state;
      }
      // From rest it gets there too.
      let mut state = filter.steady_state(0.0);
      let mut output = 0.0;
      for _ in 0..2000
      {
        let update = filter.update(&state, level);
        output = update.output;
        state = update.state;
      }
      assert!((output - level).abs() < 1.0e-12);
      assert_eq!(
        filter.frequency_response(0.0), Complex { real: 1.0, imaginary: 0.0 });
    }
  }

  /// Positive pole damping makes every filter below the Nyquist frequency
  /// stable: the response to one unit sample dies out.
  #[test]
  fn impulse_response_decays_for_all_legal_parameters()
  {
    let nyquist = std::f64::consts::PI / SAMPLE_TIME;
    for fraction in [1.0e-3, 0.1, 0.5, 0.9, 0.999]
    {
      for damping in [0.01, 0.7, 5.0]
      {
        let filter = SecondOrderFilter::notch(
          fraction * nyquist, 0.0, damping, SAMPLE_TIME).unwrap();
        let mut state = filter.update(&filter.steady_state(0.0), 1.0).state;
        let mut size = 0.0;
        for _ in 0..4_000_000
        {
          state = filter.update(&state, 0.0).state;
          size = state.band_memory.abs() + state.low_memory.abs();
          if size < 1.0e-9
          {
            break;
          }
        }
        assert!(size < 1.0e-9, "fraction {fraction} damping {damping}");
      }
    }
  }

  /// A slosh filter at a high sample rate in single precision, `w Ts = 1e-3`.
  ///
  /// The poles of the usual biquad sit in `1 + a1 + a2 = 1.0e-6`, and the
  /// single-precision numbers near 2 are 2.4e-7 apart: computed that way
  /// (NumPy 2.5.5, float32 against float64, this input), the output is wrong by
  /// up to 0.023. In the two-integrator form it is right to a few 1e-6.
  #[test]
  fn low_frequency_filter_survives_single_precision()
  {
    let double =
      SecondOrderFilter::notch(1.0_f64, 0.1, 0.7, 1.0e-3).unwrap();
    let single =
      SecondOrderFilter::notch(1.0_f32, 0.1, 0.7, 1.0e-3).unwrap();
    let mut a = double.steady_state(0.0);
    let mut b = single.steady_state(0.0);
    let mut worst: f64 = 0.0;
    for n in 0..100_000
    {
      let input = (1.3e-3 * n as f64).sin();
      let (x, y) = (double.update(&a, input), single.update(&b, input as f32));
      a = x.state;
      b = y.state;
      worst = worst.max((x.output - y.output as f64).abs());
    }
    assert!(worst < 1.0e-5, "worst difference {worst}");
  }

  #[test]
  fn rejects_parameters_outside_their_domain()
  {
    let nyquist = std::f64::consts::PI / SAMPLE_TIME;
    let out_of_range = Err(AttitudeControlError::FilterFrequencyOutOfRange);
    for frequency in [0.0, -1.0, 1.001 * nyquist, f64::NAN, f64::INFINITY]
    {
      assert_eq!(
        SecondOrderFilter::low_pass(frequency, 0.7, SAMPLE_TIME),
        out_of_range);
      assert_eq!(
        SecondOrderFilter::new(frequency, 0.1, 20.0, 0.7, SAMPLE_TIME),
        out_of_range);
    }
    for damping in [0.0, -0.1, f64::NAN, f64::INFINITY]
    {
      assert_eq!(
        SecondOrderFilter::notch(20.0, 0.1, damping, SAMPLE_TIME),
        Err(AttitudeControlError::InvalidDampingRatio));
    }
    assert_eq!(
      SecondOrderFilter::notch(20.0, -0.1, 0.7, SAMPLE_TIME),
      Err(AttitudeControlError::InvalidDampingRatio));
    for sample_time in [0.0, -0.02, f64::NAN, f64::INFINITY]
    {
      assert_eq!(
        SecondOrderFilter::notch(20.0, 0.1, 0.7, sample_time),
        Err(AttitudeControlError::InvalidSampleTime));
    }
  }
}
