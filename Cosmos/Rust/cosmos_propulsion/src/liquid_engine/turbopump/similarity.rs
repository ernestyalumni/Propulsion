//! Head, specific speed and size, from similarity: section 2 of the note.
//!
//! For geometrically similar pumps, `g0 H / (omega D)^2` and the efficiency
//! depend only on `Q / (omega D^3)`. Eliminating the diameter leaves the
//! specific speed, a number of the shape alone.
//! C++ twin: `Turbopump/Similarity.h`.

use cosmos_numerical::field::RealField;

use super::{is_positive, TurbopumpError};

/// Standard gravity, m/s^2, exact by definition. It only turns a head into an
/// energy per mass.
pub const STANDARD_GRAVITY: f64 = 9.80665;

/// The international foot, m, exact by definition.
pub const FOOT: f64 = 0.3048;

/// One US gallon (231 cubic inches) per minute, m^3/s, exact by definition.
pub const GALLON_PER_MINUTE: f64 = 3.785411784e-3 / 60.0;

/// One revolution per minute, rad/s.
pub const REVOLUTION_PER_MINUTE: f64 = core::f64::consts::PI / 30.0;

/// Chosen: how far a head may exceed a whole number of stages, in stages, and
/// still be given that number. Where four units of round-off of the count are
/// more than this, as in single precision, they are the slack.
pub const STAGE_COUNT_SLACK: f64 = 1.0e-9;

/// Head, m, of a rise of total pressure, Pa, in a liquid of `density`, kg/m^3.
/// Humble Eq. 5.59.
pub fn head_from_pressure_rise<T: RealField>(pressure_rise: T, density: T) -> T
{
  pressure_rise / (density * T::from_f64(STANDARD_GRAVITY))
}

/// Rise of total pressure, Pa, of a `head`, m, in a liquid of `density`,
/// kg/m^3.
pub fn pressure_rise_from_head<T: RealField>(head: T, density: T) -> T
{
  density * T::from_f64(STANDARD_GRAVITY) * head
}

/// Dimensionless specific speed `omega sqrt(Q) / (g0 H)^(3/4)`, with `speed` in
/// rad/s, `volumetric_flow` in m^3/s and the `head` of one stage in m.
/// Sutton Eq. 10-9. Humble Eq. 5.61 leaves out g0, so his value is
/// `g0^(3/4) = 5.54` times this one.
pub fn specific_speed<T: RealField>(speed: T, volumetric_flow: T, head: T) -> T
{
  let energy = T::from_f64(STANDARD_GRAVITY) * head;
  speed * volumetric_flow.square_root() / energy.power(T::from_f64(0.75))
}

/// The same number as `N sqrt(Q) / H^(3/4)` with N in rpm, Q in US gallons per
/// minute and H in feet: 2733.0 times the dimensionless one.
pub fn us_customary_specific_speed<T: RealField>(specific_speed: T) -> T
{
  let factor = (FOOT * STANDARD_GRAVITY).powf(0.75)
    / (REVOLUTION_PER_MINUTE * GALLON_PER_MINUTE.sqrt());
  T::from_f64(factor) * specific_speed
}

/// `g0 H / u^2` with the `head` of one stage in m and the impeller `tip_speed`
/// in m/s: Humble's and SP-8109's psi. Sutton's psi, Eq. 10-11, is
/// `1 / sqrt(2 g0 H / u^2)`.
pub fn head_coefficient<T: RealField>(head: T, tip_speed: T) -> T
{
  T::from_f64(STANDARD_GRAVITY) * head / (tip_speed * tip_speed)
}

/// Tip speed, m/s, for the `head` of one stage, m. Humble Eq. 5.62, which
/// recommends a head coefficient of 0.60 for hydrogen and 0.55 otherwise.
pub fn impeller_tip_speed<T: RealField>(head: T, head_coefficient: T) -> T
{
  (T::from_f64(STANDARD_GRAVITY) * head / head_coefficient).square_root()
}

/// Diameter, m, whose rim moves at `tip_speed`, m/s, at `speed`, rad/s.
/// Humble Eq. 5.66 leaves out the 2.
pub fn impeller_diameter<T: RealField>(tip_speed: T, speed: T) -> T
{
  T::from_f64(2.0) * tip_speed / speed
}

/// The fewest equal stages that give `head` when one stage gives at most
/// `maximum_stage_head`, both in m. Humble Table 5.13. Rejects a count of 2^31
/// or more, which does not fit a 32-bit integer.
pub fn stage_count<T: RealField>(
  head: T,
  maximum_stage_head: T,
) -> Result<usize, TurbopumpError>
{
  if !is_positive(head) || !is_positive(maximum_stage_head)
  {
    return Err(TurbopumpError::NonPositiveHead);
  }
  let ratio = head / maximum_stage_head;
  let round_off = T::from_f64(4.0) * T::machine_epsilon() * ratio;
  let slack = T::from_f64(STAGE_COUNT_SLACK).maximum(round_off);
  let count = (-(slack - ratio).floor()).maximum(T::one());
  if !(count < T::from_f64(2147483648.0))
  {
    return Err(TurbopumpError::StageCountOutOfRange);
  }
  Ok(count.to_f64() as usize)
}

#[cfg(test)]
mod tests
{
  use super::*;

  const POUND_PER_SQUARE_INCH: f64 = 6894.757293168361;
  const HORSEPOWER: f64 = 745.6998715822702;

  fn relative(value: f64, reference: f64) -> f64
  {
    (value / reference - 1.0).abs()
  }

  #[test]
  fn head_and_pressure_rise_invert_each_other()
  {
    let head = head_from_pressure_rise(40.0e6, 1141.0);
    assert!(relative(pressure_rise_from_head(head, 1141.0), 40.0e6) < 1.0e-15);
  }

  /// The customary number is formed from its own units, not from the factor
  /// in the code. 2733.0 is the factor quoted in the note.
  #[test]
  fn us_customary_specific_speed_is_the_customary_formula()
  {
    let (rpm, gallons_per_minute, feet) = (31494.0_f64, 637.8_f64, 16858.0_f64);
    let dimensionless = specific_speed(
      rpm * REVOLUTION_PER_MINUTE,
      gallons_per_minute * GALLON_PER_MINUTE,
      feet * FOOT,
    );
    let customary = rpm * gallons_per_minute.sqrt() / feet.powf(0.75);
    let converted = us_customary_specific_speed(dimensionless);
    assert!(relative(converted, customary) < 1.0e-14);
    assert!((us_customary_specific_speed(1.0_f64) - 2733.0).abs() < 0.05);
  }

  /// The specific speed belongs to a shape: it cannot change when every length
  /// is scaled and the pump is run at another speed at the same flow
  /// coefficient.
  #[test]
  fn specific_speed_is_the_same_for_similar_pumps()
  {
    let reference = specific_speed(1000.0, 0.2, 3000.0);
    let (length, rate) = (1.7_f64, 0.6_f64);
    let scaled = specific_speed(
      1000.0 * rate,
      0.2 * rate * length.powi(3),
      3000.0 * (rate * length).powi(2),
    );
    assert!(relative(scaled, reference) < 1.0e-14);
  }

  #[test]
  fn size_follows_from_the_head_coefficient()
  {
    let tip_speed = impeller_tip_speed(3576.0, 0.55);
    assert!(relative(head_coefficient(3576.0, tip_speed), 0.55) < 1.0e-15);
    let diameter = impeller_diameter(tip_speed, 1450.0);
    assert!(relative(1450.0 * diameter / 2.0, tip_speed) < 1.0e-15);
  }

  #[test]
  fn stages_are_counted_up_and_not_past_an_exact_multiple()
  {
    assert_eq!(stage_count(1.0, 100.0), Ok(1));
    assert_eq!(stage_count(100.0, 100.0), Ok(1));
    assert_eq!(stage_count(0.3, 0.1), Ok(3));
    assert_eq!(stage_count(0.3 * (1.0 + 1.0e-8), 0.1), Ok(4));
    let too_many = Err(TurbopumpError::StageCountOutOfRange);
    assert_eq!(stage_count(1.0e30, 1.0), too_many);
    assert_eq!(stage_count(2147483648.0, 1.0), too_many);
    assert_eq!(stage_count(2147483647.0, 1.0), Ok(2147483647));
    assert_eq!(stage_count(0.0, 1.0), Err(TurbopumpError::NonPositiveHead));
    assert_eq!(
      stage_count(f64::NAN, 1.0),
      Err(TurbopumpError::NonPositiveHead)
    );
  }

  /// A head of m stages, computed as a product, asks for m stages in both
  /// precisions. A slack of 1e-9 alone is lost in the round-off of single
  /// precision, which then asks for m + 1 at one in seven multiples of 0.1.
  #[test]
  fn a_head_of_whole_stages_is_counted_exactly()
  {
    for stages in 1..=2000_usize
    {
      for stage_head in [0.1, 1234.5, 7714.6667]
      {
        let head = stages as f64 * stage_head;
        assert_eq!(stage_count(head, stage_head), Ok(stages));
        let stage_head = stage_head as f32;
        let head = stages as f32 * stage_head;
        assert_eq!(stage_count(head, stage_head), Ok(stages));
      }
    }
  }

  /// Sutton Problem 10-4: 100 gal/min, 1000 ft, efficiency 0.84. An extra
  /// check; the book rounds to three digits.
  #[test]
  fn sutton_problem_10_4()
  {
    let flow = 100.0 * GALLON_PER_MINUTE;
    let printed = [
      (1.00, 433.0, 30.0),
      (0.720, 312.0, 21.6),
      (0.810, 350.0, 24.3),
      (1.14, 494.0, 34.2),
      (1.37, 594.0, 41.1),
    ];
    for (specific_gravity, pressure, power) in printed
    {
      let density = 1000.0 * specific_gravity;
      let rise = pressure_rise_from_head(1000.0 * FOOT, density);
      assert!(relative(rise / POUND_PER_SQUARE_INCH, pressure) < 0.005);
      let shaft = rise * flow / 0.84;
      assert!(relative(shaft / HORSEPOWER, power) < 0.005);
    }
  }
}
