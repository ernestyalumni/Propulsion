//! Subsonic to supersonic axial force: pressure on a slope, skin friction, and
//! the ends of the body with and without exhaust. Note, section 5.
//!
//! C++ twin: `Aerodynamics/AxialForce.h`.

// `!(x > 0)` also refuses a value that is not a number.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use cosmos_numerical::field::RealField;

use crate::blending::{smooth_step, WAVE_DRAG_END_MACH, WAVE_DRAG_START_MACH};
use crate::compressible_flow::stagnation_pressure_coefficient;
use crate::AerodynamicsError;

/// Reference temperature of a turbulent boundary layer, eq. (19): the weights
/// of the Mach number squared and of the wall temperature. Sommer & Short,
/// NACA TN 3391, eq. (2), p. 17.
pub const REFERENCE_TEMPERATURE_MACH_WEIGHT: f64 = 0.035;
pub const REFERENCE_TEMPERATURE_WALL_WEIGHT: f64 = 0.45;
/// Sutherland's temperature of air, K: 216 degrees Rankine in TN 3391, p. 29.
/// Used for every gas; for carbon dioxide it changes the friction by 3 %.
pub const FRICTION_SUTHERLAND_TEMPERATURE: f64 = 120.0;
/// Prandtl's and Schlichting's mean friction of a turbulent boundary layer,
/// `0.46 / (log10 Re)^2.6`: TN 3391, eq. (C2), p. 28.
pub const TURBULENT_FRICTION_FACTOR: f64 = 0.46;
pub const TURBULENT_FRICTION_EXPONENT: f64 = 2.6;
/// Mean friction of Blasius' laminar boundary layer times the root of the
/// Reynolds number: four times the wall slope 0.332057 of `f''' + f f''/2 = 0`.
pub const LAMINAR_FRICTION_FACTOR: f64 = 1.328229;
/// The turbulent law has a pole at Re = 1 and is not used below this value,
/// where the laminar friction is the larger one anyway.
const TURBULENT_LAW_START: f64 = 1.0e3;

/// Pressure on a blunt face over the stagnation pressure: 0.75 below Mach 0.9,
/// from Polhamus, NACA RM L57F25; 0.90 from Mach 1.5, from the cylinder of
/// NASA TM X-1658, Fig. 3. Eq. (21).
pub const SUBSONIC_FACE_SHARE: f64 = 0.75;
pub const SUPERSONIC_FACE_SHARE: f64 = 0.90;
const FACE_SHARE_START_MACH: f64 = 0.9;
const FACE_SHARE_END_MACH: f64 = 1.5;
/// The load on a blunt face stays constant until the cosine of the angle of
/// attack falls below the reciprocal of this number. Same cylinder.
pub const FACE_INCIDENCE_FACTOR: f64 = 1.15;

/// Below this axial Mach number the formula for a cone is evaluated at this
/// one, eq. (18). The ogives of NASA TM X-3128 have nearly the same pressure
/// drag at Mach 1.2 as at 1.5 and 2, while the formula would go on rising.
pub const CONE_PRESSURE_START_MACH: f64 = 1.5;

/// Pressure coefficient on the windward side of a slope in the axial stream,
/// eq. (18): that of a cone of the same slope (NASA TN D-6996, eq. 10, p. 9),
/// held to the stagnation pressure, and fading below Mach 1.2.
///
/// `sine` is the sine of the angle between wall and axis.
pub fn windward_slope_pressure_coefficient<T: RealField>(
  axial_mach: T,
  sine: T,
  heat_capacity_ratio: T,
) -> T
{
  let one = T::one();
  let share = smooth_step(
    axial_mach, T::from_f64(WAVE_DRAG_START_MACH),
    T::from_f64(WAVE_DRAG_END_MACH));
  if share == T::zero()
  {
    return T::zero();
  }
  let mach = axial_mach.maximum(T::from_f64(CONE_PRESSURE_START_MACH));
  let similarity = (mach * mach - one).square_root() * sine;
  let cone = T::from_f64(4.0) * sine * sine
    * (T::from_f64(2.5) + T::from_f64(8.0) * similarity)
    / (one + T::from_f64(16.0) * similarity);
  share * cone.minimum(
    stagnation_pressure_coefficient(axial_mach, heat_capacity_ratio))
}

/// Mean skin-friction coefficient on the wetted area, eq. (19).
///
/// Mach and Reynolds number belong to the axial velocity, the latter to the
/// length of the body. The temperature of the air is in K. The larger of the
/// turbulent and the laminar law, so turbulent from a reduced Reynolds number
/// of 1.3e4.
pub fn skin_friction_coefficient<T: RealField>(
  mach: T,
  reynolds: T,
  wall_temperature_ratio: T,
  temperature: T,
) -> T
{
  if !(reynolds > T::zero())
  {
    return T::zero();
  }
  let one = T::one();
  let reference = one
    + T::from_f64(REFERENCE_TEMPERATURE_MACH_WEIGHT) * mach * mach
    + T::from_f64(REFERENCE_TEMPERATURE_WALL_WEIGHT)
      * (wall_temperature_ratio - one);
  let sutherland = T::from_f64(FRICTION_SUTHERLAND_TEMPERATURE) / temperature;
  let viscosity = reference * reference.square_root() * (one + sutherland)
    / (reference + sutherland);
  let reduced = reynolds / (reference * viscosity);
  let laminar = T::from_f64(LAMINAR_FRICTION_FACTOR) / reduced.square_root();
  let friction = if reduced > T::from_f64(TURBULENT_LAW_START)
  {
    let decades =
      reduced.natural_logarithm() / T::from_f64(10.0).natural_logarithm();
    laminar.maximum(T::from_f64(TURBULENT_FRICTION_FACTOR)
      / decades.power(T::from_f64(TURBULENT_FRICTION_EXPONENT)))
  }
  else
  {
    laminar
  };
  friction / reference
}

/// Mean pressure coefficient on a blunt face that leads, on the full dynamic
/// pressure, eq. (21). `cosine` is the axial speed over the speed.
pub fn leading_face_pressure_coefficient<T: RealField>(
  mach: T,
  cosine: T,
  heat_capacity_ratio: T,
) -> T
{
  let subsonic = T::from_f64(SUBSONIC_FACE_SHARE);
  let supersonic = smooth_step(
    mach, T::from_f64(FACE_SHARE_START_MACH),
    T::from_f64(FACE_SHARE_END_MACH));
  let share = subsonic
    + supersonic * (T::from_f64(SUPERSONIC_FACE_SHARE) - subsonic);
  share * stagnation_pressure_coefficient(mach, heat_capacity_ratio)
    * (T::from_f64(FACE_INCIDENCE_FACTOR) * cosine).minimum(T::one())
}

/// Engines on an end of the body, as the air sees them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineExhaust<T>
{
  /// Thrust of the engines that fire, N, with the ambient pressure on their
  /// exits already counted.
  pub thrust: T,
  /// Exit area of the engines that fire, m^2.
  pub exit_area: T,
}

impl<T: RealField> EngineExhaust<T>
{
  /// No engine fires.
  pub fn none() -> Self
  {
    Self { thrust: T::zero(), exit_area: T::zero() }
  }

  /// From the thrust in N and the exit area in m^2, neither negative.
  pub fn new(thrust: T, exit_area: T) -> Result<Self, AerodynamicsError>
  {
    if !(thrust >= T::zero() && thrust.is_finite())
    {
      return Err(AerodynamicsError::CoefficientOutOfRange);
    }
    if !(exit_area >= T::zero() && exit_area.is_finite())
    {
      return Err(AerodynamicsError::NonPositiveArea);
    }
    Ok(Self { thrust, exit_area })
  }

  /// Thrust over dynamic pressure in Pa and area in m^2. Zero without thrust,
  /// even at rest.
  pub fn thrust_coefficient(&self, dynamic_pressure: T, area: T) -> T
  {
    if self.thrust > T::zero()
    {
      self.thrust / (dynamic_pressure * area)
    }
    else
    {
      T::zero()
    }
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  /// Surface pressure coefficient of a cone in exact conical flow (Taylor and
  /// Maccoll) for c_p/c_v = 1.4: Mach number, half-angle in degrees, value.
  /// Integrated with SciPy 1.18.1, `solve_ivp` and `brentq` on the shock angle.
  const EXACT_CONES: [(f64, f64, f64); 12] = [
    (1.5, 5.0, 0.0397), (1.5, 10.0, 0.1238), (1.5, 20.0, 0.3870),
    (2.0, 5.0, 0.0340), (2.0, 10.0, 0.1045), (2.0, 20.0, 0.3255),
    (3.0, 5.0, 0.0282), (3.0, 10.0, 0.0875), (3.0, 20.0, 0.2843),
    (5.0, 5.0, 0.0230), (5.0, 10.0, 0.0748), (5.0, 20.0, 0.2605),
  ];

  #[test]
  fn the_slope_pressure_is_within_six_percent_of_exact_cones()
  {
    for (mach, degrees, exact) in EXACT_CONES
    {
      let value = windward_slope_pressure_coefficient(
        mach, degrees.to_radians().sin(), 1.4);
      assert!((value / exact - 1.0).abs() < 0.06, "{mach} {degrees}: {value}");
    }
    // 2 sin^2 at a large product of beta and slope
    let steep = windward_slope_pressure_coefficient(1.0e4_f64, 0.2, 1.4);
    assert!((steep - 0.08).abs() < 1.0e-4);
  }

  #[test]
  fn a_slope_has_no_pressure_below_the_drag_rise()
  {
    let c = |mach| windward_slope_pressure_coefficient(mach, 0.3_f64, 1.4);
    assert_eq!(c(0.5), 0.0);
    assert_eq!(c(0.8), 0.0);
    assert!((c(1.0) - 0.5 * c(1.2)).abs() < 1.0e-15);
    // level from the end of the rise to where the law of cones takes over
    assert_eq!(c(1.2), c(1.5));
    assert!(c(2.0) < c(1.5));
    // a wall across the stream feels the stagnation pressure and no more
    for mach in [1.2, 1.5, 3.0]
    {
      let wall = windward_slope_pressure_coefficient(mach, 1.0_f64, 1.4);
      assert_eq!(wall, stagnation_pressure_coefficient(mach, 1.4));
    }
  }

  #[test]
  fn friction_without_compressibility_is_the_plate_law()
  {
    let friction = |re: f64| skin_friction_coefficient(0.0, re, 1.0, 288.15);
    // Schlichting's 0.46 / 7^2.6 and Blasius' 1.328229 / 10
    assert!((friction(1.0e7) - 0.46 / 7.0_f64.powf(2.6)).abs() < 1.0e-16);
    assert!((friction(100.0) - 0.132_822_9).abs() < 1.0e-15);
    assert_eq!(friction(0.0), 0.0);
    // the laws cross at 1.3e4, and the pole at Re = 1 is out of reach
    assert!(friction(1.28e4) == 1.328_229 / 1.28e4_f64.sqrt());
    assert!(friction(1.34e4) > 1.328_229 / 1.34e4_f64.sqrt());
    let mut previous = friction(1.0e-3);
    let mut re = 1.0e-3;
    while re < 1.0e10
    {
      re *= 1.02;
      let next = friction(re);
      assert!(next < previous && next > 0.97 * previous, "Re = {re}");
      previous = next;
    }
  }

  /// NASA TN D-6945 and TN 3391 agree that heating thins the friction. The
  /// numbers are this formula evaluated by hand for Mach 2, an insulated wall
  /// and 216.65 K: T* = 1 + 0.14 + 0.45 * 0.704 = 1.4568.
  #[test]
  fn friction_falls_with_mach_number()
  {
    let sutherland = 120.0 / 216.65;
    let viscosity = 1.4568_f64.powf(1.5) * (1.0 + sutherland)
      / (1.4568 + sutherland);
    let reduced = 1.0e8 / (1.4568 * viscosity);
    let expected = 0.46 / reduced.log10().powf(2.6) / 1.4568;
    let value = skin_friction_coefficient(2.0, 1.0e8, 1.704, 216.65);
    assert!((value - expected).abs() < 1.0e-15);
    let incompressible = skin_friction_coefficient(0.0, 1.0e8, 1.0, 216.65);
    assert!((value / incompressible - 0.76).abs() < 0.02);
  }

  #[test]
  fn a_blunt_face_keeps_its_load_to_twenty_nine_degrees()
  {
    let c = |mach, cosine: f64|
      leading_face_pressure_coefficient(mach, cosine, 1.4);
    assert_eq!(c(0.0, 1.0), 0.75);
    assert_eq!(c(2.0, 1.0), c(2.0, 29.0_f64.to_radians().cos()));
    assert!(c(2.0, 31.0_f64.to_radians().cos()) < c(2.0, 1.0));
    assert!((c(1.2, 1.0) / stagnation_pressure_coefficient(1.2, 1.4) - 0.825)
      .abs() < 1.0e-14);
    assert_eq!(c(2.0, 0.0), 0.0);
  }

  #[test]
  fn thrust_is_compared_with_the_stream()
  {
    let exhaust = EngineExhaust::new(4.0e6_f64, 5.0).unwrap();
    assert_eq!(exhaust.thrust_coefficient(2.0e4, 50.0), 4.0);
    assert_eq!(exhaust.thrust_coefficient(0.0, 50.0), f64::INFINITY);
    assert_eq!(EngineExhaust::<f64>::none().thrust_coefficient(0.0, 50.0), 0.0);
    assert!(EngineExhaust::new(-1.0, 1.0).is_err());
    assert!(EngineExhaust::new(1.0, f64::NAN).is_err());
  }
}
