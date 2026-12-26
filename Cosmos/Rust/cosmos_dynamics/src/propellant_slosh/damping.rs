//! Damping of lateral slosh by the viscous boundary layer and by ring baffles,
//! as ratios to critical damping. Note, section 12.
//!
//! Each correlation says whether it is used inside the range of the tests
//! behind it. A tank of 9 m diameter in flight is outside for the viscous
//! part: the tests stop at a viscous group five times larger.
//! C++ twin: `Dynamics/PropellantSlosh/Damping.h`.

use cosmos_numerical::field::RealField;

use super::cylinder::LATERAL_MODE_ROOTS;
use super::tank::TankGeometry;
use super::PropellantSloshError;

/// Smallest viscous group in the data behind eq. (53): water in a tank of
/// radius 1.525 m. NASA SP-106, Fig. 4.6 (p. 111), last data point.
pub const TESTED_VISCOUS_GROUP_MINIMUM: f64 = 4.0e-4;

/// Largest viscous group in the same data: oil in a tank of radius 0.152 m.
pub const TESTED_VISCOUS_GROUP_MAXIMUM: f64 = 2.1e-2;

/// Period parameters between which `C_D = 15 K^(-1/2)` was measured.
/// NASA SP-106, p. 122.
pub const TESTED_PERIOD_PARAMETER_MINIMUM: f64 = 2.0;
pub const TESTED_PERIOD_PARAMETER_MAXIMUM: f64 = 20.0;

/// Largest share of the cross-section covered by a ring in the tests.
/// NASA SP-106, p. 124.
pub const TESTED_RING_AREA_FRACTION: f64 = 0.25;

/// A damping ratio and how well it is supported.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DampingEstimate<T: RealField>
{
  /// Fraction of critical damping.
  pub damping_ratio: T,
  /// False if the value is an extrapolation, or theory without a test.
  pub within_tested_range: bool,
}

/// The fourth root as two square roots, which every target rounds correctly.
pub(super) fn fourth_root<T: RealField>(x: T) -> T
{
  x.square_root().square_root()
}

/// `beta = nu^(1/2) R^(-3/4) a^(-1/4)`, dimensionless, eq. (51): the
/// thickness of the viscous layer over the radius, up to a factor.
/// Kinematic viscosity in m^2/s, radius in m, acceleration in m/s^2.
pub fn viscous_group<T: RealField>(
  kinematic_viscosity: T,
  radius: T,
  axial_acceleration: T,
) -> T
{
  kinematic_viscosity.square_root()
    / (radius.square_root() * fourth_root(radius) * fourth_root(axial_acceleration))
}

/// Damping ratio over the viscous group for the first mode, measured by
/// Mikishev and Dorozhkin; eq. (53), NASA SP-106 Eq. (4.8a) (p. 109).
///
/// Below a depth of about a quarter radius this falls under
/// [`laminar_damping_factor`], which it cannot do, so it is on the low side
/// there.
pub fn measured_fundamental_damping_factor<T: RealField>(depth_over_radius: T) -> T
{
  let one = T::one();
  let argument = T::from_f64(1.84) * depth_over_radius;
  let logarithmic_decrement = T::from_f64(4.98)
    * (one
      + T::from_f64(0.318) / argument.hyperbolic_sine()
        * (one + (one - depth_over_radius) / argument.hyperbolic_cosine()));
  logarithmic_decrement / (T::from_f64(2.0) * T::pi())
}

/// Damping ratio over the viscous group from the dissipation in a laminar
/// boundary layer under the potential flow, eq. (52), for any root of J1'.
/// For the first mode in deep liquid this is 0.5575; tests give 0.793.
pub fn laminar_damping_factor<T: RealField>(root: T, depth_over_radius: T) -> T
{
  let (one, two) = (T::one(), T::from_f64(2.0));
  let root_squared = root * root;
  let argument = root * depth_over_radius;
  let frequency = (root * argument.hyperbolic_tangent()).square_root();
  let wall = (root_squared + one) / (two * (root_squared - one));
  let depth_term = root * (one - depth_over_radius) / (two * argument).hyperbolic_sine();
  (wall + depth_term) / (two * frequency).square_root()
}

/// A flat rigid ring on the barrel wall, normal to the axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RingBaffle<T: RealField>
{
  /// Height above the lowest point of the tank, m.
  pub station: T,
  /// Radial width, m.
  pub width: T,
}

impl<T: RealField> RingBaffle<T>
{
  /// A ring on the barrel of `tank`, station and width in metres.
  pub fn new(
    tank: &TankGeometry<T>,
    station: T,
    width: T,
  ) -> Result<Self, PropellantSloshError>
  {
    if !(width > T::zero()) || !(width < tank.radius)
    {
      return Err(PropellantSloshError::BaffleWidthOutOfRange);
    }
    if !(station >= tank.barrel_base_station()) || !(station <= tank.barrel_top_station())
    {
      return Err(PropellantSloshError::BaffleOutsideBarrel);
    }
    Ok(Self { station, width })
  }
}

/// Amplitude of the vertical flow at the wall, `submergence` below the
/// surface, over the wave height, for the first mode. Eq. (54), in the form
/// that neither overflows nor cancels.
pub fn vertical_flow_decay<T: RealField>(radius: T, depth: T, submergence: T) -> T
{
  let one = T::one();
  let wave_number = T::from_f64(LATERAL_MODE_ROOTS[0]) / radius;
  let ring = (wave_number * (depth - submergence)).hyperbolic_tangent();
  let surface = (wave_number * depth).hyperbolic_tangent();
  (-wave_number * submergence).exponential() * ring * (one + surface)
    / (surface * (one + ring))
}

/// Damping of the first mode by one ring in an upright cylinder, eq. (56):
/// Miles' theory in liquid of finite depth. It reduces to NASA SP-106
/// Eq. (4.16) in deep liquid. All lengths in metres.
///
/// The damping grows with the square root of `wave_height`, the amplitude at
/// the wall. Its sign does not matter: the wave is as high on one side of the
/// tank as it is low on the other. A ring closer to the surface or to the
/// bottom than its own width or the wave height gets no credit: the damping
/// ratio is zero there, and also for a wave height that is not a number.
/// Measurements scatter by 30 % about the formula, and newer tests with rigid
/// rings lie below it (note, D6).
pub fn ring_damping<T: RealField>(
  radius: T,
  depth: T,
  submergence: T,
  width: T,
  wave_height: T,
) -> DampingEstimate<T>
{
  let (zero, one, two) = (T::zero(), T::one(), T::from_f64(2.0));
  let amplitude = wave_height.absolute_value();
  let height_above_bottom = depth - submergence;
  if !(submergence >= width) || !(height_above_bottom >= width)
    || !(submergence >= amplitude) || !(height_above_bottom >= amplitude)
  {
    return DampingEstimate { damping_ratio: zero, within_tested_range: false };
  }
  let root = T::from_f64(LATERAL_MODE_ROOTS[0]);
  let root_squared = root * root;
  let relative_width = width / radius;
  let area_fraction = relative_width * (two - relative_width);
  let relative_wave_height = amplitude / radius;
  let decay = vertical_flow_decay(radius, depth, submergence);
  let period_parameter = two * T::pi() * relative_wave_height * decay / area_fraction;

  // Mean of |cos^3| over a period; once for time, once for the circumference.
  let mean_cube = T::from_f64(4.0) / (T::from_f64(3.0) * T::pi());
  let mode_factor = two * root_squared * root / (root_squared - one)
    * (root * depth / radius).hyperbolic_tangent();
  let damping_ratio = T::from_f64(15.0) * mean_cube * mean_cube
    / (T::from_f64(8.0) * T::pi()).square_root()
    * mode_factor
    * (area_fraction * area_fraction.square_root())
    * relative_wave_height.square_root()
    * (decay * decay * decay.square_root());
  let within_tested_range = period_parameter
    >= T::from_f64(TESTED_PERIOD_PARAMETER_MINIMUM)
    && period_parameter <= T::from_f64(TESTED_PERIOD_PARAMETER_MAXIMUM)
    && area_fraction <= T::from_f64(TESTED_RING_AREA_FRACTION);
  DampingEstimate { damping_ratio, within_tested_range }
}
