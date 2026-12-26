//! Closed forms for entry: limits as densities, heating, equilibrium glide.
//!
//! Section 4 of `documents/derivations/EntryAndLandingGuidance.md`. The glide
//! formulas are for a sphere at rest, a small flight-path angle and constant
//! lift and drag coefficients.

use super::{positive, DescentError};
use cosmos_atmosphere::planet::EARTH_STANDARD_GRAVITY;
use cosmos_numerical::field::RealField;

/// `K` of `q sqrt(R / p) = K (h_s - h_w)` for air, in
/// kg / (s m^(3/2) atm^(1/2)). Sutton and Graves, NASA TR R-376, Table II.
pub const AIR_HEAT_TRANSFER_COEFFICIENT: f64 = 0.1113;
/// The same for carbon dioxide, Table II. The nitrogen and argon of the Mars
/// atmosphere change it by 0.2 percent.
pub const CARBON_DIOXIDE_HEAT_TRANSFER_COEFFICIENT: f64 = 0.1210;
/// Pa per atm, as TR R-376 uses it (list of symbols).
pub const STANDARD_ATMOSPHERE: f64 = 101_325.0;

/// `k = K / (2 sqrt(atm))` in kg^(1/2) / m, for `q = k sqrt(rho / R) V^3`:
/// equation (4.4), with `p_s = rho V^2`, `h_s = V^2 / 2` and a cold wall.
/// `heat_transfer_coefficient` is `K` in the unit of TR R-376.
pub fn heat_flux_coefficient<T: RealField>(heat_transfer_coefficient: T) -> T
{
  heat_transfer_coefficient
    / (T::from_f64(2.0) * T::from_f64(STANDARD_ATMOSPHERE).square_root())
}

/// W/m^2, convective, at the stagnation point of a blunt nose with a cold
/// wall: equation (4.4). `coefficient` from [`heat_flux_coefficient`] in
/// kg^(1/2)/m, `nose_radius` in m, `density` in kg/m^3, `speed` in m/s.
pub fn stagnation_point_heat_flux<T: RealField>(
  coefficient: T,
  nose_radius: T,
  density: T,
  speed: T) -> T
{
  coefficient * (density / nose_radius).square_root() * speed * speed * speed
}

/// What the vehicle can bear on the way in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryLimits<T: RealField>
{
  /// Pa
  pub dynamic_pressure: T,
  /// Aerodynamic force over the mass times 9.80665 m/s^2, on every planet:
  /// structures and passengers do not count in local gravity.
  pub load_factor: T,
  /// W/m^2, by [`stagnation_point_heat_flux`].
  pub heat_flux: T,
  /// m
  pub nose_radius: T,
  /// kg^(1/2)/m, from [`heat_flux_coefficient`].
  pub heat_flux_coefficient: T,
}

impl<T: RealField> EntryLimits<T>
{
  /// All above zero, in the units of the fields.
  pub fn new(
    dynamic_pressure: T,
    load_factor: T,
    heat_flux: T,
    nose_radius: T,
    heat_flux_coefficient: T) -> Result<Self, DescentError<T>>
  {
    Ok(Self {
      dynamic_pressure: positive(dynamic_pressure, "dynamic_pressure")?,
      load_factor: positive(load_factor, "load_factor")?,
      heat_flux: positive(heat_flux, "heat_flux")?,
      nose_radius: positive(nose_radius, "nose_radius")?,
      heat_flux_coefficient:
        positive(heat_flux_coefficient, "heat_flux_coefficient")?,
    })
  }

  /// kg/m^3, the greatest density at which none of the limits is passed:
  /// equations (4.1) to (4.3). `speed` in m/s and above zero, `lift` and `drag`
  /// per dynamic pressure and mass in m^2/kg.
  pub fn greatest_density(&self, speed: T, lift: T, drag: T) -> T
  {
    let two = T::from_f64(2.0);
    let square = speed * speed;
    let by_pressure = two * self.dynamic_pressure / square;
    let by_load = two * self.load_factor * T::from_f64(EARTH_STANDARD_GRAVITY)
      / (square * (lift * lift + drag * drag).square_root());
    let root =
      self.heat_flux / (self.heat_flux_coefficient * square * speed);
    let by_heat = self.nose_radius * root * root;
    by_pressure.minimum(by_load).minimum(by_heat)
  }
}

/// `cos(bank)` with which a vehicle glides in equilibrium at a density in
/// kg/m^3: equation (4.6). Flying deeper than that density takes a smaller
/// cosine, so this is the least cosine that keeps the density as a limit. It is
/// negative above circular speed, and above one when no bank angle will do.
/// `speed` in m/s, `radius` from the centre of the planet in m, `gravity` in
/// m/s^2, `lift` per dynamic pressure and mass in m^2/kg.
pub fn glide_lift_fraction<T: RealField>(
  density: T,
  speed: T,
  radius: T,
  gravity: T,
  lift: T) -> T
{
  let square = speed * speed;
  (gravity - square / radius) * T::from_f64(2.0) / (density * square * lift)
}

/// kg/m^3, where a vehicle glides in equilibrium: equation (4.5).
/// `vertical_lift` is `lift cos(bank)` in m^2/kg.
pub fn equilibrium_glide_density<T: RealField>(
  speed: T,
  radius: T,
  gravity: T,
  vertical_lift: T) -> T
{
  glide_lift_fraction(T::one(), speed, radius, gravity, vertical_lift)
}

/// A glide in equilibrium between two speeds below circular speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EquilibriumGlide<T: RealField>
{
  /// m, of the orbit at whose height the vehicle glides.
  pub radius: T,
  /// m/s^2, at that radius.
  pub gravity: T,
  /// `lift cos(bank)` per dynamic pressure and mass, m^2/kg.
  pub vertical_lift: T,
  /// Per dynamic pressure and mass, m^2/kg.
  pub drag: T,
}

impl<T: RealField> EquilibriumGlide<T>
{
  /// m/s, of a circular orbit at the radius of the glide.
  pub fn circular_speed(&self) -> T
  {
    (self.gravity * self.radius).square_root()
  }

  /// m, along the ground at the radius of the glide, from one speed in m/s
  /// down to another: equation (4.7).
  pub fn range(&self, from_speed: T, to_speed: T) -> T
  {
    let one = T::one();
    let circular = self.circular_speed();
    let (start, end) = (from_speed / circular, to_speed / circular);
    self.vertical_lift / self.drag * self.radius / T::from_f64(2.0)
      * ((one - end * end) / (one - start * start)).natural_logarithm()
  }

  /// s, between the same speeds: equation (4.8).
  pub fn duration(&self, from_speed: T, to_speed: T) -> T
  {
    let one = T::one();
    let circular = self.circular_speed();
    let inverse_tangent = |y: T|
      ((one + y) / (one - y)).natural_logarithm() / T::from_f64(2.0);
    self.vertical_lift / self.drag
      * (self.radius / self.gravity).square_root()
      * (inverse_tangent(from_speed / circular)
        - inverse_tangent(to_speed / circular))
  }

  /// J/m^2 at the stagnation point between the same speeds: equation (4.9).
  /// `coefficient` in kg^(1/2)/m, `nose_radius` in m.
  pub fn heat_load(
    &self,
    from_speed: T,
    to_speed: T,
    coefficient: T,
    nose_radius: T) -> T
  {
    let (one, two) = (T::one(), T::from_f64(2.0));
    let circular = self.circular_speed();
    let integral = |y: T|
      (y.arcsine() - y * (one - y * y).square_root()) / two;
    coefficient * self.vertical_lift / self.drag
      * (two / (self.vertical_lift * nose_radius * self.gravity)).square_root()
      * circular * circular * circular
      * (integral(from_speed / circular) - integral(to_speed / circular))
  }

  /// rad, negative: the slope of the glide in air whose density falls by `e`
  /// in every `scale_height`, m: equation (4.10). The closed forms hold while
  /// it is small.
  pub fn flight_path_angle(&self, speed: T, scale_height: T) -> T
  {
    -T::from_f64(2.0) * scale_height * self.gravity * self.drag
      / (self.vertical_lift * speed * speed)
  }
}

/// m/s, of a body without lift that enters at `entry_speed` in m/s and
/// `entry_angle` in rad below the horizontal, where the density is `density`
/// in kg/m^3: equation (4.11). `drag` per dynamic pressure and mass in m^2/kg,
/// `scale_height` in m. Gravity is neglected.
pub fn ballistic_entry_speed<T: RealField>(
  entry_speed: T,
  entry_angle: T,
  density: T,
  scale_height: T,
  drag: T) -> T
{
  entry_speed
    * (-density * scale_height * drag
      / (T::from_f64(2.0) * entry_angle.sine())).exponential()
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::guidance::GuidanceError;

  const GLIDE: EquilibriumGlide<f64> = EquilibriumGlide {
    radius: 6.43e6, gravity: 9.6, vertical_lift: 1.2e-3, drag: 3.6e-3 };

  fn limits() -> EntryLimits<f64>
  {
    EntryLimits::new(
      1.0e4, 2.5, 4.0e5, 4.5,
      heat_flux_coefficient(AIR_HEAT_TRANSFER_COEFFICIENT)).unwrap()
  }

  #[test]
  fn a_ballistic_entry_has_met_the_air_along_its_path()
  {
    // What slows it down is the mass of air per area along the path, rho H over
    // the sine of the angle: twice as much at 30 degrees as straight down.
    let (speed, density, scale_height, drag) = (6000.0, 0.05, 7000.0, 4.0e-3);
    let loss = |angle: f64| (speed / ballistic_entry_speed(
      speed, angle, density, scale_height, drag)).ln();
    let straight = loss(core::f64::consts::FRAC_PI_2);
    assert!((straight - 0.5 * density * scale_height * drag).abs() < 1e-12);
    assert!((loss(core::f64::consts::FRAC_PI_6) / straight - 2.0).abs() < 1e-9);
  }

  #[test]
  fn the_heat_flux_coefficient_is_that_of_the_report_in_si()
  {
    // Evaluate TR R-376 in its own units: pressure in atm, enthalpy in J/kg.
    let (density, speed, radius) = (1.0e-4_f64, 7000.0, 2.0);
    let pressure_in_atm = density * speed * speed / STANDARD_ATMOSPHERE;
    for constant in
      [AIR_HEAT_TRANSFER_COEFFICIENT, CARBON_DIOXIDE_HEAT_TRANSFER_COEFFICIENT]
    {
      let report =
        constant * (pressure_in_atm / radius).sqrt() * 0.5 * speed * speed;
      let flux = stagnation_point_heat_flux(
        heat_flux_coefficient(constant), radius, density, speed);
      assert!((flux / report - 1.0).abs() < 1.0e-14);
    }
    let air = heat_flux_coefficient(AIR_HEAT_TRANSFER_COEFFICIENT);
    assert!((air - 1.748e-4).abs() < 5.0e-8);
  }

  /// Summation relation (44) of TR R-376 for the composition of the NASA Mars
  /// fact sheet, converted to mass fractions.
  #[test]
  fn nitrogen_and_argon_hardly_change_the_coefficient_of_mars()
  {
    let gases = [
      (0.951, 44.01, 0.1210), (0.0259, 28.013, 0.1112),
      (0.0194, 39.948, 0.1495)];
    let mass: f64 = gases.iter().map(|(x, m, _)| x * m).sum();
    let sum: f64 = gases.iter().map(|(x, m, k)| x * m / mass / (k * k)).sum();
    let change =
      1.0 / sum.sqrt() / CARBON_DIOXIDE_HEAT_TRANSFER_COEFFICIENT - 1.0;
    assert!(change > 0.0 && change < 2.5e-3, "{change}");
  }

  #[test]
  fn each_limit_is_met_exactly_at_the_density_it_gives()
  {
    let all = limits();
    let (lift, drag) = (1.5e-3_f64, 3.8e-3);
    for speed in [1500.0, 3000.0, 6000.0, 7500.0]
    {
      let density = all.greatest_density(speed, lift, drag);
      let pressure = 0.5 * density * speed * speed;
      let ratios = [
        pressure / all.dynamic_pressure,
        pressure * lift.hypot(drag) / 9.80665 / all.load_factor,
        stagnation_point_heat_flux(
          all.heat_flux_coefficient, all.nose_radius, density, speed)
          / all.heat_flux,
      ];
      let greatest = ratios.iter().cloned().fold(0.0, f64::max);
      assert!((greatest - 1.0).abs() < 1.0e-13, "{speed} {ratios:?}");
    }
    // Heating rules at high speed, load at low speed.
    let without_heat = EntryLimits { heat_flux: 1.0e12, ..all };
    assert!(all.greatest_density(7500.0, lift, drag)
      < without_heat.greatest_density(7500.0, lift, drag));
    assert_eq!(all.greatest_density(1500.0, lift, drag),
      without_heat.greatest_density(1500.0, lift, drag));
  }

  #[test]
  fn the_glide_balances_weight_lift_and_centrifugal_relief()
  {
    let speed = 5000.0;
    let density = equilibrium_glide_density(
      speed, GLIDE.radius, GLIDE.gravity, GLIDE.vertical_lift);
    let lift = 0.5 * density * speed * speed * GLIDE.vertical_lift;
    let relief = speed * speed / GLIDE.radius;
    assert!((lift + relief - GLIDE.gravity).abs() < 1.0e-13);
    // The same vehicle at twice the density needs half the vertical lift.
    let fraction = glide_lift_fraction(
      2.0 * density, speed, GLIDE.radius, GLIDE.gravity, GLIDE.vertical_lift);
    assert!((fraction - 0.5).abs() < 1.0e-14);
    // Above circular speed the lift must hold the vehicle down.
    assert!(glide_lift_fraction(
      density, 1.1 * GLIDE.circular_speed(), GLIDE.radius, GLIDE.gravity,
      GLIDE.vertical_lift) < 0.0);
  }

  /// The integrals behind (4.7) to (4.9), by Simpson's rule in the speed.
  #[test]
  fn range_duration_and_heat_are_the_integrals_over_the_glide()
  {
    let (from, to, steps) = (7400.0, 900.0, 4000);
    let coefficient = heat_flux_coefficient(AIR_HEAT_TRANSFER_COEFFICIENT);
    let nose_radius = 4.5;
    let deceleration = |speed: f64|
      (GLIDE.gravity - speed * speed / GLIDE.radius)
        * GLIDE.drag / GLIDE.vertical_lift;
    let integral = |rate: &dyn Fn(f64) -> f64| {
      let width = (from - to) / steps as f64;
      (0..=steps).map(|i| {
        let speed = to + width * i as f64;
        let weight = match i
        {
          0 => 1.0,
          i if i == steps => 1.0,
          i if i % 2 == 1 => 4.0,
          _ => 2.0,
        };
        weight * rate(speed) / deceleration(speed)
      }).sum::<f64>() * width / 3.0
    };
    let range = integral(&|speed| speed);
    assert!((GLIDE.range(from, to) / range - 1.0).abs() < 1.0e-9);
    let duration = integral(&|_| 1.0);
    assert!((GLIDE.duration(from, to) / duration - 1.0).abs() < 1.0e-9);
    let heat = integral(&|speed| stagnation_point_heat_flux(
      coefficient, nose_radius,
      equilibrium_glide_density(
        speed, GLIDE.radius, GLIDE.gravity, GLIDE.vertical_lift),
      speed));
    let closed = GLIDE.heat_load(from, to, coefficient, nose_radius);
    assert!((closed / heat - 1.0).abs() < 1.0e-9);
  }

  /// (4.10) from the density of the glide at two speeds in exponential air.
  #[test]
  fn the_slope_of_the_glide_follows_from_its_density()
  {
    let (scale_height, step) = (7000.0, 0.01);
    for speed in [7000.0, 4000.0, 1500.0]
    {
      let density = |v: f64| equilibrium_glide_density(
        v, GLIDE.radius, GLIDE.gravity, GLIDE.vertical_lift);
      let height_change = -scale_height
        * (density(speed - step) / density(speed + step)).ln();
      let range = GLIDE.range(speed + step, speed - step);
      let slope = GLIDE.flight_path_angle(speed, scale_height);
      assert!((height_change / range / slope - 1.0).abs() < 1.0e-6);
      assert!(slope < 0.0);
    }
  }

  #[test]
  fn limits_that_are_not_positive_are_refused()
  {
    let coefficient = 1.7e-4;
    assert_eq!(
      EntryLimits::new(0.0, 1.0, 1.0, 1.0, coefficient),
      Err(DescentError::Guidance(
        GuidanceError::NotPositive("dynamic_pressure"))));
    assert_eq!(
      EntryLimits::new(1.0, 1.0, 1.0, f64::INFINITY, coefficient),
      Err(DescentError::Guidance(GuidanceError::NotPositive("nose_radius"))));
  }
}
