//! The tank, a barrel between two ellipsoidal domes: how high a volume of
//! liquid stands in it, how wide its surface is and how much wall is dry.
//!
//! Derivation: `documents/derivations/PropellantFeedSystem.md` section 2. C++
//! twin: `FeedSystem/TankShape.h`.

use cosmos_numerical::field::RealField;

use super::{finite, not_negative, positive, FeedSystemError};

/// An axisymmetric tank, upright. Lengths in m.
///
/// A dome is half an ellipsoid of revolution on the radius of the barrel. A
/// positive height bulges out of the tank, a negative one into it, which is
/// the far side of a common bulkhead, and zero is a flat plate. A *level* is a
/// height above the lowest point of the tank.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TankShape<T>
{
  radius: T,
  lower_dome_height: T,
  barrel_length: T,
  upper_dome_height: T,
}

/// Largest `|e| s^2` for which the wall area is taken from its series, note
/// (2.4). Chosen: the first term left out is then below 2e-15.
const AREA_SERIES_LIMIT: f64 = 1.0e-2;

/// Coefficients of that series: of `sqrt(1 + y)`, each integrated over s.
const AREA_SERIES: [f64; 6] = [
  1.0, 1.0 / 6.0, -1.0 / 40.0, 1.0 / 112.0, -5.0 / 1152.0, 7.0 / 2816.0];

/// Depth over height, from the apex, of an outward dome filled to a fraction
/// of its own volume, note (2.2).
fn dome_depth_fraction<T: RealField>(filled_fraction: T) -> T
{
  let two = T::from_f64(2.0);
  let three = T::from_f64(3.0);
  let angle = (filled_fraction / two).square_root().arcsine() / three;
  let sine = angle.sine();
  two * sine * sine + three.square_root() * (two * angle).sine()
}

/// Filled fraction of an outward dome at a depth over height, note (2.1).
fn dome_filled_fraction<T: RealField>(depth: T) -> T
{
  depth * depth * (T::from_f64(3.0) - depth) / T::from_f64(2.0)
}

/// The integral of `sqrt(1 + e u^2)` from 0 to `s`, note (2.4).
fn meridian_integral<T: RealField>(e: T, s: T) -> T
{
  let one = T::one();
  let half = T::from_f64(0.5);
  let square = e * s * s;
  if square.absolute_value() < T::from_f64(AREA_SERIES_LIMIT)
  {
    let sum = AREA_SERIES.iter().rev()
      .fold(T::zero(), |sum, &c| sum * square + T::from_f64(c));
    return s * sum;
  }
  let slope = (one + square).square_root();
  let root = e.absolute_value().square_root();
  let argument = root * s;
  let inverse = if e > T::zero()
  {
    (argument + slope).natural_logarithm()
  }
  else
  {
    argument.minimum(one).arcsine()
  };
  half * (s * slope + inverse / root)
}

impl<T: RealField> TankShape<T>
{
  /// Inner radius and length of the barrel and the signed dome heights, m.
  pub fn new(
    radius: T,
    lower_dome_height: T,
    barrel_length: T,
    upper_dome_height: T)
    -> Result<Self, FeedSystemError<T>>
  {
    positive("tank radius", radius)?;
    not_negative("barrel length", barrel_length)?;
    finite("lower dome height", lower_dome_height)?;
    finite("upper dome height", upper_dome_height)?;
    let zero = T::zero();
    let needed_length = (-lower_dome_height).maximum(zero)
      + (-upper_dome_height).maximum(zero);
    if !(barrel_length >= needed_length)
    {
      return Err(FeedSystemError::DomesDoNotFit {
        barrel_length, needed_length });
    }
    let tank =
      Self { radius, lower_dome_height, barrel_length, upper_dome_height };
    positive("tank capacity", tank.capacity())?;
    Ok(tank)
  }

  /// The tank with these domes that holds `capacity`, m^3: its barrel length
  /// follows. Humble Eqs. 5.72 and 5.78 are this with hemispheres.
  pub fn with_capacity(
    capacity: T,
    radius: T,
    lower_dome_height: T,
    upper_dome_height: T)
    -> Result<Self, FeedSystemError<T>>
  {
    positive("tank capacity", capacity)?;
    positive("tank radius", radius)?;
    let two_thirds = T::from_f64(2.0) / T::from_f64(3.0);
    let barrel_length = capacity / (T::pi() * radius * radius)
      - two_thirds * (lower_dome_height + upper_dome_height);
    Self::new(radius, lower_dome_height, barrel_length, upper_dome_height)
  }

  /// m
  pub fn radius(&self) -> T { self.radius }
  /// Signed, m.
  pub fn lower_dome_height(&self) -> T { self.lower_dome_height }
  /// m
  pub fn barrel_length(&self) -> T { self.barrel_length }
  /// Signed, m.
  pub fn upper_dome_height(&self) -> T { self.upper_dome_height }

  /// Cross-section of the barrel, m^2.
  pub fn cross_section(&self) -> T
  {
    T::pi() * self.radius * self.radius
  }

  /// Level of the lower rim of the barrel, m.
  pub fn barrel_base(&self) -> T
  {
    self.lower_dome_height.maximum(T::zero())
  }

  /// Level of the upper rim of the barrel, m.
  pub fn barrel_top(&self) -> T
  {
    self.barrel_base() + self.barrel_length
  }

  /// Level of the highest point of the tank, m.
  pub fn height(&self) -> T
  {
    self.barrel_top() + self.upper_dome_height.maximum(T::zero())
  }

  /// Volume of the tank, m^3.
  pub fn capacity(&self) -> T
  {
    let two_thirds = T::from_f64(2.0) / T::from_f64(3.0);
    self.cross_section()
      * (two_thirds * (self.lower_dome_height + self.upper_dome_height)
        + self.barrel_length)
  }

  /// Volume of the region of a dome, m^3: of an outward dome itself, of the
  /// ring beside an inward one.
  fn dome_region(&self, dome_height: T) -> T
  {
    let share = if dome_height >= T::zero() { 2.0 } else { 1.0 };
    self.cross_section() * dome_height.absolute_value() * T::from_f64(share)
      / T::from_f64(3.0)
  }

  /// Volume, m^3, between the end of the tank at a dome and a plane at a
  /// `distance` from that end, m, not beyond the region of the dome.
  fn volume_at_end(&self, dome_height: T, distance: T) -> T
  {
    let fraction = distance / dome_height.absolute_value();
    let filled = if dome_height >= T::zero()
    {
      dome_filled_fraction(fraction)
    }
    else
    {
      fraction * fraction * fraction
    };
    self.dome_region(dome_height) * filled
  }

  /// The inverse of `volume_at_end`.
  fn distance_from_end(&self, dome_height: T, volume: T) -> T
  {
    let filled = (volume / self.dome_region(dome_height)).minimum(T::one());
    let fraction = if dome_height >= T::zero()
    {
      dome_depth_fraction(filled)
    }
    else
    {
      filled.power(T::one() / T::from_f64(3.0))
    };
    dome_height.absolute_value() * fraction
  }

  /// Liquid volume, m^3, below a level, m. Below the tank it is zero and above
  /// it the capacity.
  pub fn volume_below(&self, level: T) -> T
  {
    let (lower, upper) = (self.lower_dome_height, self.upper_dome_height);
    if !(level > T::zero())
    {
      return T::zero();
    }
    if level >= self.height()
    {
      return self.capacity();
    }
    if level < lower.absolute_value()
    {
      return self.volume_at_end(lower, level);
    }
    let below_top = self.height() - level;
    if below_top < upper.absolute_value()
    {
      return self.capacity() - self.volume_at_end(upper, below_top);
    }
    self.dome_region(lower)
      + self.cross_section() * (level - lower.absolute_value())
  }

  /// The level, m, of a liquid volume, m^3, to round-off. Less than nothing
  /// counts as empty and more than the capacity as full.
  pub fn level_at_volume(&self, volume: T) -> T
  {
    let (lower, upper) = (self.lower_dome_height, self.upper_dome_height);
    if !(volume > T::zero())
    {
      return T::zero();
    }
    let gas = self.capacity() - volume;
    if !(gas > T::zero())
    {
      return self.height();
    }
    let lower_region = self.dome_region(lower);
    if volume < lower_region
    {
      return self.distance_from_end(lower, volume);
    }
    if gas < self.dome_region(upper)
    {
      return self.height() - self.distance_from_end(upper, gas);
    }
    lower.absolute_value() + (volume - lower_region) / self.cross_section()
  }

  /// The level, m, that leaves a gas volume, m^3, above the liquid. More
  /// accurate than `level_at_volume` when the tank is nearly full.
  pub fn level_under_gas(&self, gas_volume: T) -> T
  {
    let upside_down = Self {
      radius: self.radius,
      lower_dome_height: self.upper_dome_height,
      barrel_length: self.barrel_length,
      upper_dome_height: self.lower_dome_height,
    };
    self.height() - upside_down.level_at_volume(gas_volume)
  }

  /// Area of the free surface, m^2, at a level, m. Zero outside the tank.
  pub fn free_surface_area(&self, level: T) -> T
  {
    let below_top = self.height() - level;
    if !(level >= T::zero()) || !(below_top >= T::zero())
    {
      return T::zero();
    }
    let open_fraction = |dome_height: T, distance: T|
    {
      let size = dome_height.absolute_value();
      if distance >= size
      {
        return T::one();
      }
      let fraction = distance / size;
      if dome_height > T::zero()
      {
        fraction * (T::from_f64(2.0) - fraction)
      }
      else
      {
        fraction * fraction
      }
    };
    self.cross_section()
      * open_fraction(self.lower_dome_height, level)
        .minimum(open_fraction(self.upper_dome_height, below_top))
  }

  /// Area of a dome, m^2, between its rim and a plane at a `distance` from the
  /// rim, m, note (2.4). A flat plate has no height; its area is counted by
  /// the caller.
  fn dome_area_from_rim(&self, dome_height: T, distance: T) -> T
  {
    let size = dome_height.absolute_value();
    if !(size > T::zero())
    {
      return T::zero();
    }
    let ratio = self.radius / size;
    let share = (distance / size).minimum(T::one()).maximum(T::zero());
    T::from_f64(2.0) * T::pi() * self.radius * size
      * meridian_integral(ratio * ratio - T::one(), share)
  }

  /// Area of a whole dome, m^2.
  fn dome_area(&self, dome_height: T) -> T
  {
    if dome_height == T::zero()
    {
      return self.cross_section();
    }
    self.dome_area_from_rim(dome_height, dome_height.absolute_value())
  }

  /// Area of the whole wall, m^2: barrel and domes.
  pub fn wall_area(&self) -> T
  {
    T::from_f64(2.0) * T::pi() * self.radius * self.barrel_length
      + self.dome_area(self.lower_dome_height)
      + self.dome_area(self.upper_dome_height)
  }

  /// Wall area below a plane, m^2, in contact with liquid at that level, m.
  pub fn wetted_wall_area(&self, level: T) -> T
  {
    let zero = T::zero();
    let (lower, upper) = (self.lower_dome_height, self.upper_dome_height);
    if !(level > zero)
    {
      return zero;
    }
    if level >= self.height()
    {
      return self.wall_area();
    }
    let barrel = T::from_f64(2.0) * T::pi() * self.radius
      * (level - self.barrel_base()).maximum(zero)
        .minimum(self.barrel_length);
    let lower_dome = if lower > zero
    {
      self.dome_area(lower) - self.dome_area_from_rim(lower, lower - level)
    }
    else if lower < zero
    {
      self.dome_area_from_rim(lower, level)
    }
    else
    {
      self.cross_section()
    };
    let above_rim = level - self.barrel_top();
    let upper_dome = if upper > zero
    {
      self.dome_area_from_rim(upper, above_rim)
    }
    else if upper < zero && above_rim > upper
    {
      self.dome_area(upper) - self.dome_area_from_rim(upper, -above_rim)
    }
    else
    {
      zero
    };
    barrel + lower_dome + upper_dome
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use cosmos_numerical::quadrature::gauss_legendre::GaussLegendreRule;

  /// Outward and inward domes of several heights, flat plates, a sphere, and
  /// two inward domes that touch.
  fn shapes() -> Vec<TankShape<f64>>
  {
    [
      (4.5, 1.8, 9.0, 1.8),
      (4.5, -1.8, 9.0, 1.8),
      (4.5, 1.8, 9.0, -1.8),
      (4.5, -4.0, 9.0, -5.0),
      (2.0, 2.0, 0.0, 2.0),
      (1.0, 0.0, 3.0, 0.0),
      (1.0, 3.0, 0.5, 0.2),
      (1.0, 1.0005, 0.5, 0.9995),
      (3.0, -0.01, 0.5, 0.0),
    ]
      .iter()
      .map(|&(r, lower, length, upper)|
        TankShape::new(r, lower, length, upper).unwrap())
      .collect()
  }

  fn relative(value: f64, reference: f64) -> f64
  {
    (value - reference).abs() / reference.abs()
  }

  /// The levels where the section changes its formula.
  fn breaks(tank: &TankShape<f64>) -> Vec<f64>
  {
    let mut levels = vec![
      0.0, tank.lower_dome_height.abs(),
      tank.height() - tank.upper_dome_height.abs(), tank.height()];
    levels.dedup_by(|a, b| (*a - *b).abs() < 1.0e-14);
    levels
  }

  #[test]
  fn volume_is_the_integral_of_the_free_surface()
  {
    let rule = GaussLegendreRule::<f64>::new(8).unwrap();
    for tank in shapes()
    {
      let mut integral = 0.0;
      for pair in breaks(&tank).windows(2)
      {
        for part in 0..4
        {
          let at = |k: i32| pair[0] + (pair[1] - pair[0]) * k as f64 / 4.0;
          // a quadratic between breaks, which the rule integrates exactly
          integral += rule.integrate(
            |level| tank.free_surface_area(level), at(part), at(part + 1));
          let error = tank.volume_below(at(part + 1)) - integral;
          assert!(error.abs() < 3.0e-14 * tank.capacity(), "{tank:?}");
        }
      }
      assert!(relative(integral, tank.capacity()) < 1.0e-13);
    }
  }

  #[test]
  fn level_inverts_volume_in_every_region()
  {
    for tank in shapes()
    {
      for k in 1..400
      {
        let level = tank.height() * k as f64 / 400.0;
        let found = tank.level_at_volume(tank.volume_below(level));
        assert!(
          (found - level).abs() < 1.0e-13 * tank.height()
            || tank.free_surface_area(level) < 1.0e-2 * tank.cross_section()
              && (found - level).abs() < 1.0e-7 * tank.height(),
          "{tank:?} {level} {found}");
      }
    }
  }

  /// Next to the ends the relative error of the depth stays at round-off.
  #[test]
  fn an_almost_empty_or_full_tank_keeps_its_digits()
  {
    for (lower, exponent) in [(1.8, 0.5), (-1.8, 1.0 / 3.0), (0.0, 1.0)]
    {
      let tank = TankShape::new(4.5_f64, lower, 9.0, lower).unwrap();
      for volume in [1.0e-12, 1.0e-6, 1.0e-3]
      {
        let level = tank.level_at_volume(volume);
        assert!(relative(tank.volume_below(level), volume) < 1.0e-14);
        // under the top only the height itself can be resolved
        let gas_depth = tank.height() - tank.level_under_gas(volume);
        assert!((gas_depth - level).abs() < 2.0e-16 * tank.height() * 4.0);
        let larger = tank.level_at_volume(1.0e3 * volume);
        assert!(relative(larger / level, 1.0e3_f64.powf(exponent)) < 0.02);
      }
    }
  }

  /// A common bulkhead takes from one tank what it gives to the other.
  #[test]
  fn two_tanks_with_a_common_bulkhead_fill_their_envelope()
  {
    let aft = TankShape::new(4.5_f64, 2.0, 10.0, 1.7).unwrap();
    let forward = TankShape::new(4.5, -1.7, 12.0, 2.5).unwrap();
    let envelope = TankShape::new(4.5, 2.0, 22.0, 2.5).unwrap();
    assert!(relative(
      aft.capacity() + forward.capacity(), envelope.capacity()) < 1.0e-14);
    let bulkhead_down_aft = TankShape::new(4.5, 2.0, 10.0, -1.7).unwrap();
    let bulkhead_down_forward = TankShape::new(4.5, 1.7, 12.0, 2.5).unwrap();
    assert!(relative(
      bulkhead_down_aft.capacity() + bulkhead_down_forward.capacity(),
      envelope.capacity()) < 1.0e-14);
  }

  /// The area by integrating the meridian in the angle of the ellipse, a
  /// parametrization that the module does not use.
  #[test]
  fn wall_area_is_the_integral_along_the_meridian()
  {
    let rule = GaussLegendreRule::<f64>::new(24).unwrap();
    for tank in shapes()
    {
      let r = tank.radius();
      let dome = |height: f64, from_rim: f64|
      {
        if height == 0.0 { return core::f64::consts::PI * r * r; }
        let size = height.abs();
        let end = (from_rim / size).min(1.0).asin();
        // panels shrink toward the rim, where the meridian of a flat dome
        // turns within an angle of b/R
        let edge = |k: i32|
          if k == 0 { 0.0 } else { end * 2.0_f64.powi(k - 14) };
        (0..14).map(|k| rule.integrate(
          |t| 2.0 * core::f64::consts::PI * r * t.cos()
            * (r * r * t.sin().powi(2) + size * size * t.cos().powi(2)).sqrt(),
          edge(k), edge(k + 1))).sum::<f64>()
      };
      let whole = dome(tank.lower_dome_height(), 1.0e9)
        + dome(tank.upper_dome_height(), 1.0e9)
        + 2.0 * core::f64::consts::PI * r * tank.barrel_length();
      assert!(relative(tank.wall_area(), whole) < 1.0e-12, "{tank:?}");
      for k in 1..20
      {
        let level = tank.height() * k as f64 / 20.0;
        let (lower, upper) =
          (tank.lower_dome_height(), tank.upper_dome_height());
        let below = if lower > 0.0
        {
          dome(lower, 1.0e9) - dome(lower, (lower - level).max(0.0))
        }
        else
        {
          dome(lower, level)
        };
        let above = if upper > 0.0
        {
          dome(upper, (level - tank.barrel_top()).max(0.0))
        }
        else if upper < 0.0 && level > tank.barrel_top() + upper
        {
          dome(upper, 1.0e9) - dome(upper, tank.barrel_top() - level)
        }
        else
        {
          0.0
        };
        let barrel = 2.0 * core::f64::consts::PI * r
          * (level.min(tank.barrel_top()) - tank.barrel_base()).max(0.0);
        assert!(
          relative(tank.wetted_wall_area(level), below + above + barrel)
            < 1.0e-11,
          "{tank:?} at {level}");
      }
    }
  }

  #[test]
  fn sphere_and_hemispherical_tank_have_the_known_sizes()
  {
    let pi = core::f64::consts::PI;
    let sphere = TankShape::new(2.0_f64, 2.0, 0.0, 2.0).unwrap();
    // Humble Eqs. 5.74 and 5.75
    assert!(relative(sphere.capacity(), 4.0 / 3.0 * pi * 8.0) < 1.0e-14);
    assert!(relative(sphere.wall_area(), 4.0 * pi * 4.0) < 1.0e-14);
    // a cap of height h on a sphere has the area 2 pi R h
    assert!(relative(sphere.wetted_wall_area(0.7), 2.8 * pi) < 1.0e-13);
    let sized = TankShape::with_capacity(100.0_f64, 1.9, 1.9, 1.9).unwrap();
    assert!(relative(sized.capacity(), 100.0) < 1.0e-14);
    let needed = (100.0 - 4.0 / 3.0 * pi * 1.9_f64.powi(3)) / (pi * 3.61);
    assert!(relative(sized.barrel_length(), needed) < 1.0e-14);
  }

  #[test]
  fn series_and_closed_form_of_the_area_meet()
  {
    for e in [1.0e-2 / 0.81, -1.0e-2 / 0.81]
    {
      let s = 0.9_f64;
      let below = meridian_integral(e * (1.0 - 1.0e-12), s);
      let above = meridian_integral(e * (1.0 + 1.0e-12), s);
      assert!(relative(below, above) < 2.0e-14, "{below} {above}");
    }
  }

  #[test]
  fn impossible_tanks_are_refused()
  {
    let fit = |tank: Result<TankShape<f64>, FeedSystemError<f64>>|
      matches!(tank, Err(FeedSystemError::DomesDoNotFit { .. }));
    assert!(fit(TankShape::new(4.5, -2.0, 1.9, 2.0)));
    assert!(fit(TankShape::new(4.5, -2.0, 3.9, -2.0)));
    let invalid = |tank: Result<TankShape<f64>, FeedSystemError<f64>>|
      matches!(tank, Err(FeedSystemError::InvalidArgument { .. }));
    assert!(invalid(TankShape::new(0.0, 1.0, 1.0, 1.0)));
    assert!(invalid(TankShape::new(1.0, 0.0, 0.0, 0.0)));
    assert!(invalid(TankShape::new(1.0, f64::NAN, 1.0, 0.0)));
    assert!(invalid(TankShape::new(1.0, 0.0, f64::INFINITY, 0.0)));
    assert!(invalid(TankShape::new(1.0, 0.0, -1.0, 2.0)));
    assert!(TankShape::with_capacity(1.0, 1.0, 1.0, 1.0).is_err());
  }
}
