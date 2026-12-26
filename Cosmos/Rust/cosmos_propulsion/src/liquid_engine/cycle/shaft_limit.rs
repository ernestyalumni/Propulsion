//! The limit of a turbine that has to lift its own gas: closed form for one
//! shaft and constant properties.
//!
//! In a closed cycle a higher turbine inlet pressure asks for more pump power,
//! in proportion, while the work of the gas grows ever more slowly. With the
//! pressure ratio `pi`, `kappa = (gamma - 1)/gamma`, the loading `A` and the
//! relief `b` by the tank pressure the balance is
//!
//! ```text
//! A pi - b = 1 - pi^(-kappa).
//! ```
//!
//! It has two roots up to a largest `A` and none above. Derivation:
//! `documents/derivations/EngineCycles.md` section 7. C++ twin:
//! `Cycle/ShaftLimit.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::root_finding::bracketed::brent_root;

use super::{fraction, positive, CycleError};

const MAXIMUM_ITERATIONS: usize = 200;

/// The two numbers a closed shaft depends on beside its loading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosedShaft<T>
{
  exponent: T,
  relief: T,
}

impl<T: RealField> ClosedShaft<T>
{
  /// `exponent` is `(gamma - 1)/gamma`, in (0, 1). `relief` is the part of the
  /// pump power that the pressure at the pump inlet saves, over the largest
  /// power of the gas, `m_t c_p T eta_t`. It is negative if the shaft also
  /// drives a pump whose power does not rise with the turbine inlet pressure,
  /// and must be above -1: the gas has no more power than that.
  pub fn new(exponent: T, relief: T) -> Result<Self, CycleError<T>>
  {
    fraction("isentropic temperature exponent", exponent)?;
    if !(relief > -T::one()) || !relief.is_finite()
    {
      return Err(CycleError::InvalidInput {
        name: "relief by the inlet pressure", value: relief });
    }
    Ok(Self { exponent, relief })
  }

  /// Turbine power less pump power over the largest power of the gas.
  pub fn surplus(&self, loading: T, pressure_ratio: T) -> T
  {
    T::one() - pressure_ratio.power(-self.exponent)
      - loading * pressure_ratio + self.relief
  }

  /// The turbine pressure ratio at the largest loading:
  /// `((1 + kappa)/(1 + b))^(1/kappa)`, at least 1.
  pub fn pressure_ratio_at_limit(&self) -> T
  {
    let one = T::one();
    ((one + self.exponent) / (one + self.relief))
      .power(one / self.exponent).maximum(one)
  }

  /// The largest loading that a turbine can carry. At a pressure ratio of 1
  /// the gas does no work, so for `b >= kappa` the limit is `b` itself.
  pub fn largest_loading(&self) -> T
  {
    let one = T::one();
    if self.relief >= self.exponent
    {
      return self.relief;
    }
    let power = (one + self.exponent) / self.exponent;
    self.exponent * ((one + self.relief) / (one + self.exponent)).power(power)
  }

  /// The smaller of the two pressure ratios that balance the shaft, or `None`
  /// above the largest loading.
  pub fn pressure_ratio(&self, loading: T) -> Result<Option<T>, CycleError<T>>
  {
    let one = T::one();
    positive("shaft loading", loading)?;
    if loading > self.largest_loading()
    {
      return Ok(None);
    }
    if loading <= self.relief
    {
      return Ok(Some(one));
    }
    // The surplus is largest where its slope vanishes, and concave in the
    // logarithm, so the smaller root lies between 1 and that point.
    let summit =
      (self.exponent / loading).power(one / (one + self.exponent));
    let root = brent_root(
      |x: T| self.surplus(loading, x.exponential()),
      T::zero(), summit.natural_logarithm(),
      T::machine_epsilon(), MAXIMUM_ITERATIONS);
    // at the limit itself round-off may leave no change of sign
    Ok(Some(root.map_or(summit, |x| x.exponential())))
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn shafts() -> Vec<ClosedShaft<f64>>
  {
    let mut all = Vec::new();
    for exponent in [0.02, 0.1, 0.2, 0.3]
    {
      for relief in [-0.02, 0.0, 1.0e-3, 0.015]
      {
        all.push(ClosedShaft::new(exponent, relief).unwrap());
      }
    }
    all
  }

  #[test]
  fn the_limit_is_where_the_two_curves_touch()
  {
    for shaft in shafts()
    {
      let (loading, ratio) =
        (shaft.largest_loading(), shaft.pressure_ratio_at_limit());
      assert!(shaft.surplus(loading, ratio).abs() < 1.0e-14);
      let step = 1.0e-5;
      let slope = (shaft.surplus(loading, ratio + step)
        - shaft.surplus(loading, ratio - step)) / (2.0 * step);
      assert!(slope.abs() < 1.0e-10, "{slope}");
    }
  }

  #[test]
  fn a_scan_finds_no_larger_loading()
  {
    for shaft in shafts()
    {
      let mut largest = 0.0_f64;
      for i in 0..200_000
      {
        let ratio = 1.0 + 9.0e-5 * i as f64;
        let loading =
          (1.0 - ratio.powf(-shaft.exponent) + shaft.relief) / ratio;
        largest = largest.max(loading);
      }
      let limit = shaft.largest_loading();
      assert!(largest <= limit * (1.0 + 1.0e-14));
      assert!(largest > limit * (1.0 - 1.0e-8));
    }
  }

  #[test]
  fn for_a_gas_of_large_heat_capacity_the_limit_is_kappa_over_e()
  {
    // Isothermal gas: ln(pi)/pi is largest at e.
    let shaft = ClosedShaft::new(1.0e-6, 0.0).unwrap();
    let e = 1.0_f64.exp();
    assert!((shaft.pressure_ratio_at_limit() / e - 1.0).abs() < 1.0e-6);
    assert!((shaft.largest_loading() * e / 1.0e-6 - 1.0).abs() < 1.0e-5);
  }

  #[test]
  fn the_root_balances_the_shaft_and_is_the_smaller_one()
  {
    for shaft in shafts()
    {
      let limit = shaft.largest_loading();
      for share in [0.3, 0.7, 0.99, 1.0 - 1.0e-9, 1.0]
      {
        let loading = shaft.relief.max(1.0e-6)
          + share * (limit - shaft.relief.max(1.0e-6));
        let ratio = shaft.pressure_ratio(loading).unwrap().unwrap();
        assert!(shaft.surplus(loading, ratio).abs() < 1.0e-13);
        assert!(ratio <= shaft.pressure_ratio_at_limit() * (1.0 + 1.0e-7));
      }
      assert_eq!(shaft.pressure_ratio(1.001 * limit).unwrap(), None);
    }
  }

  #[test]
  fn humble_puts_real_engines_between_the_small_root_and_the_limit()
  {
    // Humble p. 213: 1.5 to 2.0 at the power limit, 2.5 at times. With the
    // kappa of oxygen-rich gas at 760 K, R/c_p = 0.24, the limit is 2.45.
    let shaft = ClosedShaft::new(0.24_f64, 0.0).unwrap();
    assert!((shaft.pressure_ratio_at_limit() - 2.45).abs() < 0.01);
  }

  #[test]
  fn shafts_outside_the_domain_are_refused()
  {
    assert!(ClosedShaft::new(0.0, 0.0).is_err());
    assert!(ClosedShaft::new(f64::NAN, 0.0).is_err());
    assert!(ClosedShaft::new(0.2, -1.0).is_err());
    let shaft = ClosedShaft::new(0.2, 0.0).unwrap();
    assert!(shaft.pressure_ratio(0.0).is_err());
    assert!(shaft.pressure_ratio(f64::INFINITY).is_err());
    // enough inlet pressure needs no turbine
    let relieved = ClosedShaft::new(0.2, 0.3).unwrap();
    assert_eq!(relieved.pressure_ratio(0.25).unwrap(), Some(1.0));
    assert_eq!(relieved.largest_loading(), 0.3);
  }
}
