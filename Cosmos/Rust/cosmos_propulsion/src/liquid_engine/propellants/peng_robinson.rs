//! The Peng-Robinson equation of state with a volume translation.
//!
//! Three constants describe a fluid: critical temperature, critical pressure
//! and acentric factor. A fourth, the translation, moves the density without
//! touching the vapor pressure. Good for gases; section 13 of the note has the
//! errors.
//!
//! Derivation: `documents/derivations/CryogenicPropellantProperties.md`
//! section 4. C++ twin: `PengRobinson.h`.

use cosmos_numerical::field::RealField;

use crate::solid_rocket_motor::combustion_products::UNIVERSAL_GAS_CONSTANT_SI;

use super::residual_helmholtz::{
  saturation_limit, ResidualHelmholtz, ResidualProducts};
use super::{
  finite_constant, increasing_root, positive_constant, PropellantError};

/// Coefficients of `m = m_0 + m_1 w + m_2 w^2`, the steepness of the attraction
/// with temperature as a function of the acentric factor w.
pub const ACENTRIC_COEFFICIENTS: [f64; 3] = [0.37464, 1.54226, -0.26992];

/// A lower end for the logarithm of the vapor pressure is moved down by one
/// this many times at most. Chosen: 1e-300 of the upper end.
const MAXIMUM_PRESSURE_STEPS: usize = 700;

/// Newton steps on each root of the cubic. The root of a cold liquid is 1e-5,
/// and single precision starts with an error of a tenth of it; every step
/// squares the error.
const POLISHING_STEPS: usize = 5;

/// The cubic equation of a pure fluid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PengRobinson<T>
{
  critical_temperature: T,
  critical_pressure: T,
  acentric_factor: T,
  /// b, m^3/mol
  covolume: T,
  /// The attraction at the critical temperature, Pa m^6/mol^2
  critical_attraction: T,
  /// m
  attraction_slope: T,
  /// c, m^3/mol: added to the volume before the cubic is evaluated
  translation: T,
  /// Critical volume of the untranslated equation over the covolume
  critical_volume_ratio: T,
}

/// Attraction with its first and second derivatives by temperature.
struct Attraction<T>
{
  value: T,
  first: T,
  second: T,
}

impl<T: RealField> PengRobinson<T>
{
  /// Critical temperature in K, critical pressure in Pa, acentric factor, and
  /// the volume translation c in m^3/mol: the molar volume is that of the
  /// cubic minus c. Zero gives the classical equation.
  pub fn new(
    critical_temperature: T,
    critical_pressure: T,
    acentric_factor: T,
    translation: T)
    -> Result<Self, PropellantError<T>>
  {
    positive_constant("critical temperature", critical_temperature)?;
    positive_constant("critical pressure", critical_pressure)?;
    finite_constant("acentric factor", acentric_factor)?;
    finite_constant("volume translation", translation)?;
    let one = T::one();
    let two = T::from_f64(2.0);
    let four = T::from_f64(4.0);
    let root_eight = T::from_f64(8.0).square_root();
    let third = one / T::from_f64(3.0);
    // x: the root of x^3 - 3 x^2 - 3 x - 3 (note 4.2)
    let ratio = one + (four + root_eight).power(third)
      + (four - root_eight).power(third);
    let quadratic = ratio * ratio + two * ratio - one;
    let gap = ratio - one;
    let covolume_factor =
      one / gap - quadratic / (two * (ratio + one) * gap * gap);
    let attraction_factor = quadratic * quadratic
      / (two * (ratio + one) * gap * gap) * covolume_factor;
    let volume = T::from_f64(UNIVERSAL_GAS_CONSTANT_SI) * critical_temperature
      / critical_pressure;
    let covolume = covolume_factor * volume;
    // the critical volume and the liquid volumes must stay positive
    if !(covolume - translation > T::zero())
    {
      return Err(PropellantError::InvalidConstant {
        name: "volume translation", value: translation });
    }
    let [constant, linear, quadratic] =
      ACENTRIC_COEFFICIENTS.map(|value| T::from_f64(value));
    let attraction_slope = constant
      + acentric_factor * (linear + acentric_factor * quadratic);
    if !(attraction_slope > T::zero())
    {
      return Err(PropellantError::InvalidConstant {
        name: "acentric factor", value: acentric_factor });
    }
    Ok(Self {
      critical_temperature,
      critical_pressure,
      acentric_factor,
      covolume,
      critical_attraction:
        attraction_factor * volume * volume * critical_pressure,
      attraction_slope,
      translation,
      critical_volume_ratio: ratio,
    })
  }

  /// The equation whose translation makes the liquid density at one
  /// temperature (K) and pressure (Pa) equal to `molar_density` (mol/m^3).
  /// The boiling liquid at one atmosphere is the usual choice.
  pub fn matching_liquid_density(
    critical_temperature: T,
    critical_pressure: T,
    acentric_factor: T,
    temperature: T,
    pressure: T,
    molar_density: T)
    -> Result<Self, PropellantError<T>>
  {
    positive_constant("temperature", temperature)?;
    positive_constant("pressure", pressure)?;
    positive_constant("molar density", molar_density)?;
    let plain = Self::new(
      critical_temperature, critical_pressure, acentric_factor, T::zero())?;
    let roots = plain.compressibility_roots(temperature, pressure);
    let Some(&dense) = roots.first() else
    {
      return Err(PropellantError::InvalidConstant {
        name: "pressure", value: pressure });
    };
    let volume = dense * plain.gas_constant() * temperature / pressure;
    Self::new(
      critical_temperature, critical_pressure, acentric_factor,
      volume - T::one() / molar_density)
  }

  pub fn acentric_factor(&self) -> T
  {
    self.acentric_factor
  }

  /// The volume translation c, m^3/mol.
  pub fn translation(&self) -> T
  {
    self.translation
  }

  fn attraction(&self, temperature: T) -> Attraction<T>
  {
    let one = T::one();
    let slope = self.attraction_slope;
    let root = (temperature / self.critical_temperature).square_root();
    let bracket = one + slope * (one - root);
    let mean = (temperature * self.critical_temperature).square_root();
    Attraction {
      value: self.critical_attraction * bracket * bracket,
      first: -self.critical_attraction * slope * bracket / mean,
      second: self.critical_attraction * slope * (one + slope)
        / (T::from_f64(2.0) * temperature * mean),
    }
  }

  /// `V^2 + 2 b V - b^2` for the untranslated volume V.
  fn quadratic(&self, volume: T) -> T
  {
    let covolume = self.covolume;
    volume * volume + T::from_f64(2.0) * covolume * volume
      - covolume * covolume
  }

  /// Slope of the pressure with the untranslated volume V, Pa mol/m^3.
  fn pressure_volume_slope(&self, temperature: T, volume: T) -> T
  {
    let gap = volume - self.covolume;
    let quadratic = self.quadratic(volume);
    T::from_f64(2.0) * self.attraction(temperature).value
      * (volume + self.covolume) / (quadratic * quadratic)
      - self.gas_constant() * temperature / (gap * gap)
  }

  /// All compressibility factors p v/(R T) at a temperature in K and a
  /// pressure in Pa, ascending: one, or three below the critical temperature.
  /// Of three the first is the liquid, the last the vapor, and the one between
  /// them is unstable (note 4.4). None if the pressure is so high that rounding
  /// hides the volume beyond b.
  pub fn compressibility_roots(&self, temperature: T, pressure: T) -> Vec<T>
  {
    let one = T::one();
    let two = T::from_f64(2.0);
    let three = T::from_f64(3.0);
    let thermal = self.gas_constant() * temperature;
    let attraction =
      self.attraction(temperature).value * pressure / (thermal * thermal);
    let covolume = self.covolume * pressure / thermal;
    // z^3 + square z^2 + linear z + constant
    let square = covolume - one;
    let linear = attraction - covolume * (three * covolume + two);
    let constant = -covolume * (attraction - covolume * (one + covolume));
    let shift = -square / three;
    // y^3 + slope y + offset, with z = y + shift
    let slope = linear - square * square / three;
    let offset = shift * (shift * (shift + square) + linear) + constant;
    let discriminant = offset * offset / T::from_f64(4.0)
      + slope * slope * slope / T::from_f64(27.0);
    let mut roots = Vec::with_capacity(3);
    if discriminant > T::zero() || !(slope < T::zero())
    {
      // the larger of the two cube roots first, so that nothing cancels
      let half = offset.absolute_value() / two
        + discriminant.maximum(T::zero()).square_root();
      let first = half.power(one / three);
      let magnitude = if first > T::zero()
      {
        first - slope / (three * first)
      }
      else
      {
        T::zero()
      };
      roots.push(if offset > T::zero() { -magnitude } else { magnitude });
    }
    else
    {
      let radius = (-slope / three).square_root();
      let cosine = (-offset / (two * radius * radius * radius))
        .maximum(-one).minimum(one);
      let angle = cosine.arccosine() / three;
      let turn = two * T::pi() / three;
      // ascending, since the angle lies in [0, pi/3]
      for rotation in [turn, -turn, T::zero()]
      {
        roots.push(two * radius * (angle + rotation).cosine());
      }
    }
    let translation = self.translation * pressure / thermal;
    roots.into_iter()
      .map(|root|
      {
        let mut root = root + shift;
        for _ in 0..POLISHING_STEPS
        {
          let value = constant + root * (linear + root * (square + root));
          let derivative = linear + root * (two * square + three * root);
          let improved = root - value / derivative;
          if derivative != T::zero() && improved.is_finite()
          {
            root = improved;
          }
        }
        root
      })
      .filter(|&root| root > covolume)
      .map(|root| root - translation)
      .collect()
  }

  /// Logarithm of fugacity over pressure at a temperature in K and a molar
  /// density in mol/m^3.
  pub fn fugacity_coefficient_logarithm(
    &self, temperature: T, molar_density: T) -> T
  {
    self.products(temperature, molar_density).fugacity_coefficient_logarithm()
  }

  /// The pressure in Pa at which liquid and vapor have the same fugacity, at a
  /// temperature in K up to `saturation_limit` times the critical one
  /// (note 4.5).
  pub fn vapor_pressure(&self, temperature: T)
    -> Result<T, PropellantError<T>>
  {
    if !(temperature > T::zero())
      || !(temperature <= saturation_limit::<T>() * self.critical_temperature)
    {
      return Err(PropellantError::InvalidArgument {
        name: "saturation temperature", value: temperature });
    }
    let one = T::one();
    let two = T::from_f64(2.0);
    let covolume = self.covolume;
    let thermal = self.gas_constant() * temperature;
    let critical_volume = self.critical_volume_ratio * covolume;
    // the two volumes where the pressure stops falling with volume
    let slope = |volume| self.pressure_volume_slope(temperature, volume);
    let dense = increasing_root(
      slope, covolume * (one + T::from_f64(1.0e-6)), critical_volume,
      T::zero())?;
    let dilute = increasing_root(
      |volume| -slope(volume), critical_volume,
      two * self.attraction(temperature).value / thermal
        + T::from_f64(10.0) * covolume,
      T::zero())?;
    let pressure = |volume| thermal / (volume - covolume)
      - self.attraction(temperature).value / self.quadratic(volume);
    let highest = pressure(dilute);
    // positive while the vapor is the more stable phase
    let preference = |logarithm: T|
    {
      let pressure = logarithm.exponential();
      let roots = self.compressibility_roots(temperature, pressure);
      let ideal_volume = thermal / pressure;
      if roots.len() < 3
      {
        // rounding at a spinodal: the phase that is left decides
        let volume = roots.first().map_or(
          covolume, |&root| root * ideal_volume + self.translation);
        return if volume > critical_volume { one } else { -one };
      }
      // with the root itself, which keeps the digits of a small Z
      let coefficient = |root: T| self.products(
        temperature, one / (root * ideal_volume)).value
        + root - root.natural_logarithm();
      coefficient(roots[0]) - coefficient(roots[2])
    };
    let margin = T::from_f64(8.0) * T::machine_epsilon();
    let upper = (highest * (one - margin)).natural_logarithm();
    let mut lower = (highest.natural_logarithm() - one)
      .maximum((pressure(dense) * (one + margin)).maximum(T::zero())
        .natural_logarithm());
    let mut steps = 0;
    while !(preference(lower) >= T::zero())
    {
      if steps == MAXIMUM_PRESSURE_STEPS
      {
        return Err(PropellantError::DidNotConverge);
      }
      lower = lower - one;
      steps += 1;
    }
    let logarithm = increasing_root(
      |logarithm| -preference(logarithm), lower, upper, T::zero())?;
    Ok(logarithm.exponential())
  }
}

impl<T: RealField> ResidualHelmholtz<T> for PengRobinson<T>
{
  fn gas_constant(&self) -> T
  {
    T::from_f64(UNIVERSAL_GAS_CONSTANT_SI)
  }

  fn critical_temperature(&self) -> T
  {
    self.critical_temperature
  }

  fn critical_pressure(&self) -> T
  {
    self.critical_pressure
  }

  fn products(&self, temperature: T, molar_density: T) -> ResidualProducts<T>
  {
    let one = T::one();
    let two = T::from_f64(2.0);
    let root_two = two.square_root();
    let covolume = self.covolume;
    let thermal = self.gas_constant() * temperature;
    // Everything is multiplied by the density, so that the ideal gas is a
    // state like any other: the untranslated volume, b, and V^2 + 2 b V - b^2.
    let shifted = one + self.translation * molar_density;
    let filled = covolume * molar_density;
    let quadratic = shifted * shifted + two * filled * shifted
      - filled * filled;
    let attraction = self.attraction(temperature);
    // k = 1 - T A'/A
    let decline = one - temperature * attraction.first / attraction.value;
    let free = one / (shifted - filled);
    let cohesion = attraction.value * molar_density / (thermal * quadratic);
    let logarithm = ((shifted + (one + root_two) * filled)
      / (shifted + (one - root_two) * filled)).natural_logarithm();
    // Q times the logarithm
    let binding = attraction.value
      / (two * root_two * covolume * thermal) * logarithm;
    let density =
      (filled - self.translation * molar_density) * free - cohesion;
    ResidualProducts {
      value: free.natural_logarithm() - binding,
      density,
      density_density: free * free - one
        - two * cohesion * (shifted + filled) / quadratic
        - two * density,
      temperature: -decline * binding,
      temperature_temperature: -binding * temperature * temperature
        * attraction.second / attraction.value,
      density_temperature: -decline * cohesion,
    }
  }

  fn saturated_molar_densities(&self, temperature: T)
    -> Result<(T, T), PropellantError<T>>
  {
    let pressure = self.vapor_pressure(temperature)?;
    let roots = self.compressibility_roots(temperature, pressure);
    if roots.len() < 3
    {
      return Err(PropellantError::DidNotConverge);
    }
    let ideal = pressure / (self.gas_constant() * temperature);
    Ok((ideal / roots[0], ideal / roots[2]))
  }

  fn dense_side_molar_density(&self, _temperature: T) -> T
  {
    T::one()
      / (self.critical_volume_ratio * self.covolume - self.translation)
  }

  /// The molecules fill the covolume.
  fn highest_molar_density(&self) -> T
  {
    T::one() / (self.covolume - self.translation)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn oxygen(translation: f64) -> PengRobinson<f64>
  {
    PengRobinson::new(154.581, 5.043e6, 0.02218, translation).unwrap()
  }

  #[test]
  fn the_critical_constants_are_those_of_the_original_equation()
  {
    let fluid = oxygen(0.0);
    let volume = UNIVERSAL_GAS_CONSTANT_SI * 154.581 / 5.043e6;
    // Omega_b, Omega_a in the source code of Cantera
    assert!((fluid.covolume / volume - 0.077_796_073_903_888_5).abs()
      < 1.0e-15);
    assert!((fluid.critical_attraction / (volume * volume * 5.043e6)
      - 0.457_235_528_921_382_18).abs() < 1.0e-15);
    let ratio = fluid.critical_volume_ratio;
    let cubic = ((ratio - 3.0) * ratio - 3.0) * ratio - 3.0;
    assert!(cubic.abs() < 1.0e-13);
  }

  #[test]
  fn the_critical_point_is_an_inflection_at_the_critical_pressure()
  {
    for translation in [0.0, -3.0e-6]
    {
      let fluid = oxygen(translation);
      let density = fluid.dense_side_molar_density(154.581);
      let products = fluid.products(154.581, density);
      let pressure = fluid.pressure(154.581, density);
      assert!((pressure / 5.043e6 - 1.0).abs() < 1.0e-13);
      assert!(products.pressure_density_slope().abs() < 1.0e-13);
      // the slope has a minimum of zero there: its derivative vanishes too
      let slope = |factor: f64| fluid.products(154.581, density * factor)
        .pressure_density_slope();
      let step = 1.0e-3;
      let derivative = (slope(1.0 + step) - slope(1.0 - step)) / (2.0 * step);
      assert!(derivative.abs() < 1.0e-4);
      assert!(slope(1.0 + step) > 0.0 && slope(1.0 - step) > 0.0);
    }
  }

  #[test]
  fn the_attraction_weakens_by_the_acentric_factor()
  {
    // Section 4.2 by hand at w = 0.5 and T = T_c / 4, where the bracket is
    // 1 + m / 2: m = 0.37464 + 0.77113 - 0.06748 = 1.07829
    let fluid = PengRobinson::new(200.0, 4.0e6, 0.5, 0.0).unwrap();
    let ratio: f64 =
      fluid.attraction(50.0).value / fluid.attraction(200.0).value;
    assert!((ratio - (1.0 + 0.5 * 1.078_29_f64).powi(2)).abs() < 1.0e-12);
  }

  #[test]
  fn the_acentric_factor_returns_from_the_vapor_pressure()
  {
    // The definition of the acentric factor. The function m(w) was fitted to
    // meet it approximately.
    for acentric in [-0.0, 0.1, 0.3]
    {
      let fluid = PengRobinson::new(200.0, 4.0e6, acentric, 0.0).unwrap();
      let pressure = fluid.vapor_pressure(140.0).unwrap();
      let returned = -(pressure / 4.0e6_f64).log10() - 1.0;
      assert!((returned - acentric).abs() < 0.004, "{acentric} {returned}");
    }
  }

  #[test]
  fn the_translation_changes_neither_vapor_pressure_nor_latent_heat()
  {
    let plain = oxygen(0.0);
    let moved = oxygen(-3.172e-6);
    for temperature in [60.0, 90.0, 140.0, 154.5]
    {
      let pressure = plain.vapor_pressure(temperature).unwrap();
      let ratio = moved.vapor_pressure(temperature).unwrap() / pressure;
      assert!((ratio - 1.0).abs() < 1.0e-9, "{temperature} {ratio}");
      let latent = |fluid: &PengRobinson<f64>|
      {
        let (liquid, vapor) =
          fluid.saturated_molar_densities(temperature).unwrap();
        let enthalpy = |density| {
          let products = fluid.products(temperature, density);
          products.temperature + products.density };
        enthalpy(vapor) - enthalpy(liquid)
      };
      assert!((latent(&moved) / latent(&plain) - 1.0).abs() < 1.0e-6);
      let volumes = |fluid: &PengRobinson<f64>|
      {
        let (liquid, vapor) =
          fluid.saturated_molar_densities(temperature).unwrap();
        (1.0 / liquid, 1.0 / vapor)
      };
      if temperature < 150.0
      {
        let (liquid, vapor) = volumes(&plain);
        let (moved_liquid, moved_vapor) = volumes(&moved);
        assert!((moved_liquid - liquid - 3.172e-6).abs() < 1.0e-12);
        assert!((moved_vapor / (vapor + 3.172e-6) - 1.0).abs() < 1.0e-9);
      }
    }
  }

  #[test]
  fn roots_satisfy_the_equation_and_are_three_only_inside_the_loop()
  {
    let fluid = oxygen(-3.172e-6);
    let saturation = fluid.vapor_pressure(120.0).unwrap();
    // At 120 K the isotherm dips below zero pressure, so a stretched liquid
    // remains a root at any pressure below that of the vapor spinodal; at
    // 150 K it does not.
    for (temperature, pressure, count) in [
      (120.0, saturation, 3), (120.0, 8.0e7, 1), (120.0, 1.0e3, 3),
      (150.0, 1.0e5, 1), (160.0, 5.5e6, 1), (300.0, 1.0e5, 1),
      (900.0, 8.0e7, 1), (154.581, 5.043e6, 1),
    ]
    {
      let roots = fluid.compressibility_roots(temperature, pressure);
      // at the critical point rounding decides between one root and three
      if temperature != 154.581
      {
        assert_eq!(roots.len(), count, "{temperature} {pressure}");
      }
      for pair in roots.windows(2)
      {
        assert!(pair[0] <= pair[1]);
      }
      for root in roots
      {
        let density =
          pressure / (root * UNIVERSAL_GAS_CONSTANT_SI * temperature);
        let ratio = fluid.pressure(temperature, density) / pressure;
        assert!((ratio - 1.0).abs() < 1.0e-9, "{temperature} {ratio}");
      }
    }
  }

  #[test]
  fn an_independent_implementation_agrees()
  {
    // Cantera 3.2.0, model Peng-Robinson, one species of molar mass 31.998
    // g/mol with a = 149772.333 Pa m^6/kmol^2, b = 0.0198270914 m^3/kmol and
    // acentric factor 0.022177687, which follow from the constants below:
    // density in kg/m^3, then enthalpy in J/kg, entropy, c_p and c_v in
    // J/(kg K), each less that of the ideal gas at the same state.
    let fluid =
      PengRobinson::new(154.581, 5.043e6, 0.022_177_687, 0.0).unwrap();
    let mass = 0.031998;
    for (temperature, pressure, density, enthalpy, entropy, isobaric, isochoric)
      in [
      (200.0, 1.0e7, 285.69251, -64905.12787,
        -232.422177, 912.244043, 59.0330925),
      (250.0, 3.0e7, 526.012817, -83758.06617,
        -248.2253642, 584.031681, 88.6758239),
      (300.0, 8.0e7, 772.859673, -72084.85444,
        -227.231398, 374.164103, 110.396624),
      (200.0, 5.0e5, 9.79921369, -2838.52425,
        -9.47251975, 21.8664932, 2.33278035),
    ]
    {
      let root = fluid.compressibility_roots(temperature, pressure)[0];
      let thermal = UNIVERSAL_GAS_CONSTANT_SI * temperature;
      let molar = pressure / (root * thermal);
      assert!((molar * mass / density - 1.0).abs() < 2.0e-7);
      let products = fluid.products(temperature, molar);
      let constant = UNIVERSAL_GAS_CONSTANT_SI / mass;
      for (found, expected) in [
        (temperature * products.enthalpy_departure(), enthalpy),
        (products.entropy_departure(), entropy),
        (products.isobaric_heat_capacity_departure(), isobaric),
        (products.isochoric_heat_capacity_departure(), isochoric),
      ]
      {
        assert!((constant * found / expected - 1.0).abs() < 2.0e-6,
          "{temperature} {} {expected}", constant * found);
      }
    }
  }

  #[test]
  fn a_hard_compressed_fluid_has_the_volume_b_or_none()
  {
    let covolume = oxygen(0.0).covolume;
    let mut refused = 0;
    for decade in 16..40
    {
      let pressure = 10.0_f64.powi(decade);
      let matched = PengRobinson::matching_liquid_density(
        154.581, 5.043e6, 0.02218, 90.0, pressure, 3.5e4);
      match matched
      {
        Ok(fluid) => assert!(
          (fluid.translation() + 1.0 / 3.5e4 - covolume).abs()
            < 1.0e-6 * covolume, "{pressure}"),
        // the volume beyond b is lost in rounding
        Err(_) => refused += 1,
      }
    }
    assert!(refused > 0);
  }

  #[test]
  fn invalid_fluids_are_refused()
  {
    let build = PengRobinson::<f64>::new;
    assert!(build(154.581, 5.043e6, 0.0222, 0.0).is_ok());
    assert!(build(0.0, 5.043e6, 0.0222, 0.0).is_err());
    assert!(build(154.581, f64::NAN, 0.0222, 0.0).is_err());
    assert!(build(154.581, 5.043e6, f64::INFINITY, 0.0).is_err());
    // m(w) would not be positive
    assert!(build(154.581, 5.043e6, -0.3, 0.0).is_err());
    // a translation larger than the covolume
    assert!(build(154.581, 5.043e6, 0.0222, 3.0e-5).is_err());
    assert!(oxygen(0.0).vapor_pressure(154.581).is_err());
    assert!(oxygen(0.0).vapor_pressure(f64::NAN).is_err());
  }
}
