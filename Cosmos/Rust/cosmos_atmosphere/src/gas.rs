//! A perfect gas: heat-capacity ratio, speed of sound, viscosity and mean free
//! path.
//!
//! Derivation: `documents/derivations/PlanetaryAtmospheres.md`, section 3.
//! The gas constant is an argument because a standard atmosphere is defined
//! with its own value. The constructors reject numbers that are in the wrong
//! unit: per kilomole, in g/mol or in angstroms.
//! C++ twin: `Atmosphere/Gas.h`.

// `!(x > 0)` also refuses a value that is not a number.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use cosmos_numerical::field::RealField;

/// Molar gas constant, J/(mol K): N_A k with k = 1.380649e-23 J/K, exact in the
/// SI since 2019. NIST CODATA.
pub const MOLAR_GAS_CONSTANT: f64 = 8.31446261815324;
/// Avogadro constant, 1/mol, exact in the SI since 2019. NIST CODATA.
pub const AVOGADRO_CONSTANT: f64 = 6.02214076e23;

/// Capacity for vibrational modes: three of carbon dioxide and one more.
pub const MAXIMUM_VIBRATIONAL_MODES: usize = 4;

/// Relative distance from today's value within which a gas constant or an
/// Avogadro constant is accepted. Those of 1976 are 1.7e-5 and 4.7e-6 away. A
/// value per kilomole is a factor of 1000 away.
const UNIVERSAL_CONSTANT_TOLERANCE: f64 = 1.0e-3;
/// Bound on the distance of a sum of mole fractions from one.
const MOLE_FRACTION_TOLERANCE: f64 = 1.0e-3;
/// Bound on a collision diameter, m. Molecules measure 2e-10 to 1e-9 m, so a
/// larger number is in nanometres or angstroms.
const COLLISION_DIAMETER_BOUND: f64 = 1.0e-8;

/// A gas property outside its domain, often because of its unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GasError
{
  /// Farther than 0.1 % from 8.3145 J/(mol K). Near 8314 it is per kilomole.
  MolarGasConstantOutOfRange,
  /// Farther than 0.1 % from 6.0221e23 per mole.
  AvogadroConstantOutOfRange,
  /// Not in (0, 1) kg/mol. A larger number is in g/mol.
  MolarMassOutOfRange,
  /// Not finite and greater than one.
  HeatCapacityRatioOutOfRange,
  /// Not in (0, 1e-8) m.
  CollisionDiameterOutOfRange,
  NonPositiveViscosity,
  NonPositiveTemperature,
  /// A mole fraction is negative, or their sum is not one within 1e-3.
  MoleFractionsOutOfRange,
  /// More modes than `MAXIMUM_VIBRATIONAL_MODES`, or one whose temperature or
  /// weight is not positive and finite.
  VibrationalModesOutOfRange,
}

/// Sutherland's law, mu = beta T^(3/2) / (T + S).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SutherlandViscosity<T: RealField>
{
  coefficient: T,
  temperature: T,
}

impl<T: RealField> SutherlandViscosity<T>
{
  /// From beta in kg/(s m K^(1/2)) and S in K. S = 0 is a gas of rigid spheres.
  pub fn new(coefficient: T, temperature: T) -> Result<Self, GasError>
  {
    if !(coefficient > T::zero() && coefficient.is_finite())
    {
      return Err(GasError::NonPositiveViscosity);
    }
    if !(temperature >= T::zero() && temperature.is_finite())
    {
      return Err(GasError::NonPositiveTemperature);
    }
    Ok(Self { coefficient, temperature })
  }

  /// From the viscosity in Pa s at a reference temperature in K, and S in K.
  pub fn from_reference(
    viscosity: T,
    reference_temperature: T,
    temperature: T) -> Result<Self, GasError>
  {
    if !(reference_temperature > T::zero())
    {
      return Err(GasError::NonPositiveTemperature);
    }
    Self::new(
      viscosity * (reference_temperature + temperature)
        / (reference_temperature * reference_temperature.square_root()),
      temperature)
  }

  /// Dynamic viscosity in Pa s at a temperature in K.
  pub fn dynamic_viscosity(&self, temperature: T) -> T
  {
    self.coefficient * temperature * temperature.square_root()
      / (temperature + self.temperature)
  }
}

/// A harmonic vibration of the molecules, one term of the heat capacity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VibrationalMode<T: RealField>
{
  /// Characteristic temperature h nu / k, K: 1.438777 K for each 1/cm.
  pub temperature: T,
  /// Mole fraction of the molecule times the degeneracy of the mode.
  pub weight: T,
}

/// One gas of a mixture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixtureComponent<T: RealField>
{
  /// Moles per mole of mixture.
  pub mole_fraction: T,
  /// kg/mol.
  pub molar_mass: T,
  /// c_p / c_v with vibration frozen: 5/3 for an atom, 7/5 for a linear
  /// molecule, 4/3 for any other.
  pub heat_capacity_ratio: T,
}

/// A thermally perfect gas of one well-mixed composition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerfectGas<T: RealField>
{
  molar_gas_constant: T,
  avogadro_constant: T,
  molar_mass: T,
  rigid_heat_capacity_ratio: T,
  viscosity: SutherlandViscosity<T>,
  collision_diameter: T,
  vibrational_mode_count: usize,
  vibrational_modes: [VibrationalMode<T>; MAXIMUM_VIBRATIONAL_MODES],
}

fn is_near<T: RealField>(value: T, reference: f64, tolerance: f64) -> bool
{
  let distance = (value / T::from_f64(reference) - T::one()).absolute_value();
  distance < T::from_f64(tolerance)
}

/// Heat capacity of a harmonic oscillator over the gas constant, as a function
/// of theta / T: ((x/2) / sinh(x/2))^2, Einstein's function.
fn einstein_function<T: RealField>(reduced_temperature: T) -> T
{
  let half = T::from_f64(0.5) * reduced_temperature;
  if half == T::zero()
  {
    return T::one();
  }
  let ratio = half / half.hyperbolic_sine();
  ratio * ratio
}

impl<T: RealField> PerfectGas<T>
{
  /// From the molar gas constant in J/(mol K), the Avogadro constant in 1/mol,
  /// the molar mass in kg/mol, c_p / c_v, the viscosity law and the collision
  /// diameter in m. The heat-capacity ratio is constant unless vibrational
  /// modes are added.
  pub fn new(
    molar_gas_constant: T,
    avogadro_constant: T,
    molar_mass: T,
    heat_capacity_ratio: T,
    viscosity: SutherlandViscosity<T>,
    collision_diameter: T) -> Result<Self, GasError>
  {
    let zero = T::zero();
    let one = T::one();
    if !is_near(
      molar_gas_constant, MOLAR_GAS_CONSTANT, UNIVERSAL_CONSTANT_TOLERANCE)
    {
      return Err(GasError::MolarGasConstantOutOfRange);
    }
    if !is_near(
      avogadro_constant, AVOGADRO_CONSTANT, UNIVERSAL_CONSTANT_TOLERANCE)
    {
      return Err(GasError::AvogadroConstantOutOfRange);
    }
    if !(molar_mass > zero && molar_mass < one)
    {
      return Err(GasError::MolarMassOutOfRange);
    }
    if !(heat_capacity_ratio > one && heat_capacity_ratio.is_finite())
    {
      return Err(GasError::HeatCapacityRatioOutOfRange);
    }
    if !(collision_diameter > zero
      && collision_diameter < T::from_f64(COLLISION_DIAMETER_BOUND))
    {
      return Err(GasError::CollisionDiameterOutOfRange);
    }
    Ok(Self {
      molar_gas_constant,
      avogadro_constant,
      molar_mass,
      rigid_heat_capacity_ratio: heat_capacity_ratio,
      viscosity,
      collision_diameter,
      vibrational_mode_count: 0,
      vibrational_modes:
        [VibrationalMode { temperature: zero, weight: zero };
          MAXIMUM_VIBRATIONAL_MODES],
    })
  }

  /// The same from a composition: M = sum x_i M_i and
  /// c_v / R = sum x_i / (gamma_i - 1), both divided by sum x_i.
  pub fn from_composition(
    molar_gas_constant: T,
    avogadro_constant: T,
    components: &[MixtureComponent<T>],
    viscosity: SutherlandViscosity<T>,
    collision_diameter: T) -> Result<Self, GasError>
  {
    let zero = T::zero();
    let one = T::one();
    let mut total = zero;
    let mut molar_mass = zero;
    let mut isochoric_heat_capacity = zero;
    for component in components
    {
      if !(component.mole_fraction >= zero)
      {
        return Err(GasError::MoleFractionsOutOfRange);
      }
      if !(component.molar_mass > zero && component.molar_mass < one)
      {
        return Err(GasError::MolarMassOutOfRange);
      }
      if !(component.heat_capacity_ratio > one
        && component.heat_capacity_ratio.is_finite())
      {
        return Err(GasError::HeatCapacityRatioOutOfRange);
      }
      total = total + component.mole_fraction;
      molar_mass =
        molar_mass + component.mole_fraction * component.molar_mass;
      isochoric_heat_capacity = isochoric_heat_capacity
        + component.mole_fraction / (component.heat_capacity_ratio - one);
    }
    if !is_near(total, 1.0, MOLE_FRACTION_TOLERANCE)
    {
      return Err(GasError::MoleFractionsOutOfRange);
    }
    Self::new(
      molar_gas_constant,
      avogadro_constant,
      molar_mass / total,
      one + total / isochoric_heat_capacity,
      viscosity,
      collision_diameter)
  }

  /// The same gas with vibrational modes in equilibrium with translation. They
  /// replace any it had.
  pub fn with_vibrational_modes(
    &self,
    modes: &[VibrationalMode<T>]) -> Result<Self, GasError>
  {
    if modes.len() > MAXIMUM_VIBRATIONAL_MODES
    {
      return Err(GasError::VibrationalModesOutOfRange);
    }
    let mut gas = *self;
    gas.vibrational_mode_count = modes.len();
    for (slot, mode) in gas.vibrational_modes.iter_mut().zip(modes)
    {
      if !(mode.temperature > T::zero() && mode.temperature.is_finite()
        && mode.weight > T::zero() && mode.weight.is_finite())
      {
        return Err(GasError::VibrationalModesOutOfRange);
      }
      *slot = *mode;
    }
    Ok(gas)
  }

  /// J/(mol K).
  pub fn molar_gas_constant(&self) -> T { self.molar_gas_constant }

  /// Molar mass of the well-mixed gas, kg/mol.
  pub fn molar_mass(&self) -> T { self.molar_mass }

  /// c_p / c_v at a temperature in K:
  /// c_v / R = 1 / (gamma_0 - 1) + sum of weight times Einstein's function.
  pub fn heat_capacity_ratio(&self, temperature: T) -> T
  {
    if self.vibrational_mode_count == 0
    {
      return self.rigid_heat_capacity_ratio;
    }
    let one = T::one();
    let mut isochoric_heat_capacity =
      one / (self.rigid_heat_capacity_ratio - one);
    for i in 0..self.vibrational_mode_count
    {
      let mode = &self.vibrational_modes[i];
      isochoric_heat_capacity = isochoric_heat_capacity
        + mode.weight * einstein_function(mode.temperature / temperature);
    }
    one + one / isochoric_heat_capacity
  }

  /// Density in kg/m^3 from T in K, p in Pa and M in kg/mol.
  pub fn density(&self, temperature: T, pressure: T, molar_mass: T) -> T
  {
    pressure * molar_mass / (self.molar_gas_constant * temperature)
  }

  /// Pressure in Pa from T in K, density in kg/m^3 and M in kg/mol.
  pub fn pressure(&self, temperature: T, density: T, molar_mass: T) -> T
  {
    density * self.molar_gas_constant * temperature / molar_mass
  }

  /// sqrt(gamma R T / M), m/s, from T in K and M in kg/mol.
  pub fn speed_of_sound(&self, temperature: T, molar_mass: T) -> T
  {
    (self.heat_capacity_ratio(temperature) * self.molar_gas_constant
      * temperature / molar_mass).square_root()
  }

  /// Dynamic viscosity in Pa s at a temperature in K.
  pub fn dynamic_viscosity(&self, temperature: T) -> T
  {
    self.viscosity.dynamic_viscosity(temperature)
  }

  /// R T / (sqrt(2) pi N_A sigma^2 p), m, from T in K and p in Pa. Infinite in
  /// a vacuum.
  pub fn mean_free_path(&self, temperature: T, pressure: T) -> T
  {
    let collision_area = T::pi() * self.avogadro_constant
      * self.collision_diameter * self.collision_diameter;
    self.molar_gas_constant * temperature
      / (T::from_f64(2.0).square_root() * collision_area * pressure)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  /// Second radiation constant h c / k, cm K. NIST CODATA, exact.
  const SECOND_RADIATION_CONSTANT: f64 = 1.438776877;
  /// Fundamentals of CO2, 1/cm, and their degeneracies: NIST CCCBDB.
  const CARBON_DIOXIDE_FUNDAMENTALS: [(f64, f64); 3] =
    [(667.0, 2.0), (1333.0, 1.0), (2349.0, 1.0)];
  const RIGID_LINEAR: f64 = 7.0 / 5.0;
  const MONATOMIC: f64 = 5.0 / 3.0;

  fn viscosity() -> SutherlandViscosity<f64>
  {
    SutherlandViscosity::new(1.458e-6, 110.4).unwrap()
  }

  fn gas(molar_mass: f64, heat_capacity_ratio: f64) -> PerfectGas<f64>
  {
    PerfectGas::new(
      MOLAR_GAS_CONSTANT, AVOGADRO_CONSTANT, molar_mass, heat_capacity_ratio,
      viscosity(), 3.65e-10).unwrap()
  }

  fn carbon_dioxide() -> PerfectGas<f64>
  {
    let modes = CARBON_DIOXIDE_FUNDAMENTALS.map(|(wavenumber, degeneracy)|
      VibrationalMode {
        temperature: SECOND_RADIATION_CONSTANT * wavenumber,
        weight: degeneracy,
      });
    gas(0.0440095, RIGID_LINEAR).with_vibrational_modes(&modes).unwrap()
  }

  fn component(mole_fraction: f64, molar_mass: f64, heat_capacity_ratio: f64)
    -> MixtureComponent<f64>
  {
    MixtureComponent { mole_fraction, molar_mass, heat_capacity_ratio }
  }

  /// Mole fractions and molar masses of sea-level dry air: U.S. Standard
  /// Atmosphere 1976, Table 3.
  fn dry_air() -> [MixtureComponent<f64>; 10]
  {
    [
      component(0.78084, 28.0134e-3, RIGID_LINEAR),   // N2
      component(0.209476, 31.9988e-3, RIGID_LINEAR),  // O2
      component(0.00934, 39.948e-3, MONATOMIC),       // Ar
      component(0.000314, 44.00995e-3, RIGID_LINEAR), // CO2
      component(1.818e-5, 20.183e-3, MONATOMIC),      // Ne
      component(5.24e-6, 4.0026e-3, MONATOMIC),       // He
      component(1.14e-6, 83.80e-3, MONATOMIC),        // Kr
      component(8.7e-8, 131.30e-3, MONATOMIC),        // Xe
      component(2.0e-6, 16.04303e-3, 4.0 / 3.0),      // CH4
      component(5.0e-7, 2.01594e-3, RIGID_LINEAR),    // H2
    ]
  }

  fn air_from_composition() -> PerfectGas<f64>
  {
    PerfectGas::from_composition(
      MOLAR_GAS_CONSTANT, AVOGADRO_CONSTANT, &dry_air(), viscosity(),
      3.65e-10).unwrap()
  }

  #[test]
  fn composition_of_air_gives_its_molar_mass()
  {
    // The standard prints the plain sum of x_i M_i, 28.9644 kg/kmol. Its mole
    // fractions add to 0.999997, by which the constructor divides.
    let total: f64 = dry_air().iter().map(|gas| gas.mole_fraction).sum();
    assert!((total - 0.999997147).abs() < 1.0e-12);
    let sum = air_from_composition().molar_mass() * total;
    assert!((sum - 28.9644e-3).abs() < 5.0e-8, "{sum}");
  }

  /// Fractions that do not quite add to one describe the same gas.
  #[test]
  fn mixture_depends_only_on_the_ratios_of_the_fractions()
  {
    let scaled = dry_air().map(|gas| MixtureComponent {
      mole_fraction: 0.9995 * gas.mole_fraction, ..gas });
    let one = air_from_composition();
    let other = PerfectGas::from_composition(
      MOLAR_GAS_CONSTANT, AVOGADRO_CONSTANT, &scaled, viscosity(), 3.65e-10)
      .unwrap();
    let relative = |a: f64, b: f64| (a / b - 1.0).abs();
    assert!(relative(one.molar_mass(), other.molar_mass()) < 1.0e-15);
    let ratios =
      (one.heat_capacity_ratio(288.0), other.heat_capacity_ratio(288.0));
    assert!(relative(ratios.0, ratios.1) < 1.0e-15);
    // Heat capacities add: 0.99 of 5/2 R and 0.01 of 3/2 R.
    let argon_in_nitrogen = PerfectGas::from_composition(
      MOLAR_GAS_CONSTANT, AVOGADRO_CONSTANT,
      &[component(0.99, 0.028, RIGID_LINEAR), component(0.01, 0.04, MONATOMIC)],
      viscosity(), 3.65e-10).unwrap();
    assert!(relative(
      argon_in_nitrogen.heat_capacity_ratio(300.0), 1.0 + 1.0 / 2.49)
      < 1.0e-15);
  }

  /// The standard's constant 1.40 is good to 0.11 % where air is cold.
  #[test]
  fn cold_dry_air_has_a_heat_capacity_ratio_near_1_4()
  {
    // Fundamentals w_e - 2 w_e x_e of N2 and O2, 1/cm: NIST WebBook.
    let nitrogen = 2358.57 - 2.0 * 14.324;
    let oxygen = 1580.19 - 2.0 * 11.98;
    let air = air_from_composition().with_vibrational_modes(&[
      VibrationalMode {
        temperature: SECOND_RADIATION_CONSTANT * nitrogen, weight: 0.78084 },
      VibrationalMode {
        temperature: SECOND_RADIATION_CONSTANT * oxygen, weight: 0.209476 },
    ]).unwrap();
    for temperature in [180.0, 216.65, 250.0, 288.15]
    {
      let ratio = air.heat_capacity_ratio(temperature);
      assert!(ratio > 1.4004 && ratio < 1.4016, "{ratio} at {temperature} K");
    }
  }

  #[test]
  fn carbon_dioxide_heat_capacity_matches_independent_tables()
  {
    let gas = carbon_dioxide();
    let cases = [
      // Cantera 3.2.0, gri30.yaml, CO2: cp_mole / R at 200 K.
      (200.0, 3.88819),
      // CoolProp 8.1.0, PropsSI('CP0MOLAR','T',T,'P',1000,'CO2') / R.
      (250.0, 4.190077),
      (300.0, 4.477200),
      (400.0, 4.971326),
      // NIST CCCBDB: 37.13 J/(mol K) at 298.15 K.
      (298.15, 37.13 / 8.314462618),
    ];
    for (temperature, expected) in cases
    {
      let ratio = gas.heat_capacity_ratio(temperature);
      let isobaric_heat_capacity = ratio / (ratio - 1.0);
      assert!(
        (isobaric_heat_capacity / expected - 1.0).abs() < 1.2e-3,
        "{isobaric_heat_capacity} against {expected} at {temperature} K");
    }
  }

  #[test]
  fn vibrational_heat_capacity_is_the_slope_of_plancks_energy()
  {
    let theta = 960.0_f64;
    let energy = |temperature: f64| theta / (theta / temperature).exp_m1();
    for temperature in [120.0, 210.0, 700.0, 5000.0]
    {
      let step = 1.0e-3 * temperature;
      let slope = (energy(temperature + step) - energy(temperature - step))
        / (2.0 * step);
      let value = einstein_function(theta / temperature);
      // The difference quotient is off by step^2 / 6 times the third
      // derivative, which grows as (theta / T)^2.
      let bound = 1.0e-6 * (1.0 + (theta / temperature).powi(2));
      assert!((slope / value - 1.0).abs() < bound);
    }
  }

  #[test]
  fn vibration_has_the_right_limits()
  {
    // Classical equipartition when hot, nothing when cold, no overflow.
    assert!((einstein_function(1.0e-4_f64) - 1.0).abs() < 1.0e-8);
    assert_eq!(einstein_function(0.0_f64), 1.0);
    assert_eq!(einstein_function(1.0e6_f64), 0.0);
    assert_eq!(einstein_function(1.0e6_f32), 0.0);
    let gas = carbon_dioxide();
    assert!((gas.heat_capacity_ratio(1.0) - RIGID_LINEAR).abs() < 1.0e-12);
    // Four vibrational degrees of freedom: c_v = (5/2 + 4) R.
    assert!((gas.heat_capacity_ratio(1.0e7) - 7.5 / 6.5).abs() < 1.0e-6);
  }

  /// a^2 is the slope of pressure against density along an isentrope, also when
  /// the heat capacity varies: dT / d ln(rho) = (gamma(T) - 1) T.
  #[test]
  fn speed_of_sound_is_the_isentropic_slope()
  {
    use cosmos_numerical::ode::runge_kutta::classical_4::runge_kutta_4_step;
    for gas in [gas(28.9644e-3, 1.4), carbon_dioxide()]
    {
      let molar_mass = gas.molar_mass();
      let rate = |_: f64, state: &[f64; 1]| {
        [(gas.heat_capacity_ratio(state[0]) - 1.0) * state[0]]
      };
      for temperature in [140.0, 210.0, 300.0]
      {
        let density = 0.02;
        let step = 1.0e-3_f64;
        let pressure_after = |step: f64| {
          let hot = runge_kutta_4_step(&rate, 0.0, &[temperature], step)[0];
          gas.pressure(hot, density * step.exp(), molar_mass)
        };
        let slope = (pressure_after(step) - pressure_after(-step))
          / (density * (step.exp() - (-step).exp()));
        let speed = gas.speed_of_sound(temperature, molar_mass);
        assert!((speed * speed / slope - 1.0).abs() < 1.0e-6);
      }
    }
  }

  #[test]
  fn sutherland_viscosity_has_its_reference_and_its_limits()
  {
    let law = SutherlandViscosity::from_reference(1.37e-5, 273.0, 222.0)
      .unwrap();
    assert!((law.dynamic_viscosity(273.0) / 1.37e-5 - 1.0_f64).abs() < 1.0e-15);
    // Rigid spheres when hot, mu ~ T^(1/2); soft ones when cold, mu ~ T^(3/2).
    let growth = |temperature: f64| {
      (law.dynamic_viscosity(1.01 * temperature)
        / law.dynamic_viscosity(temperature)).ln() / 1.01_f64.ln()
    };
    assert!((growth(1.0e7) - 0.5).abs() < 1.0e-4);
    assert!((growth(1.0e-3) - 1.5).abs() < 1.0e-4);
  }

  #[test]
  fn air_viscosity_matches_an_independent_correlation()
  {
    // CoolProp 8.1.0, PropsSI('V','T',T,'P',1000,'Air').
    for (temperature, expected) in
      [(190.0, 1.274659e-5), (220.0, 1.442608e-5), (288.15, 1.794698e-5)]
    {
      let value = viscosity().dynamic_viscosity(temperature);
      assert!((value / expected - 1.0_f64).abs() < 4.0e-3);
    }
  }

  /// For rigid spheres mu = (5 pi / 32) rho c lambda, with c the mean speed
  /// (Chapman and Enskog, first approximation). Diameter, Avogadro constant and
  /// viscosity come from different measurements, so this ties their units.
  #[test]
  fn mean_free_path_agrees_with_the_viscosity()
  {
    let gas = gas(28.9644e-3, 1.4);
    let (temperature, pressure) = (288.15, 101_325.0);
    let density = gas.density(temperature, pressure, gas.molar_mass());
    let mean_speed = (8.0 * MOLAR_GAS_CONSTANT * temperature
      / (core::f64::consts::PI * gas.molar_mass())).sqrt();
    let from_path = 5.0 * core::f64::consts::PI / 32.0 * density * mean_speed
      * gas.mean_free_path(temperature, pressure);
    let viscosity = gas.dynamic_viscosity(temperature);
    // 2.3 % at sea level.
    assert!((from_path / viscosity - 1.0).abs() < 0.024);
    assert_eq!(gas.mean_free_path(temperature, 0.0), f64::INFINITY);
  }

  #[test]
  fn density_and_pressure_are_inverse()
  {
    let gas = carbon_dioxide();
    let density = gas.density(210.0, 610.0, 0.0433);
    // p M / (R T) by hand: 26.413 / 1746.037.
    assert!((density - 0.0151274).abs() < 5.0e-8, "{density}");
    let pressure = gas.pressure(210.0, density, 0.0433);
    assert!((pressure / 610.0 - 1.0).abs() < 1.0e-15);
  }

  /// The modes add up, from none to as many as fit. The expected term is the
  /// textbook form x^2 e^x / (e^x - 1)^2 with x = theta / T.
  #[test]
  fn each_mode_adds_its_own_heat_capacity()
  {
    let temperature: f64 = 400.0;
    let rigid = gas(0.044, RIGID_LINEAR);
    let modes = [960.0_f64, 1500.0, 1918.0, 3380.0].map(
      |temperature| VibrationalMode { temperature, weight: 0.7 });
    let mut expected: f64 = 2.5;
    for (i, mode) in modes.iter().enumerate()
    {
      let x = mode.temperature / temperature;
      expected += mode.weight * x * x * x.exp() / x.exp_m1().powi(2);
      let gas = rigid.with_vibrational_modes(&modes[..=i]).unwrap();
      let actual = 1.0 / (gas.heat_capacity_ratio(temperature) - 1.0);
      assert!((actual - expected).abs() < 1.0e-14 * expected.powi(2));
    }
  }

  #[test]
  fn numbers_in_the_wrong_unit_are_rejected()
  {
    let build = |r: f64, n: f64, m: f64, ratio: f64, diameter: f64|
      PerfectGas::new(r, n, m, ratio, viscosity(), diameter).err();
    let (r, n, m, d) = (8.31432, 6.022169e23, 28.9644e-3, 3.65e-10);
    assert_eq!(build(r, n, m, 1.4, d), None);
    for wrong in [8314.32, 1.98720, 0.0, f64::NAN, f64::INFINITY]
    {
      assert_eq!(
        build(wrong, n, m, 1.4, d), Some(GasError::MolarGasConstantOutOfRange));
    }
    assert_eq!(
      build(r, 6.022169e26, m, 1.4, d),
      Some(GasError::AvogadroConstantOutOfRange));
    // 0.1 % is the bound.
    assert_eq!(build(r * 1.0009, n * 0.9991, m, 1.4, d), None);
    assert_eq!(
      build(r * 1.0011, n, m, 1.4, d),
      Some(GasError::MolarGasConstantOutOfRange));
    assert_eq!(
      build(r, n * 0.9989, m, 1.4, d),
      Some(GasError::AvogadroConstantOutOfRange));
    for wrong in [28.9644, 1.0, 0.0, -0.02, f64::NAN]
    {
      assert_eq!(
        build(r, n, wrong, 1.4, d), Some(GasError::MolarMassOutOfRange));
    }
    for wrong in [1.0, 0.4, f64::INFINITY, f64::NAN]
    {
      assert_eq!(
        build(r, n, m, wrong, d), Some(GasError::HeatCapacityRatioOutOfRange));
    }
    for wrong in [3.65, 0.365, 1.0e-8, 0.0, f64::NAN]
    {
      assert_eq!(
        build(r, n, m, 1.4, wrong),
        Some(GasError::CollisionDiameterOutOfRange));
    }
  }

  #[test]
  fn invalid_viscosities_modes_and_mixtures_are_rejected()
  {
    assert_eq!(
      SutherlandViscosity::new(0.0, 110.4),
      Err(GasError::NonPositiveViscosity));
    assert_eq!(
      SutherlandViscosity::new(1.458e-6, -1.0),
      Err(GasError::NonPositiveTemperature));
    assert_eq!(
      SutherlandViscosity::from_reference(1.8e-5, 0.0, 110.4),
      Err(GasError::NonPositiveTemperature));

    // S = 0 is no error but a gas of rigid spheres.
    let spheres = SutherlandViscosity::<f64>::new(2.0e-6, 0.0).unwrap();
    assert!((spheres.dynamic_viscosity(400.0) - 4.0e-5).abs() < 1.0e-19);

    let gas = gas(0.044, 1.4);
    let mode = VibrationalMode { temperature: 960.0, weight: 2.0 };
    assert_eq!(
      gas.with_vibrational_modes(&[mode; MAXIMUM_VIBRATIONAL_MODES + 1]),
      Err(GasError::VibrationalModesOutOfRange));
    for bad in [
      VibrationalMode { temperature: 0.0, ..mode },
      VibrationalMode { weight: 0.0, ..mode },
      VibrationalMode { weight: f64::NAN, ..mode }]
    {
      assert_eq!(
        gas.with_vibrational_modes(&[mode, bad]),
        Err(GasError::VibrationalModesOutOfRange));
    }

    let mix = |components: &[MixtureComponent<f64>]|
      PerfectGas::from_composition(
        MOLAR_GAS_CONSTANT, AVOGADRO_CONSTANT, components, viscosity(),
        3.65e-10).err();
    assert_eq!(mix(&[]), Some(GasError::MoleFractionsOutOfRange));
    // Percentages.
    assert_eq!(
      mix(&[component(95.0, 0.044, 1.4), component(5.0, 0.028, 1.4)]),
      Some(GasError::MoleFractionsOutOfRange));
    assert_eq!(
      mix(&[component(1.1, 0.044, 1.4), component(-0.1, 0.028, 1.4)]),
      Some(GasError::MoleFractionsOutOfRange));
    assert_eq!(
      mix(&[component(1.0, 44.0, 1.4)]), Some(GasError::MolarMassOutOfRange));
    // One trace gas in g/mol leaves a mean that looks right, 0.042 kg/mol.
    for wrong in [44.0, 1.0, 0.0, f64::NAN]
    {
      assert_eq!(
        mix(&[component(0.9997, 0.029, 1.4), component(3.0e-4, wrong, 1.4)]),
        Some(GasError::MolarMassOutOfRange));
    }
    // The sum may miss 1 by 1e-3, and a gas may be absent.
    assert_eq!(
      mix(&[component(0.9991, 0.029, 1.4), component(0.0, 0.044, 1.4)]), None);
    assert_eq!(
      mix(&[component(0.9989, 0.029, 1.4)]),
      Some(GasError::MoleFractionsOutOfRange));
    for ratio in [1.0, f64::INFINITY, f64::NAN]
    {
      assert_eq!(
        mix(&[component(0.5, 0.028, 1.4), component(0.5, 0.044, ratio)]),
        Some(GasError::HeatCapacityRatioOutOfRange));
    }
  }

  #[test]
  fn single_precision_has_no_overflow()
  {
    let gas = PerfectGas::<f32>::new(
      8.31432, 6.022169e23, 0.0289644, 1.4,
      SutherlandViscosity::new(1.458e-6, 110.4).unwrap(), 3.65e-10).unwrap();
    // U.S. Standard Atmosphere 1976, Table II, pp. 77 and 97.
    assert!((gas.mean_free_path(288.15, 101_325.0) / 6.6332e-8 - 1.0).abs()
      < 1.0e-5);
    assert!((gas.mean_free_path(1000.0, 7.5138e-9) / 3.1e6 - 1.0).abs() < 0.02);
  }
}
