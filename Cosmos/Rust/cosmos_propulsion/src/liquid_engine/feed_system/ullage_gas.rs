//! The gases that press on the liquid: vapor of the propellant, from its
//! reference equation, and a foreign gas such as helium.
//!
//! Derivation: `documents/derivations/PropellantFeedSystem.md` section 3.1.
//! C++ twin: `FeedSystem/UllageGas.h`.

use cosmos_numerical::field::RealField;

use super::super::propellants::helmholtz_fluid::HelmholtzFluid;
use super::super::propellants::residual_helmholtz::ResidualHelmholtz;
use super::super::propellants::{FluidState, Phase, Propellant, Saturation};
use super::{not_negative, positive, FeedSystemError};

/// A gas at a temperature and a density, with the slopes that the energy
/// balance needs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasState<T>
{
  /// K
  pub temperature: T,
  /// kg/m^3
  pub density: T,
  /// Pa
  pub pressure: T,
  /// J/kg
  pub specific_internal_energy: T,
  /// J/kg
  pub specific_enthalpy: T,
  /// c_v, J/(kg K)
  pub isochoric_heat_capacity: T,
  /// Slope of the pressure with temperature at constant density, over the
  /// density, J/(kg K). A perfect gas has its gas constant here, also when
  /// its density is zero.
  pub thermal_pressure_coefficient: T,
  /// Slope of the pressure with density at constant temperature, m^2/s^2.
  pub pressure_density_derivative: T,
}

/// A gas whose state follows from temperature in K and density in kg/m^3.
pub trait UllageGas<T: RealField>
{
  /// The gas at a temperature and a density.
  fn state_at_density(&self, temperature: T, density: T)
    -> Result<GasState<T>, FeedSystemError<T>>;

  /// The gas at a temperature and a pressure, Pa.
  fn state_at_pressure(&self, temperature: T, pressure: T)
    -> Result<GasState<T>, FeedSystemError<T>>;

  /// The gas at an enthalpy, J/kg, and a pressure, Pa: what a regulator gives.
  fn state_at_enthalpy(&self, specific_enthalpy: T, pressure: T)
    -> Result<GasState<T>, FeedSystemError<T>>;
}

/// The gas that a liquid gives off.
pub trait PropellantVapor<T: RealField>: UllageGas<T>
{
  /// The surface of the liquid under a partial pressure of its vapor, Pa.
  fn saturation(&self, vapor_pressure: T)
    -> Result<Saturation<T>, FeedSystemError<T>>;
}

/// A gas of molecules with a volume, `p (1/rho - covolume) = R T`, and a
/// constant heat capacity: note (3.2). A covolume of zero is a perfect gas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CovolumeGas<T>
{
  gas_constant: T,
  isochoric_heat_capacity: T,
  covolume: T,
}

impl<T: RealField> CovolumeGas<T>
{
  /// Specific gas constant and c_v in J/(kg K), covolume in m^3/kg.
  pub fn new(gas_constant: T, isochoric_heat_capacity: T, covolume: T)
    -> Result<Self, FeedSystemError<T>>
  {
    Ok(Self {
      gas_constant: positive("gas constant", gas_constant)?,
      isochoric_heat_capacity:
        positive("isochoric heat capacity", isochoric_heat_capacity)?,
      covolume: not_negative("covolume", covolume)?,
    })
  }

  /// Helium. The gas constant is 8.31446261815324 J/(mol K) over 4.002602
  /// g/mol and c_v that of a monatomic gas, 3/2 of it. The covolume is the
  /// second virial coefficient at 293.15 K, 11.865 cm^3/mol (CoolProp 8.1.0,
  /// helium), over the molar mass. Compressibility at 20 MPa: 0.2 percent high
  /// at 293 K and 0.2 percent low at 150 K.
  pub fn helium() -> Self
  {
    let gas_constant = 8.31446261815324 / 4.002602e-3;
    Self {
      gas_constant: T::from_f64(gas_constant),
      isochoric_heat_capacity: T::from_f64(1.5 * gas_constant),
      covolume: T::from_f64(11.865e-6 / 4.002602e-3),
    }
  }

  /// J/(kg K)
  pub fn gas_constant(&self) -> T { self.gas_constant }
  /// J/(kg K)
  pub fn isochoric_heat_capacity(&self) -> T { self.isochoric_heat_capacity }
  /// m^3/kg
  pub fn covolume(&self) -> T { self.covolume }

  /// c_p / c_v
  pub fn heat_capacity_ratio(&self) -> T
  {
    T::one() + self.gas_constant / self.isochoric_heat_capacity
  }
}

impl<T: RealField> UllageGas<T> for CovolumeGas<T>
{
  /// Any density from zero to one over the covolume.
  fn state_at_density(&self, temperature: T, density: T)
    -> Result<GasState<T>, FeedSystemError<T>>
  {
    positive("gas temperature", temperature)?;
    not_negative("gas density", density)?;
    let free = T::one() - self.covolume * density;
    if !(free > T::zero())
    {
      return Err(FeedSystemError::InvalidArgument {
        name: "gas density", value: density });
    }
    let thermal_pressure_coefficient = self.gas_constant / free;
    let pressure = density * thermal_pressure_coefficient * temperature;
    let specific_internal_energy = self.isochoric_heat_capacity * temperature;
    Ok(GasState {
      temperature,
      density,
      pressure,
      specific_internal_energy,
      specific_enthalpy: specific_internal_energy
        + self.gas_constant * temperature + self.covolume * pressure,
      isochoric_heat_capacity: self.isochoric_heat_capacity,
      thermal_pressure_coefficient,
      pressure_density_derivative:
        thermal_pressure_coefficient * temperature / free,
    })
  }

  fn state_at_pressure(&self, temperature: T, pressure: T)
    -> Result<GasState<T>, FeedSystemError<T>>
  {
    positive("gas temperature", temperature)?;
    not_negative("gas pressure", pressure)?;
    self.state_at_density(
      temperature,
      pressure / (self.gas_constant * temperature + self.covolume * pressure))
  }

  fn state_at_enthalpy(&self, specific_enthalpy: T, pressure: T)
    -> Result<GasState<T>, FeedSystemError<T>>
  {
    let isobaric = self.isochoric_heat_capacity + self.gas_constant;
    self.state_at_pressure(
      (specific_enthalpy - self.covolume * pressure) / isobaric, pressure)
  }
}

/// How far, relatively, a density may lie above that of saturated vapor and
/// still count as saturated. Chosen: above the round-off of the saturation
/// line, below anything of physical meaning.
const SATURATION_TOLERANCE: f64 = 1.0e-6;

fn gas_state<T: RealField>(state: &FluidState<T>) -> GasState<T>
{
  GasState {
    temperature: state.temperature,
    density: state.density,
    pressure: state.pressure,
    specific_internal_energy: state.specific_internal_energy,
    specific_enthalpy: state.specific_enthalpy,
    isochoric_heat_capacity: state.isochoric_heat_capacity,
    thermal_pressure_coefficient:
      state.pressure_temperature_derivative / state.density,
    pressure_density_derivative: state.pressure_density_derivative,
  }
}

/// The gas side of a fluid. A liquid state is an error.
fn require_gas<T: RealField>(state: FluidState<T>)
  -> Result<GasState<T>, FeedSystemError<T>>
{
  if state.phase == Phase::Liquid
  {
    return Err(FeedSystemError::VaporCondenses {
      temperature: state.temperature, density: state.density });
  }
  Ok(gas_state(&state))
}

impl<T: RealField, R: ResidualHelmholtz<T>> UllageGas<T>
  for HelmholtzFluid<T, R>
{
  /// The density has to be positive and not above that of saturated vapor.
  fn state_at_density(&self, temperature: T, density: T)
    -> Result<GasState<T>, FeedSystemError<T>>
  {
    positive("gas temperature", temperature)?;
    positive("vapor density", density)?;
    let condenses = FeedSystemError::VaporCondenses { temperature, density };
    let limits = self.limits();
    if temperature >= limits.lowest_temperature
      && temperature <= limits.highest_temperature
    {
      let pressure =
        self.residual().pressure(temperature, density / self.molar_mass());
      let tolerance = T::from_f64(SATURATION_TOLERANCE);
      if pressure > T::zero()
      {
        let state = self.state(temperature, pressure)?;
        let difference = (state.density - density).absolute_value();
        if state.phase != Phase::Liquid && difference <= tolerance * density
        {
          return Ok(gas_state(&state));
        }
      }
      let saturation = self.saturation_at_temperature(temperature)?;
      if density <= saturation.vapor.density * (T::one() + tolerance)
      {
        return Ok(gas_state(&saturation.vapor));
      }
      return Err(condenses);
    }
    // the fluid names the range that was left
    require_gas(self.state(temperature, T::one())?)
  }

  fn state_at_pressure(&self, temperature: T, pressure: T)
    -> Result<GasState<T>, FeedSystemError<T>>
  {
    require_gas(self.state(temperature, pressure)?)
  }

  fn state_at_enthalpy(&self, specific_enthalpy: T, pressure: T)
    -> Result<GasState<T>, FeedSystemError<T>>
  {
    let state = Propellant::state_at_enthalpy(
      self, specific_enthalpy, pressure)?;
    require_gas(state.single_phase()?)
  }
}

impl<T: RealField, R: ResidualHelmholtz<T>> PropellantVapor<T>
  for HelmholtzFluid<T, R>
{
  fn saturation(&self, vapor_pressure: T)
    -> Result<Saturation<T>, FeedSystemError<T>>
  {
    Ok(self.saturation_at_pressure(vapor_pressure)?)
  }
}

/// The vapor of a liquid that gives off none, such as RP-1 or water in a short
/// flight. Whoever asks for its state gets `FeedSystemError::NoVapor`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoVapor;

impl<T: RealField> UllageGas<T> for NoVapor
{
  fn state_at_density(&self, _temperature: T, _density: T)
    -> Result<GasState<T>, FeedSystemError<T>>
  {
    Err(FeedSystemError::NoVapor)
  }

  fn state_at_pressure(&self, _temperature: T, _pressure: T)
    -> Result<GasState<T>, FeedSystemError<T>>
  {
    Err(FeedSystemError::NoVapor)
  }

  fn state_at_enthalpy(&self, _specific_enthalpy: T, _pressure: T)
    -> Result<GasState<T>, FeedSystemError<T>>
  {
    Err(FeedSystemError::NoVapor)
  }
}

impl<T: RealField> PropellantVapor<T> for NoVapor
{
  fn saturation(&self, _vapor_pressure: T)
    -> Result<Saturation<T>, FeedSystemError<T>>
  {
    Err(FeedSystemError::NoVapor)
  }
}

#[cfg(test)]
mod tests
{
  use super::super::super::propellants::substances::{methane, oxygen};
  use super::*;

  fn relative(value: f64, reference: f64) -> f64
  {
    (value - reference).abs() / reference.abs()
  }

  /// Slopes by central differences, and the identity
  /// `(du/drho)_T = (p - T p_T) / rho^2` that the energy balance rests on.
  fn check_slopes(gas: &impl UllageGas<f64>, temperature: f64, density: f64)
  {
    let at = |t: f64, rho: f64| gas.state_at_density(t, rho).unwrap();
    let state = at(temperature, density);
    let (dt, drho) = (1.0e-4 * temperature, 1.0e-4 * density);
    let warm = at(temperature + dt, density);
    let cold = at(temperature - dt, density);
    let dense = at(temperature, density + drho);
    let thin = at(temperature, density - drho);
    let close = |found: f64, slope: f64, scale: f64|
      assert!((found - slope).abs() < 1.0e-6 * scale, "{found} {slope}");
    let cv = state.isochoric_heat_capacity;
    close(
      (warm.specific_internal_energy - cold.specific_internal_energy)
        / (2.0 * dt), cv, cv);
    let slope = density * state.thermal_pressure_coefficient;
    close((warm.pressure - cold.pressure) / (2.0 * dt), slope, slope);
    let slope = state.pressure_density_derivative;
    close((dense.pressure - thin.pressure) / (2.0 * drho), slope, slope);
    let expected = (state.pressure
      - temperature * density * state.thermal_pressure_coefficient)
      / (density * density);
    close(
      (dense.specific_internal_energy - thin.specific_internal_energy)
        / (2.0 * drho), expected, state.pressure / (density * density));
    assert!(relative(
      state.specific_enthalpy - state.specific_internal_energy,
      state.pressure / density) < 1.0e-9);
  }

  #[test]
  fn slopes_belong_to_one_potential()
  {
    let helium = CovolumeGas::<f64>::helium();
    for (t, rho) in [(293.0, 0.5), (293.0, 30.0), (90.0, 60.0)]
    {
      check_slopes(&helium, t, rho);
    }
    let oxygen = oxygen::<f64>().unwrap();
    for (t, rho) in [(120.0, 15.0), (300.0, 6.4), (160.0, 100.0)]
    {
      check_slopes(&oxygen, t, rho);
    }
  }

  /// Density, temperature after throttling to 0.5 MPa and compressibility of
  /// helium from CoolProp 8.1.0 (PropsSI, "Helium") at the stated temperature
  /// and 20 MPa.
  #[test]
  fn helium_agrees_with_its_reference_equation()
  {
    let helium = CovolumeGas::<f64>::helium();
    for (temperature, factor, warming, tolerance) in [
      (293.15, 1.0951687791, 12.0768, 0.003),
      (200.0, 1.1433222585, 11.7458, 0.003),
      (150.0, 1.1927265223, 11.2377, 0.005),
    ]
    {
      let state = helium.state_at_pressure(temperature, 2.0e7).unwrap();
      let found = state.pressure
        / (state.density * helium.gas_constant() * temperature);
      assert!(relative(found, factor) < tolerance, "{temperature} {found}");
      let throttled =
        helium.state_at_enthalpy(state.specific_enthalpy, 5.0e5).unwrap();
      let warmer = throttled.temperature - temperature;
      assert!((warmer - warming).abs() < 1.0, "{warmer} {warming}");
    }
  }

  #[test]
  fn the_three_ways_to_a_state_agree()
  {
    fn check(gas: &impl UllageGas<f64>, temperature: f64, pressure: f64)
    {
      let state = gas.state_at_pressure(temperature, pressure).unwrap();
      let by_density =
        gas.state_at_density(temperature, state.density).unwrap();
      let by_enthalpy =
        gas.state_at_enthalpy(state.specific_enthalpy, pressure).unwrap();
      assert!(relative(by_density.pressure, pressure) < 1.0e-12);
      assert!(relative(by_enthalpy.temperature, temperature) < 1.0e-9);
      assert!(relative(by_enthalpy.density, state.density) < 1.0e-9);
    }
    check(&CovolumeGas::helium(), 250.0, 3.0e7);
    check(&oxygen::<f64>().unwrap(), 115.0, 5.0e5);
    check(&methane::<f64>().unwrap(), 300.0, 5.0e5);
  }

  #[test]
  fn saturated_vapor_is_a_gas_and_denser_vapor_is_refused()
  {
    let oxygen = oxygen::<f64>().unwrap();
    let vapor = oxygen.saturation(5.0e5).unwrap().vapor;
    let state =
      oxygen.state_at_density(vapor.temperature, vapor.density).unwrap();
    assert!(relative(state.pressure, 5.0e5) < 1.0e-6);
    for excess in [1.0e-4, 0.1, 3.0]
    {
      let density = vapor.density * (1.0 + excess);
      assert_eq!(
        oxygen.state_at_density(vapor.temperature, density),
        Err(FeedSystemError::VaporCondenses {
          temperature: vapor.temperature, density }));
    }
    assert!(matches!(
      oxygen.state_at_pressure(90.0, 5.0e5),
      Err(FeedSystemError::VaporCondenses { .. })));
    assert!(matches!(
      oxygen.state_at_density(1.0e4, 1.0),
      Err(FeedSystemError::Propellant(_))));
  }

  #[test]
  fn impossible_gases_are_refused()
  {
    assert!(CovolumeGas::new(0.0_f64, 1.0, 0.0).is_err());
    assert!(CovolumeGas::new(1.0, f64::NAN, 0.0).is_err());
    assert!(CovolumeGas::new(1.0, 1.0, -1.0).is_err());
    let helium = CovolumeGas::<f64>::helium();
    assert!(helium.state_at_density(300.0, 400.0).is_err());
    assert!(helium.state_at_density(-1.0, 1.0).is_err());
    assert!(helium.state_at_density(300.0, 0.0).unwrap().pressure == 0.0);
    assert_eq!(
      UllageGas::<f64>::state_at_density(&NoVapor, 300.0, 1.0),
      Err(FeedSystemError::NoVapor));
  }
}
