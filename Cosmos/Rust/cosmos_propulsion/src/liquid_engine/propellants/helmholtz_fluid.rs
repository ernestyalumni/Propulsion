//! A fluid whose equilibrium properties all come from one Helmholtz energy.
//!
//! Here the phase is chosen, the density is found, and the state is found from
//! enthalpy or entropy. The equation of state is a parameter: a published
//! reference equation or a cubic.
//!
//! Derivation: `documents/derivations/CryogenicPropellantProperties.md`
//! sections 2, 7, 8 and 9. C++ twin: `HelmholtzFluid.h`.

use cosmos_numerical::field::RealField;

use super::fluid_state::{
  EquilibriumState, FluidState, Phase, Saturation, TransportProperties};
use super::ideal_gas::{IdealGas, DATUM_PRESSURE};
use super::melting_line::MeltingLine;
use super::residual_helmholtz::{saturation_limit, ResidualHelmholtz};
use super::transport::TransportCorrelation;
use super::{
  check_pressure, check_range, check_reach, increasing_root,
  positive_constant, temperature_of, Propellant, PropellantError};

/// Where a fluid is used.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidLimits<T>
{
  /// The triple point, K.
  pub lowest_temperature: T,
  /// K
  pub highest_temperature: T,
  /// Pa
  pub highest_pressure: T,
}

/// The warmest state in which liquid and vapor are told apart.
#[derive(Clone, Copy, Debug, PartialEq)]
struct WarmestSaturation<T>
{
  temperature: T,
  pressure: T,
  vapor_molar_density: T,
}

/// The property that a state is found from at a given pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CaloricProperty
{
  Enthalpy,
  Entropy,
}

impl CaloricProperty
{
  fn of<T: RealField>(self, state: &FluidState<T>) -> T
  {
    match self
    {
      Self::Enthalpy => state.specific_enthalpy,
      Self::Entropy => state.specific_entropy,
    }
  }

  /// R T or R, given the specific gas constant.
  fn unit<T: RealField>(self, gas_constant: T, temperature: T) -> T
  {
    match self
    {
      Self::Enthalpy => gas_constant * temperature,
      Self::Entropy => gas_constant,
    }
  }
}

/// A pure fluid: an equation of state, the ideal gas, the melting line and the
/// transport correlation.
#[derive(Clone, Debug, PartialEq)]
pub struct HelmholtzFluid<T, R>
{
  residual: R,
  ideal_gas: IdealGas<T>,
  melting_line: MeltingLine<T>,
  transport: TransportCorrelation,
  molar_mass: T,
  limits: FluidLimits<T>,
  triple_pressure: T,
  warmest: WarmestSaturation<T>,
}

/// Factor by which a density grows or shrinks until it encloses the pressure,
/// for a gas and for a liquid. Chosen: a liquid hardly changes its density.
const GAS_STEP: f64 = 1.25;
const LIQUID_STEP: f64 = 1.1;

/// Such steps that are taken at most. Chosen: 1.25^400 is 1e38.
const MAXIMUM_DENSITY_STEPS: usize = 400;

/// How far the enthalpy of a state that was found may be from the one asked
/// for, over R T, and the entropy over R: the first number, or the second times
/// the machine epsilon. Rounding stays below it even where c_p is 1e4 R. Only a
/// jump between two phases exceeds it (note 9).
const INVERSION_TOLERANCE: f64 = 1.0e-4;
const INVERSION_ROUNDING: f64 = 1.0e4;

impl<T: RealField, R: ResidualHelmholtz<T>> HelmholtzFluid<T, R>
{
  /// `molar_mass` in kg/mol. The lowest temperature must be the triple point,
  /// below the critical temperature of the equation of state, and the highest
  /// one above it.
  pub fn new(
    residual: R,
    ideal_gas: IdealGas<T>,
    melting_line: MeltingLine<T>,
    transport: TransportCorrelation,
    molar_mass: T,
    limits: FluidLimits<T>)
    -> Result<Self, PropellantError<T>>
  {
    positive_constant("molar mass", molar_mass)?;
    positive_constant("lowest temperature", limits.lowest_temperature)?;
    positive_constant("highest temperature", limits.highest_temperature)?;
    positive_constant("highest pressure", limits.highest_pressure)?;
    let critical = residual.critical_temperature();
    let temperature = critical * saturation_limit::<T>();
    if !(limits.lowest_temperature < temperature)
    {
      return Err(PropellantError::InvalidConstant {
        name: "lowest temperature", value: limits.lowest_temperature });
    }
    if !(limits.highest_temperature > critical)
    {
      return Err(PropellantError::InvalidConstant {
        name: "highest temperature", value: limits.highest_temperature });
    }
    let vapor_state = |temperature: T|
    {
      let (_, vapor) = residual.saturated_molar_densities(temperature)?;
      Ok((residual.pressure(temperature, vapor), vapor))
    };
    let (triple_pressure, _) = vapor_state(limits.lowest_temperature)?;
    let (pressure, vapor_molar_density) = vapor_state(temperature)?;
    Ok(Self {
      residual,
      ideal_gas,
      melting_line,
      transport,
      molar_mass,
      limits,
      triple_pressure,
      warmest:
        WarmestSaturation { temperature, pressure, vapor_molar_density },
    })
  }

  pub fn residual(&self) -> &R
  {
    &self.residual
  }

  pub fn ideal_gas(&self) -> &IdealGas<T>
  {
    &self.ideal_gas
  }

  /// kg/mol
  pub fn molar_mass(&self) -> T
  {
    self.molar_mass
  }

  pub fn limits(&self) -> FluidLimits<T>
  {
    self.limits
  }

  /// The pressure in Pa above which the fluid is solid at a temperature in K.
  pub fn melting_pressure(&self, temperature: T) -> T
  {
    self.melting_line.pressure(temperature)
  }

  /// Liquid and vapor in equilibrium at a temperature in K between the triple
  /// point and `saturation_limit` times the critical temperature.
  pub fn saturation_at_temperature(&self, temperature: T)
    -> Result<Saturation<T>, PropellantError<T>>
  {
    let (lowest, highest) =
      (self.limits.lowest_temperature, self.warmest.temperature);
    if !(temperature >= lowest) || !(temperature <= highest)
    {
      return Err(PropellantError::TemperatureOutOfRange {
        temperature, lowest, highest });
    }
    let (liquid, vapor) =
      self.residual.saturated_molar_densities(temperature)?;
    // from the vapor: in a cold liquid the pressure is a small difference
    let pressure = self.residual.pressure(temperature, vapor);
    Ok(Saturation {
      temperature,
      pressure,
      liquid: self.homogeneous(Phase::Liquid, temperature, pressure, liquid),
      vapor: self.homogeneous(Phase::Vapor, temperature, pressure, vapor),
    })
  }

  /// Liquid and vapor in equilibrium at a pressure in Pa between the triple
  /// point and the critical point.
  pub fn saturation_at_pressure(&self, pressure: T)
    -> Result<Saturation<T>, PropellantError<T>>
  {
    if !(pressure >= self.triple_pressure)
      || !(pressure < self.residual.critical_pressure())
    {
      return Err(PropellantError::InvalidArgument {
        name: "saturation pressure", value: pressure });
    }
    if pressure > self.warmest.pressure
    {
      return Err(PropellantError::NearCriticalPoint {
        temperature: self.warmest.temperature, pressure });
    }
    let temperature = temperature_of(
      T::zero(), self.limits.lowest_temperature, self.warmest.temperature,
      |temperature|
      {
        let found = self.vapor_pressure(temperature)?;
        Ok((found / pressure).natural_logarithm())
      })?;
    self.saturation_at_temperature(temperature)
  }

  /// All properties of the homogeneous fluid at a molar density (note 2).
  fn homogeneous(
    &self, phase: Phase, temperature: T, pressure: T, molar_density: T)
    -> FluidState<T>
  {
    let one = T::one();
    let molar_constant = self.residual.gas_constant();
    let constant = molar_constant / self.molar_mass;
    let products = self.residual.products(temperature, molar_density);
    let density_slope = products.pressure_density_slope();
    let temperature_slope = products.pressure_temperature_slope();
    // the next four over the gas constant
    let ideal_enthalpy = self.ideal_gas.enthalpy(temperature);
    let ideal_pressure = molar_density * molar_constant * temperature;
    let ideal_entropy = self.ideal_gas.entropy(temperature)
      - (ideal_pressure / T::from_f64(DATUM_PRESSURE)).natural_logarithm();
    let isochoric = self.ideal_gas.heat_capacity(temperature) - one
      + products.isochoric_heat_capacity_departure();
    let isobaric =
      isochoric + temperature_slope * temperature_slope / density_slope;
    let pressure_density_derivative = constant * temperature * density_slope;
    FluidState {
      phase,
      temperature,
      pressure,
      density: molar_density * self.molar_mass,
      specific_internal_energy: constant
        * (ideal_enthalpy + temperature * (products.temperature - one)),
      specific_enthalpy: constant * (ideal_enthalpy
        + temperature * products.enthalpy_departure()),
      specific_entropy: constant
        * (ideal_entropy + products.temperature - products.value),
      isochoric_heat_capacity: constant * isochoric,
      isobaric_heat_capacity: constant * isobaric,
      speed_of_sound:
        (isobaric / isochoric * pressure_density_derivative).square_root(),
      pressure_density_derivative,
      pressure_temperature_derivative:
        molar_density * molar_constant * temperature_slope,
    }
  }

  /// The stable phase at a temperature and a pressure, and the molar density
  /// that bounds its search (note 7).
  fn stable_phase(&self, temperature: T, pressure: T)
    -> Result<(Phase, T), PropellantError<T>>
  {
    if temperature >= self.residual.critical_temperature()
    {
      let phase = Phase::Supercritical;
      return Ok((phase, self.bound(phase, temperature, pressure)?));
    }
    if pressure >= self.residual.critical_pressure()
    {
      let phase = Phase::Liquid;
      return Ok((phase, self.bound(phase, temperature, pressure)?));
    }
    if temperature > self.warmest.temperature
    {
      // The vapor pressure rises with temperature, so below that of the
      // warmest calculated state there is only vapor.
      return if pressure <= self.warmest.pressure
      {
        Ok((Phase::Vapor, self.warmest.vapor_molar_density))
      }
      else
      {
        Err(PropellantError::NearCriticalPoint { temperature, pressure })
      };
    }
    let (liquid, vapor) =
      self.residual.saturated_molar_densities(temperature)?;
    Ok(if pressure < self.residual.pressure(temperature, vapor)
    {
      (Phase::Vapor, vapor)
    }
    else
    {
      (Phase::Liquid, liquid)
    })
  }

  /// The molar density that a phase does not pass: the lowest of a liquid, the
  /// highest of a vapor, and where the search starts at the latest above the
  /// critical temperature.
  fn bound(&self, phase: Phase, temperature: T, pressure: T)
    -> Result<T, PropellantError<T>>
  {
    let residual = &self.residual;
    match phase
    {
      Phase::Supercritical => Ok(
        residual.dense_side_molar_density(residual.critical_temperature())),
      Phase::Liquid if pressure >= residual.critical_pressure() =>
        Ok(residual.dense_side_molar_density(temperature)),
      Phase::Liquid => Ok(residual.saturated_molar_densities(temperature)?.0),
      Phase::Vapor if temperature > self.warmest.temperature =>
        Ok(self.warmest.vapor_molar_density),
      Phase::Vapor => Ok(residual.saturated_molar_densities(temperature)?.1),
    }
  }

  /// The molar density of a phase at a temperature and a pressure. The
  /// pressure rises with density in every stable phase, so one root lies
  /// beyond the bound.
  fn molar_density(
    &self, phase: Phase, bound: T, temperature: T, pressure: T)
    -> Result<T, PropellantError<T>>
  {
    let excess = |density: T|
      self.residual.pressure(temperature, density) - pressure;
    let ideal = pressure / (self.residual.gas_constant() * temperature);
    let (mut lower, mut upper) = match phase
    {
      Phase::Liquid => (bound, bound),
      Phase::Vapor => (ideal.minimum(bound), bound),
      Phase::Supercritical => (ideal.minimum(bound), ideal.minimum(bound)),
    };
    let densest = self.residual.highest_molar_density();
    let step = T::from_f64(
      if phase == Phase::Liquid { LIQUID_STEP } else { GAS_STEP });
    let mut steps = 0;
    if phase != Phase::Liquid
    {
      while excess(lower) > T::zero()
      {
        if steps == MAXIMUM_DENSITY_STEPS
        {
          return Err(PropellantError::DidNotConverge);
        }
        upper = lower;
        lower = lower / step;
        steps += 1;
      }
    }
    if phase != Phase::Vapor
    {
      while excess(upper) < T::zero()
      {
        if steps == MAXIMUM_DENSITY_STEPS
        {
          return Err(PropellantError::DidNotConverge);
        }
        lower = upper;
        // never past the density where the pressure is infinite
        upper = (upper * step).minimum((upper + densest) / T::from_f64(2.0));
        steps += 1;
      }
    }
    if lower == upper
    {
      return Ok(lower);
    }
    increasing_root(excess, lower, upper, T::zero())
  }

  /// The state of a phase at a temperature and a pressure, given the bound of
  /// its density.
  fn state_of_phase(
    &self, phase: Phase, bound: T, temperature: T, pressure: T)
    -> Result<FluidState<T>, PropellantError<T>>
  {
    let density = self.molar_density(phase, bound, temperature, pressure)?;
    let state = self.homogeneous(phase, temperature, pressure, density);
    // The critical point of a fitted equation is not exactly the published
    // one, so close to it a root can lie on an unstable branch.
    if !(state.pressure_density_derivative > T::zero())
    {
      return Err(PropellantError::NearCriticalPoint {
        temperature, pressure });
    }
    Ok(state)
  }

  fn check_not_solid(&self, temperature: T, pressure: T)
    -> Result<(), PropellantError<T>>
  {
    let melting_pressure = self.melting_line.pressure(temperature);
    if pressure > melting_pressure
    {
      return Err(PropellantError::Solid {
        temperature, pressure, melting_pressure });
    }
    Ok(())
  }

  /// The state in which the enthalpy or the entropy equals `target` (note 9).
  /// The melting line is not looked at.
  fn equilibrium(&self, caloric: CaloricProperty, target: T, pressure: T)
    -> Result<EquilibriumState<T>, PropellantError<T>>
  {
    let property = |state: &FluidState<T>| caloric.of(state);
    check_pressure(pressure, self.limits.highest_pressure)?;
    let critical_temperature = self.residual.critical_temperature();
    // the phase is prescribed, so that rounding at the boiling point cannot
    // turn a liquid into a vapor
    let state = |cold_phase: Phase, temperature: T|
    {
      let phase = if temperature >= critical_temperature
      {
        Phase::Supercritical
      }
      else
      {
        cold_phase
      };
      let bound = self.bound(phase, temperature, pressure)?;
      self.state_of_phase(phase, bound, temperature, pressure)
    };
    let above_critical = pressure >= self.residual.critical_pressure();
    let boils = !above_critical && pressure > self.triple_pressure;
    let cold_end =
      if above_critical || boils { Phase::Liquid } else { Phase::Vapor };
    let hot_end = if above_critical { Phase::Liquid } else { Phase::Vapor };
    let (lowest, highest) =
      (self.limits.lowest_temperature, self.limits.highest_temperature);
    check_reach(
      target,
      property(&state(cold_end, lowest)?),
      property(&state(hot_end, highest)?))?;
    let (phase, lower, upper) = if !boils
    {
      (cold_end, lowest, highest)
    }
    else if pressure > self.warmest.pressure
    {
      // It boils between the warmest saturation that is calculated and the
      // critical temperature.
      let edge = self.warmest.temperature;
      if target <= property(&state(Phase::Liquid, edge)?)
      {
        (Phase::Liquid, lowest, edge)
      }
      else if target
        >= property(&state(Phase::Supercritical, critical_temperature)?)
      {
        (Phase::Supercritical, critical_temperature, highest)
      }
      else
      {
        return Err(PropellantError::NearCriticalPoint {
          temperature: critical_temperature, pressure });
      }
    }
    else
    {
      let saturation = self.saturation_at_pressure(pressure)?;
      let liquid = property(&saturation.liquid);
      let vapor = property(&saturation.vapor);
      if target < liquid
      {
        (Phase::Liquid, lowest, saturation.temperature)
      }
      else if target > vapor
      {
        (Phase::Vapor, saturation.temperature, highest)
      }
      else
      {
        return Ok(EquilibriumState::TwoPhase {
          saturation,
          vapor_quality: (target - liquid) / (vapor - liquid),
        });
      }
    };
    let temperature = temperature_of(
      target, lower, upper,
      |temperature| Ok(property(&state(phase, temperature)?)))?;
    let found = state(phase, temperature)?;
    // Between the published critical point and the one of the equation the
    // isobar still jumps, and the search ends at the jump.
    let tolerance = T::from_f64(INVERSION_TOLERANCE)
      .maximum(T::from_f64(INVERSION_ROUNDING) * T::machine_epsilon());
    let gas_constant = self.residual.gas_constant() / self.molar_mass;
    if !((property(&found) - target).absolute_value()
      <= tolerance * caloric.unit(gas_constant, temperature))
    {
      return Err(PropellantError::NearCriticalPoint {
        temperature, pressure });
    }
    Ok(EquilibriumState::SinglePhase(found))
  }
}

impl<T: RealField, R: ResidualHelmholtz<T>> Propellant<T>
  for HelmholtzFluid<T, R>
{
  fn state(&self, temperature: T, pressure: T)
    -> Result<FluidState<T>, PropellantError<T>>
  {
    let limits = &self.limits;
    check_range(
      temperature, pressure, limits.lowest_temperature,
      limits.highest_temperature, limits.highest_pressure)?;
    self.check_not_solid(temperature, pressure)?;
    let (phase, bound) = self.stable_phase(temperature, pressure)?;
    self.state_of_phase(phase, bound, temperature, pressure)
  }

  fn state_at_enthalpy(&self, specific_enthalpy: T, pressure: T)
    -> Result<EquilibriumState<T>, PropellantError<T>>
  {
    let state = self.equilibrium(
      CaloricProperty::Enthalpy, specific_enthalpy, pressure)?;
    self.check_not_solid(state.temperature(), pressure)?;
    Ok(state)
  }

  fn state_at_entropy(&self, specific_entropy: T, pressure: T)
    -> Result<EquilibriumState<T>, PropellantError<T>>
  {
    let state = self.equilibrium(
      CaloricProperty::Entropy, specific_entropy, pressure)?;
    self.check_not_solid(state.temperature(), pressure)?;
    Ok(state)
  }

  fn isentropic_enthalpy(&self, specific_entropy: T, pressure: T)
    -> Result<T, PropellantError<T>>
  {
    let state = self.equilibrium(
      CaloricProperty::Entropy, specific_entropy, pressure)?;
    Ok(state.specific_enthalpy())
  }

  fn vapor_pressure(&self, temperature: T) -> Result<T, PropellantError<T>>
  {
    let (lowest, highest) =
      (self.limits.lowest_temperature, self.warmest.temperature);
    if !(temperature >= lowest) || !(temperature <= highest)
    {
      return Err(PropellantError::TemperatureOutOfRange {
        temperature, lowest, highest });
    }
    let (_, vapor) = self.residual.saturated_molar_densities(temperature)?;
    Ok(self.residual.pressure(temperature, vapor))
  }

  fn transport_properties(&self, state: &FluidState<T>)
    -> TransportProperties<T>
  {
    self.transport.properties(
      &self.residual, &self.ideal_gas, self.molar_mass, state)
  }
}
