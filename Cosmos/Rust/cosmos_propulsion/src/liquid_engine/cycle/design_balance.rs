//! The balance of an engine whose turbine temperatures are given.
//!
//! The unknowns are the logarithms of the mixture ratio and the inlet pressure
//! of each turbine's gas: four for full flow, two for one preburner, one for an
//! expander. For a gas generator they are the mixture ratio and the share of
//! the propellant it burns. The equations are the turbine temperatures and the
//! powers of the shafts. All other pressures follow from the losses, all flows
//! from mass balances. Derivation: `documents/derivations/EngineCycles.md`
//! section 6. C++ twin: `Cycle/DesignBalance.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::root_finding::newton_system::{
  solve_system, NewtonScales, NewtonSettings, NewtonSolution};

use super::super::thermochemistry::SolutionStatus;
use super::super::thermochemistry::species::{
  Species, ATOMIC_MASSES, CARBON, HYDROGEN, OXYGEN, UNIVERSAL_GAS_CONSTANT};
use super::engine::{
  Cycle, Engine, EngineState, OperatingPoint, Performance, TurbinePoint};
use super::highest_pressure;
use super::propellant_feed::{
  ideal_gas, PropellantFeed, DATUM_TEMPERATURE};
use super::shaft_limit::ClosedShaft;
use super::{positive, CycleError, Drive};

/// Largest relative error of a temperature or a shaft power that ends the
/// iteration. Chosen: a hundred times what the inner solvers leave.
const RESIDUAL_TOLERANCE: f64 = 1.0e-10;

/// Newton step in the logarithm of an unknown that ends the iteration; its
/// square is the error left.
const STEP_TOLERANCE: f64 = 1.0e-7;

const MAXIMUM_ITERATIONS: usize = 30;

/// A demand on a pump may be smaller than the other one by this share and still
/// count as the larger: the error that the residual tolerance leaves in a
/// pressure.
const DEMAND_TOLERANCE: f64 = 1.0e-8;

/// Turbine inlet over outlet pressure that the estimate for the heated fuel
/// starts from. Chosen, inside Humble's 1.5 to 2.0 (p. 213).
const FIRST_PRESSURE_RATIO: f64 = 1.6;

/// Factor by which an estimated mixture ratio of fuel-rich gas grows while that
/// gas is colder than the data. Chosen: small enough not to pass the warm gas.
const ENRICHMENT_STEP: f64 = 1.25;

/// The equations of one engine at an assigned chamber pressure, or with the
/// chamber pressure among the unknowns.
pub(super) struct DesignEquations<'e, 'a, T: RealField>
{
  engine: &'e Engine<'a, T>,
}

/// Which burner of a full-flow engine sets the pressure behind each pump. Both
/// pumps cannot be set by the burner of the other one: the fuel pump also feeds
/// the jacket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Loads
{
  /// Each pump is set by the burner whose gas drives it.
  Own,
  /// Both by the fuel-rich burner.
  ByFuelRich,
  /// Both by the oxidizer-rich burner.
  ByOxidizerRich,
}

/// What a gas gives per kilogram, for the estimates.
struct GasEstimate<T>
{
  /// c_p T, J/kg
  thermal_enthalpy: T,
  /// R / c_p
  exponent: T,
}

/// Of one kilogram of fuel.
struct CompleteCombustion<T>
{
  /// Heat released at the datum, J.
  heat: T,
  /// Oxygen taken, kg.
  oxygen: T,
  /// To warm the products from the datum, J.
  product_rise: T,
}

impl<'e, 'a, T: RealField> DesignEquations<'e, 'a, T>
{
  pub(super) fn new(engine: &'e Engine<'a, T>) -> Self { Self { engine } }

  pub(super) fn engine(&self) -> &'e Engine<'a, T> { self.engine }

  /// How many unknowns there are beside the chamber pressure.
  pub(super) fn unknown_count(&self) -> usize
  {
    match self.engine.specification().cycle
    {
      Cycle::PressureFed => 0,
      Cycle::Expander { .. } => 1,
      Cycle::GasGenerator { .. } | Cycle::OxidizerRichStaged { .. }
        | Cycle::FuelRichStaged { .. } => 2,
      Cycle::FullFlow { .. } => 4,
    }
  }

  /// The logarithms of the turbine inlet pressures among the unknowns.
  pub(super) fn pressure_unknowns(&self) -> &'static [usize]
  {
    match self.engine.specification().cycle
    {
      Cycle::PressureFed | Cycle::GasGenerator { .. } => &[],
      Cycle::Expander { .. } => &[0],
      Cycle::OxidizerRichStaged { .. } | Cycle::FuelRichStaged { .. } => &[1],
      Cycle::FullFlow { .. } => &[2, 3],
    }
  }

  /// Inlet pressure of the oxidizer-rich turbine at which the two burners of a
  /// full-flow engine ask the pump of `drive` for the same pressure, Pa.
  pub(super) fn equal_demand(&self, drive: Drive, fuel_rich: T) -> T
  {
    let losses = &self.engine.specification().pressure_losses;
    match drive
    {
      Drive::OxidizerRich => fuel_rich,
      _ => losses.preburner_injector.outlet_pressure(
        losses.jacket.inlet_pressure(
          losses.preburner_injector.inlet_pressure(fuel_rich))),
    }
  }

  /// Behind the turbines of a closed cycle, Pa.
  pub(super) fn turbine_outlet_pressure(&self, chamber_pressure: T) -> T
  {
    self.engine.specification().pressure_losses
      .gas_injector_inlet(chamber_pressure)
  }

  /// The burners that set the pressures behind the pumps at these unknowns, or
  /// `None` for a cycle where that is no question.
  pub(super) fn loads(&self, unknowns: &[T]) -> Option<Loads>
  {
    if !matches!(self.engine.specification().cycle, Cycle::FullFlow { .. })
    {
      return None;
    }
    let oxidizer_rich = unknowns[2].exponential();
    let fuel_rich = unknowns[3].exponential();
    Some(if oxidizer_rich < fuel_rich
    {
      Loads::ByFuelRich
    }
    else if oxidizer_rich > self.equal_demand(Drive::FuelRich, fuel_rich)
    {
      Loads::ByOxidizerRich
    }
    else
    {
      Loads::Own
    })
  }

  /// The operating point of one kilogram per second.
  pub(super) fn point(&self, chamber_pressure: T, unknowns: &[T])
    -> OperatingPoint<T>
  {
    self.point_with(self.loads(unknowns), chamber_pressure, unknowns)
  }

  /// The same with given `loads`, whether or not they are the larger ones.
  pub(super) fn point_with(
    &self, loads: Option<Loads>, chamber_pressure: T, unknowns: &[T])
    -> OperatingPoint<T>
  {
    let given = self.engine.specification();
    let losses = &given.pressure_losses;
    let outlet_pressure = self.turbine_outlet_pressure(chamber_pressure);
    let to_liquid_injector = losses.liquid_injector_inlet(chamber_pressure);
    let turbine = |mixture_ratio: T, inlet_pressure: T| Some(TurbinePoint {
      mixture_ratio, inlet_pressure, outlet_pressure });
    let mut point = OperatingPoint {
      mass_flow: T::one(),
      chamber_pressure,
      mixture_ratio: given.mixture_ratio,
      oxidizer_rich: None,
      fuel_rich: None,
      generator_fraction: T::zero(),
      oxidizer_discharge_pressure:
        losses.line.inlet_pressure(to_liquid_injector),
      fuel_discharge_pressure:
        losses.discharge_through_jacket(to_liquid_injector),
      kick_discharge_pressure: T::zero(),
    };
    match given.cycle
    {
      Cycle::PressureFed => {}
      Cycle::GasGenerator {
        turbine_pressure_ratio, generator_pressure_ratio, .. } =>
      {
        let pressure = generator_pressure_ratio * chamber_pressure;
        point.fuel_rich = Some(TurbinePoint {
          mixture_ratio: unknowns[0].exponential(),
          inlet_pressure: pressure,
          outlet_pressure: pressure / turbine_pressure_ratio,
        });
        point.generator_fraction = unknowns[1].exponential();
        let to_generator = losses.discharge_to_burner(pressure);
        point.oxidizer_discharge_pressure =
          point.oxidizer_discharge_pressure.maximum(to_generator);
        point.fuel_discharge_pressure =
          point.fuel_discharge_pressure.maximum(to_generator);
      }
      Cycle::Expander { .. } =>
      {
        let pressure = unknowns[0].exponential();
        point.fuel_rich = turbine(T::zero(), pressure);
        point.fuel_discharge_pressure =
          losses.discharge_through_jacket(pressure);
      }
      Cycle::OxidizerRichStaged { .. } =>
      {
        let pressure = unknowns[1].exponential();
        point.oxidizer_rich = turbine(unknowns[0].exponential(), pressure);
        point.oxidizer_discharge_pressure =
          losses.discharge_to_burner(pressure);
        point.kick_discharge_pressure = losses.discharge_to_burner(pressure);
      }
      Cycle::FuelRichStaged { .. } =>
      {
        let pressure = unknowns[1].exponential();
        point.fuel_rich = turbine(unknowns[0].exponential(), pressure);
        point.fuel_discharge_pressure = losses.discharge_through_jacket(
          losses.preburner_injector.inlet_pressure(pressure));
        point.kick_discharge_pressure = losses.discharge_to_burner(pressure);
      }
      Cycle::FullFlow { .. } =>
      {
        let oxidizer_rich = unknowns[2].exponential();
        let fuel_rich = unknowns[3].exponential();
        point.oxidizer_rich =
          turbine(unknowns[0].exponential(), oxidizer_rich);
        point.fuel_rich = turbine(unknowns[1].exponential(), fuel_rich);
        // each pump feeds both burners and meets the larger demand
        point.oxidizer_discharge_pressure = losses.discharge_to_burner(
          if loads == Some(Loads::ByFuelRich) { fuel_rich }
          else { oxidizer_rich });
        point.fuel_discharge_pressure =
          if loads == Some(Loads::ByOxidizerRich)
          {
            losses.discharge_to_burner(oxidizer_rich)
          }
          else
          {
            losses.discharge_through_jacket(
              losses.preburner_injector.inlet_pressure(fuel_rich))
          };
      }
    }
    point
  }

  /// Relative errors of turbine temperatures and shaft powers.
  pub(super) fn residuals(&self, state: &EngineState<T>) -> Vec<T>
  {
    let error = |turbine: &Option<super::engine::TurbineDuty<T>>, limit: T|
      turbine.map_or(T::from_f64(f64::NAN), |turbine|
        turbine.inlet.temperature / limit - T::one());
    let shafts = state.turbines().map(|turbine| turbine.surplus());
    let mut residuals = match self.engine.specification().cycle
    {
      Cycle::PressureFed | Cycle::Expander { .. } => vec![],
      Cycle::GasGenerator { gas_temperature, .. }
        | Cycle::FuelRichStaged { gas_temperature } =>
        vec![error(&state.fuel_rich, gas_temperature)],
      Cycle::OxidizerRichStaged { gas_temperature } =>
        vec![error(&state.oxidizer_rich, gas_temperature)],
      Cycle::FullFlow { oxidizer_rich_temperature, fuel_rich_temperature } =>
        vec![
          error(&state.oxidizer_rich, oxidizer_rich_temperature),
          error(&state.fuel_rich, fuel_rich_temperature)],
    };
    residuals.extend(shafts);
    residuals
  }

  /// The balance from `start`. `design` makes the chamber pressure and the
  /// unknowns of the balance from those of the iteration, `more` is one more
  /// equation.
  ///
  /// The larger of two demands gives the equations corners, on which Newton's
  /// method can get stuck. So the burners that set the demands are chosen
  /// first, as they are at the start, which leaves smooth equations. If the
  /// solution says that it is other ones, the balance is solved with those.
  pub(super) fn solve<P, R>(&self, start: &[T], design: P, more: R)
    -> Result<(NewtonSolution<T>, EngineState<T>), CycleError<T>>
  where
    P: Fn(&[T]) -> (T, Vec<T>),
    R: Fn(&[T]) -> Option<T>,
  {
    let Some(mut loads) = self.loads(&design(start).1) else
    {
      return self.solve_with(None, start, &design, &more);
    };
    let mut tried = vec![];
    loop
    {
      let found = self.solve_with(Some(loads), start, &design, &more)?;
      let (chamber_pressure, unknowns) = design(&found.0.unknowns);
      let larger = self.point(chamber_pressure, &unknowns);
      let is_enough = |chosen: T, larger: T|
        chosen >= larger * (T::one() - T::from_f64(DEMAND_TOLERANCE));
      let point = &found.1.point;
      if is_enough(point.oxidizer_discharge_pressure,
          larger.oxidizer_discharge_pressure)
        && is_enough(
          point.fuel_discharge_pressure, larger.fuel_discharge_pressure)
      {
        return Ok(found);
      }
      tried.push(loads);
      match self.loads(&unknowns)
      {
        Some(next) if !tried.contains(&next) => loads = next,
        _ => return Err(CycleError::NoConsistentDemand),
      }
    }
  }

  /// Newton's method from `start` with given loads. A state that a part
  /// refuses is a point the iteration may not enter; the last refusal is
  /// reported if it fails.
  pub(super) fn solve_with<P, R>(
    &self, loads: Option<Loads>, start: &[T], design: &P, more: &R)
    -> Result<(NewtonSolution<T>, EngineState<T>), CycleError<T>>
  where
    P: Fn(&[T]) -> (T, Vec<T>),
    R: Fn(&[T]) -> Option<T>,
  {
    let point = |values: &[T]|
    {
      let (chamber_pressure, unknowns) = design(values);
      self.point_with(loads, chamber_pressure, &unknowns)
    };
    let mut refusal = None;
    let count = start.len();
    let scales =
      NewtonScales::new(vec![T::one(); count], vec![T::one(); count])?;
    let settings = NewtonSettings::new(
      T::from_f64(RESIDUAL_TOLERANCE), T::from_f64(STEP_TOLERANCE),
      MAXIMUM_ITERATIONS)?;
    let solution = solve_system(
      |unknowns: &[T]| match self.engine.evaluate(&point(unknowns))
      {
        Ok(state) =>
        {
          let mut residuals = self.residuals(&state);
          residuals.extend(more(unknowns));
          residuals
        }
        Err(error) =>
        {
          refusal = Some(error);
          vec![T::from_f64(f64::NAN); count]
        }
      },
      start, &scales, &settings);
    match solution
    {
      Ok(solution) =>
      {
        let state = self.engine.evaluate(&point(&solution.unknowns))?;
        Ok((solution, state))
      }
      Err(error) => Err(refusal.unwrap_or(CycleError::Newton(error))),
    }
  }

  pub(super) fn solve_at(&self, chamber_pressure: T, start: &[T])
    -> Result<(NewtonSolution<T>, EngineState<T>), CycleError<T>>
  {
    self.solve(
      start, |unknowns| (chamber_pressure, unknowns.to_vec()), |_| None)
  }

  /// The enthalpy of a kilogram of gas at `temperature` less that at the
  /// datum, J/kg.
  fn gas_enthalpy_rise(&self, species: Species, temperature: T)
    -> Result<T, CycleError<T>>
  {
    let datum = ideal_gas(species, T::from_f64(DATUM_TEMPERATURE))?;
    Ok(ideal_gas(species, temperature)?.specific_enthalpy()
      - datum.specific_enthalpy())
  }

  fn gas_estimate(&self, species: Species, temperature: T)
    -> Result<GasEstimate<T>, CycleError<T>>
  {
    let one = T::one();
    let heat_capacity = (self.gas_enthalpy_rise(species, temperature + one)?
      - self.gas_enthalpy_rise(species, temperature - one)?)
      / T::from_f64(2.0);
    let constant = T::from_f64(UNIVERSAL_GAS_CONSTANT)
      / self.engine.specification().table.molar_mass(species.index());
    Ok(GasEstimate {
      thermal_enthalpy: heat_capacity * temperature,
      exponent: constant / heat_capacity,
    })
  }

  /// Complete combustion of a kilogram of fuel, with products that leave at
  /// `temperature`.
  fn complete_combustion(&self, temperature: T)
    -> Result<CompleteCombustion<T>, CycleError<T>>
  {
    let given = self.engine.specification();
    let atoms = given.fuel.datum().element_amounts();
    let water = atoms[HYDROGEN] / T::from_f64(2.0);
    let mut heat = given.fuel.datum().specific_enthalpy();
    let mut product_rise = T::zero();
    for (species, moles) in
      [(Species::CarbonDioxide, atoms[CARBON]), (Species::Water, water)]
    {
      let mass = moles * given.table.molar_mass(species.index());
      let formation = ideal_gas(species, T::from_f64(DATUM_TEMPERATURE))?
        .specific_enthalpy();
      heat = heat - mass * formation;
      product_rise =
        product_rise + mass * self.gas_enthalpy_rise(species, temperature)?;
    }
    let oxygen = (T::from_f64(2.0) * atoms[CARBON] + water)
      * T::from_f64(ATOMIC_MASSES[OXYGEN]);
    Ok(CompleteCombustion { heat, oxygen, product_rise })
  }

  /// Mixture ratio at which the products of all fuel and the excess oxygen
  /// leave at `temperature`.
  fn oxidizer_rich_ratio(&self, temperature: T) -> Result<T, CycleError<T>>
  {
    let given = self.engine.specification();
    let burnt = self.complete_combustion(temperature)?;
    let rise = self.gas_enthalpy_rise(Species::Oxygen, temperature)?;
    let ratio = (burnt.heat + given.fuel.tank().specific_enthalpy
      - burnt.product_rise + burnt.oxygen * rise)
      / (rise - given.oxidizer.tank().specific_enthalpy);
    positive("estimated oxidizer-rich mixture ratio", ratio)
  }

  /// The gas that stands for unburnt fuel in the estimates: methane for a fuel
  /// that is not in the table.
  fn fuel_gas(&self) -> Species
  {
    self.engine.specification().fuel.species().unwrap_or(Species::Methane)
  }

  /// Mixture ratio at which the products of all oxygen and the excess fuel,
  /// which has taken up `added` J/kg before, leave at `temperature`.
  fn fuel_rich_ratio(&self, temperature: T, added: T)
    -> Result<T, CycleError<T>>
  {
    let given = self.engine.specification();
    let burnt = self.complete_combustion(temperature)?;
    let rise = self.gas_enthalpy_rise(self.fuel_gas(), temperature)?;
    let ratio = (rise - given.fuel.tank().specific_enthalpy - added)
      / ((burnt.heat - burnt.product_rise + rise) / burnt.oxygen
        + given.oxidizer.tank().specific_enthalpy);
    positive("estimated fuel-rich mixture ratio", ratio)
  }

  /// Power of an incompressible pump over its mass flow, J/kg.
  fn pump_work(feed: &PropellantFeed<'a, T>, pressure: T, efficiency: T) -> T
  {
    (pressure - feed.tank().pressure) / (feed.tank().density * efficiency)
  }

  /// Turbine inlet pressure from the closed form for constant properties. The
  /// pump work is `slope` times the pressure ratio less `offset`, per kilogram
  /// of turbine gas.
  fn inlet_pressure(
    outlet_pressure: T, gas: &GasEstimate<T>, efficiency: T, slope: T,
    offset: T) -> Result<T, CycleError<T>>
  {
    let largest = gas.thermal_enthalpy * efficiency;
    let shaft = ClosedShaft::new(gas.exponent, offset / largest)?;
    let limit = shaft.pressure_ratio_at_limit();
    let ratio = shaft.pressure_ratio(slope / largest)?.unwrap_or(limit);
    Ok(outlet_pressure * ratio)
  }

  /// The hand calculation, with more oxygen in the fuel-rich burner while its
  /// gas is colder than the data. That happens with kerosene: it breaks up when
  /// it is heated, which takes far more heat than the estimate counts.
  pub(super) fn start(&self, chamber_pressure: T)
    -> Result<Vec<T>, CycleError<T>>
  {
    let first = self.estimate(chamber_pressure)?;
    let place = match self.engine.specification().cycle
    {
      Cycle::GasGenerator { .. } | Cycle::FuelRichStaged { .. } => 0,
      Cycle::FullFlow { .. } => 1,
      _ => return Ok(first),
    };
    let highest = self.engine.specification().mixture_ratio.natural_logarithm();
    let mut start = first.clone();
    while start[place] < highest
    {
      let is_too_cold =
        match self.engine.evaluate(&self.point(chamber_pressure, &start))
        {
          Err(CycleError::Thermochemistry { status, .. }) =>
            status == SolutionStatus::TemperatureBelowRange,
          Err(CycleError::TurbineGasTemperature {
            temperature, lowest, .. }) => temperature <= lowest,
          _ => false,
        };
      if !is_too_cold
      {
        return Ok(start);
      }
      start[place] =
        start[place] + T::from_f64(ENRICHMENT_STEP).natural_logarithm();
    }
    Ok(first)
  }

  /// A start that can be calculated by hand (note, section 6): heat balances
  /// of the burners and the closed form of each shaft.
  fn estimate(&self, chamber_pressure: T)
    -> Result<Vec<T>, CycleError<T>>
  {
    let given = self.engine.specification();
    let losses = &given.pressure_losses;
    let efficiencies = &given.efficiencies;
    let one = T::one();
    let ratio = given.mixture_ratio;
    let (oxidizer, fuel) = (ratio / (one + ratio), one / (one + ratio));
    let outlet = self.turbine_outlet_pressure(chamber_pressure);
    let heat = given.jacket_heat.at(chamber_pressure) / fuel;
    let oxidizer_work = |pressure: T|
      Self::pump_work(&given.oxidizer, pressure, efficiencies.oxidizer_pump);
    let fuel_work = |pressure: T|
      Self::pump_work(&given.fuel, pressure, efficiencies.fuel_pump);
    // pump work that grows with the turbine pressure ratio, and the rest
    let split = |work_at: &dyn Fn(T) -> T|
    {
      let (at_one, at_two) = (work_at(one), work_at(T::from_f64(2.0)));
      (at_two - at_one, at_two - at_one - at_one)
    };
    let burner = |ratio: T| losses.discharge_to_burner(ratio * outlet);
    let through_jacket = |ratio: T| losses.discharge_through_jacket(
      losses.preburner_injector.inlet_pressure(ratio * outlet));
    // the main injector is fed by a pump whose pressure is fixed
    let ground = self.point(chamber_pressure, &[one; 4]);
    match given.cycle
    {
      Cycle::PressureFed => Ok(vec![]),
      Cycle::OxidizerRichStaged { gas_temperature } =>
      {
        let gas_ratio = self.oxidizer_rich_ratio(gas_temperature)?;
        let gas = self.gas_estimate(Species::Oxygen, gas_temperature)?;
        let flow = oxidizer * (one + one / gas_ratio);
        let fixed = fuel * fuel_work(ground.fuel_discharge_pressure);
        let (slope, offset) = split(&|pi| (oxidizer
          * oxidizer_work(burner(pi)) + fixed) / flow);
        let pressure = Self::inlet_pressure(
          outlet, &gas, efficiencies.oxidizer_rich_turbine, slope, offset)?;
        Ok(vec![gas_ratio.natural_logarithm(), pressure.natural_logarithm()])
      }
      Cycle::FuelRichStaged { gas_temperature } =>
      {
        let gas_ratio = self.fuel_rich_ratio(gas_temperature, heat)?;
        let gas = self.gas_estimate(self.fuel_gas(), gas_temperature)?;
        let flow = fuel * (one + gas_ratio);
        let fixed =
          oxidizer * oxidizer_work(ground.oxidizer_discharge_pressure);
        let (slope, offset) = split(&|pi|
          (fuel * fuel_work(through_jacket(pi)) + fixed) / flow);
        let pressure = Self::inlet_pressure(
          outlet, &gas, efficiencies.fuel_rich_turbine, slope, offset)?;
        Ok(vec![gas_ratio.natural_logarithm(), pressure.natural_logarithm()])
      }
      Cycle::FullFlow { oxidizer_rich_temperature, fuel_rich_temperature } =>
      {
        let rich = self.oxidizer_rich_ratio(oxidizer_rich_temperature)?;
        let lean = self.fuel_rich_ratio(fuel_rich_temperature, heat)?;
        let oxidizer_gas =
          self.gas_estimate(Species::Oxygen, oxidizer_rich_temperature)?;
        let fuel_gas =
          self.gas_estimate(self.fuel_gas(), fuel_rich_temperature)?;
        let (slope, offset) = split(&|pi| oxidizer_work(burner(pi)));
        let oxidizer_rich = Self::inlet_pressure(
          outlet, &oxidizer_gas, efficiencies.oxidizer_rich_turbine, slope,
          offset)?;
        let (slope, offset) = split(&|pi| fuel_work(through_jacket(pi)));
        let gas_per_fuel = one + lean;
        let fuel_rich = Self::inlet_pressure(
          outlet, &fuel_gas, efficiencies.fuel_rich_turbine,
          slope / gas_per_fuel, offset / gas_per_fuel)?;
        Ok([rich, lean, oxidizer_rich, fuel_rich]
          .iter().map(|value| value.natural_logarithm()).collect())
      }
      Cycle::Expander { .. } =>
      {
        let first = T::from_f64(FIRST_PRESSURE_RATIO);
        let discharge = |ratio: T|
          losses.discharge_through_jacket(ratio * outlet);
        let enthalpy = given.fuel.tank().specific_enthalpy
          + fuel_work(discharge(first)) + heat;
        let state = given.fuel.fluid()
          .state_at_enthalpy(enthalpy, first * outlet)
          .and_then(|state| state.single_phase())
          .map_err(|error| CycleError::Propellant {
            place: "turbine of the heated fuel", error })?;
        let gas = GasEstimate {
          thermal_enthalpy: state.isobaric_heat_capacity * state.temperature,
          exponent: state.pressure / (state.density * state.temperature
            * state.isobaric_heat_capacity),
        };
        let fixed =
          oxidizer * oxidizer_work(ground.oxidizer_discharge_pressure);
        let (slope, offset) = split(&|pi|
          (fuel * fuel_work(discharge(pi)) + fixed) / fuel);
        let pressure = Self::inlet_pressure(
          outlet, &gas, efficiencies.fuel_rich_turbine, slope, offset)?;
        Ok(vec![pressure.natural_logarithm()])
      }
      Cycle::GasGenerator { gas_temperature, turbine_pressure_ratio, .. } =>
      {
        // names the reason if a pump cannot do what the pressures ask for
        given.oxidizer.pump(one, ground.oxidizer_discharge_pressure, one)?;
        given.fuel.pump(one, ground.fuel_discharge_pressure, one)?;
        let gas_ratio = self.fuel_rich_ratio(gas_temperature, T::zero())?;
        let gas = self.gas_estimate(self.fuel_gas(), gas_temperature)?;
        let work = efficiencies.fuel_rich_turbine * gas.thermal_enthalpy
          * (one - turbine_pressure_ratio.power(-gas.exponent));
        let share = (oxidizer
          * oxidizer_work(ground.oxidizer_discharge_pressure)
          + fuel * fuel_work(ground.fuel_discharge_pressure)) / work;
        Ok(vec![gas_ratio.natural_logarithm(), share.natural_logarithm()])
      }
    }
  }
}

/// The pressures that the tanks of a pressure-fed engine need, oxidizer and
/// fuel, Pa (Humble Eq. 5.24, without the head of the liquid and the dynamic
/// pressure in the line).
pub fn required_tank_pressures<T: RealField>(
  engine: &Engine<'_, T>, chamber_pressure: T) -> (T, T)
{
  let point =
    DesignEquations::new(engine).point(chamber_pressure, &[T::one(); 4]);
  (point.oxidizer_discharge_pressure, point.fuel_discharge_pressure)
}

/// The balanced engine at a chamber pressure in Pa, for a total mass flow of
/// 1 kg/s. All flows and powers are proportional to the mass flow, see
/// [`sized_for_thrust`].
///
/// Of the two solutions of a closed cycle it is the one with the lower
/// turbine pressure ratios. The error is `PowerLimit` if there is none.
///
/// Use `f64`: with `f32` the equations do not close to the tolerance and the
/// answer is [`CycleError::Newton`].
pub fn design_balance<T: RealField>(
  engine: &Engine<'_, T>, chamber_pressure: T)
  -> Result<EngineState<T>, CycleError<T>>
{
  positive("chamber pressure", chamber_pressure)?;
  let equations = DesignEquations::new(engine);
  if equations.unknown_count() == 0
  {
    let state = engine.evaluate(&equations.point(chamber_pressure, &[]))?;
    let given = engine.specification();
    let (oxidizer, fuel) = required_tank_pressures(engine, chamber_pressure);
    for (name, needed, feed) in [
      ("pressure in the oxidizer tank", oxidizer, &given.oxidizer),
      ("pressure in the fuel tank", fuel, &given.fuel)]
    {
      if needed > feed.tank().pressure
      {
        return Err(CycleError::InvalidInput {
          name, value: feed.tank().pressure });
      }
    }
    return Ok(state);
  }
  let direct = equations.start(chamber_pressure)
    .and_then(|start| equations.solve_at(chamber_pressure, &start));
  match direct
  {
    Ok((_, state)) if equations.pressure_unknowns().is_empty() => Ok(state),
    Err(error) if equations.pressure_unknowns().is_empty() => Err(error),
    // Newton may have landed on the other solution, where a higher pressure
    // ratio goes with a lower chamber pressure
    Ok((solution, state)) if highest_pressure::chamber_pressure_slope(
      &equations, chamber_pressure, &solution.unknowns)? > T::zero() =>
      Ok(state),
    _ => highest_pressure::follow_to(&equations, chamber_pressure),
  }
}

/// The engine and its nozzles for a `thrust` in N against `ambient_pressure`
/// in Pa, from a balance at any mass flow.
pub fn sized_for_thrust<T: RealField>(
  engine: &Engine<'_, T>,
  state: &EngineState<T>,
  thrust: T,
  ambient_pressure: T)
  -> Result<(EngineState<T>, Performance<T>), CycleError<T>>
{
  positive("thrust", thrust)?;
  let unit = engine.performance(state)?;
  let factor = thrust / unit.thrust(ambient_pressure);
  positive("thrust against the ambient pressure", factor)?;
  let mut point = state.point;
  point.mass_flow = point.mass_flow * factor;
  let state = engine.evaluate(&point)?;
  let performance = engine.performance(&state)?;
  Ok((state, performance))
}
