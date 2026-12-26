//! An engine and its state at one operating point.
//!
//! [`Engine::evaluate`] goes once through the parts, from the tanks to the
//! thrust chamber, and needs no iteration between them: the operating point
//! holds every pressure and the mixture ratio of every burner. What is left
//! open is whether the turbines drive their pumps, [`TurbineDuty::surplus`].
//! Derivation: `documents/derivations/EngineCycles.md` sections 3 to 6. C++
//! twin: `Cycle/Engine.h`.

use cosmos_numerical::field::RealField;

use super::super::nozzle::performance::{
  characteristic_velocity, NozzleExpansion};
use super::super::thermochemistry::equilibrium::CarbonPhase;
use super::super::thermochemistry::reactants::PropellantStream;
use super::super::thermochemistry::rocket_performance::{
  rocket_performance, ExpansionChemistry, NozzleExit, STANDARD_GRAVITY};
use super::super::thermochemistry::species::ThermodynamicTable;
use super::components::{Efficiencies, JacketHeat, PressureLosses};
use super::propellant_feed::{PropellantFeed, PumpDuty};
use super::turbine_gas::{burn, GasModel, GasPoint};
use super::{fraction, not_negative, positive, CycleError, Drive};

/// Which way the propellants take. Temperatures are those at the turbine
/// inlet, K.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cycle<T>
{
  /// No pumps: the tanks are under pressure.
  PressureFed,
  /// Fuel-rich gas drives both pumps and leaves through its own nozzle.
  GasGenerator
  {
    gas_temperature: T,
    /// Inlet over outlet pressure of the turbine, above 1.
    turbine_pressure_ratio: T,
    /// Generator pressure over chamber pressure.
    generator_pressure_ratio: T,
    /// Exit over throat area of the exhaust nozzle.
    exhaust_area_ratio: T,
    /// Delivered over ideal exhaust velocity of that nozzle.
    exhaust_efficiency: T,
  },
  /// All fuel is heated in the jacket and drives both pumps.
  Expander
  {
    highest_temperature: T,
    /// Share of the fuel that goes around the turbine.
    bypass_fraction: T,
  },
  /// All oxidizer and little fuel burn before the turbine; one shaft.
  OxidizerRichStaged { gas_temperature: T },
  /// All fuel and little oxidizer burn before the turbine; one shaft.
  FuelRichStaged { gas_temperature: T },
  /// Oxidizer-rich gas drives the oxidizer pump and fuel-rich gas the fuel
  /// pump. All propellant passes a turbine.
  FullFlow { oxidizer_rich_temperature: T, fuel_rich_temperature: T },
}

/// The main nozzle and what it loses against ideal shifting expansion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MainNozzle<T>
{
  /// Exit over throat area, at least 1.
  pub area_ratio: T,
  /// Delivered over ideal characteristic velocity, (0, 1].
  pub characteristic_velocity_efficiency: T,
  /// Delivered over ideal vacuum thrust coefficient, (0, 1].
  pub thrust_coefficient_efficiency: T,
}

/// Everything that defines an engine but its size and its chamber pressure.
#[derive(Clone, Copy)]
pub struct EngineSpecification<'a, T: RealField>
{
  pub table: &'a ThermodynamicTable<T>,
  pub oxidizer: PropellantFeed<'a, T>,
  pub fuel: PropellantFeed<'a, T>,
  /// Of the whole engine, oxidizer over fuel by mass.
  pub mixture_ratio: T,
  pub cycle: Cycle<T>,
  pub efficiencies: Efficiencies<T>,
  pub pressure_losses: PressureLosses<T>,
  pub jacket_heat: JacketHeat<T>,
  pub oxidizer_rich_gas: GasModel<'a, T>,
  pub fuel_rich_gas: GasModel<'a, T>,
  pub nozzle: MainNozzle<T>,
}

/// A validated engine.
#[derive(Clone, Copy)]
pub struct Engine<'a, T: RealField>
{
  specification: EngineSpecification<'a, T>,
}

/// The gas of one turbine at an operating point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurbinePoint<T>
{
  /// Of the gas, oxidizer over fuel; 0 for heated fuel.
  pub mixture_ratio: T,
  /// Pressure of the burner and of the turbine inlet, Pa.
  pub inlet_pressure: T,
  /// Pa
  pub outlet_pressure: T,
}

/// All that has to be known to go through the engine once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OperatingPoint<T>
{
  /// Of the whole engine, kg/s.
  pub mass_flow: T,
  /// Pa
  pub chamber_pressure: T,
  /// Of the whole engine.
  pub mixture_ratio: T,
  pub oxidizer_rich: Option<TurbinePoint<T>>,
  /// Of the fuel-rich preburner, the gas generator or the heated fuel.
  pub fuel_rich: Option<TurbinePoint<T>>,
  /// Flow of the gas generator over that of the engine; 0 without one.
  pub generator_fraction: T,
  /// Behind the oxidizer pump, Pa.
  pub oxidizer_discharge_pressure: T,
  /// Behind the fuel pump, Pa.
  pub fuel_discharge_pressure: T,
  /// Behind the kick pump of a staged combustion engine, Pa.
  pub kick_discharge_pressure: T,
}

/// Where the propellants go, kg/s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flows<T>
{
  pub oxidizer: T,
  pub fuel: T,
  pub oxidizer_to_oxidizer_rich: T,
  pub oxidizer_to_fuel_rich: T,
  pub oxidizer_to_chamber: T,
  pub fuel_to_oxidizer_rich: T,
  pub fuel_to_fuel_rich: T,
  pub fuel_to_chamber: T,
  /// The part of the fuel that cools the chamber first.
  pub jacket: T,
}

/// A turbine and its gas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurbineDuty<T>
{
  pub drive: Drive,
  /// Of the gas.
  pub mixture_ratio: T,
  /// Through the turbine, kg/s.
  pub mass_flow: T,
  pub inlet: GasPoint<T>,
  pub outlet: GasPoint<T>,
  /// What the pumps on its shaft take, W.
  pub pump_power: T,
}

impl<T: RealField> TurbineDuty<T>
{
  /// Shaft work per mass of gas, J/kg.
  pub fn specific_work(&self) -> T
  {
    self.inlet.specific_enthalpy - self.outlet.specific_enthalpy
  }

  /// W
  pub fn power(&self) -> T { self.mass_flow * self.specific_work() }

  /// Turbine over pump power, less one: zero in a steady state.
  pub fn surplus(&self) -> T { self.power() / self.pump_power - T::one() }

  /// Inlet over outlet pressure.
  pub fn pressure_ratio(&self) -> T
  {
    self.inlet.pressure / self.outlet.pressure
  }
}

/// What enters the thrust chamber.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChamberInflow<T>
{
  /// kg/s
  pub mass_flow: T,
  /// Oxidizer over fuel, by mass.
  pub mixture_ratio: T,
  /// J/kg after the walls have taken their heat, heats of formation included:
  /// the stagnation enthalpy in the nozzle.
  pub specific_enthalpy: T,
}

/// An engine at one operating point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineState<T>
{
  pub point: OperatingPoint<T>,
  pub flows: Flows<T>,
  pub oxidizer_pump: PumpDuty<T>,
  pub fuel_pump: PumpDuty<T>,
  /// Of the fuel in the oxidizer-rich and of the oxidizer in the fuel-rich
  /// cycle.
  pub kick_pump: Option<PumpDuty<T>>,
  /// Heat flow through the walls, W.
  pub jacket_heat_flow: T,
  /// Of the fuel behind the jacket, J/kg.
  pub jacket_outlet_enthalpy: T,
  pub oxidizer_rich: Option<TurbineDuty<T>>,
  pub fuel_rich: Option<TurbineDuty<T>>,
  pub chamber: ChamberInflow<T>,
}

impl<T: RealField> EngineState<T>
{
  /// The turbines the engine has.
  pub fn turbines(&self) -> impl Iterator<Item = &TurbineDuty<T>>
  {
    self.oxidizer_rich.iter().chain(self.fuel_rich.iter())
  }

  /// Taken by all pumps, W.
  pub fn pump_power(&self) -> T
  {
    self.oxidizer_pump.power() + self.fuel_pump.power()
      + self.kick_pump.map_or(T::zero(), |pump| pump.power())
  }
}

/// The nozzle behind the turbine of a gas generator engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurbineExhaust<T>
{
  /// kg/s
  pub mass_flow: T,
  /// Delivered vacuum thrust over mass flow, m/s.
  pub vacuum_exhaust_velocity: T,
  /// m^2
  pub throat_area: T,
  /// m^2
  pub exit_area: T,
}

/// Thrust, flow and size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Performance<T>
{
  /// Of the whole engine, kg/s.
  pub mass_flow: T,
  /// Nozzle stagnation temperature, K.
  pub chamber_temperature: T,
  /// Delivered, m/s.
  pub characteristic_velocity: T,
  /// Ideal shifting vacuum thrust coefficient.
  pub ideal_vacuum_thrust_coefficient: T,
  /// Delivered vacuum thrust of the main nozzle over its mass flow, m/s.
  pub chamber_vacuum_exhaust_velocity: T,
  /// m^2
  pub throat_area: T,
  /// m^2
  pub exit_area: T,
  pub turbine_exhaust: Option<TurbineExhaust<T>>,
  /// Of both nozzles, N.
  pub vacuum_thrust: T,
}

impl<T: RealField> Performance<T>
{
  /// Of both nozzles, m^2.
  pub fn whole_exit_area(&self) -> T
  {
    self.exit_area
      + self.turbine_exhaust.map_or(T::zero(), |exhaust| exhaust.exit_area)
  }

  /// Against `ambient_pressure`, Pa, both nozzles flowing full, N.
  pub fn thrust(&self, ambient_pressure: T) -> T
  {
    self.vacuum_thrust - ambient_pressure * self.whole_exit_area()
  }

  /// Of the whole engine, s.
  pub fn specific_impulse(&self, ambient_pressure: T) -> T
  {
    self.thrust(ambient_pressure)
      / (self.mass_flow * T::from_f64(STANDARD_GRAVITY))
  }

  /// Of the main thrust chamber alone in vacuum, s.
  pub fn chamber_vacuum_specific_impulse(&self) -> T
  {
    self.chamber_vacuum_exhaust_velocity / T::from_f64(STANDARD_GRAVITY)
  }

  /// The chamber pressure over that of the balance at which the thrust against
  /// `ambient_pressure`, Pa, is `thrust_fraction` of the full one, with both
  /// nozzles flowing full, Eq. (10.2). A throttle range quoted in thrust at sea
  /// level is a narrower one in chamber pressure, because the ambient term does
  /// not shrink.
  pub fn throttle_at_thrust_fraction(
    &self, thrust_fraction: T, ambient_pressure: T) -> T
  {
    (thrust_fraction * self.thrust(ambient_pressure)
      + ambient_pressure * self.whole_exit_area()) / self.vacuum_thrust
  }
}

fn propellant_error<T: RealField>(place: &'static str)
  -> impl Fn(super::super::propellants::PropellantError<T>) -> CycleError<T>
{
  move |error| CycleError::Propellant { place, error }
}

impl<'a, T: RealField> Engine<'a, T>
{
  pub fn new(specification: EngineSpecification<'a, T>)
    -> Result<Self, CycleError<T>>
  {
    let one = T::one();
    let above_one = |name: &'static str, value: T|
      if value > one && value.is_finite()
      {
        Ok(())
      }
      else
      {
        Err(CycleError::InvalidInput { name, value })
      };
    positive("mixture ratio", specification.mixture_ratio)?;
    specification.efficiencies.check()?;
    specification.pressure_losses.check()?;
    specification.jacket_heat.check()?;
    let nozzle = &specification.nozzle;
    if !(nozzle.area_ratio >= one) || !nozzle.area_ratio.is_finite()
    {
      return Err(CycleError::InvalidInput {
        name: "nozzle area ratio", value: nozzle.area_ratio });
    }
    fraction(
      "characteristic velocity efficiency",
      nozzle.characteristic_velocity_efficiency)?;
    fraction(
      "thrust coefficient efficiency", nozzle.thrust_coefficient_efficiency)?;
    let temperature = "turbine inlet temperature";
    match specification.cycle
    {
      Cycle::PressureFed => {}
      Cycle::GasGenerator {
        gas_temperature, turbine_pressure_ratio, generator_pressure_ratio,
        exhaust_area_ratio, exhaust_efficiency } =>
      {
        positive(temperature, gas_temperature)?;
        above_one("turbine pressure ratio", turbine_pressure_ratio)?;
        positive("generator pressure ratio", generator_pressure_ratio)?;
        above_one("exhaust nozzle area ratio", exhaust_area_ratio)?;
        fraction("exhaust nozzle efficiency", exhaust_efficiency)?;
      }
      Cycle::Expander { highest_temperature, bypass_fraction } =>
      {
        positive(temperature, highest_temperature)?;
        not_negative("bypass fraction", bypass_fraction)?;
        fraction("share of the fuel in the turbine", one - bypass_fraction)?;
      }
      Cycle::OxidizerRichStaged { gas_temperature }
        | Cycle::FuelRichStaged { gas_temperature } =>
      {
        positive(temperature, gas_temperature)?;
      }
      Cycle::FullFlow { oxidizer_rich_temperature, fuel_rich_temperature } =>
      {
        positive(temperature, oxidizer_rich_temperature)?;
        positive(temperature, fuel_rich_temperature)?;
      }
    }
    Ok(Self { specification })
  }

  /// Without the checks, for a small change of a valid engine: a difference
  /// quotient may take an efficiency of 1 slightly above 1.
  pub(super) fn unchecked(specification: EngineSpecification<'a, T>) -> Self
  {
    Self { specification }
  }

  pub fn specification(&self) -> &EngineSpecification<'a, T>
  {
    &self.specification
  }

  /// Mass balances of the burners (note, section 5).
  pub(super) fn flows(&self, point: &OperatingPoint<T>)
    -> Result<Flows<T>, CycleError<T>>
  {
    let (zero, one) = (T::zero(), T::one());
    let ratio = point.mixture_ratio;
    let oxidizer = point.mass_flow * ratio / (one + ratio);
    let fuel = point.mass_flow / (one + ratio);
    let mut flows = Flows {
      oxidizer,
      fuel,
      oxidizer_to_oxidizer_rich: zero,
      oxidizer_to_fuel_rich: zero,
      oxidizer_to_chamber: oxidizer,
      fuel_to_oxidizer_rich: zero,
      fuel_to_fuel_rich: zero,
      fuel_to_chamber: fuel,
      jacket: fuel,
    };
    let absent = |name| CycleError::InvalidInput { name, value: zero };
    let of_oxidizer_rich = point.oxidizer_rich
      .map(|turbine| turbine.mixture_ratio)
      .ok_or(absent("oxidizer-rich turbine"));
    let of_fuel_rich = point.fuel_rich
      .map(|turbine| turbine.mixture_ratio)
      .ok_or(absent("fuel-rich turbine"));
    match self.specification.cycle
    {
      Cycle::PressureFed => {}
      Cycle::GasGenerator { .. } =>
      {
        let gas_ratio = of_fuel_rich?;
        let gas = point.generator_fraction * point.mass_flow;
        flows.oxidizer_to_fuel_rich = gas * gas_ratio / (one + gas_ratio);
        flows.fuel_to_fuel_rich = gas / (one + gas_ratio);
        flows.oxidizer_to_chamber = oxidizer - flows.oxidizer_to_fuel_rich;
        flows.fuel_to_chamber = fuel - flows.fuel_to_fuel_rich;
        flows.jacket = flows.fuel_to_chamber;
      }
      Cycle::Expander { .. } =>
      {
        flows.fuel_to_fuel_rich = fuel;
        flows.fuel_to_chamber = zero;
      }
      Cycle::OxidizerRichStaged { .. } =>
      {
        flows.oxidizer_to_oxidizer_rich = oxidizer;
        flows.oxidizer_to_chamber = zero;
        flows.fuel_to_oxidizer_rich = oxidizer / of_oxidizer_rich?;
        flows.fuel_to_chamber = fuel - flows.fuel_to_oxidizer_rich;
        flows.jacket = flows.fuel_to_chamber;
      }
      Cycle::FuelRichStaged { .. } =>
      {
        flows.oxidizer_to_fuel_rich = fuel * of_fuel_rich?;
        flows.oxidizer_to_chamber = oxidizer - flows.oxidizer_to_fuel_rich;
        flows.fuel_to_fuel_rich = fuel;
        flows.fuel_to_chamber = zero;
      }
      Cycle::FullFlow { .. } =>
      {
        let (rich, lean) = (of_oxidizer_rich?, of_fuel_rich?);
        if !(lean < ratio) || !(ratio < rich)
        {
          return Err(CycleError::MixtureRatioNotBetweenBurners {
            fuel_rich: lean, engine: ratio, oxidizer_rich: rich });
        }
        // x + m_f' = m_f, r_o x + r_f m_f' = m_o
        flows.fuel_to_oxidizer_rich = (oxidizer - lean * fuel) / (rich - lean);
        flows.fuel_to_fuel_rich = fuel - flows.fuel_to_oxidizer_rich;
        flows.oxidizer_to_oxidizer_rich = rich * flows.fuel_to_oxidizer_rich;
        flows.oxidizer_to_fuel_rich = lean * flows.fuel_to_fuel_rich;
        flows.oxidizer_to_chamber = zero;
        flows.fuel_to_chamber = zero;
        flows.jacket = flows.fuel_to_fuel_rich;
      }
    }
    if !(flows.oxidizer_to_chamber >= zero) || !(flows.fuel_to_chamber >= zero)
    {
      return Err(CycleError::BurnerTakesTooMuch {
        oxidizer_left: flows.oxidizer_to_chamber / point.mass_flow,
        fuel_left: flows.fuel_to_chamber / point.mass_flow,
      });
    }
    Ok(flows)
  }

  /// The state of every part at an operating point.
  pub fn evaluate(&self, point: &OperatingPoint<T>)
    -> Result<EngineState<T>, CycleError<T>>
  {
    let given = &self.specification;
    let efficiencies = &given.efficiencies;
    positive("mass flow", point.mass_flow)?;
    positive("chamber pressure", point.chamber_pressure)?;
    positive("mixture ratio", point.mixture_ratio)?;
    let flows = self.flows(point)?;

    let pumped = !matches!(given.cycle, Cycle::PressureFed);
    let duty = |feed: &PropellantFeed<'a, T>, flow, pressure, efficiency|
      feed.pump(
        flow, if pumped { pressure } else { feed.tank().pressure }, efficiency);
    let oxidizer_pump = duty(
      &given.oxidizer, flows.oxidizer, point.oxidizer_discharge_pressure,
      efficiencies.oxidizer_pump)?;
    let fuel_pump = duty(
      &given.fuel, flows.fuel, point.fuel_discharge_pressure,
      efficiencies.fuel_pump)?;
    let oxidizer_enthalpy =
      given.oxidizer.tank_enthalpy() + oxidizer_pump.specific_work;
    let fuel_enthalpy = given.fuel.tank_enthalpy() + fuel_pump.specific_work;

    let kick = |feed: &PropellantFeed<'a, T>, enthalpy, pump: &PumpDuty<T>,
      flow|
      feed.second_pump(
        enthalpy, pump.outlet_pressure, flow, point.kick_discharge_pressure,
        efficiencies.kick_pump);
    let kick_pump = match given.cycle
    {
      Cycle::OxidizerRichStaged { .. } => Some(kick(
        &given.fuel, fuel_enthalpy, &fuel_pump, flows.fuel_to_oxidizer_rich)?),
      Cycle::FuelRichStaged { .. } => Some(kick(
        &given.oxidizer, oxidizer_enthalpy, &oxidizer_pump,
        flows.oxidizer_to_fuel_rich)?),
      _ => None,
    };
    let kick_work = kick_pump.map_or(T::zero(), |pump| pump.specific_work);

    let jacket_heat_flow =
      given.jacket_heat.at(point.chamber_pressure) * point.mass_flow;
    let jacket_outlet_enthalpy =
      fuel_enthalpy + jacket_heat_flow / flows.jacket;

    let all_pumps = oxidizer_pump.power() + fuel_pump.power()
      + kick_pump.map_or(T::zero(), |pump| pump.power());
    let is_full_flow = matches!(given.cycle, Cycle::FullFlow { .. });
    let oxidizer_rich = match &point.oxidizer_rich
    {
      Some(turbine) => Some(self.burner_turbine(
        Drive::OxidizerRich, turbine, &given.oxidizer_rich_gas,
        &given.oxidizer.stream_at(oxidizer_enthalpy),
        &given.fuel.stream_at(fuel_enthalpy + kick_work),
        flows.oxidizer_to_oxidizer_rich + flows.fuel_to_oxidizer_rich,
        if is_full_flow { oxidizer_pump.power() } else { all_pumps })?),
      None => None,
    };
    let fuel_rich = match (&point.fuel_rich, given.cycle)
    {
      (None, _) => None,
      (Some(turbine), Cycle::Expander {
        bypass_fraction, highest_temperature }) =>
        Some(self.heated_fuel_turbine(
          turbine, jacket_outlet_enthalpy, highest_temperature,
          flows.fuel * (T::one() - bypass_fraction), all_pumps)?),
      (Some(turbine), Cycle::GasGenerator { .. }) =>
        Some(self.burner_turbine(
          Drive::GasGenerator, turbine, &given.fuel_rich_gas,
          &given.oxidizer.stream_at(oxidizer_enthalpy),
          &given.fuel.stream_at(fuel_enthalpy),
          flows.oxidizer_to_fuel_rich + flows.fuel_to_fuel_rich, all_pumps)?),
      (Some(turbine), _) => Some(self.burner_turbine(
        Drive::FuelRich, turbine, &given.fuel_rich_gas,
        &given.oxidizer.stream_at(oxidizer_enthalpy + kick_work),
        &given.fuel.stream_at(jacket_outlet_enthalpy),
        flows.oxidizer_to_fuel_rich + flows.fuel_to_fuel_rich,
        if is_full_flow { fuel_pump.power() } else { all_pumps })?),
    };

    // everything that reaches the injector, less what the walls take
    let mut enthalpy_flow = flows.oxidizer_to_chamber * oxidizer_enthalpy
      + flows.fuel_to_chamber * jacket_outlet_enthalpy - jacket_heat_flow;
    let mut oxidizer = flows.oxidizer_to_chamber;
    let mut fuel = flows.fuel_to_chamber;
    if !matches!(given.cycle, Cycle::GasGenerator { .. })
    {
      oxidizer = oxidizer + flows.oxidizer_to_oxidizer_rich
        + flows.oxidizer_to_fuel_rich;
      fuel = fuel + flows.fuel_to_oxidizer_rich + flows.fuel_to_fuel_rich;
      for turbine in oxidizer_rich.iter().chain(fuel_rich.iter())
      {
        enthalpy_flow = enthalpy_flow
          + turbine.mass_flow * turbine.outlet.specific_enthalpy;
      }
      if let Cycle::Expander { bypass_fraction, .. } = given.cycle
      {
        enthalpy_flow = enthalpy_flow
          + flows.fuel * bypass_fraction * jacket_outlet_enthalpy;
      }
    }
    let mass_flow = oxidizer + fuel;
    Ok(EngineState {
      point: *point,
      flows,
      oxidizer_pump,
      fuel_pump,
      kick_pump,
      jacket_heat_flow,
      jacket_outlet_enthalpy,
      oxidizer_rich,
      fuel_rich,
      chamber: ChamberInflow {
        mass_flow,
        mixture_ratio: oxidizer / fuel,
        specific_enthalpy: enthalpy_flow / mass_flow,
      },
    })
  }

  fn check_expansion(drive: Drive, turbine: &TurbinePoint<T>)
    -> Result<(), CycleError<T>>
  {
    positive("turbine outlet pressure", turbine.outlet_pressure)?;
    if !(turbine.inlet_pressure > turbine.outlet_pressure)
    {
      return Err(CycleError::NoExpansion {
        drive,
        inlet_pressure: turbine.inlet_pressure,
        outlet_pressure: turbine.outlet_pressure,
      });
    }
    Ok(())
  }

  fn turbine_efficiency(&self, drive: Drive) -> T
  {
    match drive
    {
      Drive::OxidizerRich =>
        self.specification.efficiencies.oxidizer_rich_turbine,
      _ => self.specification.efficiencies.fuel_rich_turbine,
    }
  }

  fn burner_turbine(
    &self,
    drive: Drive,
    turbine: &TurbinePoint<T>,
    model: &GasModel<'a, T>,
    oxidizer: &PropellantStream<T>,
    fuel: &PropellantStream<T>,
    mass_flow: T,
    pump_power: T) -> Result<TurbineDuty<T>, CycleError<T>>
  {
    Self::check_expansion(drive, turbine)?;
    let place = match drive
    {
      Drive::OxidizerRich => "oxidizer-rich preburner",
      Drive::GasGenerator => "gas generator",
      _ => "fuel-rich preburner",
    };
    let burnt = burn(
      self.specification.table, model, oxidizer, fuel,
      &self.specification.fuel, turbine.mixture_ratio, turbine.inlet_pressure,
      place)?;
    let outlet = burnt.gas.expand(
      &burnt.state, turbine.outlet_pressure, self.turbine_efficiency(drive))?;
    Ok(TurbineDuty {
      drive,
      mixture_ratio: turbine.mixture_ratio,
      mass_flow,
      inlet: burnt.state,
      outlet,
      pump_power,
    })
  }

  fn heated_fuel_turbine(
    &self,
    turbine: &TurbinePoint<T>,
    specific_enthalpy: T,
    highest_temperature: T,
    mass_flow: T,
    pump_power: T) -> Result<TurbineDuty<T>, CycleError<T>>
  {
    let drive = Drive::HeatedFuel;
    Self::check_expansion(drive, turbine)?;
    let feed = &self.specification.fuel;
    let fluid = feed.fluid();
    let formation = feed.datum().specific_enthalpy();
    let failed = propellant_error("turbine of the heated fuel");
    let inlet = fluid
      .state_at_enthalpy(
        specific_enthalpy - formation, turbine.inlet_pressure)
      .and_then(|state| state.single_phase()).map_err(&failed)?;
    if inlet.temperature > highest_temperature
    {
      return Err(CycleError::TurbineTemperatureLimit {
        temperature: inlet.temperature, limit: highest_temperature });
    }
    let end = fluid
      .isentropic_enthalpy(inlet.specific_entropy, turbine.outlet_pressure)
      .map_err(&failed)?;
    let work = self.turbine_efficiency(drive) * (inlet.specific_enthalpy - end);
    let outlet = fluid
      .state_at_enthalpy(
        inlet.specific_enthalpy - work, turbine.outlet_pressure)
      .and_then(|state| state.single_phase()).map_err(&failed)?;
    Ok(TurbineDuty {
      drive,
      mixture_ratio: T::zero(),
      mass_flow,
      inlet: GasPoint::of_fluid(&inlet, formation),
      outlet: GasPoint::of_fluid(&outlet, formation),
      pump_power,
    })
  }

  /// One kilogram of what enters the thrust chamber.
  pub fn chamber_stream(&self, state: &EngineState<T>)
    -> Result<PropellantStream<T>, CycleError<T>>
  {
    let given = &self.specification;
    let mixture = PropellantStream::mixed(
      given.oxidizer.datum(), given.fuel.datum(), state.chamber.mixture_ratio)
      .map_err(|_| CycleError::InvalidInput {
        name: "chamber mixture ratio", value: state.chamber.mixture_ratio })?;
    Ok(mixture.with_added_enthalpy(
      state.chamber.specific_enthalpy - mixture.specific_enthalpy()))
  }

  /// Thrust and nozzle areas: ideal shifting expansion times the two
  /// efficiencies, and the exhaust nozzle of a gas generator engine.
  pub fn performance(&self, state: &EngineState<T>)
    -> Result<Performance<T>, CycleError<T>>
  {
    let nozzle = &self.specification.nozzle;
    let ideal = rocket_performance(
      self.specification.table,
      &self.chamber_stream(state)?,
      state.point.chamber_pressure,
      NozzleExit::AreaRatio(nozzle.area_ratio),
      ExpansionChemistry::Shifting,
      CarbonPhase::GasOnly);
    if !ideal.chamber.is_converged() || !ideal.exit.state.is_converged()
    {
      return Err(CycleError::Thermochemistry {
        place: "thrust chamber", status: ideal.status });
    }
    let delivered = ideal.characteristic_velocity
      * nozzle.characteristic_velocity_efficiency;
    let coefficient = ideal.vacuum_thrust_coefficient();
    let chamber_velocity =
      delivered * coefficient * nozzle.thrust_coefficient_efficiency;
    let throat_area =
      state.chamber.mass_flow * delivered / state.point.chamber_pressure;
    let turbine_exhaust = self.turbine_exhaust(state)?;
    let vacuum_thrust = state.chamber.mass_flow * chamber_velocity
      + turbine_exhaust.map_or(T::zero(), |exhaust|
        exhaust.mass_flow * exhaust.vacuum_exhaust_velocity);
    Ok(Performance {
      mass_flow: state.point.mass_flow,
      chamber_temperature: ideal.chamber.temperature,
      characteristic_velocity: delivered,
      ideal_vacuum_thrust_coefficient: coefficient,
      chamber_vacuum_exhaust_velocity: chamber_velocity,
      throat_area,
      exit_area: nozzle.area_ratio * throat_area,
      turbine_exhaust,
      vacuum_thrust,
    })
  }

  /// The gas behind the turbine of a gas generator, expanded as a perfect gas
  /// with the properties it has there.
  fn turbine_exhaust(&self, state: &EngineState<T>)
    -> Result<Option<TurbineExhaust<T>>, CycleError<T>>
  {
    let (Cycle::GasGenerator { exhaust_area_ratio, exhaust_efficiency, .. },
      Some(turbine)) = (self.specification.cycle, &state.fuel_rich) else
    {
      return Ok(None);
    };
    let gas = &turbine.outlet;
    let gamma = gas.isentropic_exponent;
    let velocity = characteristic_velocity(
      gas.pressure / (gas.density * gas.temperature), gas.temperature, gamma);
    let expansion = NozzleExpansion::new(exhaust_area_ratio, gamma)
      .map_err(|_| CycleError::InvalidInput {
        name: "exhaust nozzle area ratio", value: exhaust_area_ratio })?;
    let throat_area = turbine.mass_flow * velocity / gas.pressure;
    Ok(Some(TurbineExhaust {
      mass_flow: turbine.mass_flow,
      vacuum_exhaust_velocity: exhaust_efficiency * velocity
        * expansion.vacuum_thrust_coefficient(),
      throat_area,
      exit_area: exhaust_area_ratio * throat_area,
    }))
  }
}
