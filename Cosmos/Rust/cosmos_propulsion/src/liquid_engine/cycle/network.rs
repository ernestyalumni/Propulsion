//! The engine as components joined by stations, for a report and for the check
//! that nothing is lost between them.
//!
//! A station is a place in the flow with its pressure, enthalpy, mass flow and
//! composition. A component takes flow from some stations, gives it to one, and
//! exchanges shaft power and heat. Derivation:
//! `documents/derivations/EngineCycles.md` section 5. C++ twin:
//! `Cycle/Network.h`.

use cosmos_numerical::field::RealField;

use super::super::propellants::PropellantError;
use super::engine::{Cycle, Engine, EngineState, TurbineDuty};
use super::propellant_feed::PropellantFeed;
use super::Drive;

/// A place in the flow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StationName
{
  OxidizerTank,
  FuelTank,
  OxidizerPumpOutlet,
  FuelPumpOutlet,
  KickPumpOutlet,
  JacketOutlet,
  /// Behind a burner. The turbine of an expander starts at the jacket outlet.
  TurbineInlet(Drive),
  TurbineOutlet(Drive),
  /// The gas that expands through the main nozzle.
  ThrustChamber,
}

/// One station.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Station<T>
{
  pub name: StationName,
  /// Pa
  pub pressure: T,
  /// K. `Err` says why a liquid has none: it is solid or two-phase there, or
  /// outside the data. `None` for the thrust chamber; see
  /// `Performance::chamber_temperature`.
  pub temperature: Option<Result<T, PropellantError<T>>>,
  /// J/kg, heats of formation included.
  pub specific_enthalpy: T,
  /// kg/s
  pub mass_flow: T,
  /// Mass of what came from the oxidizer tank over the mass of all. With the
  /// two propellants it fixes the atoms of the mixture.
  pub oxidizer_fraction: T,
}

/// What a component is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentName
{
  OxidizerPump,
  FuelPump,
  KickPump,
  CoolingJacket,
  /// A preburner or the gas generator.
  Burner(Drive),
  Turbine(Drive),
  /// Its heat is what the walls take away.
  ThrustChamber,
}

/// A steady component: energy in equals energy out.
#[derive(Clone, Debug, PartialEq)]
pub struct Component<T>
{
  pub name: ComponentName,
  /// Where its flow comes from, kg/s.
  pub inflows: Vec<(StationName, T)>,
  pub outlet: StationName,
  /// Given by the shaft, W; negative for a turbine.
  pub shaft_power: T,
  /// Given through walls, W.
  pub heat_flow: T,
}

/// All stations and components of an engine.
#[derive(Clone, Debug, PartialEq)]
pub struct Network<T>
{
  pub stations: Vec<Station<T>>,
  pub components: Vec<Component<T>>,
}

impl<T: RealField> Network<T>
{
  pub fn station(&self, name: StationName) -> Option<&Station<T>>
  {
    self.stations.iter().find(|station| station.name == name)
  }
}

fn liquid_temperature<T: RealField>(
  feed: &PropellantFeed<'_, T>, specific_enthalpy: T, pressure: T)
  -> Option<Result<T, PropellantError<T>>>
{
  let state = feed.fluid().state_at_enthalpy(
    specific_enthalpy - feed.datum().specific_enthalpy(), pressure);
  Some(state.map(|state| state.temperature()))
}

/// The network of a state.
pub fn network<T: RealField>(engine: &Engine<'_, T>, state: &EngineState<T>)
  -> Network<T>
{
  let (zero, one) = (T::zero(), T::one());
  let given = engine.specification();
  let flows = &state.flows;
  let (oxidizer, fuel) = (&given.oxidizer, &given.fuel);
  let is_expander = matches!(given.cycle, Cycle::Expander { .. });
  let mut stations = Vec::new();
  let mut components = Vec::new();

  // tanks and main pumps
  for (feed, pump, tank, outlet, name, share) in [
    (oxidizer, &state.oxidizer_pump, StationName::OxidizerTank,
      StationName::OxidizerPumpOutlet, ComponentName::OxidizerPump, one),
    (fuel, &state.fuel_pump, StationName::FuelTank,
      StationName::FuelPumpOutlet, ComponentName::FuelPump, zero)]
  {
    let enthalpy = feed.tank_enthalpy();
    stations.push(Station {
      name: tank,
      pressure: feed.tank().pressure,
      temperature: Some(Ok(feed.tank().temperature)),
      specific_enthalpy: enthalpy,
      mass_flow: pump.mass_flow,
      oxidizer_fraction: share,
    });
    let enthalpy = enthalpy + pump.specific_work;
    stations.push(Station {
      name: outlet,
      pressure: pump.outlet_pressure,
      temperature: liquid_temperature(feed, enthalpy, pump.outlet_pressure),
      specific_enthalpy: enthalpy,
      mass_flow: pump.mass_flow,
      oxidizer_fraction: share,
    });
    components.push(Component {
      name,
      inflows: vec![(tank, pump.mass_flow)],
      outlet,
      shaft_power: pump.power(),
      heat_flow: zero,
    });
  }

  let mut oxidizer_to_burner = StationName::OxidizerPumpOutlet;
  let mut fuel_to_burner = StationName::FuelPumpOutlet;
  if let Some(kick) = &state.kick_pump
  {
    let lifts_fuel = matches!(given.cycle, Cycle::OxidizerRichStaged { .. });
    let (feed, pump, from, share) = if lifts_fuel
    {
      fuel_to_burner = StationName::KickPumpOutlet;
      (fuel, &state.fuel_pump, StationName::FuelPumpOutlet, zero)
    }
    else
    {
      oxidizer_to_burner = StationName::KickPumpOutlet;
      (oxidizer, &state.oxidizer_pump, StationName::OxidizerPumpOutlet, one)
    };
    let enthalpy =
      feed.tank_enthalpy() + pump.specific_work + kick.specific_work;
    stations.push(Station {
      name: StationName::KickPumpOutlet,
      pressure: kick.outlet_pressure,
      temperature: liquid_temperature(feed, enthalpy, kick.outlet_pressure),
      specific_enthalpy: enthalpy,
      mass_flow: kick.mass_flow,
      oxidizer_fraction: share,
    });
    components.push(Component {
      name: ComponentName::KickPump,
      inflows: vec![(from, kick.mass_flow)],
      outlet: StationName::KickPumpOutlet,
      shaft_power: kick.power(),
      heat_flow: zero,
    });
  }

  // The pressure at the end of the jacket: before the injector it feeds.
  let losses = &given.pressure_losses;
  let jacket_end = if is_expander
  {
    state.fuel_rich.map_or(zero, |turbine| turbine.inlet.pressure)
  }
  else
  {
    match (&state.fuel_rich, flows.fuel_to_chamber > zero)
    {
      (Some(turbine), false) =>
        losses.preburner_injector.inlet_pressure(turbine.inlet.pressure),
      _ => losses.liquid_injector_inlet(state.point.chamber_pressure),
    }
  };
  stations.push(Station {
    name: StationName::JacketOutlet,
    pressure: jacket_end,
    temperature:
      liquid_temperature(fuel, state.jacket_outlet_enthalpy, jacket_end),
    specific_enthalpy: state.jacket_outlet_enthalpy,
    mass_flow: flows.jacket,
    oxidizer_fraction: zero,
  });
  components.push(Component {
    name: ComponentName::CoolingJacket,
    inflows: vec![(StationName::FuelPumpOutlet, flows.jacket)],
    outlet: StationName::JacketOutlet,
    shaft_power: zero,
    heat_flow: state.jacket_heat_flow,
  });

  let mut chamber_inflows = Vec::new();
  let mut turbine_parts = |turbine: &TurbineDuty<T>, burnt: Vec<_>|
  {
    // heated fuel goes straight from the jacket to the turbine
    let inlet = if burnt.is_empty()
    {
      StationName::JacketOutlet
    }
    else
    {
      StationName::TurbineInlet(turbine.drive)
    };
    let outlet = StationName::TurbineOutlet(turbine.drive);
    for (name, gas) in [(inlet, &turbine.inlet), (outlet, &turbine.outlet)]
    {
      if name == StationName::JacketOutlet
      {
        continue;
      }
      stations.push(Station {
        name,
        pressure: gas.pressure,
        temperature: Some(Ok(gas.temperature)),
        specific_enthalpy: gas.specific_enthalpy,
        mass_flow: turbine.mass_flow,
        oxidizer_fraction:
          turbine.mixture_ratio / (one + turbine.mixture_ratio),
      });
    }
    if !burnt.is_empty()
    {
      components.push(Component {
        name: ComponentName::Burner(turbine.drive),
        inflows: burnt,
        outlet: inlet,
        shaft_power: zero,
        heat_flow: zero,
      });
    }
    components.push(Component {
      name: ComponentName::Turbine(turbine.drive),
      inflows: vec![(inlet, turbine.mass_flow)],
      outlet,
      shaft_power: -turbine.power(),
      heat_flow: zero,
    });
    if turbine.drive != Drive::GasGenerator
    {
      chamber_inflows.push((outlet, turbine.mass_flow));
    }
  };
  if let Some(turbine) = &state.oxidizer_rich
  {
    turbine_parts(turbine, vec![
      (oxidizer_to_burner, flows.oxidizer_to_oxidizer_rich),
      (fuel_to_burner, flows.fuel_to_oxidizer_rich)]);
  }
  if let Some(turbine) = &state.fuel_rich
  {
    turbine_parts(turbine, match turbine.drive
    {
      Drive::HeatedFuel => vec![],
      Drive::GasGenerator => vec![
        (oxidizer_to_burner, flows.oxidizer_to_fuel_rich),
        (StationName::FuelPumpOutlet, flows.fuel_to_fuel_rich)],
      _ => vec![
        (oxidizer_to_burner, flows.oxidizer_to_fuel_rich),
        (StationName::JacketOutlet, flows.fuel_to_fuel_rich)],
    });
    if turbine.drive == Drive::HeatedFuel && turbine.mass_flow < flows.fuel
    {
      chamber_inflows.push(
        (StationName::JacketOutlet, flows.fuel - turbine.mass_flow));
    }
  }
  for (from, flow) in [
    (StationName::OxidizerPumpOutlet, flows.oxidizer_to_chamber),
    (StationName::JacketOutlet, flows.fuel_to_chamber)]
  {
    if flow > zero
    {
      chamber_inflows.push((from, flow));
    }
  }

  let ratio = state.chamber.mixture_ratio;
  stations.push(Station {
    name: StationName::ThrustChamber,
    pressure: state.point.chamber_pressure,
    temperature: None,
    specific_enthalpy: state.chamber.specific_enthalpy,
    mass_flow: state.chamber.mass_flow,
    oxidizer_fraction: ratio / (one + ratio),
  });
  components.push(Component {
    name: ComponentName::ThrustChamber,
    inflows: chamber_inflows,
    outlet: StationName::ThrustChamber,
    shaft_power: zero,
    heat_flow: -state.jacket_heat_flow,
  });
  Network { stations, components }
}
