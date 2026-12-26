//! Emptying a tank under gas pressure: how the pressure develops and how much
//! pressurant it takes.
//!
//! Derivation: `documents/derivations/PropellantFeedSystem.md` sections 3.4
//! and 6. C++ twin: `FeedSystem/Expulsion.h`.

use core::cell::Cell;

use cosmos_numerical::field::RealField;
use cosmos_numerical::ode::runge_kutta::state_vector::{
  runge_kutta_4_step_state, StateVector};

use super::pressurized_tank::{
  PressurantFlow, PressurantSpecies, PressurizedTank, TankFlows, TankState};
use super::stored_gas::{BottleState, GasBottle};
use super::ullage_gas::{PropellantVapor, UllageGas};
use super::{finite, not_negative, positive, FeedSystemError};

/// Longest step in units of the time constant of the regulator. Chosen: the
/// pressure error decays exponentially, and classical RK4 amplifies it beyond
/// 2.785.
const LONGEST_STEP: f64 = 2.0;

/// A valve that lets pressurant in while the tank is below a set pressure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Regulator<T>
{
  set_pressure: T,
  time_constant: T,
  pressure_drop: T,
}

impl<T: RealField> Regulator<T>
{
  /// Set pressure in Pa; time in s in which the difference to it falls by e;
  /// least drop from the supply to the tank, Pa.
  pub fn new(set_pressure: T, time_constant: T, pressure_drop: T)
    -> Result<Self, FeedSystemError<T>>
  {
    Ok(Self {
      set_pressure: positive("set pressure", set_pressure)?,
      time_constant: positive("regulator time constant", time_constant)?,
      pressure_drop:
        not_negative("regulator pressure drop", pressure_drop)?,
    })
  }

  /// Pa
  pub fn set_pressure(&self) -> T { self.set_pressure }
  /// s
  pub fn time_constant(&self) -> T { self.time_constant }
  /// Pa
  pub fn pressure_drop(&self) -> T { self.pressure_drop }
}

/// Where the gas comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PressurantSupply<T>
{
  /// The gas that is in the tank expands: blowdown.
  None,
  /// Vapor of the propellant at a constant enthalpy, J/kg, from the engines.
  Autogenous { specific_enthalpy: T, regulator: Regulator<T> },
  /// Foreign gas from a bottle.
  Stored { bottle: GasBottle<T>, regulator: Regulator<T> },
}

/// A tank, its bottle and what has passed the valve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpulsionState<T>
{
  pub tank: TankState<T>,
  /// Zero mass when there is no bottle.
  pub bottle: BottleState<T>,
  /// Pressurant that has entered the tank, kg.
  pub pressurant_supplied: T,
  /// Pressurant that would have entered without heat or mass transfer, kg,
  /// note (3.14).
  pub ideal_pressurant: T,
}

impl<T: RealField> ExpulsionState<T>
{
  /// The cumulative collapse factor: pressurant used over the ideal. NaN
  /// before any liquid has left.
  pub fn collapse_factor(&self) -> T
  {
    self.pressurant_supplied / self.ideal_pressurant
  }
}

impl<T: RealField> StateVector<T> for ExpulsionState<T>
{
  fn add_scaled(&self, factor: T, direction: &Self) -> Self
  {
    Self {
      tank: self.tank.add_scaled(factor, &direction.tank),
      bottle: self.bottle.add_scaled(factor, &direction.bottle),
      pressurant_supplied: self.pressurant_supplied
        + factor * direction.pressurant_supplied,
      ideal_pressurant:
        self.ideal_pressurant + factor * direction.ideal_pressurant,
    }
  }
}

/// A finished run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpulsionResult<T>
{
  pub end: ExpulsionState<T>,
  /// Of the ullage at the ends of the steps, Pa.
  pub lowest_pressure: T,
  /// Pa
  pub highest_pressure: T,
}

/// A tank with its supply of pressurant.
#[derive(Debug, PartialEq)]
pub struct Expulsion<'a, T, G, V>
{
  tank: PressurizedTank<'a, T, G, V>,
  supply: PressurantSupply<T>,
}

// The gases are borrowed, so they need not be copied with it.
impl<T: Copy, G, V> Clone for Expulsion<'_, T, G, V>
{
  fn clone(&self) -> Self { *self }
}

impl<T: Copy, G, V> Copy for Expulsion<'_, T, G, V> {}

impl<'a, T, G, V> Expulsion<'a, T, G, V>
where
  T: RealField,
  G: UllageGas<T>,
  V: PropellantVapor<T>,
{
  pub fn new(
    tank: PressurizedTank<'a, T, G, V>, supply: PressurantSupply<T>)
    -> Result<Self, FeedSystemError<T>>
  {
    if let PressurantSupply::Autogenous { specific_enthalpy, .. } = supply
    {
      finite("pressurant enthalpy", specific_enthalpy)?;
    }
    Ok(Self { tank, supply })
  }

  pub fn tank(&self) -> &PressurizedTank<'a, T, G, V> { &self.tank }
  pub fn supply(&self) -> &PressurantSupply<T> { &self.supply }

  /// The start of a run. `bottle` is `None` unless the supply is stored gas.
  pub fn start(&self, tank: TankState<T>, bottle: Option<BottleState<T>>)
    -> Result<ExpulsionState<T>, FeedSystemError<T>>
  {
    let zero = T::zero();
    let stored = matches!(self.supply, PressurantSupply::Stored { .. });
    let bottle = match (stored, bottle)
    {
      (true, Some(bottle)) => bottle,
      (false, None) => BottleState { mass: zero, temperature: zero },
      (_, given) =>
      {
        return Err(FeedSystemError::InvalidArgument {
          name: "bottle", value: given.map_or(zero, |state| state.mass) });
      }
    };
    Ok(ExpulsionState {
      tank,
      bottle,
      pressurant_supplied: zero,
      ideal_pressurant: zero,
    })
  }

  /// The rates of change while liquid and vented gas leave, kg/s. Note
  /// section 6.
  pub fn rates(
    &self,
    state: &ExpulsionState<T>,
    liquid_outflow: T,
    vent_outflow: T)
    -> Result<ExpulsionState<T>, FeedSystemError<T>>
  {
    let zero = T::zero();
    let condition = self.tank.condition(&state.tank)?;
    let exchange = self.tank.exchange(&state.tank, &condition)?;
    let gas = match &self.supply
    {
      PressurantSupply::Stored { bottle, .. } =>
        Some(bottle.gas_state(self.tank.pressurant(), &state.bottle)?),
      _ => None,
    };
    let (species, specific_enthalpy, regulator) = match (&self.supply, &gas)
    {
      (PressurantSupply::Autogenous { specific_enthalpy, regulator }, _) => (
        PressurantSpecies::PropellantVapor, *specific_enthalpy,
        Some(regulator)),
      (PressurantSupply::Stored { regulator, .. }, Some(gas)) => (
        PressurantSpecies::Foreign, gas.specific_enthalpy, Some(regulator)),
      _ => (PressurantSpecies::Foreign, zero, None),
    };
    let mut flows = TankFlows {
      liquid_outflow,
      vent_outflow,
      pressurant:
        PressurantFlow { species, mass_flow: zero, specific_enthalpy },
    };
    let mut ideal = zero;
    if let Some(regulator) = regulator
    {
      let wanted = (regulator.set_pressure - condition.pressure)
        / regulator.time_constant;
      flows.pressurant.mass_flow = self.tank.pressurant_flow_for(
        &state.tank, &condition, &exchange, &flows, wanted)?;
      let entering = match species
      {
        PressurantSpecies::Foreign => self.tank.pressurant()
          .state_at_enthalpy(specific_enthalpy, condition.pressure)?,
        PressurantSpecies::PropellantVapor => self.tank.vapor()
          .state_at_enthalpy(specific_enthalpy, condition.pressure)?,
      };
      ideal =
        entering.density * liquid_outflow / self.tank.liquid().density();
      if let Some(gas) = &gas
      {
        if flows.pressurant.mass_flow > zero
          && gas.pressure < condition.pressure + regulator.pressure_drop
        {
          return Err(FeedSystemError::StoredGasExhausted {
            pressure: gas.pressure });
        }
      }
    }
    let rates = self.tank.rates(&state.tank, &condition, &exchange, &flows)?;
    let bottle = match (&self.supply, &gas)
    {
      (PressurantSupply::Stored { bottle, .. }, Some(gas)) =>
        bottle.rates(&state.bottle, gas, flows.pressurant.mass_flow),
      _ => BottleState { mass: zero, temperature: zero },
    };
    Ok(ExpulsionState {
      tank: rates.state,
      bottle,
      pressurant_supplied: flows.pressurant.mass_flow,
      ideal_pressurant: ideal,
    })
  }

  /// One step of classical RK4 over `time_step`, s, with constant outflows. At
  /// most twice the time constant of the regulator.
  pub fn step(
    &self,
    state: &ExpulsionState<T>,
    liquid_outflow: T,
    vent_outflow: T,
    time_step: T)
    -> Result<ExpulsionState<T>, FeedSystemError<T>>
  {
    not_negative("liquid outflow", liquid_outflow)?;
    not_negative("vent outflow", vent_outflow)?;
    positive("time step", time_step)?;
    if let PressurantSupply::Autogenous { regulator, .. }
      | PressurantSupply::Stored { regulator, .. } = &self.supply
    {
      if time_step > T::from_f64(LONGEST_STEP) * regulator.time_constant
      {
        return Err(FeedSystemError::InvalidArgument {
          name: "time step", value: time_step });
      }
    }
    let failure = Cell::new(None);
    let next = runge_kutta_4_step_state(
      &|_, state: &ExpulsionState<T>|
        match self.rates(state, liquid_outflow, vent_outflow)
        {
          Ok(rates) => rates,
          Err(error) =>
          {
            // the first failure is the cause; the step is given up
            failure.set(failure.get().or(Some(error)));
            state.add_scaled(-T::one(), state)
          }
        },
      T::zero(), state, time_step);
    match failure.get()
    {
      Some(error) => Err(error),
      None => Ok(next),
    }
  }

  /// Let liquid out at a constant rate, kg/s, for `duration`, s, in equal
  /// steps, without venting.
  pub fn drain(
    &self,
    start: &ExpulsionState<T>,
    liquid_outflow: T,
    duration: T,
    steps: usize)
    -> Result<ExpulsionResult<T>, FeedSystemError<T>>
  {
    if steps == 0
    {
      return Err(FeedSystemError::InvalidArgument {
        name: "steps", value: T::zero() });
    }
    let time_step = duration / T::from_f64(steps as f64);
    let pressure_of = |state: &ExpulsionState<T>|
      self.tank.condition(&state.tank).map(|condition| condition.pressure);
    let mut end = *start;
    let mut lowest_pressure = pressure_of(&end)?;
    let mut highest_pressure = lowest_pressure;
    for _ in 0..steps
    {
      end = self.step(&end, liquid_outflow, T::zero(), time_step)?;
      let pressure = pressure_of(&end)?;
      lowest_pressure = lowest_pressure.minimum(pressure);
      highest_pressure = highest_pressure.maximum(pressure);
    }
    Ok(ExpulsionResult { end, lowest_pressure, highest_pressure })
  }
}

#[cfg(test)]
mod tests
{
  use super::super::super::propellants::substances::{methane, oxygen};
  use super::super::pressurized_tank::{StoredLiquid, UllageHeatTransfer};
  use super::super::stored_gas::stored_gas_volume;
  use super::super::tank_shape::TankShape;
  use super::super::ullage_gas::{CovolumeGas, NoVapor};
  use super::*;

  fn relative(value: f64, reference: f64) -> f64
  {
    (value - reference).abs() / reference.abs()
  }

  fn shape() -> TankShape<f64>
  {
    TankShape::new(2.0, 1.2, 6.0, 1.2).unwrap()
  }

  /// Bottle and tank without heat transfer, sized by note (4.2) with the heat
  /// capacity ratio: the bottle ends at the pressure that was assumed.
  #[test]
  fn adiabatic_bottle_ends_at_the_pressure_it_was_sized_for()
  {
    let gas = CovolumeGas::new(2077.0_f64, 3115.5, 0.0).unwrap();
    let tank = PressurizedTank::new(
      shape(), StoredLiquid::new(290.0, 1000.0, 0.0).unwrap(),
      UllageHeatTransfer::none(), &gas, &NoVapor);
    let start = tank.initial_state(8.0e4, 150.0, 4.0e5, 0.0).unwrap();
    let displaced = 70.0;
    let volume = stored_gas_volume(
      2.0e7, 1.0e6, 4.0e5, displaced, gas.heat_capacity_ratio()).unwrap();
    let bottle = GasBottle::new(volume, 0.0, 300.0).unwrap();
    let filled = bottle.filled(&gas, 300.0, 2.0e7).unwrap();
    let regulator = Regulator::new(4.0e5, 1.0, 5.0e5).unwrap();
    let expulsion =
      Expulsion::new(tank, PressurantSupply::Stored { bottle, regulator })
        .unwrap();
    let start = expulsion.start(start, Some(filled)).unwrap();
    let error = |steps: usize|
    {
      let end = expulsion.drain(&start, 700.0, 100.0, steps).unwrap().end;
      bottle.gas_state(&gas, &end.bottle).unwrap().pressure / 1.0e6 - 1.0
    };
    let (coarse, fine) = (error(200), error(400));
    assert!(fine.abs() < 1.0e-6, "{fine}");
    // fourth order in the step
    assert!((coarse / fine).log2() > 3.7, "{coarse} {fine}");
    let result = expulsion.drain(&start, 700.0, 100.0, 400).unwrap();
    assert!(relative(result.lowest_pressure, 4.0e5) < 1.0e-6);
    assert!(relative(
      result.end.pressurant_supplied,
      filled.mass - result.end.bottle.mass) < 1.0e-12);
    // the ideal mass is what an adiabatic tank takes, whatever was in it
    assert!(relative(result.end.collapse_factor(), 1.0) < 1.0e-6);
    // a little more liquid, and the gas runs out
    assert!(matches!(
      expulsion.drain(&start, 700.0, 108.0, 200),
      Err(FeedSystemError::StoredGasExhausted { .. })));
  }

  /// The same with a gas that has a covolume.
  #[test]
  fn an_adiabatic_tank_has_a_collapse_factor_of_one()
  {
    let gas = CovolumeGas::<f64>::helium();
    let tank = PressurizedTank::new(
      shape(), StoredLiquid::new(90.0, 1140.0, 0.0).unwrap(),
      UllageHeatTransfer::none(), &gas, &NoVapor);
    let start = tank.initial_state(9.0e4, 95.0, 4.0e5, 0.0).unwrap();
    let bottle = GasBottle::new(2.5, 1.0e3, 300.0).unwrap();
    let regulator = Regulator::new(4.0e5, 0.5, 1.0e5).unwrap();
    let expulsion =
      Expulsion::new(tank, PressurantSupply::Stored { bottle, regulator })
        .unwrap();
    let filled = bottle.filled(&gas, 300.0, 3.0e7).unwrap();
    let start = expulsion.start(start, Some(filled)).unwrap();
    let result = expulsion.drain(&start, 800.0, 100.0, 400).unwrap();
    assert!(relative(result.end.collapse_factor(), 1.0) < 1.0e-6);
  }

  /// Warm oxygen over liquid oxygen. Without heat transfer the collapse factor
  /// is one but for the real gas. A cold wall raises it, but not above the
  /// ratio of saturated to incoming density. Condensation raises it further.
  #[test]
  fn collapse_grows_with_heat_transfer_up_to_the_saturation_rule()
  {
    let oxygen = oxygen::<f64>().unwrap();
    let pressure = 5.0e5;
    let warm = oxygen.state_at_pressure(300.0, pressure).unwrap();
    let factor = |to_wall: f64, to_surface: f64, to_liquid: f64|
    {
      let tank = PressurizedTank::new(
        shape(), StoredLiquid::of(&oxygen, 90.0, pressure).unwrap(),
        UllageHeatTransfer::new(to_wall, to_surface, to_liquid, 2.0e6)
          .unwrap(),
        &NoVapor, &oxygen);
      let start =
        tank.initial_state(1.05e5, 109.5, pressure, pressure).unwrap();
      let expulsion = Expulsion::new(tank, PressurantSupply::Autogenous {
        specific_enthalpy: warm.specific_enthalpy,
        regulator: Regulator::new(pressure, 1.0, 0.0).unwrap(),
      }).unwrap();
      let start = expulsion.start(start, None).unwrap();
      let result = expulsion.drain(&start, 900.0, 100.0, 100).unwrap();
      assert!(relative(result.lowest_pressure, pressure) < 1.0e-4);
      
      result.end.collapse_factor()
    };
    let saturated = oxygen.saturation(pressure).unwrap().vapor.density;
    let bound = saturated / warm.density;
    let adiabatic = factor(0.0, 0.0, 0.0);
    assert!((adiabatic - 1.0).abs() < 0.03, "{adiabatic}");
    let mild = factor(5.0, 0.0, 0.0);
    let strong = factor(20.0, 0.0, 0.0);
    assert!(adiabatic < mild && mild < strong && strong < bound);
    let stirred = factor(20.0, 5.0, 2.0e3);
    assert!(stirred > strong, "{stirred} {strong}");
  }

  /// The same tank calculated outside this repository from the balances at
  /// constant pressure in the unknowns density and volume, instead of
  /// temperature and mass: CoolProp 8.1.0 for oxygen, SciPy's DOP853 and a
  /// tabulated tank wall.
  #[test]
  fn expulsion_agrees_with_an_independent_calculation()
  {
    let oxygen = oxygen::<f64>().unwrap();
    let pressure = 5.0e5;
    let warm = oxygen.state_at_pressure(300.0, pressure).unwrap();
    let tank = PressurizedTank::new(
      shape(), StoredLiquid::of(&oxygen, 90.0, pressure).unwrap(),
      UllageHeatTransfer::new(20.0, 5.0, 2.0e3, 2.0e6).unwrap(),
      &NoVapor, &oxygen);
    let start = tank.initial_state(1.05e5, 109.5, pressure, pressure).unwrap();
    let expulsion = Expulsion::new(tank, PressurantSupply::Autogenous {
      specific_enthalpy: warm.specific_enthalpy,
      regulator: Regulator::new(pressure, 1.0, 0.0).unwrap(),
    }).unwrap();
    let start = expulsion.start(start, None).unwrap();
    let end = expulsion.drain(&start, 900.0, 100.0, 200).unwrap().end;
    for (found, expected) in [
      (end.tank.gas_temperature, 261.436717),
      (end.tank.vapor_mass, 608.895694),
      (end.tank.liquid_mass, 15147.885480),
      (end.tank.wall_excess_energy, 1.69984581e7),
      (end.tank.liquid_excess_energy, 5.18435119e7),
      (end.pressurant_supplied, 685.819403),
      (end.collapse_factor(), 1.35369296),
    ]
    {
      assert!(relative(found, expected) < 2.0e-6, "{found} {expected}");
    }
  }

  /// Condensation takes gas out of the ullage, not cold. With an insulated
  /// wall, the gas stays colder than what flows in, however hard the liquid is
  /// stirred.
  #[test]
  fn condensation_does_not_heat_the_gas()
  {
    let oxygen = oxygen::<f64>().unwrap();
    let pressure = 5.0e5;
    let warm = oxygen.state_at_pressure(300.0, pressure).unwrap();
    for stirring in [2.0e2, 2.0e3, 1.0e4]
    {
      let tank = PressurizedTank::new(
        shape(), StoredLiquid::of(&oxygen, 90.0, pressure).unwrap(),
        UllageHeatTransfer::new(0.0, 5.0, stirring, 1.0).unwrap(),
        &NoVapor, &oxygen);
      let start =
        tank.initial_state(1.0e5, 250.0, pressure, pressure).unwrap();
      let expulsion = Expulsion::new(tank, PressurantSupply::Autogenous {
        specific_enthalpy: warm.specific_enthalpy,
        regulator: Regulator::new(pressure, 1.0, 0.0).unwrap(),
      }).unwrap();
      let start = expulsion.start(start, None).unwrap();
      let end = expulsion.drain(&start, 900.0, 90.0, 180).unwrap().end;
      assert!(end.tank.gas_temperature < 300.0);
      assert!(end.collapse_factor() > 1.0);
    }
  }

  /// With the valve open the error of the pressure falls by e in each time
  /// constant, whatever the gas does; the valve is shut above the set
  /// pressure.
  #[test]
  fn the_regulator_closes_the_error_exponentially()
  {
    let gas = CovolumeGas::<f64>::helium();
    let oxygen = oxygen::<f64>().unwrap();
    let tank = || PressurizedTank::new(
      shape(), StoredLiquid::of(&oxygen, 90.0, 5.0e5).unwrap(),
      UllageHeatTransfer::new(20.0, 5.0, 2000.0, 1.0e4).unwrap(),
      &gas, &oxygen);
    let expulsion = |time_constant: f64|
      Expulsion::new(tank(), PressurantSupply::Autogenous {
        specific_enthalpy:
          oxygen.state_at_pressure(300.0, 5.0e5).unwrap().specific_enthalpy,
        regulator: Regulator::new(5.0e5, time_constant, 0.0).unwrap(),
      }).unwrap();
    let start = |pressure: f64| expulsion(1.0).start(
      tank().initial_state(6.0e4, 150.0, pressure, pressure).unwrap(),
      None).unwrap();
    for time_constant in [0.5, 2.0]
    {
      let run = expulsion(time_constant);
      let end = run.drain(&start(4.5e5), 600.0, 1.0, 100).unwrap().end;
      let pressure = tank().condition(&end.tank).unwrap().pressure;
      let expected = 5.0e5 - 0.5e5 * (-1.0 / time_constant).exp();
      assert!((pressure - expected).abs() < 1.0e-2, "{pressure}");
    }
    // two time constants are the longest step
    let state = start(4.5e5);
    assert!(expulsion(0.5).step(&state, 600.0, 0.0, 1.0).is_ok());
    assert!(expulsion(0.5).step(&state, 600.0, 0.0, 1.01).is_err());
    let shut = expulsion(0.5).rates(&start(5.5e5), 10.0, 0.0).unwrap();
    assert_eq!(shut.pressurant_supplied, 0.0);
  }

  /// Blowdown at a constant drain in one call and in many.
  #[test]
  fn steps_can_be_taken_one_by_one()
  {
    let gas = CovolumeGas::<f64>::helium();
    let tank = PressurizedTank::new(
      shape(), StoredLiquid::new(290.0, 1000.0, 0.0).unwrap(),
      UllageHeatTransfer::new(10.0, 5.0, 0.0, 1.0e4).unwrap(),
      &gas, &NoVapor);
    let start = tank.initial_state(7.0e4, 290.0, 2.0e6, 0.0).unwrap();
    let expulsion = Expulsion::new(tank, PressurantSupply::None).unwrap();
    let start = expulsion.start(start, None).unwrap();
    let whole = expulsion.drain(&start, 500.0, 50.0, 25).unwrap();
    let mut state = start;
    for _ in 0..25
    {
      state = expulsion.step(&state, 500.0, 0.0, 2.0).unwrap();
    }
    assert_eq!(state, whole.end);
    assert!(whole.lowest_pressure < 1.5e6);
    assert!(relative(whole.highest_pressure, 2.0e6) < 1.0e-14);
    assert_eq!(whole.end.pressurant_supplied, 0.0);
  }

  #[test]
  fn single_precision_and_a_step_beyond_the_regulator()
  {
    fn collapse<T: RealField>(steps: usize) -> Result<T, FeedSystemError<T>>
    {
      let real = T::from_f64;
      let oxygen = oxygen::<T>()?;
      let pressure = real(4.0e5);
      let shape =
        TankShape::new(real(4.5), real(3.0), real(30.0), real(3.0))?;
      let liquid = StoredLiquid::of(&oxygen, real(67.0), pressure)?;
      let tank = PressurizedTank::new(
        shape, liquid,
        UllageHeatTransfer::new(
          real(10.0), real(5.0), real(100.0), real(1.0e4))?,
        &NoVapor, &oxygen);
      let mass = real(0.97) * shape.capacity() * liquid.density();
      let expulsion = Expulsion::new(tank, PressurantSupply::Autogenous {
        specific_enthalpy:
          oxygen.state_at_pressure(real(400.0), pressure)?.specific_enthalpy,
        regulator: Regulator::new(pressure, T::one(), T::zero())?,
      })?;
      let start = expulsion.start(
        tank.initial_state(mass, real(150.0), pressure, pressure)?, None)?;
      let result = expulsion.drain(
        &start, mass / real(170.0), real(160.0), steps)?;
      Ok(result.end.collapse_factor())
    }
    let double = collapse::<f64>(100).unwrap();
    assert!(double > 1.0 && double < 1.2);
    let single = collapse::<f32>(100).unwrap();
    assert!(relative(f64::from(single), double) < 1.0e-3);
    assert_eq!(collapse::<f64>(50), Err(FeedSystemError::InvalidArgument {
      name: "time step", value: 3.2 }));
  }

  #[test]
  fn the_end_of_the_liquid_and_of_the_gas_have_names()
  {
    let methane = methane::<f64>().unwrap();
    let tank = PressurizedTank::new(
      shape(), StoredLiquid::of(&methane, 112.0, 5.0e5).unwrap(),
      UllageHeatTransfer::none(), &NoVapor, &methane);
    let start = tank.initial_state(1.0e3, 280.0, 5.0e5, 5.0e5).unwrap();
    let expulsion = Expulsion::new(tank, PressurantSupply::None).unwrap();
    let start = expulsion.start(start, None).unwrap();
    assert_eq!(
      expulsion.drain(&start, 100.0, 20.0, 10),
      Err(FeedSystemError::TankEmpty));
    assert!(expulsion.step(&start, -1.0, 0.0, 1.0).is_err());
    assert!(expulsion.step(&start, 1.0, 0.0, 0.0).is_err());
    assert!(expulsion.drain(&start, 1.0, 1.0, 0).is_err());
    let bottle = BottleState { mass: 1.0, temperature: 300.0 };
    assert!(expulsion.start(start.tank, Some(bottle)).is_err());
    assert!(Regulator::new(0.0_f64, 1.0, 0.0).is_err());
    assert!(Regulator::new(1.0_f64, 0.0, 0.0).is_err());
    assert!(Regulator::new(1.0_f64, 1.0, -1.0).is_err());
  }
}
