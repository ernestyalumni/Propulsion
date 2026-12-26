//! A propellant from the tank to the pump outlet.
//!
//! Derivation: `documents/derivations/EngineCycles.md` section 3. C++ twin:
//! `Cycle/PropellantFeed.h`.

use cosmos_numerical::field::RealField;

use super::super::propellants::{FluidState, Propellant, PropellantError};
use super::super::thermochemistry::reactants::PropellantStream;
use super::super::thermochemistry::species::{Species, ThermodynamicTable};
use super::super::thermochemistry::SolutionStatus;
use super::{positive, CycleError};

/// The temperature at which the enthalpy of a propellant is zero and its heat
/// of formation is quoted, K.
pub const DATUM_TEMPERATURE: f64 = 298.15;

/// Distance of the points from which a compression is continued past the end
/// of the data, as a share of the last pressure. Chosen: the three slopes at
/// the end come out within a percent, see the test.
const CONTINUATION_SPACING: f64 = 0.1;

/// One kilogram of a pure ideal gas at a `temperature` in K. A table of this
/// species alone covers 298.15 K, where the full one has not begun.
pub(super) fn ideal_gas<T: RealField>(species: Species, temperature: T)
  -> Result<PropellantStream<T>, CycleError<T>>
{
  ThermodynamicTable::with_species(&[species]).ok()
    .and_then(|table| PropellantStream::gas(&table, species, temperature))
    .ok_or(CycleError::Thermochemistry {
      place: "pure gas", status: SolutionStatus::TemperatureBelowRange })
}

/// A propellant at rest in its tank.
#[derive(Clone, Copy)]
pub struct PropellantFeed<'a, T: RealField>
{
  fluid: &'a dyn Propellant<T>,
  /// One kilogram at the datum, with its heat of formation.
  datum: PropellantStream<T>,
  species: Option<Species>,
  tank: FluidState<T>,
  highest_pressure: T,
}

/// A pump and what it does to a kilogram.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PumpDuty<T>
{
  /// kg/s
  pub mass_flow: T,
  /// Pa
  pub inlet_pressure: T,
  /// Pa
  pub outlet_pressure: T,
  /// Work per mass without losses, J/kg.
  pub isentropic_work: T,
  /// Shaft work per mass, J/kg.
  pub specific_work: T,
}

impl<T: RealField> PumpDuty<T>
{
  /// No pump: the liquid passes at `pressure`, Pa.
  fn idle(mass_flow: T, pressure: T) -> Self
  {
    Self {
      mass_flow,
      inlet_pressure: pressure,
      outlet_pressure: pressure,
      isentropic_work: T::zero(),
      specific_work: T::zero(),
    }
  }

  /// Taken from the shaft, W.
  pub fn power(&self) -> T { self.mass_flow * self.specific_work }

  /// Pressure rise over the isentropic work, kg/m^3: the density that makes
  /// `dp / rho` the exact work. Zero without a rise.
  pub fn mean_density(&self) -> T
  {
    if !(self.isentropic_work > T::zero())
    {
      return T::zero();
    }
    (self.outlet_pressure - self.inlet_pressure) / self.isentropic_work
  }
}

impl<'a, T: RealField> PropellantFeed<'a, T>
{
  /// `datum` is the propellant where the enthalpy of `fluid` is zero, with its
  /// heat of formation. `species` names it in the table of gases if it is
  /// there. `temperature` in K and `pressure` in Pa are those in the tank.
  pub fn new(
    fluid: &'a dyn Propellant<T>,
    datum: PropellantStream<T>,
    species: Option<Species>,
    temperature: T,
    pressure: T) -> Result<Self, CycleError<T>>
  {
    let tank = fluid.state(temperature, pressure)
      .map_err(|error| CycleError::Propellant { place: "tank", error })?;
    Ok(Self { fluid, datum, species, tank, highest_pressure: T::zero() })
  }

  /// Oxygen, methane or hydrogen: the ideal gas at 298.15 K is the datum.
  pub fn of_species(
    fluid: &'a dyn Propellant<T>,
    species: Species,
    temperature: T,
    pressure: T) -> Result<Self, CycleError<T>>
  {
    let datum = ideal_gas(species, T::from_f64(DATUM_TEMPERATURE))?;
    Self::new(fluid, datum, Some(species), temperature, pressure)
  }

  /// Lets a pump go up to `highest_pressure`, Pa, where the data of the
  /// propellant end earlier. The compression is then continued with a bulk
  /// modulus that is linear in pressure (note, section 3).
  pub fn continued_to(mut self, highest_pressure: T)
    -> Result<Self, CycleError<T>>
  {
    self.highest_pressure = positive("highest pressure", highest_pressure)?;
    Ok(self)
  }

  pub fn fluid(&self) -> &'a dyn Propellant<T> { self.fluid }

  pub fn species(&self) -> Option<Species> { self.species }

  /// The state in the tank.
  pub fn tank(&self) -> &FluidState<T> { &self.tank }

  /// One kilogram at the datum.
  pub fn datum(&self) -> &PropellantStream<T> { &self.datum }

  /// J/kg, heat of formation included.
  pub fn tank_enthalpy(&self) -> T
  {
    self.datum.specific_enthalpy() + self.tank.specific_enthalpy
  }

  /// One kilogram with the enthalpy `specific_enthalpy`, J/kg, heat of
  /// formation included.
  pub fn stream_at(&self, specific_enthalpy: T) -> PropellantStream<T>
  {
    self.datum.with_added_enthalpy(
      specific_enthalpy - self.datum.specific_enthalpy())
  }

  /// A pump from the tank to `outlet_pressure`, Pa.
  pub fn pump(&self, mass_flow: T, outlet_pressure: T, efficiency: T)
    -> Result<PumpDuty<T>, CycleError<T>>
  {
    self.pump_from(&self.tank, mass_flow, outlet_pressure, efficiency)
  }

  /// A pump behind another, from the liquid that has `specific_enthalpy`,
  /// J/kg with the heat of formation, at `inlet_pressure`, Pa. It is idle if
  /// that pressure is enough already. The inlet must lie inside the data of the
  /// propellant; only the outlet may lie above them.
  pub fn second_pump(
    &self,
    specific_enthalpy: T,
    inlet_pressure: T,
    mass_flow: T,
    outlet_pressure: T,
    efficiency: T) -> Result<PumpDuty<T>, CycleError<T>>
  {
    if !(outlet_pressure > inlet_pressure)
    {
      return Ok(PumpDuty::idle(mass_flow, inlet_pressure));
    }
    let inlet = self.fluid
      .state_at_enthalpy(
        specific_enthalpy - self.datum.specific_enthalpy(), inlet_pressure)
      .and_then(|state| state.single_phase())
      .map_err(|error| CycleError::Propellant {
        place: "kick pump inlet", error })?;
    self.pump_from(&inlet, mass_flow, outlet_pressure, efficiency)
  }

  fn pump_from(
    &self,
    inlet: &FluidState<T>,
    mass_flow: T,
    outlet_pressure: T,
    efficiency: T) -> Result<PumpDuty<T>, CycleError<T>>
  {
    if !(outlet_pressure >= inlet.pressure)
    {
      return Err(CycleError::InvalidInput {
        name: "pump outlet pressure", value: outlet_pressure });
    }
    if outlet_pressure == inlet.pressure
    {
      return Ok(PumpDuty::idle(mass_flow, outlet_pressure));
    }
    let end = self.isentropic_enthalpy(inlet.specific_entropy, outlet_pressure)
      .map_err(|error| CycleError::Propellant {
        place: "pump outlet", error })?;
    let isentropic_work = end - inlet.specific_enthalpy;
    Ok(PumpDuty {
      mass_flow,
      inlet_pressure: inlet.pressure,
      outlet_pressure,
      isentropic_work,
      specific_work: isentropic_work / efficiency,
    })
  }

  /// The enthalpy at the end of an isentrope, J/kg on the scale of the fluid,
  /// continued past the data where that was asked for.
  fn isentropic_enthalpy(&self, specific_entropy: T, pressure: T)
    -> Result<T, PropellantError<T>>
  {
    let found = self.fluid.isentropic_enthalpy(specific_entropy, pressure);
    match found
    {
      Err(PropellantError::PressureOutOfRange { highest, .. }) =>
      {
        if pressure <= self.highest_pressure
        {
          return continued_enthalpy(
            |p| self.fluid.isentropic_enthalpy(specific_entropy, p),
            highest, pressure);
        }
        Err(PropellantError::PressureOutOfRange {
          pressure, highest: highest.maximum(self.highest_pressure) })
      }
      other => other,
    }
  }
}

/// The enthalpy of an isentrope at a `pressure` above `end`, where the data
/// stop. The bulk modulus `K = -v dp/dv` is continued linearly:
///
/// ```text
/// v = v0 (1 + K' (p - p0)/K0)^(-1/K'),   h = h0 + integral of v dp.
/// ```
///
/// `v0`, `K0` and `K'` come from the cubic through the last four points of
/// `enthalpy`, because `dh/dp = v` on an isentrope.
fn continued_enthalpy<T, F>(enthalpy: F, end: T, pressure: T)
  -> Result<T, PropellantError<T>>
where
  T: RealField,
  F: Fn(T) -> Result<T, PropellantError<T>>,
{
  let one = T::one();
  let number = T::from_f64;
  let step = end * number(CONTINUATION_SPACING);
  let last = enthalpy(end)?;
  // backward differences of order one to three
  let mut values = [last, T::zero(), T::zero(), T::zero()];
  for (k, value) in values.iter_mut().enumerate().skip(1)
  {
    *value = enthalpy(end - number(k as f64) * step)?;
  }
  let [h0, h1, h2, h3] = values;
  let first = h0 - h1;
  let second = h0 - number(2.0) * h1 + h2;
  let third = h0 - number(3.0) * (h1 - h2) - h3;
  let volume = (first + second / number(2.0) + third / number(3.0)) / step;
  let slope = (second + third) / (step * step);
  let curvature = third / (step * step * step);
  let modulus = -volume / slope;
  let modulus_slope = volume * curvature / (slope * slope) - one;
  let stiffening = one + modulus_slope * (pressure - end) / modulus;
  let exponent = one - one / modulus_slope;
  Ok(last + volume * modulus / (modulus_slope - one)
    * (stiffening.power(exponent) - one))
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::liquid_engine::propellants::substances::{methane, oxygen};
  use crate::liquid_engine::thermochemistry::species::Species;

  #[test]
  fn a_compression_continued_from_early_data_meets_the_later_data()
  {
    // Stop at 60 MPa and go on to 80 and 100 MPa, where data are left. The
    // error grows with the fourth power of the distance.
    let (oxygen, methane) =
      (oxygen::<f64>().unwrap(), methane::<f64>().unwrap());
    let cases: [(&dyn Propellant<f64>, f64, f64, f64); 3] =
      [(&oxygen, 70.0, 80.0e6, 3.0e-5), (&oxygen, 90.0, 80.0e6, 6.0e-5),
        (&methane, 111.0, 100.0e6, 3.0e-4)];
    for (fluid, temperature, pressure, tolerance) in cases
    {
      let entropy = fluid.state(temperature, 4.0e5).unwrap().specific_entropy;
      let along = |p: f64| fluid.isentropic_enthalpy(entropy, p);
      let continued = continued_enthalpy(along, 60.0e6, pressure).unwrap();
      let rise = along(pressure).unwrap() - along(60.0e6).unwrap();
      let error = (continued - along(pressure).unwrap()) / rise;
      assert!(error.abs() < tolerance, "{temperature} K: {error:e}");
    }
  }

  #[test]
  fn the_continuation_starts_with_the_volume_at_the_end_of_the_data()
  {
    // dh = v dp on an isentrope, and the equation has its own density there
    let fluid = oxygen::<f64>().unwrap();
    let state = fluid.state(100.0, 80.0e6).unwrap();
    let along = |p: f64|
      fluid.isentropic_enthalpy(state.specific_entropy, p);
    let rise = continued_enthalpy(along, 80.0e6, 80.02e6).unwrap()
      - along(80.0e6).unwrap();
    // half of the step over the bulk modulus, near 1.5 GPa, is 7e-6
    let volume = rise / 2.0e4;
    assert!((volume * state.density - 1.0).abs() < 2.0e-5, "{volume}");
  }

  #[test]
  fn a_continued_oxygen_pump_agrees_with_the_equation_past_its_range()
  {
    // CoolProp 8.1.0, HEOS::Oxygen with its limits switched off, liquid from
    // 95 K and 80 MPa along the isentrope to 120 MPa: 31.7377 kJ/kg.
    let fluid = oxygen::<f64>().unwrap();
    let state = fluid.state(95.0, 80.0e6).unwrap();
    let continued = continued_enthalpy(
      |p| fluid.isentropic_enthalpy(state.specific_entropy, p),
      80.0e6, 120.0e6).unwrap();
    let rise = continued - state.specific_enthalpy;
    assert!((rise / 31.7377e3 - 1.0).abs() < 2.0e-4, "{rise}");
  }

  #[test]
  fn a_pump_past_the_data_is_refused_unless_it_was_asked_for()
  {
    let fluid = oxygen::<f64>().unwrap();
    let feed = PropellantFeed::of_species(
      &fluid, Species::Oxygen, 70.0, 4.0e5).unwrap();
    let refused = feed.pump(1.0, 90.0e6, 0.7);
    assert!(matches!(refused, Err(CycleError::Propellant {
      error: PropellantError::PressureOutOfRange { .. }, .. })));
    let feed = feed.continued_to(100.0e6).unwrap();
    assert!(feed.pump(1.0, 90.0e6, 0.7).is_ok());
    // the error names the limit that was declared
    assert!(matches!(feed.pump(1.0, 101.0e6, 0.7),
      Err(CycleError::Propellant {
        error: PropellantError::PressureOutOfRange { highest, .. }, .. })
        if highest == 100.0e6));
    assert!(feed.continued_to(f64::NAN).is_err());
  }

  #[test]
  fn the_work_of_a_pump_is_near_that_of_an_incompressible_liquid()
  {
    let fluid = oxygen::<f64>().unwrap();
    let feed = PropellantFeed::of_species(
      &fluid, Species::Oxygen, 70.0, 4.0e5).unwrap();
    let duty = feed.pump(2.0, 60.0e6, 0.8).unwrap();
    let density = duty.mean_density();
    // between the density in the tank and 4 % more: K is about 1.5 GPa
    assert!(density > feed.tank().density);
    assert!(density < 1.04 * feed.tank().density);
    let expected = 2.0 * (60.0e6 - 4.0e5) / (density * 0.8);
    assert!((duty.power() / expected - 1.0).abs() < 1.0e-14);
    // the outlet of the pump, seen by the propellant module
    let end = crate::liquid_engine::propellants::process::compress(
      &fluid, feed.tank(), 60.0e6, 0.8).unwrap();
    assert!((duty.specific_work / end.enthalpy_rise - 1.0).abs() < 1.0e-12);
  }

  #[test]
  fn two_pumps_in_line_need_a_little_more_than_one()
  {
    // the second pump lifts liquid that the losses of the first have warmed
    let fluid = methane::<f64>().unwrap();
    let feed = PropellantFeed::of_species(
      &fluid, Species::Methane, 111.0, 4.0e5).unwrap();
    let whole = feed.pump(1.0, 60.0e6, 0.7).unwrap().specific_work;
    let first = feed.pump(1.0, 30.0e6, 0.7).unwrap().specific_work;
    let second = feed.second_pump(
      feed.tank_enthalpy() + first, 30.0e6, 1.0, 60.0e6, 0.7).unwrap();
    let ratio = (first + second.specific_work) / whole;
    assert!(ratio > 1.0 && ratio < 1.03, "{ratio}");
  }
}
