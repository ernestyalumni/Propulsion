//! Ideal rocket performance: chamber, throat and exit of an infinite-area
//! combustor (derivation note, section 6).
//!
//! The gas leaves the chamber at rest, at the enthalpy the propellants brought
//! and the assigned pressure, and expands in steady one-dimensional flow
//! without heat loss or friction. So everywhere in the nozzle
//!
//! ```text
//! s = s_c,    h + u^2 / 2 = h_c,    rho u A = constant,
//! ```
//!
//! and the state at a pressure follows from the entropy alone. The chemistry
//! is an assumption: in equilibrium everywhere, or frozen from the chamber or
//! the throat on. A real nozzle lies between them.
//! C++ twin: `Thermochemistry/RocketPerformance.h`.

use cosmos_numerical::field::RealField;

use super::equilibrium::{
  equilibrium, CarbonPhase, StartingPoint, RESIDUAL_TOLERANCE_IN_EPSILONS};
use super::gas_state::{frozen_state, AssignedState, GasState};
use super::reactants::PropellantStream;
use super::species::ThermodynamicTable;
use super::SolutionStatus;

/// Standard acceleration of free fall, m/s^2, exact by definition (3rd CGPM,
/// 1901). It only converts an exhaust velocity to seconds.
pub const STANDARD_GRAVITY: f64 = 9.80665;

/// What fixes the end of the nozzle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NozzleExit<T: RealField>
{
  /// Exit area over throat area, at least 1.
  AreaRatio(T),
  /// Static pressure in the exit plane, Pa, below that of the throat.
  Pressure(T),
}

/// How the composition follows the expansion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpansionChemistry
{
  /// Equilibrium at every pressure: reactions are infinitely fast.
  Shifting,
  /// The composition of the chamber everywhere: reactions stop at once.
  FrozenFromChamber,
  /// Equilibrium up to the throat, the composition of the throat after it. The
  /// frozen speed of sound is higher, so this gas would choke a little behind
  /// the throat, with up to 0.2 % more flux; `c*` ignores that.
  FrozenFromThroat,
}

/// The gas in one cross-section of the nozzle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NozzleStation<T: RealField>
{
  /// Static state: temperature and pressure of the moving gas.
  pub state: GasState<T>,
  /// m/s.
  pub velocity: T,
  /// Velocity over `state.speed_of_sound`.
  pub mach: T,
  /// Area over throat area.
  pub area_ratio: T,
}

impl<T: RealField> NozzleStation<T>
{
  fn failed(status: SolutionStatus) -> Self
  {
    let none = T::zero() / T::zero();
    Self
    {
      state: GasState::failed(status, 0),
      velocity: none,
      mach: none,
      area_ratio: none,
    }
  }
}

/// Performance of one nozzle at its design chamber pressure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RocketPerformance<T: RealField>
{
  /// `Converged`, or why there is no answer; then all velocities are NaN.
  pub status: SolutionStatus,
  /// Gas at rest in the chamber. Kept when only the nozzle has no answer.
  pub chamber: GasState<T>,
  /// Where the mass flux is largest.
  pub throat: NozzleStation<T>,
  /// The end of the nozzle, flowing full.
  pub exit: NozzleStation<T>,
  /// `c* = p_c A_t / m_dot`, m/s.
  pub characteristic_velocity: T,
  /// Thrust in vacuum over mass flow, `u_e + p_e A_e / m_dot`, m/s.
  pub vacuum_exhaust_velocity: T,
}

impl<T: RealField> RocketPerformance<T>
{
  fn failed(status: SolutionStatus, chamber: GasState<T>) -> Self
  {
    let none = T::zero() / T::zero();
    Self
    {
      status,
      chamber,
      throat: NozzleStation::failed(status),
      exit: NozzleStation::failed(status),
      characteristic_velocity: none,
      vacuum_exhaust_velocity: none,
    }
  }

  /// Thrust over mass flow against `ambient_pressure`, m/s. The nozzle must
  /// flow full: separation is not looked at.
  pub fn effective_exhaust_velocity(&self, ambient_pressure: T) -> T
  {
    self.vacuum_exhaust_velocity
      - ambient_pressure / (self.exit.state.density * self.exit.velocity)
  }

  /// `C_F = F / (p_c A_t)`.
  pub fn thrust_coefficient(&self, ambient_pressure: T) -> T
  {
    self.effective_exhaust_velocity(ambient_pressure)
      / self.characteristic_velocity
  }

  /// `C_F` against no ambient pressure.
  pub fn vacuum_thrust_coefficient(&self) -> T
  {
    self.vacuum_exhaust_velocity / self.characteristic_velocity
  }

  /// Specific impulse against `ambient_pressure`, s.
  pub fn specific_impulse(&self, ambient_pressure: T) -> T
  {
    self.effective_exhaust_velocity(ambient_pressure)
      / T::from_f64(STANDARD_GRAVITY)
  }

  /// Specific impulse against no ambient pressure, s.
  pub fn vacuum_specific_impulse(&self) -> T
  {
    self.vacuum_exhaust_velocity / T::from_f64(STANDARD_GRAVITY)
  }
}

const MAXIMUM_THROAT_ITERATIONS: usize = 100;
const MAXIMUM_EXIT_ITERATIONS: usize = 200;
/// Tolerance on `ln(A / A_t)`, in machine epsilons: 3.6e-12 in `f64`, four
/// times what the residuals of two states may leave.
const AREA_TOLERANCE_IN_EPSILONS: f64 = 16384.0;

/// The performance of `propellants` (one kilogram of the mixture that enters)
/// burnt at `chamber_pressure`, Pa.
pub fn rocket_performance<T: RealField>(
  table: &ThermodynamicTable<T>,
  propellants: &PropellantStream<T>,
  chamber_pressure: T,
  nozzle_exit: NozzleExit<T>,
  chemistry: ExpansionChemistry,
  carbon_phase: CarbonPhase) -> RocketPerformance<T>
{
  let chamber = equilibrium(
    table,
    propellants.element_amounts(),
    AssignedState::SpecificEnthalpy(propellants.specific_enthalpy()),
    chamber_pressure,
    carbon_phase,
    &StartingPoint::cold());
  if !chamber.is_converged()
  {
    return RocketPerformance::failed(chamber.status, chamber);
  }
  let nozzle = Nozzle { table, chamber, chemistry, carbon_phase };
  let throat = nozzle.throat();
  if !throat.state.is_converged()
  {
    return RocketPerformance::failed(throat.state.status, chamber);
  }
  let exit = nozzle.exit(&throat, nozzle_exit);
  if !exit.state.is_converged()
  {
    return RocketPerformance::failed(exit.state.status, chamber);
  }
  RocketPerformance
  {
    status: SolutionStatus::Converged,
    chamber,
    throat,
    exit,
    characteristic_velocity:
      chamber.pressure / (throat.state.density * throat.velocity),
    vacuum_exhaust_velocity: exit.velocity
      + exit.state.pressure / (exit.state.density * exit.velocity),
  }
}

struct Nozzle<'a, T: RealField>
{
  table: &'a ThermodynamicTable<T>,
  chamber: GasState<T>,
  chemistry: ExpansionChemistry,
  carbon_phase: CarbonPhase,
}

impl<'a, T: RealField> Nozzle<'a, T>
{
  /// The state on the isentrope of the chamber at `pressure`, started from
  /// `near`. `composition_is_fixed` keeps the composition of `near`.
  fn state(
    &self,
    pressure: T,
    near: &GasState<T>,
    composition_is_fixed: bool) -> GasState<T>
  {
    let entropy = AssignedState::SpecificEntropy(self.chamber.specific_entropy);
    let temperature = near.temperature * (pressure / near.pressure)
      .power(near.isentropic_temperature_exponent());
    if composition_is_fixed
    {
      return frozen_state(
        self.table, &near.composition, entropy, pressure, temperature);
    }
    equilibrium(
      self.table,
      &self.chamber.element_amounts,
      entropy,
      pressure,
      self.carbon_phase,
      &StartingPoint::near(near, temperature))
  }

  /// `u^2 = 2 (h_c - h)`.
  fn velocity(&self, state: &GasState<T>) -> T
  {
    let drop = self.chamber.specific_enthalpy - state.specific_enthalpy;
    (T::from_f64(2.0) * drop).square_root()
  }

  fn station(&self, state: GasState<T>, throat_mass_flux: T)
    -> NozzleStation<T>
  {
    let velocity = self.velocity(&state);
    NozzleStation
    {
      state,
      velocity,
      mach: velocity / state.speed_of_sound,
      area_ratio: throat_mass_flux / (state.density * velocity),
    }
  }

  /// The pressure of largest mass flux `G = rho u`.
  ///
  /// `d ln G / d ln p = (1 - 1/M^2) / gamma_s`, so the flux is stationary where
  /// the flow is sonic. The step `p (1 + gamma_s M^2) / (1 + gamma_s)`
  /// (RP-1311 Eq. 6.17) is Newton's for a constant exponent. Where graphite
  /// appears or vanishes the speed of sound jumps, and the largest flux may
  /// sit at the jump: then no step helps, and the bracket closes on it.
  fn throat(&self) -> NozzleStation<T>
  {
    let one = T::one();
    let two = T::from_f64(2.0);
    let is_fixed = self.chemistry == ExpansionChemistry::FrozenFromChamber;
    let epsilon = T::machine_epsilon();
    // The flux is stationary, so an error d in M^2 costs only d^2 in c*.
    let sonic_tolerance = epsilon.square_root();
    let bracket_tolerance =
      T::from_f64(RESIDUAL_TOLERANCE_IN_EPSILONS) * epsilon;
    let exponent = if is_fixed
    {
      self.chamber.frozen_heat_capacity_ratio()
    }
    else
    {
      self.chamber.isentropic_exponent
    };
    let mut lower = T::zero();
    let mut upper = self.chamber.pressure;
    let mut pressure =
      upper * (two / (exponent + one)).power(exponent / (exponent - one));
    let mut near = self.chamber;
    for _ in 0..MAXIMUM_THROAT_ITERATIONS
    {
      let state = self.state(pressure, &near, is_fixed);
      if !state.is_converged()
      {
        return NozzleStation::failed(state.status);
      }
      let velocity = self.velocity(&state);
      let mach = velocity / state.speed_of_sound;
      let square = mach * mach;
      if square > one { lower = pressure; } else { upper = pressure; }
      if (square - one).absolute_value() <= sonic_tolerance
        || upper - lower <= bracket_tolerance * upper
      {
        return self.station(state, state.density * velocity);
      }
      let gamma = state.isentropic_exponent;
      pressure = pressure * (one + gamma * square) / (one + gamma);
      if !(pressure > lower && pressure < upper)
      {
        pressure = (lower + upper) / two;
      }
      near = state;
    }
    NozzleStation::failed(SolutionStatus::NotConverged)
  }

  fn exit(&self, throat: &NozzleStation<T>, nozzle_exit: NozzleExit<T>)
    -> NozzleStation<T>
  {
    let is_fixed = self.chemistry != ExpansionChemistry::Shifting;
    let throat_mass_flux = throat.state.density * throat.velocity;
    match nozzle_exit
    {
      NozzleExit::Pressure(pressure) =>
      {
        if !(pressure > T::zero())
        {
          return NozzleStation::failed(SolutionStatus::InvalidInput);
        }
        if !(pressure < throat.state.pressure)
        {
          return NozzleStation::failed(SolutionStatus::NotChoked);
        }
        self.station(
          self.state(pressure, &throat.state, is_fixed), throat_mass_flux)
      },
      NozzleExit::AreaRatio(area_ratio) =>
        self.exit_at_area_ratio(throat, throat_mass_flux, area_ratio, is_fixed),
    }
  }

  /// The supersonic state with a given area.
  ///
  /// With `x = ln(p_t / p)`, `d ln A / d x = (M^2 - 1) / (gamma_s M^2)` rises
  /// from 0 at the throat, so `ln A` is convex in `x` and Newton's method comes
  /// down to the root from the right. The start is the fit of RP-1311
  /// Eqs. 6.21-6.22. A bracket keeps the steps honest where the exponent
  /// changes fast or the isentrope leaves the range of the data.
  fn exit_at_area_ratio(
    &self,
    throat: &NozzleStation<T>,
    throat_mass_flux: T,
    area_ratio: T,
    is_fixed: bool) -> NozzleStation<T>
  {
    let zero = T::zero();
    let one = T::one();
    let two = T::from_f64(2.0);
    if !(area_ratio >= one) || !area_ratio.is_finite()
    {
      return NozzleStation::failed(SolutionStatus::InvalidInput);
    }
    if area_ratio == one
    {
      return *throat;
    }
    let tolerance =
      T::from_f64(AREA_TOLERANCE_IN_EPSILONS) * T::machine_epsilon();
    let target = area_ratio.natural_logarithm();
    let mut expansion = if area_ratio < two
    {
      (T::from_f64(3.294) * target * target + T::from_f64(1.535) * target)
        .square_root()
    }
    else
    {
      throat.state.isentropic_exponent + T::from_f64(1.4) * target
        - (self.chamber.pressure / throat.state.pressure).natural_logarithm()
    };
    let mut lower = zero;
    let mut upper = zero;
    let mut has_upper = false;
    let mut upper_is_too_cold = false;
    let mut near = throat.state;
    for _ in 0..MAXIMUM_EXIT_ITERATIONS
    {
      let pressure = throat.state.pressure * (-expansion).exponential();
      let state = self.state(pressure, &near, is_fixed);
      let is_too_cold = state.status == SolutionStatus::TemperatureBelowRange;
      if !state.is_converged() && !is_too_cold
      {
        return NozzleStation::failed(state.status);
      }
      let station = self.station(state, throat_mass_flux);
      let excess = station.area_ratio.natural_logarithm() - target;
      if excess.absolute_value() <= tolerance
      {
        return station;
      }
      if is_too_cold || excess > zero
      {
        upper = expansion;
        has_upper = true;
        upper_is_too_cold = is_too_cold;
      }
      else
      {
        lower = expansion;
      }
      if has_upper && upper - lower <= tolerance * upper
      {
        // The area is continuous in the pressure, so a closed bracket holds
        // the root, unless its upper end is only the end of the data.
        if upper_is_too_cold
        {
          return NozzleStation::failed(SolutionStatus::TemperatureBelowRange);
        }
        return station;
      }
      let square = station.mach * station.mach;
      let mut next = expansion
        - excess * station.state.isentropic_exponent * square / (square - one);
      if !(square > one && next > lower && (!has_upper || next < upper))
      {
        next = if has_upper
        {
          (lower + upper) / two
        }
        else
        {
          two * expansion
        };
      }
      if !is_too_cold
      {
        near = state;
      }
      expansion = next;
    }
    NozzleStation::failed(SolutionStatus::NotConverged)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use super::super::effective_gamma::{
    constant_gamma_pressure_ratio, constant_gamma_vacuum_thrust_coefficient};
  use super::super::gas_state::Composition;
  use super::super::species::{Species, UNIVERSAL_GAS_CONSTANT};
  use crate::solid_rocket_motor::combustion_products::flow_function;

  type Stream = PropellantStream<f64>;

  const CHEMISTRIES: [ExpansionChemistry; 3] = [
    ExpansionChemistry::Shifting, ExpansionChemistry::FrozenFromChamber,
    ExpansionChemistry::FrozenFromThroat];

  fn mixture(fuel: Stream, mixture_ratio: f64) -> Stream
  {
    Stream::mixed(&Stream::liquid_oxygen(), &fuel, mixture_ratio).unwrap()
  }

  /// State, velocity and mass flux of the expansion at another pressure.
  fn flux_at(
    table: &ThermodynamicTable<f64>,
    performance: &RocketPerformance<f64>,
    composition: Option<&Composition<f64>>,
    pressure: f64,
    phase: CarbonPhase) -> (GasState<f64>, f64, f64)
  {
    let chamber = &performance.chamber;
    let entropy = AssignedState::SpecificEntropy(chamber.specific_entropy);
    let state = match composition
    {
      Some(gas) => frozen_state(table, gas, entropy, pressure, 2000.0),
      None => equilibrium(table, &chamber.element_amounts, entropy, pressure,
        phase, &StartingPoint::cold()),
    };
    assert!(state.is_converged());
    let velocity =
      (2.0 * (chamber.specific_enthalpy - state.specific_enthalpy)).sqrt();
    (state, velocity, state.density * velocity)
  }

  #[test]
  fn a_monatomic_gas_follows_the_constant_gamma_formulas()
  {
    // Hydrogen atoms that may not recombine have cp = 5/2 R up to 1000 K, so
    // gamma = 5/3 exactly. Then A/A_t = 3 is Mach 3, T_e = T_c/4 and
    // p_e = p_c/32.
    let table = ThermodynamicTable::<f64>::with_species(
      &[Species::HydrogenAtom]).unwrap();
    let gas = Stream::gas(&table, Species::HydrogenAtom, 1000.0).unwrap();
    for chemistry in CHEMISTRIES
    {
      let found = rocket_performance(&table, &gas, 2.0e6,
        NozzleExit::AreaRatio(3.0), chemistry, CarbonPhase::GasOnly);
      assert_eq!(found.status, SolutionStatus::Converged);
      let close = |a: f64, b: f64|
        assert!((a / b - 1.0).abs() < 1.0e-10, "{a} {b}");
      let gamma: f64 = 5.0 / 3.0;
      close(found.chamber.temperature, 1000.0);
      close(found.throat.state.pressure, 2.0e6 * 0.75_f64.powf(2.5));
      close(found.throat.state.temperature, 750.0);
      close(found.exit.mach, 3.0);
      close(found.exit.state.temperature, 250.0);
      close(found.exit.state.pressure, 2.0e6 / 32.0);
      let gas_constant = UNIVERSAL_GAS_CONSTANT / 1.00794e-3;
      close(found.characteristic_velocity,
        (gas_constant * 1000.0).sqrt() / flow_function(gamma));
      close(found.vacuum_thrust_coefficient(),
        constant_gamma_vacuum_thrust_coefficient(gamma, 3.0));
      close(found.exit.state.pressure / 2.0e6,
        constant_gamma_pressure_ratio(gamma, 3.0));
    }
  }

  #[test]
  fn the_mass_flux_is_largest_at_the_throat()
  {
    let table = ThermodynamicTable::<f64>::new();
    for (fuel, ratio, pressure) in [
      (Stream::liquid_methane(), 3.6, 3.0e7),
      (Stream::liquid_methane(), 0.4, 5.0e7),
      (Stream::liquid_hydrogen(), 6.0, 2.0e7), (Stream::rp_1(), 2.4, 1.0e5)]
    {
      for chemistry in CHEMISTRIES
      {
        let found = rocket_performance(&table, &mixture(fuel, ratio), pressure,
          NozzleExit::AreaRatio(10.0), chemistry, CarbonPhase::GasOnly);
        let throat = &found.throat;
        assert!((throat.mach - 1.0).abs() < 1.0e-8);
        assert_eq!(throat.area_ratio, 1.0);
        let gas = (chemistry == ExpansionChemistry::FrozenFromChamber)
          .then_some(&found.chamber.composition);
        let flux = throat.state.density * throat.velocity;
        for factor in [0.9, 0.99, 0.999, 1.001, 1.01, 1.1]
        {
          let other = flux_at(&table, &found, gas,
            throat.state.pressure * factor, CarbonPhase::GasOnly).2;
          assert!(other < flux);
          // The flux is stationary: its loss is of second order.
          assert!(1.0 - other / flux < 1.2 * f64::powi(factor - 1.0, 2));
        }
      }
    }
  }

  #[test]
  fn entropy_energy_and_mass_are_conserved_and_the_momentum_balance_closes()
  {
    let table = ThermodynamicTable::<f64>::new();
    for (fuel, ratio, pressure) in [
      (Stream::liquid_methane(), 3.6, 3.0e7),
      (Stream::liquid_hydrogen(), 6.0, 2.0e7), (Stream::rp_1(), 2.4, 1.0e7)]
    {
      for chemistry in CHEMISTRIES
      {
        let found = rocket_performance(&table, &mixture(fuel, ratio), pressure,
          NozzleExit::AreaRatio(25.0), chemistry, CarbonPhase::GasOnly);
        let chamber = &found.chamber;
        for station in [&found.throat, &found.exit]
        {
          let state = &station.state;
          let total =
            state.specific_enthalpy + station.velocity * station.velocity / 2.0;
          assert!((total - chamber.specific_enthalpy).abs() < 1.0e-4);
          assert!((state.specific_entropy / chamber.specific_entropy - 1.0)
            .abs() < 1.0e-12);
          let mass_flow = state.density * station.velocity * station.area_ratio;
          assert!((mass_flow * found.characteristic_velocity / pressure - 1.0)
            .abs() < 1.0e-12);
        }
        assert!((found.exit.area_ratio / 25.0 - 1.0).abs() < 1.0e-11);

        // Euler's equation u du = -v dp, integrated by Simpson's rule in ln p
        // from the throat on, must give the velocity the energy balance gave.
        let gas = match chemistry
        {
          ExpansionChemistry::Shifting => None,
          _ => Some(&found.throat.state.composition),
        };
        let intervals = 64;
        let first = found.throat.state.pressure.ln();
        let last = found.exit.state.pressure.ln();
        let step = (last - first) / intervals as f64;
        let mut work = 0.0;
        for k in 0..=intervals
        {
          let weight = if k == 0 || k == intervals { 1.0 }
            else if k % 2 == 1 { 4.0 } else { 2.0 };
          let p = (first + step * k as f64).exp();
          let state = flux_at(&table, &found, gas, p, CarbonPhase::GasOnly).0;
          work -= weight * step / 3.0 * p / state.density;
        }
        let gained = (found.exit.velocity * found.exit.velocity
          - found.throat.velocity * found.throat.velocity) / 2.0;
        assert!((work / gained - 1.0).abs() < 1.0e-7, "{work} {gained}");
      }
    }
  }

  #[test]
  fn shifting_flow_outperforms_frozen_flow()
  {
    // Recombination returns heat of dissociation to the flow. Frozen flow
    // from the throat lies between.
    let table = ThermodynamicTable::<f64>::new();
    for (fuel, ratio) in
      [(Stream::liquid_methane(), 3.6), (Stream::liquid_hydrogen(), 6.0)]
    {
      let [shifting, chamber, throat] = CHEMISTRIES.map(|chemistry| {
        rocket_performance(&table, &mixture(fuel, ratio), 1.0e7,
          NozzleExit::AreaRatio(50.0), chemistry, CarbonPhase::GasOnly)
      });
      assert!(
        shifting.characteristic_velocity > chamber.characteristic_velocity);
      assert_eq!(shifting.characteristic_velocity,
        throat.characteristic_velocity);
      assert!(
        shifting.vacuum_exhaust_velocity > throat.vacuum_exhaust_velocity);
      assert!(throat.vacuum_exhaust_velocity > chamber.vacuum_exhaust_velocity);
      assert!(shifting.exit.state.temperature > throat.exit.state.temperature);
    }
  }

  #[test]
  fn an_exit_given_by_its_pressure_is_the_same_exit()
  {
    let table = ThermodynamicTable::<f64>::new();
    let propellants = mixture(Stream::liquid_methane(), 3.4);
    for chemistry in CHEMISTRIES
    {
      for area_ratio in [1.0001, 1.2, 1.999, 2.0, 7.0, 40.0, 300.0]
      {
        let solve = |nozzle_exit| rocket_performance(&table, &propellants,
          1.0e7, nozzle_exit, chemistry, CarbonPhase::GasOnly);
        let first = solve(NozzleExit::AreaRatio(area_ratio));
        assert!(first.exit.mach > 1.0);
        let second = solve(NozzleExit::Pressure(first.exit.state.pressure));
        assert!((second.exit.area_ratio / area_ratio - 1.0).abs() < 1.0e-11);
        assert!((second.vacuum_exhaust_velocity
          / first.vacuum_exhaust_velocity - 1.0).abs() < 1.0e-12);
      }
    }
  }

  #[test]
  fn thrust_is_momentum_flux_plus_pressure_on_the_exit()
  {
    let table = ThermodynamicTable::<f64>::new();
    let found = rocket_performance(&table,
      &mixture(Stream::liquid_methane(), 3.6), 3.0e7,
      NozzleExit::AreaRatio(35.0), ExpansionChemistry::Shifting,
      CarbonPhase::GasOnly);
    let throat_area = 0.04;
    let mass_flow = 3.0e7 * throat_area / found.characteristic_velocity;
    let exit = &found.exit;
    for ambient in [0.0, 610.0, 101325.0]
    {
      let thrust = mass_flow * exit.velocity
        + (exit.state.pressure - ambient) * 35.0 * throat_area;
      let from_coefficient =
        found.thrust_coefficient(ambient) * 3.0e7 * throat_area;
      let from_impulse =
        found.specific_impulse(ambient) * STANDARD_GRAVITY * mass_flow;
      assert!((from_coefficient / thrust - 1.0).abs() < 1.0e-11);
      assert!((from_impulse / thrust - 1.0).abs() < 1.0e-11);
    }
    assert_eq!(found.vacuum_specific_impulse(), found.specific_impulse(0.0));
    // The best exit pressure for a given ambient pressure is that pressure.
    let impulse = |p: f64| rocket_performance(&table,
      &mixture(Stream::liquid_methane(), 3.6), 3.0e7, NozzleExit::Pressure(p),
      ExpansionChemistry::Shifting, CarbonPhase::GasOnly)
      .specific_impulse(101325.0);
    assert!(impulse(101325.0) > impulse(0.97 * 101325.0));
    assert!(impulse(101325.0) > impulse(1.03 * 101325.0));
  }

  #[test]
  fn a_throat_may_sit_where_soot_appears()
  {
    // At this mixture ratio the gas is clean in the chamber and reaches the
    // soot boundary at the throat: subsonic by the speed of sound without
    // graphite, supersonic by the lower one with it. The largest flux is at
    // the corner.
    let table = ThermodynamicTable::<f64>::new();
    let phase = CarbonPhase::GraphiteAllowed;
    let found = rocket_performance(&table,
      &mixture(Stream::liquid_methane(), 1.0145), 1.0e7,
      NozzleExit::AreaRatio(5.0), ExpansionChemistry::Shifting, phase);
    assert_eq!(found.status, SolutionStatus::Converged);
    assert_eq!(found.chamber.composition.graphite_amount, 0.0);
    assert!(found.exit.state.composition.graphite_amount > 0.0);
    let throat = &found.throat;
    let flux = throat.state.density * throat.velocity;
    let (above, fast, flux_above) = flux_at(&table, &found, None,
      throat.state.pressure * (1.0 + 1.0e-6), phase);
    let (below, slow, flux_below) = flux_at(&table, &found, None,
      throat.state.pressure * (1.0 - 1.0e-6), phase);
    assert!(fast < above.speed_of_sound && slow > below.speed_of_sound);
    assert_eq!(above.composition.graphite_amount, 0.0);
    assert!(below.composition.graphite_amount > 0.0);
    assert!(flux_above < flux && flux_below < flux);
  }

  #[test]
  fn a_nozzle_too_long_for_the_data_never_passes_for_a_shorter_one()
  {
    // The data end at 300 K. Past the area ratio that reaches it the bracket
    // closes on the end of the data, from either side, and the last state it
    // saw may have converged: at another area ratio than the one asked for.
    let table = ThermodynamicTable::<f64>::new();
    let mut counts = [0, 0];
    for (fuel, ratio) in [(Stream::liquid_methane(), 0.3),
      (Stream::liquid_methane(), 1.0), (Stream::liquid_hydrogen(), 1.0),
      (Stream::liquid_methane(), 60.0)]
    {
      for chemistry in CHEMISTRIES
      {
        for k in 0..14
        {
          let area_ratio = 3.0 * f64::powf(1.6, k as f64);
          let found = rocket_performance(&table, &mixture(fuel, ratio), 1.0e7,
            NozzleExit::AreaRatio(area_ratio), chemistry, CarbonPhase::GasOnly);
          if found.status == SolutionStatus::Converged
          {
            counts[0] += 1;
            assert!((found.exit.area_ratio / area_ratio - 1.0).abs() < 1.0e-10);
            assert!(found.exit.state.temperature >= 300.0);
          }
          else
          {
            counts[1] += 1;
            assert_eq!(found.status, SolutionStatus::TemperatureBelowRange);
          }
        }
      }
    }
    assert!(counts[0] > 40 && counts[1] > 40, "{counts:?}");
  }

  #[test]
  fn what_cannot_be_a_nozzle_gets_a_status()
  {
    let table = ThermodynamicTable::<f64>::new();
    let solve = |ratio, pressure, nozzle_exit| {
      let found = rocket_performance(&table,
        &mixture(Stream::liquid_methane(), ratio), pressure, nozzle_exit,
        ExpansionChemistry::Shifting, CarbonPhase::GasOnly);
      assert!(found.vacuum_exhaust_velocity.is_nan());
      assert!(found.characteristic_velocity.is_nan());
      found.status
    };
    for area_ratio in [0.99, -3.0, f64::NAN, f64::INFINITY]
    {
      assert_eq!(solve(3.6, 1.0e7, NozzleExit::AreaRatio(area_ratio)),
        SolutionStatus::InvalidInput);
    }
    assert_eq!(solve(3.6, 1.0e7, NozzleExit::Pressure(-1.0)),
      SolutionStatus::InvalidInput);
    assert_eq!(solve(3.6, -1.0e7, NozzleExit::AreaRatio(5.0)),
      SolutionStatus::InvalidInput);
    // The throat of this chamber is at 0.58 of its pressure.
    assert_eq!(solve(3.6, 1.0e7, NozzleExit::Pressure(9.0e6)),
      SolutionStatus::NotChoked);
    // A preburner gas expanded until it is colder than the data.
    assert_eq!(solve(0.3, 1.0e7, NozzleExit::AreaRatio(500.0)),
      SolutionStatus::TemperatureBelowRange);
    assert_eq!(solve(0.3, 1.0e7, NozzleExit::Pressure(1.0)),
      SolutionStatus::TemperatureBelowRange);
  }
}
