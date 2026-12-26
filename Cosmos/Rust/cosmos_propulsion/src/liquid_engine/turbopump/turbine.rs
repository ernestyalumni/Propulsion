//! The turbine: a perfect gas through equal stages, section 8 of the note.
//!
//! The isentropic drop from inlet total to outlet static pressure is shared
//! equally by the stages. The first nozzle row sets the flow. The torque comes
//! from the velocity triangles, so it is finite at rest, where the efficiency
//! is zero; the efficiency is an output.
//! C++ twin: `Turbopump/Turbine.h`.

use cosmos_numerical::field::RealField;

use crate::solid_rocket_motor::combustion_products::{
  critical_pressure_ratio, flow_function,
};

use super::turbine_stage::TurbineStage;
use super::{is_positive, TurbopumpError};

/// A calorically perfect gas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkingGas<T: RealField>
{
  specific_gas_constant: T,
  heat_capacity_ratio: T,
}

impl<T: RealField> WorkingGas<T>
{
  /// `specific_gas_constant` in J/(kg K), the universal gas constant over the
  /// molar mass. `heat_capacity_ratio`, above 1.
  pub fn new(
    specific_gas_constant: T,
    heat_capacity_ratio: T,
  ) -> Result<Self, TurbopumpError>
  {
    if !is_positive(specific_gas_constant)
    {
      return Err(TurbopumpError::NonPositiveGasConstant);
    }
    if !(heat_capacity_ratio > T::one() && heat_capacity_ratio.is_finite())
    {
      return Err(TurbopumpError::HeatCapacityRatioNotAboveOne);
    }
    Ok(Self { specific_gas_constant, heat_capacity_ratio })
  }

  pub fn specific_gas_constant(&self) -> T { self.specific_gas_constant }
  pub fn heat_capacity_ratio(&self) -> T { self.heat_capacity_ratio }

  /// At constant pressure, J/(kg K).
  pub fn specific_heat(&self) -> T
  {
    let gamma = self.heat_capacity_ratio;
    gamma * self.specific_gas_constant / (gamma - T::one())
  }

  /// (gamma - 1) / gamma
  fn exponent(&self) -> T
  {
    let gamma = self.heat_capacity_ratio;
    (gamma - T::one()) / gamma
  }

  /// The fraction of the total enthalpy that an isentropic expansion through
  /// a pressure ratio releases. Zero for a ratio of one or less.
  fn released_fraction(&self, pressure_ratio: T) -> T
  {
    if pressure_ratio <= T::one()
    {
      return T::zero();
    }
    T::one() - pressure_ratio.power(-self.exponent())
  }

  /// Isentropic drop of enthalpy, J/kg, from `inlet_temperature`, the total
  /// temperature in K, through `pressure_ratio`, inlet total over outlet
  /// static pressure. Sutton Eq. 10-18, SP-8110 Eq. 1b.
  pub fn isentropic_enthalpy_drop(
    &self,
    inlet_temperature: T,
    pressure_ratio: T,
  ) -> T
  {
    self.specific_heat()
      * inlet_temperature
      * self.released_fraction(pressure_ratio)
  }

  /// Velocity, m/s, that the isentropic drop would give the gas. Humble Eq.
  /// 5.68.
  pub fn spouting_velocity(
    &self,
    inlet_temperature: T,
    pressure_ratio: T,
  ) -> T
  {
    let drop = self.isentropic_enthalpy_drop(inlet_temperature, pressure_ratio);
    (T::from_f64(2.0) * drop).square_root()
  }
}

/// Shaft power, W, of a turbine with a known efficiency: `mass_flow` in kg/s,
/// inlet total temperature in K, pressure ratio total to static. Sutton Eq.
/// 10-18, Humble Eq. 5.26.
pub fn turbine_power<T: RealField>(
  gas: &WorkingGas<T>,
  mass_flow: T,
  inlet_temperature: T,
  pressure_ratio: T,
  efficiency: T,
) -> T
{
  efficiency
    * mass_flow
    * gas.isentropic_enthalpy_drop(inlet_temperature, pressure_ratio)
}

/// The pressure ratio, total to static, at which a turbine of `efficiency`
/// delivers `power`, W. Rejects a power that the gas does not hold at any
/// ratio, and a negative one. Humble Eq. 5.26 solved for the ratio.
pub fn turbine_pressure_ratio<T: RealField>(
  gas: &WorkingGas<T>,
  mass_flow: T,
  inlet_temperature: T,
  power: T,
  efficiency: T,
) -> Result<T, TurbopumpError>
{
  let available =
    efficiency * mass_flow * gas.specific_heat() * inlet_temperature;
  let fraction = power / available;
  if !(fraction >= T::zero() && fraction < T::one())
  {
    return Err(TurbopumpError::PowerBeyondTheGas);
  }
  Ok((T::one() - fraction).power(-T::one() / gas.exponent()))
}

fn count_as_number<T: RealField>(
  stage_count: usize,
) -> Result<T, TurbopumpError>
{
  if stage_count == 0
  {
    return Err(TurbopumpError::NonPositiveStageCount);
  }
  Ok(T::from_f64(stage_count as f64))
}

/// The share of the blade work that reaches the shaft, from the shaft
/// `efficiency` of the turbine at one operating point. `velocity_ratio` there
/// is blade speed over the spouting velocity of the whole turbine.
///
/// Disk friction, leakage and partial admission take the rest. A share above
/// one is rejected: the efficiency is above what the velocity triangles allow.
pub fn shaft_work_fraction<T: RealField>(
  stage: &TurbineStage<T>,
  stage_count: usize,
  velocity_ratio: T,
  efficiency: T,
) -> Result<T, TurbopumpError>
{
  let count = count_as_number::<T>(stage_count)?;
  if !(efficiency > T::zero() && efficiency <= T::one())
  {
    return Err(TurbopumpError::EfficiencyOutOfRange);
  }
  if !is_positive(velocity_ratio)
  {
    return Err(TurbopumpError::VelocityRatioOutOfRange);
  }
  let diagram =
    stage.diagram_efficiency(velocity_ratio * count.square_root());
  if !(diagram > T::zero())
  {
    return Err(TurbopumpError::VelocityRatioOutOfRange);
  }
  let fraction = efficiency / diagram;
  if !(fraction <= T::one())
  {
    return Err(TurbopumpError::ShaftWorkFractionOutOfRange);
  }
  Ok(fraction)
}

/// Gas at the inlet and pressure at the outlet of a turbine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurbineSupply<T>
{
  /// Total, Pa.
  pub inlet_pressure: T,
  /// Total, K.
  pub inlet_temperature: T,
  /// Static, Pa. Not negative.
  pub outlet_pressure: T,
}

impl<T: RealField> TurbineSupply<T>
{
  /// Inlet total over outlet static pressure; one when they give no drop.
  pub fn pressure_ratio(&self) -> T
  {
    if self.inlet_pressure <= self.outlet_pressure
    {
      return T::one();
    }
    self.inlet_pressure / self.outlet_pressure
  }
}

/// Mass flow over effective area of the first nozzle row, kg/(s m^2), and
/// whether that row is choked. Both formulas are the isentropic flow of a
/// perfect gas; they agree at the critical ratio.
fn nozzle_mass_flux<T: RealField>(
  gas: &WorkingGas<T>,
  stage: &TurbineStage<T>,
  stage_count: T,
  supply: &TurbineSupply<T>,
) -> (T, bool)
{
  let one = T::one();
  let gamma = gas.heat_capacity_ratio;
  let released = gas.released_fraction(supply.pressure_ratio());
  if released <= T::zero()
  {
    return (T::zero(), false);
  }
  let row = (one - stage.degree_of_reaction()) / stage_count * released;
  let ratio = (one - row).power(one / gas.exponent());
  let scale = supply.inlet_pressure
    / (gas.specific_gas_constant * supply.inlet_temperature).square_root();
  if ratio <= critical_pressure_ratio(gamma)
  {
    return (scale * flow_function(gamma), true);
  }
  // 1 - ratio^((gamma-1)/gamma) is `row`, so nothing cancels here.
  let two = T::from_f64(2.0);
  let factor =
    two * gamma / (gamma - one) * ratio.power(two / gamma) * row;
  (scale * factor.square_root(), false)
}

/// Effective area of the first nozzle row, m^2, that passes `mass_flow`, kg/s,
/// with the `supply`: the area to give `Turbine::new` for a design point.
pub fn turbine_nozzle_area<T: RealField>(
  gas: &WorkingGas<T>,
  stage: &TurbineStage<T>,
  stage_count: usize,
  mass_flow: T,
  supply: &TurbineSupply<T>,
) -> Result<T, TurbopumpError>
{
  let count = count_as_number::<T>(stage_count)?;
  if !is_positive(mass_flow)
  {
    return Err(TurbopumpError::NonPositiveMassFlow);
  }
  let (flux, _) = nozzle_mass_flux(gas, stage, count, supply);
  if !is_positive(flux)
  {
    return Err(TurbopumpError::NoPressureRatio);
  }
  Ok(mass_flow / flux)
}

/// What a turbine does at one speed and supply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurbineState<T>
{
  /// kg/s
  pub mass_flow: T,
  /// Of the whole turbine, m/s.
  pub spouting_velocity: T,
  /// On the shaft, N m. Negative beyond the runaway speed.
  pub torque: T,
  /// To the shaft, W.
  pub power: T,
  /// Total, K. The friction that the shaft loses heats the gas.
  pub exit_temperature: T,
  /// Shaft work over the isentropic drop, Sutton Eq. 10-19. Zero without a
  /// drop, and negative beyond the runaway speed.
  pub efficiency: T,
  /// Whether the first nozzle row is choked.
  pub choked: bool,
}

/// A turbine of equal stages on one shaft, at one mean radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Turbine<T: RealField>
{
  gas: WorkingGas<T>,
  stage: TurbineStage<T>,
  stage_count: T,
  mean_radius: T,
  effective_nozzle_area: T,
  shaft_work_fraction: T,
}

impl<T: RealField> Turbine<T>
{
  /// `mean_radius` of the blades in m; `effective_nozzle_area` of the first
  /// row in m^2, discharge coefficient times throat area, from
  /// `turbine_nozzle_area`; `shaft_work_fraction` in (0, 1].
  pub fn new(
    gas: WorkingGas<T>,
    stage: TurbineStage<T>,
    stage_count: usize,
    mean_radius: T,
    effective_nozzle_area: T,
    shaft_work_fraction: T,
  ) -> Result<Self, TurbopumpError>
  {
    let stage_count = count_as_number(stage_count)?;
    if !is_positive(mean_radius) || !is_positive(effective_nozzle_area)
    {
      return Err(TurbopumpError::NonPositiveDimension);
    }
    if !(shaft_work_fraction > T::zero() && shaft_work_fraction <= T::one())
    {
      return Err(TurbopumpError::ShaftWorkFractionOutOfRange);
    }
    Ok(Self {
      gas,
      stage,
      stage_count,
      mean_radius,
      effective_nozzle_area,
      shaft_work_fraction,
    })
  }

  pub fn gas(&self) -> WorkingGas<T> { self.gas }
  pub fn stage(&self) -> TurbineStage<T> { self.stage }
  pub fn stage_count(&self) -> usize { self.stage_count.to_f64() as usize }
  pub fn mean_radius(&self) -> T { self.mean_radius }
  pub fn effective_nozzle_area(&self) -> T { self.effective_nozzle_area }
  pub fn shaft_work_fraction(&self) -> T { self.shaft_work_fraction }

  /// kg/s. It does not depend on the speed.
  pub fn mass_flow(&self, supply: &TurbineSupply<T>) -> T
  {
    let (flux, _) =
      nozzle_mass_flux(&self.gas, &self.stage, self.stage_count, supply);
    self.effective_nozzle_area * flux
  }

  /// Speed, rad/s, at which the torque vanishes with this supply. Zero
  /// without a pressure ratio.
  pub fn runaway_speed(&self, supply: &TurbineSupply<T>) -> T
  {
    let spouting = self
      .gas
      .spouting_velocity(supply.inlet_temperature, supply.pressure_ratio());
    self.stage.runaway_velocity_ratio() * spouting
      / (self.stage_count.square_root() * self.mean_radius)
  }

  /// The state at `speed` >= 0, rad/s. Without a pressure ratio there is no
  /// flow, no torque and no change of temperature.
  pub fn state(&self, speed: T, supply: &TurbineSupply<T>) -> TurbineState<T>
  {
    let zero = T::zero();
    let (flux, choked) =
      nozzle_mass_flux(&self.gas, &self.stage, self.stage_count, supply);
    if flux <= zero
    {
      return TurbineState {
        mass_flow: zero,
        spouting_velocity: zero,
        torque: zero,
        power: zero,
        exit_temperature: supply.inlet_temperature,
        efficiency: zero,
        choked: false,
      };
    }
    let drop = self.gas.isentropic_enthalpy_drop(
      supply.inlet_temperature,
      supply.pressure_ratio(),
    );
    let spouting_velocity = (T::from_f64(2.0) * drop).square_root();
    let blade_speed = speed * self.mean_radius;
    let change = self.stage.tangential_velocity_change(
      spouting_velocity / self.stage_count.square_root(),
      blade_speed,
    );
    // Angular momentum per kilogram over the radius, of all stages.
    let impulse = self.shaft_work_fraction * self.stage_count * change;
    let work = blade_speed * impulse;
    let mass_flow = self.effective_nozzle_area * flux;
    let torque = mass_flow * self.mean_radius * impulse;
    TurbineState {
      mass_flow,
      spouting_velocity,
      torque,
      power: torque * speed,
      exit_temperature: supply.inlet_temperature
        - work / self.gas.specific_heat(),
      efficiency: work / drop,
      choked,
    }
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  const DEGREE: f64 = core::f64::consts::PI / 180.0;

  fn relative(value: f64, reference: f64) -> f64
  {
    (value / reference - 1.0).abs()
  }

  /// Fuel-rich methane and oxygen: representative values, not a design.
  fn gas() -> WorkingGas<f64>
  {
    WorkingGas::new(8.31446 / 0.0165, 1.27).unwrap()
  }

  fn supply() -> TurbineSupply<f64>
  {
    TurbineSupply {
      inlet_pressure: 20.0e6,
      inlet_temperature: 900.0,
      outlet_pressure: 11.0e6,
    }
  }

  fn turbine(stage_count: usize, reaction: f64) -> Turbine<f64>
  {
    let stage = TurbineStage::new(
      18.0 * DEGREE,
      60.0 * DEGREE,
      25.0 * DEGREE,
      reaction,
      0.97,
      0.88,
    )
    .unwrap();
    let area = turbine_nozzle_area(&gas(), &stage, stage_count, 60.0, &supply())
      .unwrap();
    Turbine::new(gas(), stage, stage_count, 0.12, area, 0.93).unwrap()
  }

  #[test]
  fn power_is_torque_times_speed_and_the_loss_of_enthalpy()
  {
    for stage_count in [1, 2, 3]
    {
      for reaction in [0.0, 0.5]
      {
        let turbine = turbine(stage_count, reaction);
        for speed in [0.0, 700.0, 2500.0, 6000.0]
        {
          let state = turbine.state(speed, &supply());
          let released = gas().isentropic_enthalpy_drop(900.0, 20.0 / 11.0);
          let from_heat = state.mass_flow
            * gas().specific_heat()
            * (900.0 - state.exit_temperature);
          let from_efficiency = state.efficiency * state.mass_flow * released;
          let size = state.mass_flow * released;
          assert!((state.power - state.torque * speed).abs() < 1.0e-14 * size);
          assert!((state.power - from_heat).abs() < 1.0e-11 * size);
          assert!((state.power - from_efficiency).abs() < 1.0e-14 * size);
          assert!(relative(state.mass_flow, 60.0) < 1.0e-14);
        }
      }
    }
  }

  /// The closed form of the drop against `dh = dp / rho` along the isentrope
  /// `p rho^-gamma`, integrated by Simpson's rule in ln p.
  #[test]
  fn isentropic_drop_is_the_integral_of_volume_over_pressure()
  {
    let gas = gas();
    let (pressure, temperature, ratio) = (20.0e6_f64, 900.0, 3.0_f64);
    let density = pressure / (gas.specific_gas_constant() * temperature);
    let integrand = |log_ratio: f64| {
      let local = pressure * (-log_ratio).exp();
      let volume =
        (pressure / local).powf(1.0 / gas.heat_capacity_ratio()) / density;
      volume * local
    };
    let steps = 200;
    let step = ratio.ln() / f64::from(steps);
    let sum: f64 = (0..=steps)
      .map(|i| {
        let weight = match i
        {
          0 => 1.0,
          _ if i == steps => 1.0,
          _ if i % 2 == 1 => 4.0,
          _ => 2.0,
        };
        weight * integrand(f64::from(i) * step)
      })
      .sum();
    let integral = sum * step / 3.0;
    let closed = gas.isentropic_enthalpy_drop(temperature, ratio);
    assert!(relative(integral, closed) < 1.0e-10, "{integral} {closed}");
    let spouting = gas.spouting_velocity(temperature, ratio);
    assert!(relative(0.5 * spouting * spouting, closed) < 1.0e-14);
  }

  #[test]
  fn flow_is_continuous_and_largest_at_the_critical_ratio()
  {
    // One impulse stage: the first row takes the whole drop.
    let turbine = turbine(1, 0.0);
    let critical = 20.0e6 * critical_pressure_ratio(1.27);
    let flow = |outlet_pressure: f64| {
      turbine.mass_flow(&TurbineSupply { outlet_pressure, ..supply() })
    };
    let choked = flow(critical * 0.5);
    let gap = flow(critical * (1.0 + 1.0e-9)) - choked;
    assert!(gap.abs() < 1.0e-9 * choked);
    assert_eq!(flow(critical * 0.999), choked);
    assert!(flow(critical * 1.2) < choked);
    assert!(flow(critical * 1.6) < flow(critical * 1.2));
    let state = |outlet_pressure: f64| {
      turbine.state(1000.0, &TurbineSupply { outlet_pressure, ..supply() })
    };
    assert!(state(critical * 0.99).choked && !state(critical * 1.01).choked);
  }

  /// The first row of a turbine with reaction and several stages is a nozzle
  /// that works against the pressure behind it. A single impulse stage of the
  /// same area that exhausts at that pressure passes the same flow. The
  /// pressure follows from the temperature that the row leaves.
  #[test]
  fn the_first_row_sees_only_its_share_of_the_drop()
  {
    for (stage_count, reaction) in [(1, 0.5), (2, 0.0), (3, 0.4)]
    {
      let turbine = turbine(stage_count, reaction);
      let drop = gas().isentropic_enthalpy_drop(900.0, 20.0 / 11.0);
      let share = (1.0 - reaction) / stage_count as f64;
      let cooled = 1.0 - share * drop / (gas().specific_heat() * 900.0);
      let behind_the_row = 20.0e6 * cooled.powf(1.27 / 0.27);
      let area = turbine.effective_nozzle_area();
      let nozzle =
        Turbine::new(gas(), self::turbine(1, 0.0).stage(), 1, 0.1, area, 1.0)
          .unwrap();
      let flow = nozzle.mass_flow(&TurbineSupply {
        outlet_pressure: behind_the_row,
        ..supply()
      });
      assert!(relative(turbine.mass_flow(&supply()), flow) < 1.0e-13);
    }
  }

  /// At a pressure ratio close to one the gas is as good as incompressible:
  /// the drop is the pressure difference over the density, and the flow is
  /// `rho C0 A`.
  #[test]
  fn a_small_pressure_ratio_makes_a_water_wheel()
  {
    let gas = WorkingGas::new(500.0, 1.001).unwrap();
    let stage = turbine(1, 0.0).stage();
    let wheel = Turbine::new(gas, stage, 1, 0.1, 2.0e-3, 1.0).unwrap();
    let density = 20.0e6 / (500.0 * 900.0);
    for difference in [2.0e3, 2.0e4]
    {
      let supply =
        TurbineSupply { outlet_pressure: 20.0e6 - difference, ..supply() };
      let spouting = (2.0 * difference / density).sqrt();
      let state = wheel.state(0.0, &supply);
      assert!(relative(state.spouting_velocity, spouting) < 1.0e-3);
      assert!(relative(state.mass_flow, density * spouting * 2.0e-3) < 1.0e-3);
      assert!(!state.choked);
    }
  }

  /// Density times velocity at sonic conditions. The code uses the flow
  /// function of the pressure and temperature upstream instead.
  #[test]
  fn choked_flow_is_sonic_flow_through_the_area()
  {
    let stage = turbine(1, 0.0).stage();
    let vacuum = TurbineSupply { outlet_pressure: 0.0, ..supply() };
    let area = turbine_nozzle_area(&gas(), &stage, 1, 60.0, &vacuum).unwrap();
    let gamma = 1.27_f64;
    let temperature = 900.0 * 2.0 / (gamma + 1.0);
    let pressure = 20.0e6 * critical_pressure_ratio(gamma);
    let constant = gas().specific_gas_constant();
    let density = pressure / (constant * temperature);
    let speed_of_sound = (gamma * constant * temperature).sqrt();
    assert!(relative(area * density * speed_of_sound, 60.0) < 1.0e-13);
  }

  #[test]
  fn no_pressure_ratio_gives_no_flow_and_no_torque()
  {
    let turbine = turbine(2, 0.5);
    for outlet_pressure in [20.0e6, 25.0e6]
    {
      let still = TurbineSupply { outlet_pressure, ..supply() };
      let state = turbine.state(1500.0, &still);
      assert_eq!(state.mass_flow, 0.0);
      assert_eq!(state.torque, 0.0);
      assert_eq!(state.power, 0.0);
      assert_eq!(state.efficiency, 0.0);
      assert_eq!(state.exit_temperature, 900.0);
      assert_eq!(turbine.runaway_speed(&still), 0.0);
    }
  }

  /// Comparisons that clamp a pressure ratio or a drop are where a NaN could
  /// turn into a turbine at rest.
  #[test]
  fn what_is_not_a_number_stays_visible()
  {
    let turbine = turbine(2, 0.5);
    for unknown in [
      TurbineSupply { inlet_pressure: f64::NAN, ..supply() },
      TurbineSupply { inlet_temperature: f64::NAN, ..supply() },
      TurbineSupply { outlet_pressure: f64::NAN, ..supply() },
    ]
    {
      let state = turbine.state(1500.0, &unknown);
      assert!(state.mass_flow.is_nan() && state.torque.is_nan());
      assert!(state.power.is_nan() && state.efficiency.is_nan());
      assert!(state.exit_temperature.is_nan());
      assert!(turbine.runaway_speed(&unknown).is_nan());
    }
    assert!(turbine.state(f64::NAN, &supply()).torque.is_nan());
  }

  /// Equal stages in series are the stages apart, each with an equal share of
  /// the isentropic drop. The first rows then take the same drop, so the flow
  /// is the same too.
  #[test]
  fn stages_in_series_are_separate_stages_with_equal_drops()
  {
    for reaction in [0.0, 0.4]
    {
      let series = turbine(3, reaction);
      let apart = Turbine::new(
        gas(),
        series.stage(),
        1,
        series.mean_radius(),
        series.effective_nozzle_area(),
        series.shaft_work_fraction(),
      )
      .unwrap();
      let whole = gas().released_fraction(20.0 / 11.0) / 3.0;
      let ratio = (1.0 - whole).powf(-1.0 / gas().exponent());
      let share = TurbineSupply {
        outlet_pressure: supply().inlet_pressure / ratio,
        ..supply()
      };
      for speed in [0.0, 1200.0, 3000.0]
      {
        let three = series.state(speed, &supply());
        let one = apart.state(speed, &share);
        assert!(relative(three.mass_flow, one.mass_flow) < 1.0e-13);
        assert!(relative(three.torque, 3.0 * one.torque) < 1.0e-12);
      }
    }
  }

  #[test]
  fn runaway_speed_gives_no_torque()
  {
    for stage_count in [1, 2]
    {
      let turbine = turbine(stage_count, 0.3);
      let runaway = turbine.runaway_speed(&supply());
      let scale = turbine.state(0.0, &supply()).torque;
      let torque = turbine.state(runaway, &supply()).torque;
      assert!(torque.abs() < 1.0e-13 * scale);
      assert!(turbine.state(runaway * 1.1, &supply()).torque < 0.0);
      assert!(turbine.state(runaway * 0.9, &supply()).torque > 0.0);
    }
  }

  #[test]
  fn shaft_work_fraction_gives_back_the_efficiency()
  {
    let stage =
      TurbineStage::impulse(18.0 * DEGREE, 0.42, 0.97, 0.86).unwrap();
    let ratio = 0.24;
    let fraction = shaft_work_fraction(&stage, 2, ratio, 0.70).unwrap();
    let area =
      turbine_nozzle_area(&gas(), &stage, 2, 12.0, &supply()).unwrap();
    let turbine =
      Turbine::new(gas(), stage, 2, 0.09, area, fraction).unwrap();
    let spouting = turbine.state(0.0, &supply()).spouting_velocity;
    let state = turbine.state(ratio * spouting / 0.09, &supply());
    assert!(relative(state.efficiency, 0.70) < 1.0e-14);
    // The triangles themselves, as a fraction of the drop, are one.
    let diagram = stage.diagram_efficiency(ratio * 2.0_f64.sqrt());
    assert_eq!(shaft_work_fraction(&stage, 2, ratio, diagram), Ok(1.0));
    assert_eq!(
      shaft_work_fraction(&stage, 2, ratio, diagram * 1.01),
      Err(TurbopumpError::ShaftWorkFractionOutOfRange)
    );
    assert_eq!(
      shaft_work_fraction(&stage, 2, 1.0, 0.5),
      Err(TurbopumpError::VelocityRatioOutOfRange)
    );
    for efficiency in [-0.5, 0.0, 1.005, f64::NAN]
    {
      assert_eq!(
        shaft_work_fraction(&stage, 2, ratio, efficiency),
        Err(TurbopumpError::EfficiencyOutOfRange)
      );
    }
  }

  /// The turbine of Humble section 8.7.2 (p. 502): hydrogen at 300 K, gamma
  /// 1.409 and cp 14,209 J/(kg K), efficiency 0.7, driving the pump of that
  /// example. Printed pressure ratio: 1.1008.
  #[test]
  fn humble_section_8_7_2_turbine()
  {
    let gamma = 1.409_f64;
    let hydrogen =
      WorkingGas::new(14_209.0 * (gamma - 1.0) / gamma, gamma).unwrap();
    assert!(relative(hydrogen.specific_heat(), 14_209.0) < 1.0e-14);
    let ratio =
      turbine_pressure_ratio(&hydrogen, 3.6, 300.0, 295_223.0, 0.7).unwrap();
    assert!(relative(ratio, 1.1008) < 1.0e-4, "{ratio}");
    let power = turbine_power(&hydrogen, 3.6, 300.0, ratio, 0.7);
    assert!(relative(power, 295_223.0) < 1.0e-12);
  }

  #[test]
  fn power_beyond_the_gas_is_rejected()
  {
    let gas = gas();
    let limit = 0.7 * 60.0 * gas.specific_heat() * 900.0;
    let error = Err(TurbopumpError::PowerBeyondTheGas);
    assert_eq!(turbine_pressure_ratio(&gas, 60.0, 900.0, limit, 0.7), error);
    assert_eq!(turbine_pressure_ratio(&gas, 60.0, 900.0, -1.0, 0.7), error);
    assert_eq!(turbine_pressure_ratio(&gas, 60.0, 900.0, f64::NAN, 0.7), error);
    let near = turbine_pressure_ratio(&gas, 60.0, 900.0, limit * 0.999, 0.7);
    assert!(near.unwrap() > 1.0e3);
    assert_eq!(turbine_pressure_ratio(&gas, 60.0, 900.0, 0.0, 0.7), Ok(1.0));
  }

  #[test]
  fn rejects_impossible_turbines()
  {
    let stage = turbine(1, 0.0).stage();
    assert_eq!(
      WorkingGas::new(500.0, 1.0),
      Err(TurbopumpError::HeatCapacityRatioNotAboveOne)
    );
    assert_eq!(
      WorkingGas::new(0.0, 1.3),
      Err(TurbopumpError::NonPositiveGasConstant)
    );
    assert_eq!(
      Turbine::new(gas(), stage, 0, 0.1, 0.01, 0.9),
      Err(TurbopumpError::NonPositiveStageCount)
    );
    assert_eq!(
      Turbine::new(gas(), stage, 1, 0.1, f64::INFINITY, 0.9),
      Err(TurbopumpError::NonPositiveDimension)
    );
    for fraction in [0.0, 1.005, f64::NAN]
    {
      assert_eq!(
        Turbine::new(gas(), stage, 1, 0.1, 0.01, fraction),
        Err(TurbopumpError::ShaftWorkFractionOutOfRange)
      );
    }
    let still = TurbineSupply { outlet_pressure: 20.0e6, ..supply() };
    assert_eq!(
      turbine_nozzle_area(&gas(), &stage, 1, 60.0, &still),
      Err(TurbopumpError::NoPressureRatio)
    );
  }

  #[test]
  fn extreme_supplies_stay_finite()
  {
    let turbine = turbine(2, 0.5);
    let vacuum = TurbineSupply { outlet_pressure: 0.0, ..supply() };
    let weak = TurbineSupply {
      outlet_pressure: 20.0e6 * (1.0 - 1.0e-9),
      ..supply()
    };
    for supply in [vacuum, weak]
    {
      for speed in [0.0, 1.0e-9, 1.0e5]
      {
        let state = turbine.state(speed, &supply);
        for value in [
          state.mass_flow,
          state.torque,
          state.power,
          state.exit_temperature,
          state.efficiency,
        ]
        {
          assert!(value.is_finite(), "{state:?}");
        }
      }
    }
    assert!(turbine.state(0.0, &vacuum).choked);
  }

  #[test]
  fn single_precision_turbine_agrees_with_double()
  {
    let stage =
      TurbineStage::impulse(18.0_f32 * (DEGREE as f32), 0.42, 0.97, 0.86)
        .unwrap();
    let gas = WorkingGas::new(504.0_f32, 1.27).unwrap();
    let supply = TurbineSupply {
      inlet_pressure: 20.0e6_f32,
      inlet_temperature: 900.0,
      outlet_pressure: 11.0e6,
    };
    let area = turbine_nozzle_area(&gas, &stage, 1, 60.0, &supply).unwrap();
    let single = Turbine::new(gas, stage, 1, 0.1, area, 0.9).unwrap();
    let state = single.state(2000.0, &supply);

    let stage =
      TurbineStage::impulse(18.0 * DEGREE, 0.42, 0.97, 0.86).unwrap();
    let gas = WorkingGas::new(504.0_f64, 1.27).unwrap();
    let area =
      turbine_nozzle_area(&gas, &stage, 1, 60.0, &self::supply()).unwrap();
    let double = Turbine::new(gas, stage, 1, 0.1, area, 0.9).unwrap();
    let expected = double.state(2000.0, &self::supply());
    assert!(relative(f64::from(state.torque), expected.torque) < 1.0e-5);
  }
}
