//! The shaft that joins a turbine to its pumps: sections 9 to 11 of the note.
//!
//! `J domega/dt` is the turbine torque less the pump torques, each times its
//! gear ratio, less the drag of bearings and seals. With the gas supply and
//! the lines given, the net torque is a function of the speed alone; its
//! change of sign is the steady speed.
//! C++ twin: `Turbopump/Rotor.h`.

use cosmos_numerical::field::RealField;

use super::pump::{DischargeLine, Pump, PumpState};
use super::turbine::{Turbine, TurbineState, TurbineSupply};
use super::{find_sign_change, is_positive, TurbopumpError};

/// Least distance of the operating speed from a critical speed, over the
/// critical speed. NASA SP-8109 p. 10.
pub const CRITICAL_SPEED_MARGIN: f64 = 0.2;

/// Turbine power less all power taken from the shaft, over the turbine power:
/// zero at steady state, positive when the rotor speeds up. `absorbed_power`
/// is the pump powers and the drag. `None` when the turbine gives no power.
/// Sutton Eqs. 10-3 and 10-4.
pub fn power_balance_error<T: RealField>(
  turbine_power: T,
  absorbed_power: T,
) -> Option<T>
{
  if turbine_power > T::zero()
  {
    Some((turbine_power - absorbed_power) / turbine_power)
  }
  else
  {
    None
  }
}

/// Speed, rad/s, at which a disk of `rotor_mass`, kg, on a shaft of
/// `lateral_stiffness`, N/m, whirls without bound. The stiffness is that of
/// the shaft and its bearings in series.
pub fn critical_speed<T: RealField>(lateral_stiffness: T, rotor_mass: T) -> T
{
  (lateral_stiffness / rotor_mass).square_root()
}

/// Whether `speed` is at least `CRITICAL_SPEED_MARGIN` away from
/// `critical_speed`, above or below. NASA SP-8109 p. 10.
pub fn is_clear_of_critical_speed<T: RealField>(
  speed: T,
  critical_speed: T,
) -> bool
{
  (speed - critical_speed).absolute_value()
    >= T::from_f64(CRITICAL_SPEED_MARGIN) * critical_speed
}

/// Everything that turns, referred to the turbine shaft.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rotor<T: RealField>
{
  moment_of_inertia: T,
  drag_torque: T,
}

impl<T: RealField> Rotor<T>
{
  /// `moment_of_inertia` in kg m^2: the sum over all rotors of their own
  /// moment times the square of their speed over the turbine speed.
  /// `drag_torque` in N m, of bearings, seals and gears on the turbine shaft.
  pub fn new(
    moment_of_inertia: T,
    drag_torque: T,
  ) -> Result<Self, TurbopumpError>
  {
    if !is_positive(moment_of_inertia)
    {
      return Err(TurbopumpError::NonPositiveMomentOfInertia);
    }
    if !(drag_torque >= T::zero() && drag_torque.is_finite())
    {
      return Err(TurbopumpError::NegativeDragTorque);
    }
    Ok(Self { moment_of_inertia, drag_torque })
  }

  pub fn moment_of_inertia(&self) -> T { self.moment_of_inertia }
  pub fn drag_torque(&self) -> T { self.drag_torque }

  /// domega/dt of the turbine shaft, rad/s^2. `load_torque` is the sum of the
  /// pump torques times their speed ratios, N m.
  ///
  /// At rest the drag is static friction, which resists but does not drive,
  /// and nothing turns the rotor backward: the acceleration is not negative.
  pub fn angular_acceleration(
    &self,
    speed: T,
    turbine_torque: T,
    load_torque: T,
  ) -> T
  {
    let zero = T::zero();
    let net_torque = turbine_torque - load_torque - self.drag_torque;
    if speed <= zero && net_torque <= zero
    {
      return zero;
    }
    net_torque / self.moment_of_inertia
  }
}

/// A speed, rad/s, at which `net_torque`, N m as a function of the speed,
/// turns from positive to negative, so that the rotor returns to it from both
/// sides. `first_upper_bound`, rad/s, is a guess of its size, not a limit.
///
/// If there are several such speeds this is one of them, not always the one
/// that a rotor reaches from rest: section 10 of the note. Rejects a net torque
/// that is not positive at rest, one that stays positive, and one that is not a
/// number.
pub fn steady_speed<T, F>(
  net_torque: F,
  first_upper_bound: T,
) -> Result<T, TurbopumpError>
where
  T: RealField,
  F: Fn(T) -> T,
{
  if !(net_torque(T::zero()) > T::zero())
  {
    return Err(TurbopumpError::DoesNotStart);
  }
  let first = if is_positive(first_upper_bound)
  {
    first_upper_bound
  }
  else
  {
    T::one()
  };
  find_sign_change(net_torque, first).ok_or(TurbopumpError::NoSteadySpeed)
}

/// A pump and its speed over the speed of the turbine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShaftPump<T: RealField>
{
  pub pump: Pump<T>,
  pub speed_ratio: T,
}

/// Everything about a turbopump at one speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurbopumpState<T: RealField, const PUMPS: usize>
{
  pub turbine: TurbineState<T>,
  pub pumps: [PumpState<T>; PUMPS],
  /// Of the pumps on the turbine shaft, N m.
  pub load_torque: T,
  /// Turbine less load less drag, N m. At rest a negative value only means
  /// that friction holds the rotor.
  pub net_torque: T,
  /// Of the turbine shaft, rad/s^2.
  pub angular_acceleration: T,
}

/// A turbine that drives `PUMPS` pumps, directly or through gears.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Turbopump<T: RealField, const PUMPS: usize>
{
  turbine: Turbine<T>,
  pumps: [ShaftPump<T>; PUMPS],
  rotor: Rotor<T>,
}

impl<T: RealField, const PUMPS: usize> Turbopump<T, PUMPS>
{
  pub fn new(
    turbine: Turbine<T>,
    pumps: [ShaftPump<T>; PUMPS],
    rotor: Rotor<T>,
  ) -> Result<Self, TurbopumpError>
  {
    if pumps.iter().any(|pump| !is_positive(pump.speed_ratio))
    {
      return Err(TurbopumpError::NonPositiveSpeedRatio);
    }
    Ok(Self { turbine, pumps, rotor })
  }

  pub fn turbine(&self) -> Turbine<T> { self.turbine }
  pub fn pumps(&self) -> [ShaftPump<T>; PUMPS] { self.pumps }
  pub fn rotor(&self) -> Rotor<T> { self.rotor }

  /// The state at a turbine `speed` >= 0, rad/s, with the gas `supply` and one
  /// line per pump, in the order of the pumps.
  pub fn state(
    &self,
    speed: T,
    supply: &TurbineSupply<T>,
    lines: &[DischargeLine<T>; PUMPS],
  ) -> TurbopumpState<T, PUMPS>
  {
    let turbine = self.turbine.state(speed, supply);
    let pumps: [PumpState<T>; PUMPS] = core::array::from_fn(|i| {
      let ShaftPump { pump, speed_ratio } = &self.pumps[i];
      let pump_speed = *speed_ratio * speed;
      let flow = pump.flow_through(pump_speed, &lines[i]);
      pump.state(pump_speed, flow, lines[i].density)
    });
    let load_torque = self
      .pumps
      .iter()
      .zip(&pumps)
      .fold(T::zero(), |sum, (pump, state)| {
        sum + pump.speed_ratio * state.torque
      });
    TurbopumpState {
      turbine,
      pumps,
      load_torque,
      net_torque: turbine.torque - load_torque - self.rotor.drag_torque(),
      angular_acceleration: self.rotor.angular_acceleration(
        speed,
        turbine.torque,
        load_torque,
      ),
    }
  }

  /// A turbine speed, rad/s, at which the shaft neither speeds up nor slows
  /// down with this supply and these lines, as the free function `steady_speed`
  /// describes it. If the pump flow jumps when a
  /// check valve opens and the net torque changes sign in the jump, it is the
  /// speed of the jump, and the net torque there is not zero.
  pub fn steady_speed(
    &self,
    supply: &TurbineSupply<T>,
    lines: &[DischargeLine<T>; PUMPS],
  ) -> Result<T, TurbopumpError>
  {
    steady_speed(
      |speed| self.state(speed, supply, lines).net_torque,
      self.turbine.runaway_speed(supply),
    )
  }
}

#[cfg(test)]
mod tests
{
  use super::super::pump::{PumpCharacteristic, PumpDesignPoint};
  use super::super::similarity::{
    pressure_rise_from_head, FOOT, GALLON_PER_MINUTE, REVOLUTION_PER_MINUTE,
    STANDARD_GRAVITY,
  };
  use super::super::turbine::{
    shaft_work_fraction, turbine_nozzle_area, WorkingGas,
  };
  use super::super::turbine_stage::TurbineStage;
  use super::*;
  use cosmos_numerical::ode::runge_kutta::state_vector;

  const DEGREE: f64 = core::f64::consts::PI / 180.0;

  /// One RK4 step of an autonomous system, seconds.
  fn advance<const N: usize>(
    rate: &impl Fn(f64, &[f64; N]) -> [f64; N],
    state: &[f64; N],
    step: f64,
  ) -> [f64; N]
  {
    state_vector::runge_kutta_4_step_state(rate, 0.0, state, step)
  }

  fn relative(value: f64, reference: f64) -> f64
  {
    (value / reference - 1.0).abs()
  }

  fn supply() -> TurbineSupply<f64>
  {
    TurbineSupply {
      inlet_pressure: 20.0e6,
      inlet_temperature: 900.0,
      outlet_pressure: 11.0e6,
    }
  }

  fn turbine(design_speed: f64, power: f64) -> Turbine<f64>
  {
    let gas = WorkingGas::new(504.0_f64, 1.27).unwrap();
    let stage =
      TurbineStage::impulse(18.0 * DEGREE, 0.40, 0.97, 0.86).unwrap();
    let ratio = 0.40 / 2.0_f64.sqrt();
    let efficiency = 0.70;
    let fraction = shaft_work_fraction(&stage, 2, ratio, efficiency).unwrap();
    let drop = gas.isentropic_enthalpy_drop(900.0, 20.0 / 11.0);
    let mean_radius = ratio * (2.0 * drop).sqrt() / design_speed;
    let mass_flow = power / (efficiency * drop);
    let area =
      turbine_nozzle_area(&gas, &stage, 2, mass_flow, &supply()).unwrap();
    Turbine::new(gas, stage, 2, mean_radius, area, fraction).unwrap()
  }

  /// Oxygen on the turbine shaft and methane through a gear, sized to match a
  /// turbine at 2000 rad/s but for the drag. Not a design of any engine.
  fn turbopump() -> (Turbopump<f64, 2>, [DischargeLine<f64>; 2])
  {
    let points = [
      (1.0, 1141.0, 0.45, 3500.0, 0.78),
      (1.25, 422.0, 0.40, 8000.0, 0.74),
    ];
    let mut power = 0.0;
    let mut lines = Vec::new();
    let mut pumps = Vec::new();
    for (speed_ratio, density, flow, head, efficiency) in points
    {
      let rise = pressure_rise_from_head(head, density);
      power += rise * flow / efficiency;
      let static_pressure_rise = 0.6 * rise;
      lines.push(DischargeLine {
        density,
        static_pressure_rise,
        resistance: (rise - static_pressure_rise) / (flow * flow),
      });
      let point = PumpDesignPoint {
        speed: 2000.0 * speed_ratio,
        volumetric_flow: flow,
        head,
        efficiency,
      };
      let characteristic = PumpCharacteristic::generic_centrifugal();
      pumps.push(ShaftPump {
        pump: Pump::new(point, characteristic).unwrap(),
        speed_ratio,
      });
    }
    let rotor = Rotor::new(0.9, 40.0).unwrap();
    let pumps: [ShaftPump<f64>; 2] = pumps.try_into().unwrap();
    let lines: [DischargeLine<f64>; 2] = lines.try_into().unwrap();
    (Turbopump::new(turbine(2000.0, power), pumps, rotor).unwrap(), lines)
  }

  #[test]
  fn a_free_turbine_runs_to_its_runaway_speed()
  {
    let turbine = turbine(2000.0, 5.0e6);
    let free =
      Turbopump::new(turbine, [], Rotor::new(0.1, 0.0).unwrap()).unwrap();
    let speed = free.steady_speed(&supply(), &[]).unwrap();
    assert!(relative(speed, turbine.runaway_speed(&supply())) < 1.0e-13);
  }

  #[test]
  fn steady_speed_is_a_fixed_point_of_the_rotor_equation()
  {
    let (turbopump, lines) = turbopump();
    let steady = turbopump.steady_speed(&supply(), &lines).unwrap();
    // The drag is small, so the shaft settles just below its design speed.
    assert!(relative(steady, 2000.0) < 0.01, "{steady}");
    let state = turbopump.state(steady, &supply(), &lines);
    assert!(state.net_torque.abs() < 1.0e-11 * state.turbine.torque);
    let rate = |_time: f64, y: &[f64; 1]| {
      [turbopump.state(y[0], &supply(), &lines).angular_acceleration]
    };
    let step = 1.0e-3;
    let mut from_rest = [0.0];
    let mut from_above = [1.4 * steady];
    let mut fixed = [steady];
    for _ in 0..5000
    {
      from_rest = advance(&rate, &from_rest, step);
      from_above = advance(&rate, &from_above, step);
      fixed = advance(&rate, &fixed, step);
    }
    assert!(relative(from_rest[0], steady) < 1.0e-10);
    assert!(relative(from_above[0], steady) < 1.0e-10);
    assert!(relative(fixed[0], steady) < 1.0e-12);
  }

  #[test]
  fn small_deviations_decay_with_the_time_constant_of_the_slope()
  {
    let (turbopump, lines) = turbopump();
    let steady = turbopump.steady_speed(&supply(), &lines).unwrap();
    let net = |speed: f64| {
      turbopump.state(speed, &supply(), &lines).net_torque
    };
    let step = 1.0e-3 * steady;
    let slope = (net(steady + step) - net(steady - step)) / (2.0 * step);
    let time_constant = -turbopump.rotor().moment_of_inertia() / slope;
    assert!(time_constant > 0.0);
    let rate = |_time: f64, y: &[f64; 1]| {
      [turbopump.state(y[0], &supply(), &lines).angular_acceleration]
    };
    let deviation = 1.0e-4 * steady;
    let mut speed = [steady + deviation];
    for _ in 0..1000
    {
      speed = advance(&rate, &speed, time_constant * 1.0e-3);
    }
    let left = (speed[0] - steady) / deviation;
    assert!((left - (-1.0_f64).exp()).abs() < 1.0e-4, "{left}");
  }

  #[test]
  fn kinetic_energy_is_the_net_work_of_the_torques()
  {
    let (turbopump, lines) = turbopump();
    let rate = |_time: f64, y: &[f64; 2]| {
      let state = turbopump.state(y[0], &supply(), &lines);
      [state.angular_acceleration, state.net_torque * y[0]]
    };
    let step = 2.0e-4;
    let mut y = [0.0, 0.0];
    for _ in 0..500
    {
      y = advance(&rate, &y, step);
    }
    // A start of a tenth of a second, still far from steady.
    assert!(y[0] > 500.0 && y[0] < 1900.0, "{}", y[0]);
    let kinetic = 0.5 * 0.9 * y[0] * y[0];
    assert!(relative(y[1], kinetic) < 1.0e-6, "{} {kinetic}", y[1]);
  }

  #[test]
  fn static_friction_holds_a_rotor_and_never_drives_it()
  {
    let turbine = turbine(2000.0, 5.0e6);
    let start = turbine.state(0.0, &supply()).torque;
    let stuck = Rotor::new(0.1, 1.1 * start).unwrap();
    let held = Turbopump::new(turbine, [], stuck).unwrap();
    let state = held.state(0.0, &supply(), &[]);
    assert!(state.net_torque < 0.0);
    assert_eq!(state.angular_acceleration, 0.0);
    assert_eq!(
      held.steady_speed(&supply(), &[]),
      Err(TurbopumpError::DoesNotStart)
    );
    // Turning, the same drag brakes the rotor.
    assert!(held.state(10.0, &supply(), &[]).angular_acceleration < 0.0);
    // Without gas the drag holds, and does not turn the rotor back.
    let rotor = Rotor::new(0.1, 5.0).unwrap();
    assert_eq!(rotor.angular_acceleration(0.0, 0.0, 0.0), 0.0);
    assert_eq!(rotor.angular_acceleration(0.0, 0.0, -20.0), 150.0);
  }

  /// The head of the generic pump rises with flow below a quarter of its
  /// design flow. When the check valve opens, the flow jumps, and the shaft
  /// can be held at that speed: the torque of the turbine lies between the
  /// torques of the pump on the two sides.
  #[test]
  fn a_shaft_can_hang_where_the_check_valve_opens()
  {
    let (density, flow, head) = (1141.0_f64, 0.45, 3500.0);
    let point = PumpDesignPoint {
      speed: 2000.0,
      volumetric_flow: flow,
      head,
      efficiency: 0.78,
    };
    let characteristic = PumpCharacteristic::generic_centrifugal();
    let pump = Pump::new(point, characteristic).unwrap();
    let rise = pressure_rise_from_head(head, density);
    let line = DischargeLine {
      density,
      static_pressure_rise: 1.32 * 0.95 * 0.95 * rise,
      resistance: 0.0,
    };
    let turbine = turbine(2000.0, 0.57 * rise * flow / 0.78);
    let shaft = Turbopump::new(
      turbine,
      [ShaftPump { pump, speed_ratio: 1.0 }],
      Rotor::new(0.5, 0.0).unwrap(),
    )
    .unwrap();
    let speed = shaft.steady_speed(&supply(), &[line]).unwrap();
    assert!(relative(speed, 0.95 * 2000.0) < 1.0e-14, "{speed}");
    let below = shaft.state(speed * (1.0 - 1.0e-9), &supply(), &[line]);
    let above = shaft.state(speed * (1.0 + 1.0e-9), &supply(), &[line]);
    assert_eq!(below.pumps[0].volumetric_flow, 0.0);
    assert!(above.pumps[0].volumetric_flow > 0.4 * flow);
    let torque = pump.design_torque(density);
    assert!(below.net_torque > 0.1 * torque);
    assert!(above.net_torque < -0.1 * torque);
  }

  /// This pump takes more torque at no flow than at its best flow, so its load
  /// falls when the check valve opens, and the shaft has two stable speeds. A
  /// start from rest reaches the lower one, behind the shut valve. The search
  /// returns the other here: it promises a stable speed, not the first.
  #[test]
  fn a_shaft_can_have_two_stable_speeds()
  {
    let (density, flow, head) = (1141.0_f64, 0.45, 3500.0);
    let point = PumpDesignPoint {
      speed: 2000.0,
      volumetric_flow: flow,
      head,
      efficiency: 0.78,
    };
    let characteristic = PumpCharacteristic::new(1.5, -1.5, 1.8).unwrap();
    let pump = Pump::new(point, characteristic).unwrap();
    let rise = pressure_rise_from_head(head, density);
    let line =
      DischargeLine { density, static_pressure_rise: rise, resistance: 0.0 };
    let shaft = Turbopump::new(
      turbine(2000.0, 0.91 * rise * flow / 0.78),
      [ShaftPump { pump, speed_ratio: 1.0 }],
      Rotor::new(0.5, 0.0).unwrap(),
    )
    .unwrap();
    let settle = |start: f64| {
      let rate = |_: f64, y: &[f64; 1]| {
        [shaft.state(y[0], &supply(), &[line]).angular_acceleration]
      };
      let mut y = [start];
      for _ in 0..4000
      {
        y = advance(&rate, &y, 1.0e-3);
      }
      y[0]
    };
    let (from_rest, from_above) = (settle(0.0), settle(4000.0));
    let opening = 2000.0 / 1.5_f64.sqrt();
    assert!(from_rest < 0.95 * opening, "{from_rest}");
    assert!(from_above > 1.15 * opening, "{from_above}");
    for speed in [from_rest, from_above]
    {
      let net = |speed| shaft.state(speed, &supply(), &[line]).net_torque;
      assert!(net(0.99 * speed) > 0.0 && net(1.01 * speed) < 0.0);
      assert!(net(speed).abs() < 1.0e-9 * pump.design_torque(density));
    }
    let steady = shaft.steady_speed(&supply(), &[line]).unwrap();
    assert!(relative(steady, from_above) < 1.0e-12, "{steady}");
  }

  /// Comparisons that clamp are where a NaN could turn into a plausible speed
  /// or acceleration.
  #[test]
  fn what_is_not_a_number_stays_visible()
  {
    let rotor = Rotor::new(0.1, 5.0).unwrap();
    assert!(rotor.angular_acceleration(0.0, f64::NAN, 0.0).is_nan());
    assert!(rotor.angular_acceleration(0.0, 9.0, f64::NAN).is_nan());
    let (turbopump, lines) = turbopump();
    let mut unknown = lines;
    unknown[1].resistance = f64::NAN;
    let state = turbopump.state(2000.0, &supply(), &unknown);
    assert!(state.net_torque.is_nan() && state.load_torque.is_nan());
    // Behind the shut check valve the shaft starts; there is no speed at which
    // it is known to stop.
    assert_eq!(
      turbopump.steady_speed(&supply(), &unknown),
      Err(TurbopumpError::NoSteadySpeed)
    );
    unknown[1].static_pressure_rise = f64::NAN;
    assert_eq!(
      turbopump.steady_speed(&supply(), &unknown),
      Err(TurbopumpError::DoesNotStart)
    );
  }

  #[test]
  fn liquid_through_stopped_pumps_can_start_the_shaft()
  {
    // Tank pressure pushes liquid through the pumps at rest. Their torque on
    // the shaft is negative, which adds to the turbine torque.
    let (turbopump, lines) = turbopump();
    let open = lines.map(|line| DischargeLine {
      static_pressure_rise: -2.0e5,
      ..line
    });
    let state = turbopump.state(0.0, &supply(), &open);
    assert!(state.pumps.iter().all(|pump| pump.volumetric_flow > 0.0));
    assert!(state.load_torque < 0.0);
    assert!(state.net_torque > state.turbine.torque - 40.0);
  }

  /// The steady state that the engine model of NASA TM-107318 predicts for the
  /// RL10A-3-3A, Table 6.1.1 (p. 37), is a steady state of this model. The
  /// gas is a perfect gas chosen to give the isentropic drop of the table; the
  /// pumps have the generic characteristic with their best points at the table
  /// values, and the lines pass the table flows. Then the torques balance and
  /// the speed comes out.
  #[test]
  fn steady_state_of_another_engine_model_is_a_steady_state_here()
  {
    let pound = 0.45359237;
    let pound_force = pound * STANDARD_GRAVITY;
    let inch = 0.0254;
    let square_inch = inch * inch;
    let speed = 31_494.0 * REVOLUTION_PER_MINUTE;
    let oxygen_speed = 12_598.0 * REVOLUTION_PER_MINUTE;
    // lb/s, ft, gal/min, efficiency, speed ratio.
    let tables = [
      (6.161, 16_858.0, 637.8, 0.5854, 1.0),
      (6.118, 17_901.0, 641.0, 0.5686, 1.0),
      (30.76, 1212.0, 199.9, 0.6408, oxygen_speed / speed),
    ];
    let mut pumps = Vec::new();
    let mut lines = Vec::new();
    for (mass_flow, head, flow, efficiency, speed_ratio) in tables
    {
      let volumetric_flow = flow * GALLON_PER_MINUTE;
      let point = PumpDesignPoint {
        speed: speed * speed_ratio,
        volumetric_flow,
        head: head * FOOT,
        efficiency,
      };
      let density = mass_flow * pound / volumetric_flow;
      let shape = PumpCharacteristic::generic_centrifugal();
      let pump = Pump::new(point, shape).unwrap();
      pumps.push(ShaftPump { pump, speed_ratio });
      lines.push(DischargeLine {
        density,
        static_pressure_rise: 0.0,
        resistance: pressure_rise_from_head(point.head, density)
          / (volumetric_flow * volumetric_flow),
      });
    }
    let pumps: [ShaftPump<f64>; 3] = pumps.try_into().unwrap();
    let lines: [DischargeLine<f64>; 3] = lines.try_into().unwrap();

    let supply = TurbineSupply {
      inlet_pressure: 813.8 * pound_force / square_inch,
      inlet_temperature: 384.2 * 5.0 / 9.0,
      outlet_pressure: 813.8 * pound_force / square_inch / 1.402,
    };
    let efficiency = 0.7353;
    let drop = 92.02 * 2326.0 / efficiency;
    let gamma = 1.4_f64;
    let released = 1.0 - 1.402_f64.powf(-(gamma - 1.0) / gamma);
    let specific_heat = drop / (supply.inlet_temperature * released);
    let gas =
      WorkingGas::new(specific_heat * (gamma - 1.0) / gamma, gamma).unwrap();
    let stage =
      TurbineStage::impulse(18.0 * DEGREE, 0.4581, 0.97, 0.84).unwrap();
    let mean_radius = 5.90 * inch / 2.0;
    let ratio = speed * mean_radius / (2.0 * drop).sqrt();
    let fraction = shaft_work_fraction(&stage, 2, ratio, efficiency).unwrap();
    let area =
      turbine_nozzle_area(&gas, &stage, 2, 6.056 * pound, &supply).unwrap();
    let turbine =
      Turbine::new(gas, stage, 2, mean_radius, area, fraction).unwrap();
    let rotor = Rotor::new(
      0.0776 * pound_force * inch,
      20.0 * pound_force * inch,
    )
    .unwrap();
    let engine = Turbopump::new(turbine, pumps, rotor).unwrap();

    let state = engine.state(speed, &supply, &lines);
    let printed = 1577.8 * pound_force * inch;
    assert!(relative(state.turbine.torque, printed) < 5.0e-4);
    assert!(state.net_torque.abs() < 5.0e-4 * printed);
    let absorbed = state.pumps.iter().map(|pump| pump.shaft_power).sum::<f64>()
      + rotor.drag_torque() * speed;
    let error = power_balance_error(state.turbine.power, absorbed).unwrap();
    assert!(error.abs() < 5.0e-4);
    let steady = engine.steady_speed(&supply, &lines).unwrap();
    assert!(relative(steady, speed) < 5.0e-4, "{steady} {speed}");
  }

  /// Turbine power against pump powers, hp, of three Russian engines in Sutton
  /// Table 11-3. What is left is for drag and rounding.
  #[test]
  fn pumps_of_sutton_table_11_3_take_nearly_all_the_turbine_power()
  {
    let engines = [
      (17_588.0, 11_210.0 + 6145.0),
      (257_360.0, 175_600.0 + 77_760.0),
      (25_490.0, 16_150.0 + 8850.0),
    ];
    for (turbine_power, pump_power) in engines
    {
      let error = power_balance_error(turbine_power, pump_power).unwrap();
      assert!(error > 0.0 && error < 0.02, "{error}");
    }
    assert_eq!(power_balance_error(0.5, 0.375), Some(0.25));
    assert_eq!(power_balance_error(0.0, 1.0), None);
    assert_eq!(power_balance_error(-1.0, 0.0), None);
  }

  #[test]
  fn critical_speed_is_that_of_an_unbalanced_disk()
  {
    // Whirl amplitude over eccentricity, u^2 / (1 - u^2) with u = omega /
    // omega_c, is unbounded at the critical speed.
    let critical = critical_speed(2.0e8_f64, 5.0);
    assert!(relative(critical * critical, 2.0e8 / 5.0) < 1.0e-15);
    assert!(!is_clear_of_critical_speed(critical, critical));
    assert!(!is_clear_of_critical_speed(0.8001 * critical, critical));
    assert!(!is_clear_of_critical_speed(1.1999 * critical, critical));
    assert!(is_clear_of_critical_speed(0.7999 * critical, critical));
    assert!(is_clear_of_critical_speed(1.2001 * critical, critical));
  }

  #[test]
  fn steady_speed_needs_a_turbine_that_wins_and_then_loses()
  {
    // Held, balanced at rest, and unknown.
    assert_eq!(
      steady_speed(|_: f64| -1.0, 1.0),
      Err(TurbopumpError::DoesNotStart)
    );
    assert_eq!(
      steady_speed(|speed: f64| speed * (50.0 - speed), 1.0),
      Err(TurbopumpError::DoesNotStart)
    );
    assert_eq!(
      steady_speed(|_: f64| f64::NAN, 1.0),
      Err(TurbopumpError::DoesNotStart)
    );
    assert_eq!(
      steady_speed(|_: f64| 1.0, 1.0),
      Err(TurbopumpError::NoSteadySpeed)
    );
    let net = |speed: f64| 100.0 - speed;
    // A first bound that is the speed itself, or that doubles onto it, too.
    for first in [1.0e-3, 50.0, 100.0, 1.0e6, 0.0, f64::NAN, f64::INFINITY]
    {
      let speed = steady_speed(net, first).unwrap();
      assert!((speed - 100.0).abs() < 1.0e-12, "{first}");
    }
  }

  #[test]
  fn rejects_impossible_shafts()
  {
    assert_eq!(
      Rotor::new(0.0, 1.0),
      Err(TurbopumpError::NonPositiveMomentOfInertia)
    );
    assert_eq!(
      Rotor::new(1.0, -1.0),
      Err(TurbopumpError::NegativeDragTorque)
    );
    assert_eq!(
      Rotor::new(1.0, f64::NAN),
      Err(TurbopumpError::NegativeDragTorque)
    );
    let (turbopump, _) = turbopump();
    let [mut first, second] = turbopump.pumps();
    first.speed_ratio = 0.0;
    assert_eq!(
      Turbopump::new(turbopump.turbine(), [first, second], turbopump.rotor()),
      Err(TurbopumpError::NonPositiveSpeedRatio)
    );
  }
}
