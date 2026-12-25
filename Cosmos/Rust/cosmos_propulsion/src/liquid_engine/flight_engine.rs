//! The engine a flight simulation sees: chamber pressure in, thrust and mass
//! flow out, from vacuum to sea level.
//!
//! `FlightEngine::new` validates the engine and solves the roots that depend on
//! the nozzle alone, the exit Mach number and the pressure ratio at which
//! separation begins. `engine_output` then needs no root while the nozzle flows
//! full, and eight Newton steps when it is separated, so it can run in a GPU
//! kernel. The chamber pressure is a state of the flight: it follows its
//! command with a first-order lag.
//!
//! Derivation: `documents/derivations/NozzlePerformance.md` sections 4 and 6;
//! an equation number in parentheses is one of that note. C++ twin:
//! `Propulsion/LiquidRocketEngine/FlightEngine.h`, host and device.

use cosmos_numerical::field::RealField;

use super::nozzle::performance::{
  unchoked_mass_flow_fraction, unchoked_thrust_coefficient, NozzleExpansion,
};
use super::nozzle::separation::{
  admitted_by_normal_shock, separated_thrust_coefficient,
  separation_mach_number, separation_onset_pressure_ratio, SeparationCriterion,
};
use crate::solid_rocket_motor::combustion_products::critical_pressure_ratio;

/// Least delivered over ideal exit momentum the constructor takes. From 1/2 up
/// the thrust of a separated nozzle is proved positive (section 4.5 of the
/// note); real nozzles are above 0.9.
pub const MINIMUM_MOMENTUM_FACTOR: f64 = 0.5;

/// An engine parameter outside its physical domain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FlightEngineError
{
  NonPositiveDesignChamberPressure,
  NonPositiveThroatArea,
  /// The exit area must be finite and not below the throat area.
  InvalidExitArea,
  NonPositiveCharacteristicVelocity,
  HeatCapacityRatioNotAboveOne,
  /// It must lie in (0, 1], leave a momentum factor of 1/2 or more, and a
  /// positive thrust when the nozzle is separated.
  InvalidThrustCoefficientEfficiency,
  NegativeMixtureRatio,
  /// 0 <= minimum <= maximum and maximum > 0 must hold.
  InvalidThrottleRange,
  NonPositiveThrottleTimeConstant,
  InvalidSeparationCriterion,
  /// The separation law asks for more compression than a normal shock gives.
  SeparationCriterionExceedsNormalShock,
}

/// What defines an engine. SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlightEngineParameters<T: RealField>
{
  /// Nozzle stagnation pressure at throttle 1, Pa.
  pub design_chamber_pressure: T,
  /// m^2.
  pub throat_area: T,
  /// m^2.
  pub exit_area: T,
  /// Delivered c* = p_c A_t / mass flow, m/s.
  pub characteristic_velocity: T,
  /// Effective constant value for the expansion. For oxygen and methane near
  /// equilibrium about 1.135, not 1.2 (section 6.6 of the note).
  pub heat_capacity_ratio: T,
  /// Delivered over ideal thrust coefficient in vacuum at the design area
  /// ratio.
  pub thrust_coefficient_efficiency: T,
  /// Oxidizer over fuel, by mass.
  pub mixture_ratio: T,
  /// Fractions of the design chamber pressure.
  pub minimum_throttle: T,
  pub maximum_throttle: T,
  /// First-order lag of the chamber pressure, s.
  pub throttle_time_constant: T,
  /// The law for flow separation. The published ones disagree by nearly a
  /// factor of two, so there is no default.
  pub separation_criterion: SeparationCriterion<T>,
}

/// A validated engine. The first fields are the parameters; the last ones are
/// functions of them, set by `new`. Build a new engine instead of changing a
/// field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlightEngine<T: RealField>
{
  /// Nozzle stagnation pressure at throttle 1, Pa.
  pub design_chamber_pressure: T,
  /// m^2.
  pub throat_area: T,
  /// m^2.
  pub exit_area: T,
  /// Delivered, m/s.
  pub characteristic_velocity: T,
  /// Effective, for the expansion.
  pub heat_capacity_ratio: T,
  /// Delivered over ideal thrust coefficient in vacuum.
  pub thrust_coefficient_efficiency: T,
  /// Oxidizer over fuel, by mass.
  pub mixture_ratio: T,
  /// Fractions of the design chamber pressure.
  pub minimum_throttle: T,
  pub maximum_throttle: T,
  /// First-order lag of the chamber pressure, s.
  pub throttle_time_constant: T,
  pub separation_criterion: SeparationCriterion<T>,

  /// A_e / A_t.
  pub expansion_ratio: T,
  /// Of the nozzle flowing full.
  pub exit_mach_number: T,
  /// Exit over chamber pressure of the nozzle flowing full.
  pub exit_pressure_ratio: T,
  /// Delivered vacuum thrust over p_c A_t.
  pub vacuum_thrust_coefficient: T,
  /// Delivered over ideal axial exit momentum, Eq. (6.1).
  pub momentum_factor: T,
  /// Ambient over chamber pressure above which the throat is not choked.
  pub critical_pressure_ratio: T,
  /// Ambient over chamber pressure above which the nozzle is not full.
  pub separation_onset_pressure_ratio: T,
}

/// Thrust and flow at one chamber pressure and one ambient pressure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineOutput<T: RealField>
{
  /// Along the nozzle axis, against the jet, N.
  pub thrust: T,
  /// Propellant leaving through the nozzle, kg/s.
  pub mass_flow: T,
  /// Static pressure at the exit plane, Pa: the ambient pressure unless the
  /// nozzle flows full.
  pub exit_pressure: T,
  /// Whether the stream has left the wall before the exit.
  pub separated: bool,
}

impl<T: RealField> FlightEngine<T>
{
  pub fn new(
    parameters: FlightEngineParameters<T>,
  ) -> Result<Self, FlightEngineError>
  {
    use FlightEngineError::*;
    let zero = T::zero();
    let one = T::one();
    let positive = |value: T| value > zero && value.is_finite();
    let gamma = parameters.heat_capacity_ratio;
    let mixture_ratio = parameters.mixture_ratio;
    if !positive(parameters.design_chamber_pressure)
    {
      return Err(NonPositiveDesignChamberPressure);
    }
    if !positive(parameters.throat_area)
    {
      return Err(NonPositiveThroatArea);
    }
    if !positive(parameters.characteristic_velocity)
    {
      return Err(NonPositiveCharacteristicVelocity);
    }
    if !(gamma > one && gamma.is_finite())
    {
      return Err(HeatCapacityRatioNotAboveOne);
    }
    if !(mixture_ratio >= zero && mixture_ratio.is_finite())
    {
      return Err(NegativeMixtureRatio);
    }
    if !(parameters.minimum_throttle >= zero
      && parameters.minimum_throttle <= parameters.maximum_throttle
      && positive(parameters.maximum_throttle))
    {
      return Err(InvalidThrottleRange);
    }
    if !positive(parameters.throttle_time_constant)
    {
      return Err(NonPositiveThrottleTimeConstant);
    }

    let expansion_ratio = parameters.exit_area / parameters.throat_area;
    let expansion = NozzleExpansion::new(expansion_ratio, gamma)
      .map_err(|_| InvalidExitArea)?;
    let exit_mach_number = expansion.exit_mach_number();
    let efficiency = parameters.thrust_coefficient_efficiency;
    let momentum_factor = expansion.momentum_factor_from_efficiency(efficiency);
    if !(efficiency <= one
      && momentum_factor >= T::from_f64(MINIMUM_MOMENTUM_FACTOR))
    {
      return Err(InvalidThrustCoefficientEfficiency);
    }

    let law = parameters.separation_criterion;
    let law = SeparationCriterion::new(law.coefficient, law.mach_exponent)
      .map_err(|_| InvalidSeparationCriterion)?;
    if !admitted_by_normal_shock(&law, gamma)
    {
      return Err(SeparationCriterionExceedsNormalShock);
    }
    let critical = critical_pressure_ratio(gamma);
    let least_separated_thrust = separated_thrust_coefficient(
      separation_mach_number(&law, critical, gamma),
      momentum_factor,
      critical,
      gamma,
    );
    if !(least_separated_thrust > zero)
    {
      return Err(InvalidThrustCoefficientEfficiency);
    }

    Ok(Self {
      design_chamber_pressure: parameters.design_chamber_pressure,
      throat_area: parameters.throat_area,
      exit_area: parameters.exit_area,
      characteristic_velocity: parameters.characteristic_velocity,
      heat_capacity_ratio: gamma,
      thrust_coefficient_efficiency: efficiency,
      mixture_ratio,
      minimum_throttle: parameters.minimum_throttle,
      maximum_throttle: parameters.maximum_throttle,
      throttle_time_constant: parameters.throttle_time_constant,
      separation_criterion: law,
      expansion_ratio,
      exit_mach_number,
      exit_pressure_ratio: expansion.exit_pressure_ratio(),
      vacuum_thrust_coefficient: efficiency
        * expansion.vacuum_thrust_coefficient(),
      momentum_factor,
      critical_pressure_ratio: critical,
      separation_onset_pressure_ratio: separation_onset_pressure_ratio(
        &law,
        exit_mach_number,
        gamma,
      ),
    })
  }
}

/// Thrust and mass flow at a chamber pressure and an ambient pressure >= 0,
/// both absolute, Pa.
///
/// With no overpressure nothing flows and thrust and mass flow are exactly
/// zero. Otherwise the nozzle flows full, or its stream has left the wall
/// (section 4 of the note), or its throat is not choked. A NaN pressure gives a
/// NaN thrust; only a chamber at zero is off whatever surrounds it.
pub fn engine_output<T: RealField>(
  engine: &FlightEngine<T>,
  chamber_pressure: T,
  ambient_pressure: T,
) -> EngineOutput<T>
{
  let zero = T::zero();
  if chamber_pressure <= zero || chamber_pressure <= ambient_pressure
  {
    return EngineOutput {
      thrust: zero,
      mass_flow: zero,
      exit_pressure: ambient_pressure,
      separated: false,
    };
  }
  let gamma = engine.heat_capacity_ratio;
  let scale = chamber_pressure * engine.throat_area;
  let choked_mass_flow = scale / engine.characteristic_velocity;
  let ambient_ratio = ambient_pressure / chamber_pressure;
  if ambient_ratio <= engine.separation_onset_pressure_ratio
  {
    return EngineOutput {
      thrust: engine.vacuum_thrust_coefficient * scale
        - ambient_pressure * engine.exit_area,
      mass_flow: choked_mass_flow,
      exit_pressure: engine.exit_pressure_ratio * chamber_pressure,
      separated: false,
    };
  }
  if ambient_ratio > engine.critical_pressure_ratio
  {
    return EngineOutput {
      thrust: engine.momentum_factor
        * unchoked_thrust_coefficient(ambient_ratio, gamma)
        * scale,
      mass_flow: unchoked_mass_flow_fraction(ambient_ratio, gamma)
        * choked_mass_flow,
      exit_pressure: ambient_pressure,
      separated: engine.expansion_ratio > T::one(),
    };
  }
  let mach =
    separation_mach_number(&engine.separation_criterion, ambient_ratio, gamma);
  let coefficient = separated_thrust_coefficient(
    mach,
    engine.momentum_factor,
    ambient_ratio,
    gamma,
  );
  EngineOutput {
    thrust: coefficient * scale,
    mass_flow: choked_mass_flow,
    exit_pressure: ambient_pressure,
    separated: true,
  }
}

/// The chamber pressure a throttle asks for, Pa: 0 for a throttle of 0 or less,
/// otherwise the throttle, held to the engine's range, times the design value.
pub fn commanded_chamber_pressure<T: RealField>(
  engine: &FlightEngine<T>,
  throttle: T,
) -> T
{
  if throttle <= T::zero()
  {
    return T::zero();
  }
  let held = if throttle < engine.minimum_throttle
  {
    engine.minimum_throttle
  }
  else if throttle > engine.maximum_throttle
  {
    engine.maximum_throttle
  }
  else
  {
    throttle
  };
  held * engine.design_chamber_pressure
}

/// The rate of the chamber pressure, Pa/s, on its way to the commanded value:
/// (p_commanded - p) / tau.
pub fn chamber_pressure_rate<T: RealField>(
  engine: &FlightEngine<T>,
  chamber_pressure: T,
  commanded_chamber_pressure: T,
) -> T
{
  (commanded_chamber_pressure - chamber_pressure)
    / engine.throttle_time_constant
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::liquid_engine::nozzle::performance::specific_impulse;
  use crate::solid_rocket_motor::combustion_products::flow_function;

  const SEA_LEVEL: f64 = 101325.0;
  const DESIGN: f64 = 3.0e7;
  const EFFICIENCY: f64 = 0.96620793153;

  /// ESTIMATE of a Raptor-class engine; no public document gives all of it.
  /// Throat radius 4.362 in and area ratio 34.34: FAA-hosted report 2019-001b
  /// (18 June 2019), Table 1. 300 bar: press. c* and the heat capacity ratio:
  /// equilibrium of oxygen and methane at O/F 3.6 and 300 bar, Cantera 3.2.0,
  /// gri30, liquid reactants at -89.233 and -12.979 kJ/mol, c* 1851.5 m/s times
  /// the report's efficiency 0.986. The efficiency reproduces the report's
  /// 349.6 s at 34.34. The throttle range and lag are placeholders.
  fn raptor_class(expansion_ratio: f64) -> FlightEngineParameters<f64>
  {
    let throat_area = core::f64::consts::PI * (4.362_f64 * 0.0254).powi(2);
    FlightEngineParameters {
      design_chamber_pressure: DESIGN,
      throat_area,
      exit_area: expansion_ratio * throat_area,
      characteristic_velocity: 0.986 * 1851.5,
      heat_capacity_ratio: 1.135,
      thrust_coefficient_efficiency: EFFICIENCY,
      mixture_ratio: 3.6,
      minimum_throttle: 0.4,
      maximum_throttle: 1.0,
      throttle_time_constant: 0.1,
      separation_criterion: SeparationCriterion::stark(),
    }
  }

  fn engine(expansion_ratio: f64) -> FlightEngine<f64>
  {
    FlightEngine::new(raptor_class(expansion_ratio)).unwrap()
  }

  fn assert_relative(computed: f64, expected: f64, tolerance: f64)
  {
    assert!(
      (computed / expected - 1.0).abs() < tolerance,
      "{computed:e} against {expected:e}"
    );
  }

  #[test]
  fn full_nozzle_gives_the_delivered_coefficient_less_the_ambient_push()
  {
    for expansion_ratio in [34.34, 80.0]
    {
      let engine = engine(expansion_ratio);
      let nozzle = NozzleExpansion::new(expansion_ratio, 1.135).unwrap();
      for chamber_pressure in [2.5e7, DESIGN]
      {
        let scale = chamber_pressure * engine.throat_area;
        let vacuum = engine_output(&engine, chamber_pressure, 0.0);
        let coefficient = EFFICIENCY * nozzle.vacuum_thrust_coefficient();
        let exit_pressure = nozzle.exit_pressure_ratio() * chamber_pressure;
        assert!(!vacuum.separated);
        assert_relative(vacuum.thrust, coefficient * scale, 1.0e-14);
        assert_relative(vacuum.mass_flow, scale / 1825.579, 1.0e-14);
        assert_relative(vacuum.exit_pressure, exit_pressure, 1.0e-14);
        for ambient_pressure in [1.0, 2.0e4, SEA_LEVEL]
        {
          let output =
            engine_output(&engine, chamber_pressure, ambient_pressure);
          assert!(!output.separated);
          assert_eq!(output.mass_flow, vacuum.mass_flow);
          assert_eq!(output.exit_pressure, vacuum.exit_pressure);
          let push = ambient_pressure * engine.exit_area;
          let error = vacuum.thrust - output.thrust - push;
          assert!(error.abs() < 1.0e-14 * vacuum.thrust);
          // momentum at the momentum factor, pressure in full
          let coefficient = nozzle.thrust_coefficient(
            engine.momentum_factor,
            ambient_pressure / chamber_pressure,
          );
          assert_relative(output.thrust, coefficient * scale, 1.0e-13);
        }
      }
    }
  }

  #[test]
  fn nothing_flows_without_overpressure()
  {
    let engine = engine(34.34);
    for (chamber_pressure, ambient_pressure) in [
      (0.0, 0.0),
      (0.0, SEA_LEVEL),
      (-1.0, 0.0),
      (SEA_LEVEL, SEA_LEVEL),
      (0.5 * SEA_LEVEL, SEA_LEVEL),
    ]
    {
      let output = engine_output(&engine, chamber_pressure, ambient_pressure);
      assert_eq!(output.thrust, 0.0);
      assert_eq!(output.mass_flow, 0.0);
      assert_eq!(output.exit_pressure, ambient_pressure);
      assert!(!output.separated);
    }
    // one pascal above ambient, Bernoulli's incompressible jet: a flow of
    // A_t sqrt(2 rho dp) with rho = p / (Gamma c*)^2, and a thrust of 2 dp A_t
    let trickle = engine_output(&engine, SEA_LEVEL + 1.0, SEA_LEVEL);
    assert!(trickle.separated);
    let density_root = SEA_LEVEL.sqrt()
      / (flow_function(1.135) * engine.characteristic_velocity);
    let flow = engine.throat_area * 2.0_f64.sqrt() * density_root;
    assert_relative(trickle.mass_flow, flow, 2.0e-5);
    let jet = 2.0 * engine.momentum_factor * engine.throat_area;
    assert_relative(trickle.thrust, jet, 2.0e-5);
    assert_eq!(trickle.exit_pressure, SEA_LEVEL);
  }

  /// With a chamber at one pascal the ambient pressure is the pressure ratio
  /// itself, so the boundaries can be hit exactly. They belong to the choked
  /// and to the full nozzle.
  #[test]
  fn boundaries_belong_to_the_full_and_to_the_choked_nozzle()
  {
    let next = |ratio: f64| ratio * (1.0 + f64::EPSILON);
    let mut parameters = raptor_class(34.34);
    parameters.separation_criterion = SeparationCriterion::summerfield();
    let engine = FlightEngine::new(parameters).unwrap();
    let onset = engine.separation_onset_pressure_ratio;
    let full = engine_output(&engine, 1.0, onset);
    assert!(!full.separated);
    assert_eq!(full.exit_pressure, engine.exit_pressure_ratio);
    assert!(engine_output(&engine, 1.0, next(onset)).separated);

    // a constant ratio jumps up where the throat unchokes
    let critical = engine.critical_pressure_ratio;
    let choked = engine_output(&engine, 1.0, critical);
    let unchoked = engine_output(&engine, 1.0, next(critical));
    assert_eq!(
      choked.mass_flow,
      engine.throat_area / engine.characteristic_velocity
    );
    assert!(choked.separated && unchoked.separated);
    let jump = (unchoked.thrust - choked.thrust) / engine.throat_area;
    assert!((0.05..0.12).contains(&jump), "{jump}");

    // even a bell a millionth wider than its throat is left behind by the jet
    let slight = FlightEngine::new(raptor_class(1.0 + 1.0e-6)).unwrap();
    assert!(engine_output(&slight, 1.5 * SEA_LEVEL, SEA_LEVEL).separated);
  }

  /// From shut to 120 % at sea level the thrust and the flow rise without a
  /// jump through all four regimes. Per pascal the thrust rises by less than
  /// 2.5 A_t. The flow starts like a square root, so its largest step is the
  /// first one, 5 % of the choked flow at ambient pressure.
  #[test]
  fn thrust_is_continuous_and_rising_in_chamber_pressure()
  {
    for expansion_ratio in [1.0, 34.34, 80.0]
    {
      let engine = engine(expansion_ratio);
      let step = 50.0;
      let steepest = 2.5 * engine.throat_area * step;
      let largest_step_of_flow =
        0.06 * SEA_LEVEL * engine.throat_area / engine.characteristic_velocity;
      let mut previous = engine_output(&engine, 0.0, SEA_LEVEL);
      let (mut unchoked, mut separated, mut full) = (0, 0, 0);
      for index in 1..720_000
      {
        let chamber_pressure = step * index as f64;
        let output = engine_output(&engine, chamber_pressure, SEA_LEVEL);
        let rise = output.thrust - previous.thrust;
        assert!(rise >= 0.0 && rise < steepest);
        let rise = output.mass_flow - previous.mass_flow;
        assert!(rise >= 0.0 && rise < largest_step_of_flow);
        previous = output;
        let ratio = SEA_LEVEL / chamber_pressure;
        if ratio >= 1.0
        {
          assert_eq!(output.thrust, 0.0);
        }
        else if ratio > engine.critical_pressure_ratio
        {
          unchoked += 1;
        }
        else if output.separated
        {
          separated += 1;
        }
        else
        {
          full += 1;
        }
      }
      assert!(unchoked > 1000 && full > 100_000);
      assert_eq!(separated > 0, expansion_ratio > 1.0);
    }
  }

  #[test]
  fn separated_nozzle_matches_the_station_of_the_law()
  {
    let engine = engine(80.0);
    let onset = SEA_LEVEL / engine.separation_onset_pressure_ratio;
    for fraction in [0.05, 0.3, 0.999]
    {
      let chamber_pressure = fraction * onset;
      let scale = chamber_pressure * engine.throat_area;
      let output = engine_output(&engine, chamber_pressure, SEA_LEVEL);
      assert!(output.separated);
      assert_eq!(output.exit_pressure, SEA_LEVEL);
      let ratio = SEA_LEVEL / chamber_pressure;
      let law = SeparationCriterion::stark();
      let mach = separation_mach_number(&law, ratio, 1.135);
      let factor = engine.momentum_factor;
      let thrust =
        separated_thrust_coefficient(mach, factor, ratio, 1.135) * scale;
      assert_relative(output.thrust, thrust, 1.0e-14);
      let mass_flow = scale / engine.characteristic_velocity;
      assert_relative(output.mass_flow, mass_flow, 1.0e-14);
      // a full nozzle would drag its over-expanded wall along
      let full = engine.vacuum_thrust_coefficient * scale
        - SEA_LEVEL * engine.exit_area;
      assert!(output.thrust > full);
    }
    let above = engine_output(&engine, onset * (1.0 + 1.0e-12), SEA_LEVEL);
    let below = engine_output(&engine, onset * (1.0 - 1.0e-12), SEA_LEVEL);
    assert!(!above.separated && below.separated);
    assert_relative(above.thrust, below.thrust, 1.0e-11);
  }

  /// Thrust and flow are homogeneous of degree one in the two pressures. A
  /// power of two scales a floating-point number without rounding.
  #[test]
  fn output_scales_with_the_pressures()
  {
    let engine = engine(80.0);
    for chamber_pressure in [1.5e5, 1.0e6, 2.0e7, DESIGN]
    {
      let one = engine_output(&engine, chamber_pressure, SEA_LEVEL);
      let four =
        engine_output(&engine, 4.0 * chamber_pressure, 4.0 * SEA_LEVEL);
      assert_eq!(four.thrust, 4.0 * one.thrust);
      assert_eq!(four.mass_flow, 4.0 * one.mass_flow);
      assert_eq!(four.exit_pressure, 4.0 * one.exit_pressure);
      assert_eq!(four.separated, one.separated);
    }
  }

  /// Every law, gas and nozzle the constructor accepts pushes, never pulls.
  #[test]
  fn thrust_is_never_negative()
  {
    let laws = [
      SeparationCriterion::stark(),
      SeparationCriterion::summerfield(),
      SeparationCriterion::constant_pressure_ratio(0.26).unwrap(),
      SeparationCriterion::new(0.5, 1.0).unwrap(),
    ];
    let (mut accepted, mut refused) = (0, 0);
    let mut push = |parameters: FlightEngineParameters<f64>| {
      let Ok(engine) = FlightEngine::new(parameters) else
      {
        refused += 1;
        return;
      };
      accepted += 1;
      for index in 0..400
      {
        let overpressure = 10.0_f64.powf(-3.0 + 0.015 * index as f64);
        let chamber_pressure = SEA_LEVEL * (1.0 + overpressure);
        let output = engine_output(&engine, chamber_pressure, SEA_LEVEL);
        assert!(output.thrust > 0.0 && output.mass_flow > 0.0);
      }
    };
    for law in laws
    {
      for gamma in [1.05, 1.135, 1.25, 1.4, 1.6]
      {
        for expansion_ratio in [1.0, 1.5, 34.34, 400.0]
        {
          for efficiency in [0.55, 0.8, 1.0]
          {
            let mut parameters = raptor_class(expansion_ratio);
            parameters.separation_criterion = law;
            parameters.heat_capacity_ratio = gamma;
            parameters.thrust_coefficient_efficiency = efficiency;
            push(parameters);
          }
        }
      }
    }
    assert!(accepted > 100 && refused > 10, "{accepted} {refused}");
  }

  #[test]
  fn extreme_but_legal_inputs_stay_finite()
  {
    let engine = engine(80.0);
    let next = |pressure: f64| pressure * (1.0 + f64::EPSILON);
    for (chamber_pressure, ambient_pressure) in [
      (next(SEA_LEVEL), SEA_LEVEL),
      (next(1.0e-9), 1.0e-9),
      (1.0e-300, 0.0),
      (1.0e12, 0.0),
      (1.0e12, 1.0e11),
      (1.0, 1.0e-300),
    ]
    {
      let output = engine_output(&engine, chamber_pressure, ambient_pressure);
      assert!(output.thrust >= 0.0 && output.thrust.is_finite());
      assert!(output.mass_flow >= 0.0 && output.mass_flow.is_finite());
    }
    // in vacuum any pressure at all pushes
    for chamber_pressure in [1.0e-300, 1.0e-9, 1.0e12]
    {
      let output = engine_output(&engine, chamber_pressure, 0.0);
      let coefficient =
        output.thrust / (chamber_pressure * engine.throat_area);
      assert_relative(coefficient, engine.vacuum_thrust_coefficient, 1.0e-14);
    }
    // a pinhole, a bell that is almost a throat, and one of ten thousand
    for (throat_area, expansion_ratio, gamma) in
      [(1.0e-12, 80.0, 1.2), (1.0, 1.0 + 1.0e-12, 1.01), (1.0, 1.0e4, 1.66)]
    {
      let mut parameters = raptor_class(expansion_ratio);
      parameters.throat_area = throat_area;
      parameters.exit_area = throat_area * expansion_ratio;
      parameters.heat_capacity_ratio = gamma;
      let engine = FlightEngine::new(parameters).unwrap();
      for chamber_pressure in [1.5e5, 5.0e5, 5.0e6, 5.0e7, 5.0e8]
      {
        let output = engine_output(&engine, chamber_pressure, SEA_LEVEL);
        let coefficient = output.thrust / (chamber_pressure * throat_area);
        assert!(coefficient > 0.0 && coefficient < 2.5);
      }
    }
  }

  #[test]
  fn derived_fields_follow_from_the_parameters()
  {
    for expansion_ratio in [1.0, 34.34, 80.0]
    {
      let engine = engine(expansion_ratio);
      let nozzle = NozzleExpansion::new(engine.expansion_ratio, 1.135).unwrap();
      assert_relative(engine.expansion_ratio, expansion_ratio, 1.0e-14);
      assert_eq!(engine.exit_mach_number, nozzle.exit_mach_number());
      assert_eq!(engine.exit_pressure_ratio, nozzle.exit_pressure_ratio());
      let efficiency =
        nozzle.efficiency_from_momentum_factor(engine.momentum_factor);
      assert_relative(efficiency, EFFICIENCY, 1.0e-14);
      assert!(
        engine.separation_onset_pressure_ratio
          <= engine.critical_pressure_ratio
      );
      // the vacuum specific impulse is what the efficiency was fitted to
      let impulse = specific_impulse(
        engine.vacuum_thrust_coefficient,
        engine.characteristic_velocity,
      );
      let vacuum = engine_output(&engine, DESIGN, 0.0);
      let measured = vacuum.thrust / (vacuum.mass_flow * 9.80665);
      assert_relative(measured, impulse, 1.0e-14);
    }
    // a bare throat never separates; its jet fills the exit
    let bare = engine(1.0);
    assert_relative(
      bare.separation_onset_pressure_ratio,
      bare.critical_pressure_ratio,
      1.0e-14,
    );
    assert!(!engine_output(&bare, 1.5 * SEA_LEVEL, SEA_LEVEL).separated);
    assert!(!engine_output(&bare, 3.0 * SEA_LEVEL, SEA_LEVEL).separated);
  }

  /// The estimate of section 6.6 of the note at 300 bar, and two public numbers
  /// that did not go into it: 327 s at sea level (Everyday Astronaut) and 258
  /// to 230 tonnes-force for the vacuum and the sea-level engine (Wikipedia),
  /// both secondary sources, accessed 2026-12-25.
  #[test]
  fn estimated_raptor_class_engine_at_area_ratios_34_and_80()
  {
    let impulse = |output: &EngineOutput<f64>| {
      output.thrust / (output.mass_flow * 9.80665)
    };
    let booster = engine(34.34);
    let vacuum = engine_output(&booster, DESIGN, 0.0);
    let sea_level = engine_output(&booster, DESIGN, SEA_LEVEL);
    assert_relative(vacuum.thrust, 2.173e6, 5.0e-4);
    assert_relative(sea_level.thrust, 2.0385e6, 5.0e-4);
    assert_relative(sea_level.exit_pressure, 0.962 * SEA_LEVEL, 1.0e-3);
    assert!((impulse(&vacuum) - 349.6).abs() < 0.05);
    assert!((impulse(&sea_level) - 328.0).abs() < 0.05);
    assert!((impulse(&sea_level) - 327.0).abs() < 2.0);

    let upper = engine(80.0);
    let upper_vacuum = engine_output(&upper, DESIGN, 0.0);
    let upper_sea_level = engine_output(&upper, DESIGN, SEA_LEVEL);
    assert_relative(upper_vacuum.thrust, 2.269e6, 5.0e-4);
    assert!((impulse(&upper_vacuum) - 365.1).abs() < 0.05);
    assert!((impulse(&upper_sea_level) - 314.8).abs() < 0.05);
    let ratio = upper_vacuum.thrust / sea_level.thrust;
    assert!((ratio - 258.0 / 230.0).abs() < 0.015);

    // throttled at sea level: Stark's law keeps the booster bell full to 27 %,
    // the vacuum bell to 68 %; Summerfield's ratio separates them sooner
    let onset = |engine: &FlightEngine<f64>| {
      SEA_LEVEL / engine.separation_onset_pressure_ratio / DESIGN
    };
    assert!((onset(&booster) - 0.273).abs() < 1.0e-3);
    assert!((onset(&upper) - 0.677).abs() < 1.0e-3);
    assert!(!engine_output(&booster, 1.2e7, SEA_LEVEL).separated);
    assert!(engine_output(&upper, 1.2e7, SEA_LEVEL).separated);
    let mut cautious = raptor_class(34.34);
    cautious.separation_criterion = SeparationCriterion::summerfield();
    let cautious = FlightEngine::new(cautious).unwrap();
    assert!((onset(&cautious) - 0.416).abs() < 1.0e-3);
    assert!(engine_output(&cautious, 1.2e7, SEA_LEVEL).separated);
  }

  #[test]
  fn command_is_off_or_within_the_throttle_range()
  {
    let engine = engine(34.34);
    for (throttle, held) in [
      (-0.5, 0.0),
      (0.0, 0.0),
      (1.0e-6, 0.4),
      (0.4, 0.4),
      (0.75, 0.75),
      (1.0, 1.0),
      (1.3, 1.0),
    ]
    {
      let commanded = commanded_chamber_pressure(&engine, throttle);
      assert_eq!(commanded, held * DESIGN);
    }
    assert!(commanded_chamber_pressure(&engine, f64::NAN).is_nan());
  }

  /// The lag is linear, so its solution is an exponential, and RK4 converges to
  /// it with order four.
  #[test]
  fn chamber_pressure_follows_its_command_exponentially()
  {
    let engine = engine(34.34);
    let commanded = commanded_chamber_pressure(&engine, 0.6);
    let duration = 0.25_f64;
    let decay = (-duration / 0.1).exp();
    let exact = commanded + (DESIGN - commanded) * decay;
    let rate = |value: f64| chamber_pressure_rate(&engine, value, commanded);
    let error = |steps: usize| {
      let step = duration / steps as f64;
      let mut pressure = DESIGN;
      for _ in 0..steps
      {
        let first = rate(pressure);
        let second = rate(pressure + 0.5 * step * first);
        let third = rate(pressure + 0.5 * step * second);
        let fourth = rate(pressure + step * third);
        let sum = first + 2.0 * second + 2.0 * third + fourth;
        pressure += step / 6.0 * sum;
      }
      (pressure - exact).abs()
    };
    let order = (error(20) / error(40)).log2();
    assert!((order - 4.0).abs() < 0.1, "{order}");
    assert!(error(40) < 1.0e-6 * DESIGN);
    assert_eq!(rate(commanded), 0.0);
    let shutdown = chamber_pressure_rate(&engine, DESIGN, 0.0);
    assert_relative(shutdown, -10.0 * DESIGN, 1.0e-14);
  }

  #[test]
  fn not_a_number_stays_visible()
  {
    let engine = engine(34.34);
    assert!(engine_output(&engine, f64::NAN, SEA_LEVEL).thrust.is_nan());
    assert!(engine_output(&engine, DESIGN, f64::NAN).thrust.is_nan());
    assert!(engine_output(&engine, f64::NAN, SEA_LEVEL).mass_flow.is_nan());
    // but a chamber without pressure is off whatever surrounds it
    assert_eq!(engine_output(&engine, 0.0, f64::NAN).thrust, 0.0);
  }

  #[test]
  fn construction_refuses_what_is_not_an_engine()
  {
    use FlightEngineError::*;
    const NAN: f64 = f64::NAN;
    const INFINITY: f64 = f64::INFINITY;
    let check = |change: fn(&mut FlightEngineParameters<f64>), expected| {
      let mut parameters = raptor_class(34.34);
      change(&mut parameters);
      assert_eq!(FlightEngine::new(parameters), Err(expected));
    };
    check(
      |p| p.design_chamber_pressure = 0.0,
      NonPositiveDesignChamberPressure,
    );
    check(
      |p| p.design_chamber_pressure = NAN,
      NonPositiveDesignChamberPressure,
    );
    check(|p| p.throat_area = -0.01, NonPositiveThroatArea);
    check(|p| p.exit_area = 0.9 * p.throat_area, InvalidExitArea);
    check(|p| p.exit_area = INFINITY, InvalidExitArea);
    check(
      |p| p.characteristic_velocity = 0.0,
      NonPositiveCharacteristicVelocity,
    );
    check(|p| p.heat_capacity_ratio = 1.0, HeatCapacityRatioNotAboveOne);
    check(|p| p.heat_capacity_ratio = NAN, HeatCapacityRatioNotAboveOne);
    check(|p| p.mixture_ratio = -3.6, NegativeMixtureRatio);
    check(|p| p.mixture_ratio = NAN, NegativeMixtureRatio);
    check(
      |p| p.throttle_time_constant = 0.0,
      NonPositiveThrottleTimeConstant,
    );
    // a percentage, a zero, and a momentum factor below one half
    for efficiency in [96.6, 0.0, 0.4, NAN]
    {
      let mut parameters = raptor_class(34.34);
      parameters.thrust_coefficient_efficiency = efficiency;
      let error = FlightEngine::new(parameters).unwrap_err();
      assert_eq!(error, InvalidThrustCoefficientEfficiency);
    }
    for (minimum, maximum) in [
      (-0.1, 1.0),
      (0.8, 0.7),
      (0.0, 0.0),
      (0.4, INFINITY),
      (NAN, 1.0),
      (0.4, NAN),
    ]
    {
      let mut parameters = raptor_class(34.34);
      parameters.minimum_throttle = minimum;
      parameters.maximum_throttle = maximum;
      let error = FlightEngine::new(parameters).unwrap_err();
      assert_eq!(error, InvalidThrottleRange);
    }
    check(
      |p| p.separation_criterion.coefficient = 2.75,
      InvalidSeparationCriterion,
    );
    // Sutton's lower figure of 10 % as a constant: more than a normal shock
    check(
      |p| {
        p.separation_criterion =
          SeparationCriterion::constant_pressure_ratio(0.1).unwrap()
      },
      SeparationCriterionExceedsNormalShock,
    );
  }

  /// What lies on the edge of the domain and is an engine all the same.
  #[test]
  fn construction_accepts_the_edges_of_the_domain()
  {
    let check = |change: fn(&mut FlightEngineParameters<f64>)| {
      let mut parameters = raptor_class(34.34);
      change(&mut parameters);
      FlightEngine::new(parameters).unwrap()
    };
    // one propellant, a throttle down to nothing, a throttle that is fixed
    check(|p| p.mixture_ratio = 0.0);
    check(|p| p.minimum_throttle = 0.0);
    let fixed = check(|p| p.minimum_throttle = 1.0);
    assert_eq!(commanded_chamber_pressure(&fixed, 0.3), DESIGN);
    // no loss, no bell, a gas with very many degrees of freedom
    assert_relative(
      check(|p| p.thrust_coefficient_efficiency = 1.0).momentum_factor,
      1.0,
      1.0e-14,
    );
    check(|p| p.exit_area = p.throat_area);
    check(|p| p.heat_capacity_ratio = 1.0005);
  }

  /// The least momentum factor is one half, and for a law near the limit of the
  /// normal shock it is the one at which the thrust at choking vanishes
  /// (section 4.5 of the note).
  #[test]
  fn the_least_efficiency_is_where_the_note_puts_it()
  {
    let nozzle = NozzleExpansion::new(34.34, 1.135).unwrap();
    let engine = |law: SeparationCriterion<f64>, factor: f64| {
      let mut parameters = raptor_class(34.34);
      parameters.separation_criterion = law;
      parameters.thrust_coefficient_efficiency =
        nozzle.efficiency_from_momentum_factor(factor);
      FlightEngine::new(parameters)
    };
    let refusal = Err(FlightEngineError::InvalidThrustCoefficientEfficiency);
    let stark = SeparationCriterion::stark();
    assert!(engine(stark, 0.5 + 1.0e-9).is_ok());
    assert_eq!(engine(stark, 0.5 - 1.0e-9), refusal);
    assert_eq!(engine(stark, 1.0 + 1.0e-9), refusal);

    let law = SeparationCriterion::constant_pressure_ratio(0.25).unwrap();
    let (mut refused, mut accepted) = (0.5, 1.0);
    assert_eq!(engine(law, refused + 1.0e-3), refusal);
    for _ in 0..50
    {
      let middle = 0.5 * (refused + accepted);
      if engine(law, middle).is_ok() { accepted = middle }
      else { refused = middle }
    }
    let least = engine(law, accepted).unwrap();
    let at_choking = engine_output(&least, 1.0, least.critical_pressure_ratio);
    let coefficient = at_choking.thrust / least.throat_area;
    assert!((0.0..1.0e-9).contains(&coefficient), "{coefficient:e}");
  }

  #[test]
  fn single_precision_engine_agrees()
  {
    let double = engine(80.0);
    let parameters = raptor_class(80.0);
    let single = FlightEngine::new(FlightEngineParameters {
      design_chamber_pressure: DESIGN as f32,
      throat_area: parameters.throat_area as f32,
      exit_area: parameters.exit_area as f32,
      characteristic_velocity: parameters.characteristic_velocity as f32,
      heat_capacity_ratio: 1.135,
      thrust_coefficient_efficiency: EFFICIENCY as f32,
      mixture_ratio: 3.6,
      minimum_throttle: 0.4,
      maximum_throttle: 1.0,
      throttle_time_constant: 0.1,
      separation_criterion: SeparationCriterion::stark(),
    })
    .unwrap();
    for (chamber_pressure, ambient_pressure) in [
      (DESIGN, 0.0),
      (DESIGN, SEA_LEVEL),
      (1.2e7, SEA_LEVEL),
      (2.0e5, SEA_LEVEL),
      (1.2e5, SEA_LEVEL),
    ]
    {
      let expected = engine_output(&double, chamber_pressure, ambient_pressure);
      let computed = engine_output(
        &single,
        chamber_pressure as f32,
        ambient_pressure as f32,
      );
      assert_relative(computed.thrust as f64, expected.thrust, 3.0e-5);
      assert_relative(computed.mass_flow as f64, expected.mass_flow, 3.0e-5);
      assert_eq!(computed.separated, expected.separated);
    }
  }
}
