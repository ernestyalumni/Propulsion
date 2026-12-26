//! Laws that hold for every fluid whatever its constants are.
//!
//! The derivatives of the laws are taken by central differences of states
//! that the public functions return, so that nothing here repeats a formula
//! of the module. Section 16 of the note has the list.

use cosmos_numerical::quadrature::gauss_legendre::GaussLegendreRule;

use super::helmholtz_fluid::HelmholtzFluid;
use super::process::{compress, heat};
use super::residual_helmholtz::{saturation_limit, ResidualHelmholtz};
use super::substances::*;
use super::{
  EquilibriumState, FluidState, Phase, Propellant, PropellantError};

type Fluid = Box<dyn Propellant<f64>>;
type States = Vec<(f64, f64, Phase)>;

const LIQUID: Phase = Phase::Liquid;
const VAPOR: Phase = Phase::Vapor;
const SUPERCRITICAL: Phase = Phase::Supercritical;

/// Temperature in K, pressure in Pa and phase, from tank to hot channel.
fn oxygen_states() -> States
{
  vec![
    (60.0, 3.0e5, LIQUID), (90.0, 2.0e5, LIQUID), (75.0, 7.9e7, LIQUID),
    (130.0, 3.0e7, LIQUID), (150.0, 5.5e6, LIQUID), (153.0, 4.9e6, LIQUID),
    (95.0, 1.0e5, VAPOR), (145.0, 3.0e6, VAPOR), (160.0, 6.0e6, SUPERCRITICAL),
    (154.7, 9.0e6, SUPERCRITICAL), (300.0, 1.0e5, SUPERCRITICAL),
    (300.0, 7.9e7, SUPERCRITICAL), (900.0, 5.0e6, SUPERCRITICAL),
  ]
}

fn methane_states() -> States
{
  vec![
    (92.0, 1.5e5, LIQUID), (111.0, 6.0e5, LIQUID), (126.0, 8.0e7, LIQUID),
    (180.0, 4.0e6, LIQUID), (189.0, 6.0e6, LIQUID), (112.0, 1.0e5, VAPOR),
    (185.0, 3.5e6, VAPOR), (195.0, 5.2e6, SUPERCRITICAL),
    (250.0, 3.0e7, SUPERCRITICAL), (400.0, 1.0e6, SUPERCRITICAL),
    (900.0, 3.0e7, SUPERCRITICAL),
  ]
}

fn parahydrogen_states() -> States
{
  vec![
    (15.0, 3.0e5, LIQUID), (20.0, 2.0e5, LIQUID), (31.5, 6.0e7, LIQUID),
    (31.0, 1.5e6, LIQUID), (21.0, 1.0e5, VAPOR), (30.0, 6.0e5, VAPOR),
    (34.0, 1.5e6, SUPERCRITICAL), (70.0, 8.0e7, SUPERCRITICAL),
    (200.0, 2.0e7, SUPERCRITICAL), (900.0, 2.0e7, SUPERCRITICAL),
  ]
}

fn fluids() -> Vec<(&'static str, Fluid, States)>
{
  vec![
    ("oxygen", Box::new(oxygen::<f64>().unwrap()) as Fluid, oxygen_states()),
    ("methane", Box::new(methane::<f64>().unwrap()), methane_states()),
    ("parahydrogen", Box::new(parahydrogen::<f64>().unwrap()),
      parahydrogen_states()),
    ("cubic oxygen", Box::new(cubic_oxygen::<f64>().unwrap()),
      oxygen_states()),
    ("cubic methane", Box::new(cubic_methane::<f64>().unwrap()),
      methane_states()),
    ("cubic parahydrogen", Box::new(cubic_parahydrogen::<f64>().unwrap()),
      parahydrogen_states()),
    ("RP-1", Box::new(rocket_propellant_1::<f64>().unwrap()), vec![
      (260.0, 3.0e5, LIQUID), (300.0, 9.0e7, LIQUID), (298.15, 4.0e4, LIQUID),
      (420.0, 4.0e7, LIQUID), (488.0, 1.0e7, LIQUID)]),
  ]
}

/// Slopes of a property at a state, by central differences.
struct Slopes<'a>
{
  fluid: &'a dyn Propellant<f64>,
  temperature: f64,
  pressure: f64,
}

impl Slopes<'_>
{
  fn by_temperature(&self, property: impl Fn(&FluidState<f64>) -> f64) -> f64
  {
    let step = 2.0e-5 * self.temperature;
    let at = |temperature| property(
      &self.fluid.state(temperature, self.pressure).unwrap());
    (at(self.temperature + step) - at(self.temperature - step)) / (2.0 * step)
  }

  fn by_pressure(&self, property: impl Fn(&FluidState<f64>) -> f64) -> f64
  {
    let step = 2.0e-4 * self.pressure;
    let at = |pressure| property(
      &self.fluid.state(self.temperature, pressure).unwrap());
    (at(self.pressure + step) - at(self.pressure - step)) / (2.0 * step)
  }
}

fn assert_close(found: f64, expected: f64, tolerance: f64, what: &str)
{
  assert!(
    ((found - expected) / expected).abs() < tolerance,
    "{what}: {found} instead of {expected}");
}

fn gibbs(state: &FluidState<f64>) -> f64
{
  state.specific_enthalpy - state.temperature * state.specific_entropy
}

fn volume(state: &FluidState<f64>) -> f64
{
  1.0 / state.density
}

/// Every thermodynamic identity at every state of every fluid.
#[test]
fn all_properties_are_derivatives_of_one_potential()
{
  for (name, fluid, states) in fluids()
  {
    for (temperature, pressure, phase) in states
    {
      let what =
        |law: &str| format!("{name} {temperature} K {pressure} Pa, {law}");
      let state = fluid.state(temperature, pressure).unwrap();
      let slopes = Slopes { fluid: fluid.as_ref(), temperature, pressure };
      assert_eq!(state.phase, phase, "{}", what("phase"));
      assert_eq!(state.temperature, temperature);
      assert_eq!(state.pressure, pressure);
      let tolerance = 2.0e-5;

      // Gibbs and Duhem: dg = -s dT + v dp
      assert_close(
        slopes.by_pressure(gibbs), volume(&state), tolerance, &what("v"));
      // the entropy may be near zero, so against the heat capacity
      let entropy = -slopes.by_temperature(gibbs);
      assert!((entropy - state.specific_entropy).abs()
        < tolerance * state.isobaric_heat_capacity, "{}", what("s"));

      // the heat capacity, twice
      assert_close(
        slopes.by_temperature(|state| state.specific_enthalpy),
        state.isobaric_heat_capacity, tolerance, &what("c_p from h"));
      assert_close(
        temperature * slopes.by_temperature(|state| state.specific_entropy),
        state.isobaric_heat_capacity, tolerance, &what("c_p from s"));

      // the slopes of the density
      let compressibility = slopes.by_pressure(|state| state.density)
        / state.density;
      let expansivity = -slopes.by_temperature(|state| state.density)
        / state.density;
      assert_close(
        compressibility, state.isothermal_compressibility(), tolerance,
        &what("kappa"));
      // of hot hydrogen and cold liquids alike this is not near zero
      assert_close(
        expansivity, state.volume_expansivity(), tolerance, &what("alpha"));

      // Maxwell: (ds/dv)_T = (dp/dT)_v
      assert_close(
        slopes.by_pressure(|state| state.specific_entropy)
          / slopes.by_pressure(volume),
        state.pressure_temperature_derivative, tolerance, &what("Maxwell"));

      // c_p - c_v = T v alpha^2/kappa, from differences on the right
      assert_close(
        state.isobaric_heat_capacity - state.isochoric_heat_capacity,
        temperature * volume(&state) * expansivity * expansivity
          / compressibility,
        1.0e-4, &what("c_p - c_v"));

      // u = h - p v
      let energy = state.specific_enthalpy - pressure * volume(&state);
      assert!((energy - state.specific_internal_energy).abs()
        < 1.0e-9 * temperature * state.isochoric_heat_capacity,
        "{}", what("u"));

      // w^2 = (dp/drho)_s along an isentrope
      let step = 1.0e-3 * pressure;
      let density = |pressure| fluid
        .state_at_entropy(state.specific_entropy, pressure).unwrap()
        .density();
      let squared = 2.0 * step
        / (density(pressure + step) - density(pressure - step));
      assert_close(
        squared.sqrt(), state.speed_of_sound, tolerance, &what("w"));
    }
  }
}

/// No corner of the admitted range gives a state that cannot exist.
#[test]
fn every_state_that_is_returned_is_stable()
{
  for (name, fluid, lowest, highest, highest_pressure) in [
    ("oxygen", Box::new(oxygen::<f64>().unwrap()) as Fluid,
      54.361, 1000.0, 8.0e7),
    ("methane", Box::new(methane().unwrap()), 90.6941, 1000.0, 1.0e8),
    ("parahydrogen", Box::new(parahydrogen().unwrap()),
      13.8033, 1000.0, 1.0e8),
    ("cubic oxygen", Box::new(cubic_oxygen().unwrap()),
      54.361, 1000.0, 8.0e7),
    ("cubic methane", Box::new(cubic_methane().unwrap()),
      90.6941, 1000.0, 1.0e8),
    ("cubic parahydrogen", Box::new(cubic_parahydrogen().unwrap()),
      13.8033, 1000.0, 1.0e8),
    ("RP-1", Box::new(rocket_propellant_1().unwrap()), 250.0, 490.0, 1.0e8),
  ]
  {
    let mut answered = 0;
    for i in 0..=60
    {
      let temperature =
        (lowest * f64::powf(highest / lowest, i as f64 / 60.0)).min(highest);
      for j in 0..=40
      {
        let pressure = (100.0 * f64::powf(
          highest_pressure / 100.0, j as f64 / 40.0)).min(highest_pressure);
        let state = match fluid.state(temperature, pressure)
        {
          Ok(state) => state,
          Err(PropellantError::Solid { .. }
            | PropellantError::BelowVaporPressure { .. }) => continue,
          Err(error) => panic!("{name} {temperature} {pressure}: {error:?}"),
        };
        answered += 1;
        let transport = fluid.transport_properties(&state);
        for (what, value) in [
          ("density", state.density),
          ("c_v", state.isochoric_heat_capacity),
          ("c_p - c_v",
            state.isobaric_heat_capacity - state.isochoric_heat_capacity),
          ("speed of sound", state.speed_of_sound),
          ("compressibility", state.isothermal_compressibility()),
          ("viscosity", transport.dynamic_viscosity),
          ("conductivity", transport.thermal_conductivity),
        ]
        {
          assert!(
            value > 0.0 && value.is_finite(),
            "{name} {temperature} K {pressure} Pa: {what} {value}");
        }
      }
    }
    assert!(answered > 1200, "{name}: {answered}");
  }
}

#[test]
fn a_state_returns_from_its_enthalpy_and_its_entropy()
{
  for (name, fluid, states) in fluids()
  {
    for (temperature, pressure, phase) in states
    {
      let state = fluid.state(temperature, pressure).unwrap();
      for returned in [
        fluid.state_at_enthalpy(state.specific_enthalpy, pressure),
        fluid.state_at_entropy(state.specific_entropy, pressure),
      ]
      {
        let returned = returned.unwrap().single_phase().unwrap();
        assert!(
          (returned.temperature - temperature).abs() < 1.0e-7,
          "{name} {temperature} {pressure} {}", returned.temperature);
        assert_eq!(returned.phase, phase);
      }
      let enthalpy = fluid
        .isentropic_enthalpy(state.specific_entropy, pressure).unwrap();
      assert!((enthalpy - state.specific_enthalpy).abs()
        < 1.0e-7 * state.isobaric_heat_capacity);
    }
  }
}

/// The laws of the saturation line.
fn check_saturation<R: ResidualHelmholtz<f64>>(
  name: &str, fluid: &HelmholtzFluid<f64, R>)
{
  let lowest = fluid.limits().lowest_temperature;
  let critical = fluid.residual().critical_temperature();
  for fraction in [0.0, 0.1, 0.3, 0.5, 0.8, 0.95, 0.99]
  {
    let temperature = lowest + fraction * (critical - lowest);
    let what = |law: &str| format!("{name} {temperature} K, {law}");
    let saturation = fluid.saturation_at_temperature(temperature).unwrap();
    let (liquid, vapor) = (&saturation.liquid, &saturation.vapor);
    assert_eq!((liquid.phase, vapor.phase), (LIQUID, VAPOR));
    assert_eq!(saturation.pressure, fluid.vapor_pressure(temperature).unwrap());

    // the same Gibbs energy, on the scale of RT; and the same pressure
    let constant = fluid.residual().gas_constant() / fluid.molar_mass();
    let thermal = constant * temperature;
    assert!((gibbs(liquid) - gibbs(vapor)).abs() < 1.0e-9 * thermal,
      "{}", what("g"));
    for state in [liquid, vapor]
    {
      let molar = state.density / fluid.molar_mass();
      let pressure = fluid.residual().pressure(temperature, molar);
      assert!((pressure - saturation.pressure).abs()
        < 1.0e-9 * saturation.pressure + 1.0e-12 * state.density * thermal,
        "{}", what("p"));
      assert!(state.pressure_density_derivative > 0.0);
    }

    // latent heat over temperature is the jump of the entropy
    assert_close(
      saturation.latent_heat() / temperature,
      vapor.specific_entropy - liquid.specific_entropy, 1.0e-8,
      &what("latent heat"));

    // Clausius and Clapeyron
    if fraction > 0.0
    {
      let step = 1.0e-5 * temperature;
      let slope = (fluid.vapor_pressure(temperature + step).unwrap()
        - fluid.vapor_pressure(temperature - step).unwrap()) / (2.0 * step);
      assert_close(
        slope, saturation.latent_heat()
          / (temperature * (volume(vapor) - volume(liquid))),
        1.0e-6, &what("Clausius and Clapeyron"));
    }

    // the line, read the other way round
    let returned = fluid.saturation_at_pressure(saturation.pressure).unwrap();
    assert!((returned.temperature - temperature).abs() < 1.0e-7);

    // a little to either side there is one phase, and between them a mixture
    // with the quality that made it
    if fraction > 0.0
    {
      let above = fluid.state(temperature, saturation.pressure * (1.0 + 1e-6));
      let below = fluid.state(temperature, saturation.pressure * (1.0 - 1e-6));
      assert_eq!(above.unwrap().phase, LIQUID);
      assert_eq!(below.unwrap().phase, VAPOR);
      let mixed = |quality: f64, property: fn(&FluidState<f64>) -> f64|
        (1.0 - quality) * property(liquid) + quality * property(vapor);
      for quality in [0.02, 0.6]
      {
        for mixture in [
          fluid.state_at_enthalpy(
            mixed(quality, |state| state.specific_enthalpy),
            saturation.pressure),
          fluid.state_at_entropy(
            mixed(quality, |state| state.specific_entropy),
            saturation.pressure),
        ]
        {
          let mixture = mixture.unwrap();
          assert!((mixture.vapor_quality().unwrap() - quality).abs() < 1.0e-7,
            "{}", what("quality"));
          assert_close(
            1.0 / mixture.density(), mixed(quality, volume), 1.0e-6,
            &what("volume of a mixture"));
        }
      }
    }
  }

  // up to the last temperature that is answered
  let last = critical * saturation_limit::<f64>();
  let saturation = fluid.saturation_at_temperature(last).unwrap();
  assert!(saturation.liquid.density > saturation.vapor.density, "{name}");
  assert!(saturation.latent_heat() > 0.0, "{name}");
}

#[test]
fn saturated_phases_are_in_equilibrium()
{
  check_saturation("oxygen", &oxygen().unwrap());
  check_saturation("methane", &methane().unwrap());
  check_saturation("parahydrogen", &parahydrogen().unwrap());
  check_saturation("cubic oxygen", &cubic_oxygen().unwrap());
  check_saturation("cubic methane", &cubic_methane().unwrap());
  check_saturation("cubic parahydrogen", &cubic_parahydrogen().unwrap());
}

/// Density along isobars from the coldest liquid to the hottest gas: it falls
/// everywhere, whichever phase and whichever bracket is used.
fn check_isobars<R: ResidualHelmholtz<f64>>(
  name: &str, fluid: &HelmholtzFluid<f64, R>)
{
  let limits = fluid.limits();
  let critical = fluid.residual().critical_temperature();
  let critical_pressure = fluid.residual().critical_pressure();
  for ratio in [1.0e-3, 0.2, 0.9, 0.9997, 1.0, 1.001, 1.3, 5.0, 60.0]
  {
    let pressure =
      (ratio * critical_pressure).min(limits.highest_pressure);
    let mut temperatures: Vec<f64> = (0..=200)
      .map(|step| limits.lowest_temperature
        * (limits.highest_temperature / limits.lowest_temperature)
          .powf(step as f64 / 200.0))
      .map(|temperature| temperature.min(limits.highest_temperature))
      .collect();
    temperatures.extend([critical * (1.0 - 5.0e-5), critical]);
    temperatures.sort_by(f64::total_cmp);
    let mut last: Option<FluidState<f64>> = None;
    for temperature in temperatures
    {
      if pressure > fluid.melting_pressure(temperature)
      {
        assert!(matches!(
          fluid.state(temperature, pressure),
          Err(PropellantError::Solid { .. })));
        continue;
      }
      let state = match fluid.state(temperature, pressure)
      {
        Err(PropellantError::NearCriticalPoint { .. }) =>
        {
          // only where the two phases cannot be told apart
          assert!((temperature / critical - 1.0).abs() < 1.2e-4);
          assert!((pressure / critical_pressure - 1.0).abs() < 1.0e-3);
          continue;
        }
        other => other.unwrap(),
      };
      assert!(state.pressure_density_derivative > 0.0);
      assert!(state.isochoric_heat_capacity > 0.0);
      if let Some(last) = last
      {
        assert!(state.density < last.density,
          "{name} {temperature} K {pressure} Pa");
        assert!(state.specific_enthalpy > last.specific_enthalpy);
        assert!(state.specific_entropy > last.specific_entropy);
      }
      last = Some(state);
    }
  }
}

#[test]
fn heating_at_constant_pressure_always_expands()
{
  check_isobars("oxygen", &oxygen().unwrap());
  check_isobars("methane", &methane().unwrap());
  check_isobars("parahydrogen", &parahydrogen().unwrap());
  check_isobars("cubic oxygen", &cubic_oxygen().unwrap());
  check_isobars("cubic methane", &cubic_methane().unwrap());
  check_isobars("cubic parahydrogen", &cubic_parahydrogen().unwrap());
}

#[test]
fn the_dilute_gas_is_ideal()
{
  for (name, fluid, constant) in [
    ("oxygen", Box::new(oxygen().unwrap()) as Fluid, 8.314_34 / 0.031_998_8),
    ("methane", Box::new(methane().unwrap()), 8.314_51 / 0.016_042_8),
    ("parahydrogen", Box::new(parahydrogen().unwrap()),
      8.314_472 / 0.002_015_88),
    ("cubic methane", Box::new(cubic_methane().unwrap()),
      8.314_462_618 / 0.016_042_8),
  ]
  {
    let temperature = 400.0;
    let excess = |pressure: f64|
    {
      let state = fluid.state(temperature, pressure).unwrap();
      pressure / (state.density * constant * temperature) - 1.0
    };
    assert!(excess(10.0).abs() < 1.0e-6, "{name}");
    // the departure is linear in the density: the second virial coefficient
    assert_close(excess(1.0e4) / excess(1.0e3), 10.0, 1.0e-2, name);
    let state = fluid.state(temperature, 1.0).unwrap();
    assert_close(
      state.isobaric_heat_capacity - state.isochoric_heat_capacity,
      constant, 1.0e-6, name);
    let ratio = state.isobaric_heat_capacity / state.isochoric_heat_capacity;
    assert_close(
      state.speed_of_sound, (ratio * constant * temperature).sqrt(), 1.0e-6,
      name);
  }
}

#[test]
fn the_reference_equations_have_a_flat_critical_isotherm()
{
  // The published constants are rounded, so the slopes are small and not zero.
  fn check<R: ResidualHelmholtz<f64>>(fluid: HelmholtzFluid<f64, R>, rho: f64)
  {
    let residual = fluid.residual();
    let temperature = residual.critical_temperature();
    let pressure = residual.pressure(temperature, rho);
    assert_close(pressure, residual.critical_pressure(), 1.0e-4, "p_c");
    let slope = |density|
      residual.products(temperature, density).pressure_density_slope();
    assert!(slope(rho).abs() < 1.0e-3, "{}", slope(rho));
    // on both sides it rises
    assert!(slope(0.8 * rho) > 1.0e-2 && slope(1.2 * rho) > 1.0e-2);
  }
  check(oxygen().unwrap(), 13_630.0);
  check(methane().unwrap(), 10_139.128);
  check(parahydrogen().unwrap(), 15_538.0);
}

#[test]
fn the_two_routes_to_the_density_of_the_cubic_agree()
{
  let fluid = cubic_methane::<f64>().unwrap();
  for (temperature, pressure, phase) in methane_states()
  {
    let state = fluid.state(temperature, pressure).unwrap();
    let roots = fluid.residual().compressibility_roots(temperature, pressure);
    let root = if phase == LIQUID { roots[0] } else { roots[roots.len() - 1] };
    let thermal = fluid.residual().gas_constant() * temperature;
    assert_close(
      state.density, pressure * fluid.molar_mass() / (root * thermal),
      1.0e-10, "density");
  }
}

#[test]
fn the_work_of_an_isentropic_compression_is_the_integral_of_the_volume()
{
  let rule = GaussLegendreRule::<f64>::new(12).unwrap();
  for (name, fluid, temperature, low, high) in [
    ("oxygen", Box::new(oxygen().unwrap()) as Fluid, 66.7, 6.0e5, 8.0e7),
    ("methane", Box::new(methane().unwrap()), 111.0, 6.0e5, 8.0e7),
    ("parahydrogen", Box::new(parahydrogen().unwrap()), 20.3, 3.0e5, 8.0e7),
    ("RP-1", Box::new(rocket_propellant_1().unwrap()), 290.0, 3.0e5, 6.0e7),
  ]
  {
    let inlet = fluid.state(temperature, low).unwrap();
    let work = rule.integrate(
      |pressure| 1.0 / fluid
        .state_at_entropy(inlet.specific_entropy, pressure).unwrap()
        .density(),
      low, high);
    let step = compress(fluid.as_ref(), &inlet, high, 1.0).unwrap();
    assert_close(step.isentropic_enthalpy_rise, work, 1.0e-6, name);
    assert_eq!(step.enthalpy_rise, step.isentropic_enthalpy_rise);
    let outlet = step.outlet.single_phase().unwrap();
    assert!((outlet.specific_entropy - inlet.specific_entropy).abs()
      < 1.0e-8 * outlet.isobaric_heat_capacity, "{name}");
    // less than for an incompressible liquid
    assert!(work < (high - low) / inlet.density, "{name}");
  }
}

#[test]
fn a_pump_heats_with_its_losses_and_can_freeze_methane_without_them()
{
  let fluid = methane::<f64>().unwrap();
  let inlet = fluid.state(95.0, 6.0e5).unwrap();
  let frozen = compress(&fluid, &inlet, 8.0e7, 1.0);
  assert!(matches!(
    frozen, Err(PropellantError::Solid { temperature, .. })
      if (temperature - 107.6).abs() < 0.1));
  let real = compress(&fluid, &inlet, 8.0e7, 0.75).unwrap();
  assert_close(
    real.enthalpy_rise, real.isentropic_enthalpy_rise / 0.75, 1.0e-15, "work");
  let outlet = real.outlet.single_phase().unwrap();
  // CoolProp 8.1.0, methane: h(95 K, 6 bar), the isentropic end point on the
  // metastable liquid, and T(h, 800 bar)
  assert!((outlet.temperature - 125.8).abs() < 0.1, "{}", outlet.temperature);
  assert!(outlet.specific_entropy > inlet.specific_entropy);
  assert_close(
    outlet.specific_enthalpy - inlet.specific_enthalpy, real.enthalpy_rise,
    1.0e-9, "first law");

  for efficiency in [0.0, 1.1, -0.5, f64::NAN]
  {
    assert!(compress(&fluid, &inlet, 8.0e7, efficiency).is_err());
  }
  assert!(compress(&fluid, &inlet, 5.0e5, 0.75).is_err());
  assert!(compress(&fluid, &inlet, f64::NAN, 0.75).is_err());
  assert!(compress(&fluid, &inlet, 2.0e8, 0.75).is_err());
}

#[test]
fn heating_in_steps_is_heating_at_once_and_can_boil()
{
  let fluid = methane::<f64>().unwrap();
  let start = EquilibriumState::SinglePhase(fluid.state(120.0, 1.0e6).unwrap());
  // through the boiling point at 10 bar
  let half = heat(&fluid, &start, 2.5e5, 1.0e6).unwrap();
  assert!(half.vapor_quality().unwrap() > 0.0);
  let there = heat(&fluid, &half, 6.0e5, 1.0e6).unwrap();
  let once = heat(&fluid, &start, 8.5e5, 1.0e6).unwrap();
  assert!((there.temperature() - once.temperature()).abs() < 1.0e-7);
  assert!(there.vapor_quality().is_none());
  assert_close(
    once.specific_enthalpy() - start.specific_enthalpy(), 8.5e5, 1.0e-10, "h");
  let back = heat(&fluid, &once, -8.5e5, 1.0e6).unwrap();
  assert!((back.temperature() - 120.0).abs() < 1.0e-7);
}
