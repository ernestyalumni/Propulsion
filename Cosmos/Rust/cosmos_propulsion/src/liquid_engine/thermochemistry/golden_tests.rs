//! Cross-language golden vectors (story 16). The C++ twin writes
//! `golden/thermochemistry_*.tsv` with
//! `tools/emit_thermochemistry_golden.cpp`; every row is computed again here.
//!
//! The twin was written from the derivation note. Its solver stops at another
//! point inside the same tolerance, so rows agree to that and not to the last
//! digit. An element balance closes to 4096 eps = 9e-13. That leaves some 1e-12
//! in a temperature, and in a trace, whose logarithm is some 100 potentials
//! long, up to 1e-10.
//!
//! At exact stoichiometry only the traces of dissociation x_t say how the
//! oxygen is shared, so a round-off in a balance moves every potential by
//! eps / x_t. At 310 K x_t is 3e-13 and itself round-off of the b_i: there the
//! traces are undetermined, and the main gases agree all the same.

use super::equilibrium::{equilibrium, CarbonPhase, StartingPoint};
use super::gas_state::{AssignedState, GasState};
use super::nasa_polynomial::TemperatureBasis;
use super::performance_map::{performance_point, EngineConcept};
use super::preburner::{complete_combustion, diluted_core};
use super::reactants::PropellantStream;
use super::rocket_performance::{
  rocket_performance, ExpansionChemistry, NozzleExit,
};
use super::species::{
  Species, ThermodynamicTable, ELEMENT_COUNT, SPECIES_COUNT,
  UNIVERSAL_GAS_CONSTANT,
};
use super::SolutionStatus;

const SPECIES: &str =
  include_str!("../../../../golden/thermochemistry_species.tsv");
const EQUILIBRIUM: &str =
  include_str!("../../../../golden/thermochemistry_equilibrium.tsv");
const PERFORMANCE: &str =
  include_str!("../../../../golden/thermochemistry_performance.tsv");
const PREBURNER: &str =
  include_str!("../../../../golden/thermochemistry_preburner.tsv");

const SPECIES_TOLERANCE: f64 = 1.0e-13;
/// NASA's fit of liquid water cancels terms a thousand times its value. That
/// leaves some 1e-10 in the activity of water.
const LIQUID_WATER_TOLERANCE: f64 = 1.0e-11;
const STATE_TOLERANCE: f64 = 2.0e-11;
const FRACTION_TOLERANCE: f64 = 1.0e-9;
const PERFORMANCE_TOLERANCE: f64 = 1.0e-10;
const NEAR_THROAT_TOLERANCE: f64 = 5.0e-9;

/// Mole fractions below this are nothing for any purpose.
const LEAST_FRACTION: f64 = 1.0e-30;

type Stream = PropellantStream<f64>;

fn rows(table: &str) -> impl Iterator<Item = Vec<f64>> + '_
{
  table
    .lines()
    .filter(|line| !line.starts_with('#'))
    .skip(1)
    .map(|line| line.split('\t')
      .map(|field| field.parse().expect("golden number"))
      .collect())
}

/// The largest difference so far, over the scale each number is given.
#[derive(Default)]
struct Worst(f64);

impl Worst
{
  fn check(
    &mut self,
    computed: f64,
    golden: f64,
    scale: f64,
    tolerance: f64,
    context: &str)
  {
    if golden.is_nan() || golden == 0.0
    {
      assert!(computed.is_nan() == golden.is_nan(), "{context}: {computed:e}");
      assert!(golden.is_nan() || computed == 0.0, "{context}: {computed:e}");
      return;
    }
    let difference = (computed - golden).abs() / scale;
    assert!(
      difference <= tolerance,
      "{context}: rust {computed:e}, c++ {golden:e}, relative {difference:e}"
    );
    self.0 = self.0.max(difference);
  }

  fn relative(
    &mut self,
    computed: f64,
    golden: f64,
    tolerance: f64,
    context: &str)
  {
    self.check(computed, golden, golden.abs(), tolerance, context);
  }
}

fn status_number(status: SolutionStatus) -> f64
{
  match status
  {
    SolutionStatus::Converged => 0.0,
    SolutionStatus::TemperatureBelowRange => 1.0,
    SolutionStatus::TemperatureAboveRange => 2.0,
    SolutionStatus::NotConverged => 3.0,
    SolutionStatus::InvalidInput => 4.0,
    SolutionStatus::NotChoked => 5.0,
  }
}

fn fuel(number: f64) -> Stream
{
  match number as i32
  {
    0 => Stream::liquid_methane(),
    1 => Stream::liquid_hydrogen(),
    _ => Stream::rp_1(),
  }
}

fn carbon_phase(number: f64) -> CarbonPhase
{
  if number == 0.0
  {
    CarbonPhase::GasOnly
  }
  else
  {
    CarbonPhase::GraphiteAllowed
  }
}

/// How far round-off in the element balances moves the potentials: eps over
/// the largest gas that is not CO2, H2O or N2.
fn lift(mole_fractions: &[f64]) -> f64
{
  let products = [Species::CarbonDioxide, Species::Water, Species::Nitrogen]
    .map(|species| species.index());
  let trace = mole_fractions.iter().enumerate()
    .filter(|(j, _)| !products.contains(j))
    .fold(0.0_f64, |largest, (_, &fraction)| largest.max(fraction));
  f64::EPSILON / trace
}

/// The columns of `emit_state`.
fn check_state(
  state: &GasState<f64>,
  golden: &[f64],
  numbers: &mut Worst,
  fractions: &mut Worst,
  context: &str)
{
  assert_eq!(status_number(state.status), golden[0], "{context}");
  // Heats of formation cancel in h, so it is held to p / rho as well.
  let heat = golden[3].abs()
    .max(UNIVERSAL_GAS_CONSTANT * golden[1] / golden[2]);
  numbers.check(
    state.specific_enthalpy, golden[3], heat, STATE_TOLERANCE, context);
  for (name, computed, value) in [
    ("T", state.temperature, golden[1]),
    ("M", state.molar_mass, golden[2]),
    ("s", state.specific_entropy, golden[4]),
    ("frozen cp", state.frozen_heat_capacity, golden[5]),
    ("cp", state.heat_capacity, golden[6]),
    ("alpha", state.thermal_expansion, golden[7]),
    ("kappa", state.compressibility, golden[8]),
    ("gamma", state.isentropic_exponent, golden[9]),
    ("a", state.speed_of_sound, golden[10]),
    ("rho", state.density, golden[11]),
    ("graphite", state.composition.graphite_amount, golden[12])]
  {
    numbers.relative(
      computed, value, STATE_TOLERANCE, &format!("{context}, {name}"));
  }
  let expected = &golden[15 + ELEMENT_COUNT..];
  assert_eq!(expected.len(), SPECIES_COUNT);
  if state.is_converged() && lift(expected) > 0.01 * FRACTION_TOLERANCE
  {
    for (j, &fraction) in expected.iter().enumerate()
    {
      let difference = (state.composition.mole_fractions[j] - fraction).abs();
      assert!(difference <= 1.0e-14, "{context}, x {j}: {difference:e}");
    }
    return;
  }
  // An activity is the exponential of potentials, like a mole fraction.
  fractions.relative(state.graphite_activity, golden[13], FRACTION_TOLERANCE,
    &format!("{context}, graphite activity"));
  fractions.relative(state.liquid_water_activity, golden[14],
    FRACTION_TOLERANCE, &format!("{context}, water activity"));
  let potentials = &golden[15..15 + ELEMENT_COUNT];
  for (i, &potential) in potentials.iter().enumerate()
  {
    let name = format!("{context}, pi {i}");
    numbers.check(state.element_potentials[i], potential,
      potential.abs().max(1.0), STATE_TOLERANCE, &name);
  }
  for (j, &fraction) in expected.iter().enumerate()
  {
    let computed = state.composition.mole_fractions[j];
    if fraction < LEAST_FRACTION
    {
      assert!(computed < 2.0 * LEAST_FRACTION, "{context}, x {j}");
      continue;
    }
    fractions.relative(
      computed, fraction, FRACTION_TOLERANCE, &format!("{context}, x {j}"));
  }
}

#[test]
fn species_match_the_cpp_twin()
{
  let table = ThermodynamicTable::<f64>::new();
  let (mut worst, mut water) = (Worst::default(), Worst::default());
  let mut count = 0;
  for row in rows(SPECIES)
  {
    let (temperature, j) = (row[0], row[1] as usize);
    let basis = TemperatureBasis::new(temperature);
    let context = format!("species {j} at {temperature} K");
    count += 1;
    if j == SPECIES_COUNT + 1
    {
      let potential = table.liquid_water_potential(&basis).expect("water");
      water.relative(potential, row[3], LIQUID_WATER_TOLERANCE, &context);
      continue;
    }
    let state = if j == SPECIES_COUNT { table.graphite(&basis) }
      else { table.standard_state(j, &basis) };
    for (computed, golden) in [(state.heat_capacity, row[2]),
      (state.enthalpy, row[3]), (state.entropy, row[4])]
    {
      worst.check(computed, golden, golden.abs().max(1.0), SPECIES_TOLERANCE,
        &context);
    }
  }
  assert_eq!(count, 301);
  println!("species: {:e}, liquid water {:e}", worst.0, water.0);
}

#[test]
fn equilibrium_matches_the_cpp_twin()
{
  let table = ThermodynamicTable::<f64>::new();
  let (mut numbers, mut fractions) = (Worst::default(), Worst::default());
  let mut seen = [0; 6];
  for (k, row) in rows(EQUILIBRIUM).enumerate()
  {
    let assigned = match row[0] as i32
    {
      0 => AssignedState::Temperature(row[1]),
      1 => AssignedState::SpecificEnthalpy(row[1]),
      _ => AssignedState::SpecificEntropy(row[1]),
    };
    let amounts = [row[4], row[5], row[6], row[7]];
    let state = equilibrium(&table, &amounts, assigned, row[2],
      carbon_phase(row[3]), &StartingPoint::cold());
    check_state(&state, &row[8..], &mut numbers, &mut fractions,
      &format!("equilibrium row {k}"));
    seen[row[8] as usize] += 1;
  }
  assert_eq!(seen, [122, 1, 1, 1, 1, 0]);
  println!("equilibrium: {:e}, fractions {:e}", numbers.0, fractions.0);
}

#[test]
fn performance_matches_the_cpp_twin()
{
  let table = ThermodynamicTable::<f64>::new();
  let (mut worst, mut near_throat) = (Worst::default(), Worst::default());
  let mut seen = [0; 6];
  for (k, row) in rows(PERFORMANCE).enumerate()
  {
    let concept = EngineConcept {
      oxidizer: Stream::liquid_oxygen(),
      fuel: fuel(row[0]),
      nozzle_exit: if row[3] == 0.0 { NozzleExit::AreaRatio(row[4]) }
        else { NozzleExit::Pressure(row[4]) },
      chemistry: match row[5] as i32
      {
        0 => ExpansionChemistry::Shifting,
        1 => ExpansionChemistry::FrozenFromChamber,
        _ => ExpansionChemistry::FrozenFromThroat,
      },
      carbon_phase: carbon_phase(row[6]),
    };
    let point = performance_point(&table, &concept, row[1], row[2]);
    let context = format!("performance row {k}");
    assert_eq!(status_number(point.status), row[7], "{context}");
    seen[row[7] as usize] += 1;
    for (name, computed, golden) in [
      ("T_c", point.chamber_temperature, row[8]),
      ("M_c", point.chamber_molar_mass, row[9]),
      ("c*", point.characteristic_velocity, row[10]),
      ("c_v", point.vacuum_exhaust_velocity, row[11]),
      ("area ratio", point.area_ratio, row[12]),
      ("gamma", point.effective_heat_capacity_ratio, row[14])]
    {
      worst.relative(computed, golden, PERFORMANCE_TOLERANCE,
        &format!("{context}, {name}"));
    }
    let Ok(propellants) =
      Stream::mixed(&concept.oxidizer, &concept.fuel, row[1])
    else
    {
      assert!(row[13].is_nan(), "{context}");
      continue;
    };
    let flow = rocket_performance(&table, &propellants, row[2],
      concept.nozzle_exit, concept.chemistry, concept.carbon_phase);
    let is_near = row[3] == 0.0 && row[4] > 1.0 && row[4] < 1.1;
    for (name, computed, golden) in [
      ("p_e", point.exit_pressure, row[13]),
      ("T_e", flow.exit.state.temperature, row[16]),
      ("M_e", flow.exit.mach, row[17])]
    {
      let (worst, tolerance) = if is_near
        { (&mut near_throat, NEAR_THROAT_TOLERANCE) }
        else { (&mut worst, PERFORMANCE_TOLERANCE) };
      let context = format!("{context}, {name}");
      worst.relative(computed, golden, tolerance, &context);
    }
    // The throat ends where |M^2 - 1| <= sqrt(eps), an error that costs c*
    // nothing but shows in the pressure (note, section 6.2).
    near_throat.relative(flow.throat.state.pressure, row[15],
      NEAR_THROAT_TOLERANCE, &format!("{context}, p_t"));
  }
  assert_eq!(seen, [59, 1, 0, 0, 2, 1]);
  println!("performance: {:e}, near the throat {:e}", worst.0, near_throat.0);
}

#[test]
fn preburners_match_the_cpp_twin()
{
  let table = ThermodynamicTable::<f64>::new();
  let (mut numbers, mut fractions) = (Worst::default(), Worst::default());
  let mut seen = [0; 6];
  for (k, row) in rows(PREBURNER).enumerate()
  {
    let oxygen = Stream::liquid_oxygen();
    let supply = fuel(row[1]).with_added_enthalpy(row[5]);
    let species =
      if row[1] == 1.0 { Species::Hydrogen } else { Species::Methane };
    let state = if row[0] == 0.0
    {
      let mixture = Stream::mixed(&oxygen, &supply, row[2]).expect("mixture");
      complete_combustion(&table, &mixture, species, row[4])
    }
    else
    {
      diluted_core(&table, &oxygen, &supply, species, row[2], row[3], row[4])
    };
    check_state(&state, &row[6..], &mut numbers, &mut fractions,
      &format!("preburner row {k}"));
    seen[row[6] as usize] += 1;
  }
  assert_eq!(seen, [19, 1, 0, 0, 2, 0]);
  println!("preburner: {:e}, fractions {:e}", numbers.0, fractions.0);
}
