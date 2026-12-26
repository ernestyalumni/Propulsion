//! Cross-language golden vectors (story 16). The C++ twin was written from the
//! derivation note without a look at this code. It writes
//! `golden/combustion_stability_*.tsv` with
//! `tools/emit_combustion_stability_golden.cpp`, and every row is computed again
//! here.

use super::absorber::{
  effective_opening_length, jet_resistance, resonant_jet_resistance,
  AbsorberGas, HelmholtzResonator, ModalAbsorber, QuarterWaveResonator,
};
use super::acoustic_modes::{AcousticMode, CylindricalCavity};
use super::chug::{ChugModel, PropellantLoop};
use super::complex_number::ComplexNumber;
use super::delay_characteristic::{DelayCharacteristic, DelayTerm};
use super::nozzle_admittance::ConvergentNozzle;
use super::screech::{ChamberFlow, CombustionResponse, ModalStability};
use super::CombustionStabilityError;

const TOLERANCE: f64 = 1.0e-12;

/// A row of a table, read by the names of its columns.
struct Row<'a>
{
  columns: Vec<&'a str>,
  fields: Vec<&'a str>,
}

impl Row<'_>
{
  fn number(&self, column: &str) -> f64
  {
    let index = self.columns.iter().position(|name| *name == column)
      .unwrap_or_else(|| panic!("no column {column}"));
    self.fields[index].parse().expect("golden number")
  }

  fn count(&self, column: &str) -> usize { self.number(column) as usize }

  fn mode(&self) -> AcousticMode
  {
    AcousticMode::new(
      self.count("longitudinal"),
      self.count("tangential"),
      self.count("radial"))
  }

  fn cavity(&self) -> CylindricalCavity<f64>
  {
    CylindricalCavity::new(
      self.number("radius"),
      self.number("length"),
      self.number("speed_of_sound")).unwrap()
  }

  fn nozzle(&self) -> Result<ConvergentNozzle<f64>, CombustionStabilityError>
  {
    ConvergentNozzle::new(
      self.number("heat_capacity_ratio"),
      self.number("entrance_radius"),
      self.number("throat_radius"),
      self.number("half_angle"),
      self.number("throat_curvature_radius"))
  }
}

fn rows(table: &str) -> Vec<Row<'_>>
{
  let mut lines = table.lines().filter(|line| !line.starts_with('#'));
  let header = lines.next().expect("a header");
  lines
    .map(|line| Row
    {
      columns: header.split('\t').collect(),
      fields: line.split('\t').collect(),
    })
    .collect()
}

/// The largest difference so far.
#[derive(Default)]
struct Worst(f64);

impl Worst
{
  /// Relative to the golden value. A golden zero must be met exactly.
  fn check(&mut self, row: &Row, column: &str, computed: f64, tolerance: f64)
  {
    let scale = row.number(column).abs();
    self.against(row, column, computed, scale, tolerance);
  }

  /// Relative to a scale of the caller's.
  fn against(
    &mut self,
    row: &Row,
    column: &str,
    computed: f64,
    scale: f64,
    tolerance: f64)
  {
    let golden = row.number(column);
    let difference = if computed == golden
    {
      0.0
    }
    else
    {
      ((computed - golden) / scale).abs()
    };
    assert!(
      difference <= tolerance,
      "{column}: rust {computed:e}, c++ {golden:e}, relative {difference:e}, \
       in {}",
      row.fields.join(" "),
    );
    self.0 = self.0.max(difference);
  }

  fn report(&self, table: &str, rows: &[Row], expected_rows: usize)
  {
    assert_eq!(rows.len(), expected_rows, "{table}");
    println!("{table}: {expected_rows} rows, worst difference {:e}", self.0);
  }
}

/// The values if Rust and C++ both accept the row, nothing if both refuse it.
fn accepted<V>(
  row: &Row,
  result: Result<V, CombustionStabilityError>) -> Option<V>
{
  let golden = row.number("accepted") != 0.0;
  match result
  {
    Ok(value) if golden => Some(value),
    Err(_) if !golden => None,
    Ok(_) => panic!("only the C++ refuses {}", row.fields.join(" ")),
    Err(error) => panic!("rust says {error:?} to {}", row.fields.join(" ")),
  }
}

#[test]
fn modes_match_the_cpp_golden_vectors()
{
  let table =
    include_str!("../../../../golden/combustion_stability_modes.tsv");
  let rows = rows(table);
  let mut worst = Worst::default();
  for row in &rows
  {
    let cavity = row.cavity();
    let Some(mode) = accepted(row, cavity.mode(row.mode())) else { continue };
    let mut check = |column: &str, computed: f64|
      worst.check(row, column, computed, TOLERANCE);
    check("transverse_root", mode.transverse_root());
    check("frequency", mode.frequency());
    check("axial_fraction", mode.axial_fraction());
    check("wall_weight", mode.wall_weight());
    check("radial_mean_square", mode.radial_mean_square());
    let shape = mode.pressure_shape(
      0.7 * cavity.radius(), 0.3, 0.2 * cavity.length());
    worst.against(row, "shape", shape, 1.0, TOLERANCE);
  }
  worst.report("modes", &rows, 60);
}

#[test]
fn nozzles_match_the_cpp_golden_vectors()
{
  let table =
    include_str!("../../../../golden/combustion_stability_nozzle.tsv");
  let rows = rows(table);
  let mut worst = Worst::default();
  for row in &rows
  {
    let found = row.nozzle().and_then(|nozzle|
    {
      let end = nozzle.end_condition(
        row.number("angular_frequency"), row.number("speed_of_sound"))?;
      Ok((nozzle, end))
    });
    let Some((nozzle, end)) = accepted(row, found) else { continue };
    let mut check = |column: &str, computed: f64|
      worst.check(row, column, computed, TOLERANCE);
    check("entrance_mach", nozzle.entrance_mach());
    check("length", nozzle.length());
    check("admittance_real", end.admittance.real);
    check("admittance_imaginary", end.admittance.imaginary);
    check("reflection_phase", end.reflection_phase());
    check("attenuation", end.attenuation());
  }
  worst.report("nozzle", &rows, 80);
}

#[test]
fn longitudinal_modes_match_the_cpp_golden_vectors()
{
  let table =
    include_str!("../../../../golden/combustion_stability_longitudinal.tsv");
  let rows = rows(table);
  let mut worst = Worst::default();
  for row in &rows
  {
    let half_waves = row.count("half_waves");
    let cylinder = row.number("cylinder_length");
    let speed = row.number("speed_of_sound");
    let found = row.nozzle().and_then(|nozzle|
    {
      let end = nozzle.longitudinal_end(cylinder, speed, half_waves)?;
      let mode = ModalStability::longitudinal(
        cylinder, speed, row.number("burning_length"), &nozzle, half_waves)?;
      Ok((end, mode))
    });
    let Some((end, mode)) = accepted(row, found) else { continue };
    let mut check = |column: &str, computed: f64|
      worst.check(row, column, computed, TOLERANCE);
    check("angular_frequency", end.angular_frequency);
    check("acoustic_length", end.acoustic_length);
    check("attenuation", end.attenuation);
    check("driving_rate", mode.driving_rate());
    check("damping_rate", mode.damping_rate());
  }
  worst.report("longitudinal", &rows, 60);
}

#[test]
fn absorbers_match_the_cpp_golden_vectors()
{
  let table =
    include_str!("../../../../golden/combustion_stability_absorber.tsv");
  let rows = rows(table);
  let mut worst = Worst::default();
  for row in &rows
  {
    let area = row.number("opening_area");
    let length = row.number("effective_length");
    let gas = AbsorberGas
    {
      density: row.number("density"),
      speed_of_sound: row.number("speed_of_sound"),
    };
    let resistance = row.number("resistance");
    let omega = row.number("angular_frequency");
    let resonator = accepted(row, HelmholtzResonator::new(
      area, length, row.number("volume"), gas, resistance)).unwrap();
    let slot =
      QuarterWaveResonator::new(area, length, gas, resistance).unwrap();
    let mut check = |column: &str, computed: f64|
      worst.check(row, column, computed, TOLERANCE);
    check("resonance", resonator.angular_frequency());
    check("bandwidth", resonator.bandwidth());
    check("impedance_real", resonator.impedance(omega).real);
    let tuned =
      HelmholtzResonator::tuned(area, length, omega, gas, resistance).unwrap();
    check("tuned_volume", tuned.volume());
    check("slot_resonance", slot.angular_frequency());
    check("slot_bandwidth", slot.bandwidth());
    check("slot_equivalent_volume", slot.equivalent_helmholtz().volume());
    let tuned =
      QuarterWaveResonator::tuned(area, omega, gas, resistance).unwrap();
    check("slot_tuned_depth", tuned.depth());
    check(
      "opening_length",
      effective_opening_length(length, area.sqrt(), 0.3).unwrap());
    check(
      "jet_resistance",
      jet_resistance(1.8, gas.density, 0.01 * gas.speed_of_sound).unwrap());
    check(
      "resonant_jet_resistance",
      resonant_jet_resistance(1.8, gas.density, 1.0e5).unwrap());
    // Reactances pass through zero, so they are held against the inertia of the
    // gas.
    let inertia = omega * gas.density * length;
    // The difference of inertia and stiffness, either of which may be larger.
    let balance = resonator.impedance(omega).imaginary;
    worst.against(
      row, "impedance_imaginary", balance,
      inertia.max(inertia - balance), TOLERANCE);
    // d cot(x)/dx = -(1 + cot^2 x) carries the rounding of the angle.
    let reactance = slot.impedance(omega).imaginary;
    let cotangent = reactance / (gas.density * gas.speed_of_sound);
    worst.against(
      row, "slot_impedance_imaginary", reactance,
      inertia * (1.0 + cotangent * cotangent), TOLERANCE);
  }
  worst.report("absorber", &rows, 40);
}

#[test]
fn screech_matches_the_cpp_golden_vectors()
{
  let table =
    include_str!("../../../../golden/combustion_stability_screech.tsv");
  let rows = rows(table);
  let mut worst = Worst::default();
  for row in &rows
  {
    let mode = row.cavity().mode(row.mode()).unwrap();
    let response = CombustionResponse
    {
      interaction_index: row.number("interaction_index"),
      sensitive_lag: row.number("sensitive_lag"),
    };
    let found = ModalStability::new(
      &mode,
      &ChamberFlow
      {
        mach: row.number("mach"),
        heat_capacity_ratio: row.number("heat_capacity_ratio"),
        burning_length: row.number("burning_length"),
      },
      ComplexNumber::new(
        row.number("admittance_real"), row.number("admittance_imaginary")))
      .and_then(|stability|
      {
        let count = row.count("resonators");
        if count == 0
        {
          return Ok((stability, None));
        }
        let resonator = HelmholtzResonator::new(
          row.number("opening_area"),
          row.number("effective_length"),
          row.number("volume"),
          AbsorberGas
          {
            density: row.number("absorber_density"),
            speed_of_sound: row.number("absorber_speed_of_sound"),
          },
          row.number("resistance"))?;
        let absorber = ModalAbsorber::around_the_face(
          &resonator, count, &mode, row.number("chamber_density"))?;
        Ok((stability, Some(absorber)))
      });
    let Some((stability, absorber)) = accepted(row, found) else { continue };
    let absorber = absorber.as_ref();
    let omega = stability.angular_frequency();
    let mut check = |column: &str, computed: f64|
      worst.check(row, column, computed, TOLERANCE);
    check("angular_frequency", omega);
    check("driving_rate", stability.driving_rate());
    check("damping_rate", stability.damping_rate());
    let rates = absorber.map_or(
      (0.0, 0.0, 0.0),
      |a| (a.angular_frequency(), a.bandwidth(), a.coupling()));
    check("resonance", rates.0);
    check("bandwidth", rates.1);
    check("coupling", rates.2);
    let neutral = stability.neutral_response(1.03 * omega, 1).unwrap();
    check("neutral_index", neutral.response.interaction_index);
    check("neutral_lag", neutral.response.sensitive_lag);
    // Growth rates are small differences, so they count against the frequency.
    let first = stability.first_order_change(&response).unwrap();
    let root = stability.dominant_root(&response, absorber).unwrap();
    let mut check = |column: &str, computed: f64|
      worst.against(row, column, computed, omega, TOLERANCE);
    check("first_order_real", first.real);
    check("first_order_imaginary", first.imaginary);
    check("root_real", root.real);
    check("root_imaginary", root.imaginary);
    let unstable = stability.characteristic(&response, absorber).unwrap()
      .roots_right_of(0.0).unwrap();
    assert_eq!(unstable, row.count("unstable_roots"));

    let fastest = omega + 2.0 * stability.damping_rate()
      + 2.0 * stability.driving_rate() * response.interaction_index
      + rates.1 + rates.0 + rates.2;
    let step = if response.sensitive_lag == 0.0
    {
      0.02 / fastest
    }
    else
    {
      (0.02 / fastest).min(0.7 * response.sensitive_lag)
    };
    let record =
      stability.simulate(&response, absorber, 1.0, step, 300).unwrap();
    worst.against(
      row, "pressure_after_300_steps", record.states[300][0], 1.0, TOLERANCE);
  }
  worst.report("screech", &rows, 80);
}

#[test]
fn chug_matches_the_cpp_golden_vectors()
{
  let table =
    include_str!("../../../../golden/combustion_stability_chug.tsv");
  let rows = rows(table);
  let mut worst = Worst::default();
  for row in &rows
  {
    let propellant = |name: &str| PropellantLoop::new(
      row.number(&format!("{name}_flow_gain")),
      row.number(&format!("{name}_inertia_time")),
      row.number(&format!("{name}_lag"))).unwrap();
    let residence = row.number("residence_time");
    let model = accepted(row, ChugModel::new(
      residence,
      row.number("mixture_ratio"),
      row.number("characteristic_velocity_slope"),
      propellant("oxidizer"),
      propellant("fuel"))).unwrap();
    let (oxidizer_gain, fuel_gain) =
      (model.oxidizer_gain(), model.fuel_gain());
    let mut check = |column: &str, computed: f64|
      worst.check(row, column, computed, TOLERANCE);
    check("oxidizer_gain", oxidizer_gain);
    check("fuel_gain", fuel_gain);
    let neutral = if oxidizer_gain >= 0.0 && fuel_gain >= 0.0
    {
      model.neutral_common_lag().unwrap()
    }
    else
    {
      None
    };
    assert_eq!(neutral.is_some(), row.number("has_neutral_lag") != 0.0);
    if let Some(neutral) = neutral
    {
      check("neutral_lag", neutral.combustion_lag);
      check("neutral_frequency", neutral.angular_frequency);
    }
    assert_eq!(
      model.unstable_root_count(), Ok(row.count("unstable_roots")));
    let root = model.dominant_root().unwrap();
    let scale = root.modulus();
    worst.against(row, "root_real", root.real, scale, TOLERANCE);
    worst.against(row, "root_imaginary", root.imaginary, scale, TOLERANCE);
    let end = model.simulate(1.0, 0.003 * residence, 300).unwrap().states[300];
    worst.against(
      row, "pressure_after_300_steps", end[0], 1.0, TOLERANCE);
    worst.against(
      row, "oxidizer_flow_after_300_steps", end[1], 1.0, TOLERANCE);
  }
  worst.report("chug", &rows, 80);
}

#[test]
fn roots_of_quasi_polynomials_match_the_cpp_golden_vectors()
{
  let table =
    include_str!("../../../../golden/combustion_stability_delay.tsv");
  let rows = rows(table);
  let mut worst = Worst::default();
  for row in &rows
  {
    let numbers = |columns: &[&str]| -> Vec<f64>
      { columns.iter().map(|column| row.number(column)).collect() };
    let function = DelayCharacteristic::new(
      numbers(&["p0", "p1", "p2", "p3", "p4"]),
      vec![
        DelayTerm
        {
          delay: row.number("delay_1"),
          coefficients: numbers(&["a0", "a1", "a2"]),
        },
        DelayTerm
        {
          delay: row.number("delay_2"),
          coefficients: numbers(&["b0", "b1", "b2"]),
        }]).unwrap();
    let found = function.dominant_root().and_then(|root| Ok((
      root,
      function.roots_right_of(0.0)?,
      function.roots_right_of(row.number("line"))?)));
    let Some((root, unstable, right_of_line)) = accepted(row, found)
      else { continue };
    worst.check(row, "root_radius", function.root_radius(), TOLERANCE);
    assert_eq!(unstable, row.count("roots_right_of_zero"));
    assert_eq!(right_of_line, row.count("roots_right_of_line"));
    let scale = root.modulus();
    worst.against(row, "root_real", root.real, scale, TOLERANCE);
    worst.against(row, "root_imaginary", root.imaginary, scale, TOLERANCE);
  }
  worst.report("delay", &rows, 80);
}
