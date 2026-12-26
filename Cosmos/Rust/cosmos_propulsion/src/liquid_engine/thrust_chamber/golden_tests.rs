//! Cross-language golden vectors (story 16). The C++ twin was written from the
//! derivation note without a look at this code. It writes
//! `golden/thrust_chamber_*.tsv` with `tools/emit_thrust_chamber_golden.cpp`,
//! and every row is computed again here.
//!
//! With one mathematical library the two agree to 8e-15. The tolerances are for
//! another library. They were measured by putting an error of up to two units
//! in the last place on every `pow`, `log` and trigonometric call of the C++,
//! eight times over, and are a few times what that moved:
//!
//! - holes, geometry, strength and walls by 2e-15, designs by 9e-14;
//! - a gas flow by 5e-12 and its sensitivity by 1e-11 where the two pressures
//!   differ by 0.1 %, because x^(2/gamma) - x^((gamma+1)/gamma) cancels;
//! - the state at the nozzle entrance by 2e-12 for A_c / A_t = 1 + 1e-7, where
//!   M goes with the square root of the difference from one;
//! - a spray angle by 3e-13 rad. For the almost full nozzle of A_g = 1e-6 one
//!   rounding of the cosine is worth 6e-11 rad.

use super::chamber_design::{
  design_thrust_chamber, InjectorRequirement, ThrustChamberRequirements,
};
use super::chamber_geometry::{
  stay_time, throat_area_for_thrust, ChamberGeometry,
};
use super::coaxial_element::{momentum_flux_ratio, CoaxialElement};
use super::finite_contraction::{
  injector_face_pressure, nozzle_entrance_state,
  rayleigh_stagnation_pressure_ratio,
};
use super::impinging_jets::{axial_impingement_angles, impinge, Jet};
use super::material_strength::{StrengthPoint, TemperatureDependentStrength};
use super::orifice::{
  stiffness_ratio, IncompressibleLiquid, InjectedFluid, OrificeGroup,
  OrificePattern,
};
use super::swirl_element::{
  geometric_characteristic, swirl_nozzle_radius, SwirlElement,
};
use super::wall_stress::{
  inner_surface_hoop_stress, mean_hoop_stress, shell_thickness, ChannelWall,
  ChannelWallLoad, WallMaterial,
};
use super::ThrustChamberError;
use crate::solid_rocket_motor::combustion_products::CombustionProducts;

/// For what is computed without a library function but the square root, and for
/// geometry.
const ALGEBRAIC_TOLERANCE: f64 = 1.0e-13;
const TOLERANCE: f64 = 1.0e-12;
const NEARLY_SONIC_TOLERANCE: f64 = 1.0e-11;
const NEARLY_EQUAL_PRESSURES_TOLERANCE: f64 = 5.0e-11;
/// rad
const SPRAY_ANGLE_TOLERANCE: f64 = 1.0e-10;

/// A row of a table, read by the names of its columns.
struct Row<'a>
{
  columns: Vec<&'a str>,
  fields: Vec<&'a str>,
}

impl Row<'_>
{
  fn text(&self, column: &str) -> &str
  {
    let index = self.columns.iter().position(|name| *name == column);
    self.fields[index.unwrap_or_else(|| panic!("no column {column}"))]
  }

  fn number(&self, column: &str) -> f64
  {
    self.text(column).parse().expect("golden number")
  }

  fn flag(&self, column: &str) -> bool { self.number(column) != 0.0 }

  /// The fluid in the columns that start with `prefix`.
  fn fluid(&self, prefix: &str) -> InjectedFluid<f64>
  {
    let number = |column: &str| self.number(&format!("{prefix}{column}"));
    let first = number("density_or_temperature");
    if number("is_gas") == 0.0
    {
      return InjectedFluid::Liquid(IncompressibleLiquid::new(first).unwrap());
    }
    InjectedFluid::Gas(
      CombustionProducts::with_si_gas_constant(
        first, number("molar_mass"), number("heat_capacity_ratio")).unwrap())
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

/// The largest difference so far, relative to the golden value. A golden zero
/// must be met exactly.
#[derive(Default)]
struct Worst(f64);

impl Worst
{
  fn check(&mut self, row: &Row, column: &str, computed: f64, tolerance: f64)
  {
    let golden = row.number(column);
    let difference = if computed == golden
    {
      0.0
    }
    else
    {
      ((computed - golden) / golden).abs()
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
    println!(
      "{table}: {expected_rows} rows, worst relative difference {:e}", self.0);
  }
}

#[test]
fn orifices_agree_with_the_cpp_twin()
{
  let rows =
    rows(include_str!("../../../../golden/thrust_chamber_orifice.tsv"));
  let mut worst = Worst::default();
  for row in &rows
  {
    let fluid = row.fluid("");
    let coefficient = row.number("discharge_coefficient");
    let manifold = row.number("manifold_pressure");
    let face = row.number("face_pressure");
    let tolerance = if face > 0.99 * manifold
    {
      NEARLY_EQUAL_PRESSURES_TOLERANCE
    }
    else
    {
      TOLERANCE
    };
    let flux = fluid.mass_flux(coefficient, manifold, face);
    worst.check(row, "mass_flux", flux, tolerance);
    worst.check(
      row,
      "manifold_pressure_of_that_flux",
      fluid.manifold_pressure(coefficient, flux, face),
      TOLERANCE,
    );
    // It passes through zero where the hole chokes, so the error is measured
    // against one plus its size.
    let sensitivity =
      fluid.flow_sensitivity(stiffness_ratio(manifold - face, face));
    let golden = row.number("flow_sensitivity");
    let difference = (sensitivity - golden).abs() / (1.0 + golden.abs());
    assert!(difference <= tolerance, "{sensitivity:e} against {golden:e}");

    let velocity = fluid.jet_velocity(coefficient, manifold, face);
    if row.text("jet_velocity") == "choked"
    {
      assert_eq!(velocity, Err(ThrustChamberError::ChokedOrifice));
    }
    else
    {
      worst.check(row, "jet_velocity", velocity.unwrap(), tolerance);
    }
  }
  worst.report("orifice", &rows, 128);
}

#[test]
fn hole_patterns_agree_with_the_cpp_twin()
{
  let rows = rows(include_str!("../../../../golden/thrust_chamber_holes.tsv"));
  let mut worst = Worst::default();
  let mut refused = 0;
  for row in &rows
  {
    let pattern = OrificePattern::new(
      row.number("discharge_coefficient"),
      row.number("target_diameter"),
      row.number("orifices_per_element") as usize,
    )
    .unwrap();
    let holes = OrificeGroup::for_area(row.number("area"), &pattern);
    if row.number("count") == 0.0
    {
      assert_eq!(holes, Err(ThrustChamberError::OrificeCountOutOfRange));
      refused += 1;
      continue;
    }
    let holes = holes.unwrap();
    worst.check(row, "count", holes.count() as f64, 0.0);
    worst.check(row, "diameter", holes.diameter(), ALGEBRAIC_TOLERANCE);
    worst.check(row, "total_area", holes.total_area(), ALGEBRAIC_TOLERANCE);
  }
  assert_eq!(refused, 16);
  worst.report("holes", &rows, 60);
}

#[test]
fn elements_agree_with_the_cpp_twin()
{
  let rows =
    rows(include_str!("../../../../golden/thrust_chamber_elements.tsv"));
  let mut worst = Worst::default();
  for row in &rows
  {
    let number = |column: &str| row.number(column);
    let oxidizer = Jet::new(
      number("oxidizer_flow"),
      number("oxidizer_velocity"),
      number("oxidizer_inclination"),
    )
    .unwrap();
    let fuel = Jet::new(
      number("fuel_flow"), number("fuel_velocity"), number("fuel_inclination"))
      .unwrap();
    let spray = impinge(&oxidizer, &fuel);
    let (oxidizer_axial, fuel_axial) = axial_impingement_angles(
      oxidizer.momentum(),
      fuel.momentum(),
      oxidizer.inclination() + fuel.inclination(),
    )
    .unwrap();
    let element = CoaxialElement::from_areas(
      number("post_area"), number("post_wall"), number("annulus_area"))
      .unwrap();
    let flux_ratio = momentum_flux_ratio(
      fuel.mass_flow() / (fuel.velocity() * element.annulus_area()),
      fuel.velocity(),
      oxidizer.mass_flow() / (oxidizer.velocity() * element.post_area()),
      oxidizer.velocity(),
    );
    for (column, computed) in
    [
      ("axial_momentum", spray.axial_momentum),
      ("transverse_momentum", spray.transverse_momentum),
      ("deflection", spray.deflection),
      ("mean_velocity", spray.mean_velocity),
      ("kinetic_power_lost", spray.kinetic_power_lost),
      ("axial_oxidizer_inclination", oxidizer_axial),
      ("axial_fuel_inclination", fuel_axial),
      ("post_inner_radius", element.post_inner_radius()),
      ("post_outer_radius", element.post_outer_radius()),
      ("annulus_gap", element.annulus_gap()),
      ("post_area_of_the_element", element.post_area()),
      ("annulus_area_of_the_element", element.annulus_area()),
      ("momentum_flux_ratio", flux_ratio),
    ]
    {
      worst.check(row, column, computed, TOLERANCE);
    }
  }
  worst.report("elements", &rows, 40);
}

#[test]
fn swirl_elements_agree_with_the_cpp_twin()
{
  let rows = rows(include_str!("../../../../golden/thrust_chamber_swirl.tsv"));
  let mut worst = Worst::default();
  let mut worst_angle: f64 = 0.0;
  for row in &rows
  {
    let number = |column: &str| row.number(column);
    let element = SwirlElement::new(
      number("nozzle_radius"), number("swirl_arm"), number("inlet_area"))
      .unwrap();
    let liquid = IncompressibleLiquid::new(number("density")).unwrap();
    let drop = number("pressure_drop");
    let film = element.flow(&liquid, drop);
    let characteristic = element.geometric_characteristic();
    let radius =
      swirl_nozzle_radius(film.mass_flow, &liquid, drop, characteristic)
        .unwrap();
    for (column, computed) in
    [
      ("geometric_characteristic", characteristic),
      ("mass_flow", film.mass_flow),
      ("filling_coefficient", film.filling_coefficient),
      ("discharge_coefficient", film.discharge_coefficient),
      ("gas_core_radius", film.gas_core_radius),
      ("film_thickness", film.film_thickness),
      ("axial_velocity", film.axial_velocity),
      ("core_swirl_velocity", film.core_swirl_velocity),
      (
        "characteristic_of_that_filling",
        geometric_characteristic(film.filling_coefficient),
      ),
      ("nozzle_radius_for_that_flow", radius),
    ]
    {
      worst.check(row, column, computed, TOLERANCE);
    }
    let difference = (film.spray_half_angle - number("spray_half_angle")).abs();
    assert!(difference <= SPRAY_ANGLE_TOLERANCE, "{difference:e} rad");
    worst_angle = worst_angle.max(difference);
  }
  worst.report("swirl", &rows, 30);
  println!("swirl: worst difference of the spray angle {worst_angle:e} rad");
}

#[test]
fn finite_contractions_agree_with_the_cpp_twin()
{
  let rows = rows(
    include_str!("../../../../golden/thrust_chamber_finite_contraction.tsv"));
  let mut worst = Worst::default();
  for row in &rows
  {
    let number = |column: &str| row.number(column);
    let gamma = number("heat_capacity_ratio");
    let contraction = number("contraction_ratio");
    let state_tolerance = if contraction - 1.0 < 1.0e-6
    {
      NEARLY_SONIC_TOLERANCE
    }
    else
    {
      TOLERANCE
    };
    let entrance = nozzle_entrance_state(
      number("chamber_pressure"),
      number("characteristic_velocity"),
      gamma,
      contraction,
    );
    let face = injector_face_pressure(
      entrance.impulse,
      number("gas_momentum_flux"),
      number("liquid_momentum_coefficient"),
    )
    .unwrap();
    let loss = rayleigh_stagnation_pressure_ratio(entrance.mach, gamma);
    for (column, computed, tolerance) in
    [
      ("mach", entrance.mach, state_tolerance),
      ("pressure", entrance.pressure, state_tolerance),
      ("velocity", entrance.velocity, state_tolerance),
      ("impulse", entrance.impulse, TOLERANCE),
      ("stagnation_pressure_ratio", loss, TOLERANCE),
      ("injector_face_pressure", face, TOLERANCE),
    ]
    {
      worst.check(row, column, computed, tolerance);
    }
  }
  worst.report("finite_contraction", &rows, 70);
}

#[test]
fn chambers_agree_with_the_cpp_twin()
{
  let rows =
    rows(include_str!("../../../../golden/thrust_chamber_geometry.tsv"));
  let mut worst = Worst::default();
  for row in &rows
  {
    let number = |column: &str| row.number(column);
    let throat_area = throat_area_for_thrust(
      number("thrust"),
      number("thrust_coefficient"),
      number("chamber_pressure"),
    )
    .unwrap();
    let characteristic_length = number("characteristic_length");
    let chamber = ChamberGeometry::from_characteristic_length(
      throat_area,
      number("contraction_ratio"),
      number("convergent_half_angle"),
      characteristic_length,
    )
    .unwrap();
    let in_the_cone =
      chamber.cylinder_length() + 0.3 * chamber.convergent_length();
    let time = stay_time(
      characteristic_length,
      number("characteristic_velocity"),
      number("heat_capacity_ratio"),
    );
    for (column, computed) in
    [
      ("throat_area", chamber.throat_area()),
      ("throat_radius", chamber.throat_radius()),
      ("chamber_radius", chamber.chamber_radius()),
      ("chamber_area", chamber.chamber_area()),
      ("cylinder_length", chamber.cylinder_length()),
      ("convergent_length", chamber.convergent_length()),
      ("cylinder_volume", chamber.cylinder_volume()),
      ("convergent_volume", chamber.convergent_volume()),
      ("volume", chamber.volume()),
      ("length", chamber.length()),
      ("wall_area", chamber.wall_area()),
      ("radius_in_the_cone", chamber.radius_at(in_the_cone)),
      ("stay_time", time),
    ]
    {
      worst.check(row, column, computed, ALGEBRAIC_TOLERANCE);
    }
  }
  worst.report("geometry", &rows, 40);
}

/// The points of the strength table that the C++ used.
fn golden_strength() -> TemperatureDependentStrength<f64>
{
  let table = include_str!("../../../../golden/thrust_chamber_strength.tsv");
  let points = rows(table)
    .iter()
    .filter(|row| row.flag("is_point"))
    .map(|row| StrengthPoint
    {
      temperature: row.number("temperature"),
      strength: row.number("strength"),
    })
    .collect();
  TemperatureDependentStrength::new(points).unwrap()
}

#[test]
fn strengths_agree_with_the_cpp_twin()
{
  let rows =
    rows(include_str!("../../../../golden/thrust_chamber_strength.tsv"));
  let strength = golden_strength();
  assert_eq!(strength.points().len(), 5);
  let mut worst = Worst::default();
  for row in &rows
  {
    let computed = strength.at(row.number("temperature")).unwrap();
    worst.check(row, "strength", computed, ALGEBRAIC_TOLERANCE);
  }
  worst.report("strength", &rows, 16);
}

#[test]
fn walls_agree_with_the_cpp_twin()
{
  let rows = rows(include_str!("../../../../golden/thrust_chamber_wall.tsv"));
  let strength = golden_strength();
  let mut worst = Worst::default();
  for row in &rows
  {
    let number = |column: &str| row.number(column);
    let material = WallMaterial::new(
      number("elastic_modulus"),
      number("thermal_expansion_coefficient"),
      number("poisson_ratio"),
      number("thermal_conductivity"),
    )
    .unwrap();
    let thickness = number("thickness");
    let wall = ChannelWall::new(
      number("channel_width"), thickness, number("rib_restraint")).unwrap();
    let drop = material.temperature_drop(number("heat_flux"), thickness);
    let coolant_side = number("coolant_side_temperature");
    let gas_pressure = number("gas_pressure");
    let load = ChannelWallLoad::new(
      number("coolant_pressure"),
      gas_pressure,
      coolant_side + drop,
      coolant_side,
    )
    .unwrap();
    let radius = number("inner_radius");
    let at = wall.stress(&material, &load);
    for (column, computed) in
    [
      ("temperature_drop", drop),
      ("thermal_bending_stress", material.thermal_bending_stress(drop)),
      (
        "restrained_membrane_stress",
        material.restrained_membrane_stress(drop / 2.0),
      ),
      ("mean_hoop_stress", mean_hoop_stress(gas_pressure, radius, thickness)),
      (
        "inner_surface_hoop_stress",
        inner_surface_hoop_stress(gas_pressure, radius, thickness),
      ),
      ("shell_thickness", shell_thickness(gas_pressure, radius, 2.0e8)),
      ("rib_root_gas_side_hoop", at.rib_root_gas_side.hoop),
      ("rib_root_gas_side_axial", at.rib_root_gas_side.axial),
      ("rib_root_coolant_side_normal", at.rib_root_coolant_side.normal),
      ("rib_root_middle_shear", at.rib_root_middle.shear),
      ("mid_channel_gas_side_hoop", at.mid_channel_gas_side.hoop),
      ("mid_channel_gas_side_axial", at.mid_channel_gas_side.axial),
      ("rib_root_gas_side", at.rib_root_gas_side.effective()),
      ("rib_root_coolant_side", at.rib_root_coolant_side.effective()),
      ("rib_root_middle", at.rib_root_middle.effective()),
      ("mid_channel_gas_side", at.mid_channel_gas_side.effective()),
      ("mid_channel_coolant_side", at.mid_channel_coolant_side.effective()),
      (
        "minimum_margin",
        wall.minimum_margin(&material, &load, &strength).unwrap(),
      ),
    ]
    {
      worst.check(row, column, computed, ALGEBRAIC_TOLERANCE);
    }
  }
  worst.report("wall", &rows, 60);
}

fn injector_of_row(row: &Row, side: &str) -> InjectorRequirement<f64>
{
  let number = |column: &str| row.number(&format!("{side}{column}"));
  InjectorRequirement
  {
    fluid: row.fluid(side),
    stiffness_ratio: number("stiffness_ratio"),
    pattern: OrificePattern::new(
      number("discharge_coefficient"),
      number("target_diameter"),
      number("orifices_per_element") as usize,
    )
    .unwrap(),
    jet_inclination: number("jet_inclination"),
  }
}

/// Also the requirements that the C++ refuses.
#[test]
fn designs_agree_with_the_cpp_twin()
{
  let rows = rows(include_str!("../../../../golden/thrust_chamber_design.tsv"));
  let mut worst = Worst::default();
  let mut refused = 0;
  for row in &rows
  {
    let number = |column: &str| row.number(column);
    let result = design_thrust_chamber(&ThrustChamberRequirements
    {
      thrust: number("thrust"),
      chamber_pressure: number("chamber_pressure"),
      thrust_coefficient: number("thrust_coefficient"),
      characteristic_velocity: number("characteristic_velocity"),
      heat_capacity_ratio: number("heat_capacity_ratio"),
      mixture_ratio: number("mixture_ratio"),
      characteristic_length: number("characteristic_length"),
      contraction_ratio: number("contraction_ratio"),
      convergent_half_angle: number("convergent_half_angle"),
      allowable_hoop_stress: number("allowable_hoop_stress"),
      oxidizer: injector_of_row(row, "oxidizer_"),
      fuel: injector_of_row(row, "fuel_"),
    });
    if !row.flag("accepted")
    {
      assert!(result.is_err(), "{}", row.fields.join(" "));
      refused += 1;
      continue;
    }
    let design = result.unwrap_or_else(
      |error| panic!("{error:?} for {}", row.fields.join(" ")));
    let entrance = design.nozzle_entrance;
    for (column, computed) in
    [
      ("mass_flow", design.mass_flow),
      ("throat_radius", design.geometry.throat_radius()),
      ("chamber_radius", design.geometry.chamber_radius()),
      ("cylinder_length", design.geometry.cylinder_length()),
      ("mach", entrance.mach),
      ("pressure", entrance.pressure),
      ("velocity", entrance.velocity),
      ("impulse", entrance.impulse),
      ("injector_face_pressure", design.injector_face_pressure),
      ("stay_time", design.stay_time),
      ("shell_thickness", design.shell_thickness),
    ]
    {
      worst.check(row, column, computed, TOLERANCE);
    }
    for (name, side) in [("oxidizer", design.oxidizer), ("fuel", design.fuel)]
    {
      for (column, computed, tolerance) in
      [
        ("mass_flow", side.mass_flow, TOLERANCE),
        ("manifold_pressure", side.manifold_pressure, TOLERANCE),
        ("pressure_drop", side.pressure_drop, TOLERANCE),
        ("jet_velocity", side.jet_velocity, TOLERANCE),
        ("count", side.orifices.count() as f64, 0.0),
        ("diameter", side.orifices.diameter(), TOLERANCE),
      ]
      {
        worst.check(row, &format!("{name}_{column}"), computed, tolerance);
      }
    }
  }
  assert_eq!(refused, 47);
  worst.report("design", &rows, 123);
}
