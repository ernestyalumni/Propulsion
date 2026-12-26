//! Every measured number of the module, as tables that can be replaced.
//!
//! Linear between the knots and constant beyond them. The comment of each table
//! names its source and says where a number is an estimate. Note, sections 4,
//! 5, 8, 9 and 14. All were measured in air: for another gas each one is an
//! ESTIMATE.
//! C++ twin: `Aerodynamics/Coefficients.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::interpolation::fixed_table::FixedTable;

use crate::blending::{
  logarithmic_smooth_step, SUBCRITICAL_REYNOLDS_NUMBER,
  SUPERCRITICAL_REYNOLDS_NUMBER};

/// Largest number of knots of a table.
pub const TABLE_CAPACITY: usize = 32;

/// A coefficient as a function of one number.
pub type CoefficientTable<T> = FixedTable<T, TABLE_CAPACITY>;

/// Drag coefficient of a long cylinder against crossflow Mach number, below the
/// critical Reynolds number. NASA TR R-474, Fig. 1 (p. 75) to Mach 0.8 and
/// above 1.6. Between them Fig. 5 (p. 78): the peak of 2.1 that Fig. 1 has at
/// Mach 1 does not appear on bodies.
const SUBCRITICAL_CROSSFLOW_DRAG: [(f64, f64); 26] = [
  (0.0, 1.20), (0.2, 1.20), (0.3, 1.22), (0.4, 1.27), (0.5, 1.35),
  (0.6, 1.48), (0.7, 1.55), (0.8, 1.51), (0.87, 1.57), (0.9, 1.55),
  (0.95, 1.52), (1.0, 1.53), (1.1, 1.62), (1.2, 1.61), (1.25, 1.57),
  (1.4, 1.51), (1.5, 1.485), (1.6, 1.455), (1.8, 1.42), (2.0, 1.41),
  (2.4, 1.36), (2.8, 1.33), (3.2, 1.31), (3.6, 1.30), (5.0, 1.265),
  (6.0, 1.25),
];

/// The same above the critical Reynolds number: TR R-474, Fig. 3 (p. 77), for a
/// smooth cylinder at 1e7. Other measurements at low speed reach 0.76 (Fig. 2).
/// From Mach 0.6 on it is the curve above, where the boundary layer no longer
/// matters.
const SUPERCRITICAL_CROSSFLOW_DRAG: [(f64, f64); 28] = [
  (0.0, 0.53), (0.25, 0.53), (0.30, 0.54), (0.35, 0.57), (0.40, 0.61),
  (0.45, 0.76), (0.50, 1.10),
  (0.6, 1.48), (0.7, 1.55), (0.8, 1.51), (0.87, 1.57), (0.9, 1.55),
  (0.95, 1.52), (1.0, 1.53), (1.1, 1.62), (1.2, 1.61), (1.25, 1.57),
  (1.4, 1.51), (1.5, 1.485), (1.6, 1.455), (1.8, 1.42), (2.0, 1.41),
  (2.4, 1.36), (2.8, 1.33), (3.2, 1.31), (3.6, 1.30), (5.0, 1.265),
  (6.0, 1.25),
];

/// Drag of a cylinder of finite length over that of a long one at low speed,
/// against length over diameter: TR R-474, Fig. 4 (p. 77), measured at a
/// Reynolds number of 88 000. Interpolated in the logarithm of the ratio.
///
/// ESTIMATE above the critical Reynolds number, where it was not measured.
const LOW_SPEED_END_FACTOR: [(f64, f64); 7] = [
  (1.0, 0.53), (2.0, 0.57), (3.0, 0.61), (5.0, 0.62), (10.0, 0.68),
  (20.0, 0.76), (40.0, 0.82),
];

/// Share of that loss which is left at a crossflow Mach number, from TR R-474,
/// Fig. 6 (p. 78): none from Mach 0.8.
const END_EFFECT_SHARE: [(f64, f64); 6] =
  [(0.0, 1.0), (0.4, 0.90), (0.5, 0.76), (0.6, 0.58), (0.7, 0.32), (0.8, 0.0)];

/// Integral around the circle of the pressure coefficient that the crossflow
/// makes, against Mach number, eq. (17). The first value is potential flow, the
/// last Newtonian.
///
/// ESTIMATE between them: reduced for this library from the axial force of one
/// body, N3C1 in NASA TM X-3128, Fig. 27(c) (p. 86), with a scatter of 1.
const CROSSFLOW_AXIAL_PRESSURE: [(f64, f64); 8] = [
  (0.0, -2.0 * core::f64::consts::PI), (0.6, -6.2), (0.9, -4.9), (1.2, -1.0),
  (1.5, 0.7), (2.0, 2.3), (3.0, 2.76), (5.0, 2.84),
];

/// Minus the pressure coefficient on a blunt base without exhaust, against
/// axial Mach number. To 1.25: Hart, NACA RM L52E06, the body without fins.
/// Above: NASA TN D-6996, Fig. 8 (p. 11), after Love.
const BASE_SUCTION: [(f64, f64); 16] = [
  (0.0, 0.156), (0.9, 0.156), (0.93, 0.16), (1.0, 0.215), (1.05, 0.24),
  (1.1, 0.226), (1.25, 0.224), (1.5, 0.17), (2.0, 0.148), (2.5, 0.12),
  (3.0, 0.098), (4.0, 0.068), (5.0, 0.048), (6.0, 0.036), (7.0, 0.028),
  (8.0, 0.022),
];

/// Base pressure coefficient with engines firing over that without, against
/// Mach number: the external tank of the Space Shuttle, NASA CR-150889,
/// Fig. 8-2 (p. 8-8), to Mach 1.4.
///
/// ESTIMATE: the zero at Mach 2 and above. In flight the base pressure of that
/// tank and of Artemis I crosses the ambient pressure and stays above it (NTRS
/// 20240000053, slides 12 and 13), by an amount that is not published.
const ENGINE_ON_BASE_RATIO: [(f64, f64); 10] = [
  (0.6, 1.10), (0.8, 1.065), (0.9, 1.08), (0.95, 1.19), (1.0, 1.06),
  (1.1, 0.89), (1.15, 0.88), (1.25, 0.82), (1.4, 0.785), (2.0, 0.0),
];

/// Share of its load that a leading face keeps when engines in its middle fire
/// against the stream, over thrust per dynamic pressure and area of the face.
/// Jarvinen & Adams, NASA CR-124720, Figs. 32, 33 and 53 to 55, the mean from
/// Mach 0.6 to 2.
///
/// ESTIMATE for a flat base: measured on a 60 degree cone with one nozzle, with
/// a scatter of 0.3. Three nozzles near the rim keep 0.91 at 1.05, 0.35 at 1.66
/// and none at 2.9.
const RETAINED_FACE_SHARE: [(f64, f64); 5] =
  [(0.0, 1.0), (0.5, 0.40), (1.0, 0.23), (2.0, 0.08), (4.0, 0.0)];

/// Normal-force coefficient of a plate broadside over the stagnation-pressure
/// coefficient, against Mach number. At low speed `1.11 + 0.018 AR` of NASA
/// TM-82944, eq. (12), for an aspect ratio of 1 to 2; from Mach 1.6 to 4.6 a
/// fit to the rectangular wings of NASA TP-1889, Fig. 14; Newtonian at Mach 8.
///
/// ESTIMATE between Mach 0 and 1.6: no data for large angles were found.
const PLATE_LEVEL: [(f64, f64); 8] = [
  (0.0, 1.14), (1.0, 1.14), (1.6, 1.32), (2.16, 1.16), (2.86, 1.09),
  (3.5, 1.08), (4.6, 1.035), (8.0, 1.0),
];

/// Axial-force coefficient of an unswept grid fin on its frontal area, against
/// Mach number: a quarter of the increment for four fins in NTRS 20110013520,
/// Fig. 18 (p. 11), on 30 800 in^2, times 30 800 / 3030.
///
/// ESTIMATE for any other lattice than the one tested.
const GRID_FIN_AXIAL: [(f64, f64); 9] = [
  (0.5, 0.353), (0.7, 0.43), (0.9, 0.61), (1.1, 0.74), (1.3, 0.546),
  (1.6, 0.546), (1.8, 0.475), (2.0, 0.437), (2.5, 0.406),
];

/// Slope of the normal-force coefficient of a grid fin on its frontal area, per
/// rad: 0.060 at 14.7 degrees and Mach 0.9 on 30 800 in^2 in Fig. 23 (p. 14)
/// of the same paper, times 30 800 / 3030. Fig. 12 shows no change from Mach
/// 0.5 to 2.5.
///
/// ESTIMATE beyond 15 degrees and for any other lattice.
const GRID_FIN_NORMAL_SLOPE: f64 = 2.4;

/// The tables of the module. `published` fills them with the values of the
/// note; a better value replaces a field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AerodynamicCoefficients<T>
{
  /// Section drag of a long cylinder against crossflow Mach number.
  pub subcritical_crossflow_drag: CoefficientTable<T>,
  /// The same with a turbulent boundary layer.
  pub supercritical_crossflow_drag: CoefficientTable<T>,
  /// Factor for finite length at low speed, against `ln(length / diameter)`.
  pub low_speed_end_factor: CoefficientTable<T>,
  /// Share of the end effect left, against crossflow Mach number.
  pub end_effect_share: CoefficientTable<T>,
  /// `P` of eq. (17) against Mach number.
  pub crossflow_axial_pressure: CoefficientTable<T>,
  /// Minus the base pressure coefficient, against axial Mach number.
  pub base_suction: CoefficientTable<T>,
  /// Base pressure with engines over that without, against Mach number.
  pub engine_on_base_ratio: CoefficientTable<T>,
  /// Share of the load on a leading face, against thrust coefficient.
  pub retained_face_share: CoefficientTable<T>,
  /// `F` of eq. (32), against Mach number.
  pub plate_level: CoefficientTable<T>,
  /// Axial force of a grid fin on its frontal area, against Mach number.
  pub grid_fin_axial: CoefficientTable<T>,
  /// Normal-force slope of a grid fin on its frontal area, 1/rad.
  pub grid_fin_normal_slope: T,
}

impl<T: RealField> AerodynamicCoefficients<T>
{
  /// The values of the note.
  pub fn published() -> Self
  {
    let logarithmic: Vec<(f64, f64)> =
      LOW_SPEED_END_FACTOR.iter().map(|(x, y)| (x.ln(), *y)).collect();
    Self {
      subcritical_crossflow_drag: table(&SUBCRITICAL_CROSSFLOW_DRAG),
      supercritical_crossflow_drag: table(&SUPERCRITICAL_CROSSFLOW_DRAG),
      low_speed_end_factor: table(&logarithmic),
      end_effect_share: table(&END_EFFECT_SHARE),
      crossflow_axial_pressure: table(&CROSSFLOW_AXIAL_PRESSURE),
      base_suction: table(&BASE_SUCTION),
      engine_on_base_ratio: table(&ENGINE_ON_BASE_RATIO),
      retained_face_share: table(&RETAINED_FACE_SHARE),
      plate_level: table(&PLATE_LEVEL),
      grid_fin_axial: table(&GRID_FIN_AXIAL),
      grid_fin_normal_slope: T::from_f64(GRID_FIN_NORMAL_SLOPE),
    }
  }

  /// `C_dn` of a long cylinder, eq. (16), from the Mach number and the Reynolds
  /// number of the crossflow, the latter on the diameter.
  pub fn crossflow_drag(&self, crossflow_mach: T, crossflow_reynolds: T) -> T
  {
    let supercritical = logarithmic_smooth_step(
      crossflow_reynolds, T::from_f64(SUBCRITICAL_REYNOLDS_NUMBER),
      T::from_f64(SUPERCRITICAL_REYNOLDS_NUMBER));
    let laminar = self.subcritical_crossflow_drag.value(crossflow_mach);
    let turbulent = self.supercritical_crossflow_drag.value(crossflow_mach);
    laminar + supercritical * (turbulent - laminar)
  }

  /// `eta` of eq. (16) from the crossflow Mach number and the factor of the
  /// body at low speed.
  pub fn end_factor(&self, crossflow_mach: T, low_speed_factor: T) -> T
  {
    T::one() - (T::one() - low_speed_factor)
      * self.end_effect_share.value(crossflow_mach)
  }
}

fn table<T: RealField>(knots: &[(f64, f64)]) -> CoefficientTable<T>
{
  let column = |pick: fn(&(f64, f64)) -> f64| -> Vec<T>
  {
    knots.iter().map(|knot| T::from_f64(pick(knot))).collect()
  };
  CoefficientTable::new(&column(|knot| knot.0), &column(|knot| knot.1))
    .expect("the knots of a published table increase")
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn published() -> AerodynamicCoefficients<f64>
  {
    AerodynamicCoefficients::published()
  }

  #[test]
  fn the_published_tables_exist_in_either_precision()
  {
    assert!((published().grid_fin_axial.value(1.0) - 0.675).abs() < 1.0e-15);
    let single = AerodynamicCoefficients::<f32>::published();
    assert_eq!(single.base_suction.value(1.0), 0.215);
    assert_eq!(single.low_speed_end_factor.value(10.0_f32.ln()), 0.68);
  }

  /// Fig. 18 (p. 11) of NTRS 20110013520, as in the table of the note: the peak
  /// near Mach 1.1 is gone at 1.3, and the rest falls slowly.
  #[test]
  fn a_grid_fin_chokes_near_the_speed_of_sound()
  {
    let table = published();
    for (mach, expected) in [
      (0.5, 0.353), (0.9, 0.61), (1.1, 0.74), (1.2, 0.643), (1.3, 0.546),
      (1.45, 0.546), (1.8, 0.475), (2.0, 0.437), (4.0, 0.406)]
    {
      let value = table.grid_fin_axial.value(mach);
      assert!((value - expected).abs() < 1.0e-14, "Mach {mach}: {value}");
    }
  }

  #[test]
  fn the_boundary_layer_matters_only_at_low_crossflow_mach_number()
  {
    let table = published();
    for mach in [0.6, 0.75, 1.0, 1.55, 4.0, 9.0]
    {
      assert_eq!(
        table.crossflow_drag(mach, 1.0e5), table.crossflow_drag(mach, 1.0e8));
    }
    assert_eq!(table.crossflow_drag(0.1, 1.0e5), 1.20);
    assert_eq!(table.crossflow_drag(0.1, 1.0e8), 0.53);
    assert_eq!(table.crossflow_drag(0.1, 0.0), 1.20, "no density");
    let middle = (SUBCRITICAL_REYNOLDS_NUMBER * SUPERCRITICAL_REYNOLDS_NUMBER)
      .sqrt();
    assert!((table.crossflow_drag(0.1, middle) - 0.865).abs() < 1.0e-14);
  }

  /// TR R-474, Fig. 5 (p. 78): `eta C_dn` of two bodies of fineness ratio 10
  /// and 12, read to 0.02.
  #[test]
  fn the_product_follows_the_curve_for_bodies()
  {
    let table = published();
    let factor = table.low_speed_end_factor.value(11.0_f64.ln());
    for (mach, expected) in [
      (0.6, 1.20), (0.8, 1.52), (1.0, 1.52), (1.12, 1.64), (1.3, 1.55),
      (1.45, 1.50), (1.7, 1.435)]
    {
      let product = table.end_factor(mach, factor)
        * table.crossflow_drag(mach, 4.0e5);
      assert!((product - expected).abs() < 0.04, "Mach {mach}: {product}");
    }
  }

  #[test]
  fn end_effects_vanish_at_high_crossflow_speed()
  {
    let table = published();
    assert_eq!(table.end_factor(0.0, 0.62), 0.62);
    assert_eq!(table.end_factor(0.8, 0.62), 1.0);
    assert_eq!(table.end_factor(5.0, 0.62), 1.0);
  }
}
