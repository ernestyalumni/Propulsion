//! Acoustic modes of a cylindrical chamber (note, §2).
//!
//! The wave equation with rigid walls has the solutions
//! J_m(alpha r/R) cos(m phi) cos(q pi x/L) with J_m'(alpha) = 0. Frequency as
//! speed of sound over wavelength: Sutton 9e Eq. 9-1 (p. 354). Mode names
//! (L, T, R): Sutton Table 9-3 (p. 355).
//! C++ twin: `CombustionStability/AcousticModes.h`.

use cosmos_numerical::field::RealField;

use super::bessel::{bessel_j, stationary_point, MAXIMUM_ORDER};
use super::{positive, CombustionStabilityError};
use crate::liquid_engine::thrust_chamber::chamber_geometry::ChamberGeometry;

/// Half-waves along the axis, nodal diameters and nodal circles: Sutton's
/// (L, T, R). (0, 1, 0) is the first tangential mode, 1T.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcousticMode
{
  /// q, half-waves between the injector face and the nozzle.
  pub longitudinal: usize,
  /// m, nodal diameters.
  pub tangential: usize,
  /// n, nodal circles.
  pub radial: usize,
}

impl AcousticMode
{
  pub const FIRST_LONGITUDINAL: Self = Self::new(1, 0, 0);
  pub const FIRST_TANGENTIAL: Self = Self::new(0, 1, 0);
  pub const SECOND_TANGENTIAL: Self = Self::new(0, 2, 0);
  pub const FIRST_RADIAL: Self = Self::new(0, 0, 1);

  pub const fn new(
    longitudinal: usize,
    tangential: usize,
    radial: usize) -> Self
  {
    Self { longitudinal, tangential, radial }
  }

  /// Whether the pressure varies over the cross-section.
  pub fn is_transverse(&self) -> bool
  {
    self.tangential > 0 || self.radial > 0
  }
}

/// A cylinder of uniform gas at rest between rigid ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CylindricalCavity<T: RealField>
{
  radius: T,
  length: T,
  speed_of_sound: T,
}

impl<T: RealField> CylindricalCavity<T>
{
  /// Radius and acoustic length in m, speed of sound in m/s. For longitudinal
  /// modes the acoustic length exceeds the cylinder (note, §3.4).
  pub fn new(
    radius: T,
    length: T,
    speed_of_sound: T) -> Result<Self, CombustionStabilityError>
  {
    positive(radius, CombustionStabilityError::NonPositiveLength)?;
    positive(length, CombustionStabilityError::NonPositiveLength)?;
    positive(
      speed_of_sound, CombustionStabilityError::NonPositiveSpeedOfSound)?;
    Ok(Self { radius, length, speed_of_sound })
  }

  /// The cylinder with the radius and the volume of a chamber, throat side
  /// included: length L* / contraction ratio, which is the acoustic length of a
  /// longitudinal mode at low frequency (note, §3.4).
  pub fn of_equal_volume(
    geometry: &ChamberGeometry<T>,
    speed_of_sound: T) -> Result<Self, CombustionStabilityError>
  {
    Self::new(
      geometry.chamber_radius(),
      geometry.volume() / geometry.chamber_area(),
      speed_of_sound,
    )
  }

  /// m.
  pub fn radius(&self) -> T { self.radius }
  /// m.
  pub fn length(&self) -> T { self.length }
  /// m/s.
  pub fn speed_of_sound(&self) -> T { self.speed_of_sound }

  /// m^2.
  pub fn cross_section(&self) -> T { T::pi() * self.radius * self.radius }

  /// m^3.
  pub fn volume(&self) -> T { self.cross_section() * self.length }

  /// Frequency, shape and averages of one mode. (0, 0, 0) is allowed; its
  /// frequency is zero.
  pub fn mode(
    &self,
    mode: AcousticMode) -> Result<CavityMode<T>, CombustionStabilityError>
  {
    if mode.longitudinal > MAXIMUM_ORDER
    {
      return Err(CombustionStabilityError::ModeOrderTooHigh);
    }
    let transverse_root = stationary_point(mode.tangential, mode.radial)?;
    Ok(CavityMode { cavity: *self, mode, transverse_root })
  }

  /// All modes with a frequency, in Hz, from above zero up to and including
  /// `highest`, lowest first.
  pub fn modes_up_to(
    &self,
    highest: T) -> Result<Vec<CavityMode<T>>, CombustionStabilityError>
  {
    let mut modes: Vec<CavityMode<T>> = Vec::new();
    for tangential in 0..=MAXIMUM_ORDER + 1
    {
      let mut found_radial = false;
      for radial in 0..=MAXIMUM_ORDER + 1
      {
        // The roots grow with m and with n, so the first one above the limit
        // ends the search in its direction.
        let transverse = self.mode(AcousticMode::new(0, tangential, radial))?;
        if transverse.frequency() > highest
        {
          break;
        }
        found_radial = true;
        for longitudinal in 0..
        {
          let mode = CavityMode
          {
            mode: AcousticMode::new(longitudinal, tangential, radial),
            ..transverse
          };
          if mode.frequency() > highest
          {
            break;
          }
          if longitudinal > MAXIMUM_ORDER
          {
            return Err(CombustionStabilityError::ModeOrderTooHigh);
          }
          if mode.frequency() > T::zero()
          {
            modes.push(mode);
          }
        }
      }
      if !found_radial
      {
        break;
      }
    }
    modes.sort_by(
      |a, b| a.frequency().partial_cmp(&b.frequency())
        .unwrap_or(core::cmp::Ordering::Equal));
    Ok(modes)
  }
}

/// One standing wave of a cavity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CavityMode<T: RealField>
{
  cavity: CylindricalCavity<T>,
  mode: AcousticMode,
  transverse_root: T,
}

impl<T: RealField> CavityMode<T>
{
  pub fn cavity(&self) -> &CylindricalCavity<T> { &self.cavity }
  pub fn mode(&self) -> AcousticMode { self.mode }

  /// alpha, the root of J_m'.
  pub fn transverse_root(&self) -> T { self.transverse_root }

  /// k_x = q pi / L, 1/m.
  pub fn axial_wavenumber(&self) -> T
  {
    T::from_f64(self.mode.longitudinal as f64) * T::pi() / self.cavity.length
  }

  /// k_r = alpha / R, 1/m.
  pub fn transverse_wavenumber(&self) -> T
  {
    self.transverse_root / self.cavity.radius
  }

  /// omega = a sqrt(k_x^2 + k_r^2), rad/s.
  pub fn angular_frequency(&self) -> T
  {
    let axial = self.axial_wavenumber();
    let transverse = self.transverse_wavenumber();
    self.cavity.speed_of_sound
      * (axial * axial + transverse * transverse).square_root()
  }

  /// omega / 2 pi, Hz.
  pub fn frequency(&self) -> T
  {
    self.angular_frequency() / (T::from_f64(2.0) * T::pi())
  }

  /// sigma = k_x^2 / (k_x^2 + k_r^2): one for a longitudinal mode, zero for a
  /// transverse one and for the uniform one.
  pub fn axial_fraction(&self) -> T
  {
    let axial = self.axial_wavenumber() * self.axial_wavenumber();
    let transverse =
      self.transverse_wavenumber() * self.transverse_wavenumber();
    if axial > T::zero() { axial / (axial + transverse) } else { T::zero() }
  }

  /// epsilon, the mean of cos^2(k_x x) over the length: 1/2, or 1 without a
  /// longitudinal wave.
  pub fn axial_mean_square(&self) -> T
  {
    if self.mode.longitudinal == 0 { T::one() } else { T::from_f64(0.5) }
  }

  /// The mean of J_m^2(alpha r/R) over the cross-section,
  /// J_m^2(alpha) (1 - m^2/alpha^2) (note, §2.4).
  pub fn radial_mean_square(&self) -> T
  {
    let at_wall = bessel_j(self.mode.tangential, self.transverse_root);
    at_wall * at_wall / self.wall_weight()
  }

  /// w = 1 / (1 - m^2/alpha^2): the mean square of the pressure along the side
  /// wall over its mean square over the cross-section.
  pub fn wall_weight(&self) -> T
  {
    if self.mode.tangential == 0
    {
      return T::one();
    }
    let ratio =
      T::from_f64(self.mode.tangential as f64) / self.transverse_root;
    T::one() / (T::one() - ratio * ratio)
  }

  /// The pressure of the standing wave at its peak in time, as a multiple of
  /// its amplitude: radius and distance from the injector face in m, azimuth in
  /// rad.
  pub fn pressure_shape(
    &self,
    radius: T,
    azimuth: T,
    distance_from_face: T) -> T
  {
    bessel_j(self.mode.tangential, self.transverse_wavenumber() * radius)
      * (T::from_f64(self.mode.tangential as f64) * azimuth).cosine()
      * (self.axial_wavenumber() * distance_from_face).cosine()
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use core::f64::consts::PI;
  use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;
  use cosmos_numerical::linear_algebra::symmetric_eigen::{
    generalized_symmetric_eigen_decomposition};
  use cosmos_numerical::quadrature::gauss_legendre::integrate;

  fn cavity() -> CylindricalCavity<f64>
  {
    CylindricalCavity::new(0.135, 0.5, 1181.9).unwrap()
  }

  #[test]
  fn an_organ_pipe_and_a_round_drum_have_their_closed_forms()
  {
    let cavity = cavity();
    let first = cavity.mode(AcousticMode::FIRST_LONGITUDINAL).unwrap();
    assert!((first.frequency() / (1181.9 / (2.0 * 0.5)) - 1.0).abs() < 1e-15);
    let third = cavity.mode(AcousticMode::new(3, 0, 0)).unwrap();
    assert!((third.frequency() / first.frequency() - 3.0).abs() < 1.0e-14);
    // 1.8412 a / (pi D), the usual form for the first tangential mode.
    let tangential = cavity.mode(AcousticMode::FIRST_TANGENTIAL).unwrap();
    let expected = 1.84118378134066 * 1181.9 / (PI * 0.27);
    assert!((tangential.frequency() / expected - 1.0).abs() < 1.0e-14);
    let uniform = cavity.mode(AcousticMode::new(0, 0, 0)).unwrap();
    assert_eq!(uniform.frequency(), 0.0);
  }

  #[test]
  fn frequencies_of_mixed_modes_add_in_squares()
  {
    let cavity = cavity();
    for (q, m, n) in [(1, 1, 0), (2, 0, 1), (3, 2, 2)]
    {
      let mixed = cavity.mode(AcousticMode::new(q, m, n)).unwrap();
      let along = cavity.mode(AcousticMode::new(q, 0, 0)).unwrap();
      let across = cavity.mode(AcousticMode::new(0, m, n)).unwrap();
      let expected = along.frequency().hypot(across.frequency());
      assert!((mixed.frequency() / expected - 1.0).abs() < 1.0e-14);
      let fraction = (along.frequency() / mixed.frequency()).powi(2);
      assert!((mixed.axial_fraction() - fraction).abs() < 1.0e-14);
    }
  }

  #[test]
  fn the_shape_solves_the_wave_equation_and_meets_the_walls()
  {
    let cavity = cavity();
    let mode = cavity.mode(AcousticMode::new(2, 3, 1)).unwrap();
    let k = mode.angular_frequency() / cavity.speed_of_sound();
    let (r, phi, x) = (0.08, 0.37, 0.19);
    let h = 1.0e-4;
    let p = |r: f64, phi: f64, x: f64| mode.pressure_shape(r, phi, x);
    let here = p(r, phi, x);
    let radial = (p(r + h, phi, x) - 2.0 * here + p(r - h, phi, x)) / (h * h)
      + (p(r + h, phi, x) - p(r - h, phi, x)) / (2.0 * h * r);
    let around = (p(r, phi + h, x) - 2.0 * here + p(r, phi - h, x))
      / (h * h * r * r);
    let along = (p(r, phi, x + h) - 2.0 * here + p(r, phi, x - h)) / (h * h);
    let residual = radial + around + along + k * k * here;
    assert!((residual / (k * k * here)).abs() < 1.0e-5, "{residual}");
    let slope_at_wall =
      (p(0.135 + h, phi, x) - p(0.135 - h, phi, x)) / (2.0 * h);
    assert!((slope_at_wall / (k * here)).abs() < 1.0e-4);
    for end in [0.0, 0.5]
    {
      let slope = (p(r, phi, end + h) - p(r, phi, end - h)) / (2.0 * h);
      assert!(slope.abs() < 1.0e-9);
    }
  }

  /// The lowest eigenvalues k^2 of the radial part of the wave equation on
  /// `cells` finite volumes of the unit disc.
  fn finite_volume_roots(order: usize, cells: usize) -> Vec<f64>
  {
    let h = 1.0 / cells as f64;
    let mut stiffness = DenseMatrix::zeros(cells, cells);
    let mut mass = DenseMatrix::zeros(cells, cells);
    for i in 0..cells
    {
      let centre = (i as f64 + 0.5) * h;
      mass.set(i, i, centre * h);
      stiffness.add_to(i, i, (order * order) as f64 * h / centre);
      if i + 1 < cells
      {
        let conductance = (i as f64 + 1.0) * h / h;
        stiffness.add_to(i, i, conductance);
        stiffness.add_to(i + 1, i + 1, conductance);
        stiffness.add_to(i, i + 1, -conductance);
        stiffness.add_to(i + 1, i, -conductance);
      }
    }
    generalized_symmetric_eigen_decomposition(&stiffness, &mass)
      .unwrap()
      .values
      .iter()
      .take(3)
      .map(|value| value.max(0.0).sqrt())
      .collect()
  }

  #[test]
  fn a_finite_volume_solution_of_the_wave_equation_converges_to_the_roots()
  {
    for order in [0_usize, 1, 2]
    {
      let coarse = finite_volume_roots(order, 20);
      let fine = finite_volume_roots(order, 40);
      for circles in 0..3
      {
        let root: f64 = stationary_point(order, circles).unwrap();
        let (error, finer) = (coarse[circles] - root, fine[circles] - root);
        if root == 0.0
        {
          assert!(fine[circles] < 1.0e-6);
          continue;
        }
        assert!((finer / root).abs() < 3.0e-3, "{order} {circles} {finer}");
        // Second order: half the cell, a quarter of the error.
        let ratio = error / finer;
        assert!((3.5..4.5).contains(&ratio), "{order} {circles} {ratio}");
      }
    }
  }

  #[test]
  fn averages_agree_with_quadrature()
  {
    let cavity = cavity();
    for (m, n) in [(0, 0), (0, 2), (1, 0), (1, 1), (4, 2)]
    {
      let mode = cavity.mode(AcousticMode::new(0, m, n)).unwrap();
      let alpha = mode.transverse_root();
      let mean = integrate(
        |s: f64| 2.0 * s * bessel_j(m, alpha * s).powi(2), 0.0, 1.0, 40)
        .unwrap();
      assert!((mode.radial_mean_square() / mean - 1.0).abs() < 1.0e-13);
      let wall = bessel_j(m, alpha).powi(2);
      assert!((mode.wall_weight() * mean / wall - 1.0).abs() < 1.0e-13);
    }
  }

  #[test]
  fn sutton_table_9_3_has_the_ratios_of_a_cylinder_but_for_one_mode()
  {
    // Vulcain HM 60, Sutton 9e Table 9-3 (p. 355): f / alpha = a / (pi D)
    // should be one number. The chamber is conical; the first tangential mode
    // is the exception. With a = pi and D = 1 the frequency is alpha itself.
    let cavity = CylindricalCavity::new(0.5, 1.0, PI).unwrap();
    let ratio = |frequency: f64, m: usize, n: usize|
      frequency / cavity.mode(AcousticMode::new(0, m, n)).unwrap().frequency();
    for (frequency, m, n) in [
      (3856.0, 2, 0), (4849.0, 0, 1), (5264.0, 3, 0), (6719.0, 4, 0),
      (8035.0, 5, 0), (8335.0, 2, 1), (8774.0, 0, 2)]
    {
      let found = ratio(frequency, m, n);
      assert!((found / 1256.0 - 1.0).abs() < 0.011, "{m} {n} {found}");
    }
    assert!((ratio(2424.0, 1, 0) / 1256.0 - 1.048).abs() < 0.001);
  }

  #[test]
  fn sutton_chapter_9_problem_1()
  {
    // D = 0.27 m, L = 0.5 m, 2800 K, 20 kg/kmol, k = 1.2: the closed cylinder.
    let speed_of_sound = (1.2_f64 * 8314.462618 * 2800.0 / 20.0).sqrt();
    let cavity = CylindricalCavity::new(0.135, 0.5, speed_of_sound).unwrap();
    let frequency = |mode| cavity.mode(mode).unwrap().frequency();
    // Checked with SciPy 1.18.1: 1181.9, 2565.4 and 5338.9 Hz.
    let expected = [
      (AcousticMode::FIRST_LONGITUDINAL, 1181.8755094442),
      (AcousticMode::FIRST_TANGENTIAL, 2565.4008668665),
      (AcousticMode::FIRST_RADIAL, 5338.8813855347),
    ];
    for (mode, value) in expected
    {
      assert!((frequency(mode) / value - 1.0).abs() < 1.0e-12);
    }
  }

  #[test]
  fn the_list_of_modes_is_complete_and_in_order()
  {
    let cavity = cavity();
    let highest = 7000.0;
    let modes = cavity.modes_up_to(highest).unwrap();
    let mut count = 0;
    for q in 0..12
    {
      for m in 0..12
      {
        for n in 0..12
        {
          let mode = cavity.mode(AcousticMode::new(q, m, n)).unwrap();
          if mode.frequency() > 0.0 && mode.frequency() <= highest
          {
            count += 1;
            assert!(modes.contains(&mode), "{q} {m} {n}");
          }
        }
      }
    }
    assert_eq!(modes.len(), count);
    assert!(count > 20);
    for pair in modes.windows(2)
    {
      assert!(pair[0].frequency() <= pair[1].frequency());
    }
    assert!(cavity.modes_up_to(100.0).unwrap().is_empty());
  }

  #[test]
  fn the_cylinder_of_equal_volume_has_length_l_star_over_the_contraction()
  {
    let geometry = ChamberGeometry::from_characteristic_length(
      0.0421, 2.5, 30.0_f64.to_radians(), 1.0).unwrap();
    let cavity =
      CylindricalCavity::of_equal_volume(&geometry, 1250.0).unwrap();
    assert!((cavity.length() / (1.0 / 2.5) - 1.0).abs() < 1.0e-13);
    assert!((cavity.volume() / geometry.volume() - 1.0).abs() < 1.0e-13);
    assert!(cavity.length() > geometry.cylinder_length());
    assert!(cavity.length() < geometry.length());
  }

  #[test]
  fn impossible_cavities_and_modes_are_refused()
  {
    use CombustionStabilityError::*;
    let new = CylindricalCavity::<f64>::new;
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY]
    {
      assert_eq!(new(bad, 1.0, 1.0), Err(NonPositiveLength));
      assert_eq!(new(1.0, bad, 1.0), Err(NonPositiveLength));
      assert_eq!(new(1.0, 1.0, bad), Err(NonPositiveSpeedOfSound));
    }
    let cavity = cavity();
    for mode in [
      AcousticMode::new(101, 0, 0),
      AcousticMode::new(0, 101, 0),
      AcousticMode::new(0, 0, 101)]
    {
      assert_eq!(cavity.mode(mode), Err(ModeOrderTooHigh));
    }
    // A limit in the wrong unit asks for too many modes, not for a partial
    // list.
    assert_eq!(cavity.modes_up_to(1.0e6), Err(ModeOrderTooHigh));
  }
}
