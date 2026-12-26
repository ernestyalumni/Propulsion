//! A thin circular shell as a beam (note, section 2) and the stiffness of its
//! tank bottom (note, section 5.2).
//!
//! C++ twin: `Dynamics/StructuralModes/ThinShell.h`.

use cosmos_numerical::field::RealField;

use super::vehicle_beam::SectionProperties;
use super::StructuralModesError;

/// Largest thickness over radius. The formulas of a thin ring are then within
/// a quarter of a percent of the exact annulus, `(t / 2R)^2`.
const LARGEST_THICKNESS_RATIO: f64 = 0.1;

/// A plain wall: no stringers, no ribs, no pressure.
///
/// Internal pressure does not change its stiffness as a beam (note, section
/// 7.2). It raises the load at which the wall wrinkles, which is a strength and
/// not here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinCircularShell<T: RealField>
{
  /// Of the middle surface, m.
  pub radius: T,
  /// m.
  pub thickness: T,
  /// At the temperature of the wall, Pa.
  pub youngs_modulus: T,
  pub poisson_ratio: T,
  /// kg/m^3.
  pub density: T,
}

impl<T: RealField> ThinCircularShell<T>
{
  pub(super) fn validate(&self) -> Result<(), StructuralModesError>
  {
    let positive = [
      self.radius, self.thickness, self.youngs_modulus, self.density];
    if positive.iter().any(|&x| !(x > T::zero()) || !x.is_finite())
    {
      return Err(StructuralModesError::NonPositiveShellProperty);
    }
    if !(self.poisson_ratio >= T::zero())
      || !(self.poisson_ratio <= T::from_f64(0.5))
    {
      return Err(StructuralModesError::PoissonRatioOutOfRange);
    }
    if self.thickness > T::from_f64(LARGEST_THICKNESS_RATIO) * self.radius
    {
      return Err(StructuralModesError::ShellNotThin);
    }
    Ok(())
  }

  /// Stiffness and mass per length of the wall, equations (1), (2) and (8).
  ///
  /// The shear stiffness `pi R t E / (2 + nu)` counts the change of shape of
  /// the section and is exact for long waves of an empty shell. A full tank is
  /// a little stiffer: note, equation (9).
  pub fn section(&self) -> Result<SectionProperties<T>, StructuralModesError>
  {
    self.validate()?;
    let one = T::one();
    let two = T::from_f64(2.0);
    let radius_squared = self.radius * self.radius;
    let half_area = T::pi() * self.radius * self.thickness;
    let shear_modulus =
      self.youngs_modulus / (two * (one + self.poisson_ratio));
    Ok(SectionProperties
    {
      bending_stiffness: half_area * radius_squared * self.youngs_modulus,
      shear_stiffness:
        half_area * self.youngs_modulus / (two + self.poisson_ratio),
      axial_stiffness: two * half_area * self.youngs_modulus,
      torsional_stiffness: two * half_area * radius_squared * shear_modulus,
      mass_per_length: two * half_area * self.density,
      rotary_inertia_per_length: half_area * radius_squared * self.density,
    })
  }

  /// Force on a hemispherical tank bottom over the mean displacement of the
  /// liquid on it, N/m, equation (30): `pi E t / (1 - nu)`, with the thickness
  /// and the material of this shell. The radius cancels.
  pub fn hemispherical_bottom_stiffness(&self)
    -> Result<T, StructuralModesError>
  {
    self.validate()?;
    Ok(T::pi() * self.youngs_modulus * self.thickness
      / (T::one() - self.poisson_ratio))
  }
}
