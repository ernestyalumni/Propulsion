//! A column of liquid in a tank (note, section 5).
//!
//! C++ twin: `Dynamics/StructuralModes/LiquidColumn.h`.

use cosmos_numerical::field::RealField;

use super::thin_shell::ThinCircularShell;
use super::StructuralModesError;

/// Liquid between a tank bottom and its free surface, as a cylinder.
///
/// Domes are not described. Choose the bottom station and the height so that
/// `area * height` is the volume of the liquid and the middle of the column is
/// its centre of mass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidColumn<T: RealField>
{
  /// Where the bottom hands its load to the wall, m.
  pub bottom_station: T,
  /// m.
  pub height: T,
  /// Cross-section, m^2.
  pub area: T,
  /// kg/m^3.
  pub density: T,
  /// `K_e` of equation (25), Pa: compressibility of the liquid and give of the
  /// hoops together.
  pub effective_bulk_modulus: T,
  /// Poisson's ratio of the wall, by which its stretching squeezes the liquid,
  /// times the area inside the wall over `area`: 1 without a core, equation
  /// (25a). Zero for a tank whose wall is not the wall of the vehicle.
  pub wall_poisson_ratio: T,
  /// `k_b` of equation (29), N/m: force on the bottom over the mean
  /// displacement of the liquid on it.
  pub bottom_stiffness: T,
}

impl<T: RealField> LiquidColumn<T>
{
  /// Liquid that fills the cross-section of `shell`, the tank being part of the
  /// vehicle's wall.
  ///
  /// `density` in kg/m^3, `bulk_modulus` of the liquid alone in Pa,
  /// `bottom_stiffness` in N/m, for example from
  /// [`ThinCircularShell::hemispherical_bottom_stiffness`].
  pub fn in_shell(
    shell: &ThinCircularShell<T>,
    bottom_station: T,
    height: T,
    density: T,
    bulk_modulus: T,
    bottom_stiffness: T) -> Result<Self, StructuralModesError>
  {
    Self::around_core(
      shell, T::zero(), bottom_station, height, density, bulk_modulus,
      bottom_stiffness)
  }

  /// Liquid between `shell` and a rigid core of the cross-section `core_area`
  /// (m^2), for example a feed line with liquid on both sides of its wall. The
  /// rest as in [`LiquidColumn::in_shell`].
  ///
  /// The hull opens by the same area whatever stands in it, so the narrower
  /// column gives way more, equation (25a). A core that leaves the liquid less
  /// than `2 nu` of the section is refused.
  pub fn around_core(
    shell: &ThinCircularShell<T>,
    core_area: T,
    bottom_station: T,
    height: T,
    density: T,
    bulk_modulus: T,
    bottom_stiffness: T) -> Result<Self, StructuralModesError>
  {
    shell.validate()?;
    let one = T::one();
    let nu = shell.poisson_ratio;
    let hoop_compliance = T::from_f64(2.0) * shell.radius * (one - nu * nu)
      / (shell.youngs_modulus * shell.thickness);
    let section = T::pi() * shell.radius * shell.radius;
    let area = section - core_area;
    let ratio = section / area;
    let column = Self
    {
      bottom_station,
      height,
      area,
      density,
      effective_bulk_modulus:
        one / (one / bulk_modulus + ratio * hoop_compliance),
      wall_poisson_ratio: ratio * nu,
      bottom_stiffness,
    };
    if !(core_area >= T::zero())
      || !(bulk_modulus > T::zero()) || !bulk_modulus.is_finite()
      || !column.is_valid()
    {
      return Err(StructuralModesError::NonPositiveLiquidProperty);
    }
    Ok(column)
  }

  pub(super) fn is_valid(&self) -> bool
  {
    let positive = [
      self.height, self.area, self.density, self.effective_bulk_modulus,
      self.bottom_stiffness];
    positive.iter().all(|&x| x > T::zero() && x.is_finite())
      && self.bottom_station.is_finite()
      && self.wall_poisson_ratio >= T::zero()
      && self.wall_poisson_ratio <= T::from_f64(0.5)
  }

  /// Station of the free surface, m.
  pub fn surface_station(&self) -> T
  {
    self.bottom_station + self.height
  }

  /// kg/m.
  pub fn mass_per_length(&self) -> T
  {
    self.density * self.area
  }

  /// kg.
  pub fn mass(&self) -> T
  {
    self.mass_per_length() * self.height
  }

  /// Speed of a pressure wave along the axis in a wall that does not stretch,
  /// `sqrt(K_e / rho)`, m/s.
  pub fn wave_speed(&self) -> T
  {
    (self.effective_bulk_modulus / self.density).square_root()
  }
}
