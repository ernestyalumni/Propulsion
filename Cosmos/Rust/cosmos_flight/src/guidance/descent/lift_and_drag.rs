//! What guidance knows about the aerodynamics of an entry vehicle.

use super::{not_negative, positive, DescentError};
use cosmos_numerical::field::RealField;
use cosmos_numerical::interpolation::fixed_table::FixedTable;

/// Lift and drag per dynamic pressure and mass, `C_L S / m` and `C_D S / m`,
/// against Mach number.
///
/// The angle of attack follows a schedule in speed, so at each Mach number the
/// trimmed vehicle has one lift and one drag. The mass is that of the entry,
/// during which no engine runs; for another mass the table is another one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiftAndDrag<T: RealField, const N: usize>
{
  lift: FixedTable<T, N>,
  drag: FixedTable<T, N>,
}

impl<T: RealField, const N: usize> LiftAndDrag<T, N>
{
  /// From up to `N` Mach numbers in increasing order, with lift (zero or more)
  /// and drag (above zero) per dynamic pressure and mass in m^2/kg.
  pub fn new(
    mach: &[T],
    lift: &[T],
    drag: &[T]) -> Result<Self, DescentError<T>>
  {
    for value in lift
    {
      not_negative(*value, "lift")?;
    }
    for value in drag
    {
      positive(*value, "drag")?;
    }
    Ok(Self {
      lift: FixedTable::new(mach, lift)?,
      drag: FixedTable::new(mach, drag)?,
    })
  }

  /// m^2/kg, linear between the Mach numbers of the table and constant beyond.
  pub fn lift(&self, mach: T) -> T
  {
    self.lift.value(mach)
  }

  /// m^2/kg, linear between the Mach numbers of the table and constant beyond.
  pub fn drag(&self, mach: T) -> T
  {
    self.drag.value(mach)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::guidance::GuidanceError;
  use cosmos_numerical::interpolation::knots::TableError;

  #[test]
  fn values_are_linear_between_the_knots_and_constant_beyond_them()
  {
    let table = LiftAndDrag::<f64, 4>::new(
      &[1.0, 5.0], &[1.0e-3, 2.0e-3], &[4.0e-3, 3.0e-3]).unwrap();
    assert!((table.lift(3.0) - 1.5e-3).abs() < 1.0e-18);
    assert!((table.drag(3.0) - 3.5e-3).abs() < 1.0e-18);
    assert_eq!(table.lift(0.0), 1.0e-3);
    assert_eq!(table.drag(30.0), 3.0e-3);
  }

  #[test]
  fn tables_that_are_not_aerodynamics_are_refused()
  {
    let new = |mach: &[f64], lift: &[f64], drag: &[f64]|
      LiftAndDrag::<f64, 2>::new(mach, lift, drag);
    assert_eq!(
      new(&[1.0], &[-1.0e-3], &[1.0e-3]),
      Err(DescentError::Guidance(GuidanceError::Negative("lift"))));
    assert_eq!(
      new(&[1.0], &[0.0], &[0.0]),
      Err(DescentError::Guidance(GuidanceError::NotPositive("drag"))));
    assert_eq!(
      new(&[1.0], &[f64::NAN], &[1.0]),
      Err(DescentError::Guidance(GuidanceError::Negative("lift"))));
    assert_eq!(
      new(&[1.0, 2.0, 3.0], &[0.0; 3], &[1.0; 3]),
      Err(DescentError::Table(
        TableError::TooManyKnots { found: 3, capacity: 2 })));
  }
}
