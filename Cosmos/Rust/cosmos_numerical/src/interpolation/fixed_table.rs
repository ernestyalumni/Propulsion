//! A piecewise-linear table of fixed capacity, for code without a heap.
//!
//! The same function as `PiecewiseLinear`, evaluated by the same operations,
//! but stored in arrays, so that a vehicle holding such tables can be copied
//! into a GPU kernel. `documents/derivations/NumericalFoundations.md` section
//! 7.3. C++ twin, host and device:
//! `Cosmos/Source/Numerical/Interpolation/FixedTable.h`.

use super::knots::{between, check_knots, locate, TableError};
use crate::field::RealField;

/// Up to `CAPACITY` knots of a function that is linear between them and
/// constant beyond them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedTable<T, const CAPACITY: usize>
{
  abscissae: [T; CAPACITY],
  ordinates: [T; CAPACITY],
  /// The number of knots in use; the rest of the arrays is zero.
  count: usize,
}

impl<T: RealField, const CAPACITY: usize> FixedTable<T, CAPACITY>
{
  /// A table from strictly increasing abscissae and as many ordinates, all
  /// finite, each in any unit. One knot makes a constant.
  pub fn new(abscissae: &[T], ordinates: &[T]) -> Result<Self, TableError<T>>
  {
    check_knots(abscissae, ordinates, 1)?;
    let count = abscissae.len();
    if count > CAPACITY
    {
      return Err(TableError::TooManyKnots { found: count, capacity: CAPACITY });
    }
    let mut table = Self {
      abscissae: [T::zero(); CAPACITY],
      ordinates: [T::zero(); CAPACITY],
      count,
    };
    table.abscissae[..count].copy_from_slice(abscissae);
    table.ordinates[..count].copy_from_slice(ordinates);
    Ok(table)
  }

  /// The number of knots in use, between 1 and `CAPACITY`.
  pub fn count(&self) -> usize
  {
    self.count
  }

  /// The knots in use, in the unit of the argument.
  pub fn abscissae(&self) -> &[T]
  {
    &self.abscissae[..self.count]
  }

  /// The tabulated values in use.
  pub fn ordinates(&self) -> &[T]
  {
    &self.ordinates[..self.count]
  }

  /// The value at `x`, in the unit of the ordinates; NaN for NaN.
  pub fn value(&self, x: T) -> T
  {
    let at = locate(self.abscissae(), x);
    between(self.ordinates[at.lower], self.ordinates[at.upper], at.fraction)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::interpolation::piecewise_linear::PiecewiseLinear;

  #[test]
  fn it_is_the_same_function_as_the_growing_table()
  {
    let knots = [0.1, 0.3, 0.7, 1.9, 2.0];
    let values = [5.3, -0.1, 0.2, 7.7, 1.0e-3];
    let fixed = FixedTable::<f64, 8>::new(&knots, &values).unwrap();
    let growing =
      PiecewiseLinear::new(knots.to_vec(), values.to_vec()).unwrap();
    for i in -100..=400
    {
      let x = 0.01 * i as f64;
      assert_eq!(fixed.value(x), growing.value(x), "at {x}");
    }
    assert!(fixed.value(f64::NAN).is_nan());
    assert_eq!(fixed.count(), 5);
    assert_eq!(fixed.abscissae(), &knots[..]);
    assert_eq!(fixed.ordinates(), &values[..]);
  }

  #[test]
  fn unused_places_are_not_knots()
  {
    // Were the zeros behind the last knot read, the value beyond it would
    // fall towards zero.
    let table = FixedTable::<f32, 16>::new(&[1.0, 2.0], &[3.0, 4.0]).unwrap();
    assert_eq!(table.value(2.5), 4.0);
    assert_eq!(table.value(-2.5), 3.0);
    let constant = FixedTable::<f64, 1>::new(&[0.0], &[6.0]).unwrap();
    assert_eq!((constant.value(-1.0), constant.value(1.0)), (6.0, 6.0));
  }

  #[test]
  fn a_copy_is_independent()
  {
    let table = FixedTable::<f64, 4>::new(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
    let copy = table;
    assert_eq!(copy, table);
  }

  #[test]
  fn too_many_knots_are_reported()
  {
    let knots = [0.0, 1.0, 2.0];
    assert_eq!(
      FixedTable::<f64, 2>::new(&knots, &knots),
      Err(TableError::TooManyKnots { found: 3, capacity: 2 }));
    assert!(FixedTable::<f64, 3>::new(&knots, &knots).is_ok());
    assert_eq!(
      FixedTable::<f64, 4>::new(&[1.0, 0.0], &[0.0, 0.0]),
      Err(TableError::NotIncreasing { index: 1, previous: 1.0, value: 0.0 }));
    assert_eq!(
      FixedTable::<f64, 4>::new(&[], &[]),
      Err(TableError::TooFewKnots { found: 0, required: 1 }));
  }
}
