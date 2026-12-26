//! The pressure at which a liquid freezes.
//!
//! A pump that raises the pressure of a cold liquid can take it past this
//! line, and methane at 800 bar is solid below 110 K.
//!
//! Derivation: `documents/derivations/CryogenicPropellantProperties.md`
//! section 8. C++ twin: `MeltingLine.h`.

use cosmos_numerical::field::RealField;

use super::{finite_constant, positive_constant, PropellantError};

/// `p = offset + sum factor (T/reference_temperature)^exponent` from a lowest
/// temperature up to the next segment.
#[derive(Clone, Debug, PartialEq)]
pub struct MeltingSegment<T>
{
  /// K
  pub lowest_temperature: T,
  /// Pa
  pub offset: T,
  /// K
  pub reference_temperature: T,
  /// Pairs of a factor in Pa and an exponent.
  pub terms: Vec<(T, T)>,
}

/// The melting pressure as a function of the temperature.
#[derive(Clone, Debug, PartialEq)]
pub struct MeltingLine<T>
{
  segments: Vec<MeltingSegment<T>>,
}

impl<T: RealField> MeltingLine<T>
{
  /// Segments in the order of their lowest temperatures. The first one also
  /// serves below its own.
  pub fn new(segments: Vec<MeltingSegment<T>>)
    -> Result<Self, PropellantError<T>>
  {
    if segments.is_empty()
    {
      return Err(PropellantError::InvalidConstant {
        name: "number of melting segments", value: T::zero() });
    }
    for segment in &segments
    {
      finite_constant("melting temperature", segment.lowest_temperature)?;
      finite_constant("melting pressure offset", segment.offset)?;
      positive_constant(
        "melting reference temperature", segment.reference_temperature)?;
      for &(factor, exponent) in &segment.terms
      {
        finite_constant("melting pressure factor", factor)?;
        finite_constant("melting exponent", exponent)?;
      }
    }
    for pair in segments.windows(2)
    {
      if !(pair[0].lowest_temperature < pair[1].lowest_temperature)
      {
        return Err(PropellantError::InvalidConstant {
          name: "melting temperature", value: pair[1].lowest_temperature });
      }
    }
    Ok(Self { segments })
  }

  /// Pa at a temperature in K.
  pub fn pressure(&self, temperature: T) -> T
  {
    let segment = self.segments.iter().rev()
      .find(|segment| temperature >= segment.lowest_temperature)
      .unwrap_or(&self.segments[0]);
    let ratio = temperature / segment.reference_temperature;
    segment.terms.iter().fold(segment.offset, |sum, &(factor, exponent)|
      sum + factor * ratio.power(exponent))
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn segment(lowest_temperature: f64, offset: f64) -> MeltingSegment<f64>
  {
    MeltingSegment {
      lowest_temperature,
      offset,
      reference_temperature: 2.0,
      terms: vec![(3.0, 2.0), (1.0, 1.0)],
    }
  }

  #[test]
  fn the_segment_is_the_last_that_has_begun()
  {
    let line =
      MeltingLine::new(vec![segment(4.0, 0.0), segment(8.0, 100.0)]).unwrap();
    assert_eq!(line.pressure(2.0), 4.0);
    assert_eq!(line.pressure(4.0), 14.0);
    assert_eq!(line.pressure(8.0), 152.0);
  }

  #[test]
  fn invalid_lines_are_refused()
  {
    assert!(MeltingLine::<f64>::new(vec![]).is_err());
    assert!(
      MeltingLine::new(vec![segment(8.0, 0.0), segment(8.0, 0.0)]).is_err());
    assert!(MeltingLine::new(vec![segment(8.0, f64::NAN)]).is_err());
    let mut bad = segment(8.0, 0.0);
    bad.reference_temperature = 0.0;
    assert!(MeltingLine::new(vec![bad]).is_err());
    let mut bad = segment(8.0, 0.0);
    bad.terms.push((1.0, f64::NAN));
    assert!(MeltingLine::new(vec![bad]).is_err());
  }
}
