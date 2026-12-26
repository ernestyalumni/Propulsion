//! Lateral slosh in the ring of liquid between two upright cylinders: the
//! booster's oxygen around the methane tube. Note, section 6.2.
//!
//! `propellant_slosh` knows tanks without a tube. In a ring the first wave is
//! longer, so it is slower: by 9 % for a tube of a third of the diameter.
//!
//! C++ twin: `Flight/Starship/AnnularSlosh.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;
use cosmos_numerical::linear_algebra::symmetric_eigen::
  generalized_symmetric_eigen_decomposition;
use cosmos_numerical::quadrature::gauss_legendre::GaussLegendreRule;

use super::StarshipError;

/// Terms of the Ritz series for the radial shape. Fourteen give the root to
/// 2e-12 for a tube of a third of the tank, 6e-6 for one of 9 %, and at worst
/// 1.5e-4 for one of 2 % (against SciPy's Bessel functions).
const TERMS: usize = 14;
/// Nodes that integrate the products of the terms.
const NODES: usize = 28;

/// The first wave across a ring of liquid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnnularSlosh<T>
{
  /// `kappa`, 1/m.
  pub wave_number: T,
  /// Slosh mass of infinitely deep liquid over its density, m^3.
  pub deep_volume: T,
}

impl<T: RealField> AnnularSlosh<T>
{
  /// From the radii in m. An inner radius of zero is a plain cylinder.
  pub fn new(inner_radius: T, outer_radius: T) -> Result<Self, StarshipError>
  {
    let zero = T::zero();
    if !(inner_radius >= zero) || !(inner_radius < outer_radius)
      || !outer_radius.is_finite()
    {
      return Err(StarshipError::InvalidTankData);
    }
    let two = T::from_f64(2.0);
    let rule = GaussLegendreRule::<T>::new(NODES)
      .map_err(|_| StarshipError::NoSloshMode)?;
    let half_width = (outer_radius - inner_radius) / (two * outer_radius);
    let middle = (outer_radius + inner_radius) / (two * outer_radius);

    // Terms f_k = r P_k(t), r = middle + half_width t, in units of the outer
    // radius; equation (6.3).
    let mut stiffness = DenseMatrix::zeros(TERMS, TERMS);
    let mut mass = DenseMatrix::zeros(TERMS, TERMS);
    let mut moment = [zero; TERMS];
    for (&t, &weight) in rule.nodes().iter().zip(rule.weights())
    {
      let r = middle + half_width * t;
      let w = half_width * weight;
      let (values, slopes) = legendre(t);
      let term = |k: usize| r * values[k];
      let term_slope = |k: usize| values[k] + r * slopes[k] / half_width;
      for i in 0..TERMS
      {
        moment[i] = moment[i] + w * r * r * term(i);
        for j in 0..TERMS
        {
          stiffness.add_to(i, j, w * r
            * (term_slope(i) * term_slope(j) + values[i] * values[j]));
          mass.add_to(i, j, w * r * term(i) * term(j));
        }
      }
    }
    let modes = generalized_symmetric_eigen_decomposition(&stiffness, &mass)
      .map_err(|_| StarshipError::NoSloshMode)?;
    let root = modes.values[0].square_root();
    // The eigenvectors have unit mass, so the integral of f^2 r is one.
    let participation = (0..TERMS).fold(zero, |sum, k| {
      sum + modes.vectors.get(k, 0) * moment[k]
    });
    if !(root > zero) || !root.is_finite()
    {
      return Err(StarshipError::NoSloshMode);
    }
    let cube = outer_radius * outer_radius * outer_radius;
    Ok(Self
    {
      wave_number: root / outer_radius,
      deep_volume: T::pi() * cube * root * participation * participation,
    })
  }

  /// `omega^2 / a`, 1/m, over a flat bottom under `depth` m of liquid,
  /// equation (6.5).
  pub fn frequency_squared_per_acceleration(&self, depth: T) -> T
  {
    self.wave_number * (self.wave_number * depth).hyperbolic_tangent()
  }

  /// Slosh mass over density, m^3, equation (6.6).
  pub fn volume(&self, depth: T) -> T
  {
    self.deep_volume * (self.wave_number * depth).hyperbolic_tangent()
  }

  /// Height of the slosh mass over the bottom, m, equation (6.7).
  pub fn height(&self, depth: T) -> T
  {
    let two = T::from_f64(2.0);
    depth - two / self.wave_number
      * (self.wave_number * depth / two).hyperbolic_tangent()
  }
}

/// `P_k(t)` and its derivative for `k` below [`TERMS`].
fn legendre<T: RealField>(t: T) -> ([T; TERMS], [T; TERMS])
{
  let mut values = [T::one(); TERMS];
  let mut slopes = [T::zero(); TERMS];
  values[1] = t;
  slopes[1] = T::one();
  for k in 2..TERMS
  {
    let k_ = T::from_f64(k as f64);
    let odd = T::from_f64((2 * k - 1) as f64);
    values[k] = (odd * t * values[k - 1]
      - (k_ - T::one()) * values[k - 2]) / k_;
    slopes[k] = slopes[k - 2] + odd * values[k - 1];
  }
  (values, slopes)
}

#[cfg(test)]
mod tests
{
  use super::*;
  use core::f64::consts::PI;
  use cosmos_dynamics::propellant_slosh::{
    LateralSlosh, LiquidState, TankGeometry};

  /// Without a tube it is the slosh of an upright cylinder, which
  /// `propellant_slosh` takes from Bessel functions.
  #[test]
  fn without_a_tube_it_is_the_cylinder()
  {
    let ring = AnnularSlosh::new(0.0, 4.5).unwrap();
    let tank = TankGeometry::upright_cylinder(4.5, 30.0).unwrap();
    for depth in [0.7, 3.0, 25.0]
    {
      let mass = 1200.0 * PI * 4.5 * 4.5 * depth;
      let liquid =
        LiquidState::with_mass(&tank, 1200.0, 3.0e-7, 0.018, mass).unwrap();
      let mode = LateralSlosh::<f64, 1>::evaluate(&tank, &liquid).modes[0];
      let pairs = [
        (ring.frequency_squared_per_acceleration(depth),
          mode.frequency_squared_per_acceleration),
        (1200.0 * ring.volume(depth), mode.mass),
        (ring.height(depth), mode.station)];
      for (found, expected) in pairs
      {
        assert!((found / expected - 1.0).abs() < 1.0e-8, "{found} {expected}");
      }
    }
  }

  /// First root of `J1'(x) Y1'(x/3) - J1'(x/3) Y1'(x)` and the mass from the
  /// integrals of the Bessel functions: SciPy, `jvp`, `yvp`, `quad`.
  #[test]
  fn the_ring_agrees_with_bessel_functions()
  {
    let ring = AnnularSlosh::<f64>::new(1.5, 4.5).unwrap();
    let root = 1.540_863_517_409_005;
    assert!((ring.wave_number * 4.5 / root - 1.0).abs() < 1.0e-11);
    let volume = PI * 4.5_f64.powi(3) * 0.366_887_258_374_651_1;
    assert!((ring.deep_volume / volume - 1.0).abs() < 1.0e-9);
  }

  /// In a thin ring the liquid runs along the circumference: the wave number is
  /// one over the mean radius, and half of the volume within one mean radius
  /// of the surface takes part.
  #[test]
  fn a_thin_ring_is_a_channel_bent_round()
  {
    let ring = AnnularSlosh::<f64>::new(0.99, 1.01).unwrap();
    assert!((ring.wave_number - 1.0).abs() < 1.0e-4);
    let area = PI * (1.01_f64.powi(2) - 0.99_f64.powi(2));
    assert!((ring.deep_volume / (0.5 * area) - 1.0).abs() < 1.0e-3);
  }

  /// The slosh mass never exceeds the liquid, and it rides above its middle.
  #[test]
  fn the_slosh_mass_is_part_of_the_liquid()
  {
    let ring = AnnularSlosh::new(1.5, 4.5).unwrap();
    let area = PI * (4.5_f64.powi(2) - 1.5_f64.powi(2));
    for depth in [1.0e-3, 0.1, 1.0, 10.0, 40.0]
    {
      let volume = ring.volume(depth);
      assert!(volume > 0.0 && volume < area * depth);
      assert!(ring.height(depth) >= 0.0 && ring.height(depth) < depth);
    }
  }

  #[test]
  fn radii_in_the_wrong_order_are_refused()
  {
    for (inner, outer) in
      [(4.5, 4.5), (5.0, 4.5), (-0.1, 4.5), (0.0, f64::INFINITY),
        (f64::NAN, 4.5)]
    {
      assert_eq!(
        AnnularSlosh::new(inner, outer), Err(StarshipError::InvalidTankData));
    }
  }
}
