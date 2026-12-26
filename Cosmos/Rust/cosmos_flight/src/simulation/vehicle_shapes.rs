//! The assumed shapes of a vehicle at every station, as the builder of a
//! [`super::FlightVehicle`] asks for them. Host only.
//!
//! C++ twin: `Flight/Simulation/VehicleShapes.h`.

use cosmos_dynamics::flexible_body::BeamSection;
use cosmos_numerical::field::RealField;
use cosmos_numerical::quadrature::gauss_legendre::GaussLegendreRule;

/// Panels of the default quadrature of [`VehicleShapes::slope_products`]. With
/// `SLOPE_NODES` nodes each it is exact for shapes that are polynomials up to
/// degree 8, and for the first bending modes of a beam to round-off.
const SLOPE_PANELS: usize = 32;
const SLOPE_NODES: usize = 8;

/// The shapes of one vehicle. `structural_modes::ModalBasis` provides the same
/// three functions; coordinates that belong to slosh have no shape here.
pub trait VehicleShapes<T: RealField, const N: usize>
{
  /// The structure at `station` (m). `None` outside the domain of the shapes.
  fn section(&self, station: T) -> Option<BeamSection<T, N>>;

  /// The liquid of tank `tank` that rests at `station` (m). It differs from the
  /// structure in its axial displacement when axial modes are kept.
  fn liquid_section(&self, _tank: usize, station: T)
    -> Option<BeamSection<T, N>>
  {
    self.section(station)
  }

  /// `S_ij`, the integral of `v_i' v_j' + w_i' w_j'` from O to `station` (m),
  /// `m/([eta_i][eta_j])`: how far shapes i and j together draw a point at the
  /// station toward O. Negative behind O. Override it when the slope of the
  /// axis is not the rotation of the section, as with shear.
  fn slope_products(&self, station: T) -> Option<[[T; N]; N]>
  {
    let rule = GaussLegendreRule::<T>::new(SLOPE_NODES).ok()?;
    let half = T::from_f64(0.5);
    let panel = station / T::from_f64(SLOPE_PANELS as f64);
    let mut products = [[T::zero(); N]; N];
    for index in 0..SLOPE_PANELS
    {
      let middle = panel * (T::from_f64(index as f64) + half);
      for (&node, &weight) in rule.nodes().iter().zip(rule.weights())
      {
        let section = self.section(middle + half * panel * node)?;
        for i in 0..N
        {
          for j in 0..N
          {
            products[i][j] = products[i][j] + half * panel * weight
              * (section.slope_y[i] * section.slope_y[j]
                + section.slope_z[i] * section.slope_z[j]);
          }
        }
      }
    }
    Some(products)
  }
}

/// A vehicle that does not bend. Its generalized coordinates, if it has any in
/// use, belong to slosh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RigidShapes;

impl<T: RealField, const N: usize> VehicleShapes<T, N> for RigidShapes
{
  fn section(&self, station: T) -> Option<BeamSection<T, N>>
  {
    Some(BeamSection::undeformed(station))
  }

  fn slope_products(&self, _station: T) -> Option<[[T; N]; N]>
  {
    Some([[T::zero(); N]; N])
  }
}
