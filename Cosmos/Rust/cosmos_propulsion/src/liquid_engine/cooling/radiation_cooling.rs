//! An uncooled wall that radiates its heat away (note, section 13).
//!
//! Humble Eq. 5.51 (p. 240), Sutton 9e Eq. 8-26 (p. 321).
//! C++ twin: `Propulsion/LiquidRocketEngine/Cooling/RadiationCooling.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::root_finding::bracketed::brent_root;

use super::gas_radiation::black_body_heat_flux;
use super::wall_balance::{upper_bound, MAXIMUM_ROOT_ITERATIONS};
use super::{fraction, not_negative, positive, CoolingError};

/// The outside of a thin wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadiatingWall<T: RealField>
{
  emissivity: T,
  view_factor: T,
  surroundings_temperature: T,
}

impl<T: RealField> RadiatingWall<T>
{
  /// Emissivity of the outer surface at its temperature, in (0, 1], share of
  /// its radiation that reaches the surroundings, in (0, 1], and their
  /// temperature in K, zero allowed. Emissivity has no default because it
  /// depends on the coating.
  pub fn new(emissivity: T, view_factor: T, surroundings_temperature: T)
    -> Result<Self, CoolingError<T>>
  {
    Ok(Self
    {
      emissivity: fraction("emissivity", positive("emissivity", emissivity)?)?,
      view_factor:
        fraction("view factor", positive("view factor", view_factor)?)?,
      surroundings_temperature: not_negative(
        "surroundings temperature", surroundings_temperature)?,
    })
  }

  /// Net heat flux in W/m^2 that a wall of this temperature in K radiates.
  pub fn radiated_heat_flux(&self, wall_temperature: T) -> T
  {
    self.emissivity * self.view_factor
      * (black_body_heat_flux(wall_temperature)
        - black_body_heat_flux(self.surroundings_temperature))
  }
}

/// The temperature in K at which a thin wall radiates what it gets. The heat
/// flux of the gas, W/m^2, is a function of the wall temperature in K and falls
/// with it, for example `GasSide::heat_flux`; the adiabatic wall temperature in
/// K is where the search starts.
pub fn radiation_equilibrium_temperature<T, G>(
  gas_heat_flux: G,
  adiabatic_wall_temperature: T,
  wall: &RadiatingWall<T>) -> Result<T, CoolingError<T>>
where
  T: RealField,
  G: Fn(T) -> T,
{
  let lower = wall.surroundings_temperature;
  positive("adiabatic wall temperature", adiabatic_wall_temperature)?;
  if !(gas_heat_flux(lower) > T::zero())
  {
    return Err(CoolingError::WallNotHeated {
      adiabatic_wall_temperature, bulk_temperature: lower });
  }
  let mut excess =
    |temperature: T| Ok(gas_heat_flux(temperature)
      - wall.radiated_heat_flux(temperature));
  let upper = upper_bound(
    &mut excess,
    adiabatic_wall_temperature.maximum(T::from_f64(2.0) * lower))?;
  brent_root(
    |temperature| gas_heat_flux(temperature)
      - wall.radiated_heat_flux(temperature),
    lower, upper, T::zero(), MAXIMUM_ROOT_ITERATIONS)
    .map_err(|_| CoolingError::DidNotConverge)
}

#[cfg(test)]
mod tests
{
  use super::super::test_support::{assert_close, refused};
  use super::*;

  /// Without convection the balance is a fourth root.
  #[test]
  fn radiation_alone_is_a_fourth_root()
  {
    let wall = RadiatingWall::new(0.8, 0.9, 300.0).unwrap();
    let found =
      radiation_equilibrium_temperature(|_| 2.0e5, 1.0, &wall).unwrap();
    let fourth = 2.0e5 / (0.8 * 0.9 * 5.670374419e-8) + 300.0f64.powi(4);
    assert_close(found, fourth.powf(0.25), 1.0e-13);
  }

  /// The gas gives what the wall radiates; a weak coefficient leaves the wall
  /// at the temperature of the surroundings and a strong one at that of the
  /// adiabatic wall.
  #[test]
  fn lies_between_the_surroundings_and_the_adiabatic_wall()
  {
    let wall = RadiatingWall::new(0.85, 1.0, 4.0).unwrap();
    let solve = |h: f64| radiation_equilibrium_temperature(
      |surface| h * (3000.0 - surface), 3000.0, &wall).unwrap();
    let found = solve(150.0);
    assert_close(
      150.0 * (3000.0 - found), wall.radiated_heat_flux(found), 1.0e-12);
    assert!(found > 1300.0 && found < 1900.0, "{found}");
    assert!(solve(1.0e-9) < 5.0);
    assert_close(solve(1.0e9), 3000.0, 1.0e-4);
    // Absolute zero is an admissible surrounding.
    let space = RadiatingWall::new(0.85, 1.0, 0.0).unwrap();
    assert_close(
      radiation_equilibrium_temperature(
        |surface| 150.0 * (3000.0 - surface), 3000.0, &space).unwrap(),
      found, 1.0e-9);
  }

  #[test]
  fn refuses_what_does_not_radiate()
  {
    let wall = |emissivity: f64, view: f64, surroundings: f64|
      RadiatingWall::new(emissivity, view, surroundings);
    assert!(refused(wall(0.0, 1.0, 300.0), "emissivity"));
    assert!(refused(wall(1.1, 1.0, 300.0), "emissivity"));
    assert!(refused(wall(0.8, 0.0, 300.0), "view factor"));
    assert!(refused(wall(0.8, 2.0, 300.0), "view factor"));
    assert!(refused(wall(0.8, 1.0, -1.0), "surroundings temperature"));
    assert_eq!(
      radiation_equilibrium_temperature(
        |surface| 10.0 * (280.0 - surface), 280.0,
        &wall(0.8, 1.0, 300.0).unwrap()),
      Err(CoolingError::WallNotHeated {
        adiabatic_wall_temperature: 280.0, bulk_temperature: 300.0 }));
  }
}
