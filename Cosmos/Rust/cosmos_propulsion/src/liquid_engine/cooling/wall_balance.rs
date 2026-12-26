//! The wall temperatures at which the gas gives what the coolant takes (note,
//! section 9).
//!
//! Three resistances in series, Sutton 9e Eqs. 8-14 to 8-18 (pp. 311-312),
//! Humble Eq. 3.184 (p. 133), solved with coefficients and a conductivity that
//! depend on the wall temperatures.
//! C++ twin: `Propulsion/LiquidRocketEngine/Cooling/WallBalance.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::root_finding::bracketed::brent_root;

use super::wall_conduction::WallConductivity;
use super::{not_negative, positive, CoolingError};

/// Calls of the balance that Brent's method may make. Chosen: twice what
/// bisection alone needs.
pub(super) const MAXIMUM_ROOT_ITERATIONS: usize = 200;

/// Relative difference between the two heat fluxes at the balance. Rounding
/// stays far below it. Chosen: a jump of the coolant side that is smaller than
/// this does not matter beside the error of any correlation.
const LARGEST_IMBALANCE: f64 = 1.0e-3;

/// Doublings of the upper end of the search. Chosen: a factor of a million.
const MAXIMUM_DOUBLINGS: usize = 20;

/// Heat flux and temperatures on both faces of the liner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WallBalance<T: RealField>
{
  /// Into the gas-side surface, W/m^2.
  pub heat_flux: T,
  /// K.
  pub gas_side_temperature: T,
  /// K.
  pub coolant_side_temperature: T,
}

/// The first of `start`, 2 `start`, 4 `start` ... at which a falling `excess`
/// is not positive.
pub(super) fn upper_bound<T, F>(excess: &mut F, start: T)
  -> Result<T, CoolingError<T>>
where
  T: RealField,
  F: FnMut(T) -> Result<T, CoolingError<T>>,
{
  let mut upper = start;
  for _ in 0..MAXIMUM_DOUBLINGS
  {
    if excess(upper)? <= T::zero()
    {
      return Ok(upper);
    }
    upper = upper * T::from_f64(2.0);
  }
  Err(CoolingError::DidNotConverge)
}

/// Solves the balance of one station.
///
/// `gas_heat_flux` gives the heat flux in W/m^2 from the temperature of the
/// gas-side surface in K, and falls with it. `coolant_heat_flux` gives the
/// flux that the coolant takes, W/m^2 of the *gas-side* surface, from the
/// temperature of the channel floor in K; it is zero at the bulk temperature
/// and rises. If it jumps over the balance there is none, and that is an error.
/// `thickness` in m may be zero.
pub fn solve_wall_balance<T, G, C>(
  gas_heat_flux: G,
  adiabatic_wall_temperature: T,
  conductivity: &WallConductivity<T>,
  thickness: T,
  mut coolant_heat_flux: C,
  bulk_temperature: T) -> Result<WallBalance<T>, CoolingError<T>>
where
  T: RealField,
  G: Fn(T) -> T,
  C: FnMut(T) -> Result<T, CoolingError<T>>,
{
  positive("adiabatic wall temperature", adiabatic_wall_temperature)?;
  positive("bulk temperature", bulk_temperature)?;
  not_negative("liner thickness", thickness)?;
  if !(gas_heat_flux(bulk_temperature) > T::zero())
  {
    return Err(CoolingError::WallNotHeated {
      adiabatic_wall_temperature, bulk_temperature });
  }
  let mut excess = |floor: T|
  {
    let taken = coolant_heat_flux(floor)?;
    let surface = conductivity.hot_side_temperature(floor, taken * thickness);
    Ok(gas_heat_flux(surface) - taken)
  };
  let upper = upper_bound(
    &mut excess,
    adiabatic_wall_temperature.maximum(T::from_f64(2.0) * bulk_temperature))?;
  let mut failure = None;
  let root = brent_root(
    |floor| match excess(floor)
    {
      Ok(value) => value,
      Err(error) =>
      {
        failure = Some(error);
        T::from_f64(f64::NAN)
      }
    },
    bulk_temperature, upper, T::zero(), MAXIMUM_ROOT_ITERATIONS);
  if let Some(error) = failure
  {
    return Err(error);
  }
  let floor = root.map_err(|_| CoolingError::DidNotConverge)?;
  let taken = coolant_heat_flux(floor)?;
  let surface = conductivity.hot_side_temperature(floor, taken * thickness);
  conductivity.check_temperature(floor)?;
  conductivity.check_temperature(surface)?;
  let heat_flux = gas_heat_flux(surface);
  // A search that halves its interval also ends where the function jumps.
  if !((heat_flux - taken).absolute_value()
    <= T::from_f64(LARGEST_IMBALANCE) * heat_flux.absolute_value())
  {
    return Err(CoolingError::HeatFluxJumps { wall_temperature: floor });
  }
  Ok(WallBalance
  {
    heat_flux,
    gas_side_temperature: surface,
    coolant_side_temperature: floor,
  })
}

#[cfg(test)]
mod tests
{
  use super::super::test_support::{assert_close, refused};
  use super::*;

  fn metal(conductivity: f64) -> WallConductivity<f64>
  {
    WallConductivity::new(&[[50.0, conductivity], [4000.0, conductivity]])
      .unwrap()
  }

  /// Constant coefficients: q = (T_aw - T_b) / (1/h_g + t/k + 1/h_c).
  #[test]
  fn series_of_resistances()
  {
    for (h_g, k, t, h_c, t_aw, t_b) in [
      (1.0e4, 300.0, 1.0e-3, 1.0e5, 3500.0, 150.0),
      (2.0e3, 20.0, 2.0e-3, 3.0e4, 2500.0, 400.0),
      (5.0e4, 50.0, 1.0e-4, 2.0e3, 1200.0, 110.0)]
    {
      let found = solve_wall_balance(
        |surface| h_g * (t_aw - surface), t_aw, &metal(k), t,
        |floor| Ok(h_c * (floor - t_b)), t_b).unwrap();
      let q = (t_aw - t_b) / (1.0 / h_g + t / k + 1.0 / h_c);
      assert_close(found.heat_flux, q, 1.0e-11);
      assert_close(found.gas_side_temperature, t_aw - q / h_g, 1.0e-12);
      assert_close(found.coolant_side_temperature, t_b + q / h_c, 1.0e-12);
    }
  }

  /// Without a liner both faces have one temperature; with a coolant that takes
  /// any heat the floor has that of the coolant.
  #[test]
  fn limits_of_no_wall_and_of_a_perfect_coolant()
  {
    let wall = super::super::wall_conduction::grcop_84::<f64>();
    let gas = |surface: f64| 2.0e4 * (3000.0 - surface);
    let bare = solve_wall_balance(
      gas, 3000.0, &wall, 0.0, |floor| Ok(1.0e5 * (floor - 200.0)), 200.0)
      .unwrap();
    assert_eq!(bare.gas_side_temperature, bare.coolant_side_temperature);
    assert_close(bare.heat_flux, 2800.0 / (1.0 / 2.0e4 + 1.0 / 1.0e5), 1.0e-11);

    let perfect = solve_wall_balance(
      gas, 3000.0, &wall, 1.0e-3, |floor| Ok(1.0e13 * (floor - 200.0)), 200.0)
      .unwrap();
    assert_close(perfect.coolant_side_temperature, 200.0, 1.0e-7);
    assert_close(
      perfect.heat_flux * 1.0e-3,
      wall.conducted(200.0, perfect.gas_side_temperature), 1.0e-6);
  }

  /// With a conductivity that changes by a tenth across the wall and a coolant
  /// coefficient that falls with the wall temperature, the three fluxes agree.
  #[test]
  fn all_three_fluxes_agree()
  {
    let wall = super::super::wall_conduction::grcop_84::<f64>();
    let coolant =
      |floor: f64| 2.0e5 * (150.0 / floor).powf(0.57) * (floor - 150.0);
    let gas = |surface: f64| 3.0e7 - 9.0e3 * surface;
    let found = solve_wall_balance(
      gas, 3300.0, &wall, 1.5e-3, |floor| Ok(coolant(floor)), 150.0).unwrap();
    assert_close(coolant(found.coolant_side_temperature), found.heat_flux,
      1.0e-10);
    assert_close(
      wall.conducted(
        found.coolant_side_temperature, found.gas_side_temperature),
      found.heat_flux * 1.5e-3, 1.0e-10);
  }

  /// Radiation can heat a badly cooled wall above the adiabatic wall
  /// temperature of the convection, beyond the first end of the search.
  #[test]
  fn radiation_may_carry_the_wall_past_the_adiabatic_temperature()
  {
    let found = solve_wall_balance(
      |surface| 100.0 * (1000.0 - surface) + 1.0e6, 1000.0, &metal(300.0),
      1.0e-3, |floor| Ok(400.0 * (floor - 300.0)), 300.0).unwrap();
    // 100 (1000 - T) + 1e6 = 400 (T - 300) with a thin wall: T = 2440 K.
    assert_close(found.coolant_side_temperature, 2440.0, 1.0e-3);
  }

  /// A coolant whose heat flux jumps at 350 K, as at a boiling point. If the
  /// gas gives something between the two values, nothing balances, and a search
  /// that only halves its interval ends at the jump. On either side there is
  /// an ordinary balance.
  #[test]
  fn a_jump_is_not_a_balance()
  {
    let solve = |gas_flux: f64| solve_wall_balance(
      |surface| gas_flux * (1000.0 - surface) / 650.0, 1000.0, &metal(300.0),
      0.0,
      |floor| Ok(if floor < 350.0 { 1.0e5 } else { 3.0e5 } * (floor - 300.0)),
      300.0);
    let Err(CoolingError::HeatFluxJumps { wall_temperature }) = solve(1.0e7)
    else { panic!("{:?}", solve(1.0e7)) };
    assert_close(wall_temperature, 350.0, 1.0e-12);
    assert!(solve(4.9e6).unwrap().coolant_side_temperature < 350.0);
    assert!(solve(1.6e7).unwrap().coolant_side_temperature > 350.0);
  }

  /// The wall has to be inside its data on both faces: hydrogen of 40 K keeps
  /// the cold face of this one at 62 K while the hot one is at 136 K.
  #[test]
  fn both_faces_are_checked_against_the_data()
  {
    let copper = super::super::wall_conduction::grcop_84::<f64>();
    let error = solve_wall_balance(
      |surface| 6.0e3 * (3800.0 - surface), 3800.0, &copper, 1.0e-3,
      |floor| Ok(1.0e6 * (floor - 40.0)), 40.0).unwrap_err();
    let CoolingError::WallTemperatureOutsideData { temperature, .. } = error
    else { panic!("{error:?}") };
    assert!(temperature > 60.0 && temperature < 64.0, "{temperature}");
  }

  #[test]
  fn names_what_is_wrong()
  {
    let gas = |surface: f64| 1.0e4 * (300.0 - surface);
    let solve = |bulk: f64, thickness: f64| solve_wall_balance(
      gas, 300.0, &metal(300.0), thickness,
      |floor| Ok(1.0e4 * (floor - bulk)), bulk);
    assert_eq!(
      solve(300.0, 1.0e-3), Err(CoolingError::WallNotHeated {
        adiabatic_wall_temperature: 300.0, bulk_temperature: 300.0 }));
    assert!(refused(solve(100.0, -1.0e-3), "liner thickness"));
    assert!(refused(solve(0.0, 1.0e-3), "bulk temperature"));

    let copper = super::super::wall_conduction::grcop_84::<f64>();
    let hot = solve_wall_balance(
      |surface| 1.0e4 * (3500.0 - surface), 3500.0, &copper, 1.0e-3,
      |floor| Ok(1.0e4 * (floor - 300.0)), 300.0);
    assert!(matches!(
      hot, Err(CoolingError::WallTemperatureOutsideData { temperature, .. })
        if temperature > 1173.0), "{hot:?}");

    let passed_on = solve_wall_balance(
      gas, 300.0, &copper, 1.0e-3,
      |floor| if floor > 200.0 { Err(CoolingError::DidNotConverge) }
        else { Ok(1.0e4 * (floor - 100.0)) }, 100.0);
    assert_eq!(passed_on, Err(CoolingError::DidNotConverge));
  }
}
