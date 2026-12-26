//! The worked examples of the books (note, section 16).

use super::test_support::assert_close;
use super::wall_balance::{solve_wall_balance, WallBalance};
use super::wall_conduction::WallConductivity;

/// One-dimensional heat transfer with constant coefficients.
fn series(
  gas_temperature: f64,
  gas_coefficient: f64,
  conductivity: f64,
  thickness: f64,
  coolant_coefficient: f64,
  coolant_temperature: f64) -> WallBalance<f64>
{
  let wall = WallConductivity::new(
    &[[100.0, conductivity], [4000.0, conductivity]]).unwrap();
  solve_wall_balance(
    |surface| gas_coefficient * (gas_temperature - surface), gas_temperature,
    &wall, thickness,
    |floor| Ok(coolant_coefficient * (floor - coolant_temperature)),
    coolant_temperature).unwrap()
}

/// Humble p. 135: 1.4e7 W/m^2 through 2.5 mm of a steel with 26 W/(m K) whose
/// cold side is at 150 C. He finds 1496 C on the hot side and, for gas of
/// 3300 C, a coefficient of 7760.5 W/(m^2 K). The solver has to find both
/// temperatures from the coefficient.
#[test]
fn humbles_steel_throat()
{
  let kelvin = 273.15;
  let found =
    series(3300.0 + kelvin, 7760.53, 26.0, 0.0025, 1.0e12, 150.0 + kelvin);
  assert_close(found.heat_flux, 1.4e7, 1.0e-3);
  assert_close(found.gas_side_temperature, 1496.0 + kelvin, 1.0e-3);
}

/// Gas film, liquid film, heat transfer in percent, T_wg and T_wl in K of
/// Sutton's Table 8-4.
const SUTTON_TABLE_8_4: [[f64; 5]; 8] = [
  [50.0, 100.0, 50.0, 324.4, 321.1],
  [100.0, 100.0, 100.0, 337.2, 330.5],
  [200.0, 100.0, 198.0, 362.8, 349.4],
  [400.0, 100.0, 389.0, 415.6, 386.1],
  [100.0, 50.0, 99.0, 356.1, 349.4],
  [100.0, 25.0, 98.0, 393.3, 386.7],
  [100.0, 12.5, 95.0, 460.0, 397.8],
  [100.0, 6.25, 91.0, 596.7, 590.5],
];

/// Sutton 9e Example 8-1 (Table 8-4) with 3033 K, 311.1 K and h_g = 147
/// W/(m^2 K). The table does not follow from the other data that are printed
/// with it: it needs a liquid film coefficient of 20 590 and not 205 900
/// W/(m^2 K), and a wall of 0.73 and not 0.445 mm. With these two numbers all
/// rows but one come out; the liquid-side temperature 397.8 K at 12.5 % does
/// not fit its neighbors either.
#[test]
fn suttons_example_needs_a_tenth_of_the_printed_liquid_coefficient()
{
  let solve = |gas: f64, liquid: f64|
    series(3033.0, 147.0 * gas, 43.24, 0.73e-3, 20_590.0 * liquid, 311.1);
  let reference = solve(1.0, 1.0).heat_flux;
  for [gas, liquid, heat, gas_side, liquid_side] in SUTTON_TABLE_8_4
  {
    let found = solve(gas / 100.0, liquid / 100.0);
    assert!((100.0 * found.heat_flux / reference - heat).abs() < 0.7);
    assert!((found.gas_side_temperature - gas_side).abs() < 4.5);
    if liquid != 12.5
    {
      assert!((found.coolant_side_temperature - liquid_side).abs() < 1.1);
    }
    else
    {
      assert!(found.coolant_side_temperature - liquid_side > 59.0);
    }
  }
  // As printed.
  let printed = series(3033.0, 147.0, 43.24, 0.445e-3, 205_900.0, 311.1);
  assert!((printed.coolant_side_temperature - 313.0).abs() < 0.1);
  assert!((printed.gas_side_temperature - 317.1).abs() < 0.1);
}
