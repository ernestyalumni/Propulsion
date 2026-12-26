//! What a chamber of finite width costs: the Mach number at the nozzle
//! entrance, the drop from the injector face to the nozzle stagnation pressure,
//! and the face pressure when the propellants arrive with momentum (note, §4).
//!
//! Momentum balance over the cylinder, as in NASA's finite-area combustor
//! (Gordon & McBride, RP-1311, Eqs. 6.26-6.28). Humble Eqs. 3.169 (p. 124) and
//! 5.37 (p. 221) are the same momentum and area relations; his Eq. 3.175, as
//! scanned, lacks a square.
//! C++ twin: `Propulsion/LiquidRocketEngine/ThrustChamber/FiniteContraction.h`.

use cosmos_numerical::field::RealField;

use super::bisection::bisect;
use super::ThrustChamberError;
use crate::solid_rocket_motor::combustion_products::flow_function;
use crate::solid_rocket_motor::compressible_flow::{
  area_ratio_at_mach, static_to_stagnation_pressure_ratio,
};

/// The subsonic M in (0, 1] with A / A* = `area_ratio`; one for a ratio of one
/// or less. The bracket is [K_0 / area_ratio, 1] with
/// K_0 = (2 / (gamma + 1))^((gamma + 1) / (2 (gamma - 1))), which bounds M from
/// below. Near an area ratio of one, M is known to the square root of the
/// rounding error only.
pub fn subsonic_mach_at_area_ratio<T: RealField>(
  area_ratio: T,
  heat_capacity_ratio: T) -> T
{
  let one = T::one();
  if area_ratio <= one
  {
    return one;
  }
  // K_0 = Gamma / sqrt(gamma).
  let bound = flow_function(heat_capacity_ratio)
    / heat_capacity_ratio.square_root();
  bisect(bound / area_ratio, one, |mach|
    area_ratio_at_mach(mach, heat_capacity_ratio) > area_ratio)
}

/// p_c / p_f: the stagnation pressure after heat release up to Mach `mach` in a
/// constant area, over the pressure where the propellant was injected at rest.
pub fn rayleigh_stagnation_pressure_ratio<T: RealField>(
  mach: T,
  heat_capacity_ratio: T) -> T
{
  T::one()
    / (static_to_stagnation_pressure_ratio(mach, heat_capacity_ratio)
      * (T::one() + heat_capacity_ratio * mach * mach))
}

/// The burnt gas at the end of the cylinder, where the nozzle begins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NozzleEntranceState<T: RealField>
{
  /// In (0, 1].
  pub mach: T,
  /// Static, Pa.
  pub pressure: T,
  /// m/s.
  pub velocity: T,
  /// I = p + rho v^2, Pa. No static pressure in the cylinder exceeds it.
  pub impulse: T,
}

/// State of the gas entering the nozzle, from its stagnation pressure in Pa,
/// c* in m/s, gamma and A_c / A_t >= 1. Isentropic from here to the throat.
pub fn nozzle_entrance_state<T: RealField>(
  chamber_pressure: T,
  characteristic_velocity: T,
  heat_capacity_ratio: T,
  contraction_ratio: T) -> NozzleEntranceState<T>
{
  let one = T::one();
  let two = T::from_f64(2.0);
  let gamma = heat_capacity_ratio;
  let mach = subsonic_mach_at_area_ratio(contraction_ratio, gamma);
  let pressure =
    chamber_pressure * static_to_stagnation_pressure_ratio(mach, gamma);
  // sqrt(R T_c) = Gamma c*.
  let thermal_speed = flow_function(gamma) * characteristic_velocity;
  let temperature_ratio = one + (gamma - one) / two * mach * mach;
  NozzleEntranceState
  {
    mach,
    pressure,
    velocity: mach * (gamma / temperature_ratio).square_root() * thermal_speed,
    impulse: pressure * (one + gamma * mach * mach),
  }
}

/// The pressure p_f at the injector face, Pa, that balances axial momentum over
/// the cylinder: p_f + B sqrt(p_f) = I - G.
///
/// `impulse` I is that of the nozzle entrance, Pa. `gas_momentum_flux` G, Pa,
/// is the axial momentum flow of the gas jets over the chamber area, which does
/// not depend on p_f. `liquid_momentum_coefficient` B, sqrt(Pa), is the same
/// for the liquid jets divided by sqrt(p_f), since their speed grows with it.
pub fn injector_face_pressure<T: RealField>(
  impulse: T,
  gas_momentum_flux: T,
  liquid_momentum_coefficient: T) -> Result<T, ThrustChamberError>
{
  let available = impulse - gas_momentum_flux;
  if !(available > T::zero())
  {
    return Err(ThrustChamberError::InjectionMomentumTooLarge);
  }
  let coefficient = liquid_momentum_coefficient;
  let discriminant = coefficient * coefficient + T::from_f64(4.0) * available;
  let root =
    T::from_f64(2.0) * available / (coefficient + discriminant.square_root());
  Ok(root * root)
}

#[cfg(test)]
mod tests
{
  use super::super::test_support::assert_close;
  use super::*;
  use cosmos_numerical::ode::runge_kutta::classical_4::runge_kutta_4_step;

  /// Specific gas constant of the test gas, J/(kg K), about that of CO + H2O.
  const GAS_CONSTANT: f64 = 380.0;

  fn stagnation_pressure(pressure: f64, mach: f64, gamma: f64) -> f64
  {
    pressure
      * (1.0 + (gamma - 1.0) / 2.0 * mach * mach).powf(gamma / (gamma - 1.0))
  }

  #[test]
  fn the_subsonic_root_inverts_the_area_ratio()
  {
    for gamma in [1.05_f64, 1.14, 1.24, 1.4, 1.66]
    {
      for area_ratio in [1.0001, 1.3, 2.5, 4.0, 20.0, 1.0e6]
      {
        let mach = subsonic_mach_at_area_ratio(area_ratio, gamma);
        assert!(mach > 0.0 && mach < 1.0);
        assert_close(area_ratio_at_mach(mach, gamma), area_ratio, 1.0e-13);
      }
      assert_eq!(subsonic_mach_at_area_ratio(1.0, gamma), 1.0);
    }
    // Wide chamber: incompressible, M -> K_0 / area ratio.
    let bound = flow_function(1.2_f64) / 1.2_f64.sqrt();
    let mach = subsonic_mach_at_area_ratio(1.0e8, 1.2);
    assert_close(mach, bound * 1.0e-8, 1.0e-14);
  }

  /// Mass, momentum, energy and the equation of state solved for the gas at
  /// the nozzle entrance, for a given flow per area, face pressure and total
  /// enthalpy. The library's formula never enters.
  #[test]
  fn the_loss_matches_a_direct_solution_of_the_conservation_laws()
  {
    let face = 3.0e7;
    for gamma in [1.14, 1.24, 1.4]
    {
      let heat = gamma * GAS_CONSTANT / (gamma - 1.0);
      for total_temperature in [900.0, 2500.0, 3700.0]
      {
        for flux in [500.0, 4000.0, 9000.0]
        {
          // p = p_f - G v, T = p v / (G R); the enthalpy rises with v up to the
          // sonic point, so the subsonic root is the first one.
          let pressure = |speed: f64| face - flux * speed;
          let temperature = |speed: f64|
            pressure(speed) * speed / (flux * GAS_CONSTANT);
          let enthalpy = |speed: f64|
            heat * temperature(speed) + speed * speed / 2.0;
          // d(enthalpy)/dv = 0 at the sonic point.
          let sonic_speed = heat * face
            / (2.0 * heat * flux - flux * GAS_CONSTANT);
          let wanted = heat * total_temperature;
          if enthalpy(sonic_speed) <= wanted
          {
            continue; // More heat than the duct can take: thermally choked.
          }
          let speed = bisect(0.0, sonic_speed, |v| enthalpy(v) < wanted);
          let mach = speed / (gamma * GAS_CONSTANT * temperature(speed)).sqrt();
          assert!(mach < 1.0);
          assert_close(
            rayleigh_stagnation_pressure_ratio(mach, gamma),
            stagnation_pressure(pressure(speed), mach, gamma) / face,
            1.0e-12,
          );
        }
      }
    }
  }

  /// The Rayleigh line as a differential equation in x with a prescribed heat
  /// release: dv/dx = q' / (c_p (p - G v) / (G R) + v), dp = -G dv. The end
  /// state must not depend on where the heat is released, and the ratio of
  /// stagnation pressures must be that of the closed form at both ends.
  #[test]
  fn the_loss_does_not_depend_on_where_the_heat_is_released()
  {
    let (gamma, flux) = (1.2, 15_000.0);
    let heat = gamma * GAS_CONSTANT / (gamma - 1.0);
    let (start_pressure, start_temperature, release) = (3.0e7, 700.0, 5.5e6);
    let start_speed = flux * GAS_CONSTANT * start_temperature / start_pressure;
    let impulse = start_pressure + flux * start_speed;
    let early = |x: f64| release * 3.0 * (1.0 - x) * (1.0 - x);
    let late = |x: f64| release * 5.0 * x.powi(4);
    let march = |source: &dyn Fn(f64) -> f64|
    {
      let slope = |x: f64, state: &[f64; 2]|
      {
        let [pressure, speed] = *state;
        let acceleration = source(x)
          / (heat * (pressure - flux * speed) / (flux * GAS_CONSTANT) + speed);
        [-flux * acceleration, acceleration]
      };
      let mut state = [start_pressure, start_speed];
      for i in 0..2000
      {
        let x = i as f64 / 2000.0;
        state = runge_kutta_4_step(&slope, x, &state, 1.0 / 2000.0);
        assert!(state[0] < impulse);
        assert_close(state[0] + flux * state[1], impulse, 1.0e-12);
      }
      state
    };
    let (first, second) = (march(&early), march(&late));
    assert_close(first[0], second[0], 1.0e-9);

    let mach = |state: [f64; 2]|
      state[1] / (gamma * state[0] * state[1] / flux).sqrt();
    let start = [start_pressure, start_speed];
    assert!(mach(first) > 0.7 && mach(first) < 1.0, "{}", mach(first));
    assert_close(
      stagnation_pressure(first[0], mach(first), gamma)
        / stagnation_pressure(start_pressure, mach(start), gamma),
      rayleigh_stagnation_pressure_ratio(mach(first), gamma)
        / rayleigh_stagnation_pressure_ratio(mach(start), gamma),
      1.0e-10,
    );
  }

  /// d ln(p_c / p_f) / dM
  ///   = -gamma M (1 - M^2) / ((1 + (gamma - 1) M^2 / 2)(1 + gamma M^2)):
  /// the pressure falls all the way to M = 1 and is stationary there.
  #[test]
  fn the_loss_grows_with_mach_and_is_stationary_at_one()
  {
    let gamma = 1.2;
    let logarithm = |mach: f64|
      rayleigh_stagnation_pressure_ratio(mach, gamma).ln();
    for mach in [0.1, 0.3, 0.6, 0.9, 1.0]
    {
      let step = 1.0e-5;
      let difference =
        (logarithm(mach + step) - logarithm(mach - step)) / (2.0 * step);
      let slope = -gamma * mach * (1.0 - mach * mach)
        / ((1.0 + 0.1 * mach * mach) * (1.0 + gamma * mach * mach));
      assert!((difference - slope).abs() < 1.0e-9, "{difference} {slope}");
      assert!(slope <= 0.0);
    }
    assert_eq!(rayleigh_stagnation_pressure_ratio(0.0, gamma), 1.0);
    assert_close(
      rayleigh_stagnation_pressure_ratio(1.0, gamma),
      1.1_f64.powf(6.0) / 2.2,
      1.0e-14,
    );
  }

  /// ln(p_c / p_f) = -gamma M^2 / 2 + gamma (3 gamma + 1) M^4 / 8 + O(M^6).
  #[test]
  fn the_loss_of_a_wide_chamber_follows_the_series()
  {
    let gamma = 1.24;
    let remainder = |mach: f64|
    {
      let square = mach * mach;
      let series = -gamma * square / 2.0
        + gamma * (3.0 * gamma + 1.0) * square * square / 8.0;
      rayleigh_stagnation_pressure_ratio(mach, gamma).ln() - series
    };
    let order = (remainder(0.1) / remainder(0.05)).log2();
    assert!((order - 6.0).abs() < 0.05, "observed order {order}");
  }

  #[test]
  fn the_entrance_state_satisfies_mass_energy_and_momentum()
  {
    let (chamber_pressure, c_star, throat) = (3.0e7_f64, 1800.0, 0.036);
    for gamma in [1.14, 1.24, 1.4]
    {
      for contraction in [1.0, 1.5, 2.5, 6.0]
      {
        let state =
          nozzle_entrance_state(chamber_pressure, c_star, gamma, contraction);
        let thermal = (flow_function(gamma) * c_star).powi(2); // R T_c
        let square_speed = state.velocity.powi(2);
        let static_thermal = square_speed / (gamma * state.mach.powi(2));
        let density = state.pressure / static_thermal;
        assert_close(
          density * state.velocity * contraction * throat,
          chamber_pressure * throat / c_star,
          1.0e-12,
        );
        let enthalpy =
          gamma / (gamma - 1.0) * static_thermal + square_speed / 2.0;
        assert_close(enthalpy, gamma / (gamma - 1.0) * thermal, 1.0e-13);
        assert_close(
          state.impulse, state.pressure + density * square_speed, 1.0e-14);
        assert_close(
          chamber_pressure / state.impulse,
          rayleigh_stagnation_pressure_ratio(state.mach, gamma),
          1.0e-14,
        );
      }
    }
  }

  #[test]
  fn the_face_pressure_balances_the_momentum()
  {
    for (impulse, gas, liquid) in
    [
      (3.1e7_f64, 0.0, 0.0),
      (3.1e7, 1.6e6, 0.0),
      (4.9e6, 0.0, 9.0),
      (3.1e7, 9.0e5, 40.0),
      (2.0, 1.9, 1.0e6),
    ]
    {
      let face = injector_face_pressure(impulse, gas, liquid).unwrap();
      assert!(face > 0.0 && face <= impulse);
      assert_close(face + liquid * face.sqrt(), impulse - gas, 1.0e-12);
    }
    assert_eq!(
      injector_face_pressure(3.0e7, 3.0e7, 1.0),
      Err(ThrustChamberError::InjectionMomentumTooLarge)
    );
    assert_eq!(
      injector_face_pressure(f64::NAN, 0.0, 0.0),
      Err(ThrustChamberError::InjectionMomentumTooLarge)
    );
  }

  #[test]
  fn a_nan_is_no_contraction()
  {
    assert!(subsonic_mach_at_area_ratio(f64::NAN, 1.2).is_nan());
    let state = nozzle_entrance_state(1.0e7, 1800.0, 1.2, f64::NAN);
    for value in [state.mach, state.pressure, state.velocity, state.impulse]
    {
      assert!(value.is_nan());
    }
  }

  /// NASA TM-100785 (Gordon & McBride 1988), Table III, as a check only: O2/H2
  /// at A_c / A_t = 1.58 with equilibrium chemistry prints p_inj / p_inf =
  /// 1.0848, p_inj / p_2 = 1.1955 and M = 0.413. Its isentropic exponent at
  /// station 2 is 1.1449.
  #[test]
  fn nasa_finite_area_combustor()
  {
    let gamma = 1.1449_f64;
    let mach = subsonic_mach_at_area_ratio(1.58, gamma);
    assert!((mach - 0.413).abs() < 5.0e-4);
    let rise = 1.0 / rayleigh_stagnation_pressure_ratio(mach, gamma);
    assert!((rise - 1.0848).abs() < 1.0e-4);
    assert!((1.0 + gamma * mach * mach - 1.1955).abs() < 3.0e-4);
  }

  /// How far constant gamma carries: Cantera 3.2.0, ideal-gas equilibrium with
  /// the gri30 species, CH4/O2 at O/F 3.6 and 30 MPa, throat by maximum mass
  /// flux, gives p_f / p_c for A_c / A_t = 1.5, 2, 2.5 and 3.5. The formula
  /// uses the isentropic exponent of the chamber, 1.136.
  #[test]
  fn constant_gamma_is_close_to_equilibrium_methane()
  {
    for (contraction, equilibrium) in
      [(1.5, 1.093844), (2.0, 1.051676), (2.5, 1.032778), (3.5, 1.016600)]
    {
      let mach = subsonic_mach_at_area_ratio(contraction, 1.136);
      let formula = 1.0 / rayleigh_stagnation_pressure_ratio(mach, 1.136);
      assert_close(formula, equilibrium, 2.0e-4);
    }
  }

  /// Sutton 9e Table 3-2 (p. 73), as a check only: thrust reduced by 1.5, 5.0
  /// and 19.5 % for k = 1.2 and A_1 / A_t = 3.5, 2 and 1.
  #[test]
  fn sutton_small_chamber_losses()
  {
    for (contraction, percent) in [(3.5_f64, 1.5), (2.0, 5.0), (1.0, 19.5)]
    {
      let mach = subsonic_mach_at_area_ratio(contraction, 1.2);
      let loss = 100.0 * (1.0 - rayleigh_stagnation_pressure_ratio(mach, 1.2));
      assert!((loss - percent).abs() < 0.25, "{loss} against {percent}");
    }
  }
}
