//! Size and shape of the combustion chamber: throat area from thrust, a
//! cylinder and a cone from the characteristic length L*, the wall the gas
//! wets, and the stay time (note, §2 and §3).
//!
//! L* = V_c / A_t: Sutton 9e Eq. 8-9 (p. 287), Humble Eq. 5.35 (p. 219). Stay
//! time: Sutton Eq. 8-10. The cone volume carries the factor 1/3 that Sutton
//! Eq. 8-8 omits and his own sample design needs.
//! C++ twin: `Propulsion/LiquidRocketEngine/ThrustChamber/ChamberGeometry.h`.

use cosmos_numerical::field::RealField;

use super::{positive, ThrustChamberError};
use crate::solid_rocket_motor::combustion_products::flow_function;

/// A_t = F / (C_F p_c), m^2 (Sutton Eq. 3-31), from the thrust in N, the thrust
/// coefficient at the ambient pressure of that thrust, and the nozzle
/// stagnation pressure in Pa.
pub fn throat_area_for_thrust<T: RealField>(
  thrust: T,
  thrust_coefficient: T,
  chamber_pressure: T) -> Result<T, ThrustChamberError>
{
  positive(thrust, ThrustChamberError::NonPositiveThrust)?;
  positive(
    thrust_coefficient, ThrustChamberError::NonPositiveThrustCoefficient)?;
  positive(chamber_pressure, ThrustChamberError::NonPositivePressure)?;
  Ok(thrust / (thrust_coefficient * chamber_pressure))
}

/// t_s = L* / (Gamma^2 c*), s: burnt gas in the chamber over the flow through
/// it, and also the time constant with which the pressure of an isothermal
/// chamber follows its supply. L* in m, c* in m/s.
pub fn stay_time<T: RealField>(
  characteristic_length: T,
  characteristic_velocity: T,
  heat_capacity_ratio: T) -> T
{
  let gamma_function = flow_function(heat_capacity_ratio);
  characteristic_length
    / (gamma_function * gamma_function * characteristic_velocity)
}

/// A cylinder from the injector face, then a straight cone down to the throat.
/// Corners are sharp: the usual radii would add 2 to 4 % of volume.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChamberGeometry<T: RealField>
{
  throat_radius: T,
  chamber_radius: T,
  convergent_half_angle: T,
  cylinder_length: T,
}

impl<T: RealField> ChamberGeometry<T>
{
  /// Throat area in m^2, contraction ratio A_c / A_t >= 1, half-angle of the
  /// cone in (0, pi/2) rad, and length of the cylinder in m, zero allowed.
  pub fn new(
    throat_area: T,
    contraction_ratio: T,
    convergent_half_angle: T,
    cylinder_length: T) -> Result<Self, ThrustChamberError>
  {
    positive(throat_area, ThrustChamberError::NonPositiveArea)?;
    if !(contraction_ratio >= T::one() && contraction_ratio.is_finite())
    {
      return Err(ThrustChamberError::ContractionRatioBelowOne);
    }
    if !(convergent_half_angle > T::zero()
      && convergent_half_angle < T::pi() / T::from_f64(2.0))
    {
      return Err(ThrustChamberError::ConvergentHalfAngleOutOfRange);
    }
    if !(cylinder_length >= T::zero() && cylinder_length.is_finite())
    {
      return Err(ThrustChamberError::NegativeLength);
    }
    let throat_radius = (throat_area / T::pi()).square_root();
    Ok(Self
    {
      throat_radius,
      chamber_radius: throat_radius * contraction_ratio.square_root(),
      convergent_half_angle,
      cylinder_length,
    })
  }

  /// The chamber whose volume up to the throat is L* A_t. Refused if the cone
  /// alone holds more than that.
  pub fn from_characteristic_length(
    throat_area: T,
    contraction_ratio: T,
    convergent_half_angle: T,
    characteristic_length: T) -> Result<Self, ThrustChamberError>
  {
    let cone = Self::new(
      throat_area, contraction_ratio, convergent_half_angle, T::zero())?;
    positive(
      characteristic_length,
      ThrustChamberError::NonPositiveCharacteristicLength)?;
    let cylinder_length = (characteristic_length * throat_area
      - cone.convergent_volume()) / cone.chamber_area();
    if !(cylinder_length >= T::zero())
    {
      return Err(ThrustChamberError::CharacteristicLengthTooShort);
    }
    Self::new(
      throat_area, contraction_ratio, convergent_half_angle, cylinder_length)
  }

  /// m.
  pub fn throat_radius(&self) -> T { self.throat_radius }
  /// Radius of the cylinder, m.
  pub fn chamber_radius(&self) -> T { self.chamber_radius }
  /// rad.
  pub fn convergent_half_angle(&self) -> T { self.convergent_half_angle }
  /// m.
  pub fn cylinder_length(&self) -> T { self.cylinder_length }

  /// m^2.
  pub fn throat_area(&self) -> T
  {
    T::pi() * self.throat_radius * self.throat_radius
  }

  /// Cross-section of the cylinder, which is also the injector face, m^2.
  pub fn chamber_area(&self) -> T
  {
    T::pi() * self.chamber_radius * self.chamber_radius
  }

  /// A_c / A_t.
  pub fn contraction_ratio(&self) -> T
  {
    let ratio = self.chamber_radius / self.throat_radius;
    ratio * ratio
  }

  /// Axial length of the cone, m.
  pub fn convergent_length(&self) -> T
  {
    (self.chamber_radius - self.throat_radius)
      / self.convergent_half_angle.tangent()
  }

  /// m^3.
  pub fn cylinder_volume(&self) -> T
  {
    self.chamber_area() * self.cylinder_length
  }

  /// (pi l / 3) (r_c^2 + r_c r_t + r_t^2), m^3.
  pub fn convergent_volume(&self) -> T
  {
    T::pi() * self.convergent_length() / T::from_f64(3.0)
      * (self.chamber_radius * self.chamber_radius
        + self.chamber_radius * self.throat_radius
        + self.throat_radius * self.throat_radius)
  }

  /// Volume from the injector face to the throat, m^3.
  pub fn volume(&self) -> T
  {
    self.cylinder_volume() + self.convergent_volume()
  }

  /// L* = V_c / A_t, m.
  pub fn characteristic_length(&self) -> T
  {
    self.volume() / self.throat_area()
  }

  /// Distance from the injector face to the throat, m.
  pub fn length(&self) -> T
  {
    self.cylinder_length + self.convergent_length()
  }

  /// Side wall wetted by hot gas up to the throat, m^2, without the injector
  /// face.
  pub fn wall_area(&self) -> T
  {
    let cylinder =
      T::from_f64(2.0) * T::pi() * self.chamber_radius * self.cylinder_length;
    let cone = T::pi()
      * (self.chamber_radius - self.throat_radius)
      * (self.chamber_radius + self.throat_radius)
      / self.convergent_half_angle.sine();
    cylinder + cone
  }

  /// Inner radius, m, at a distance in m from the injector face; the throat
  /// radius from the throat on.
  pub fn radius_at(&self, distance_from_face: T) -> T
  {
    if distance_from_face <= self.cylinder_length
    {
      return self.chamber_radius;
    }
    let cone = self.chamber_radius
      - (distance_from_face - self.cylinder_length)
        * self.convergent_half_angle.tangent();
    cone.maximum(self.throat_radius)
  }
}

#[cfg(test)]
mod tests
{
  use super::super::test_support::{assert_close, simpson};
  use super::*;
  use crate::solid_rocket_motor::combustion_products::{
    CombustionProducts, UNIVERSAL_GAS_CONSTANT_SI,
  };
  use crate::solid_rocket_motor::compressible_flow::{
    forward_restriction_mass_flow,
  };
  use cosmos_numerical::ode::runge_kutta::classical_4::runge_kutta_4_step;

  const PI: f64 = core::f64::consts::PI;

  /// Volume and side wall of the solid of revolution, by Simpson's rule on
  /// either side of the corner.
  fn integrate(chamber: &ChamberGeometry<f64>) -> (f64, f64)
  {
    let (corner, end) = (chamber.cylinder_length(), chamber.length());
    let radius = |x: f64| chamber.radius_at(x);
    // Meridian length per unit axial length, from two points of the contour.
    let stretch = |from: f64, to: f64|
    {
      let length = to - from;
      if length > 0.0
      {
        (radius(to) - radius(from)).hypot(length) / length
      }
      else
      {
        0.0
      }
    };
    let volume = |from: f64, to: f64|
      simpson(|x| PI * radius(x).powi(2), from, to, 8);
    let wall = |from: f64, to: f64|
      simpson(|x| 2.0 * PI * radius(x) * stretch(from, to), from, to, 8);
    (
      volume(0.0, corner) + volume(corner, end),
      wall(0.0, corner) + wall(corner, end),
    )
  }

  #[test]
  fn volume_and_wall_match_an_integration_of_the_contour()
  {
    for contraction in [1.0, 1.3, 2.5, 4.0, 12.0]
    {
      for angle in [0.35, 0.6262, 1.2]
      {
        let chamber =
          ChamberGeometry::new(5.45e-3, contraction, angle, 0.24).unwrap();
        let (volume, wall) = integrate(&chamber);
        assert_close(chamber.volume(), volume, 1.0e-12);
        assert_close(chamber.wall_area(), wall, 1.0e-12);
        assert_close(chamber.contraction_ratio(), contraction, 1.0e-14);
        assert_close(chamber.throat_area(), 5.45e-3, 1.0e-14);
        let end = chamber.radius_at(chamber.length());
        assert_close(end, chamber.throat_radius(), 1.0e-14);
      }
    }
  }

  /// The limit that Sutton Eq. 8-8 as printed misses by a factor of three.
  #[test]
  fn a_cone_that_barely_contracts_is_a_cylinder()
  {
    let chamber =
      ChamberGeometry::new(0.01_f64, 1.0 + 1.0e-6, 0.5, 0.0).unwrap();
    assert_close(
      chamber.convergent_volume(),
      chamber.chamber_area() * chamber.convergent_length(),
      1.0e-6,
    );
  }

  #[test]
  fn the_characteristic_length_round_trips()
  {
    for contraction in [1.0, 1.7, 3.0, 6.0]
    {
      let chamber = ChamberGeometry::from_characteristic_length(
        0.03, contraction, 0.5236, 1.1).unwrap();
      assert_close(chamber.characteristic_length(), 1.1, 1.0e-14);
      assert_close(
        chamber.volume(),
        chamber.cylinder_volume() + chamber.convergent_volume(), 1.0e-15);
    }
    // Without a contraction L* is the length.
    let pipe = ChamberGeometry::from_characteristic_length(
      0.03, 1.0, 0.5236, 1.1).unwrap();
    assert_close(pipe.length(), 1.1, 1.0e-15);
    assert_eq!(pipe.convergent_length(), 0.0);
  }

  #[test]
  fn a_nan_is_no_place_in_the_chamber()
  {
    let chamber = ChamberGeometry::new(0.01, 3.0, 0.5, 0.2).unwrap();
    assert!(chamber.radius_at(f64::NAN).is_nan());
  }

  #[test]
  fn refuses_chambers_that_cannot_exist()
  {
    use ThrustChamberError::*;
    let make = ChamberGeometry::<f64>::new;
    assert_eq!(make(0.0, 3.0, 0.5, 0.1), Err(NonPositiveArea));
    assert_eq!(make(0.03, 0.99, 0.5, 0.1), Err(ContractionRatioBelowOne));
    assert_eq!(make(0.03, f64::NAN, 0.5, 0.1), Err(ContractionRatioBelowOne));
    assert_eq!(make(0.03, 3.0, 0.0, 0.1), Err(ConvergentHalfAngleOutOfRange));
    // 30 degrees given as 30 rad, a flat step, and a cone that opens.
    for angle in [30.0, core::f64::consts::FRAC_PI_2, 2.0]
    {
      assert_eq!(
        make(0.03, 3.0, angle, 0.1), Err(ConvergentHalfAngleOutOfRange));
    }
    assert!(make(0.03, 3.0, 1.55, 0.1).is_ok());
    assert_eq!(make(0.03, 3.0, 0.5, -0.1), Err(NegativeLength));
    // The cone of a large contraction at a flat angle already exceeds L* A_t.
    assert_eq!(
      ChamberGeometry::from_characteristic_length(0.03, 6.0, 0.2, 1.0),
      Err(CharacteristicLengthTooShort)
    );
    assert_eq!(
      ChamberGeometry::from_characteristic_length(0.03, 3.0, 0.5, 0.0),
      Err(NonPositiveCharacteristicLength)
    );
    // L* A_t does not fit a double: no chamber of infinite length.
    assert_eq!(
      ChamberGeometry::from_characteristic_length(4.0, 3.0, 0.5, f64::MAX),
      Err(NegativeLength)
    );
    assert_eq!(throat_area_for_thrust(0.0, 1.9, 5.0e6), Err(NonPositiveThrust));
    assert_eq!(
      throat_area_for_thrust(5.0e4, -1.0, 5.0e6),
      Err(NonPositiveThrustCoefficient)
    );
    assert_eq!(
      throat_area_for_thrust(5.0e4, 1.9, f64::NAN), Err(NonPositivePressure));
  }

  /// t_s is the burnt gas in the chamber over the flow the throat passes.
  #[test]
  fn the_stay_time_is_inventory_over_flow()
  {
    let (c_star, gamma, pressure) = (1800.0, 1.14, 3.0e7);
    let (throat, length) = (0.036, 1.05);
    // The temperature is arbitrary: only R T_c = (Gamma c*)^2 matters.
    for temperature in [2000.0, 3700.0]
    {
      let gas = CombustionProducts::from_characteristic_velocity(
        c_star, temperature, gamma, UNIVERSAL_GAS_CONSTANT_SI).unwrap();
      let inventory = gas.density_at(pressure) * length * throat;
      let flow =
        forward_restriction_mass_flow(&gas, throat, pressure, temperature, 0.0);
      assert_close(stay_time(length, c_star, gamma), inventory / flow, 1.0e-13);
    }
  }

  /// Cut the supply and keep the gas isothermal: in one stay time the chamber
  /// loses the factor e. Integrated with RK4 on the mass of gas.
  #[test]
  fn an_isothermal_blow_down_decays_by_e_in_one_stay_time()
  {
    let (c_star, gamma, temperature) = (1800.0, 1.14, 3700.0);
    let chamber = ChamberGeometry::from_characteristic_length(
      0.036, 2.5, 0.5236, 1.05).unwrap();
    let gas = CombustionProducts::from_characteristic_velocity(
      c_star, temperature, gamma, UNIVERSAL_GAS_CONSTANT_SI).unwrap();
    let thermal = gas.specific_gas_constant() * temperature;
    let outflow = |_: f64, mass: &[f64; 1]|
    {
      let pressure = mass[0] * thermal / chamber.volume();
      [-forward_restriction_mass_flow(
        &gas, chamber.throat_area(), pressure, temperature, 0.0)]
    };
    let step = stay_time(1.05, c_star, gamma) / 200.0;
    let start = gas.density_at(3.0e7) * chamber.volume();
    let mut mass = [start];
    for i in 0..200
    {
      mass = runge_kutta_4_step(&outflow, step * i as f64, &mass, step);
    }
    assert_close(mass[0] / start, (-1.0_f64).exp(), 1.0e-10);
  }

  /// Sutton 9e §8.9, as a check only: 50 kN, C_F 1.90, 4.826 MPa, L* 1.1 m,
  /// D_c = 2 D_t. The book prints A_t = 54.53 cm^2 and a chamber 29.9 cm long.
  /// A cone of 35.88 degrees gives that length; with the cone volume as Eq. 8-8
  /// prints it no cone does, because the total would fall below 27.5 cm.
  #[test]
  fn sutton_sample_chamber()
  {
    let throat = throat_area_for_thrust(50_000.0, 1.90, 4.826e6).unwrap();
    assert_close(throat * 1.0e4, 54.53, 1.0e-4);
    let chamber = ChamberGeometry::from_characteristic_length(
      throat, 4.0, 35.88_f64.to_radians(), 1.1).unwrap();
    assert_close(chamber.length(), 0.299, 1.0e-4);

    let all_cylinder = 1.1 * throat / chamber.chamber_area();
    assert_close(all_cylinder, 0.275, 1.0e-12);
    let printed_cone_volume = 3.0 * chamber.convergent_volume();
    let printed_total = chamber.convergent_length()
      + (1.1 * throat - printed_cone_volume) / chamber.chamber_area();
    assert!(printed_total < all_cylinder);
  }
}
