//! Elastic stresses in a chamber wall: hoop stress of the shell, thermal stress
//! across a heated wall, and the combined state of the thin wall between two
//! ribs of a cooling channel (note, §8). Tension is positive.
//!
//! Hoop stress: Humble Eqs. 5.42-5.44 (pp. 227-229). Clamped ligament and
//! thermal bending: Porowski et al., NASA CR-165585, Eqs. 19 and 25. Sutton 9e
//! Eq. 8-12 (p. 298), as scanned, is four times the thermal stress derived
//! here.
//! C++ twin: `Propulsion/LiquidRocketEngine/ThrustChamber/WallStress.h`.
//!
//! A negative margin under heat means that the surface yields and then works in
//! fatigue. This module finds where the elastic range ends, not the life.

use cosmos_numerical::field::RealField;

use super::material_strength::TemperatureDependentStrength;
use super::{positive, ThrustChamberError};

/// p r / t, Pa: the hoop stress averaged over the thickness of a cylinder of
/// inner radius r, exact by statics. Pressure difference in Pa, lengths in m.
pub fn mean_hoop_stress<T: RealField>(
  pressure_difference: T,
  inner_radius: T,
  thickness: T) -> T
{
  pressure_difference * inner_radius / thickness
}

/// Lame's hoop stress at the inner surface, Pa, where it is largest:
/// p (b^2 + r^2) / (b^2 - r^2) with b = r + t.
pub fn inner_surface_hoop_stress<T: RealField>(
  pressure_difference: T,
  inner_radius: T,
  thickness: T) -> T
{
  let two = T::from_f64(2.0);
  let square_difference = thickness * (two * inner_radius + thickness);
  pressure_difference
    * (T::one() + two * inner_radius * inner_radius / square_difference)
}

/// The thickness, m, at which the mean hoop stress equals `allowable_stress`,
/// Pa. Put factors of safety into the allowable stress.
pub fn shell_thickness<T: RealField>(
  pressure_difference: T,
  inner_radius: T,
  allowable_stress: T) -> T
{
  pressure_difference * inner_radius / allowable_stress
}

/// Isotropic elastic constants and conductivity, taken as constant over the
/// wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WallMaterial<T: RealField>
{
  elastic_modulus: T,
  thermal_expansion_coefficient: T,
  poisson_ratio: T,
  thermal_conductivity: T,
}

impl<T: RealField> WallMaterial<T>
{
  /// Young's modulus in Pa, linear expansion coefficient in 1/K, Poisson's
  /// ratio in (-1, 1/2), thermal conductivity in W/(m K).
  pub fn new(
    elastic_modulus: T,
    thermal_expansion_coefficient: T,
    poisson_ratio: T,
    thermal_conductivity: T) -> Result<Self, ThrustChamberError>
  {
    positive(elastic_modulus, ThrustChamberError::NonPositiveElasticModulus)?;
    if !(thermal_expansion_coefficient >= T::zero()
      && thermal_expansion_coefficient.is_finite())
    {
      return Err(ThrustChamberError::NegativeThermalExpansion);
    }
    if !(poisson_ratio > -T::one() && poisson_ratio < T::from_f64(0.5))
    {
      return Err(ThrustChamberError::PoissonRatioOutOfRange);
    }
    positive(
      thermal_conductivity,
      ThrustChamberError::NonPositiveThermalConductivity)?;
    Ok(Self
    {
      elastic_modulus,
      thermal_expansion_coefficient,
      poisson_ratio,
      thermal_conductivity,
    })
  }

  /// Young's modulus, Pa.
  pub fn elastic_modulus(&self) -> T { self.elastic_modulus }
  /// Linear, 1/K.
  pub fn thermal_expansion_coefficient(&self) -> T
  {
    self.thermal_expansion_coefficient
  }
  /// In (-1, 1/2).
  pub fn poisson_ratio(&self) -> T { self.poisson_ratio }
  /// W/(m K).
  pub fn thermal_conductivity(&self) -> T { self.thermal_conductivity }

  /// q t / k, K: the drop across a wall of `thickness`, m, that conducts
  /// `heat_flux`, W/m^2.
  pub fn temperature_drop(&self, heat_flux: T, thickness: T) -> T
  {
    heat_flux * thickness / self.thermal_conductivity
  }

  /// E alpha dT / (2 (1 - nu)), Pa, for a drop in K across a wall that cannot
  /// bend but may expand as a whole: compression on the hot side, the same
  /// tension on the cold side, along and around the chamber alike.
  pub fn thermal_bending_stress(&self, temperature_drop: T) -> T
  {
    self.elastic_modulus * self.thermal_expansion_coefficient * temperature_drop
      / (T::from_f64(2.0) * (T::one() - self.poisson_ratio))
  }

  /// -E alpha dT / (1 - nu), Pa, uniform over a wall whose mean temperature
  /// exceeds by dT, K, that of a stiff jacket it is bonded to. Usually far
  /// beyond yield; it is not part of [`ChannelWall::minimum_margin`].
  pub fn restrained_membrane_stress(&self, mean_temperature_excess: T) -> T
  {
    -(self.elastic_modulus * self.thermal_expansion_coefficient
      * mean_temperature_excess / (T::one() - self.poisson_ratio))
  }
}

/// Stress at a point of the wall, tension positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WallStress<T: RealField>
{
  /// Around the chamber, Pa.
  pub hoop: T,
  /// Along the chamber, Pa.
  pub axial: T,
  /// Through the wall, Pa; minus the pressure at a wetted surface.
  pub normal: T,
  /// In the plane of the first and the third, Pa.
  pub shear: T,
}

impl<T: RealField> WallStress<T>
{
  /// Von Mises' effective stress, Pa.
  pub fn effective(&self) -> T
  {
    let first = self.hoop - self.axial;
    let second = self.axial - self.normal;
    let third = self.normal - self.hoop;
    ((first * first + second * second + third * third) / T::from_f64(2.0)
      + T::from_f64(3.0) * self.shear * self.shear).square_root()
  }
}

/// Pressures on the two faces of a coolant-channel wall and the temperatures of
/// the faces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelWallLoad<T: RealField>
{
  coolant_pressure: T,
  gas_pressure: T,
  gas_side_temperature: T,
  coolant_side_temperature: T,
}

impl<T: RealField> ChannelWallLoad<T>
{
  /// Absolute pressures in Pa, with any load factor already applied, and
  /// surface temperatures in K.
  pub fn new(
    coolant_pressure: T,
    gas_pressure: T,
    gas_side_temperature: T,
    coolant_side_temperature: T) -> Result<Self, ThrustChamberError>
  {
    use ThrustChamberError::{NonPositivePressure, NonPositiveTemperature};
    Ok(Self
    {
      coolant_pressure: positive(coolant_pressure, NonPositivePressure)?,
      gas_pressure: positive(gas_pressure, NonPositivePressure)?,
      gas_side_temperature:
        positive(gas_side_temperature, NonPositiveTemperature)?,
      coolant_side_temperature:
        positive(coolant_side_temperature, NonPositiveTemperature)?,
    })
  }

  /// Pa.
  pub fn coolant_pressure(&self) -> T { self.coolant_pressure }
  /// Pa.
  pub fn gas_pressure(&self) -> T { self.gas_pressure }
  /// K.
  pub fn gas_side_temperature(&self) -> T { self.gas_side_temperature }
  /// K.
  pub fn coolant_side_temperature(&self) -> T { self.coolant_side_temperature }

  /// Coolant minus gas, Pa: positive when it pushes the wall into the chamber.
  pub fn net_pressure(&self) -> T
  {
    self.coolant_pressure - self.gas_pressure
  }
}

/// The five points of the wall where its stress can be largest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelWallStress<T: RealField>
{
  /// Next to a rib, on the hot surface.
  pub rib_root_gas_side: WallStress<T>,
  /// Next to a rib, on the wetted surface.
  pub rib_root_coolant_side: WallStress<T>,
  /// Next to a rib, halfway through the thickness, where the shear stress
  /// peaks.
  pub rib_root_middle: WallStress<T>,
  /// Halfway between two ribs, on the hot surface.
  pub mid_channel_gas_side: WallStress<T>,
  /// Halfway between two ribs, on the wetted surface.
  pub mid_channel_coolant_side: WallStress<T>,
}

/// The wall between hot gas and a coolant channel: a strip that spans from rib
/// to rib.
///
/// It bends under the net pressure and carries the heat. The uniform stress
/// that the rest of the chamber puts into the wall is not in here: its share of
/// the hoop force p_gas r_i + p_coolant h, and what a cold jacket imposes
/// (note, §8.2 and §8.3). Who knows the jacket adds it to `hoop` and `axial` of
/// each point before asking for [`WallStress::effective`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelWall<T: RealField>
{
  channel_width: T,
  thickness: T,
  rib_restraint: T,
}

impl<T: RealField> ChannelWall<T>
{
  /// Clear width of the channel and thickness of the wall in m, and the rib
  /// restraint in [0, 1]: the bending moment at the rib over that of a
  /// perfectly clamped strip. One is safe for the rib root, not for
  /// mid-channel. The finite-element table in the note runs from 0.53 to 0.88
  /// for walls of 0.15 and ribs of 0.25 channel widths and more.
  pub fn new(
    channel_width: T,
    thickness: T,
    rib_restraint: T) -> Result<Self, ThrustChamberError>
  {
    positive(channel_width, ThrustChamberError::NonPositiveLength)?;
    positive(thickness, ThrustChamberError::NonPositiveLength)?;
    if !(rib_restraint >= T::zero() && rib_restraint <= T::one())
    {
      return Err(ThrustChamberError::RibRestraintOutOfRange);
    }
    Ok(Self { channel_width, thickness, rib_restraint })
  }

  /// m.
  pub fn channel_width(&self) -> T { self.channel_width }
  /// m.
  pub fn thickness(&self) -> T { self.thickness }
  /// kappa in [0, 1]: 1 for clamped edges, 0 for hinged ones.
  pub fn rib_restraint(&self) -> T { self.rib_restraint }

  /// kappa p w^2 / (2 t^2), Pa: tension on the coolant side of the rib root
  /// under a net pressure in Pa toward the gas.
  pub fn rib_root_bending_stress(&self, net_pressure: T) -> T
  {
    let slenderness = self.channel_width / self.thickness;
    self.rib_restraint * net_pressure * slenderness * slenderness
      / T::from_f64(2.0)
  }

  /// (3 - 2 kappa) p w^2 / (4 t^2), Pa: tension on the gas side at mid-channel.
  pub fn mid_channel_bending_stress(&self, net_pressure: T) -> T
  {
    let slenderness = self.channel_width / self.thickness;
    (T::from_f64(3.0) - T::from_f64(2.0) * self.rib_restraint)
      * net_pressure * slenderness * slenderness / T::from_f64(4.0)
  }

  /// 3 p w / (4 t), Pa: the peak of the parabolic shear stress at the rib root.
  pub fn rib_root_shear_stress(&self, net_pressure: T) -> T
  {
    T::from_f64(3.0) * net_pressure * self.channel_width
      / (T::from_f64(4.0) * self.thickness)
  }

  /// Pressure bending and the thermal stress of the drop across the wall, at
  /// the five critical points.
  pub fn stress(
    &self,
    material: &WallMaterial<T>,
    load: &ChannelWallLoad<T>) -> ChannelWallStress<T>
  {
    let thermal = material.thermal_bending_stress(
      load.gas_side_temperature - load.coolant_side_temperature);
    let net_pressure = load.net_pressure();
    let root = self.rib_root_bending_stress(net_pressure);
    let middle = self.mid_channel_bending_stress(net_pressure);
    let mean_pressure =
      (load.gas_pressure + load.coolant_pressure) / T::from_f64(2.0);
    // Bending stress `bending` around the chamber drags nu times itself along
    // it, because the strip cannot contract lengthwise.
    let surface = |bending: T, thermal: T, pressure: T| WallStress
    {
      hoop: bending + thermal,
      axial: material.poisson_ratio * bending + thermal,
      normal: -pressure,
      shear: T::zero(),
    };
    ChannelWallStress
    {
      rib_root_gas_side: surface(-root, -thermal, load.gas_pressure),
      rib_root_coolant_side: surface(root, thermal, load.coolant_pressure),
      rib_root_middle: WallStress
      {
        hoop: T::zero(),
        axial: T::zero(),
        normal: -mean_pressure,
        shear: self.rib_root_shear_stress(net_pressure),
      },
      mid_channel_gas_side: surface(middle, -thermal, load.gas_pressure),
      mid_channel_coolant_side:
        surface(-middle, thermal, load.coolant_pressure),
    }
  }

  /// The least margin of safety over the five points, each at its own
  /// temperature: that of one channel under its own pressure and heat, without
  /// the hoop force of the chamber. An error if one of the temperatures is
  /// outside the data.
  pub fn minimum_margin(
    &self,
    material: &WallMaterial<T>,
    load: &ChannelWallLoad<T>,
    strength: &TemperatureDependentStrength<T>) -> Result<T, ThrustChamberError>
  {
    let stress = self.stress(material, load);
    let gas_side = load.gas_side_temperature;
    let coolant_side = load.coolant_side_temperature;
    let mean = (gas_side + coolant_side) / T::from_f64(2.0);
    let mut least =
      strength.margin(gas_side, stress.rib_root_gas_side.effective())?;
    for (temperature, point) in
    [
      (coolant_side, stress.rib_root_coolant_side),
      (mean, stress.rib_root_middle),
      (gas_side, stress.mid_channel_gas_side),
      (coolant_side, stress.mid_channel_coolant_side),
    ]
    {
      least = least.minimum(strength.margin(temperature, point.effective())?);
    }
    Ok(least)
  }
}

#[cfg(test)]
mod tests
{
  use super::super::material_strength::StrengthPoint;
  use super::super::test_support::{assert_close, simpson};
  use super::*;
  use cosmos_numerical::ode::runge_kutta::classical_4::runge_kutta_4_step;

  const PSI: f64 = 6894.757293168;
  const INCH: f64 = 0.0254;

  /// Round numbers for a copper alloy; not the data of one.
  fn copper() -> WallMaterial<f64>
  {
    WallMaterial::new(1.1e11, 17.0e-6, 0.33, 310.0).unwrap()
  }

  /// 0.2 % yield of HIPed and brazed GRCop-84, NASA/TM-2012-217108, Eq. 6b
  /// (p. 27): 148.7 + 0.077 T - 1.74e-4 T^2 MPa, at the five temperatures of
  /// the tests behind it (25, 200, 400, 600 and 800 degrees Celsius).
  fn grcop_84() -> TemperatureDependentStrength<f64>
  {
    let megapascals = |t: f64| 148.7 + 0.077 * t - 1.74e-4 * t * t;
    let points = [298.0, 473.0, 673.0, 873.0, 1073.0]
      .map(|temperature| StrengthPoint
      {
        temperature,
        strength: 1.0e6 * megapascals(temperature),
      });
    TemperatureDependentStrength::new(points.to_vec()).unwrap()
  }

  fn points(stress: &ChannelWallStress<f64>) -> [WallStress<f64>; 5]
  {
    [
      stress.rib_root_gas_side,
      stress.rib_root_coolant_side,
      stress.rib_root_middle,
      stress.mid_channel_gas_side,
      stress.mid_channel_coolant_side,
    ]
  }

  // ------------------------------------------------------------ hoop stress

  /// Half a ring in equilibrium: the pressure on its inner surface, projected,
  /// against the integral of Lame's stress over the two cuts.
  #[test]
  fn hoop_stress_balances_the_pressure_on_half_a_ring()
  {
    for thickness in [1.0e-3, 0.02, 0.3]
    {
      let (pressure, inner) = (3.1e7, 0.17);
      let outer = inner + thickness;
      let lame = |radius: f64| pressure * inner * inner
        / (outer * outer - inner * inner)
        * (1.0 + outer * outer / (radius * radius));
      let push = simpson(
        |angle: f64| pressure * inner * angle.sin(),
        0.0,
        core::f64::consts::PI,
        200,
      );
      let pull = 2.0 * simpson(lame, inner, outer, 400);
      assert_close(pull, push, 1.0e-8);
      let mean = mean_hoop_stress(pressure, inner, thickness);
      let peak = inner_surface_hoop_stress(pressure, inner, thickness);
      assert_close(2.0 * mean * thickness, push, 1.0e-8);
      assert_close(peak, lame(inner), 1.0e-13);
      assert!(peak > mean);
    }
    // Thin wall: the peak exceeds the mean by t / (2 r).
    let excess = |ratio: f64| inner_surface_hoop_stress(1.0, 1.0, ratio)
      / mean_hoop_stress(1.0, 1.0, ratio) - 1.0;
    assert_close(excess(1.0e-4), 0.5e-4, 1.0e-3);
  }

  /// Sutton 9e §8.9, as a check only: the band that holds 3 in of a 6.87 in
  /// chamber at 700 psi, 50 % surge and a factor of 1.3, in steel of
  /// 120 000 psi, has a cross-section of 0.117 in^2.
  #[test]
  fn sutton_reinforcing_band()
  {
    let (pressure, radius) = (700.0 * 1.5 * 1.3 * PSI, 6.87 / 2.0 * INCH);
    let thickness = shell_thickness(pressure, radius, 120_000.0 * PSI);
    assert_close(thickness * 3.0 * INCH / (INCH * INCH), 0.117, 3.0e-3);
    assert_close(
      mean_hoop_stress(pressure, radius, thickness), 120_000.0 * PSI, 1.0e-14);
  }

  // --------------------------------------------------------- thermal stress

  /// The steady temperature from finite volumes with a heat flux on one face
  /// and a fixed temperature on the other; then the common in-plane strain from
  /// the condition of no net force; then Hooke's law at the faces.
  #[test]
  fn thermal_stress_follows_from_conduction_and_no_net_force()
  {
    const CELLS: usize = 64;
    let material = copper();
    let (flux, thickness, cold_face) = (1.0e8, 0.7e-3, 450.0);
    let conductivity = material.thermal_conductivity();
    let cell = thickness / CELLS as f64;
    // Unknown cell temperatures, hot side first. Conductance between centres is
    // k / cell, and 2 k / cell from the last centre to the cold face.
    let inner = conductivity / cell;
    let mut diagonal = [2.0 * inner; CELLS];
    diagonal[0] = inner;
    diagonal[CELLS - 1] = inner + 2.0 * inner;
    let mut source = [0.0; CELLS];
    source[0] = flux;
    source[CELLS - 1] = 2.0 * inner * cold_face;
    // Gaussian elimination of a tridiagonal system with off-diagonals -inner.
    for i in 1..CELLS
    {
      let factor = -inner / diagonal[i - 1];
      diagonal[i] -= factor * -inner;
      source[i] -= factor * source[i - 1];
    }
    let mut temperature = [0.0; CELLS];
    temperature[CELLS - 1] = source[CELLS - 1] / diagonal[CELLS - 1];
    for i in (0..CELLS - 1).rev()
    {
      temperature[i] = (source[i] + inner * temperature[i + 1]) / diagonal[i];
    }
    let hot_face = temperature[0] + flux * cell / (2.0 * conductivity);
    assert_close(
      hot_face - cold_face,
      material.temperature_drop(flux, thickness),
      1.0e-10,
    );

    let expansion = material.thermal_expansion_coefficient();
    let strain = expansion * temperature.iter().sum::<f64>() / CELLS as f64;
    let stress = |t: f64| material.elastic_modulus() * (strain - expansion * t)
      / (1.0 - material.poisson_ratio());
    let formula = material.thermal_bending_stress(hot_face - cold_face);
    assert_close(stress(hot_face), -formula, 1.0e-9);
    assert_close(stress(cold_face), formula, 1.0e-9);
    let force: f64 = temperature.iter().map(|&t| stress(t) * cell).sum();
    assert!(force.abs() < 1.0e-9 * formula * thickness);

    // Held at the length of its cold face, the wall has no stress there and
    // twice the stress at the hot face. Sutton Eq. 8-12 gives four times.
    let mean_excess = (hot_face - cold_face) / 2.0;
    let bonded = material.restrained_membrane_stress(mean_excess);
    assert!((stress(cold_face) + bonded).abs() < 1.0e-9 * formula);
    assert_close(stress(hot_face) + bonded, -2.0 * formula, 1.0e-9);
  }

  // ------------------------------------------- strip between two ribs

  /// D u'''' = p for the deflection u toward the gas, integrated by RK4 from
  /// the rib to mid-channel (exact for this nilpotent system). The rib turns
  /// elastically, M(0) = -k u'(0); symmetry sets u' and the shear to zero at
  /// mid-channel. Returns the moments (rib root, mid-channel).
  fn strip_moments(
    width: f64,
    pressure: f64,
    stiffness: f64,
    rib_stiffness: f64) -> (f64, f64)
  {
    // State: slope, moment, shear. u'' = -M / D, M' = Q, Q' = -p.
    let march = |slope: f64|
    {
      let mut state = [slope, -rib_stiffness * slope, pressure * width / 2.0];
      let derivative =
        |_: f64, y: &[f64; 3]| [-y[1] / stiffness, y[2], -pressure];
      let step = width / 2.0 / 8.0;
      for i in 0..8
      {
        state = runge_kutta_4_step(&derivative, i as f64 * step, &state, step);
      }
      state
    };
    // The end slope is linear in the slope at the rib.
    let (zero, one) = (march(0.0)[0], march(1.0)[0]);
    let slope = -zero / (one - zero);
    (-rib_stiffness * slope, march(slope)[1])
  }

  /// kappa = 1 / (1 + 2 D / (k w)) for a rib of rotational stiffness k.
  #[test]
  fn bending_stresses_match_the_strip_equation_for_any_restraint()
  {
    let material = copper();
    let (width, thickness, pressure) = (1.0e-3, 0.7e-3_f64, 9.0e6);
    let stiffness = material.elastic_modulus() * thickness.powi(3)
      / (12.0 * (1.0 - material.poisson_ratio().powi(2)));
    for relative in [1.0e-6, 0.3, 2.0, 40.0, 1.0e6]
    {
      let rib_stiffness = relative * stiffness / width;
      let (root, middle) =
        strip_moments(width, pressure, stiffness, rib_stiffness);
      let restraint = 1.0 / (1.0 + 2.0 / relative);
      let wall = ChannelWall::new(width, thickness, restraint).unwrap();
      // Section modulus t^2 / 6; the root bends the other way.
      let modulus = thickness * thickness / 6.0;
      let scale = pressure * width * width / 8.0 / modulus;
      let error = wall.rib_root_bending_stress(pressure) + root / modulus;
      assert!(error.abs() < 1.0e-9 * scale);
      assert_close(
        wall.mid_channel_bending_stress(pressure), middle / modulus, 1.0e-9);
    }
    let clamped = ChannelWall::new(width, thickness, 1.0).unwrap();
    let hinged = ChannelWall::new(width, thickness, 0.0).unwrap();
    assert_close(
      clamped.rib_root_bending_stress(pressure),
      2.0 * clamped.mid_channel_bending_stress(pressure),
      1.0e-15,
    );
    assert_eq!(hinged.rib_root_bending_stress(pressure), 0.0);
  }

  /// What the stress field must carry whatever the restraint and the heat: no
  /// net hoop force, and a moment that changes by p w^2 / 8 from the rib to
  /// mid-channel.
  #[test]
  fn the_stress_field_is_in_equilibrium()
  {
    let (width, thickness) = (1.2e-3, 0.8e-3);
    for restraint in [0.0, 0.57, 1.0]
    {
      for (coolant, gas) in [(4.2e7, 3.0e7), (2.0e6, 3.0e7)]
      {
        let load = ChannelWallLoad::new(coolant, gas, 800.0, 450.0).unwrap();
        let stress = ChannelWall::new(width, thickness, restraint)
          .unwrap()
          .stress(&copper(), &load);
        let scale = stress.rib_root_gas_side.hoop.abs();
        for (gas_side, coolant_side) in
        [
          (stress.rib_root_gas_side, stress.rib_root_coolant_side),
          (stress.mid_channel_gas_side, stress.mid_channel_coolant_side),
        ]
        {
          let hoop = gas_side.hoop + coolant_side.hoop;
          let axial = gas_side.axial + coolant_side.axial;
          assert!(hoop.abs() < 1.0e-14 * scale);
          assert!(axial.abs() < 1.0e-14 * scale);
          assert_eq!(gas_side.normal, -gas);
          assert_eq!(coolant_side.normal, -coolant);
          // A fluid at rest does not shear the surface.
          assert_eq!((gas_side.shear, coolant_side.shear), (0.0, 0.0));
        }
        // The pressure passes through the wall from one value to the other, and
        // halfway neither bending nor heat pulls.
        let centre = stress.rib_root_middle;
        assert_eq!(centre.normal, -(gas + coolant) / 2.0);
        assert_eq!((centre.hoop, centre.axial), (0.0, 0.0));
        // Moment about the middle, positive when the gas side is in tension.
        let moment = |gas_side: WallStress<f64>, coolant_side: WallStress<f64>|
          (gas_side.hoop - coolant_side.hoop) / 2.0
            * thickness * thickness / 6.0;
        let change =
          moment(stress.mid_channel_gas_side, stress.mid_channel_coolant_side)
            - moment(stress.rib_root_gas_side, stress.rib_root_coolant_side);
        assert_close(change, (coolant - gas) * width * width / 8.0, 1.0e-12);
        // The parabolic shear stress carries half the pressure on the span.
        let peak = stress.rib_root_middle.shear;
        let shear_force = simpson(
          |y: f64| peak * (1.0 - (2.0 * y / thickness).powi(2)),
          -thickness / 2.0, thickness / 2.0, 1);
        assert_close(shear_force, (coolant - gas) * width / 2.0, 1.0e-14);
      }
    }
  }

  /// Heat compresses the hot side; so does the coolant pressure at the rib.
  #[test]
  fn heat_and_pressure_add_at_the_rib_and_oppose_at_mid_channel()
  {
    let wall = ChannelWall::new(1.0e-3, 0.7e-3, 1.0).unwrap();
    let stress = |coolant: f64, hot: f64| wall.stress(
      &copper(), &ChannelWallLoad::new(coolant, 3.0e7, hot, 450.0).unwrap());
    let pressure_only = stress(4.0e7, 450.0);
    let heat_only = stress(3.0e7, 650.0);
    let both = stress(4.0e7, 650.0);
    assert!(pressure_only.rib_root_gas_side.hoop < 0.0);
    assert!(heat_only.rib_root_gas_side.hoop < 0.0);
    assert!(pressure_only.mid_channel_gas_side.hoop > 0.0);
    assert!(heat_only.mid_channel_gas_side.hoop < 0.0);
    // Linear: the loads superpose.
    assert_close(
      both.rib_root_gas_side.hoop,
      pressure_only.rib_root_gas_side.hoop + heat_only.rib_root_gas_side.hoop,
      1.0e-14,
    );
    // Clamped ribs: the worst surface point is at the rib root.
    let [root_gas, root_coolant, _, middle_gas, middle_coolant] =
      points(&both).map(|point| point.effective());
    let root = root_gas.max(root_coolant);
    assert!(root > middle_gas && root > middle_coolant);
  }

  /// NASA CR-165585 (Porowski et al.), Appendix A, as a check only: 547 psi on
  /// a clamped ligament 0.0664 in wide and 0.035 in thick, yield 9000 psi. The
  /// moment at the rib is 0.0729 of the plastic moment S t^2 / 4. For
  /// E = 17e6 psi, alpha = 9.5e-6 / F, 200 F and nu = 0.3 the thermal stress
  /// gives the report's plastic strain sigma^2 / (3 E S) = 0.00116.
  #[test]
  fn nasa_ligament()
  {
    let wall = ChannelWall::new(0.0664 * INCH, 0.035 * INCH, 1.0).unwrap();
    // Root stress over yield is M / (S t^2 / 6), two thirds of M / (S t^2 / 4).
    let root = wall.rib_root_bending_stress(547.0 * PSI) / (9000.0 * PSI);
    assert_close(root * 2.0 / 3.0, 0.0729, 1.0e-3);

    let material =
      WallMaterial::new(17.0e6 * PSI, 9.5e-6 * 1.8, 0.3, 300.0).unwrap();
    let thermal = material.thermal_bending_stress(200.0 / 1.8);
    let strain = thermal * thermal / (3.0 * 17.0e6 * PSI * 9000.0 * PSI);
    assert_close(strain, 0.00116, 1.0e-3);
  }

  // ------------------------------------------------- effective stress, margin

  #[test]
  fn the_effective_stress_has_the_invariances_of_distortion_energy()
  {
    let stress =
      WallStress { hoop: -2.1e8, axial: 0.7e8, normal: -3.0e7, shear: 4.0e7 };
    for shift in [-5.0e7, 3.0e8]
    {
      let shifted = WallStress
      {
        hoop: stress.hoop + shift,
        axial: stress.axial + shift,
        normal: stress.normal + shift,
        ..stress
      };
      assert_close(shifted.effective(), stress.effective(), 1.0e-14);
    }
    let zero = WallStress { hoop: 0.0, axial: 0.0, normal: 0.0, shear: 0.0 };
    for value in [2.0e8, -2.0e8]
    {
      for uniaxial in
      [
        WallStress { hoop: value, ..zero },
        WallStress { axial: value, ..zero },
        WallStress { normal: value, ..zero },
      ]
      {
        assert_close(uniaxial.effective(), 2.0e8, 1.0e-15);
      }
      let shear = WallStress { shear: value, ..zero };
      assert_close(shear.effective(), 2.0e8 * 3.0_f64.sqrt(), 1.0e-15);
    }
    // Shear in the hoop-normal plane is a rotated pair of principal stresses.
    let shear = WallStress { shear: 1.0e8, ..zero };
    let principal = WallStress { hoop: 1.0e8, normal: -1.0e8, ..zero };
    assert_close(shear.effective(), principal.effective(), 1.0e-15);
  }

  /// The least margin over the five points, each at its own temperature, for
  /// walls in which a different point governs. The hot side of the rib root
  /// does under heat. In a material that hardly expands the others do: the wet
  /// side of the root of a wide channel, the middle of a short ligament, and
  /// mid-channel between soft ribs, on the wet side if the gas presses harder
  /// than the coolant.
  #[test]
  fn the_margin_is_that_of_the_worst_point()
  {
    let strength = grcop_84();
    // Not the data of an alloy: only the small expansion matters here.
    let invar_like = WallMaterial::new(1.1e11, 1.0e-7, 0.33, 310.0).unwrap();
    for (width, restraint, material, coolant, gas, hot, governing) in
    [
      (0.7e-3, 1.0, copper(), 4.2e7, 3.0e6, 780.0, 0),
      (2.1e-3, 1.0, invar_like, 4.2e7, 3.0e6, 620.0, 1),
      (1.05e-3, 1.0, invar_like, 4.2e7, 3.0e6, 780.0, 2),
      (3.0e-3, 0.3, invar_like, 4.2e7, 3.0e6, 780.0, 3),
      (2.1e-3, 0.3, invar_like, 3.0e6, 3.0e7, 620.0, 4),
    ]
    {
      let wall = ChannelWall::new(width, 0.7e-3, restraint).unwrap();
      let load = ChannelWallLoad::new(coolant, gas, hot, 600.0).unwrap();
      let stress = wall.stress(&material, &load);
      let margins: Vec<f64> = points(&stress)
        .iter()
        .zip([hot, 600.0, (hot + 600.0) / 2.0, hot, 600.0])
        .map(|(point, temperature)|
          strength.at(temperature).unwrap() / point.effective() - 1.0)
        .collect();
      let least = margins.iter().copied().fold(f64::INFINITY, f64::min);
      assert_eq!(margins[governing], least, "{margins:?}");
      assert_eq!(wall.minimum_margin(&material, &load, &strength), Ok(least));
    }
  }

  /// A strip in cylindrical bending keeps its length along the channel, so the
  /// bending stresses must give no axial strain: sigma_axial = nu sigma_hoop.
  /// Heat stresses both directions alike.
  #[test]
  fn bending_leaves_the_length_of_the_channel_alone()
  {
    let wall = ChannelWall::new(1.0e-3, 0.7e-3, 0.57).unwrap();
    let material = copper();
    let bent = wall.stress(
      &material, &ChannelWallLoad::new(4.2e7, 3.0e7, 500.0, 500.0).unwrap());
    let heated = wall.stress(
      &material, &ChannelWallLoad::new(3.0e7, 3.0e7, 700.0, 500.0).unwrap());
    for point in points(&bent)
    {
      assert_close(point.axial, 0.33 * point.hoop, 1.0e-15);
    }
    for point in points(&heated)
    {
      assert_eq!(point.axial, point.hoop);
    }
  }

  /// Over a channel one and a half wall thicknesses wide, shear between the
  /// faces is worst, which a check of the surfaces alone would miss.
  #[test]
  fn shear_governs_a_short_ligament()
  {
    let wall = ChannelWall::new(1.5e-3, 1.0e-3, 1.0).unwrap();
    let load = ChannelWallLoad::new(8.0e7, 1.0e7, 500.0, 500.0).unwrap();
    let stress = wall.stress(&copper(), &load);
    let middle = stress.rib_root_middle.effective();
    for surface in
    [
      stress.rib_root_gas_side,
      stress.rib_root_coolant_side,
      stress.mid_channel_gas_side,
      stress.mid_channel_coolant_side,
    ]
    {
      assert!(middle > surface.effective());
    }
  }

  #[test]
  fn no_margin_is_claimed_outside_the_strength_data()
  {
    use ThrustChamberError::*;
    let wall = ChannelWall::new(1.0e-3, 0.7e-3, 0.57).unwrap();
    let margin = |hot: f64, cold: f64|
    {
      let load = ChannelWallLoad::new(4.2e7, 3.0e7, hot, cold).unwrap();
      wall.minimum_margin(&copper(), &load, &grcop_84())
    };
    assert_eq!(margin(1100.0, 600.0), Err(TemperatureOutsideStrengthData));
    assert_eq!(margin(700.0, 200.0), Err(TemperatureOutsideStrengthData));
    assert!(margin(700.0, 600.0).is_ok());
  }

  #[test]
  fn refuses_impossible_walls()
  {
    use ThrustChamberError::*;
    for (modulus, expansion, poisson, conductivity, error) in
    [
      (0.0, 1.0e-5, 0.3, 300.0, NonPositiveElasticModulus),
      (1.0e11, -1.0e-5, 0.3, 300.0, NegativeThermalExpansion),
      (1.0e11, 1.0e-5, 0.5, 300.0, PoissonRatioOutOfRange),
      (1.0e11, 1.0e-5, -1.0, 300.0, PoissonRatioOutOfRange),
      (1.0e11, 1.0e-5, 0.3, 0.0, NonPositiveThermalConductivity),
    ]
    {
      let material =
        WallMaterial::new(modulus, expansion, poisson, conductivity);
      assert_eq!(material, Err(error));
    }
    // A wall that does not expand is allowed: it has no thermal stress.
    let rigid = WallMaterial::new(1.0e11, 0.0, 0.3, 300.0).unwrap();
    assert_eq!(rigid.thermal_bending_stress(500.0), 0.0);
    let wall = ChannelWall::<f64>::new;
    assert_eq!(wall(0.0, 1.0e-3, 1.0), Err(NonPositiveLength));
    assert_eq!(wall(1.0e-3, 0.0, 1.0), Err(NonPositiveLength));
    assert_eq!(wall(1.0e-3, 1.0e-3, 1.2), Err(RibRestraintOutOfRange));
    assert_eq!(wall(1.0e-3, 1.0e-3, f64::NAN), Err(RibRestraintOutOfRange));
    let load = ChannelWallLoad::<f64>::new;
    assert_eq!(load(-1.0, 1.0e6, 700.0, 500.0), Err(NonPositivePressure));
    // A coolant at -150 degrees Celsius given as such.
    assert_eq!(
      load(4.0e7, 3.0e7, 700.0, -150.0), Err(NonPositiveTemperature));
  }
}
