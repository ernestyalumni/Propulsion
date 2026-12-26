//! Hydrostatic layers below, a table above, as one atmosphere.
//!
//! Derivation: `documents/derivations/PlanetaryAtmospheres.md`, section 5.
//! Below the joint altitude the state comes from `HydrostaticLayers`. Above it
//! temperature and molar mass are linear between nodes and density is
//! exponential. The first node is the state of the layers at the joint, so
//! nothing jumps there. A planet supplies data and no code.
//! C++ twin: `Atmosphere/PlanetaryAtmosphere.h`.

// `!(x > 0)` also refuses a value that is not a number.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use crate::gas::PerfectGas;
use crate::hydrostatic_layers::{
  geopotential_altitude, last_not_above, HydrostaticLayers};
use cosmos_numerical::field::RealField;

/// Capacity for points of molar mass below the joint. The U.S. Standard
/// Atmosphere has 13.
pub const MAXIMUM_MOLAR_MASS_POINTS: usize = 16;
/// Capacity for nodes above the joint, the joint itself included.
pub const MAXIMUM_UPPER_NODES: usize = 48;

/// An atmosphere that cannot be built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AtmosphereError
{
  /// The layers have no positive, finite temperature and density at the joint.
  JointOutsideLayers,
  /// No node, or more than `MAXIMUM_UPPER_NODES - 1`.
  NodeCountOutOfRange,
  /// More than `MAXIMUM_MOLAR_MASS_POINTS`.
  MolarMassPointCountOutOfRange,
  /// Altitudes are not finite, do not increase, or start below the joint.
  AltitudesNotIncreasing,
  NonPositiveTemperature,
  /// Not in (0, 1) kg/mol. A larger number is in g/mol.
  MolarMassOutOfRange,
  /// A node's density is not positive and below that of the node beneath it.
  DensityNotDecreasing,
  /// Negative or not finite.
  DensityMultiplierOutOfRange,
}

/// Molar mass at one altitude below the joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MolarMassPoint<T: RealField>
{
  /// Geometric altitude, m.
  pub altitude: T,
  /// kg/mol.
  pub molar_mass: T,
}

/// The atmosphere at one altitude above the joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UpperAtmosphereNode<T: RealField>
{
  /// Geometric altitude, m.
  pub altitude: T,
  /// Kinetic temperature, K.
  pub temperature: T,
  /// kg/mol.
  pub molar_mass: T,
  /// kg/m^3.
  pub density: T,
}

/// The air at one altitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtmosphereState<T: RealField>
{
  /// Kinetic temperature, K.
  pub temperature: T,
  /// Pa.
  pub pressure: T,
  /// kg/m^3.
  pub density: T,
  /// kg/mol.
  pub molar_mass: T,
  /// c_p / c_v.
  pub heat_capacity_ratio: T,
  /// m/s.
  pub speed_of_sound: T,
  /// Pa s.
  pub dynamic_viscosity: T,
  /// m. Infinite where the pressure is zero.
  pub mean_free_path: T,
}

/// Temperature, pressure, density and composition of a planet's air as
/// functions of altitude. Plain data of fixed size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanetaryAtmosphere<T: RealField>
{
  layers: HydrostaticLayers<T>,
  molar_mass_count: usize,
  molar_mass_altitude: [T; MAXIMUM_MOLAR_MASS_POINTS],
  molar_mass: [T; MAXIMUM_MOLAR_MASS_POINTS],
  node_count: usize,
  node_altitude: [T; MAXIMUM_UPPER_NODES],
  node_temperature: [T; MAXIMUM_UPPER_NODES],
  node_molar_mass: [T; MAXIMUM_UPPER_NODES],
  node_density: [T; MAXIMUM_UPPER_NODES],
  /// -d ln(density) / dz above each node, 1/m.
  node_density_decay: [T; MAXIMUM_UPPER_NODES],
}

/// Linear between the points and constant outside them. `index` is that of the
/// last point not above `x`.
fn interpolate<T: RealField>(
  points: &[T],
  values: &[T],
  index: usize,
  x: T) -> T
{
  if index + 1 == points.len() || x < points[0]
  {
    return values[index];
  }
  let fraction = (x - points[index]) / (points[index + 1] - points[index]);
  values[index] + fraction * (values[index + 1] - values[index])
}

impl<T: RealField> PlanetaryAtmosphere<T>
{
  /// Joins `layers` at a geometric altitude in m to the nodes above it.
  ///
  /// `molar_mass_points` give the molar mass below the joint where it departs
  /// from that of the well-mixed gas, linear between them and constant outside.
  /// Empty means well mixed up to the joint. Pressure, density and speed of
  /// sound there follow from the molecular-scale temperature alone.
  ///
  /// Above the last node temperature and molar mass are held, and density keeps
  /// its last rate of decay. That tail is an extrapolation.
  pub fn new(
    layers: &HydrostaticLayers<T>,
    molar_mass_points: &[MolarMassPoint<T>],
    joint_altitude: T,
    nodes: &[UpperAtmosphereNode<T>]) -> Result<Self, AtmosphereError>
  {
    let zero = T::zero();
    let one = T::one();
    if molar_mass_points.len() > MAXIMUM_MOLAR_MASS_POINTS
    {
      return Err(AtmosphereError::MolarMassPointCountOutOfRange);
    }
    if nodes.is_empty() || nodes.len() >= MAXIMUM_UPPER_NODES
    {
      return Err(AtmosphereError::NodeCountOutOfRange);
    }

    let mut atmosphere = Self {
      layers: *layers,
      molar_mass_count: 1,
      molar_mass_altitude: [zero; MAXIMUM_MOLAR_MASS_POINTS],
      molar_mass: [layers.gas().molar_mass(); MAXIMUM_MOLAR_MASS_POINTS],
      node_count: nodes.len() + 1,
      node_altitude: [zero; MAXIMUM_UPPER_NODES],
      node_temperature: [zero; MAXIMUM_UPPER_NODES],
      node_molar_mass: [zero; MAXIMUM_UPPER_NODES],
      node_density: [zero; MAXIMUM_UPPER_NODES],
      node_density_decay: [zero; MAXIMUM_UPPER_NODES],
    };
    for (i, point) in molar_mass_points.iter().enumerate()
    {
      if !(point.altitude.is_finite()
        && (i == 0 || point.altitude > molar_mass_points[i - 1].altitude))
      {
        return Err(AtmosphereError::AltitudesNotIncreasing);
      }
      if !(point.molar_mass > zero && point.molar_mass < one)
      {
        return Err(AtmosphereError::MolarMassOutOfRange);
      }
      atmosphere.molar_mass_count = i + 1;
      atmosphere.molar_mass_altitude[i] = point.altitude;
      atmosphere.molar_mass[i] = point.molar_mass;
    }

    let joint = atmosphere.state_below_joint(joint_altitude);
    if !(joint.temperature > zero && joint.temperature.is_finite()
      && joint.density > zero && joint.density.is_finite())
    {
      return Err(AtmosphereError::JointOutsideLayers);
    }
    atmosphere.node_altitude[0] = joint_altitude;
    atmosphere.node_temperature[0] = joint.temperature;
    atmosphere.node_molar_mass[0] = joint.molar_mass;
    atmosphere.node_density[0] = joint.density;
    for (below, node) in nodes.iter().enumerate()
    {
      let thickness = node.altitude - atmosphere.node_altitude[below];
      if !(thickness > zero && thickness.is_finite())
      {
        return Err(AtmosphereError::AltitudesNotIncreasing);
      }
      if !(node.temperature > zero && node.temperature.is_finite())
      {
        return Err(AtmosphereError::NonPositiveTemperature);
      }
      if !(node.molar_mass > zero && node.molar_mass < one)
      {
        return Err(AtmosphereError::MolarMassOutOfRange);
      }
      let density_below = atmosphere.node_density[below];
      if !(node.density > zero && node.density < density_below)
      {
        return Err(AtmosphereError::DensityNotDecreasing);
      }
      let decay =
        (density_below / node.density).natural_logarithm() / thickness;
      atmosphere.node_density_decay[below] = decay;
      // Kept above the last node, replaced below it.
      atmosphere.node_density_decay[below + 1] = decay;
      atmosphere.node_altitude[below + 1] = node.altitude;
      atmosphere.node_temperature[below + 1] = node.temperature;
      atmosphere.node_molar_mass[below + 1] = node.molar_mass;
      atmosphere.node_density[below + 1] = node.density;
    }
    Ok(atmosphere)
  }

  /// The atmosphere with every pressure and density times a constant, for
  /// dispersions. It is in hydrostatic balance with the same temperature,
  /// speed of sound and viscosity. Zero makes a vacuum.
  pub fn with_density_multiplier(
    &self,
    multiplier: T) -> Result<Self, AtmosphereError>
  {
    if !(multiplier >= T::zero() && multiplier.is_finite())
    {
      return Err(AtmosphereError::DensityMultiplierOutOfRange);
    }
    let mut atmosphere = *self;
    atmosphere.layers = self.layers.scaled(multiplier);
    for density in &mut atmosphere.node_density
    {
      *density = *density * multiplier;
    }
    Ok(atmosphere)
  }

  /// The well-mixed gas of the lower atmosphere.
  pub fn gas(&self) -> &PerfectGas<T> { self.layers.gas() }

  /// Geometric altitude at which the table takes over from the layers, m.
  pub fn joint_altitude(&self) -> T { self.node_altitude[0] }

  /// Geometric altitude of the last node, m. Above it the state is an
  /// extrapolation.
  pub fn last_node_altitude(&self) -> T
  {
    self.node_altitude[self.node_count - 1]
  }

  /// The air at a geometric altitude in m, for every altitude, those below the
  /// ground included.
  pub fn state_at_altitude(&self, altitude: T) -> AtmosphereState<T>
  {
    if altitude < self.node_altitude[0]
    {
      return self.state_below_joint(altitude);
    }
    let altitudes = &self.node_altitude[..self.node_count];
    let node = last_not_above(altitudes, altitude);
    let temperature =
      interpolate(altitudes, &self.node_temperature, node, altitude);
    let molar_mass =
      interpolate(altitudes, &self.node_molar_mass, node, altitude);
    let height = altitude - altitudes[node];
    let density = self.node_density[node]
      * (-self.node_density_decay[node] * height).exponential();
    let pressure = self.gas().pressure(temperature, density, molar_mass);
    self.state(temperature, pressure, density, molar_mass)
  }

  fn state_below_joint(&self, altitude: T) -> AtmosphereState<T>
  {
    let gas = self.gas();
    let column = self.layers.state(
      geopotential_altitude(self.layers.effective_radius(), altitude));
    let altitudes = &self.molar_mass_altitude[..self.molar_mass_count];
    let molar_mass = interpolate(
      altitudes, &self.molar_mass, last_not_above(altitudes, altitude),
      altitude);
    let scale_temperature = column.molecular_scale_temperature;
    self.state(
      scale_temperature * (molar_mass / gas.molar_mass()),
      column.pressure,
      gas.density(scale_temperature, column.pressure, gas.molar_mass()),
      molar_mass)
  }

  fn state(&self, temperature: T, pressure: T, density: T, molar_mass: T)
    -> AtmosphereState<T>
  {
    let gas = self.gas();
    AtmosphereState {
      temperature,
      pressure,
      density,
      molar_mass,
      heat_capacity_ratio: gas.heat_capacity_ratio(temperature),
      speed_of_sound: gas.speed_of_sound(temperature, molar_mass),
      dynamic_viscosity: gas.dynamic_viscosity(temperature),
      mean_free_path: gas.mean_free_path(temperature, pressure),
    }
  }
}

#[cfg(test)]
mod golden_tests;

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::gas::{
    SutherlandViscosity, VibrationalMode, AVOGADRO_CONSTANT,
    MOLAR_GAS_CONSTANT};
  use crate::hydrostatic_layers::{geometric_altitude, TemperaturePoint};

  const GRAVITY: f64 = 3.7;
  const RADIUS: f64 = 3.4e6;
  const JOINT: f64 = 1.0e5;
  const WELL_MIXED: f64 = 0.0434;
  /// Geopotential altitude and temperature of an invented planet.
  const TEMPERATURES: [(f64, f64); 4] =
    [(-5.0e3, 230.0), (3.0e3, 210.0), (4.0e4, 150.0), (7.0e4, 135.0)];

  fn layers() -> HydrostaticLayers<f64>
  {
    let gas = PerfectGas::new(
      MOLAR_GAS_CONSTANT, AVOGADRO_CONSTANT, WELL_MIXED, 1.4,
      SutherlandViscosity::new(1.57e-6, 240.0).unwrap(), 4.0e-10).unwrap()
      .with_vibrational_modes(
        &[VibrationalMode { temperature: 960.0, weight: 1.9 }]).unwrap();
    let points = TEMPERATURES.map(|(altitude, temperature)|
      TemperaturePoint { altitude, temperature });
    HydrostaticLayers::through_temperatures(
      &gas, GRAVITY, RADIUS, &points, 1000.0).unwrap()
  }

  fn node(altitude: f64, temperature: f64, molar_mass: f64, density: f64)
    -> UpperAtmosphereNode<f64>
  {
    UpperAtmosphereNode { altitude, temperature, molar_mass, density }
  }

  const MOLAR_MASSES: [MolarMassPoint<f64>; 3] = [
    MolarMassPoint { altitude: 7.0e4, molar_mass: WELL_MIXED },
    MolarMassPoint { altitude: 9.0e4, molar_mass: 0.0433 },
    MolarMassPoint { altitude: 9.8e4, molar_mass: 0.0430 },
  ];

  fn nodes() -> [UpperAtmosphereNode<f64>; 3]
  {
    [
      node(1.2e5, 150.0, 0.042, 2.0e-9),
      node(1.6e5, 200.0, 0.036, 2.0e-11),
      node(2.2e5, 220.0, 0.025, 2.0e-13),
    ]
  }

  fn atmosphere() -> PlanetaryAtmosphere<f64>
  {
    PlanetaryAtmosphere::new(&layers(), &MOLAR_MASSES, JOINT, &nodes()).unwrap()
  }

  /// Relative difference, component by component.
  fn largest_difference(
    one: &AtmosphereState<f64>, other: &AtmosphereState<f64>) -> f64
  {
    let list = |state: &AtmosphereState<f64>| [
      state.temperature, state.pressure, state.density, state.molar_mass,
      state.heat_capacity_ratio, state.speed_of_sound, state.dynamic_viscosity,
      state.mean_free_path];
    list(one).iter().zip(list(other))
      .fold(0.0, |worst: f64, (a, b)| worst.max((a / b - 1.0).abs()))
  }

  #[test]
  fn state_is_continuous_at_every_base_node_and_the_joint()
  {
    let atmosphere = atmosphere();
    let mut seams = vec![JOINT];
    seams.extend(TEMPERATURES.map(|(h, _)| geometric_altitude(RADIUS, h)));
    seams.extend(MOLAR_MASSES.map(|point| point.altitude));
    seams.extend(nodes().map(|node| node.altitude));
    for altitude in seams
    {
      // Scale heights exceed 4 km, so a micrometre changes nothing by 1e-9.
      let step = 1.0e-6;
      let below = atmosphere.state_at_altitude(altitude - step);
      let at = atmosphere.state_at_altitude(altitude);
      let above = atmosphere.state_at_altitude(altitude + step);
      assert!(largest_difference(&below, &at) < 1.0e-9, "below {altitude}");
      assert!(largest_difference(&above, &at) < 1.0e-9, "above {altitude}");
    }
  }

  #[test]
  fn nodes_are_reproduced()
  {
    let atmosphere = atmosphere();
    for node in nodes()
    {
      let state = atmosphere.state_at_altitude(node.altitude);
      assert_eq!(state.temperature, node.temperature);
      assert_eq!(state.molar_mass, node.molar_mass);
      assert_eq!(state.density, node.density);
    }
    assert_eq!(atmosphere.joint_altitude(), JOINT);
    assert_eq!(atmosphere.last_node_altitude(), 2.2e5);
  }

  #[test]
  fn the_gas_law_holds_everywhere()
  {
    let atmosphere = atmosphere();
    for i in -20..400
    {
      let state = atmosphere.state_at_altitude(i as f64 * 1.0e3);
      let pressure = state.density * MOLAR_GAS_CONSTANT * state.temperature
        / state.molar_mass;
      assert!((state.pressure / pressure - 1.0).abs() < 1.0e-14);
      let speed_squared = state.heat_capacity_ratio * state.pressure
        / state.density;
      assert!(
        (state.speed_of_sound.powi(2) / speed_squared - 1.0).abs() < 1.0e-14);
    }
  }

  #[test]
  fn density_is_exponential_and_the_rest_linear_between_nodes()
  {
    let atmosphere = atmosphere();
    let nodes = nodes();
    for pair in nodes.windows(2)
    {
      let middle = 0.5 * (pair[0].altitude + pair[1].altitude);
      let state = atmosphere.state_at_altitude(middle);
      let geometric_mean = (pair[0].density * pair[1].density).sqrt();
      assert!((state.density / geometric_mean - 1.0).abs() < 1.0e-14);
      let mean = 0.5 * (pair[0].temperature + pair[1].temperature);
      assert!((state.temperature / mean - 1.0).abs() < 1.0e-15);
      let mean = 0.5 * (pair[0].molar_mass + pair[1].molar_mass);
      assert!((state.molar_mass / mean - 1.0).abs() < 1.0e-15);
    }
  }

  #[test]
  fn tail_keeps_the_last_scale_height()
  {
    let atmosphere = atmosphere();
    let [_, before, last] = nodes();
    let scale_height = (last.altitude - before.altitude)
      / (before.density / last.density).ln();
    let state = atmosphere.state_at_altitude(last.altitude + scale_height);
    let folds = (last.density / state.density).ln();
    assert!((folds - 1.0).abs() < 1.0e-14);
    assert_eq!(state.temperature, last.temperature);
    assert_eq!(state.molar_mass, last.molar_mass);
    // Far away there is nothing, and nothing goes wrong.
    for altitude in [1.0e8, 1.0e300, f64::INFINITY]
    {
      let state = atmosphere.state_at_altitude(altitude);
      assert_eq!((state.density, state.pressure), (0.0, 0.0));
      assert_eq!(state.temperature, last.temperature);
      assert_eq!(state.mean_free_path, f64::INFINITY);
      assert!(state.speed_of_sound.is_finite());
    }
  }

  /// The chord of a convex function lies above it by at most
  /// (step^2 / 8) max |(ln rho)''|. Scale height h = h_0 + b z gives
  /// ln(rho) = -(1/b) ln(h / h_0) and (ln rho)'' = b / h^2 > 0.
  #[test]
  fn interpolated_density_errs_upward_within_the_chord_bound()
  {
    let (base, growth) = (8.0e3, 0.2);
    let joint_density = atmosphere().state_at_altitude(JOINT).density;
    let exact = |z: f64| joint_density
      * ((base + growth * (z - JOINT)) / base).powf(-1.0 / growth);
    let step = 1.5e4;
    let nodes: [UpperAtmosphereNode<f64>; 8] = core::array::from_fn(|i| {
      let altitude = JOINT + (i + 1) as f64 * step;
      node(altitude, 200.0, 0.04, exact(altitude))
    });
    let atmosphere =
      PlanetaryAtmosphere::new(&layers(), &[], JOINT, &nodes).unwrap();
    for i in 0..8
    {
      let low = JOINT + i as f64 * step;
      let height = base + growth * (low - JOINT);
      let bound = step * step / 8.0 * growth / (height * height);
      let mut worst: f64 = 0.0;
      for j in 1..100
      {
        let z = low + step * j as f64 / 100.0;
        let error =
          (atmosphere.state_at_altitude(z).density / exact(z)).ln();
        assert!(error > 0.0);
        worst = worst.max(error);
      }
      assert!(worst < bound, "{worst} exceeds {bound}");
      assert!(worst > 0.2 * bound);
    }
  }

  #[test]
  fn molar_mass_below_the_joint_leaves_pressure_and_density()
  {
    let mixed =
      PlanetaryAtmosphere::new(&layers(), &[], JOINT, &nodes()).unwrap();
    let separated = atmosphere();
    for i in -5..100
    {
      let altitude = i as f64 * 1.0e3;
      let plain = mixed.state_at_altitude(altitude);
      let state = separated.state_at_altitude(altitude);
      assert_eq!(plain.pressure, state.pressure);
      assert_eq!(plain.density, state.density);
      assert_eq!(plain.molar_mass, WELL_MIXED);
      let ratio = state.molar_mass / WELL_MIXED;
      assert!((state.temperature / plain.temperature / ratio - 1.0).abs()
        < 1.0e-15);
    }
    let halfway = separated.state_at_altitude(8.0e4).molar_mass;
    assert!((halfway - 0.04335).abs() < 1.0e-15);
    assert_eq!(separated.state_at_altitude(9.9e4).molar_mass, 0.0430);
    assert_eq!(separated.state_at_altitude(2.0e4).molar_mass, WELL_MIXED);
  }

  /// The hydrostatic equation is homogeneous in the pressure.
  #[test]
  fn density_multiplier_scales_pressure_and_density_alone()
  {
    let atmosphere = atmosphere();
    let thin = atmosphere.with_density_multiplier(0.5).unwrap();
    for i in -5..300
    {
      let altitude = i as f64 * 1.0e3;
      let before = atmosphere.state_at_altitude(altitude);
      let expected = AtmosphereState {
        pressure: 0.5 * before.pressure,
        density: 0.5 * before.density,
        mean_free_path: 2.0 * before.mean_free_path,
        ..before
      };
      // A power of two rounds nothing.
      assert_eq!(thin.state_at_altitude(altitude), expected);
    }
    let vacuum = atmosphere.with_density_multiplier(0.0).unwrap();
    for altitude in [0.0, 5.0e4, 1.5e5, 1.0e6]
    {
      let state = vacuum.state_at_altitude(altitude);
      assert_eq!((state.density, state.pressure), (0.0, 0.0));
      assert_eq!(state.mean_free_path, f64::INFINITY);
      assert!(state.speed_of_sound > 0.0 && state.speed_of_sound.is_finite());
    }
    for wrong in [-0.1, f64::NAN, f64::INFINITY]
    {
      assert_eq!(
        atmosphere.with_density_multiplier(wrong),
        Err(AtmosphereError::DensityMultiplierOutOfRange));
    }
  }

  #[test]
  fn altitudes_without_meaning_do_not_panic()
  {
    let atmosphere = atmosphere();
    assert!(atmosphere.state_at_altitude(f64::NAN).density.is_nan());
    for altitude in [-1.0e4, -1.0e6, -RADIUS, -1.0e7, f64::NEG_INFINITY]
    {
      let _ = atmosphere.state_at_altitude(altitude);
    }
    // The first layer extends below its base.
    let deep = atmosphere.state_at_altitude(-1.0e4);
    assert!(deep.pressure > 1000.0 && deep.temperature > 230.0);
  }

  #[test]
  fn data_that_cannot_be_an_atmosphere_are_rejected()
  {
    let build = |points: &[MolarMassPoint<f64>], joint: f64,
      nodes: &[UpperAtmosphereNode<f64>]|
      PlanetaryAtmosphere::new(&layers(), points, joint, nodes).err();
    let [first, second, third] = nodes();
    assert_eq!(build(&[], JOINT, &[first]), None);

    assert_eq!(
      build(&[], JOINT, &[]), Some(AtmosphereError::NodeCountOutOfRange));
    let many: Vec<_> = (1..=MAXIMUM_UPPER_NODES)
      .map(|i| node(JOINT + i as f64, 150.0, 0.04, 1.0e-9 / i as f64))
      .collect();
    assert_eq!(build(&[], JOINT, &many[1..]), None);
    assert_eq!(
      build(&[], JOINT, &many), Some(AtmosphereError::NodeCountOutOfRange));
    let point = MOLAR_MASSES[0];
    let points: Vec<_> = (0..=MAXIMUM_MOLAR_MASS_POINTS)
      .map(|i| MolarMassPoint { altitude: i as f64, ..point })
      .collect();
    assert_eq!(build(&points[1..], JOINT, &[first]), None);
    assert_eq!(
      build(&points, JOINT, &[first]),
      Some(AtmosphereError::MolarMassPointCountOutOfRange));

    // Kilometres, repeated and unordered altitudes.
    for nodes in [
      vec![node(120.0, 150.0, 0.042, 2.0e-9)], vec![first, first],
      vec![second, first, third],
      vec![UpperAtmosphereNode { altitude: f64::NAN, ..first }]]
    {
      assert_eq!(
        build(&[], JOINT, &nodes),
        Some(AtmosphereError::AltitudesNotIncreasing));
    }
    assert_eq!(
      build(&[point, point], JOINT, &[first]),
      Some(AtmosphereError::AltitudesNotIncreasing));

    for molar_mass in [42.0, 1.0, 0.0, f64::NAN]
    {
      assert_eq!(
        build(&[], JOINT, &[UpperAtmosphereNode { molar_mass, ..first }]),
        Some(AtmosphereError::MolarMassOutOfRange));
      assert_eq!(
        build(&[MolarMassPoint { molar_mass, ..point }], JOINT, &[first]),
        Some(AtmosphereError::MolarMassOutOfRange));
    }
    for temperature in [0.0, -100.0, f64::NAN, f64::INFINITY]
    {
      assert_eq!(
        build(&[], JOINT, &[UpperAtmosphereNode { temperature, ..first }]),
        Some(AtmosphereError::NonPositiveTemperature));
    }
    for density in [0.0, 1.0, f64::NAN]
    {
      assert_eq!(
        build(&[], JOINT, &[UpperAtmosphereNode { density, ..first }]),
        Some(AtmosphereError::DensityNotDecreasing));
    }
    assert_eq!(
      build(&[], JOINT,
        &[first, UpperAtmosphereNode { density: first.density, ..second }]),
      Some(AtmosphereError::DensityNotDecreasing));
    for joint in [f64::NAN, f64::INFINITY]
    {
      assert_eq!(
        build(&[], joint, &[first]), Some(AtmosphereError::JointOutsideLayers));
    }
    // At 4 K the scale height is about 200 m, and at 500 km no pressure is left.
    let cold = HydrostaticLayers::through_temperatures(
      layers().gas(), 3.72, 3.39e6,
      &[TemperaturePoint { altitude: 0.0, temperature: 4.0 }], 600.0).unwrap();
    assert_eq!(cold.state(4.0e5).pressure, 0.0);
    assert_eq!(
      PlanetaryAtmosphere::new(
        &cold, &[], 5.0e5, &[node(6.0e5, 150.0, 0.04, 1.0e-12)]).err(),
      Some(AtmosphereError::JointOutsideLayers));
  }

  #[test]
  fn single_precision_follows_double_precision()
  {
    let gas = PerfectGas::<f32>::new(
      8.314463, 6.02214e23, 0.0434, 1.4,
      SutherlandViscosity::new(1.57e-6, 240.0).unwrap(), 4.0e-10).unwrap()
      .with_vibrational_modes(
        &[VibrationalMode { temperature: 960.0, weight: 1.9 }]).unwrap();
    let points = TEMPERATURES.map(|(altitude, temperature)| TemperaturePoint {
      altitude: altitude as f32, temperature: temperature as f32 });
    let layers = HydrostaticLayers::through_temperatures(
      &gas, GRAVITY as f32, RADIUS as f32, &points, 1000.0).unwrap();
    let masses = MOLAR_MASSES.map(|point| MolarMassPoint {
      altitude: point.altitude as f32, molar_mass: point.molar_mass as f32 });
    let nodes = nodes().map(|node| UpperAtmosphereNode {
      altitude: node.altitude as f32,
      temperature: node.temperature as f32,
      molar_mass: node.molar_mass as f32,
      density: node.density as f32,
    });
    let single =
      PlanetaryAtmosphere::new(&layers, &masses, JOINT as f32, &nodes).unwrap();
    let double = atmosphere();
    for i in -5..300
    {
      let altitude = i as f64 * 1.0e3;
      let one = single.state_at_altitude(altitude as f32);
      let other = double.state_at_altitude(altitude);
      assert!(
        (f64::from(one.density) / other.density - 1.0).abs() < 1.0e-5,
        "at {altitude}: {} against {}", one.density, other.density);
      assert!(
        (f64::from(one.speed_of_sound) / other.speed_of_sound - 1.0).abs()
          < 1.0e-6);
    }
  }
}
