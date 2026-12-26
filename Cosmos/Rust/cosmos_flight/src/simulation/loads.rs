//! Every load on the vehicle at one instant. Note, section 6.
//!
//! C++ twin: `Flight/Simulation/VehicleLoads.h`.

use cosmos_aerodynamics::axial_force::EngineExhaust;
use cosmos_aerodynamics::blending::{
  smooth_step, NEWTONIAN_BLEND_END_MACH, NEWTONIAN_BLEND_START_MACH,
};
use cosmos_aerodynamics::environment::AerodynamicEnvironment;
use cosmos_aerodynamics::slender_body::crossflow_strip_force;
use cosmos_aerodynamics::strip::{AerodynamicLoad, AerodynamicStrip, LocalFlow};
use cosmos_atmosphere::flight_condition::FlightCondition;
use cosmos_atmosphere::planet::gravitational_acceleration;
use cosmos_atmosphere::wind::DrydenState;
use cosmos_dynamics::flexible_body::{
  FlexibleState, GeneralizedForce, InternalFlow,
};
use cosmos_dynamics::propellant_slosh::lateral_slosh::SURFACE_TILT_LIMIT;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, cross, dot, matrix_vector_product, norm, rotation_matrix,
  scale, subtract, transpose_vector_product, zero_vector, Matrix3, Vector3,
};
use cosmos_propulsion::liquid_engine::flight_engine::engine_output;

use super::dispersions::FlightDispersions;
use super::effectors::EffectorNode;
use super::environment::FlightEnvironment;
use super::mass_properties::{MassProperties, SloshParameters};
use super::section_load::{couple_on_shape, section_load, SectionMotion};
use super::vehicle::{
  ControlSurfaceGeometry, FlightVehicle, SurfaceSection, VehicleAerodynamics,
  ENGINE_SECTION_CAPACITY, STRIP_CAPACITY, SURFACE_CAPACITY, TANK_CAPACITY,
};

/// ESTIMATE, m/s^2: liquid outside the range of the slosh model is held as if
/// at least this acceleration pressed it on a wall. In a coast the true liquid
/// drifts; the value brings it to rest within a few seconds in a tank of some
/// metres. Equation (6.12) of the note.
pub const HOLDING_ACCELERATION: f64 = 1.0;

/// Receives the external loads one by one.
pub trait LoadItems<T>
{
  /// A force (N) and its torque about O (N m), couple included, that enter the
  /// vehicle at `station` (m). Body components.
  fn add(
    &mut self,
    station: T,
    force: &Vector3<T>,
    torque: &Vector3<T>);
}

/// For everyone who needs only the sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoLoadItems;

impl<T> LoadItems<T> for NoLoadItems
{
  fn add(&mut self, _: T, _: &Vector3<T>, _: &Vector3<T>) {}
}

/// What stays the same during one step.
#[derive(Clone, Copy, Debug)]
pub struct StepConditions<'a, T: RealField, const N: usize>
{
  pub vehicle: &'a FlightVehicle<T, N>,
  pub environment: &'a FlightEnvironment<T>,
  pub dispersions: &'a FlightDispersions<T>,
  pub mass: &'a MassProperties<T, N>,
  pub internal_flow: InternalFlow<T>,
  /// N m, body components.
  pub jet_couple: Vector3<T>,
  pub turbulence: Option<DrydenState<T>>,
}

/// The sum of all loads, and what else came out on the way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleLoads<T: RealField, const N: usize>
{
  /// The right side of the equations of motion.
  pub total: GeneralizedForce<T, N>,
  /// Engines and air, N, body components. Over the mass it is what an
  /// accelerometer reads.
  pub external_force: Vector3<T>,
  /// Of all engines, N, body components.
  pub thrust: Vector3<T>,
  /// At the centre of mass.
  pub condition: FlightCondition<T>,
  /// Of the centre of mass through the air, body components, m/s.
  pub air_velocity: Vector3<T>,
  /// m/s^2, body components.
  pub gravity: Vector3<T>,
  /// Which tanks hold liquid that the slosh model does not describe.
  pub slosh_is_held: [bool; TANK_CAPACITY],
}

/// Where the centre of mass is and how it moves: equation (6.1) of the note.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CenterOfMass<T>
{
  /// From O, body components, m.
  pub offset: Vector3<T>,
  /// Velocity relative to O, body components, m/s.
  pub relative_velocity: Vector3<T>,
  /// Inertial components, m and m/s.
  pub position: Vector3<T>,
  pub velocity: Vector3<T>,
}

/// Equation (6.1).
pub fn center_of_mass<T: RealField, const N: usize>(
  mass: &MassProperties<T, N>,
  state: &FlexibleState<T, N>,
  rotation: &Matrix3<T>) -> CenterOfMass<T>
{
  let integrals = &mass.integrals;
  let reciprocal = T::one() / integrals.mass;
  let offset = scale(
    &integrals.first_moment_at(&state.generalized_displacement), reciprocal);
  let mut relative_velocity = cross(&state.angular_velocity, &offset);
  for i in 0..N
  {
    relative_velocity = add_scaled(
      &relative_velocity, reciprocal * state.generalized_velocity[i],
      &integrals.translation_coupling[i]);
  }
  CenterOfMass
  {
    offset,
    relative_velocity,
    position: add(&state.position, &matrix_vector_product(rotation, &offset)),
    velocity: add(
      &state.velocity, &matrix_vector_product(rotation, &relative_velocity)),
  }
}

/// The factors on aerodynamic loads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AerodynamicFactors<T>
{
  pub force: T,
  pub crossflow_drag: T,
}

impl<T: RealField> AerodynamicFactors<T>
{
  pub fn nominal() -> Self
  {
    Self { force: T::one(), crossflow_drag: T::one() }
  }

  pub fn of(dispersions: &FlightDispersions<T>) -> Self
  {
    Self
    {
      force: dispersions.aerodynamic_force,
      crossflow_drag: dispersions.crossflow_drag,
    }
  }
}

/// The air and the skin, for an air state and an airspeed in m/s.
pub fn aerodynamic_environment<T: RealField, const N: usize>(
  aerodynamics: &VehicleAerodynamics<T, N>,
  condition: &FlightCondition<T>) -> AerodynamicEnvironment<T>
{
  let mut environment = AerodynamicEnvironment::with_insulated_wall(
    condition.atmosphere, condition.airspeed);
  environment.wall_temperature = environment.wall_temperature
    .minimum(aerodynamics.maximum_wall_temperature);
  environment
}

/// What a changed crossflow drag adds to the force on a strip, equation (6.5),
/// N, in the axes of the section.
fn additional_crossflow_force<T: RealField, const N: usize>(
  aerodynamics: &VehicleAerodynamics<T, N>,
  strip: &AerodynamicStrip<T>,
  velocity: &Vector3<T>,
  environment: &AerodynamicEnvironment<T>,
  factor: T) -> Vector3<T>
{
  let one = T::one();
  let body = &aerodynamics.body;
  let coefficients = body.coefficients();
  let air = &environment.atmosphere;
  let across =
    (velocity[1] * velocity[1] + velocity[2] * velocity[2]).square_root();
  let newtonian_share = smooth_step(
    norm(velocity) / air.speed_of_sound,
    T::from_f64(NEWTONIAN_BLEND_START_MACH),
    T::from_f64(NEWTONIAN_BLEND_END_MACH));
  let weight = (factor - one) * (one - newtonian_share)
    * (one - body.bridging(environment).normal);
  let mach = across / air.speed_of_sound;
  let reynolds =
    air.density * across * body.diameter() / air.dynamic_viscosity;
  let slenderness = (body.length() / body.diameter()).natural_logarithm();
  let section_drag = coefficients.end_factor(
    mach, coefficients.low_speed_end_factor.value(slenderness))
    * coefficients.crossflow_drag(mach, reynolds);
  scale(
    &crossflow_strip_force(strip, velocity, air.density, section_drag), weight)
}

/// The load on one flap or fin about the axis point of its section, in the axes
/// of the section, from the motion of that point through the air, m/s, and the
/// angular velocity of the section, rad/s, in the same axes.
pub fn surface_load<T: RealField, const N: usize>(
  aerodynamics: &VehicleAerodynamics<T, N>,
  surface: &SurfaceSection<T, N>,
  deflection: T,
  velocity: &Vector3<T>,
  angular_velocity: &Vector3<T>,
  environment: &AerodynamicEnvironment<T>) -> AerodynamicLoad<T>
{
  let attachment = [surface.section.station, T::zero(), T::zero()];
  let velocity_at = |point: &Vector3<T>| {
    add(velocity, &cross(angular_velocity, &subtract(point, &attachment)))
  };
  match &surface.geometry
  {
    ControlSurfaceGeometry::Flap(flap) =>
    {
      let result = aerodynamics.body.flap_load(
        flap, deflection, &velocity_at(&flap.centroid(deflection)),
        environment);
      result.load.about(&subtract(&flap.hinge_position, &attachment))
    }
    ControlSurfaceGeometry::GridFin(fin) =>
    {
      let force = aerodynamics.body.grid_fin_force(
        fin, deflection, &velocity_at(&fin.position), environment);
      AerodynamicLoad { force, moment: zero_vector() }
        .about(&subtract(&fin.position, &attachment))
    }
  }
}

/// The load of the air on the whole vehicle with the couples (6.8) of its axial
/// part. `velocity` is that of O through the air, body components, m/s.
#[allow(clippy::too_many_arguments)]
pub fn aerodynamic_loads<T: RealField, const N: usize>(
  aerodynamics: &VehicleAerodynamics<T, N>,
  state: &FlexibleState<T, N>,
  velocity: &Vector3<T>,
  environment: &AerodynamicEnvironment<T>,
  deflection: &[T; SURFACE_CAPACITY],
  exhaust: &[EngineExhaust<T>; ENGINE_SECTION_CAPACITY],
  factors: &AerodynamicFactors<T>,
  items: &mut impl LoadItems<T>) -> GeneralizedForce<T, N>
{
  let zero = T::zero();
  let half = T::from_f64(0.5);
  let mut total = GeneralizedForce::zero();
  // Axial force that enters ahead of the first k strips, N.
  let mut axial_force_ahead = [zero; STRIP_CAPACITY + 1];

  let mut apply = |motion: &SectionMotion<T>,
    section: &_,
    load: &AerodynamicLoad<T>|
  {
    let force = scale(&motion.to_body(&load.force), factors.force);
    let couple = scale(&motion.to_body(&load.moment), factors.force);
    let mapped = section_load(section, &motion.position, &force, &couple);
    items.add(section.station, &mapped.force, &mapped.torque);
    total = total.add(&mapped);
    force[0]
  };

  for face in &aerodynamics.end_faces
  {
    let motion = SectionMotion::new(&face.section, state);
    let local = motion.to_section(&add(velocity, &motion.velocity));
    let engines = match face.engine_section
    {
      Some(index) => exhaust[index],
      None => EngineExhaust::none(),
    };
    let load = aerodynamics.body.end_face_load(
      &face.face, &local, &engines, environment);
    axial_force_ahead[face.strips_behind] =
      axial_force_ahead[face.strips_behind]
      + apply(&motion, &face.section, &load);
  }
  for (surface, &deflection) in aerodynamics.surfaces.iter().zip(deflection)
  {
    let motion = SectionMotion::new(&surface.section, state);
    let local = motion.to_section(&add(velocity, &motion.velocity));
    let turning = motion.to_section(
      &add(&state.angular_velocity, &motion.rotation_rate));
    let load = surface_load(
      aerodynamics, surface, deflection, &local, &turning, environment);
    axial_force_ahead[surface.strips_behind] =
      axial_force_ahead[surface.strips_behind]
        + apply(&motion, &surface.section, &load);
  }

  let mut compression = [[zero; 3]; STRIP_CAPACITY];
  let mut ahead = zero;
  for (k, strip) in aerodynamics.strips.iter().enumerate().rev()
  {
    let motion = SectionMotion::new(&strip.section, state);
    let local = motion.to_section(&add(velocity, &motion.velocity));
    // d(omega x p + Phi eta')/dx - theta' x V, equation (6.4).
    let mut gradient =
      [zero, state.angular_velocity[2], -state.angular_velocity[1]];
    for i in 0..N
    {
      let rate = state.generalized_velocity[i];
      let bend = local[0] * state.generalized_displacement[i];
      gradient[1] = gradient[1] + strip.section.slope_y[i] * rate
        - strip.curvature_y[i] * bend;
      gradient[2] = gradient[2] + strip.section.slope_z[i] * rate
        - strip.curvature_z[i] * bend;
    }
    let flow = LocalFlow { velocity: local, velocity_gradient: gradient };
    let mut load =
      aerodynamics.body.strip_load(&strip.strip, &flow, environment);
    if factors.crossflow_drag != T::one()
    {
      load = load.add(&strip.strip.pressure_load(&additional_crossflow_force(
        aerodynamics, &strip.strip, &local, environment,
        factors.crossflow_drag)));
    }
    let axial = apply(&motion, &strip.section, &load);
    ahead = ahead + axial_force_ahead[k + 1];
    let carried = (ahead + half * axial) * strip.compressed_length;
    ahead = ahead + axial;
    // theta = (torsion, -w', v'), so this is P L (0, w', -v').
    compression[k] =
      [zero, -carried * motion.rotation[1], -carried * motion.rotation[2]];
  }
  for (strip, couple) in aerodynamics.strips.iter().zip(&compression)
  {
    for i in 0..N
    {
      total.generalized[i] =
        total.generalized[i] + couple_on_shape(&strip.section, couple, i);
    }
  }
  total
}

/// Thrust of all engines, section by section: equations (3.2) and (6.3) of the
/// note, and the work (6.6) of a thrust that does not act at O.
struct EngineLoads<T, const N: usize>
{
  total: GeneralizedForce<T, N>,
  exhaust: [EngineExhaust<T>; ENGINE_SECTION_CAPACITY],
}

fn engine_loads<T: RealField, const N: usize>(
  step: &StepConditions<T, N>,
  node: &EffectorNode<T>,
  state: &FlexibleState<T, N>,
  condition: &FlightCondition<T>,
  center: &Vector3<T>,
  gravity: &Vector3<T>,
  items: &mut impl LoadItems<T>) -> EngineLoads<T, N>
{
  let zero = T::zero();
  let vehicle = step.vehicle;
  let air = &condition.atmosphere;
  let sections = &vehicle.engine_sections;
  let mut ambient_pressure = [zero; ENGINE_SECTION_CAPACITY];
  for (pressure, section) in ambient_pressure.iter_mut().zip(sections)
  {
    // rho |g| up . (c - r_e) = -rho g . (c - r_e).
    let below = subtract(center, &[section.section.station, zero, zero]);
    *pressure = (air.pressure - air.density * dot(gravity, &below))
      .maximum(zero);
  }
  let mut force = [zero_vector(); ENGINE_SECTION_CAPACITY];
  let mut couple = [zero_vector(); ENGINE_SECTION_CAPACITY];
  let mut exhaust = [EngineExhaust::none(); ENGINE_SECTION_CAPACITY];
  for (i, engine) in vehicle.engines.iter().enumerate()
  {
    if !(node.chamber_pressure[i] > zero)
    {
      continue;
    }
    let k = engine.section;
    let output = engine_output(
      &engine.engine, step.dispersions.thrust * node.chamber_pressure[i],
      ambient_pressure[k]);
    let thrust = scale(&node.thrust_direction[i], output.thrust);
    let [y, z] = engine.lateral_position;
    force[k] = add(&force[k], &thrust);
    couple[k] = add(&couple[k], &cross(&[zero, y, z], &thrust));
    if output.thrust > zero
    {
      exhaust[k].thrust = exhaust[k].thrust + output.thrust;
      exhaust[k].exit_area = exhaust[k].exit_area + engine.engine.exit_area;
    }
  }
  let mut total = GeneralizedForce::zero();
  for (k, section) in sections.iter().enumerate()
  {
    let motion = SectionMotion::new(&section.section, state);
    let force = motion.to_body(&force[k]);
    let couple = motion.to_body(&couple[k]);
    let mut load =
      section_load(&section.section, &motion.position, &force, &couple);
    items.add(section.section.station, &load.force, &load.torque);
    for i in 0..N
    {
      for j in 0..N
      {
        load.generalized[i] = load.generalized[i] - force[0]
          * section.slope_products[i][j] * state.generalized_displacement[j];
      }
    }
    total = total.add(&load);
  }
  EngineLoads { total, exhaust }
}

/// The specific acceleration of the liquid at a slosh mass, m/s^2: axial, and
/// the two lateral components, equations (6.9) and (6.10) of the note.
pub(super) fn slosh_acceleration<T: RealField, const N: usize>(
  slosh: &SloshParameters<T>,
  mass: &MassProperties<T, N>,
  external: &GeneralizedForce<T, N>,
  center: &Vector3<T>,
  angular_velocity: &Vector3<T>) -> Vector3<T>
{
  let integrals = &mass.integrals;
  let total_mass = integrals.mass;
  let [p, q, r] = *angular_velocity;
  let arm = slosh.station - center[0];
  let torque = subtract(&external.torque, &cross(center, &external.force));
  let [x, y, z] = *center;
  let inertia_x = integrals.inertia[0][0] - total_mass * (y * y + z * z);
  let inertia_y = integrals.inertia[1][1] - total_mass * (x * x + z * z);
  let inertia_z = integrals.inertia[2][2] - total_mass * (x * x + y * y);
  // Euler's equations. For a slender vehicle the products of rates here all but
  // cancel those of the centripetal acceleration below.
  let pitching = (torque[1] + (inertia_z - inertia_x) * p * r) / inertia_y;
  let yawing = (torque[2] + (inertia_x - inertia_y) * p * q) / inertia_z;
  [
    external.force[0] / total_mass - (q * q + r * r) * arm,
    external.force[1] / total_mass + (yawing + p * q) * arm,
    external.force[2] / total_mass - (pitching - p * r) * arm,
  ]
}

/// Whether the slosh model holds, equation (6.11).
fn slosh_model_holds<T: RealField>(
  slosh: &SloshParameters<T>,
  acceleration: &Vector3<T>) -> bool
{
  let [axial, y, z] = *acceleration;
  let lateral = (y * y + z * z).square_root();
  !slosh.bulkhead_near_surface && axial > T::zero()
    && axial >= slosh.minimum_axial_acceleration
    && lateral <= T::from_f64(SURFACE_TILT_LIMIT) * axial
}

/// Every load at one instant.
///
/// `slosh_is_held` is the decision (6.11) of the first stage of the step; None
/// decides it here.
pub fn vehicle_loads<T: RealField, const N: usize>(
  step: &StepConditions<T, N>,
  node: &EffectorNode<T>,
  state: &FlexibleState<T, N>,
  slosh_is_held: Option<&[bool; TANK_CAPACITY]>,
  items: &mut impl LoadItems<T>) -> VehicleLoads<T, N>
{
  let vehicle = step.vehicle;
  let mass = step.mass;
  let rotation = rotation_matrix(&state.quaternion);
  let center = center_of_mass(mass, state, &rotation);
  let condition = step.environment.condition_at(
    step.dispersions, step.turbulence.as_ref(), &center.position,
    &center.velocity);
  let gravity_inertial =
    gravitational_acceleration(&step.environment.planet, &center.position);
  let gravity = transpose_vector_product(&rotation, &gravity_inertial);
  let air_velocity =
    transpose_vector_product(&rotation, &condition.air_relative_velocity);

  let engines = engine_loads(
    step, node, state, &condition, &center.offset, &gravity, items);
  let mut external = engines.total;
  if let Some(aerodynamics) = &vehicle.aerodynamics
  {
    if condition.dynamic_pressure > T::zero()
    {
      external = external.add(&aerodynamic_loads(
        aerodynamics, state,
        &subtract(&air_velocity, &center.relative_velocity),
        &aerodynamic_environment(aerodynamics, &condition), &node.deflection,
        &engines.exhaust, &AerodynamicFactors::of(step.dispersions), items));
    }
  }

  let mut total = external
    .add(&GeneralizedForce::uniform_gravity(
      &mass.integrals, state, &gravity_inertial))
    .add(&vehicle.structural_model.generalized_force(state))
    .add(&step.internal_flow.generalized_force(state));

  // K - a G, equation (6.6).
  let axial = external.force[0] / mass.integrals.mass;
  for i in 0..N
  {
    for j in 0..N
    {
      total.generalized[i] = total.generalized[i] + axial
        * mass.geometric_stiffness[i][j] * state.generalized_displacement[j];
    }
  }

  let mut held = [false; TANK_CAPACITY];
  for (k, slosh) in mass.slosh.iter().enumerate()
  {
    let Some(slosh) = slosh else { continue };
    let acceleration = slosh_acceleration(
      slosh, mass, &external, &center.offset, &state.angular_velocity);
    held[k] = match slosh_is_held
    {
      Some(decided) => decided[k],
      None => !slosh_model_holds(slosh, &acceleration),
    };
    let (stiffness, damping) = if held[k]
    {
      let pressing = norm(&acceleration)
        .maximum(T::from_f64(HOLDING_ACCELERATION));
      let stiffness = slosh.holding_stiffness_per_acceleration * pressing;
      let two = T::from_f64(2.0);
      (stiffness, two * (stiffness * slosh.mass).square_root())
    }
    else
    {
      // The later stages of a step can come out slightly below zero.
      let axial = acceleration[0].maximum(T::zero());
      let root = axial.square_root();
      (
        slosh.stiffness_per_acceleration * axial,
        slosh.viscous_damping * root.square_root()
          + slosh.baffle_damping * root,
      )
    };
    for i in [slosh.coordinates.y, slosh.coordinates.z]
    {
      total.generalized[i] = total.generalized[i]
        - stiffness * state.generalized_displacement[i]
        - damping * state.generalized_velocity[i];
    }
  }

  if step.jet_couple != zero_vector()
  {
    let motion = SectionMotion::new(&vehicle.jet_section, state);
    let load = section_load(
      &vehicle.jet_section, &motion.position, &zero_vector(),
      &step.jet_couple);
    items.add(vehicle.jet_section.station, &load.force, &load.torque);
    total = total.add(&load);
  }

  VehicleLoads
  {
    total,
    external_force: external.force,
    thrust: engines.total.force,
    condition,
    air_velocity,
    gravity,
    slosh_is_held: held,
  }
}
