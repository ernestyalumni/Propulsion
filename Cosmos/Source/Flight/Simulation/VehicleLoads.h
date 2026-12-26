//------------------------------------------------------------------------------
/// \file VehicleLoads.h
/// \brief Every load on the vehicle at one instant.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 6.
/// Rust twin: cosmos_flight::simulation::loads.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_VEHICLE_LOADS_H
#define FLIGHT_SIMULATION_VEHICLE_LOADS_H

#include "Aerodynamics/AxialForce.h"
#include "Aerodynamics/Environment.h"
#include "Aerodynamics/SlenderBody.h"
#include "Flight/Simulation/Effectors.h"
#include "Flight/Simulation/FlightEnvironment.h"
#include "Flight/Simulation/MassProperties.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Flight
{
namespace Simulation
{

using Aerodynamics::AerodynamicEnvironment;
using Aerodynamics::AerodynamicLoad;
using Aerodynamics::EngineExhaust;

/// ESTIMATE, m/s^2: liquid outside the range of the slosh model is held as if
/// at least this acceleration pressed it on a wall. In a coast the true liquid
/// drifts; the value brings it to rest within a few seconds in a tank of some
/// metres. Equation (6.12) of the note.
inline constexpr double HOLDING_ACCELERATION {1.0};

/// Receives external loads one by one: here for everyone who needs only the
/// sum. add(station, force, torque) gets a force (N) and its torque about O
/// (N m), couple included, that enter the vehicle at a station (m), in body
/// components.
struct NoLoadItems
{
  template <std::floating_point Field>
  COSMOS_HOST_DEVICE void add(
    const Field,
    const Vector3<Field>&,
    const Vector3<Field>&)
  {
  }
};

/// What stays the same during one step.
template <std::floating_point Field, int N>
struct StepConditions
{
  const FlightVehicle<Field, N>* vehicle;
  const FlightEnvironment<Field>* environment;
  const FlightDispersions<Field>* dispersions;
  const MassProperties<Field, N>* mass;
  InternalFlow<Field> internal_flow;
  /// N m, body components.
  Vector3<Field> jet_couple;
  /// Null for none.
  const DrydenState<Field>* turbulence;
};

/// The sum of all loads, and what else came out on the way.
template <std::floating_point Field, int N>
struct VehicleLoads
{
  /// The right side of the equations of motion.
  GeneralizedForce<Field, N> total;
  /// Engines and air, N, body components. Over the mass it is what an
  /// accelerometer reads.
  Vector3<Field> external_force;
  /// Of all engines, N, body components.
  Vector3<Field> thrust;
  /// At the centre of mass.
  FlightCondition<Field> condition;
  /// Of the centre of mass through the air, body components, m/s.
  Vector3<Field> air_velocity;
  /// m/s^2, body components.
  Vector3<Field> gravity;
  /// Which tanks hold liquid that the slosh model does not describe.
  bool slosh_is_held[TANK_CAPACITY];
};

/// Where the centre of mass is and how it moves: equation (6.1) of the note.
template <std::floating_point Field = double>
struct CenterOfMass
{
  /// From O, body components, m.
  Vector3<Field> offset;
  /// Velocity relative to O, body components, m/s.
  Vector3<Field> relative_velocity;
  /// Inertial components, m and m/s.
  Vector3<Field> position;
  Vector3<Field> velocity;
};

/// Equation (6.1).
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE CenterOfMass<Field> center_of_mass(
  const MassProperties<Field, N>& mass,
  const FlexibleState<Field, N>& state,
  const Matrix3<Field>& rotation)
{
  using namespace Algebra::FixedSize;
  const ShapeIntegrals<Field, N>& integrals {mass.integrals};
  const Field reciprocal {static_cast<Field>(1) / integrals.mass};
  CenterOfMass<Field> center;
  center.offset = scale(
    integrals.first_moment_at(state.generalized_displacement), reciprocal);
  center.relative_velocity = cross(state.angular_velocity, center.offset);
  for (int i {0}; i < N; ++i)
  {
    center.relative_velocity = add_scaled(
      center.relative_velocity, reciprocal * state.generalized_velocity[i],
      integrals.translation_coupling[i]);
  }
  center.position =
    add(state.position, matrix_vector_product(rotation, center.offset));
  center.velocity = add(
    state.velocity, matrix_vector_product(rotation, center.relative_velocity));
  return center;
}

/// The factors on aerodynamic loads.
template <std::floating_point Field = double>
struct AerodynamicFactors
{
  Field force;
  Field crossflow_drag;

  COSMOS_HOST_DEVICE static AerodynamicFactors nominal()
  {
    return AerodynamicFactors {static_cast<Field>(1), static_cast<Field>(1)};
  }

  COSMOS_HOST_DEVICE static AerodynamicFactors of(
    const FlightDispersions<Field>& dispersions)
  {
    return AerodynamicFactors {
      dispersions.aerodynamic_force, dispersions.crossflow_drag};
  }
};

/// The air and the skin around a vehicle in a flight condition.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE AerodynamicEnvironment<Field> aerodynamic_environment(
  const VehicleAerodynamics<Field, N>& aerodynamics,
  const FlightCondition<Field>& condition)
{
  AerodynamicEnvironment<Field> environment {
    AerodynamicEnvironment<Field>::with_insulated_wall(
      condition.atmosphere, condition.airspeed)};
  environment.wall_temperature = Aerodynamics::minimum(
    environment.wall_temperature, aerodynamics.maximum_wall_temperature);
  return environment;
}

/// What a changed crossflow drag adds to the force on a strip, equation (6.5),
/// N, in the axes of the section.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE Vector3<Field> additional_crossflow_force(
  const VehicleAerodynamics<Field, N>& aerodynamics,
  const Aerodynamics::AerodynamicStrip<Field>& strip,
  const Vector3<Field>& velocity,
  const AerodynamicEnvironment<Field>& environment,
  const Field factor)
{
  const Field one {static_cast<Field>(1)};
  const Aerodynamics::BodyAerodynamics<Field>& body {aerodynamics.body};
  const auto& coefficients = body.coefficients();
  const Atmosphere::AtmosphereState<Field>& air {environment.atmosphere};
  const Field across {
    std::sqrt(velocity[1] * velocity[1] + velocity[2] * velocity[2])};
  const Field newtonian_share {Aerodynamics::smooth_step(
    Algebra::FixedSize::norm(velocity) / air.speed_of_sound,
    static_cast<Field>(Aerodynamics::newtonian_blend_start_mach),
    static_cast<Field>(Aerodynamics::newtonian_blend_end_mach))};
  const Field weight {(factor - one) * (one - newtonian_share) *
    (one - body.bridging(environment).normal)};
  const Field mach {across / air.speed_of_sound};
  const Field reynolds {
    air.density * across * body.diameter() / air.dynamic_viscosity};
  const Field slenderness {std::log(body.length() / body.diameter())};
  const Field section_drag {
    coefficients.end_factor(
      mach, coefficients.low_speed_end_factor.value(slenderness)) *
    coefficients.crossflow_drag(mach, reynolds)};
  return Algebra::FixedSize::scale(
    Aerodynamics::crossflow_strip_force(
      strip, velocity, air.density, section_drag),
    weight);
}

/// The load on one flap or fin about the axis point of its section, in the axes
/// of the section, from the motion of that point through the air, m/s, and the
/// angular velocity of the section, rad/s, in the same axes.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE AerodynamicLoad<Field> surface_load(
  const VehicleAerodynamics<Field, N>& aerodynamics,
  const SurfaceSection<Field, N>& surface,
  const Field deflection,
  const Vector3<Field>& velocity,
  const Vector3<Field>& angular_velocity,
  const AerodynamicEnvironment<Field>& environment)
{
  using namespace Algebra::FixedSize;
  const Field zero {static_cast<Field>(0)};
  const Vector3<Field> attachment {{surface.section.station, zero, zero}};
  const auto velocity_at = [&](const Vector3<Field>& point)
  {
    return add(
      velocity, cross(angular_velocity, subtract(point, attachment)));
  };
  if (surface.geometry.kind == ControlSurfaceKind::Flap)
  {
    const Aerodynamics::FlapSurface<Field>& flap {surface.geometry.flap};
    return aerodynamics.body.flap_load(
      flap, deflection, velocity_at(flap.centroid(deflection)), environment)
      .load.about(subtract(flap.hinge_position, attachment));
  }
  const Aerodynamics::GridFin<Field>& fin {surface.geometry.grid_fin};
  const AerodynamicLoad<Field> at_fin {
    aerodynamics.body.grid_fin_force(
      fin, deflection, velocity_at(fin.position), environment),
    zero_vector<Field>()};
  return at_fin.about(subtract(fin.position, attachment));
}

/// Maps the load of one part of the outer surface, given in the axes of its
/// section, adds it to `total` and to `items`, and returns its axial force, N.
template <std::floating_point Field, int N, typename LoadItems>
COSMOS_HOST_DEVICE Field apply_aerodynamic_load(
  const SectionMotion<Field>& motion,
  const BeamSection<Field, N>& section,
  const AerodynamicLoad<Field>& load,
  const Field factor,
  GeneralizedForce<Field, N>& total,
  LoadItems& items)
{
  using Algebra::FixedSize::scale;
  const Vector3<Field> force {scale(motion.to_body(load.force), factor)};
  const Vector3<Field> couple {scale(motion.to_body(load.moment), factor)};
  const GeneralizedForce<Field, N> mapped {
    section_load(section, motion.position, force, couple)};
  items.add(section.station, mapped.force, mapped.torque);
  total = total.add(mapped);
  return force[0];
}

/// The load of the air on the whole vehicle with the couples (6.8) of its axial
/// part. `velocity` is that of O through the air, body components, m/s.
template <std::floating_point Field, int N, typename LoadItems>
COSMOS_HOST_DEVICE GeneralizedForce<Field, N> aerodynamic_loads(
  const VehicleAerodynamics<Field, N>& aerodynamics,
  const FlexibleState<Field, N>& state,
  const Vector3<Field>& velocity,
  const AerodynamicEnvironment<Field>& environment,
  const Field (&deflection)[SURFACE_CAPACITY],
  const EngineExhaust<Field> (&exhaust)[ENGINE_SECTION_CAPACITY],
  const AerodynamicFactors<Field>& factors,
  LoadItems& items)
{
  using Algebra::FixedSize::add;
  const Field zero {static_cast<Field>(0)};
  const Field half {static_cast<Field>(0.5)};
  GeneralizedForce<Field, N> total {GeneralizedForce<Field, N>::zero()};
  // Axial force that enters ahead of the first k strips, N.
  Field axial_force_ahead[STRIP_CAPACITY + 1];
  for (int k {0}; k <= STRIP_CAPACITY; ++k)
  {
    axial_force_ahead[k] = zero;
  }

  for (int k {0}; k < aerodynamics.end_face_count; ++k)
  {
    const EndFaceSection<Field, N>& face {aerodynamics.end_faces[k]};
    const auto motion = SectionMotion<Field>::of(face.section, state);
    const Vector3<Field> local {
      motion.to_section(add(velocity, motion.velocity))};
    const EngineExhaust<Field> engines {
      face.engine_section == NO_ENGINE_SECTION ?
        EngineExhaust<Field>::none() : exhaust[face.engine_section]};
    axial_force_ahead[face.strips_behind] += apply_aerodynamic_load(
      motion, face.section,
      aerodynamics.body.end_face_load(face.face, local, engines, environment),
      factors.force, total, items);
  }
  for (int k {0}; k < aerodynamics.surface_count; ++k)
  {
    const SurfaceSection<Field, N>& surface {aerodynamics.surfaces[k]};
    const auto motion = SectionMotion<Field>::of(surface.section, state);
    const Vector3<Field> local {
      motion.to_section(add(velocity, motion.velocity))};
    const Vector3<Field> turning {motion.to_section(
      add(state.angular_velocity, motion.rotation_rate))};
    axial_force_ahead[surface.strips_behind] += apply_aerodynamic_load(
      motion, surface.section,
      surface_load(
        aerodynamics, surface, deflection[k], local, turning, environment),
      factors.force, total, items);
  }

  Field ahead {zero};
  for (int k {aerodynamics.strip_count - 1}; k >= 0; --k)
  {
    const StripSection<Field, N>& strip {aerodynamics.strips[k]};
    const auto motion = SectionMotion<Field>::of(strip.section, state);
    const Vector3<Field> local {
      motion.to_section(add(velocity, motion.velocity))};
    // d(omega x p + Phi eta')/dx - theta' x V, equation (6.4).
    Vector3<Field> gradient {{
      zero, state.angular_velocity[2], -state.angular_velocity[1]}};
    for (int i {0}; i < N; ++i)
    {
      const Field rate {state.generalized_velocity[i]};
      const Field bend {local[0] * state.generalized_displacement[i]};
      gradient[1] +=
        strip.section.slope_y[i] * rate - strip.curvature_y[i] * bend;
      gradient[2] +=
        strip.section.slope_z[i] * rate - strip.curvature_z[i] * bend;
    }
    AerodynamicLoad<Field> load {aerodynamics.body.strip_load(
      strip.strip, Aerodynamics::LocalFlow<Field> {local, gradient},
      environment)};
    if (factors.crossflow_drag != static_cast<Field>(1))
    {
      load = load.add(strip.strip.pressure_load(additional_crossflow_force(
        aerodynamics, strip.strip, local, environment,
        factors.crossflow_drag)));
    }
    const Field axial {apply_aerodynamic_load(
      motion, strip.section, load, factors.force, total, items)};
    ahead += axial_force_ahead[k + 1];
    const Field carried {(ahead + half * axial) * strip.compressed_length};
    ahead += axial;
    // theta = (torsion, -w', v'), so this is P L (0, w', -v').
    const Vector3<Field> compression {{
      zero, -carried * motion.rotation[1], -carried * motion.rotation[2]}};
    for (int i {0}; i < N; ++i)
    {
      total.generalized[i] += couple_on_shape(strip.section, compression, i);
    }
  }
  return total;
}

/// Thrust of all engines, section by section: equations (3.2) and (6.3) of the
/// note, and the work (6.6) of a thrust that does not act at O. Fills `exhaust`
/// with what each section sends out.
template <std::floating_point Field, int N, typename LoadItems>
COSMOS_HOST_DEVICE GeneralizedForce<Field, N> engine_loads(
  const StepConditions<Field, N>& step,
  const EffectorNode<Field>& node,
  const FlexibleState<Field, N>& state,
  const FlightCondition<Field>& condition,
  const Vector3<Field>& center,
  const Vector3<Field>& gravity,
  EngineExhaust<Field> (&exhaust)[ENGINE_SECTION_CAPACITY],
  LoadItems& items)
{
  using namespace Algebra::FixedSize;
  const Field zero {static_cast<Field>(0)};
  const FlightVehicle<Field, N>& vehicle {*step.vehicle};
  const Atmosphere::AtmosphereState<Field>& air {condition.atmosphere};
  Field ambient_pressure[ENGINE_SECTION_CAPACITY];
  Vector3<Field> section_force[ENGINE_SECTION_CAPACITY];
  Vector3<Field> section_couple[ENGINE_SECTION_CAPACITY];
  for (int k {0}; k < ENGINE_SECTION_CAPACITY; ++k)
  {
    ambient_pressure[k] = zero;
    section_force[k] = zero_vector<Field>();
    section_couple[k] = zero_vector<Field>();
    exhaust[k] = EngineExhaust<Field>::none();
  }
  for (int k {0}; k < vehicle.engine_section_count; ++k)
  {
    // rho |g| up . (c - r_e) = -rho g . (c - r_e).
    const Vector3<Field> below {subtract(
      center,
      Vector3<Field> {{
        vehicle.engine_sections[k].section.station, zero, zero}})};
    ambient_pressure[k] = Aerodynamics::maximum(
      air.pressure - air.density * dot(gravity, below), zero);
  }
  for (int i {0}; i < vehicle.engine_count; ++i)
  {
    if (!(node.chamber_pressure[i] > zero))
    {
      continue;
    }
    const InstalledEngine<Field>& engine {vehicle.engines[i]};
    const int k {engine.section};
    const Field force {Propulsion::LiquidRocketEngine::engine_output(
      engine.engine, step.dispersions->thrust * node.chamber_pressure[i],
      ambient_pressure[k]).thrust};
    const Vector3<Field> thrust {scale(node.thrust_direction[i], force)};
    section_force[k] = add(section_force[k], thrust);
    section_couple[k] = add(
      section_couple[k],
      cross(
        Vector3<Field> {{
          zero, engine.lateral_position[0], engine.lateral_position[1]}},
        thrust));
    if (force > zero)
    {
      exhaust[k].thrust += force;
      exhaust[k].exit_area += engine.engine.exit_area;
    }
  }
  GeneralizedForce<Field, N> total {GeneralizedForce<Field, N>::zero()};
  for (int k {0}; k < vehicle.engine_section_count; ++k)
  {
    const EngineSection<Field, N>& section {vehicle.engine_sections[k]};
    const auto motion = SectionMotion<Field>::of(section.section, state);
    const Vector3<Field> force {motion.to_body(section_force[k])};
    const Vector3<Field> couple {motion.to_body(section_couple[k])};
    GeneralizedForce<Field, N> load {
      section_load(section.section, motion.position, force, couple)};
    items.add(section.section.station, load.force, load.torque);
    for (int i {0}; i < N; ++i)
    {
      for (int j {0}; j < N; ++j)
      {
        load.generalized[i] -= force[0] * section.slope_products[i][j] *
          state.generalized_displacement[j];
      }
    }
    total = total.add(load);
  }
  return total;
}

/// The specific acceleration of the liquid at a slosh mass, m/s^2: axial, and
/// the two lateral components, equations (6.9) and (6.10) of the note.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE Vector3<Field> slosh_acceleration(
  const SloshParameters<Field>& slosh,
  const MassProperties<Field, N>& mass,
  const GeneralizedForce<Field, N>& external,
  const Vector3<Field>& center,
  const Vector3<Field>& angular_velocity)
{
  const ShapeIntegrals<Field, N>& integrals {mass.integrals};
  const Field total_mass {integrals.mass};
  const Field p {angular_velocity[0]};
  const Field q {angular_velocity[1]};
  const Field r {angular_velocity[2]};
  const Field arm {slosh.station - center[0]};
  const Vector3<Field> torque {Algebra::FixedSize::subtract(
    external.torque, Algebra::FixedSize::cross(center, external.force))};
  const Field x {center[0]};
  const Field y {center[1]};
  const Field z {center[2]};
  const Field inertia_x {
    integrals.inertia[0][0] - total_mass * (y * y + z * z)};
  const Field inertia_y {
    integrals.inertia[1][1] - total_mass * (x * x + z * z)};
  const Field inertia_z {
    integrals.inertia[2][2] - total_mass * (x * x + y * y)};
  // Euler's equations. For a slender vehicle the products of rates here all but
  // cancel those of the centripetal acceleration below.
  const Field pitching {
    (torque[1] + (inertia_z - inertia_x) * p * r) / inertia_y};
  const Field yawing {
    (torque[2] + (inertia_x - inertia_y) * p * q) / inertia_z};
  return Vector3<Field> {{
    external.force[0] / total_mass - (q * q + r * r) * arm,
    external.force[1] / total_mass + (yawing + p * q) * arm,
    external.force[2] / total_mass - (pitching - p * r) * arm}};
}

/// Whether the slosh model holds, equation (6.11).
template <std::floating_point Field>
COSMOS_HOST_DEVICE bool slosh_model_holds(
  const SloshParameters<Field>& slosh,
  const Vector3<Field>& acceleration)
{
  const Field axial {acceleration[0]};
  const Field lateral {std::sqrt(
    acceleration[1] * acceleration[1] + acceleration[2] * acceleration[2])};
  return !slosh.bulkhead_near_surface && axial > static_cast<Field>(0) &&
    axial >= slosh.minimum_axial_acceleration &&
    lateral <= static_cast<Field>(
      Dynamics::PropellantSlosh::surface_tilt_limit) * axial;
}

/// Spring and damper of one slosh mass: equations (4.7), (4.8) and (6.12).
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE void add_slosh_restoring_force(
  const SloshParameters<Field>& slosh,
  const Vector3<Field>& acceleration,
  const bool is_held,
  const FlexibleState<Field, N>& state,
  GeneralizedForce<Field, N>& total)
{
  Field stiffness;
  Field damping;
  if (is_held)
  {
    const Field pressing {Aerodynamics::maximum(
      Algebra::FixedSize::norm(acceleration),
      static_cast<Field>(HOLDING_ACCELERATION))};
    stiffness = slosh.holding_stiffness_per_acceleration * pressing;
    damping = static_cast<Field>(2) * std::sqrt(stiffness * slosh.mass);
  }
  else
  {
    // The later stages of a step can come out slightly below zero.
    const Field axial {
      Aerodynamics::maximum(acceleration[0], static_cast<Field>(0))};
    const Field root {std::sqrt(axial)};
    stiffness = slosh.stiffness_per_acceleration * axial;
    damping =
      slosh.viscous_damping * std::sqrt(root) + slosh.baffle_damping * root;
  }
  const int coordinates[2] {slosh.coordinates.y, slosh.coordinates.z};
  for (const int i : coordinates)
  {
    total.generalized[i] = total.generalized[i] -
      stiffness * state.generalized_displacement[i] -
      damping * state.generalized_velocity[i];
  }
}

/// Every load at one instant.
///
/// `held_since_first_stage` is the decision (6.11) of the first stage of the
/// step, one entry per tank; null decides it here.
template <std::floating_point Field, int N, typename LoadItems>
COSMOS_HOST_DEVICE void vehicle_loads(
  const StepConditions<Field, N>& step,
  const EffectorNode<Field>& node,
  const FlexibleState<Field, N>& state,
  const bool* const held_since_first_stage,
  LoadItems& items,
  VehicleLoads<Field, N>& result)
{
  using namespace Algebra::FixedSize;
  const FlightVehicle<Field, N>& vehicle {*step.vehicle};
  const MassProperties<Field, N>& mass {*step.mass};
  const Matrix3<Field> rotation {rotation_matrix(state.quaternion)};
  const CenterOfMass<Field> center {center_of_mass(mass, state, rotation)};
  const FlightCondition<Field> condition {step.environment->condition_at(
    *step.dispersions, step.turbulence, center.position, center.velocity)};
  const Vector3<Field> gravity_inertial {Atmosphere::gravitational_acceleration(
    step.environment->planet, center.position)};
  const Vector3<Field> gravity {
    transpose_vector_product(rotation, gravity_inertial)};
  const Vector3<Field> air_velocity {
    transpose_vector_product(rotation, condition.air_relative_velocity)};

  EngineExhaust<Field> exhaust[ENGINE_SECTION_CAPACITY];
  const GeneralizedForce<Field, N> engines {engine_loads(
    step, node, state, condition, center.offset, gravity, exhaust, items)};
  GeneralizedForce<Field, N> external {engines};
  if (vehicle.has_aerodynamics &&
    condition.dynamic_pressure > static_cast<Field>(0))
  {
    external = external.add(aerodynamic_loads(
      vehicle.aerodynamics, state,
      subtract(air_velocity, center.relative_velocity),
      aerodynamic_environment(vehicle.aerodynamics, condition),
      node.deflection, exhaust,
      AerodynamicFactors<Field>::of(*step.dispersions), items));
  }

  GeneralizedForce<Field, N> total {external
    .add(GeneralizedForce<Field, N>::uniform_gravity(
      mass.integrals, state, gravity_inertial))
    .add(vehicle.structural_model.generalized_force(state))
    .add(step.internal_flow.generalized_force(state))};

  // K - a G, equation (6.6).
  const Field axial {external.force[0] / mass.integrals.mass};
  for (int i {0}; i < N; ++i)
  {
    for (int j {0}; j < N; ++j)
    {
      total.generalized[i] += axial * mass.geometric_stiffness[i][j] *
        state.generalized_displacement[j];
    }
  }

  for (int k {0}; k < TANK_CAPACITY; ++k)
  {
    result.slosh_is_held[k] = false;
    if (!mass.has_slosh[k])
    {
      continue;
    }
    const SloshParameters<Field>& slosh {mass.slosh[k]};
    const Vector3<Field> acceleration {slosh_acceleration(
      slosh, mass, external, center.offset, state.angular_velocity)};
    result.slosh_is_held[k] = held_since_first_stage != nullptr ?
      held_since_first_stage[k] : !slosh_model_holds(slosh, acceleration);
    add_slosh_restoring_force(
      slosh, acceleration, result.slosh_is_held[k], state, total);
  }

  const Field zero {static_cast<Field>(0)};
  const Vector3<Field>& couple {step.jet_couple};
  if (couple[0] != zero || couple[1] != zero || couple[2] != zero)
  {
    const auto motion =
      SectionMotion<Field>::of(vehicle.jet_section, state);
    const GeneralizedForce<Field, N> load {section_load(
      vehicle.jet_section, motion.position, zero_vector<Field>(), couple)};
    items.add(vehicle.jet_section.station, load.force, load.torque);
    total = total.add(load);
  }

  result.total = total;
  result.external_force = external.force;
  result.thrust = engines.force;
  result.condition = condition;
  result.air_velocity = air_velocity;
  result.gravity = gravity;
}

static_assert(std::is_trivially_copyable_v<StepConditions<double, 3>>);
static_assert(std::is_trivially_copyable_v<VehicleLoads<double, 3>>);
static_assert(std::is_trivially_copyable_v<CenterOfMass<double>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_VEHICLE_LOADS_H
