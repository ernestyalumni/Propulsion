//------------------------------------------------------------------------------
/// \file SectionLoad.h
/// \brief The motion of a cross-section of the flexible vehicle, and a force
///   and a couple on it.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 3. A
/// section moves by (u, v, w) and turns by theta = (torsion, -w', v'), equation
/// (30) of the flexible-body note. Everything mounted at one station shares
/// both, so the loads of thirty-three engines are added up first and applied
/// once.
///
/// Rust twin: cosmos_flight::simulation::section_load.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_SECTION_LOAD_H
#define FLIGHT_SIMULATION_SECTION_LOAD_H

#include "Dynamics/FlexibleBody/BeamSection.h"
#include "Dynamics/FlexibleBody/GeneralizedForce.h"
#include "Dynamics/FlexibleBody/State.h"

#include <concepts>
#include <type_traits>

namespace Flight
{
namespace Simulation
{

using Algebra::FixedSize::Matrix3;
using Algebra::FixedSize::Quaternion;
using Algebra::FixedSize::Vector3;
using Dynamics::FlexibleBody::BeamSection;
using Dynamics::FlexibleBody::FlexibleState;
using Dynamics::FlexibleBody::GeneralizedForce;

/// Where a section is and how it moves, in body components.
template <std::floating_point Field = double>
struct SectionMotion
{
  /// The point of the axis, from O, m.
  Vector3<Field> position;
  /// theta, the small rotation of the section against the body axes, rad.
  Vector3<Field> rotation;
  /// omega x p + Phi eta', m/s: the velocity of the point without that of O.
  Vector3<Field> velocity;
  /// theta', rad/s.
  Vector3<Field> rotation_rate;

  /// Equation (3.1) of the note.
  template <int N>
  COSMOS_HOST_DEVICE static SectionMotion of(
    const BeamSection<Field, N>& section,
    const FlexibleState<Field, N>& state)
  {
    using namespace Algebra::FixedSize;
    const Field zero {static_cast<Field>(0)};
    SectionMotion motion;
    motion.position = Vector3<Field> {{section.station, zero, zero}};
    motion.rotation = zero_vector<Field>();
    motion.rotation_rate = zero_vector<Field>();
    Vector3<Field> displacement_rate {zero_vector<Field>()};
    for (int i {0}; i < N; ++i)
    {
      const Vector3<Field> shape {{
        section.axial[i], section.lateral_y[i], section.lateral_z[i]}};
      const Vector3<Field> turn {{
        section.torsion[i], -section.slope_z[i], section.slope_y[i]}};
      const Field eta {state.generalized_displacement[i]};
      const Field rate {state.generalized_velocity[i]};
      for (int k {0}; k < 3; ++k)
      {
        motion.position[k] += shape[k] * eta;
        displacement_rate[k] += shape[k] * rate;
        motion.rotation[k] += turn[k] * eta;
        motion.rotation_rate[k] += turn[k] * rate;
      }
    }
    motion.velocity = add(
      cross(state.angular_velocity, motion.position), displacement_rate);
    return motion;
  }

  /// A vector given in the axes of the section, in body axes. First order in
  /// the rotation, as the shapes are.
  COSMOS_HOST_DEVICE Vector3<Field> to_body(const Vector3<Field>& vector) const
  {
    return Algebra::FixedSize::add(
      vector, Algebra::FixedSize::cross(rotation, vector));
  }

  /// A vector given in body axes, in the axes of the section.
  COSMOS_HOST_DEVICE Vector3<Field> to_section(
    const Vector3<Field>& vector) const
  {
    return Algebra::FixedSize::subtract(
      vector, Algebra::FixedSize::cross(rotation, vector));
  }
};

/// c . theta_i: the work of a couple on shape i, per unit eta_i.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE Field couple_on_shape(
  const BeamSection<Field, N>& section,
  const Vector3<Field>& couple,
  const int i)
{
  return couple[0] * section.torsion[i] - couple[1] * section.slope_z[i] +
    couple[2] * section.slope_y[i];
}

/// The force `force` (N) at the axis point of a section together with the
/// couple `couple` (N m) on the section, both in their present direction in
/// body components: equation (3.2) of the note,
/// F = f, T = p x f + c, Q_i = f . (u_i, v_i, w_i) + c . theta_i.
///
/// Its power is f . (velocity of the point) + c . (omega + theta').
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE GeneralizedForce<Field, N> section_load(
  const BeamSection<Field, N>& section,
  const Vector3<Field>& position,
  const Vector3<Field>& force,
  const Vector3<Field>& couple)
{
  GeneralizedForce<Field, N> load;
  load.force = force;
  load.torque = Algebra::FixedSize::add(
    Algebra::FixedSize::cross(position, force), couple);
  for (int i {0}; i < N; ++i)
  {
    load.generalized[i] = force[0] * section.axial[i] +
      force[1] * section.lateral_y[i] + force[2] * section.lateral_z[i] +
      couple_on_shape(section, couple, i);
  }
  return load;
}

static_assert(std::is_trivially_copyable_v<SectionMotion<double>>);
static_assert(std::is_aggregate_v<SectionMotion<double>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_SECTION_LOAD_H
