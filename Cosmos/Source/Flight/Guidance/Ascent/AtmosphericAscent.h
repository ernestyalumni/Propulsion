//------------------------------------------------------------------------------
/// \file AtmosphericAscent.h
/// \brief Vertical rise, pitch-over and gravity turn, or a pitch table.
///
/// Derivation: documents/derivations/AscentGuidance.md, section 5. In a gravity
/// turn the thrust points along the velocity v_a relative to the air, so that
/// gravity alone turns the path, Wie Eqs. (4.21). In inertial components the
/// direction u = v_a / |v_a| changes at the rate
///
///   u' = (1 - u u^T) (g - Omega x (v_a + Omega x r)) / |v_a|.
///
/// The command follows its target no faster than the program allows.
///
/// Rust twin: cosmos_flight::guidance::ascent, atmospheric_ascent.rs.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_ASCENT_ATMOSPHERIC_ASCENT_H
#define FLIGHT_GUIDANCE_ASCENT_ATMOSPHERIC_ASCENT_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Planet.h"
#include "Dynamics/AttitudeControl/AttitudeError.h"
#include "Flight/Guidance/Ascent/Common.h"
#include "Flight/Guidance/Ascent/Steering.h"
#include "Flight/Guidance/Ascent/ThrottleLimits.h"
#include "Flight/Guidance/AttitudeReference.h"
#include "Flight/Guidance/EngineCapability.h"
#include "Flight/Guidance/NavigationState.h"
#include "Numerical/Interpolation/FixedTable.h"
#include "Utilities/HostDevice.h"
#include "Utilities/MachineEpsilon.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <stdexcept>
#include <type_traits>

namespace Flight
{
namespace Guidance
{
namespace Ascent
{

/// The knots a pitch table can hold.
inline constexpr int PITCH_TABLE_CAPACITY {16};

/// How far beyond the angle of one step a target may lie and still count as
/// reached, in machine epsilons: the rounding of the angle between two unit
/// vectors. Chosen, not physics.
inline constexpr double ARRIVAL_TOLERANCE_IN_EPSILONS {8.0};

/// Which of the two programs follows the vertical rise.
enum class PitchProgramKind : int
{
  GravityTurn,
  Table
};

/// What follows the vertical rise. The Rust enum as a tag and both contents.
template <std::floating_point Field = double>
struct PitchProgram
{
  using PitchTable =
    Numerical::Interpolation::FixedTable<Field, PITCH_TABLE_CAPACITY>;

  PitchProgramKind kind;
  /// rad. Tilt the thrust this far from the vertical, hold it until the
  /// velocity has turned there too, then thrust along the velocity relative to
  /// the air. Read in a gravity turn only.
  Field kick_angle;
  /// The angle of the thrust from the vertical in rad against the speed
  /// relative to the air in m/s. Read if the kind is Table only.
  PitchTable table;

  COSMOS_HOST_DEVICE static PitchProgram gravity_turn(const Field kick_angle)
  {
    return PitchProgram {
      PitchProgramKind::GravityTurn, kick_angle, PitchTable {}};
  }

  COSMOS_HOST_DEVICE static PitchProgram from_table(const PitchTable& table)
  {
    return PitchProgram {
      PitchProgramKind::Table, static_cast<Field>(0), table};
  }
};

/// The settings of the ascent through the atmosphere.
template <std::floating_point Field = double>
struct AscentProgram
{
  /// rad, clockwise from north, of the launch plane relative to the ground.
  /// LaunchAzimuth::relative_azimuth gives it.
  Field downrange_azimuth;
  /// m/s, relative to the air. The vertical rise ends here.
  Field pitch_over_speed;
  /// rad/s. The commanded direction never turns faster, once off the vertical.
  Field largest_turn_rate;
  PitchProgram<Field> pitch;
  LoadLimits<Field> limits;

  /// Host only.
  /// \throws std::invalid_argument unless the azimuth is finite, speed and rate
  ///   are positive, the kick angle lies between 0 and a right angle, both
  ///   excluded, and the angles of a table lie between 0 and pi.
  static AscentProgram create(
    const Field downrange_azimuth,
    const Field pitch_over_speed,
    const Field largest_turn_rate,
    const PitchProgram<Field>& pitch,
    const LoadLimits<Field>& limits)
  {
    const Field zero {static_cast<Field>(0)};
    if (!std::isfinite(downrange_azimuth))
    {
      throw std::invalid_argument("downrange_azimuth");
    }
    if (pitch.kind == PitchProgramKind::GravityTurn)
    {
      const Field right_angle {
        static_cast<Field>(0.5) * std::numbers::pi_v<Field>};
      if (!(pitch.kick_angle > zero && pitch.kick_angle < right_angle))
      {
        throw std::invalid_argument("kick_angle");
      }
    }
    else
    {
      if (pitch.table.count < 1 || pitch.table.count > PITCH_TABLE_CAPACITY)
      {
        throw std::invalid_argument("pitch table");
      }
      for (int i {0}; i < pitch.table.count; ++i)
      {
        const Field angle {pitch.table.ordinates[i]};
        if (!(angle >= zero && angle <= std::numbers::pi_v<Field>))
        {
          throw std::invalid_argument("pitch table");
        }
      }
    }
    return AscentProgram {
      downrange_azimuth,
      Details::checked_positive(pitch_over_speed, "pitch_over_speed"),
      Details::checked_positive(largest_turn_rate, "largest_turn_rate"),
      pitch,
      limits};
  }
};

/// Where the ascent is.
enum class AscentPhase : int
{
  VerticalRise,
  PitchOver,
  GravityTurn,
  PitchTable
};

/// What the law remembers from call to call.
template <std::floating_point Field = double>
struct AscentMemory
{
  AscentPhase phase;
  /// The last commanded direction of the thrust, a unit vector, inertial
  /// components. Not used in the vertical rise.
  Algebra::FixedSize::Vector3<Field> direction;
  Field time; ///< s, of the last call

  /// Before the first call, at a time in s.
  COSMOS_HOST_DEVICE static AscentMemory on_the_pad(const Field time)
  {
    return AscentMemory {
      AscentPhase::VerticalRise,
      Algebra::FixedSize::Vector3<Field> {{
        static_cast<Field>(0), static_cast<Field>(0), static_cast<Field>(1)}},
      time};
  }
};

/// What the ascent asks for.
template <std::floating_point Field = double>
struct AscentCommand
{
  Dynamics::AttitudeControl::AttitudeCommand<Field> attitude;
  /// Where the thrust axis points, a unit vector, inertial components.
  Algebra::FixedSize::Vector3<Field> direction;
  /// 1/s, its time derivative. Between two calls the direction may be carried
  /// on with it.
  Algebra::FixedSize::Vector3<Field> direction_rate;
  ThrottleCommand<Field> throttle;
};

/// What a call returns. The memory goes into the next call.
template <std::floating_point Field = double>
struct AscentUpdate
{
  AscentCommand<Field> command;
  AscentMemory<Field> memory;
};

namespace Details
{

/// One step of a direction toward another.
template <std::floating_point Field>
struct DirectionStep
{
  Algebra::FixedSize::Vector3<Field> direction;
  Field angle; ///< rad, turned in this step
  Field left; ///< rad, still to turn after it
  /// The unit vector along the turn, perpendicular to the new direction.
  Algebra::FixedSize::Vector3<Field> tangent;
  bool arrived;
};

/// Turns the unit vector `from` toward the unit vector `toward` by at most
/// `largest_angle` in rad, Eq. (5.10).
template <std::floating_point Field>
COSMOS_HOST_DEVICE DirectionStep<Field> follow(
  const Algebra::FixedSize::Vector3<Field>& from,
  const Algebra::FixedSize::Vector3<Field>& toward,
  const Field largest_angle)
{
  using namespace Algebra::FixedSize;

  const Field whole {
    std::atan2(norm(cross(from, toward)), dot(from, toward))};
  const Field rounding {
    static_cast<Field>(ARRIVAL_TOLERANCE_IN_EPSILONS) *
      Utilities::MACHINE_EPSILON<Field>};
  const bool arrived {whole <= largest_angle + rounding};
  const Field angle {smaller(whole, largest_angle)};
  const Vector3<Field> across {closest_perpendicular(from, toward)};
  const Field sine {std::sin(angle)};
  const Field cosine {std::cos(angle)};
  return DirectionStep<Field> {
    arrived ? toward : add_scaled(scale(from, cosine), sine, across),
    angle,
    whole - angle,
    add_scaled(scale(across, cosine), -sine, from),
    arrived};
}

/// 1/s, the rate in inertial components at which gravity turns the velocity
/// relative to the air, Eq. (5.3). There is one Omega x v in it, not the two of
/// the Coriolis acceleration, because the frame of the command does not rotate.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> gravity_turn_rate(
  const Atmosphere::Planet<Field>& planet,
  const Algebra::FixedSize::Vector3<Field>& position,
  const Algebra::FixedSize::Vector3<Field>& velocity,
  const Algebra::FixedSize::Vector3<Field>& direction,
  const Field speed)
{
  using namespace Algebra::FixedSize;

  const Vector3<Field> inertial {
    add(velocity, Atmosphere::surface_frame_velocity(planet, position))};
  const Vector3<Field> acceleration {subtract(
    Atmosphere::gravitational_acceleration(planet, position),
    Atmosphere::surface_frame_velocity(planet, inertial))};
  const Vector3<Field> across {
    add_scaled(acceleration, -dot(acceleration, direction), direction)};
  return scale(across, static_cast<Field>(1) / speed);
}

} // namespace Details

/// The attitude and the throttle of the ascent, once per control period.
///
/// Uses the time, position, air-relative velocity, mass and pressures of
/// `navigation`, which have to be finite. In the vertical rise the command is
/// the local vertical, in the pitch-over a fixed angle from it in the launch
/// plane, in the gravity turn the direction of the velocity relative to the
/// air, so that the vehicle flies without an angle of attack while gravity
/// turns its path. Without air-relative velocity the last direction stands.
template <std::floating_point Field>
COSMOS_HOST_DEVICE AscentUpdate<Field> atmospheric_ascent(
  const AscentProgram<Field>& program,
  const EngineCapability<Field>& engines,
  const Atmosphere::Planet<Field>& planet,
  const NavigationState<Field>& navigation,
  const AscentMemory<Field>& memory)
{
  using namespace Algebra::FixedSize;

  const Field zero {static_cast<Field>(0)};
  const Vector3<Field>& position {navigation.position};
  const Vector3<Field>& velocity {navigation.air_relative_velocity};
  const Field speed {norm(velocity)};
  // The planet is a figure of revolution, so inertial components do.
  const Matrix3<Field> local {Atmosphere::east_north_up(
    Atmosphere::geodetic_position(planet, position))};
  const Vector3<Field>& east {local[0]};
  const Vector3<Field>& north {local[1]};
  const Vector3<Field>& up {local[2]};
  const Vector3<Field> downrange {add_scaled(
    scale(north, std::cos(program.downrange_azimuth)),
    std::sin(program.downrange_azimuth),
    east)};
  const Vector3<Field> plane_normal {cross(up, downrange)};

  AscentPhase phase {memory.phase};
  if (phase == AscentPhase::VerticalRise && speed >= program.pitch_over_speed)
  {
    phase = program.pitch.kind == PitchProgramKind::GravityTurn ?
      AscentPhase::PitchOver : AscentPhase::PitchTable;
  }
  if (phase == AscentPhase::PitchOver &&
    program.pitch.kind == PitchProgramKind::GravityTurn)
  {
    const Field turned {
      std::atan2(dot(velocity, downrange), dot(velocity, up))};
    if (turned >= program.pitch.kick_angle)
    {
      phase = AscentPhase::GravityTurn;
    }
  }

  Vector3<Field> direction {up};
  Vector3<Field> direction_rate {
    Atmosphere::surface_frame_velocity(planet, up)};
  if (phase != AscentPhase::VerticalRise)
  {
    // Without air-relative velocity, the direction of the last call.
    Vector3<Field> target {memory.direction};
    const bool tilts {
      phase == AscentPhase::PitchOver &&
        program.pitch.kind == PitchProgramKind::GravityTurn};
    const bool reads_table {
      phase == AscentPhase::PitchTable &&
        program.pitch.kind == PitchProgramKind::Table};
    if (tilts || reads_table)
    {
      const Field angle {
        tilts ? program.pitch.kick_angle : program.pitch.table.value(speed)};
      target =
        add_scaled(scale(up, std::cos(angle)), std::sin(angle), downrange);
    }
    else if (speed > zero)
    {
      target = scale(velocity, static_cast<Field>(1) / speed);
    }

    const Field largest_rate {program.largest_turn_rate};
    const Field elapsed {
      Details::larger(navigation.time - memory.time, zero)};
    const Details::DirectionStep<Field> step {
      Details::follow(memory.direction, target, largest_rate * elapsed)};
    direction = step.direction;
    direction_rate = zero_vector<Field>();
    if (!step.arrived)
    {
      if (elapsed > zero)
      {
        // Not so fast that the command, carried on with this rate for another
        // period, would pass the target.
        direction_rate = scale(
          step.tangent, Details::smaller(largest_rate, step.left / elapsed));
      }
    }
    else if (phase == AscentPhase::PitchOver)
    {
      direction_rate = Atmosphere::surface_frame_velocity(planet, direction);
    }
    else if (phase == AscentPhase::GravityTurn && speed > zero)
    {
      direction_rate = Details::shortened(
        Details::gravity_turn_rate(
          planet, position, velocity, direction, speed),
        largest_rate);
    }
    else if (elapsed > zero)
    {
      direction_rate = scale(step.tangent, step.angle / elapsed);
    }
  }

  return AscentUpdate<Field> {
    AscentCommand<Field> {
      attitude_along(direction, direction_rate, plane_normal),
      direction,
      direction_rate,
      limited_throttle(
        program.limits,
        engines,
        navigation.mass,
        navigation.ambient_pressure,
        navigation.dynamic_pressure)},
    AscentMemory<Field> {phase, direction, navigation.time}};
}

static_assert(std::is_trivially_copyable_v<PitchProgram<double>>);
static_assert(std::is_trivially_copyable_v<AscentProgram<double>>);
static_assert(std::is_trivially_copyable_v<AscentMemory<double>>);
static_assert(std::is_trivially_copyable_v<AscentCommand<double>>);
static_assert(std::is_trivially_copyable_v<AscentUpdate<double>>);

} // namespace Ascent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_ASCENT_ATMOSPHERIC_ASCENT_H
