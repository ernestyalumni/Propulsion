//------------------------------------------------------------------------------
// Tests of Dynamics/Gimbal and Dynamics/AttitudeControl against the mathematics
// of documents/derivations/ThrustVectorControl.md.
//
// The Rust module has its own tests. These take other routes to the same
// statements: exact motions located event by event, energy balances, the
// Fourier sum of an impulse response, weight orthogonality, and a second
// derivation of the planar vehicle from particles on an inextensible axis.
// Vehicle numbers are round and chosen for the tests unless a source is named.
//------------------------------------------------------------------------------
#include "Algebra/FixedSize/FixedSize.h"
#include "Dynamics/AttitudeControl/Allocation.h"
#include "Dynamics/AttitudeControl/AttitudeError.h"
#include "Dynamics/AttitudeControl/PlanarVehicle.h"
#include "Dynamics/AttitudeControl/QuaternionFeedback.h"
#include "Dynamics/AttitudeControl/ReactionControl.h"
#include "Dynamics/AttitudeControl/SecondOrderFilter.h"
#include "Dynamics/AttitudeControl/TransferFunction.h"
#include "Dynamics/Gimbal/GimbalActuator.h"
#include "Dynamics/Gimbal/ThrustWrench.h"
#include "Numerical/ODE/StateVector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

using namespace Algebra::FixedSize;
using namespace Dynamics::AttitudeControl;
using namespace Dynamics::Gimbal;

namespace GoogleUnitTests
{
namespace Dynamics
{
namespace ThrustVectorControl
{

namespace
{

constexpr double PI {std::numbers::pi};
constexpr double NOT_A_NUMBER {std::numeric_limits<double>::quiet_NaN()};
constexpr double INFINITE {std::numeric_limits<double>::infinity()};

/// Uniform random numbers that are the same with every standard library.
class RandomNumbers
{
  public:

    explicit RandomNumbers(const std::uint64_t seed):
      engine_{seed}
    {}

    double between(const double low, const double high)
    {
      const double unit {static_cast<double>(engine_() >> 11) * 0x1.0p-53};
      return low + (high - low) * unit;
    }

    /// Components in [-size, size].
    Vector3<double> vector(const double size)
    {
      const double x {between(-size, size)};
      const double y {between(-size, size)};
      const double z {between(-size, size)};
      return Vector3<double> {{x, y, z}};
    }

    /// Uniform on the unit sphere of quaternions.
    Quaternion<double> quaternion()
    {
      for (;;)
      {
        Quaternion<double> q {{
          between(-1.0, 1.0),
          between(-1.0, 1.0),
          between(-1.0, 1.0),
          between(-1.0, 1.0)}};
        const double length {quaternion_norm(q)};
        if (length > 0.1 && length <= 1.0)
        {
          return normalized_quaternion(q);
        }
      }
    }

  private:

    std::mt19937_64 engine_;
};

double largest_difference(const Vector3<double>& a, const Vector3<double>& b)
{
  return std::max({
    std::abs(a[0] - b[0]), std::abs(a[1] - b[1]), std::abs(a[2] - b[2])});
}

double largest_difference(const Matrix3<double>& a, const Matrix3<double>& b)
{
  return std::max({
    largest_difference(a[0], b[0]),
    largest_difference(a[1], b[1]),
    largest_difference(a[2], b[2])});
}

Matrix3<double> elementary_rotation(const int axis, const double angle)
{
  const int j {(axis + 1) % 3};
  const int k {(axis + 2) % 3};
  Matrix3<double> rotation {identity_matrix<double>()};
  rotation[j][j] = std::cos(angle);
  rotation[k][k] = std::cos(angle);
  rotation[k][j] = std::sin(angle);
  rotation[j][k] = -std::sin(angle);
  return rotation;
}

/// The solution of a symmetric 3x3 system by Cramer's rule.
Vector3<double> solve_symmetric(
  const Matrix3<double>& matrix,
  const Vector3<double>& right_hand_side)
{
  const Vector3<double>& a {matrix[0]};
  const Vector3<double>& b {matrix[1]};
  const Vector3<double>& c {matrix[2]};
  const double determinant {dot(a, cross(b, c))};
  return Vector3<double> {{
    dot(right_hand_side, cross(b, c)) / determinant,
    dot(a, cross(right_hand_side, c)) / determinant,
    dot(a, cross(b, right_hand_side)) / determinant}};
}

//------------------------------------------------------------------------------
// Thrust direction and wrench
//------------------------------------------------------------------------------

/// The direction is the image of the x axis under a turn about +y, then about
/// +z. Positive pitch turns the thrust to -z and positive yaw to +y, so an
/// engine at the tail makes negative torques with both (contract, "Gimbal").
TEST(ThrustWrenchTests, DirectionIsTheProductOfTwoElementaryTurns)
{
  for (const double pitch : {-1.2, -0.26, 0.0, 0.03, 0.9})
  {
    for (const double yaw : {-0.7, 0.0, 0.18, 1.4})
    {
      const Matrix3<double> turn {matrix_product(
        elementary_rotation(2, yaw), elementary_rotation(1, pitch))};
      const Vector3<double> image {{turn[0][0], turn[1][0], turn[2][0]}};
      EXPECT_LT(
        largest_difference(
          thrust_direction(GimbalAngles<double> {pitch, yaw}), image),
        1.0e-15);
    }
  }
  const Vector3<double> tail {{-20.0, 0.0, 0.0}};
  const Vector3<double> origin {zero_vector<double>()};
  const ThrustWrench<double> up {thrust_wrench(
    1.0e6, GimbalAngles<double> {0.1, 0.0}, tail, origin)};
  EXPECT_LT(up.force[2], 0.0);
  EXPECT_NEAR(up.torque[1], -20.0 * 1.0e6 * std::sin(0.1), 1.0e-8);
  const ThrustWrench<double> right {thrust_wrench(
    1.0e6, GimbalAngles<double> {0.0, 0.1}, tail, origin)};
  EXPECT_GT(right.force[1], 0.0);
  EXPECT_NEAR(right.torque[2], -20.0 * 1.0e6 * std::sin(0.1), 1.0e-8);
}

/// Principle of virtual power: turning the vehicle about an axis n through the
/// reference point with unit rate moves the gimbal point with n x r, and the
/// power of the force is the torque about n.
TEST(ThrustWrenchTests, TorqueIsThePowerOfTheForceInARigidTurn)
{
  RandomNumbers random {1};
  for (int trial {0}; trial < 200; ++trial)
  {
    const double thrust {random.between(1.0e5, 3.0e6)};
    const GimbalAngles<double> angles {
      random.between(-0.5, 0.5), random.between(-0.5, 0.5)};
    const Vector3<double> point {random.vector(40.0)};
    const Vector3<double> reference {random.vector(10.0)};
    const ThrustWrench<double> wrench {
      thrust_wrench(thrust, angles, point, reference)};
    EXPECT_NEAR(norm(wrench.force) / thrust, 1.0, 1.0e-15);
    for (int axis {0}; axis < 3; ++axis)
    {
      // The displacement of the point in a turn by +-angle, differenced.
      const double angle {1.0e-3};
      const Vector3<double> arm {subtract(point, reference)};
      const Vector3<double> forward {
        matrix_vector_product(elementary_rotation(axis, angle), arm)};
      const Vector3<double> backward {
        matrix_vector_product(elementary_rotation(axis, -angle), arm)};
      const double power {
        dot(wrench.force, subtract(forward, backward)) /
          (2.0 * std::sin(angle))};
      EXPECT_NEAR(wrench.torque[axis], power, 1.0e-9 * thrust * 50.0);
    }
  }
}

//------------------------------------------------------------------------------
// Actuator
//------------------------------------------------------------------------------

struct AxisMotion
{
  double deflection;
  double rate;
};

/// The exact motion of one actuator axis under a held command: damped linear
/// arcs in closed form, straight lines on the rate limit, rest at a stop. The
/// event that ends an arc is located by bisection to the last bit.
class ExactActuatorAxis
{
  public:

    explicit ExactActuatorAxis(const GimbalActuator<double>& actuator):
      frequency_{actuator.natural_frequency()},
      damping_{actuator.damping_ratio()},
      angle_limit_{actuator.angle_limit()},
      rate_limit_{actuator.rate_limit()}
    {}

    AxisMotion after(
      AxisMotion state,
      const double command,
      double duration) const
    {
      const double target {std::clamp(command, -angle_limit_, angle_limit_)};
      while (duration > 0.0)
      {
        if (is_past_the_stop(state, 0.0))
        {
          state.rate = 0.0;
        }
        if (is_held_at_the_rate_limit(state, target))
        {
          const double release {
            target - 2.0 * damping_ / frequency_ * state.rate};
          const double end {
            std::clamp(release, -angle_limit_, angle_limit_)};
          const double time {(end - state.deflection) / state.rate};
          if (time >= duration)
          {
            state.deflection += state.rate * duration;
            return state;
          }
          state.deflection = end;
          duration -= time;
          continue;
        }
        const double event {first_event(state, target, duration)};
        state = arc(state, target, event);
        if (event >= duration)
        {
          return state;
        }
        state.deflection =
          std::clamp(state.deflection, -angle_limit_, angle_limit_);
        state.rate = std::clamp(state.rate, -rate_limit_, rate_limit_);
        duration -= event;
      }
      return state;
    }

  private:

    double acceleration(const AxisMotion& state, const double target) const
    {
      return frequency_ * frequency_ * (target - state.deflection) -
        2.0 * damping_ * frequency_ * state.rate;
    }

    bool is_past_the_stop(const AxisMotion& state, const double margin) const
    {
      return std::abs(state.deflection) >= angle_limit_ + margin &&
        state.deflection * state.rate > 0.0;
    }

    bool is_held_at_the_rate_limit(
      const AxisMotion& state,
      const double target) const
    {
      const double smallest {1.0e-12 * frequency_ * rate_limit_};
      return std::abs(state.rate) >= rate_limit_ &&
        std::copysign(1.0, state.rate) * acceleration(state, target) >
          smallest;
    }

    AxisMotion arc(
      const AxisMotion& start,
      const double target,
      const double time) const
    {
      const double x {start.deflection - target};
      const double decay {damping_ * frequency_};
      const double square {
        frequency_ * frequency_ * (1.0 - damping_ * damping_)};
      double cosine {1.0};
      double sine_over_frequency {time};
      if (square > 0.0)
      {
        const double w {std::sqrt(square)};
        cosine = std::cos(w * time);
        sine_over_frequency = std::sin(w * time) / w;
      }
      else if (square < 0.0)
      {
        const double w {std::sqrt(-square)};
        cosine = std::cosh(w * time);
        sine_over_frequency = std::sinh(w * time) / w;
      }
      const double envelope {std::exp(-decay * time)};
      return AxisMotion {
        target + envelope *
          (x * cosine + (start.rate + decay * x) * sine_over_frequency),
        envelope * (start.rate * cosine -
          (decay * start.rate + frequency_ * frequency_ * x) *
            sine_over_frequency)};
    }

    bool ends_arc(const AxisMotion& state, const double target) const
    {
      return is_past_the_stop(state, 1.0e-15) ||
        (std::abs(state.rate) > rate_limit_ &&
          state.rate * acceleration(state, target) > 0.0);
    }

    double first_event(
      const AxisMotion& start,
      const double target,
      const double duration) const
    {
      const int pieces {
        1 + static_cast<int>(duration * frequency_ * 50.0)};
      double before {0.0};
      for (int i {1}; i <= pieces; ++i)
      {
        double after {duration * i / pieces};
        if (ends_arc(arc(start, target, after), target))
        {
          for (int halving {0}; halving < 60; ++halving)
          {
            const double middle {0.5 * (before + after)};
            (ends_arc(arc(start, target, middle), target) ? after : before) =
              middle;
          }
          return after;
        }
        before = after;
      }
      return duration;
    }

    double frequency_;
    double damping_;
    double angle_limit_;
    double rate_limit_;
};

/// Without a limit the step is RK4 on a linear system: halving it divides the
/// error by 16, for an oscillating, a critically damped and a creeping
/// actuator.
TEST(GimbalActuatorTests, FreeMotionIsFollowedAtFourthOrder)
{
  for (const double damping : {0.3, 0.7, 1.0, 1.8})
  {
    const GimbalActuator<double> actuator {
      GimbalActuator<double>::make(20.0, damping, 1.0, 100.0)};
    const ExactActuatorAxis exact {actuator};
    const GimbalAngles<double> command {0.2, -0.1};
    const GimbalState<double> start {-0.05, 0.3, 0.8, -1.5};
    const double duration {0.16};
    const auto error = [&](const int steps)
    {
      GimbalState<double> state {start};
      for (int i {0}; i < steps; ++i)
      {
        state = actuator.step(state, command, duration / steps);
      }
      const AxisMotion pitch {exact.after(
        AxisMotion {start.pitch, start.pitch_rate}, command.pitch, duration)};
      const AxisMotion yaw {exact.after(
        AxisMotion {start.yaw, start.yaw_rate}, command.yaw, duration)};
      return std::hypot(
        std::hypot(
          state.pitch - pitch.deflection, state.yaw - yaw.deflection),
        std::hypot(
          state.pitch_rate - pitch.rate, state.yaw_rate - yaw.rate) / 20.0);
    };
    // Fine enough for the fastest pole, w (z + sqrt(z^2 - 1)) = 66 1/s.
    const double ratio {error(64) / error(128)};
    EXPECT_GT(ratio, 14.5) << "damping " << damping;
    EXPECT_LT(ratio, 17.5) << "damping " << damping;
  }
}

/// The largest and the root-mean-square deflection error of the step under
/// random commands, far beyond the stop included, that are held for `hold`
/// seconds.
struct ActuatorErrors
{
  double largest {0.0};
  double root_mean_square {0.0};
};

ActuatorErrors actuator_errors(
  const GimbalActuator<double>& actuator,
  const double step,
  const double hold)
{
  const ExactActuatorAxis exact {actuator};
  RandomNumbers random {2};
  GimbalState<double> state {GimbalState<double>::zero()};
  AxisMotion pitch {0.0, 0.0};
  AxisMotion yaw {0.0, 0.0};
  ActuatorErrors errors;
  int count {0};
  int stops {0};
  int slews {0};
  for (int k {0}; k < 200; ++k)
  {
    const GimbalAngles<double> command {
      random.between(-0.4, 0.4), random.between(-0.4, 0.4)};
    // The first step is a fraction, so that events fall anywhere in a step.
    const int steps {static_cast<int>(std::lround(hold / step))};
    const double first {random.between(0.0, step)};
    for (int i {0}; i <= steps; ++i)
    {
      const double h {i == 0 ? first : step};
      state = actuator.step(state, command, h);
      pitch = exact.after(pitch, command.pitch, h);
      yaw = exact.after(yaw, command.yaw, h);
      for (const double error : {
        state.pitch - pitch.deflection, state.yaw - yaw.deflection})
      {
        errors.largest = std::max(errors.largest, std::abs(error));
        errors.root_mean_square += error * error;
        ++count;
      }
      stops += std::abs(state.pitch) == actuator.angle_limit();
      slews += std::abs(state.pitch_rate) == actuator.rate_limit();
    }
  }
  EXPECT_GT(stops, 500);
  EXPECT_GT(slews, 500);
  errors.root_mean_square = std::sqrt(errors.root_mean_square / count);
  return errors;
}

/// A run into the rate limit with the acceleration w costs at most w h^2/8 of
/// deflection, (3.3), and the actuator forgets it when it settles. Slews that
/// reverse before that add their errors, which still fall with h^2.
TEST(GimbalActuatorTests, LimitedMotionHasTheDerivedError)
{
  // Angle and rate limits of the SSME gimbal, Sutton, Table 18-2.
  const double degree {PI / 180.0};
  const double w {30.0};
  const GimbalActuator<double> actuator {
    GimbalActuator<double>::make(w, 0.7, 10.5 * degree, 20.0 * degree)};
  // From stop to stop. The slew takes 1.05 s and settling 0.2 s.
  const double largest_acceleration {w * w * 2.0 * actuator.angle_limit()};
  for (const double step : {0.01, 0.005, 0.0025})
  {
    const double bound {largest_acceleration * step * step / 8.0};
    const double largest {actuator_errors(actuator, step, 1.5).largest};
    EXPECT_LT(largest, bound) << "step " << step;
    EXPECT_GT(largest, 0.25 * bound) << "step " << step;
  }
  // Closer to the second order than to the first or the third.
  const double hold {0.4};
  EXPECT_NEAR(
    std::log2(actuator_errors(actuator, 0.01, hold).root_mean_square /
      actuator_errors(actuator, 0.00125, hold).root_mean_square) / 3.0,
    2.0,
    0.5);
}

/// The limits hold as inequalities of floating-point numbers, for any state an
/// integrator can hand over, any command and any step, and in both precisions.
template <typename Field>
void check_limits()
{
  RandomNumbers random {3};
  const GimbalActuator<Field> actuator {GimbalActuator<Field>::make(
    static_cast<Field>(25.0), static_cast<Field>(0.6), static_cast<Field>(0.26),
    static_cast<Field>(0.35))};
  const auto draw = [&random](const double size)
  {
    return static_cast<Field>(
      random.between(-1.0, 1.0) * std::pow(10.0, random.between(-3.0, size)));
  };
  for (int trial {0}; trial < 100000; ++trial)
  {
    const GimbalState<Field> state {
      draw(3.0), draw(0.0), draw(3.0), draw(0.0)};
    const GimbalAngles<Field> command {draw(4.0), draw(0.0)};
    const Field step {static_cast<Field>(
      std::pow(10.0, random.between(-4.0, 3.0)))};
    const GimbalState<Field> next {actuator.step(state, command, step)};
    ASSERT_LE(std::abs(next.pitch), actuator.angle_limit());
    ASSERT_LE(std::abs(next.yaw), actuator.angle_limit());
    ASSERT_LE(std::abs(next.pitch_rate), actuator.rate_limit());
    ASSERT_LE(std::abs(next.yaw_rate), actuator.rate_limit());
    ASSERT_FALSE(
      next.pitch == actuator.angle_limit() && next.pitch_rate > 0);
    ASSERT_FALSE(
      next.pitch == -actuator.angle_limit() && next.pitch_rate < 0);
    const GimbalAngles<Field> angles {actuator.angles(state)};
    ASSERT_LE(std::abs(angles.pitch), actuator.angle_limit());
    ASSERT_LE(std::abs(angles.yaw), actuator.angle_limit());
    const GimbalState<Field> once {actuator.project(state)};
    const GimbalState<Field> twice {actuator.project(once)};
    ASSERT_EQ(once.pitch, twice.pitch);
    ASSERT_EQ(once.pitch_rate, twice.pitch_rate);
    ASSERT_EQ(once.pitch, angles.pitch);
  }
}

TEST(GimbalActuatorTests, LimitsHoldExactlyInDoublePrecision)
{
  check_limits<double>();
}

TEST(GimbalActuatorTests, LimitsHoldExactlyInSinglePrecision)
{
  check_limits<float>();
}

/// The actuator only loses energy: with E = rate^2/2 + w^2 (deflection -
/// target)^2/2, the damper takes 2 z w rate^2 and the limits take more. Without
/// a limit the balance is exact.
TEST(GimbalActuatorTests, EnergyAboutTheTargetNeverGrows)
{
  const double w {25.0};
  const double z {0.6};
  const GimbalActuator<double> actuator {
    GimbalActuator<double>::make(w, z, 0.26, 0.35)};
  RandomNumbers random {4};
  int limited {0};
  for (int trial {0}; trial < 100000; ++trial)
  {
    const GimbalState<double> state {actuator.project(GimbalState<double> {
      random.between(-0.4, 0.4), 0.0, random.between(-0.6, 0.6), 0.0})};
    const double command {random.between(-0.5, 0.5)};
    const double target {std::clamp(command, -0.26, 0.26)};
    const GimbalState<double> derivative {
      actuator.derivative(state, GimbalAngles<double> {command, 0.0})};
    ASSERT_EQ(derivative.pitch, state.pitch_rate);
    const double power {state.pitch_rate * derivative.pitch_rate +
      w * w * (state.pitch - target) * derivative.pitch};
    const double damper {
      2.0 * z * w * state.pitch_rate * state.pitch_rate};
    ASSERT_LE(power, -damper + 1.0e-13 * w * w);
    limited += power < -damper - 1.0e-9;
  }
  EXPECT_GT(limited, 1000);
}

TEST(GimbalActuatorTests, RefusesImpossibleParameters)
{
  using Actuator = GimbalActuator<double>;
  EXPECT_NO_THROW(Actuator::make(30.0, 0.7, 0.26, 0.35));
  for (const double bad : {0.0, -1.0, NOT_A_NUMBER, INFINITE})
  {
    EXPECT_THROW(Actuator::make(bad, 0.7, 0.26, 0.35), std::invalid_argument);
    EXPECT_THROW(Actuator::make(30.0, bad, 0.26, 0.35), std::invalid_argument);
    EXPECT_THROW(Actuator::make(30.0, 0.7, bad, 0.35), std::invalid_argument);
    EXPECT_THROW(Actuator::make(30.0, 0.7, 0.26, bad), std::invalid_argument);
  }
  EXPECT_THROW(
    Actuator::make(30.0, 0.7, 0.5 * PI, 0.35), std::invalid_argument);
}

//------------------------------------------------------------------------------
// Attitude error
//------------------------------------------------------------------------------

/// The error through rotation matrices only: R_e = R_c^T R. Of its two
/// quaternions the short one is used.
TEST(AttitudeErrorTests, IsTheRotationFromBodyToCommandedFrame)
{
  RandomNumbers random {5};
  for (int trial {0}; trial < 2000; ++trial)
  {
    const Quaternion<double> body {random.quaternion()};
    const AttitudeCommand<double> command {
      random.quaternion(), random.vector(1.0), random.vector(1.0)};
    const Vector3<double> angular_velocity {random.vector(1.0)};
    const AttitudeError<double> error {
      attitude_error(command, body, angular_velocity)};
    const Matrix3<double> rotation {matrix_product(
      transpose(rotation_matrix(command.quaternion)), rotation_matrix(body))};
    EXPECT_LT(
      largest_difference(rotation_matrix(error.quaternion), rotation),
      1.0e-14);
    EXPECT_GE(error.quaternion[0], 0.0);
    // The angular velocity of the commanded frame in inertial components.
    const Vector3<double> commanded {matrix_vector_product(
      rotation_matrix(command.quaternion), command.angular_velocity)};
    const Vector3<double> inertial_difference {subtract(
      matrix_vector_product(rotation_matrix(body), angular_velocity),
      commanded)};
    EXPECT_LT(
      largest_difference(
        matrix_vector_product(rotation_matrix(body), error.angular_velocity),
        inertial_difference),
      1.0e-14);
  }
}

/// A body and a commanded frame that both turn and accelerate. The derivative
/// of the error rotation gives the error angular velocity, R_e' = R_e hat(w_e),
/// and a body with the feed-forward acceleration keeps w_e constant.
TEST(AttitudeErrorTests, FeedForwardKeepsTheErrorRateOfAMovingCommand)
{
  struct Turn
  {
    Quaternion<double> quaternion;
    Vector3<double> angular_velocity;

    Turn add_scaled(const double factor, const Turn& direction) const
    {
      Turn result {*this};
      for (int i {0}; i < 4; ++i)
      {
        result.quaternion[i] += factor * direction.quaternion[i];
      }
      result.angular_velocity = Algebra::FixedSize::add_scaled(
        angular_velocity, factor, direction.angular_velocity);
      return result;
    }
  };
  const auto moved = [](
    const Turn& start,
    const Vector3<double>& acceleration,
    const double time)
  {
    const auto right_hand_side = [&acceleration](const double, const Turn& y)
    {
      return Turn {
        quaternion_derivative(y.quaternion, y.angular_velocity), acceleration};
    };
    return Numerical::ODE::runge_kutta_4_step_state(
      right_hand_side, 0.0, start, time);
  };

  RandomNumbers random {6};
  const double h {1.0e-3};
  for (int trial {0}; trial < 300; ++trial)
  {
    const Turn frame {random.quaternion(), random.vector(1.5)};
    const Vector3<double> frame_acceleration {random.vector(1.0)};
    const AttitudeCommand<double> command {
      frame.quaternion, frame.angular_velocity, frame_acceleration};
    const Turn body {random.quaternion(), random.vector(1.5)};
    const AttitudeError<double> error {
      attitude_error(command, body.quaternion, body.angular_velocity)};
    const Vector3<double> feed_forward {
      feed_forward_angular_acceleration(command, error)};
    const Vector3<double> excess {random.vector(1.0)};

    std::array<Matrix3<double>, 2> rotations {};
    std::array<Vector3<double>, 2> rates {};
    for (const int side : {0, 1})
    {
      const double time {side == 0 ? -h : h};
      const Turn frame_then {moved(frame, frame_acceleration, time)};
      const Turn body_then {moved(body, add(feed_forward, excess), time)};
      rotations[static_cast<std::size_t>(side)] = matrix_product(
        transpose(rotation_matrix(frame_then.quaternion)),
        rotation_matrix(body_then.quaternion));
      rates[static_cast<std::size_t>(side)] = attitude_error(
        AttitudeCommand<double> {
          frame_then.quaternion,
          frame_then.angular_velocity,
          frame_acceleration},
        body_then.quaternion,
        body_then.angular_velocity).angular_velocity;
    }
    // R_e^T R_e' is the skew matrix of the error angular velocity.
    Matrix3<double> derivative {zero_matrix<double>()};
    for (int i {0}; i < 3; ++i)
    {
      derivative[i] = scale(
        subtract(rotations[1][i], rotations[0][i]), 0.5 / h);
    }
    EXPECT_LT(
      largest_difference(
        matrix_product(
          transpose(rotation_matrix(error.quaternion)), derivative),
        hat(error.angular_velocity)),
      3.0e-5);
    // w_e' is what the body accelerates beyond the feed-forward.
    EXPECT_LT(
      largest_difference(scale(subtract(rates[1], rates[0]), 0.5 / h), excess),
      3.0e-5);
  }
}

/// Wie's scalar-last quaternion has the direction-cosine matrix of his (5.36),
/// p. 336, which takes inertial to body components: the transpose of ours. His
/// numbers go in, his matrix comes out.
TEST(AttitudeErrorTests, ScalarLastAdapterGivesWiesDirectionCosines)
{
  RandomNumbers random {7};
  for (int trial {0}; trial < 100; ++trial)
  {
    const Quaternion<double> drawn {random.quaternion()};
    const ScalarLastQuaternion<double> wie {{
      drawn[0], drawn[1], drawn[2], drawn[3]}};
    const double q1 {wie.entries[0]};
    const double q2 {wie.entries[1]};
    const double q3 {wie.entries[2]};
    const double q4 {wie.entries[3]};
    const Matrix3<double> direction_cosines {{
      {{1.0 - 2.0 * (q2 * q2 + q3 * q3),
        2.0 * (q1 * q2 + q3 * q4),
        2.0 * (q1 * q3 - q2 * q4)}},
      {{2.0 * (q2 * q1 - q3 * q4),
        1.0 - 2.0 * (q1 * q1 + q3 * q3),
        2.0 * (q2 * q3 + q1 * q4)}},
      {{2.0 * (q3 * q1 + q2 * q4),
        2.0 * (q3 * q2 - q1 * q4),
        1.0 - 2.0 * (q1 * q1 + q2 * q2)}}}};
    const Quaternion<double> ours {quaternion_from_scalar_last(wie)};
    EXPECT_LT(
      largest_difference(transpose(rotation_matrix(ours)), direction_cosines),
      1.0e-15);
    const ScalarLastQuaternion<double> back {scalar_last_from_quaternion(ours)};
    for (int i {0}; i < 4; ++i)
    {
      EXPECT_EQ(back.entries[i], wie.entries[i]);
    }
  }
}

/// The rotation vector is the logarithm: turning by it gives the rotation back.
/// Its length is the angle of the rotation matrix, at most pi, and small angles
/// keep their digits.
TEST(AttitudeErrorTests, RotationVectorIsTheLogarithm)
{
  RandomNumbers random {8};
  for (int trial {0}; trial < 2000; ++trial)
  {
    const Quaternion<double> q {random.quaternion()};
    const Vector3<double> vector {rotation_vector(q)};
    const double angle {norm(vector)};
    const Matrix3<double> rotation {rotation_matrix(q)};
    EXPECT_LE(angle, PI * (1.0 + 1.0e-15));
    EXPECT_NEAR(
      std::cos(angle),
      0.5 * (rotation[0][0] + rotation[1][1] + rotation[2][2] - 1.0),
      1.0e-14);
    EXPECT_LT(
      largest_difference(
        rotation_matrix(quaternion_from_axis_angle(
          scale(vector, 1.0 / angle), angle)),
        rotation),
      1.0e-14);
  }
  const Vector3<double> axis {{0.6, 0.0, -0.8}};
  for (const double angle : {1.0e-3, 1.0e-9, 1.0e-150})
  {
    const Vector3<double> vector {
      rotation_vector(quaternion_from_axis_angle(axis, angle))};
    EXPECT_NEAR(vector[0] / angle, 0.6, 1.0e-15);
    EXPECT_NEAR(vector[2] / angle, -0.8, 1.0e-15);
  }
  const Vector3<double> none {
    rotation_vector(identity_quaternion<double>())};
  EXPECT_EQ(norm(none), 0.0);
}

//------------------------------------------------------------------------------
// Feedback
//------------------------------------------------------------------------------

/// An inertia with products, positive definite, kg m^2.
constexpr Matrix3<double> INERTIA {{
  {{900.0, 80.0, -60.0}}, {{80.0, 2500.0, 150.0}}, {{-60.0, 150.0, 2800.0}}}};

QuaternionFeedback<double> unequal_feedback()
{
  return QuaternionFeedback<double>::make(
    Vector3<double> {{0.9, 0.4, 0.5}},
    Vector3<double> {{0.3, 0.7, 0.5}},
    Vector3<double> {{0.25, 0.12, 0.2}},
    Vector3<double> {{0.2, 0.08, 0.1}});
}

/// A rigid body under the feedback, with the energy its feedback has taken out.
struct ClosedLoop
{
  Quaternion<double> quaternion;
  Vector3<double> angular_velocity;
  double dissipated;

  ClosedLoop add_scaled(const double factor, const ClosedLoop& direction) const
  {
    ClosedLoop result {*this};
    for (int i {0}; i < 4; ++i)
    {
      result.quaternion[i] += factor * direction.quaternion[i];
    }
    result.angular_velocity = Algebra::FixedSize::add_scaled(
      angular_velocity, factor, direction.angular_velocity);
    result.dissipated += factor * direction.dissipated;
    return result;
  }
};

/// Euler's equation with the commanded torque, solved for the angular
/// acceleration with the inertia of the body.
Vector3<double> angular_acceleration(
  const Matrix3<double>& inertia,
  const Vector3<double>& angular_velocity,
  const Vector3<double>& torque)
{
  return solve_symmetric(inertia, subtract(torque, cross(
    angular_velocity, matrix_vector_product(inertia, angular_velocity))));
}

/// q and -q, and the commanded q_c and -q_c, give the same torque to the last
/// bit, at every angle and also at half a turn, where the torque is not zero.
TEST(QuaternionFeedbackTests, TorqueIsAFunctionOfTheRotationOnly)
{
  const QuaternionFeedback<double> feedback {unequal_feedback()};
  const auto negative = [](const Quaternion<double>& q)
  {
    return Quaternion<double> {{-q[0], -q[1], -q[2], -q[3]}};
  };
  RandomNumbers random {9};
  for (int trial {0}; trial < 5000; ++trial)
  {
    AttitudeCommand<double> command {
      random.quaternion(), random.vector(0.3), random.vector(0.1)};
    Quaternion<double> body {random.quaternion()};
    if (trial % 5 == 0)
    {
      // Half a turn about a coordinate axis or a face diagonal, exactly.
      const double half {std::sqrt(0.5)};
      const std::array<Quaternion<double>, 4> half_turns {{
        {{0.0, 1.0, 0.0, 0.0}},
        {{0.0, 0.0, -1.0, 0.0}},
        {{0.0, 0.0, 0.0, 1.0}},
        {{0.0, half, -half, 0.0}}}};
      command = AttitudeCommand<double>::hold(identity_quaternion<double>());
      body = half_turns[static_cast<std::size_t>((trial / 5) % 4)];
    }
    const Vector3<double> rate {
      trial % 5 == 0 ? zero_vector<double>() : random.vector(0.5)};
    AttitudeCommand<double> other_command {command};
    other_command.quaternion = negative(command.quaternion);
    const Vector3<double> torque {
      feedback.commanded_torque(INERTIA, command, body, rate)};
    EXPECT_GT(norm(torque), 0.0);
    for (const Vector3<double>& other : {
      feedback.commanded_torque(INERTIA, command, negative(body), rate),
      feedback.commanded_torque(INERTIA, other_command, body, rate),
      feedback.commanded_torque(INERTIA, other_command, negative(body), rate)})
    {
      for (int i {0}; i < 3; ++i)
      {
        ASSERT_EQ(torque[i], other[i]);
      }
    }
  }
}

/// Free oscillations after a small offset on all axes at once, measured like a
/// ringing structure: from the first standstill of each axis follow its damped
/// period and its decrement, and from them the natural frequency and damping
/// that were designed. The body has products of inertia, so this also shows
/// that the axes do not disturb each other.
TEST(QuaternionFeedbackTests, SmallErrorsRingWithTheDesignedFrequencies)
{
  const QuaternionFeedback<double> feedback {unequal_feedback()};
  const Vector3<double> natural_frequency {{0.9, 0.4, 0.5}};
  const Vector3<double> damping_ratio {{0.3, 0.7, 0.5}};
  const AttitudeCommand<double> command {
    AttitudeCommand<double>::hold(identity_quaternion<double>())};
  const auto right_hand_side = [&](const double, const ClosedLoop& y)
  {
    return ClosedLoop {
      quaternion_derivative(y.quaternion, y.angular_velocity),
      angular_acceleration(INERTIA, y.angular_velocity,
        feedback.commanded_torque(
          INERTIA, command, y.quaternion, y.angular_velocity)),
      0.0};
  };
  const Vector3<double> offset {{1.0e-6, -2.0e-6, 1.5e-6}};
  ClosedLoop state {
    normalized_quaternion(Quaternion<double> {{
      1.0, 0.5 * offset[0], 0.5 * offset[1], 0.5 * offset[2]}}),
    zero_vector<double>(),
    0.0};
  const double h {2.0e-3};
  std::array<bool, 3> is_measured {false, false, false};
  for (int step {0}; step < 8000; ++step)
  {
    const ClosedLoop next {Numerical::ODE::runge_kutta_4_step_state(
      right_hand_side, 0.0, state, h)};
    for (int i {0}; i < 3; ++i)
    {
      const std::size_t axis {static_cast<std::size_t>(i)};
      const double before {state.angular_velocity[i]};
      const double after {next.angular_velocity[i]};
      if (is_measured[axis] || step == 0 || before * after > 0.0)
      {
        continue;
      }
      const double fraction {before / (before - after)};
      const double time {(step + fraction) * h};
      const double angle {
        2.0 * (state.quaternion[i + 1] * (1.0 - fraction) +
          next.quaternion[i + 1] * fraction)};
      const double decrement {std::log(-offset[i] / angle)};
      EXPECT_NEAR(
        std::hypot(PI, decrement) / time, natural_frequency[i], 1.0e-5);
      EXPECT_NEAR(
        decrement / std::hypot(PI, decrement), damping_ratio[i], 1.0e-5);
      is_measured[axis] = true;
    }
    state = next;
  }
  EXPECT_TRUE(is_measured[0] && is_measured[1] && is_measured[2]);
}

/// The error energy is a balance, not only an inequality. Whatever the limits
/// do, V falls by the integral of -(sum of w_i alpha_i/k_i + kappa e . w), and
/// that integrand is never negative. This fixes every factor in V: the wrong
/// energy would not balance.
TEST(QuaternionFeedbackTests, ErrorEnergyBalancesTheDissipation)
{
  const QuaternionFeedback<double> feedback {unequal_feedback()};
  RandomNumbers random {10};
  int saturated {0};
  int clamped {0};
  for (int trial {0}; trial < 12; ++trial)
  {
    const AttitudeCommand<double> command {
      AttitudeCommand<double>::hold(random.quaternion())};
    double least_dissipation {0.0};
    const auto right_hand_side = [&](const double, const ClosedLoop& y)
    {
      const Vector3<double> alpha {angular_acceleration(
        INERTIA, y.angular_velocity, feedback.commanded_torque(
          INERTIA, command, y.quaternion, y.angular_velocity))};
      const AttitudeError<double> error {
        attitude_error(command, y.quaternion, y.angular_velocity)};
      const Vector3<double> vector {{
        error.quaternion[1], error.quaternion[2], error.quaternion[3]}};
      const double shortening {
        std::min(1.0, feedback.error_saturation() / norm(vector))};
      saturated += shortening < 1.0;
      double power {shortening * dot(vector, y.angular_velocity)};
      for (int i {0}; i < 3; ++i)
      {
        power += y.angular_velocity[i] * alpha[i] /
          feedback.proportional_gain()[i];
        const double limit {feedback.maximum_angular_acceleration()[i]};
        EXPECT_LE(std::abs(alpha[i]), limit * (1.0 + 1.0e-12));
        clamped += std::abs(alpha[i]) > limit * (1.0 - 1.0e-12);
      }
      least_dissipation = std::min(least_dissipation, -power);
      return ClosedLoop {
        quaternion_derivative(y.quaternion, y.angular_velocity), alpha, -power};
    };
    const auto energy = [&](const ClosedLoop& y)
    {
      return feedback.lyapunov_function(
        attitude_error(command, y.quaternion, y.angular_velocity));
    };
    ClosedLoop state {random.quaternion(), random.vector(0.4), 0.0};
    const double start {energy(state)};
    double largest_angle {0.0};
    double before {start};
    const double h {2.0e-3};
    for (int step {0}; step < 30000; ++step)
    {
      state = Numerical::ODE::runge_kutta_4_step_state(
        right_hand_side, 0.0, state, h);
      state.quaternion = normalized_quaternion(state.quaternion);
      const double after {energy(state)};
      ASSERT_LE(after, before + 1.0e-14);
      before = after;
      largest_angle = std::max(largest_angle, norm(rotation_vector(
        attitude_error(command, state.quaternion, state.angular_velocity)
          .quaternion)));
      if (largest_angle < 3.13)
      {
        // Past half a turn the integrand jumps, and with it the step's error.
        ASSERT_NEAR(after + state.dissipated, start, 2.0e-7);
      }
    }
    EXPECT_GE(least_dissipation, -1.0e-15);
    EXPECT_LT(before, 1.0e-3 * start);
  }
  EXPECT_GT(saturated, 10000);
  EXPECT_GT(clamped, 1000);
}

/// A turn that starts inside the box of the angular-velocity limits stays in
/// it, and a long one settles at the rate where error term and rate term
/// balance, k q_s/c along the axis of the turn, which is the limit of the axis
/// that set q_s.
TEST(QuaternionFeedbackTests, LongTurnsRunAtTheAngularVelocityLimit)
{
  const Vector3<double> limit {{0.02, 0.01, 0.015}};
  const QuaternionFeedback<double> feedback {QuaternionFeedback<double>::make(
    Vector3<double> {{0.9, 0.4, 0.5}},
    Vector3<double> {{0.8, 0.7, 1.0}},
    limit,
    Vector3<double> {{0.2, 0.08, 0.1}})};
  for (int turn_axis {0}; turn_axis < 3; ++turn_axis)
  {
    Vector3<double> axis {zero_vector<double>()};
    axis[turn_axis] = 1.0;
    const AttitudeCommand<double> command {AttitudeCommand<double>::hold(
      quaternion_from_axis_angle(axis, 3.0))};
    const auto right_hand_side = [&](const double, const ClosedLoop& y)
    {
      return ClosedLoop {
        quaternion_derivative(y.quaternion, y.angular_velocity),
        angular_acceleration(INERTIA, y.angular_velocity,
          feedback.commanded_torque(
            INERTIA, command, y.quaternion, y.angular_velocity)),
        0.0};
    };
    ClosedLoop state {
      identity_quaternion<double>(), zero_vector<double>(), 0.0};
    double fastest {0.0};
    for (int step {0}; step < 4000; ++step)
    {
      state = Numerical::ODE::runge_kutta_4_step_state(
        right_hand_side, 0.0, state, 0.02);
      for (int i {0}; i < 3; ++i)
      {
        ASSERT_LE(std::abs(state.angular_velocity[i]), limit[i]);
      }
      fastest = std::max(fastest, state.angular_velocity[turn_axis]);
    }
    EXPECT_NEAR(
      fastest,
      feedback.proportional_gain()[turn_axis] * feedback.error_saturation() /
        feedback.rate_gain()[turn_axis],
      1.0e-8);
  }
  // One of the axes sets q_s: its rate is then exactly its limit.
  double closest {INFINITE};
  for (int i {0}; i < 3; ++i)
  {
    closest = std::min(closest, std::abs(1.0 - feedback.proportional_gain()[i] *
      feedback.error_saturation() / (feedback.rate_gain()[i] * limit[i])));
  }
  EXPECT_LT(closest, 1.0e-15);
}

/// The decoupling makes the angular acceleration independent of the inertia, at
/// any angular velocity.
TEST(QuaternionFeedbackTests, AccelerationDoesNotDependOnTheInertia)
{
  const QuaternionFeedback<double> feedback {unequal_feedback()};
  const Matrix3<double> other {{
    {{4.0, 0.5, 0.2}}, {{0.5, 3.0, -0.4}}, {{0.2, -0.4, 5.0}}}};
  RandomNumbers random {11};
  for (int trial {0}; trial < 500; ++trial)
  {
    const AttitudeCommand<double> command {
      random.quaternion(), random.vector(0.1), random.vector(0.05)};
    const Quaternion<double> body {random.quaternion()};
    const Vector3<double> rate {random.vector(2.0)};
    const Vector3<double> one {angular_acceleration(INERTIA, rate,
      feedback.commanded_torque(INERTIA, command, body, rate))};
    const Vector3<double> two {angular_acceleration(other, rate,
      feedback.commanded_torque(other, command, body, rate))};
    EXPECT_LT(largest_difference(one, two), 1.0e-13);
  }
}

TEST(QuaternionFeedbackTests, RefusesImpossibleParameters)
{
  using Feedback = QuaternionFeedback<double>;
  const Vector3<double> good {{1.0, 2.0, 3.0}};
  EXPECT_NO_THROW(Feedback::make(good, good, good, good));
  for (const double value : {0.0, -1.0, NOT_A_NUMBER, INFINITE})
  {
    for (int i {0}; i < 3; ++i)
    {
      Vector3<double> bad {good};
      bad[i] = value;
      EXPECT_THROW(
        Feedback::make(bad, good, good, good), std::invalid_argument);
      EXPECT_THROW(
        Feedback::make(good, bad, good, good), std::invalid_argument);
      EXPECT_THROW(
        Feedback::make(good, good, bad, good), std::invalid_argument);
      EXPECT_THROW(
        Feedback::make(good, good, good, bad), std::invalid_argument);
    }
  }
}

//------------------------------------------------------------------------------
// Filters
//------------------------------------------------------------------------------

/// The parameters of (6.1), kept beside the filter that is built from them.
struct FilterDesign
{
  double zero_frequency;
  double zero_damping;
  double pole_frequency;
  double pole_damping;
  double sample_time;
  bool is_low_pass;

  SecondOrderFilter<double> filter() const
  {
    return is_low_pass ?
      SecondOrderFilter<double>::low_pass(
        pole_frequency, pole_damping, sample_time) :
      SecondOrderFilter<double>::make(
        zero_frequency,
        zero_damping,
        pole_frequency,
        pole_damping,
        sample_time);
  }

  /// Wie (2.30) at a complex s.
  std::complex<double> prototype(const std::complex<double> s) const
  {
    const std::complex<double> z {s / zero_frequency};
    const std::complex<double> p {s / pole_frequency};
    const std::complex<double> numerator {
      is_low_pass ? 1.0 : z * z + 2.0 * zero_damping * z + 1.0};
    return numerator / (p * p + 2.0 * pole_damping * p + 1.0);
  }
};

FilterDesign random_design(RandomNumbers& random)
{
  const double sample_time {random.between(0.001, 0.05)};
  const double nyquist {PI / sample_time};
  return FilterDesign {
    random.between(0.02, 0.9) * nyquist,
    random.between(-0.5, 1.2),
    random.between(0.02, 0.9) * nyquist,
    random.between(0.05, 1.5),
    sample_time,
    random.between(0.0, 1.0) < 0.3};
}

/// The Fourier sum of the impulse response is the frequency response of the
/// update itself. It is that of the prototype, with each corner moved to where
/// the bilinear map takes it: at w the filter does what a prototype with
/// corners tan(w_z T/2) and tan(w_p T/2) does at tan(w T/2), (6.9).
TEST(SecondOrderFilterTests, ImpulseResponseHasTheWarpedPrototypeAsSpectrum)
{
  RandomNumbers random {12};
  for (int trial {0}; trial < 60; ++trial)
  {
    const FilterDesign design {random_design(random)};
    const SecondOrderFilter<double> filter {design.filter()};
    const double T {design.sample_time};
    FilterDesign warped {design};
    warped.zero_frequency = std::tan(0.5 * design.zero_frequency * T);
    warped.pole_frequency = std::tan(0.5 * design.pole_frequency * T);

    std::vector<double> response;
    SecondOrderFilterState<double> state {filter.steady_state(0.0)};
    for (int n {0}; n < 20000; ++n)
    {
      const FilterUpdate<double> update {filter.update(state, n == 0)};
      response.push_back(update.output);
      state = update.state;
      if (std::abs(state.band_memory) + std::abs(state.low_memory) < 1.0e-18)
      {
        break;
      }
    }
    for (const double fraction : {0.0, 0.01, 0.13, 0.5, 0.83, 0.97})
    {
      const double phase {PI * fraction};
      std::complex<double> spectrum {0.0, 0.0};
      for (std::size_t n {response.size()}; n > 0; --n)
      {
        spectrum = spectrum * std::polar(1.0, -phase) + response[n - 1];
      }
      const std::complex<double> expected {
        warped.prototype({0.0, std::tan(0.5 * phase)})};
      EXPECT_LT(
        std::abs(spectrum - expected), 1.0e-10 * (1.0 + std::abs(expected)))
        << "trial " << trial << " at " << fraction << " of Nyquist";
      const Complex<double> stated {filter.frequency_response(phase / T)};
      EXPECT_LT(
        std::abs(std::complex<double> {stated.real, stated.imaginary} -
          expected),
        1.0e-11 * (1.0 + std::abs(expected)));
    }
  }
}

/// At its design frequency a filter does exactly what the prototype does there,
/// whatever the sample time: a notch has the gain z_z/z_p and no phase, a
/// low-pass filter the gain 1/(2 z_p) and -90 degrees.
TEST(SecondOrderFilterTests, DesignFrequencyIsExactAtAnySampleTime)
{
  for (const double sample_time : {0.0005, 0.02, 0.1, 0.15})
  {
    const double w {20.0};
    const Complex<double> notch {
      SecondOrderFilter<double>::notch(w, 0.1, 0.7, sample_time)
        .frequency_response(w)};
    EXPECT_NEAR(notch.real, 0.1 / 0.7, 1.0e-15);
    EXPECT_NEAR(notch.imaginary, 0.0, 1.0e-15);
    const Complex<double> low_pass {
      SecondOrderFilter<double>::low_pass(w, 0.7, sample_time)
        .frequency_response(w)};
    EXPECT_NEAR(low_pass.real, 0.0, 1.0e-15);
    EXPECT_NEAR(low_pass.imaginary, -0.5 / 0.7, 1.0e-15);
  }
}

/// The biquad (6.10) and the state-variable form are one filter.
TEST(SecondOrderFilterTests, NotchEqualsTheBiquadOfTheNote)
{
  const double zero_damping {0.12};
  const double pole_damping {0.8};
  const double T {0.02};
  const double w {31.0};
  const SecondOrderFilter<double> filter {
    SecondOrderFilter<double>::notch(w, zero_damping, pole_damping, T)};
  const double t {std::tan(0.5 * w * T)};
  const double a0 {1.0 + 2.0 * pole_damping * t + t * t};
  const std::array<double, 3> b {
    (1.0 + 2.0 * zero_damping * t + t * t) / a0,
    2.0 * (t * t - 1.0) / a0,
    (1.0 - 2.0 * zero_damping * t + t * t) / a0};
  const std::array<double, 2> a {
    2.0 * (t * t - 1.0) / a0,
    (1.0 - 2.0 * pole_damping * t + t * t) / a0};
  RandomNumbers random {13};
  std::array<double, 2> inputs {0.0, 0.0};
  std::array<double, 2> outputs {0.0, 0.0};
  SecondOrderFilterState<double> state {filter.steady_state(0.0)};
  for (int n {0}; n < 2000; ++n)
  {
    const double input {random.between(-1.0, 1.0)};
    const FilterUpdate<double> update {filter.update(state, input)};
    state = update.state;
    const double output {b[0] * input + b[1] * inputs[0] + b[2] * inputs[1] -
      a[0] * outputs[0] - a[1] * outputs[1]};
    ASSERT_NEAR(update.output, output, 1.0e-13);
    inputs = {input, inputs[0]};
    outputs = {output, outputs[0]};
  }
}

/// Jury's criterion on the update with no input: a real 2x2 matrix has both
/// eigenvalues inside the unit circle exactly when |det| < 1 and
/// |trace| < 1 + det. It holds up to the edge of the allowed range.
TEST(SecondOrderFilterTests, UpdateIsStableForEveryAllowedFilter)
{
  RandomNumbers random {14};
  for (int trial {0}; trial < 20000; ++trial)
  {
    const double T {std::pow(10.0, random.between(-4.0, 1.0))};
    const double w {random.between(1.0e-3, 0.999) * PI / T};
    const double damping {std::pow(10.0, random.between(-2.0, 1.0))};
    const SecondOrderFilter<double> filter {
      SecondOrderFilter<double>::low_pass(w, damping, T)};
    const SecondOrderFilterState<double> first {
      filter.update(SecondOrderFilterState<double> {1.0, 0.0}, 0.0).state};
    const SecondOrderFilterState<double> second {
      filter.update(SecondOrderFilterState<double> {0.0, 1.0}, 0.0).state};
    const double trace {first.band_memory + second.low_memory};
    const double determinant {first.band_memory * second.low_memory -
      first.low_memory * second.band_memory};
    ASSERT_LT(std::abs(determinant), 1.0);
    ASSERT_LT(std::abs(trace), 1.0 + determinant);
  }
}

/// A constant passes unchanged from the first sample when the filter starts in
/// its steady state, and in single precision too.
TEST(SecondOrderFilterTests, SteadyStatePassesAConstant)
{
  const SecondOrderFilter<float> filter {
    SecondOrderFilter<float>::make(20.0f, 0.1f, 25.0f, 0.7f, 0.02f)};
  SecondOrderFilterState<float> state {filter.steady_state(3.7f)};
  for (int n {0}; n < 1000; ++n)
  {
    const FilterUpdate<float> update {filter.update(state, 3.7f)};
    ASSERT_EQ(update.output, 3.7f);
    state = update.state;
  }
  EXPECT_EQ(filter.sample_time(), 0.02f);
}

/// Far below the sampling frequency single precision still follows double
/// precision: no small number is formed as a difference of large ones.
TEST(SecondOrderFilterTests, SinglePrecisionFollowsAtLowFrequencies)
{
  const double T {0.002};
  const double w {0.5};
  const SecondOrderFilter<double> exact {
    SecondOrderFilter<double>::notch(w, 0.1, 0.7, T)};
  const SecondOrderFilter<float> single {SecondOrderFilter<float>::notch(
    static_cast<float>(w), 0.1f, 0.7f, static_cast<float>(T))};
  SecondOrderFilterState<double> exact_state {exact.steady_state(0.0)};
  SecondOrderFilterState<float> single_state {single.steady_state(0.0f)};
  double worst {0.0};
  for (int n {0}; n < 50000; ++n)
  {
    const double input {std::sin(w * T * n) + 0.3 * std::sin(7.0 * w * T * n)};
    const FilterUpdate<double> expected {exact.update(exact_state, input)};
    const FilterUpdate<float> found {
      single.update(single_state, static_cast<float>(input))};
    exact_state = expected.state;
    single_state = found.state;
    worst = std::max(
      worst, std::abs(static_cast<double>(found.output) - expected.output));
  }
  EXPECT_LT(worst, 1.0e-5);
}

TEST(SecondOrderFilterTests, RefusesImpossibleParameters)
{
  using Filter = SecondOrderFilter<double>;
  const double T {0.02};
  const double nyquist {PI / T};
  EXPECT_NO_THROW(Filter::make(20.0, -0.3, 30.0, 0.7, T));
  EXPECT_THROW(Filter::notch(20.0, -0.3, 0.7, T), std::invalid_argument);
  for (const double bad : {0.0, -20.0, 1.001 * nyquist, NOT_A_NUMBER, INFINITE})
  {
    EXPECT_THROW(Filter::make(bad, 0.1, 30.0, 0.7, T), std::invalid_argument);
    EXPECT_THROW(Filter::make(20.0, 0.1, bad, 0.7, T), std::invalid_argument);
    EXPECT_THROW(Filter::low_pass(bad, 0.7, T), std::invalid_argument);
  }
  for (const double bad : {0.0, -0.1, NOT_A_NUMBER, INFINITE})
  {
    EXPECT_THROW(Filter::notch(20.0, 0.1, bad, T), std::invalid_argument);
    EXPECT_THROW(Filter::low_pass(20.0, bad, T), std::invalid_argument);
    EXPECT_THROW(Filter::notch(20.0, 0.1, 0.7, bad), std::invalid_argument);
  }
  for (const double bad : {NOT_A_NUMBER, INFINITE})
  {
    EXPECT_THROW(Filter::make(20.0, bad, 30.0, 0.7, T), std::invalid_argument);
    EXPECT_THROW(Filter::notch(20.0, bad, 0.7, T), std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// Allocation
//------------------------------------------------------------------------------

/// Engines, their thrusts, N, and the centre of mass, m.
struct Stage
{
  EngineCluster<double> cluster;
  double thrusts[ENGINE_CAPACITY];
  Vector3<double> center_of_mass;
};

/// A cluster of 33 engines on three rings, 13 of them with gimbals. The count
/// and the split are those of Super Heavy (see the note); radii, limit and
/// thrust are round numbers.
std::vector<EngineMount<double>> three_rings()
{
  std::vector<EngineMount<double>> mounts;
  const auto add_ring = [&mounts](
    const int count,
    const double radius,
    const double angle_limit)
  {
    for (int i {0}; i < count; ++i)
    {
      const double angle {2.0 * PI * i / count};
      mounts.push_back(EngineMount<double> {
        {{0.0, radius * std::cos(angle), radius * std::sin(angle)}},
        angle_limit,
        GimbalAngles<double>::zero()});
    }
  };
  add_ring(3, 1.0, 0.26);
  add_ring(10, 2.6, 0.26);
  add_ring(20, 4.1, 0.0);
  return mounts;
}

Stage three_ring_stage(const Vector3<double>& center_of_mass)
{
  Stage stage {
    EngineCluster<double>::make(three_rings()), {}, center_of_mass};
  for (int i {0}; i < stage.cluster.engine_count(); ++i)
  {
    stage.thrusts[i] = 2.3e6;
  }
  return stage;
}

/// Between 6 and 40 engines without symmetry, some fixed and canted, some
/// failed, at least four running with a gimbal.
Stage random_stage(RandomNumbers& random)
{
  const int count {6 + static_cast<int>(random.between(0.0, 35.0))};
  std::vector<EngineMount<double>> mounts;
  Stage stage {{}, {}, random.vector(0.4)};
  stage.center_of_mass[0] = random.between(15.0, 35.0);
  for (int i {0}; i < count; ++i)
  {
    Vector3<double> point {random.vector(4.0)};
    point[0] = random.between(-1.0, 1.0);
    const bool is_fixed {i >= 4 && random.between(0.0, 1.0) < 0.3};
    const bool has_failed {i >= 4 && random.between(0.0, 1.0) < 0.15};
    mounts.push_back(is_fixed ?
      EngineMount<double>::fixed(point, GimbalAngles<double> {
        random.between(-0.05, 0.05), random.between(-0.05, 0.05)}) :
      EngineMount<double>::gimbaled(point, random.between(0.08, 0.3)));
    stage.thrusts[i] = has_failed ? 0.0 : random.between(1.0e6, 3.0e6);
  }
  stage.cluster = EngineCluster<double>::make(mounts);
  return stage;
}

bool steers(const Stage& stage, const int i)
{
  return stage.cluster.mounts()[i].is_gimbaled() && stage.thrusts[i] > 0.0;
}

/// Force and torque of the stage from rotation matrices, engine by engine.
ThrustWrench<double> independent_wrench(
  const Stage& stage,
  const GimbalAngles<double> (&angles)[ENGINE_CAPACITY])
{
  ThrustWrench<double> total {zero_vector<double>(), zero_vector<double>()};
  for (int i {0}; i < stage.cluster.engine_count(); ++i)
  {
    const Matrix3<double> turn {matrix_product(
      elementary_rotation(2, angles[i].yaw),
      elementary_rotation(1, angles[i].pitch))};
    const Vector3<double> force {{
      stage.thrusts[i] * turn[0][0],
      stage.thrusts[i] * turn[1][0],
      stage.thrusts[i] * turn[2][0]}};
    const Matrix3<double> arm {hat(subtract(
      stage.cluster.mounts()[i].gimbal_point, stage.center_of_mass))};
    total.force = add(total.force, force);
    total.torque = add(total.torque, matrix_vector_product(arm, force));
  }
  return total;
}

/// The derivative of the exact torque with respect to the two deflections of
/// engine i at zero deflection: the columns for pitch and for yaw.
std::array<Vector3<double>, 2> torque_derivatives(
  const Stage& stage,
  const int i)
{
  const double h {1.0e-4};
  const auto torque = [&](const double pitch, const double yaw)
  {
    return thrust_wrench(
      stage.thrusts[i],
      GimbalAngles<double> {pitch, yaw},
      stage.cluster.mounts()[i].gimbal_point,
      stage.center_of_mass).torque;
  };
  return {
    scale(subtract(torque(h, 0.0), torque(-h, 0.0)), 0.5 / std::sin(h)),
    scale(subtract(torque(0.0, h), torque(0.0, -h)), 0.5 / std::sin(h))};
}

/// A demand of a fraction of the authority on each axis, on top of the torque
/// of the centred cluster.
Vector3<double> demand_within(
  const Stage& stage,
  RandomNumbers& random,
  const double fraction)
{
  GimbalAngles<double> centered[ENGINE_CAPACITY] {};
  for (int i {0}; i < stage.cluster.engine_count(); ++i)
  {
    centered[i] = stage.cluster.mounts()[i].fixed_angles;
  }
  Vector3<double> demand {independent_wrench(stage, centered).torque};
  const Vector3<double> authority {
    stage.cluster.torque_authority(stage.thrusts, stage.center_of_mass)};
  for (int axis {0}; axis < 3; ++axis)
  {
    demand[axis] += random.between(-fraction, fraction) * authority[axis];
  }
  return demand;
}

/// Least squares by its geometry: the answer is orthogonal, in the weight T/L
/// of (7.2), to every set of deflections that makes no torque. A random set is
/// made torque-free with the derivatives of the exact torque.
TEST(AllocationTests, AnswerIsOrthogonalToDeflectionsWithoutTorque)
{
  RandomNumbers random {15};
  for (int trial {0}; trial < 300; ++trial)
  {
    const Stage stage {random_stage(random)};
    const Allocation<double> answer {stage.cluster.allocate(
      stage.thrusts,
      stage.center_of_mass,
      demand_within(stage, random, 0.2))};

    std::vector<double> idle; // pitch and yaw of each engine that steers
    std::vector<double> weights;
    std::vector<Vector3<double>> columns;
    std::vector<double> deflections;
    for (int i {0}; i < stage.cluster.engine_count(); ++i)
    {
      const double limit {stage.cluster.mounts()[i].angle_limit};
      if (!steers(stage, i))
      {
        continue;
      }
      ASSERT_LT(std::abs(answer.angles[i].pitch), limit);
      ASSERT_LT(std::abs(answer.angles[i].yaw), limit);
      for (const Vector3<double>& column : torque_derivatives(stage, i))
      {
        columns.push_back(column);
        weights.push_back(stage.thrusts[i] / limit);
        idle.push_back(random.between(-1.0, 1.0));
      }
      deflections.push_back(answer.angles[i].pitch);
      deflections.push_back(answer.angles[i].yaw);
    }
    // Take out of the random set the part that makes torque.
    Matrix3<double> gram {zero_matrix<double>()};
    Vector3<double> torque {zero_vector<double>()};
    for (std::size_t k {0}; k < columns.size(); ++k)
    {
      torque = add(torque, scale(columns[k], idle[k]));
      for (int row {0}; row < 3; ++row)
      {
        gram[row] = add(
          gram[row], scale(columns[k], columns[k][row] / weights[k]));
      }
    }
    const Vector3<double> multipliers {solve_symmetric(gram, torque)};
    double product {0.0};
    double idle_size {0.0};
    double answer_size {0.0};
    for (std::size_t k {0}; k < columns.size(); ++k)
    {
      idle[k] -= dot(columns[k], multipliers) / weights[k];
      product += weights[k] * idle[k] * deflections[k];
      idle_size += weights[k] * idle[k] * idle[k];
      answer_size += weights[k] * deflections[k] * deflections[k];
    }
    EXPECT_LT(
      std::abs(product), 1.0e-8 * std::sqrt(idle_size * answer_size));
  }
}

/// The exact torque of the answer, recomputed, is the demanded one while no
/// limit is reached. What is left after the four sweeps is far below what the
/// small-angle solution alone leaves.
TEST(AllocationTests, ExactTorqueMeetsTheDemand)
{
  RandomNumbers random {16};
  double worst {0.0};
  for (int trial {0}; trial < 500; ++trial)
  {
    const Stage stage {random_stage(random)};
    const Vector3<double> demand {demand_within(stage, random, 0.3)};
    const Allocation<double> answer {stage.cluster.allocate(
      stage.thrusts, stage.center_of_mass, demand)};
    const Vector3<double> exact {
      independent_wrench(stage, answer.angles).torque};
    const Vector3<double> authority {
      stage.cluster.torque_authority(stage.thrusts, stage.center_of_mass)};
    EXPECT_LT(
      largest_difference(answer.torque, exact), 1.0e-12 * authority[1]);
    for (int axis {0}; axis < 3; ++axis)
    {
      worst = std::max(
        worst, std::abs(exact[axis] - demand[axis]) / authority[axis]);
    }
  }
  EXPECT_LT(worst, 1.0e-5);
}

/// The wrench adds the force and the torque of every running engine, and reads
/// the deflections it is given for fixed engines too: on a flexible vehicle
/// they turn with the structure.
TEST(AllocationTests, WrenchIsTheSumOverAllRunningEngines)
{
  RandomNumbers random {17};
  for (int trial {0}; trial < 200; ++trial)
  {
    const Stage stage {random_stage(random)};
    GimbalAngles<double> angles[ENGINE_CAPACITY] {};
    for (GimbalAngles<double>& each : angles)
    {
      each = GimbalAngles<double> {
        random.between(-0.4, 0.4), random.between(-0.4, 0.4)};
    }
    const ThrustWrench<double> found {stage.cluster.wrench(
      stage.thrusts, angles, stage.center_of_mass)};
    const ThrustWrench<double> expected {independent_wrench(stage, angles)};
    EXPECT_LT(largest_difference(found.force, expected.force), 1.0e-6);
    EXPECT_LT(largest_difference(found.torque, expected.torque), 1.0e-5);
  }
}

/// An engine that has failed is an engine that is not there: the others turn
/// exactly as in the cluster without it. The failed one still turns, within its
/// limit.
TEST(AllocationTests, AFailedEngineIsAnEngineThatIsNotThere)
{
  RandomNumbers random {18};
  for (int trial {0}; trial < 300; ++trial)
  {
    const Stage stage {random_stage(random)};
    const Vector3<double> demand {demand_within(stage, random, 1.5)};
    const int count {stage.cluster.engine_count()};
    const int failed {static_cast<int>(random.between(0.0, count))};

    Stage with_failure {stage};
    const std::array<double, 4> silent {0.0, -1.0, NOT_A_NUMBER, -INFINITE};
    with_failure.thrusts[failed] = silent[static_cast<std::size_t>(trial % 4)];
    std::vector<EngineMount<double>> others;
    Stage without {{}, {}, stage.center_of_mass};
    for (int i {0}; i < count; ++i)
    {
      if (i != failed)
      {
        without.thrusts[others.size()] = stage.thrusts[i];
        others.push_back(stage.cluster.mounts()[i]);
      }
    }
    without.cluster = EngineCluster<double>::make(others);

    const Allocation<double> found {with_failure.cluster.allocate(
      with_failure.thrusts, stage.center_of_mass, demand)};
    const Allocation<double> expected {without.cluster.allocate(
      without.thrusts, stage.center_of_mass, demand)};
    for (int axis {0}; axis < 3; ++axis)
    {
      ASSERT_EQ(found.torque[axis], expected.torque[axis]);
    }
    for (int i {0}; i < count; ++i)
    {
      const EngineMount<double>& mount {stage.cluster.mounts()[i]};
      if (i == failed)
      {
        if (mount.is_gimbaled())
        {
          ASSERT_LE(std::abs(found.angles[i].pitch), mount.angle_limit);
          ASSERT_LE(std::abs(found.angles[i].yaw), mount.angle_limit);
        }
        continue;
      }
      const GimbalAngles<double>& other {
        expected.angles[i < failed ? i : i - 1]};
      ASSERT_EQ(found.angles[i].pitch, other.pitch);
      ASSERT_EQ(found.angles[i].yaw, other.yaw);
    }
  }
}

/// Whatever is demanded, no deflection passes its limit, and what pitch and yaw
/// get does not depend on the roll demand. Roll grows with its demand until its
/// room is used up and then stays.
TEST(AllocationTests, RollIsGivenUpFirst)
{
  const Stage stage {three_ring_stage(Vector3<double> {{28.0, 0.15, -0.1}})};
  const Vector3<double> authority {
    stage.cluster.torque_authority(stage.thrusts, stage.center_of_mass)};
  for (const double lateral : {0.0, 0.5, 0.9, 1.5})
  {
    std::optional<Vector3<double>> without_roll;
    double roll_before {-INFINITE};
    double roll_reached {0.0};
    for (const double roll : {0.0, 0.1, 0.3, 0.6, 1.0, 3.0, 100.0})
    {
      const Vector3<double> demand {{
        roll * authority[0],
        -lateral * authority[1],
        0.6 * lateral * authority[2]}};
      const Allocation<double> answer {stage.cluster.allocate(
        stage.thrusts, stage.center_of_mass, demand)};
      for (int i {0}; i < stage.cluster.engine_count(); ++i)
      {
        const double limit {stage.cluster.mounts()[i].angle_limit};
        ASSERT_LE(std::abs(answer.angles[i].pitch), limit);
        ASSERT_LE(std::abs(answer.angles[i].yaw), limit);
      }
      if (!without_roll)
      {
        without_roll = answer.torque;
      }
      EXPECT_NEAR(
        answer.torque[1], (*without_roll)[1], 2.0e-3 * authority[1]);
      EXPECT_NEAR(
        answer.torque[2], (*without_roll)[2], 2.0e-3 * authority[2]);
      EXPECT_GE(answer.torque[0], roll_before - 1.0e-3 * authority[0]);
      if (lateral < 1.0)
      {
        // With pitch at its limit there is no room left to cancel the roll
        // torque that the offset thrust makes, and roll can exceed its demand.
        EXPECT_LE(answer.torque[0], demand[0] + 1.0e-3 * authority[0]);
      }
      roll_before = answer.torque[0];
      roll_reached = answer.torque[0];
    }
    // The more pitch and yaw take, the less is left for roll.
    EXPECT_LT(roll_reached, (1.05 - 0.4 * lateral) * authority[0]);
    if (lateral <= 0.5)
    {
      EXPECT_GT(roll_reached, 0.5 * authority[0]);
    }
  }
}

/// The authority of an axis is the torque of the deflections at their limits,
/// by the derivatives of the exact torque.
TEST(AllocationTests, AuthorityIsTheTorqueAtTheLimits)
{
  const Stage stage {three_ring_stage(Vector3<double> {{28.0, 0.0, 0.0}})};
  const Vector3<double> authority {
    stage.cluster.torque_authority(stage.thrusts, stage.center_of_mass)};
  for (int axis {0}; axis < 3; ++axis)
  {
    for (const double sign : {-1.0, 1.0})
    {
      Vector3<double> demand {zero_vector<double>()};
      demand[axis] = sign * 50.0 * authority[axis];
      const Allocation<double> answer {stage.cluster.allocate(
        stage.thrusts, stage.center_of_mass, demand)};
      Vector3<double> torque {zero_vector<double>()};
      for (int i {0}; i < stage.cluster.engine_count(); ++i)
      {
        if (steers(stage, i))
        {
          const std::array<Vector3<double>, 2> columns {
            torque_derivatives(stage, i)};
          torque = add(torque, add(
            scale(columns[0], answer.angles[i].pitch),
            scale(columns[1], answer.angles[i].yaw)));
        }
      }
      // The corrections of the exact torque take a little of the roll room.
      EXPECT_NEAR(torque[axis] / authority[axis], sign, 1.0e-4);
    }
  }
}

/// Two gimbals stick hard over and an outer engine fails: with no torque
/// demanded the other engines trim the cluster, and the stuck ones are reported
/// where they are.
TEST(AllocationTests, StuckEnginesAreTrimmedByTheOthers)
{
  Stage stage {three_ring_stage(Vector3<double> {{28.0, 0.0, 0.0}})};
  const GimbalAngles<double> hard_over {0.26, -0.26};
  for (const int stuck : {1, 7})
  {
    stage.cluster = stage.cluster.with_engine(stuck, EngineMount<double>::fixed(
      stage.cluster.mounts()[stuck].gimbal_point, hard_over));
  }
  stage.thrusts[20] = 0.0;
  const Allocation<double> answer {stage.cluster.allocate(
    stage.thrusts, stage.center_of_mass, zero_vector<double>())};
  const Vector3<double> authority {
    stage.cluster.torque_authority(stage.thrusts, stage.center_of_mass)};
  const Vector3<double> exact {
    independent_wrench(stage, answer.angles).torque};
  for (int axis {0}; axis < 3; ++axis)
  {
    EXPECT_LT(std::abs(exact[axis]), 1.0e-5 * authority[axis]);
  }
  EXPECT_EQ(answer.angles[1].pitch, hard_over.pitch);
  EXPECT_EQ(answer.angles[7].yaw, hard_over.yaw);
  EXPECT_GT(std::abs(answer.angles[0].pitch), 0.01);
}

/// An infinite demand is a direction and drives the engines to their limits;
/// NaN is not hidden.
TEST(AllocationTests, InfiniteDemandsSaturateAndNaNIsVisible)
{
  const Stage stage {three_ring_stage(Vector3<double> {{28.0, 0.1, 0.0}})};
  const Vector3<double> authority {
    stage.cluster.torque_authority(stage.thrusts, stage.center_of_mass)};
  for (int axis {0}; axis < 3; ++axis)
  {
    Vector3<double> demand {zero_vector<double>()};
    demand[axis] = INFINITE;
    const Allocation<double> answer {stage.cluster.allocate(
      stage.thrusts, stage.center_of_mass, demand)};
    EXPECT_GT(answer.torque[axis], 0.8 * authority[axis]);
    EXPECT_LT(answer.torque[axis], 1.1 * authority[axis]);
    demand[axis] = NOT_A_NUMBER;
    const Vector3<double> torque {stage.cluster.allocate(
      stage.thrusts, stage.center_of_mass, demand).torque};
    EXPECT_TRUE(
      std::isnan(torque[0]) || std::isnan(torque[1]) || std::isnan(torque[2]));
  }
}

/// Clusters that cannot steer report no authority and return finite answers: no
/// engine running, one engine alone (no roll), and engines beside the centre of
/// mass, whose lever for pitch and yaw is nothing but round-off.
TEST(AllocationTests, ClustersWithoutLeverageStayFinite)
{
  const std::array<EngineMount<double>, 2> pair {
    EngineMount<double>::gimbaled(Vector3<double> {{0.1, 2.0, 0.0}}, 0.2),
    EngineMount<double>::gimbaled(Vector3<double> {{0.1, -2.0, 0.0}}, 0.2)};
  Stage stage {
    EngineCluster<double>::make(pair), {}, Vector3<double> {{20.0, 0.0, 0.0}}};
  const Vector3<double> demand {{1.0e5, 2.0e5, -3.0e5}};
  const auto allocate = [&]()
  {
    return stage.cluster.allocate(stage.thrusts, stage.center_of_mass, demand);
  };
  const auto authority = [&]()
  {
    return stage.cluster.torque_authority(stage.thrusts, stage.center_of_mass);
  };
  EXPECT_EQ(norm(authority()), 0.0);
  EXPECT_EQ(norm(allocate().torque), 0.0);

  stage.thrusts[0] = 1.0e6;
  EXPECT_EQ(authority()[0], 0.0);
  EXPECT_NEAR(authority()[1], 1.0e6 * 19.9 * 0.2, 1.0e-6);
  EXPECT_EQ(allocate().angles[0].pitch, allocate().angles[1].pitch);

  stage.thrusts[1] = 1.0e6;
  stage.center_of_mass = Vector3<double> {{0.1 + 1.0e-9, 0.0, 0.0}};
  EXPECT_EQ(authority()[1], 0.0);
  EXPECT_NEAR(authority()[0], 2.0 * 1.0e6 * 2.0 * 0.2, 1.0e-6);
  const Allocation<double> roll_only {allocate()};
  EXPECT_NEAR(roll_only.torque[0], demand[0], 1.0e-6 * demand[0]);
  EXPECT_LE(std::abs(roll_only.angles[0].yaw), 0.2);
}

TEST(AllocationTests, RefusesImpossibleClusters)
{
  using Cluster = EngineCluster<double>;
  using Mount = EngineMount<double>;
  const Mount good {Mount::gimbaled(Vector3<double> {{0.0, 1.0, 0.0}}, 0.2)};
  EXPECT_NO_THROW(Cluster::make(std::vector<Mount>(40, good)));
  EXPECT_THROW(
    Cluster::make(std::vector<Mount>(41, good)), std::invalid_argument);
  EXPECT_THROW(Cluster::make(std::vector<Mount> {}), std::invalid_argument);
  const Cluster cluster {Cluster::make(std::vector<Mount>(3, good))};
  EXPECT_NO_THROW(cluster.with_engine(2, good));
  EXPECT_THROW(cluster.with_engine(3, good), std::invalid_argument);
  EXPECT_THROW(cluster.with_engine(-1, good), std::invalid_argument);
  for (const double limit : {-0.1, 0.5 * PI, NOT_A_NUMBER, INFINITE})
  {
    Mount bad {good};
    bad.angle_limit = limit;
    EXPECT_THROW(cluster.with_engine(0, bad), std::invalid_argument);
  }
  for (const double angle : {-0.5 * PI, 0.5 * PI, NOT_A_NUMBER, INFINITE})
  {
    Mount bad {good};
    bad.fixed_angles.pitch = angle;
    EXPECT_THROW(cluster.with_engine(0, bad), std::invalid_argument);
    bad = good;
    bad.fixed_angles.yaw = angle;
    EXPECT_THROW(cluster.with_engine(0, bad), std::invalid_argument);
  }
  Mount bad {good};
  bad.gimbal_point[1] = NOT_A_NUMBER;
  EXPECT_THROW(cluster.with_engine(0, bad), std::invalid_argument);
}

//------------------------------------------------------------------------------
// Jets
//------------------------------------------------------------------------------

/// The mean of the pulses themselves: in each period the valve opens for the
/// time that carries the demand, if it can open that briefly at all.
TEST(ReactionControlTests, AverageTorqueIsTheMeanOfThePulses)
{
  const Vector3<double> largest {{400.0, 900.0, 1100.0}};
  const double minimum_pulse {0.015};
  const double period {0.1};
  const PulsedJets<double> jets {
    PulsedJets<double>::make(largest, minimum_pulse, period)};
  RandomNumbers random {19};
  int silent {0};
  for (int trial {0}; trial < 3000; ++trial)
  {
    const Vector3<double> demand {random.vector(1500.0)};
    const Vector3<double> average {jets.average_torque(demand)};
    for (int axis {0}; axis < 3; ++axis)
    {
      double open {std::min(std::abs(demand[axis]) / largest[axis], 1.0) *
        period};
      if (open < minimum_pulse)
      {
        open = 0.0;
        ++silent;
      }
      const double impulse {
        std::copysign(largest[axis], demand[axis]) * open};
      EXPECT_NEAR(average[axis], impulse / period, 1.0e-12 * largest[axis]);
    }
  }
  EXPECT_GT(silent, 300);
  EXPECT_TRUE(std::isnan(
    jets.average_torque(Vector3<double> {{0.0, NOT_A_NUMBER, 0.0}})[1]));
}

/// What hysteresis is: the output depends on the path of the input only through
/// its turning points, is odd, and a full sweep encloses the area
/// 2 (U_on - U_off).
TEST(ReactionControlTests, RelayHasHysteresisWithoutARate)
{
  const SchmittTrigger<double> relay {SchmittTrigger<double>::make(0.8, 0.3)};
  RandomNumbers random {20};
  JetFiring coarse {JetFiring::Off};
  JetFiring fine {JetFiring::Off};
  JetFiring mirrored {JetFiring::Off};
  double input {0.0};
  std::array<int, 3> seen {0, 0, 0};
  for (int trial {0}; trial < 5000; ++trial)
  {
    const double next {random.between(-1.2, 1.2)};
    coarse = relay.update(coarse, next);
    for (int i {1}; i <= 50; ++i)
    {
      const double between {i == 50 ? next : input + (next - input) * i / 50.0};
      fine = relay.update(fine, between);
      mirrored = relay.update(mirrored, -between);
    }
    // A jump over a whole branch skips the pulse but not the result, except
    // when it lands between the thresholds with the other sign.
    if (std::abs(next) >= 0.8 || std::abs(next) <= 0.3 || input * next > 0.0)
    {
      ASSERT_EQ(coarse, fine);
    }
    coarse = fine;
    ASSERT_EQ(static_cast<int>(mirrored), -static_cast<int>(fine));
    ++seen[static_cast<std::size_t>(static_cast<int>(fine) + 1)];
    input = next;
  }
  EXPECT_GT(std::min({seen[0], seen[1], seen[2]}), 500);

  double area {0.0};
  JetFiring firing {relay.update(JetFiring::Off, -1.0)};
  const int points {4000};
  for (int i {1}; i <= 2 * points; ++i)
  {
    const double u {i <= points ?
      -1.0 + 2.0 * i / points : 3.0 - 2.0 * i / points};
    firing = relay.update(firing, u);
    area -= static_cast<int>(firing) * (i <= points ? 2.0 : -2.0) / points;
  }
  EXPECT_NEAR(area, 2.0 * (0.8 - 0.3), 4.0 * 2.0 / points);
  EXPECT_EQ(relay.update(JetFiring::Positive, NOT_A_NUMBER), JetFiring::Off);
  EXPECT_EQ(relay.on_threshold(), 0.8);
  EXPECT_EQ(relay.off_threshold(), 0.3);
}

/// The limit cycle of (8.3) and the rate of (8.4) at which it is approached, on
/// exact parabolas. Each switching time is bisected with the relay itself.
TEST(ReactionControlTests, LimitCycleFollowsFromExactParabolas)
{
  const double inertia {2500.0};
  const double jet_torque {60.0};
  const double lead {4.0}; // s
  const double on {0.02};
  const double off {0.012};
  const SchmittTrigger<double> relay {SchmittTrigger<double>::make(on, off)};
  struct Motion
  {
    double angle;
    double rate;
  };
  const auto moved = [&](
    const Motion& start,
    const JetFiring firing,
    const double time)
  {
    const double a {static_cast<int>(firing) * jet_torque / inertia};
    return Motion {
      start.angle + start.rate * time + 0.5 * a * time * time,
      start.rate + a * time};
  };
  const auto next_firing = [&](const JetFiring firing, const Motion& motion)
  {
    return relay.update(firing, -(motion.angle + lead * motion.rate));
  };

  const double H {on - off};
  const double drift {H / (2.0 * lead)};
  Motion motion {0.0, 1.3 * drift};
  JetFiring firing {JetFiring::Off};
  double phase_time {0.0};
  double pulse {0.0};
  double coast {0.0};
  double amplitude {0.0};
  std::vector<double> deviations;
  while (deviations.size() < 1500)
  {
    const double step {1.0e-2};
    const Motion trial {moved(motion, firing, step)};
    if (next_firing(firing, trial) == firing)
    {
      motion = trial;
      phase_time += step;
      amplitude = std::max(amplitude * (firing != JetFiring::Off),
        std::abs(motion.angle));
      continue;
    }
    double before {0.0};
    double after {step};
    for (int halving {0}; halving < 60; ++halving)
    {
      const double middle {0.5 * (before + after)};
      (next_firing(firing, moved(motion, firing, middle)) == firing ?
        before : after) = middle;
    }
    motion = moved(motion, firing, after);
    phase_time += after;
    if (firing == JetFiring::Off)
    {
      coast = phase_time;
      deviations.push_back(std::abs(motion.rate) - drift);
    }
    else
    {
      pulse = phase_time;
    }
    firing = next_firing(firing, motion);
    phase_time = 0.0;
  }
  const double expected_pulse {inertia * H / (lead * jet_torque)};
  EXPECT_NEAR(pulse, expected_pulse, 1.0e-9);
  EXPECT_NEAR(std::abs(motion.rate), drift, 1.0e-12);
  // The extreme of the angle lies inside the pulse, where the rate vanishes.
  const double extreme {std::abs(motion.angle) +
    motion.rate * motion.rate * inertia / (2.0 * jet_torque)};
  EXPECT_NEAR(
    extreme,
    0.5 * (on + off) +
      inertia * H * H / (8.0 * lead * lead * jet_torque),
    1.0e-10);
  EXPECT_NEAR(
    2.0 * (pulse + coast),
    4.0 * lead * ((on + off) / H +
      inertia * H / (2.0 * lead * lead * jet_torque)),
    1.0e-8);
  const double factor {
    -(2.0 * lead - expected_pulse) / (2.0 * lead + expected_pulse)};
  for (std::size_t n {100}; n < 110; ++n)
  {
    EXPECT_NEAR(deviations[n + 1] / deviations[n], factor, 1.0e-3);
  }
}

TEST(ReactionControlTests, RefusesImpossibleParameters)
{
  using Jets = PulsedJets<double>;
  using Relay = SchmittTrigger<double>;
  const Vector3<double> good {{1.0, 2.0, 3.0}};
  EXPECT_NO_THROW(Jets::make(good, 0.0, 0.1));
  EXPECT_NO_THROW(Jets::make(good, 0.1, 0.1));
  for (const double bad : {0.0, -1.0, NOT_A_NUMBER, INFINITE})
  {
    EXPECT_THROW(
      Jets::make(Vector3<double> {{1.0, bad, 1.0}}, 0.01, 0.1),
      std::invalid_argument);
    EXPECT_THROW(Jets::make(good, 0.01, bad), std::invalid_argument);
    EXPECT_THROW(Relay::make(bad, 0.0), std::invalid_argument);
  }
  for (const double bad : {-0.01, 0.11, NOT_A_NUMBER})
  {
    EXPECT_THROW(Jets::make(good, bad, 0.1), std::invalid_argument);
    EXPECT_THROW(Relay::make(0.1, bad), std::invalid_argument);
  }
}

//------------------------------------------------------------------------------
// Polynomials and loops
//------------------------------------------------------------------------------

std::complex<double> standard(const Complex<double>& value)
{
  return {value.real, value.imaginary};
}

/// The number of roots in the right half plane by Mikhailov's argument: along
/// the upper imaginary axis the argument of a real polynomial of degree n turns
/// by (n - 2 N) pi/2. Nothing if a root is too close to the axis to tell.
std::optional<int> right_half_plane_roots(const Polynomial<double>& polynomial)
{
  const std::vector<double>& c {polynomial.coefficients()};
  const int degree {static_cast<int>(c.size()) - 1};
  double bound {0.0}; // Cauchy's bound of the roots
  for (const double coefficient : c)
  {
    bound = std::max(bound, 1.0 + std::abs(coefficient / c.back()));
  }
  const auto at = [&polynomial](const double w)
  {
    return standard(
      polynomial.value(Complex<double>::from_angular_frequency(w)));
  };
  double turned {0.0};
  double w {0.0};
  double step {1.0e-3};
  std::complex<double> value {at(0.0)};
  while (w < 1.0e4 * bound)
  {
    const std::complex<double> next {at(w + step)};
    const double turn {std::arg(next / value)};
    if (std::abs(turn) > 0.2)
    {
      step *= 0.5;
      if (step < 1.0e-9 * (1.0 + w))
      {
        return std::nullopt;
      }
      continue;
    }
    turned += turn;
    w += step;
    value = next;
    step *= 1.5;
  }
  return static_cast<int>(std::lround(0.5 * degree - turned / PI));
}

/// Routh's array against Mikhailov's argument, on polynomials whose roots
/// nobody chose.
TEST(TransferFunctionTests, RouthAgreesWithTheArgumentAlongTheAxis)
{
  RandomNumbers random {21};
  int stable {0};
  int unstable {0};
  for (int trial {0}; trial < 3000; ++trial)
  {
    const int degree {1 + static_cast<int>(random.between(0.0, 6.0))};
    std::vector<double> coefficients;
    for (int i {0}; i <= degree; ++i)
    {
      const double sign {random.between(0.0, 1.0) < 0.05 ? -1.0 : 1.0};
      coefficients.push_back(sign * random.between(0.05, 3.0));
    }
    const double scale {random.between(0.0, 1.0) < 0.5 ? -1.0 : 1.0};
    const Polynomial<double> polynomial {
      Polynomial<double> {coefficients}.scaled(scale)};
    const std::optional<int> count {right_half_plane_roots(polynomial)};
    if (!count)
    {
      continue;
    }
    ASSERT_EQ(polynomial.is_hurwitz(), *count == 0)
      << "degree " << degree << ", trial " << trial;
    ++(*count == 0 ? stable : unstable);
  }
  EXPECT_GT(stable, 300);
  EXPECT_GT(unstable, 300);
}

TEST(TransferFunctionTests, RouthDecidesTheBorderCases)
{
  using P = Polynomial<double>;
  EXPECT_FALSE((P {{1.0, 0.0, 1.0}}.is_hurwitz()));       // +-j
  EXPECT_FALSE((P {{0.0, 1.0, 1.0}}.is_hurwitz()));       // 0 and -1
  EXPECT_FALSE((P {{2.0, 1.0, 2.0, 1.0}}.is_hurwitz()));  // -2 and +-j
  EXPECT_FALSE((P {std::vector<double> {}}.is_hurwitz())); // everything
  EXPECT_FALSE((P {{0.0, 0.0}}.is_hurwitz()));
  EXPECT_TRUE((P {{-3.0}}.is_hurwitz()));                 // no root
  EXPECT_FALSE((P {{1.0, NOT_A_NUMBER, 1.0}}.is_hurwitz()));
  EXPECT_FALSE((P {{1.0, 2.0, INFINITE}}.is_hurwitz()));
  EXPECT_FALSE((P {std::vector<double> {0.0}}.degree().has_value()));
  EXPECT_EQ((P {{1.0, 2.0, 0.0}}.degree()), std::size_t {1});
}

/// A loop with known crossings: K/(s (s + 1)(s + 2)) is real and negative at
/// sqrt(2) rad/s with the size K/6, so the closed loop loses its stability at
/// K = 6.
TEST(TransferFunctionTests, MarginsOfALoopKnownInClosedForm)
{
  using P = Polynomial<double>;
  const P denominator {
    P {{0.0, 1.0}}.product(P {{1.0, 1.0}}).product(P {{2.0, 1.0}})};
  for (const double gain : {0.5, 5.99, 6.01, 40.0})
  {
    const TransferFunction<double> loop {P {{gain}}, denominator};
    const auto response = [&loop](const double w)
    {
      return loop.frequency_response(w);
    };
    const std::vector<PhaseCrossing<double>> phase {
      phase_crossings(response, 0.01, 100.0, 40)};
    ASSERT_EQ(phase.size(), std::size_t {1});
    EXPECT_NEAR(phase[0].angular_frequency, std::sqrt(2.0), 1.0e-14);
    EXPECT_NEAR(phase[0].magnitude, gain / 6.0, 1.0e-13);
    const std::vector<GainCrossing<double>> crossings {
      gain_crossings(response, 0.01, 100.0, 40)};
    ASSERT_EQ(crossings.size(), std::size_t {1});
    const double w {crossings[0].angular_frequency};
    EXPECT_NEAR(
      w * std::sqrt((1.0 + w * w) * (4.0 + w * w)), gain, 1.0e-12 * gain);
    EXPECT_NEAR(
      crossings[0].phase_margin,
      0.5 * PI - std::atan(w) - std::atan(0.5 * w),
      1.0e-14);
    EXPECT_EQ(loop.closed_loop_polynomial().is_hurwitz(), gain < 6.0);
    EXPECT_EQ(crossings[0].phase_margin > 0.0, gain < 6.0);
  }
  // A cancelled unstable factor stays visible.
  const TransferFunction<double> hidden {
    P {{-1.0, 1.0}}, P {{-1.0, 1.0}}.product(P {{2.0, 1.0}})};
  EXPECT_FALSE(hidden.closed_loop_polynomial().is_hurwitz());
  EXPECT_TRUE((TransferFunction<double> {P {{1.0}}, P {{2.0, 1.0}}}
    .closed_loop_polynomial().is_hurwitz()));
}

/// An empty list means that a loop has no crossing. A search that could not
/// look must not return one.
TEST(TransferFunctionTests, CrossingSearchRefusesAnImpossibleRange)
{
  const auto response = [](const double w)
  {
    return Complex<double> {0.0, -1.0 / w};
  };
  EXPECT_EQ(gain_crossings(response, 0.1, 10.0, 7).size(), std::size_t {1});
  EXPECT_TRUE(gain_crossings(response, 2.0, 10.0, 7).empty());
  for (const double lowest : {0.0, -1.0, 10.0, 11.0, NOT_A_NUMBER})
  {
    EXPECT_THROW(
      gain_crossings(response, lowest, 10.0, 7), std::invalid_argument);
    EXPECT_THROW(
      phase_crossings(response, lowest, 10.0, 7), std::invalid_argument);
  }
  EXPECT_THROW(
    gain_crossings(response, 0.1, INFINITE, 7), std::invalid_argument);
  EXPECT_THROW(
    gain_crossings(response, 0.1, 10.0, 0), std::invalid_argument);
}

//------------------------------------------------------------------------------
// Planar vehicle
//------------------------------------------------------------------------------

/// A second derivation of section 9 that shares no equation with the first: a
/// vehicle made of particles on an inextensible axis in its true bent shape.
/// Its axis has the direction theta + phi'(s) q at the station s from the tail;
/// the particle that sloshes sits beside the axis by eta. Positions are
/// integrals of that direction. Mass matrix, stiffness and forces follow from
/// the positions by differentiation, in the coordinates (z, theta, eta, q);
/// nothing is eliminated and no geometric stiffness is put in.
class ParticleVehicle
{
  public:

    static constexpr int COORDINATES {4};

    struct Particle
    {
      double mass;
      double station; // m from the tail
    };

    /// The last particle is the one that sloshes. `slopes` are coefficients of
    /// phi' in powers of station/length; the constant one is replaced so that
    /// the shape is orthogonal to rigid motion.
    ParticleVehicle(
      const std::vector<Particle>& particles,
      const std::array<double, 4>& slopes,
      const double length,
      const double thrust
      ):
      particles_{particles},
      slopes_{slopes},
      length_{length},
      thrust_{thrust}
    {
      for (const Particle& particle : particles_)
      {
        mass_ += particle.mass;
        center_ += particle.mass * particle.station;
      }
      center_ /= mass_;
      slopes_[0] = 0.0;
      double mean {0.0};
      double moment {0.0};
      for (const Particle& particle : particles_)
      {
        const double arm {particle.station - center_};
        inertia_ += particle.mass * arm * arm;
        mean += particle.mass * displacement(particle.station) / mass_;
        moment += particle.mass * arm * displacement(particle.station);
      }
      slopes_[0] = -moment / inertia_;
      tail_displacement_ = -mean - slopes_[0] * center_;
    }

    double mass() const { return mass_; }
    double inertia() const { return inertia_; }
    double center() const { return center_; }
    double slope(const double station) const
    {
      const double x {station / length_};
      return slopes_[0] + x * (slopes_[1] + x * (slopes_[2] + x * slopes_[3]));
    }
    double displacement(const double station) const
    {
      const double x {station / length_};
      return tail_displacement_ + station * (slopes_[0] + x * (
        slopes_[1] / 2.0 + x * (slopes_[2] / 3.0 + x * slopes_[3] / 4.0)));
    }
    double generalized_mass() const
    {
      double sum {0.0};
      for (const Particle& particle : particles_)
      {
        sum += particle.mass * std::pow(displacement(particle.station), 2);
      }
      return sum;
    }

    /// (9.1) as the analysis is given it: -a sum_k m_k int_0^{s_k} phi'^2 ds.
    double geometric_stiffness() const
    {
      double sum {0.0};
      for (const Particle& particle : particles_)
      {
        sum += particle.mass * integral(particle.station,
          [this](const double s) { return slope(s) * slope(s); });
      }
      return -thrust_ / mass_ * sum;
    }

    /// The attitude read at the sensor per unit of engine deflection, at a
    /// complex frequency.
    std::complex<double> sensed_attitude(
      const std::complex<double> s,
      const double slosh_frequency,
      const double slosh_damping,
      const double bending_frequency,
      const double bending_damping,
      const double sensor_station) const
    {
      using Row = std::array<std::complex<double>, COORDINATES + 1>;
      const Particle& slosh {particles_.back()};
      std::array<std::array<double, COORDINATES>, COORDINATES> mass {};
      for (std::size_t k {0}; k < particles_.size(); ++k)
      {
        const std::array<double, COORDINATES> sideways {
          1.0,
          particles_[k].station - center_,
          k + 1 == particles_.size() ? 1.0 : 0.0,
          displacement(particles_[k].station)};
        for (std::size_t i {0}; i < COORDINATES; ++i)
        {
          for (std::size_t j {0}; j < COORDINATES; ++j)
          {
            mass[i][j] += particles_[k].mass * sideways[i] * sideways[j];
          }
        }
      }
      // The thrust follows the axis at the tail and the engine.
      const std::array<double, COORDINATES> tail {
        1.0, -center_, 0.0, displacement(0.0)};
      const std::array<double, COORDINATES> direction {
        0.0, 1.0, 0.0, slope(0.0)};
      const std::array<double, COORDINATES> spring {
        0.0,
        0.0,
        slosh.mass * slosh_frequency * slosh_frequency,
        generalized_mass() * bending_frequency * bending_frequency};
      const std::array<double, COORDINATES> damper {
        0.0,
        0.0,
        2.0 * slosh_damping * slosh_frequency * slosh.mass,
        2.0 * bending_damping * bending_frequency * generalized_mass()};
      std::array<Row, COORDINATES> system {};
      for (std::size_t i {0}; i < COORDINATES; ++i)
      {
        for (std::size_t j {0}; j < COORDINATES; ++j)
        {
          system[i][j] = mass[i][j] * s * s + potential_hessian(i, j) -
            thrust_ * tail[i] * direction[j];
        }
        system[i][i] += damper[i] * s + spring[i];
        system[i][COORDINATES] = thrust_ * tail[i];
      }
      for (std::size_t column {0}; column < COORDINATES; ++column)
      {
        std::size_t pivot {column};
        for (std::size_t row {column}; row < COORDINATES; ++row)
        {
          if (std::abs(system[row][column]) > std::abs(system[pivot][column]))
          {
            pivot = row;
          }
        }
        std::swap(system[column], system[pivot]);
        for (std::size_t row {0}; row < COORDINATES; ++row)
        {
          if (row != column)
          {
            const std::complex<double> factor {
              system[row][column] / system[column][column]};
            for (std::size_t k {column}; k <= COORDINATES; ++k)
            {
              system[row][k] -= factor * system[column][k];
            }
          }
        }
      }
      return system[1][COORDINATES] / system[1][1] +
        slope(sensor_station) * system[3][COORDINATES] / system[3][3];
    }

  private:

    template <typename Function>
    double integral(const double end, const Function& function) const
    {
      // Gauss's three points in each of twelve panels.
      const int panels {12};
      const double half {0.5 * end / panels};
      double sum {0.0};
      for (int i {0}; i < panels; ++i)
      {
        const double middle {(2 * i + 1) * half};
        const double offset {half * std::sqrt(0.6)};
        sum += half * (5.0 * function(middle - offset) +
          8.0 * function(middle) + 5.0 * function(middle + offset)) / 9.0;
      }
      return sum;
    }

    /// Of the apparent gravity a: a sum_k m_k X_k, X the distance ahead of the
    /// tail. At equilibrium the thrust balances it, so moving the tail along
    /// the axis costs nothing and the tail can be the origin.
    double potential(const double theta, const double eta, const double q) const
    {
      double sum {0.0};
      for (const Particle& particle : particles_)
      {
        // cos - 1, to keep the digits of a small angle.
        sum += particle.mass * integral(particle.station,
          [&](const double s)
          {
            return -2.0 * std::pow(std::sin(0.5 * (theta + slope(s) * q)), 2);
          });
      }
      const Particle& slosh {particles_.back()};
      sum -= slosh.mass * eta * std::sin(theta + slope(slosh.station) * q);
      return thrust_ / mass_ * sum;
    }

    double potential_hessian(const std::size_t i, const std::size_t j) const
    {
      if (i == 0 || j == 0)
      {
        return 0.0; // sideways motion of the whole does no work against a
      }
      const double h {1.0e-4};
      const auto at = [&](const double first, const double second)
      {
        std::array<double, COORDINATES> x {};
        x[i] += first * h;
        x[j] += second * h;
        return potential(x[1], x[2], x[3]);
      };
      return (at(1.0, 1.0) - at(1.0, -1.0) - at(-1.0, 1.0) + at(-1.0, -1.0)) /
        (4.0 * h * h);
    }

    std::vector<Particle> particles_;
    std::array<double, 4> slopes_;
    double length_;
    double thrust_;
    double mass_ {0.0};
    double center_ {0.0};
    double inertia_ {0.0};
    double tail_displacement_ {0.0};
};

/// The polynomials of (9.4) against the particles, with every coupling present:
/// the slope of the shape at the slosh mass, the geometric stiffness, a sensor
/// that sees bending, and a thrust that follows the tail.
TEST(PlanarVehicleTests, ResponseEqualsThatOfParticlesOnABentAxis)
{
  RandomNumbers random {22};
  for (int trial {0}; trial < 60; ++trial)
  {
    const double length {random.between(30.0, 70.0)};
    std::vector<ParticleVehicle::Particle> particles;
    for (int i {0}; i < 12; ++i)
    {
      particles.push_back({
        random.between(2.0e4, 1.0e5), length * (i + random.between(0.0, 1.0)) /
          12.0});
    }
    particles.push_back({
      random.between(1.0e4, 1.0e5), random.between(0.05, 0.95) * length});
    const double thrust {random.between(0.5e7, 3.0e7)};
    const ParticleVehicle vehicle {
      particles,
      {0.0, random.between(-0.2, 0.2), random.between(-0.2, 0.2),
        random.between(-0.2, 0.2)},
      length,
      thrust};
    const double slosh_station {particles.back().station};
    const double slosh_frequency {random.between(1.0, 5.0)};
    const double slosh_damping {random.between(0.0, 0.05)};
    const double bending_frequency {random.between(8.0, 40.0)};
    const double bending_damping {random.between(0.0, 0.03)};
    const double sensor_station {random.between(0.0, 1.0) * length};
    const PlanarVehicle<double> planar {
      vehicle.mass(),
      vehicle.inertia(),
      thrust,
      vehicle.center(),
      SloshMass<double> {
        particles.back().mass,
        slosh_station - vehicle.center(),
        slosh_frequency,
        slosh_damping},
      BendingMode<double> {
        vehicle.generalized_mass(),
        bending_frequency,
        bending_damping,
        vehicle.geometric_stiffness(),
        vehicle.displacement(0.0),
        vehicle.slope(0.0),
        vehicle.displacement(slosh_station),
        vehicle.slope(slosh_station),
        vehicle.slope(sensor_station)}};
    const TransferFunction<double> response {planar.sensed_attitude_response()};
    for (const std::complex<double> s : {
      std::complex<double> {0.3, 0.7},
      std::complex<double> {-0.2, slosh_frequency},
      std::complex<double> {1.0, 1.1 * bending_frequency},
      std::complex<double> {-3.0, 0.0},
      std::complex<double> {0.5, 60.0}})
    {
      const std::complex<double> expected {-vehicle.sensed_attitude(
        s,
        slosh_frequency,
        slosh_damping,
        bending_frequency,
        bending_damping,
        sensor_station)};
      const std::complex<double> found {
        standard(response.value(Complex<double> {s.real(), s.imag()}))};
      EXPECT_LT(std::abs(found - expected), 2.0e-6 * std::abs(expected))
        << "trial " << trial << " at s = " << s;
    }
  }
}

/// All roots of a polynomial by the Durand-Kerner iteration.
std::vector<std::complex<double>> roots(const Polynomial<double>& polynomial)
{
  std::vector<double> c {polynomial.coefficients()};
  std::vector<std::complex<double>> found;
  while (c.front() == 0.0)
  {
    c.erase(c.begin());
    found.push_back(0.0);
  }
  const std::size_t degree {c.size() - 1};
  // In units of the geometric mean of the roots.
  const double unit {std::pow(
    std::abs(c.front() / c.back()), 1.0 / static_cast<double>(degree))};
  std::vector<std::complex<double>> x;
  for (std::size_t i {0}; i < degree; ++i)
  {
    x.push_back(
      std::pow(std::complex<double> {0.4, 0.9}, static_cast<double>(i)));
  }
  for (int iteration {0}; iteration < 500; ++iteration)
  {
    for (std::size_t i {0}; i < degree; ++i)
    {
      std::complex<double> value {1.0, 0.0};
      std::complex<double> product {1.0, 0.0};
      for (std::size_t j {degree}; j > 0; --j)
      {
        const double coefficient {c[j - 1] / c[degree] *
          std::pow(unit, static_cast<double>(j - 1) -
            static_cast<double>(degree))};
        value = value * x[i] + coefficient;
      }
      for (std::size_t j {0}; j < degree; ++j)
      {
        if (j != i)
        {
          product *= x[i] - x[j];
        }
      }
      x[i] -= value / product;
    }
  }
  for (const std::complex<double>& root : x)
  {
    found.push_back(unit * root);
  }
  return found;
}

double largest_real_part(const Polynomial<double>& polynomial)
{
  double largest {-INFINITE};
  for (const std::complex<double>& root : roots(polynomial))
  {
    largest = std::max(largest, root.real());
  }
  return largest;
}

/// The loop gain of the law delta = K_p theta + K_d theta'.
TransferFunction<double> loop_gain(
  const PlanarVehicle<double>& vehicle,
  const double natural_frequency,
  const double damping_ratio)
{
  const AttitudeGains<double> gains {
    vehicle.attitude_gains(natural_frequency, damping_ratio)};
  return TransferFunction<double> {
    Polynomial<double> {{gains.proportional, gains.rate}},
    Polynomial<double> {{1.0}}}.in_series_with(
      vehicle.sensed_attitude_response());
}

/// The gains place both roots of the rigid vehicle, and the centre of
/// percussion is where a side force at the gimbal leaves the vehicle at rest.
TEST(PlanarVehicleTests, RigidVehicleHasTheDesignedRootsAndPercussionPoint)
{
  const double mass {8.0e5};
  const double inertia {2.0e8};
  const double thrust {1.5e7};
  const double arm {22.0};
  const PlanarVehicle<double> vehicle {
    mass, inertia, thrust, arm, std::nullopt, std::nullopt};
  const std::vector<std::complex<double>> found {
    roots(loop_gain(vehicle, 0.9, 0.6).closed_loop_polynomial())};
  ASSERT_EQ(found.size(), std::size_t {2});
  for (const std::complex<double>& root : found)
  {
    EXPECT_NEAR(std::abs(root), 0.9, 1.0e-13);
    EXPECT_NEAR(root.real(), -0.6 * 0.9, 1.0e-13);
  }
  const double x {vehicle.center_of_percussion()};
  EXPECT_NEAR(1.0 / mass, x * arm / inertia, 1.0e-20);
  EXPECT_EQ(vehicle.axial_acceleration(), thrust / mass);
  EXPECT_FALSE(vehicle.unstable_slosh_stations().has_value());
  EXPECT_FALSE(vehicle.bending_frequency().has_value());
}

/// An undamped slosh mass drives the closed loop unstable exactly between the
/// two stations of (9.9), whatever the gains. The roots are found, not tested
/// for their sign only, and Routh's test must agree.
TEST(PlanarVehicleTests, SloshIsUnstableBetweenTheStatedStations)
{
  RandomNumbers random {23};
  for (int trial {0}; trial < 40; ++trial)
  {
    const double mass {1.0e6};
    const double inertia {random.between(1.5e8, 5.0e8)};
    const double thrust {random.between(1.0e7, 3.0e7)};
    const double arm {random.between(15.0, 35.0)};
    const double slosh_mass {random.between(0.01, 0.15) * mass};
    const double slosh_frequency {random.between(1.5, 5.0)};
    const double natural_frequency {random.between(0.3, 1.2)};
    const double damping_ratio {random.between(0.3, 1.2)};
    const auto vehicle_with = [&](const double station)
    {
      return PlanarVehicle<double> {
        mass, inertia, thrust, arm,
        SloshMass<double> {slosh_mass, station, slosh_frequency, 0.0},
        std::nullopt};
    };
    const SloshStations<double> interval {
      *vehicle_with(0.0).unstable_slosh_stations()};
    EXPECT_LT(interval.aft, 0.0);
    EXPECT_GT(interval.forward, 0.0);
    const double span {interval.forward - interval.aft};
    for (const double place : {-0.5, -0.01, 0.01, 0.3, 0.7, 0.99, 1.01, 1.4})
    {
      const double station {interval.aft + place * span};
      if (slosh_mass * station * station / inertia > 0.8)
      {
        continue;
      }
      const Polynomial<double> polynomial {
        loop_gain(vehicle_with(station), natural_frequency, damping_ratio)
          .closed_loop_polynomial()};
      const double growth {largest_real_part(polynomial)};
      const bool is_inside {place > 0.0 && place < 1.0};
      EXPECT_EQ(growth > 0.0, is_inside)
        << "trial " << trial << " at " << place << ": " << growth << " 1/s";
      EXPECT_GT(std::abs(growth), 1.0e-9);
      EXPECT_EQ(polynomial.is_hurwitz(), !is_inside);
    }
  }
}

/// The example of section 9.6: a uniform bar with its first free-free mode.
struct Bar
{
  double length {60.0};
  double mass {1.0e6};
  double thrust {2.0e7};
  double frequency {20.0};
  double damping {0.01};
  double beta {4.730040744862704}; // cos(beta) cosh(beta) = 1

  double shape(const double xi, const int derivative) const
  {
    const double sigma {(std::cosh(beta) - std::cos(beta)) /
      (std::sinh(beta) - std::sin(beta))};
    const double b {beta * xi};
    if (derivative == 0)
    {
      return 0.5 * (std::cosh(b) + std::cos(b) -
        sigma * (std::sinh(b) + std::sin(b)));
    }
    return 0.5 * beta / length *
      (std::sinh(b) - std::sin(b) - sigma * (std::cosh(b) + std::cos(b)));
  }

  PlanarVehicle<double> vehicle() const
  {
    // K_g = -int T (1 - x/l) phi'^2 dx, by the midpoint rule.
    double integral {0.0};
    const int points {20000};
    for (int i {0}; i < points; ++i)
    {
      const double xi {(i + 0.5) / points};
      integral += (1.0 - xi) * std::pow(shape(xi, 1), 2) * length / points;
    }
    return PlanarVehicle<double> {
      mass, mass * length * length / 12.0, thrust, 0.5 * length, std::nullopt,
      BendingMode<double> {
        0.25 * mass,
        frequency,
        damping,
        -thrust * integral,
        shape(0.0, 0),
        shape(0.0, 1),
        0.0,
        0.0,
        shape(0.6, 1)}};
  }
};

/// Without a filter the bar rings up, with the notch it does not, and the notch
/// takes exactly z_z/z_p of the gain at the bending frequency. The numbers are
/// those of the table of section 9.6; the roots are found here by another
/// method. The sampled notch gives the same margins as its prototype to the
/// distortion of the frequency axis.
TEST(PlanarVehicleTests, NotchStabilizesTheBendingBar)
{
  const Bar bar;
  const PlanarVehicle<double> vehicle {bar.vehicle()};
  const double bending {*vehicle.bending_frequency()};
  EXPECT_NEAR(bending, 19.949, 5.0e-4);
  const TransferFunction<double> bare {loop_gain(vehicle, 0.8, 0.7)};
  const double zero_damping {0.1};
  const double pole_damping {0.7};
  const TransferFunction<double> notch {
    Polynomial<double> {{
      1.0, 2.0 * zero_damping / bending, 1.0 / (bending * bending)}},
    Polynomial<double> {{
      1.0, 2.0 * pole_damping / bending, 1.0 / (bending * bending)}}};
  const TransferFunction<double> filtered {bare.in_series_with(notch)};

  EXPECT_NEAR(
    largest_real_part(bare.closed_loop_polynomial()), 0.440, 5.0e-4);
  EXPECT_NEAR(
    largest_real_part(filtered.closed_loop_polynomial()), -0.113, 5.0e-4);
  EXPECT_FALSE(bare.closed_loop_polynomial().is_hurwitz());
  EXPECT_TRUE(filtered.closed_loop_polynomial().is_hurwitz());

  const double gain {bare.frequency_response(bending).magnitude()};
  EXPECT_NEAR(gain, 3.200, 5.0e-4);
  EXPECT_NEAR(
    filtered.frequency_response(bending).magnitude() / gain,
    zero_damping / pole_damping,
    1.0e-13);

  const auto margin = [](const auto& response)
  {
    return gain_crossings(response, 0.1, 5.0, 100);
  };
  const std::vector<GainCrossing<double>> without {
    margin([&bare](const double w) { return bare.frequency_response(w); })};
  const std::vector<GainCrossing<double>> with {margin(
    [&filtered](const double w) { return filtered.frequency_response(w); })};
  ASSERT_EQ(without.size(), std::size_t {1});
  ASSERT_EQ(with.size(), std::size_t {1});
  EXPECT_NEAR(without[0].angular_frequency, 1.229, 5.0e-4);
  EXPECT_NEAR(without[0].phase_margin * 180.0 / PI, 65.1, 0.05);
  EXPECT_NEAR(with[0].angular_frequency, 1.226, 5.0e-4);
  EXPECT_NEAR(with[0].phase_margin * 180.0 / PI, 60.8, 0.05);

  const SecondOrderFilter<double> sampled {SecondOrderFilter<double>::notch(
    bending, zero_damping, pole_damping, 0.02)};
  const std::vector<GainCrossing<double>> in_flight {
    margin([&](const double w)
    {
      return bare.frequency_response(w) * sampled.frequency_response(w);
    })};
  ASSERT_EQ(in_flight.size(), std::size_t {1});
  EXPECT_NEAR(in_flight[0].phase_margin, with[0].phase_margin, 3.0e-3);
}

/// Thrust can take all the stiffness of a mode. Then there is no bending
/// frequency to report, and the loop is not stable.
TEST(PlanarVehicleTests, BuckledModeHasNoFrequency)
{
  BendingMode<double> mode {
    2.0e5, 3.0, 0.01, -2.0e6, 1.0, -0.08, 0.0, 0.0, 0.01};
  const auto vehicle = [&mode]()
  {
    return PlanarVehicle<double> {
      1.0e6, 3.0e8, 2.0e7, 30.0, std::nullopt, mode};
  };
  ASSERT_TRUE(vehicle().bending_frequency().has_value());
  EXPECT_NEAR(
    *vehicle().bending_frequency(),
    std::sqrt((2.0e5 * 9.0 - 2.0e6 + 2.0e7 * 0.08) / 2.0e5),
    1.0e-14);
  mode.geometric_stiffness = -4.0e6;
  EXPECT_FALSE(vehicle().bending_frequency().has_value());
  EXPECT_FALSE(
    loop_gain(vehicle(), 0.5, 0.7).closed_loop_polynomial().is_hurwitz());
}

TEST(PlanarVehicleTests, RefusesImpossibleParameters)
{
  using Vehicle = PlanarVehicle<double>;
  const SloshMass<double> slosh {1.0e5, 5.0, 3.0, 0.01};
  const BendingMode<double> mode {
    2.5e5, 20.0, 0.01, -1.0e6, 1.0, -0.08, 0.3, 0.01, 0.02};
  EXPECT_NO_THROW((Vehicle {1.0e6, 3.0e8, 2.0e7, 30.0, slosh, mode}));
  for (const double bad : {0.0, -1.0, NOT_A_NUMBER, INFINITE})
  {
    EXPECT_THROW(
      (Vehicle {bad, 3.0e8, 2.0e7, 30.0, std::nullopt, std::nullopt}),
      std::invalid_argument);
    EXPECT_THROW(
      (Vehicle {1.0e6, bad, 2.0e7, 30.0, std::nullopt, std::nullopt}),
      std::invalid_argument);
    EXPECT_THROW(
      (Vehicle {1.0e6, 3.0e8, bad, 30.0, std::nullopt, std::nullopt}),
      std::invalid_argument);
    EXPECT_THROW(
      (Vehicle {1.0e6, 3.0e8, 2.0e7, bad, std::nullopt, std::nullopt}),
      std::invalid_argument);
    SloshMass<double> bad_slosh {slosh};
    bad_slosh.natural_frequency = bad;
    EXPECT_THROW(
      (Vehicle {1.0e6, 3.0e8, 2.0e7, 30.0, bad_slosh, std::nullopt}),
      std::invalid_argument);
    BendingMode<double> bad_mode {mode};
    bad_mode.generalized_mass = bad;
    EXPECT_THROW(
      (Vehicle {1.0e6, 3.0e8, 2.0e7, 30.0, std::nullopt, bad_mode}),
      std::invalid_argument);
    bad_mode = mode;
    bad_mode.natural_frequency = bad;
    EXPECT_THROW(
      (Vehicle {1.0e6, 3.0e8, 2.0e7, 30.0, std::nullopt, bad_mode}),
      std::invalid_argument);
  }
  // Mass matrices that no body has: a slosh mass far outside, and one that
  // moves more with the mode than the whole mode weighs.
  SloshMass<double> outside {slosh};
  outside.station = 60.0;
  EXPECT_THROW(
    (Vehicle {1.0e6, 3.0e8, 2.0e7, 30.0, outside, std::nullopt}),
    std::invalid_argument);
  BendingMode<double> light {mode};
  light.slosh_displacement = 2.0;
  EXPECT_THROW(
    (Vehicle {1.0e6, 3.0e8, 2.0e7, 30.0, slosh, light}),
    std::invalid_argument);
}

//------------------------------------------------------------------------------
// The autopilot as a whole
//------------------------------------------------------------------------------

template <typename Field>
struct StageMotion
{
  Quaternion<Field> quaternion;
  Vector3<Field> angular_velocity;
  GimbalState<Field> gimbals[ENGINE_CAPACITY];

  StageMotion add_scaled(const Field factor, const StageMotion& direction) const
  {
    StageMotion result {*this};
    for (int i {0}; i < 4; ++i)
    {
      result.quaternion[i] += factor * direction.quaternion[i];
    }
    result.angular_velocity = Algebra::FixedSize::add_scaled(
      angular_velocity, factor, direction.angular_velocity);
    for (int i {0}; i < ENGINE_CAPACITY; ++i)
    {
      result.gimbals[i] = gimbals[i].add_scaled(factor, direction.gimbals[i]);
    }
    return result;
  }
};

/// The pointing error, rad, once a second.
struct FlightRecord
{
  std::vector<double> errors;
  int limited_gimbals {0};
};

/// Section 10 with 33 engines: error, feedback, notch, limit, torque,
/// allocation every 20 ms, actuators and rigid body in between. An engine with
/// a gimbal fails at 3 s, a gimbal sticks at 6 s, a fixed engine fails at 9 s.
template <typename Field>
FlightRecord fly()
{
  const auto f = [](const double value) { return static_cast<Field>(value); };
  std::vector<EngineMount<Field>> mounts;
  for (const EngineMount<double>& mount : three_rings())
  {
    mounts.push_back(EngineMount<Field> {
      {{f(mount.gimbal_point[0]), f(mount.gimbal_point[1]),
        f(mount.gimbal_point[2])}},
      f(mount.angle_limit),
      GimbalAngles<Field>::zero()});
  }
  EngineCluster<Field> cluster {EngineCluster<Field>::make(mounts)};
  Field thrusts[ENGINE_CAPACITY] {};
  for (int i {0}; i < cluster.engine_count(); ++i)
  {
    thrusts[i] = f(2.3e6);
  }
  const Vector3<Field> center_of_mass {{f(28.0), f(0.1), f(-0.05)}};
  const Matrix3<Field> inertia {{
    {{f(3.0e7), f(2.0e6), f(-1.0e6)}},
    {{f(2.0e6), f(1.2e9), f(5.0e6)}},
    {{f(-1.0e6), f(5.0e6), f(1.2e9)}}}};
  const QuaternionFeedback<Field> feedback {QuaternionFeedback<Field>::make(
    {{f(0.6), f(0.5), f(0.5)}},
    {{f(0.8), f(0.8), f(0.8)}},
    {{f(0.1), f(0.06), f(0.06)}},
    {{f(0.2), f(0.1), f(0.1)}})};
  const SecondOrderFilter<Field> notch {
    SecondOrderFilter<Field>::notch(f(15.0), f(0.1), f(0.7), f(0.02))};
  const GimbalActuator<Field> actuator {
    GimbalActuator<Field>::make(f(30.0), f(0.7), f(0.26), f(0.35))};
  const AttitudeCommand<Field> command {AttitudeCommand<Field>::hold(
    normalized_quaternion(
      Quaternion<Field> {{f(0.9), f(0.1), f(-0.25), f(0.2)}}))};

  StageMotion<Field> motion {
    identity_quaternion<Field>(), {{f(0.02), f(-0.01), f(0.015)}}, {}};
  SecondOrderFilterState<Field> filters[3];
  for (int axis {0}; axis < 3; ++axis)
  {
    filters[axis] = notch.steady_state(feedback.feedback_angular_acceleration(
      attitude_error(command, motion.quaternion, motion.angular_velocity))[
        axis]);
  }
  FlightRecord record;
  for (int sample {0}; sample < 50 * 40; ++sample)
  {
    if (sample == 150)
    {
      thrusts[5] = f(0.0);
    }
    if (sample == 300)
    {
      cluster = cluster.with_engine(8, EngineMount<Field>::fixed(
        cluster.mounts()[8].gimbal_point, actuator.angles(motion.gimbals[8])));
    }
    if (sample == 450)
    {
      thrusts[25] = f(0.0);
    }
    const AttitudeError<Field> error {attitude_error(
      command, motion.quaternion, motion.angular_velocity)};
    if (sample % 50 == 0)
    {
      record.errors.push_back(
        static_cast<double>(norm(rotation_vector(error.quaternion))));
    }
    const Vector3<Field> wanted {feedback.feedback_angular_acceleration(error)};
    Vector3<Field> filtered {zero_vector<Field>()};
    for (int axis {0}; axis < 3; ++axis)
    {
      const FilterUpdate<Field> update {
        notch.update(filters[axis], wanted[axis])};
      filters[axis] = update.state;
      filtered[axis] = update.output;
    }
    const Allocation<Field> allocation {cluster.allocate(
      thrusts,
      center_of_mass,
      torque_from_angular_acceleration(
        inertia,
        motion.angular_velocity,
        feedback.limited_angular_acceleration(filtered)))};
    const auto right_hand_side = [&](const Field, const StageMotion<Field>& y)
    {
      StageMotion<Field> derivative {};
      GimbalAngles<Field> angles[ENGINE_CAPACITY] {};
      for (int i {0}; i < cluster.engine_count(); ++i)
      {
        const bool turns {cluster.mounts()[i].is_gimbaled()};
        angles[i] = turns ?
          actuator.angles(y.gimbals[i]) : cluster.mounts()[i].fixed_angles;
        if (turns)
        {
          derivative.gimbals[i] =
            actuator.derivative(y.gimbals[i], allocation.angles[i]);
        }
      }
      const Vector3<Field> torque {
        cluster.wrench(thrusts, angles, center_of_mass).torque};
      const Vector3<Field> momentum {
        matrix_vector_product(inertia, y.angular_velocity)};
      const Vector3<Field> net {
        subtract(torque, cross(y.angular_velocity, momentum))};
      const Vector3<Field>& a {inertia[0]};
      const Vector3<Field>& b {inertia[1]};
      const Vector3<Field>& c {inertia[2]};
      const Field determinant {dot(a, cross(b, c))};
      derivative.angular_velocity = Vector3<Field> {{
        dot(net, cross(b, c)) / determinant,
        dot(a, cross(net, c)) / determinant,
        dot(a, cross(b, net)) / determinant}};
      derivative.quaternion =
        quaternion_derivative(y.quaternion, y.angular_velocity);
      return derivative;
    };
    for (int step {0}; step < 2; ++step)
    {
      motion = Numerical::ODE::runge_kutta_4_step_state(
        right_hand_side, f(0.0), motion, f(0.01));
      motion.quaternion = normalized_quaternion(motion.quaternion);
      for (int i {0}; i < cluster.engine_count(); ++i)
      {
        motion.gimbals[i] = actuator.project(motion.gimbals[i]);
        EXPECT_LE(std::abs(motion.gimbals[i].pitch), actuator.angle_limit());
        EXPECT_LE(std::abs(motion.gimbals[i].yaw), actuator.angle_limit());
        record.limited_gimbals +=
          std::abs(motion.gimbals[i].pitch_rate) == actuator.rate_limit() ||
          std::abs(motion.gimbals[i].pitch) == actuator.angle_limit();
      }
    }
  }
  return record;
}

/// The stage turns to the commanded attitude while three things break, and
/// settles there. Kernels may run in single precision; it flies the same
/// flight.
///
/// In single precision the quaternion stands still once a step of h = 10 ms
/// changes it by less than half a unit in the last place, 3e-8. The body then
/// creeps at w_n/(2 z) = 0.31 1/s of the error, so an axis stops at
/// 2 x 3e-8/(0.31 h) = 1.9e-5 rad, and three axes at 3.3e-5 rad together.
TEST(AutopilotTests, SurvivesThreeFailuresInBothPrecisions)
{
  const FlightRecord exact {fly<double>()};
  const FlightRecord single {fly<float>()};
  ASSERT_EQ(exact.errors.size(), std::size_t {40});
  EXPECT_NEAR(
    exact.errors.front(),
    2.0 * std::acos(0.9 / std::sqrt(0.81 + 0.01 + 0.0625 + 0.04)),
    1.0e-12);
  EXPECT_LT(exact.errors.back(), 1.0e-6);
  EXPECT_LT(single.errors.back(), 4.0e-5);
  EXPECT_GT(exact.limited_gimbals, 0);
  for (std::size_t second {0}; second < exact.errors.size(); ++second)
  {
    EXPECT_NEAR(single.errors[second], exact.errors[second], 4.0e-5);
  }
}

} // namespace

} // namespace ThrustVectorControl
} // namespace Dynamics
} // namespace GoogleUnitTests
