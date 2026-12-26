//------------------------------------------------------------------------------
/// \file emit_attitude_control_golden.cpp
/// \brief Golden vectors of the gimbal actuators, the attitude feedback, the
///   filters, the allocation, the jets and the planar vehicle, from
///   Cosmos/Source/Dynamics/{Gimbal,AttitudeControl}, for the Rust twins
///   cosmos_dynamics::{gimbal, attitude_control}.
///
/// Build and run: Cosmos/Rust/tools/emit_vehicle_golden.sh attitude_control
///
/// Every row holds all its inputs, with 17 significant digits, so that no row
/// depends on another and errors cannot build up from row to row. SI units and
/// radians. The numbers are chosen for the comparison and describe no vehicle.
/// Never regenerate a table to make a failing comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Algebra/FixedSize/FixedSize.h"
#include "Dynamics/AttitudeControl/Allocation.h"
#include "Dynamics/AttitudeControl/AttitudeError.h"
#include "Dynamics/AttitudeControl/PlanarVehicle.h"
#include "Dynamics/AttitudeControl/QuaternionFeedback.h"
#include "Dynamics/AttitudeControl/ReactionControl.h"
#include "Dynamics/AttitudeControl/SecondOrderFilter.h"
#include "Dynamics/Gimbal/GimbalActuator.h"
#include "Dynamics/Gimbal/ThrustWrench.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

using namespace Algebra::FixedSize;
using namespace Dynamics::AttitudeControl;
using namespace Dynamics::Gimbal;

namespace
{

/// The same numbers on every machine: a multiplicative congruential generator
/// modulo the prime 2^31 - 1, with the multiplier 48271 (std::minstd_rand).
class Uniform
{
  public:

    explicit Uniform(const std::uint64_t seed):
      state_{seed}
    {}

    double between(const double low, const double high)
    {
      state_ = state_ * 48271 % 2147483647;
      return low + (high - low) * (static_cast<double>(state_) / 2147483647.0);
    }

    Vector3<double> vector(const double size)
    {
      Vector3<double> v {zero_vector<double>()};
      for (int i {0}; i < 3; ++i)
      {
        v[i] = between(-size, size);
      }
      return v;
    }

    /// Unit, with a scalar part of either sign.
    Quaternion<double> quaternion()
    {
      Quaternion<double> q {};
      for (int i {0}; i < 4; ++i)
      {
        q[i] = between(-1.0, 1.0);
      }
      return normalized_quaternion(q);
    }

  private:

    std::uint64_t state_;
};

/// The cells of one line.
class Row
{
  public:

    explicit Row(const char* const name = nullptr)
    {
      if (name != nullptr)
      {
        std::printf("%s", name);
        is_empty_ = false;
      }
    }

    Row(const Row&) = delete;
    Row& operator=(const Row&) = delete;

    ~Row()
    {
      std::printf("\n");
    }

    Row& number(const double value)
    {
      std::printf(is_empty_ ? "%.17g" : "\t%.17g", value);
      is_empty_ = false;
      return *this;
    }

    Row& numbers(const std::initializer_list<double> values)
    {
      for (const double value : values)
      {
        number(value);
      }
      return *this;
    }

    Row& vector(const Vector3<double>& v)
    {
      return numbers({v[0], v[1], v[2]});
    }

    Row& quaternion(const Quaternion<double>& q)
    {
      return numbers({q[0], q[1], q[2], q[3]});
    }

  private:

    bool is_empty_ {true};
};

void emit_thrust()
{
  std::printf("# source: Cosmos/Source/Dynamics/Gimbal/ThrustWrench.h\n");
  std::printf(
    "thrust\tpitch\tyaw\tgx\tgy\tgz\trx\try\trz\t"
    "dx\tdy\tdz\tfx\tfy\tfz\tmx\tmy\tmz\n");
  Uniform random {11};
  for (int k {0}; k < 40; ++k)
  {
    const double thrust {random.between(1.0e3, 3.0e6)};
    const GimbalAngles<double> angles {
      random.between(-0.5, 0.5), random.between(-0.5, 0.5)};
    const Vector3<double> gimbal {random.vector(5.0)};
    const Vector3<double> reference {random.vector(40.0)};
    const ThrustWrench<double> wrench {
      thrust_wrench(thrust, angles, gimbal, reference)};
    Row {}.numbers({thrust, angles.pitch, angles.yaw})
      .vector(gimbal)
      .vector(reference)
      .vector(thrust_direction(angles))
      .vector(wrench.force)
      .vector(wrench.torque);
  }
}

/// One step of an actuator. First 240 successive ones with commands that reach
/// both limits, then steps from states that a stage or a caller may hold,
/// outside of the limits too.
void emit_actuator()
{
  std::printf("# source: Cosmos/Source/Dynamics/Gimbal/GimbalActuator.h\n");
  std::printf(
    "natural_frequency\tdamping_ratio\tangle_limit\trate_limit\t"
    "pitch\tyaw\tpitch_rate\tyaw_rate\tpitch_command\tyaw_command\ttime_step\t"
    "next_pitch\tnext_yaw\tnext_pitch_rate\tnext_yaw_rate\n");
  const auto emit = [](
    const GimbalActuator<double>& actuator,
    const GimbalState<double>& state,
    const GimbalAngles<double>& command,
    const double time_step)
  {
    const GimbalState<double> next {actuator.step(state, command, time_step)};
    Row {}.numbers({
      actuator.natural_frequency(), actuator.damping_ratio(),
      actuator.angle_limit(), actuator.rate_limit(),
      state.pitch, state.yaw, state.pitch_rate, state.yaw_rate,
      command.pitch, command.yaw, time_step,
      next.pitch, next.yaw, next.pitch_rate, next.yaw_rate});
    return next;
  };
  Uniform random {12};
  const auto quick = GimbalActuator<double>::make(30.0, 0.7, 0.18, 0.9);
  GimbalState<double> state {GimbalState<double>::zero()};
  for (int k {0}; k < 6; ++k)
  {
    const GimbalAngles<double> command {
      random.between(-0.4, 0.4), random.between(-0.2, 0.2)};
    for (int i {0}; i < 40; ++i)
    {
      state = emit(quick, state, command, 0.01);
    }
  }
  for (int k {0}; k < 80; ++k)
  {
    const auto actuator = GimbalActuator<double>::make(
      random.between(5.0, 60.0),
      random.between(0.1, 1.6),
      random.between(0.05, 0.5),
      random.between(0.1, 2.0));
    const GimbalState<double> start {
      random.between(-0.6, 0.6), random.between(-0.6, 0.6),
      random.between(-3.0, 3.0), random.between(-3.0, 3.0)};
    const GimbalAngles<double> command {
      random.between(-0.6, 0.6), random.between(-0.6, 0.6)};
    emit(actuator, start, command, random.between(0.0005, 0.02));
  }
}

/// The feedback with fixed gains and a fixed inertia, which the comment lines
/// give. The attitudes include the half turns, where the short way is a
/// convention, and every attitude comes with both of its quaternions.
void emit_feedback()
{
  const Vector3<double> frequency {{0.6, 0.25, 0.35}};
  const Vector3<double> damping {{0.5, 0.8, 1.2}};
  const Vector3<double> largest_rate {{0.1, 0.03, 0.05}};
  const Vector3<double> largest_acceleration {{0.02, 0.01, 0.015}};
  const Matrix3<double> inertia {{
    {1200.0, 100.0, -200.0}, {100.0, 2200.0, 300.0}, {-200.0, 300.0, 3100.0}}};
  const auto feedback = QuaternionFeedback<double>::make(
    frequency, damping, largest_rate, largest_acceleration);
  std::printf(
    "# source: Cosmos/Source/Dynamics/AttitudeControl/"
    "{AttitudeError,QuaternionFeedback}.h\n");
  std::printf(
    "# natural_frequency 0.6 0.25 0.35, damping_ratio 0.5 0.8 1.2, "
    "maximum_angular_velocity 0.1 0.03 0.05, "
    "maximum_angular_acceleration 0.02 0.01 0.015\n");
  std::printf(
    "# inertia 1200 100 -200, 100 2200 300, -200 300 3100, kg m^2 "
    "(Wie, Problem 7.14, p. 429)\n");
  std::printf(
    "cw\tcx\tcy\tcz\tcrx\tcry\tcrz\tcax\tcay\tcaz\tqw\tqx\tqy\tqz\t"
    "wx\twy\twz\t"
    "ew\tex\tey\tez\terx\tery\terz\tvx\tvy\tvz\tffx\tffy\tffz\t"
    "fbx\tfby\tfbz\tlyapunov\ttx\tty\ttz\n");
  const auto emit = [&](
    const AttitudeCommand<double>& command,
    const Quaternion<double>& q,
    const Vector3<double>& w)
  {
    const AttitudeError<double> error {attitude_error(command, q, w)};
    Row {}.quaternion(command.quaternion)
      .vector(command.angular_velocity)
      .vector(command.angular_acceleration)
      .quaternion(q)
      .vector(w)
      .quaternion(error.quaternion)
      .vector(error.angular_velocity)
      .vector(rotation_vector(error.quaternion))
      .vector(feed_forward_angular_acceleration(command, error))
      .vector(feedback.feedback_angular_acceleration(error))
      .number(feedback.lyapunov_function(error))
      .vector(feedback.commanded_torque(inertia, command, q, w));
  };
  Uniform random {13};
  const Quaternion<double> identity {{1.0, 0.0, 0.0, 0.0}};
  for (int k {0}; k < 45; ++k)
  {
    AttitudeCommand<double> command {
      random.quaternion(), random.vector(0.2), random.vector(0.02)};
    Quaternion<double> q {random.quaternion()};
    const Vector3<double> w {random.vector(k % 3 == 0 ? 0.01 : 0.3)};
    if (k % 3 == 0)
    {
      // A small error: inside the saturation, where the law is linear.
      const Vector3<double> v {random.vector(0.01)};
      q = hamilton_product(command.quaternion, normalized_quaternion(
        Quaternion<double> {{1.0, v[0], v[1], v[2]}}));
    }
    if (k >= 40)
    {
      // Half turns about the axes and a diagonal, and no error at all.
      command = AttitudeCommand<double>::hold(identity);
      const double r {1.0 / std::sqrt(2.0)};
      const Quaternion<double> half_turns[] {
        {{0.0, 1.0, 0.0, 0.0}},
        {{0.0, 0.0, 1.0, 0.0}},
        {{0.0, 0.0, 0.0, 1.0}},
        {{0.0, 0.0, -r, r}},
        identity};
      q = half_turns[k - 40];
    }
    emit(command, q, w);
    emit(command, {{-q[0], -q[1], -q[2], -q[3]}}, w);
  }
}

/// A filter of one of three kinds; the zeros of a low-pass are printed as
/// zeros, the zero frequency of a notch as the one it is made with.
struct FilterCase
{
  const char* kind;
  double zero_frequency;
  double zero_damping;
  double pole_frequency;
  double pole_damping;
  double sample_time;

  SecondOrderFilter<double> filter() const
  {
    if (std::string {kind} == "notch")
    {
      return SecondOrderFilter<double>::notch(
        zero_frequency, zero_damping, pole_damping, sample_time);
    }
    if (std::string {kind} == "low_pass")
    {
      return SecondOrderFilter<double>::low_pass(
        pole_frequency, pole_damping, sample_time);
    }
    return SecondOrderFilter<double>::make(
      zero_frequency, zero_damping, pole_frequency, pole_damping, sample_time);
  }
};

/// From a frequency far below the Nyquist one to one just below it.
const std::vector<FilterCase>& filter_cases()
{
  static const std::vector<FilterCase> cases {
    {"notch", 20.0, 0.05, 20.0, 0.6, 0.02},
    {"notch", 150.0, 0.0, 150.0, 1.0, 0.02},
    {"low_pass", 0.0, 0.0, 12.0, 0.70710678118654757, 0.01},
    {"low_pass", 0.0, 0.0, 300.0, 0.3, 0.01},
    {"general", 8.0, 0.1, 11.0, 0.9, 0.04},
    {"general", 25.0, -0.4, 14.0, 0.5, 0.005}};
  return cases;
}

void emit_filter()
{
  std::printf(
    "# source: Cosmos/Source/Dynamics/AttitudeControl/SecondOrderFilter.h\n");
  std::printf(
    "kind\tzero_frequency\tzero_damping\tpole_frequency\tpole_damping\t"
    "sample_time\tband_memory\tlow_memory\tinput\t"
    "output\tnext_band_memory\tnext_low_memory\n");
  Uniform random {14};
  for (const FilterCase& c : filter_cases())
  {
    const SecondOrderFilter<double> filter {c.filter()};
    SecondOrderFilterState<double> state {filter.steady_state(0.3)};
    for (int k {0}; k < 40; ++k)
    {
      const double input {random.between(-1.0, 1.0)};
      const FilterUpdate<double> next {filter.update(state, input)};
      Row {c.kind}.numbers({c.zero_frequency, c.zero_damping,
        c.pole_frequency, c.pole_damping, c.sample_time,
        state.band_memory, state.low_memory, input,
        next.output, next.state.band_memory, next.state.low_memory});
      state = next.state;
    }
  }
}

void emit_response()
{
  std::printf(
    "# source: Cosmos/Source/Dynamics/AttitudeControl/SecondOrderFilter.h\n");
  std::printf(
    "kind\tzero_frequency\tzero_damping\tpole_frequency\tpole_damping\t"
    "sample_time\tangular_frequency\treal\timaginary\n");
  for (const FilterCase& c : filter_cases())
  {
    const double nyquist {std::numbers::pi / c.sample_time};
    for (const double w : {0.02 * nyquist, 0.3 * nyquist, 0.55 * nyquist,
      0.95 * nyquist, c.pole_frequency})
    {
      const Complex<double> h {c.filter().frequency_response(w)};
      Row {c.kind}.numbers({c.zero_frequency, c.zero_damping,
        c.pole_frequency, c.pole_damping, c.sample_time,
        w, h.real, h.imaginary});
    }
  }
}

/// A cluster with its thrusts.
struct Cluster
{
  const char* name;
  std::vector<EngineMount<double>> mounts;
  double thrusts[ENGINE_CAPACITY];
  Vector3<double> center_of_mass;
};

/// Three rings of 3, 10 and 20 engines with the outer ring fixed, as on Super
/// Heavy, and with round numbers for everything else; the same with failures
/// and a stuck engine; an irregular cluster; and the full capacity.
std::vector<Cluster> clusters()
{
  std::vector<Cluster> result;
  Cluster rings {"rings", {}, {}, {{28.0, 0.15, -0.1}}};
  const int counts[] {3, 10, 20};
  const double radii[] {1.0, 2.6, 4.1};
  for (int ring {0}; ring < 3; ++ring)
  {
    for (int k {0}; k < counts[ring]; ++k)
    {
      const double angle {2.0 * std::numbers::pi * k / counts[ring]};
      const Vector3<double> point {{
        0.0, radii[ring] * std::cos(angle), radii[ring] * std::sin(angle)}};
      rings.thrusts[rings.mounts.size()] = 2.3e6;
      rings.mounts.push_back(ring < 2 ?
        EngineMount<double>::gimbaled(point, 0.26) :
        EngineMount<double>::fixed(point, GimbalAngles<double>::zero()));
    }
  }
  result.push_back(rings);

  Cluster failures {rings};
  failures.name = "failures";
  failures.thrusts[1] = 0.0;
  failures.thrusts[6] = 0.0;
  failures.thrusts[25] = 0.0;
  failures.mounts[4] =
    EngineMount<double>::fixed(rings.mounts[4].gimbal_point, {0.11, -0.2});
  result.push_back(failures);

  Cluster irregular {"irregular", {
    EngineMount<double>::gimbaled({{0.0, 1.2, 0.3}}, 0.20),
    EngineMount<double>::gimbaled({{0.4, -1.1, 0.9}}, 0.15),
    EngineMount<double>::gimbaled({{-0.2, 0.2, -1.6}}, 0.26),
    EngineMount<double>::gimbaled({{0.1, 2.0, 2.0}}, 0.2),
    EngineMount<double>::gimbaled({{0.6, -2.2, -0.7}}, 0.10),
    EngineMount<double>::fixed({{0.3, 1.5, -2.4}}, {0.05, -0.03})},
    {2.0e6, 1.5e6, 2.2e6, 0.0, 1.0e6, 0.8e6}, {{25.0, 0.2, -0.1}}};
  result.push_back(irregular);

  Uniform random {15};
  Cluster full {"full", {}, {}, random.vector(0.5)};
  full.center_of_mass[0] = 19.0;
  for (int i {0}; i < ENGINE_CAPACITY; ++i)
  {
    full.mounts.push_back(EngineMount<double>::gimbaled(
      random.vector(4.0), random.between(0.02, 0.3)));
    full.thrusts[i] = random.between(1.0e5, 2.0e6);
  }
  result.push_back(full);

  // One engine on the axis has no roll, two side by side have some.
  result.push_back({"single", {
    EngineMount<double>::gimbaled({{0.0, 0.0, 0.0}}, 0.1)},
    {9.0e5}, {{12.0, 0.0, 0.0}}});
  result.push_back({"pair", {
    EngineMount<double>::gimbaled({{0.0, 0.0, 0.8}}, 0.1),
    EngineMount<double>::gimbaled({{0.0, 0.0, -0.8}}, 0.1)},
    {9.0e5, 9.0e5}, {{12.0, 0.0, 0.0}}});
  return result;
}

void emit_clusters()
{
  std::printf(
    "# source: Cosmos/Source/Dynamics/AttitudeControl/Allocation.h\n");
  std::printf(
    "cluster\tgx\tgy\tgz\tangle_limit\tfixed_pitch\tfixed_yaw\tthrust\n");
  for (const Cluster& cluster : clusters())
  {
    for (std::size_t i {0}; i < cluster.mounts.size(); ++i)
    {
      const EngineMount<double>& mount {cluster.mounts[i]};
      Row {cluster.name}.vector(mount.gimbal_point).numbers({
        mount.angle_limit, mount.fixed_angles.pitch, mount.fixed_angles.yaw,
        cluster.thrusts[i]});
    }
  }
}

/// Calls visit(cluster, demand, allocation) for demands from a small part of
/// the authority of the cluster to 1.6 times it.
template <typename Visit>
void for_each_demand(const Visit visit)
{
  Uniform random {16};
  for (const Cluster& cluster : clusters())
  {
    const auto engines = EngineCluster<double>::make(cluster.mounts);
    const Vector3<double> authority {
      engines.torque_authority(cluster.thrusts, cluster.center_of_mass)};
    for (const double size : {0.0, 0.05, 0.2, 0.4, 0.8, 1.6})
    {
      Vector3<double> demand {random.vector(size)};
      for (int axis {0}; axis < 3; ++axis)
      {
        demand[axis] = demand[axis] * authority[axis];
      }
      visit(cluster, engines, authority, demand, engines.allocate(
        cluster.thrusts, cluster.center_of_mass, demand));
    }
  }
}

void emit_demands()
{
  std::printf(
    "# source: Cosmos/Source/Dynamics/AttitudeControl/Allocation.h\n");
  std::printf(
    "cluster\tcx\tcy\tcz\troll_demand\tpitch_demand\tyaw_demand\t"
    "roll_authority\tpitch_authority\tyaw_authority\t"
    "roll\tpitch\tyaw\tfx\tfy\tfz\n");
  for_each_demand([](
    const Cluster& cluster,
    const EngineCluster<double>& engines,
    const Vector3<double>& authority,
    const Vector3<double>& demand,
    const Allocation<double>& allocation)
  {
    Row {cluster.name}.vector(cluster.center_of_mass)
      .vector(demand)
      .vector(authority)
      .vector(allocation.torque)
      .vector(engines.wrench(cluster.thrusts, allocation.angles,
        cluster.center_of_mass).force);
  });
}

/// One line for each engine of each demand, in the order of the two other
/// tables.
void emit_deflections()
{
  std::printf(
    "# source: Cosmos/Source/Dynamics/AttitudeControl/Allocation.h\n");
  std::printf("cluster\tpitch\tyaw\n");
  for_each_demand([](
    const Cluster& cluster,
    const EngineCluster<double>& engines,
    const Vector3<double>&,
    const Vector3<double>&,
    const Allocation<double>& allocation)
  {
    for (int i {0}; i < engines.engine_count(); ++i)
    {
      Row {cluster.name}.numbers(
        {allocation.angles[i].pitch, allocation.angles[i].yaw});
    }
  });
}

/// Rows "pulsed": largest torque (3), shortest pulse, period, demand (3), mean
/// torque (3). Rows "relay": thresholds, firing before, input, firing after,
/// then zeros.
void emit_jets()
{
  std::printf(
    "# source: Cosmos/Source/Dynamics/AttitudeControl/ReactionControl.h\n");
  std::printf("kind\tx0\tx1\tx2\tx3\tx4\tx5\tx6\tx7\ty0\ty1\ty2\n");
  Uniform random {17};
  const Vector3<double> largest {{800.0, 5000.0, 4000.0}};
  const auto jets = PulsedJets<double>::make(largest, 0.02, 0.1);
  for (int k {0}; k < 30; ++k)
  {
    Vector3<double> demand {random.vector(1.0)};
    const double size {k % 2 == 0 ? 0.4 : 1.6};
    for (int axis {0}; axis < 3; ++axis)
    {
      demand[axis] = demand[axis] * size * largest[axis];
    }
    Row {"pulsed"}.vector(largest).numbers({0.02, 0.1}).vector(demand)
      .vector(jets.average_torque(demand));
  }
  const auto relay = SchmittTrigger<double>::make(0.5, 0.2);
  for (const JetFiring before : {
    JetFiring::Negative, JetFiring::Off, JetFiring::Positive})
  {
    for (const double input : {
      -0.7, -0.5, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5, 0.7})
    {
      const double after {static_cast<double>(relay.update(before, input))};
      Row {"relay"}.numbers({0.5, 0.2, static_cast<double>(before), input,
        0.0, 0.0, 0.0, 0.0, after, 0.0, 0.0});
    }
  }
}

/// The transfer function -theta_m/delta by its coefficients in ascending
/// powers, filled up with zeros. A vehicle without a slosh mass has the slosh
/// mass 0, one without a bending mode the generalized mass 0.
void emit_planar()
{
  std::printf(
    "# source: Cosmos/Source/Dynamics/AttitudeControl/PlanarVehicle.h\n");
  std::printf(
    "mass\tinertia\tthrust\tgimbal_arm\t"
    "slosh_mass\tslosh_station\tslosh_frequency\tslosh_damping\t"
    "generalized_mass\tbending_frequency\tbending_damping\t"
    "geometric_stiffness\tgimbal_displacement\tgimbal_slope\t"
    "slosh_displacement\tslosh_slope\tsensor_slope\t"
    "n0\tn1\tn2\tn3\tn4\tn5\tn6\td0\td1\td2\td3\td4\td5\td6\t"
    "proportional_gain\trate_gain\taft\tforward\tfrequency_under_thrust\t"
    "is_stable\n");
  Uniform random {18};
  for (int k {0}; k < 48; ++k)
  {
    const double mass {random.between(5.0e4, 4.0e6)};
    const double radius {random.between(8.0, 25.0)};
    const double inertia {mass * radius * radius};
    const double thrust {mass * random.between(5.0, 30.0)};
    const double arm {random.between(10.0, 35.0)};
    std::optional<SloshMass<double>> slosh;
    std::optional<BendingMode<double>> bending;
    if (k % 4 != 0)
    {
      slosh = SloshMass<double> {
        mass * random.between(0.01, 0.2), random.between(-15.0, 15.0),
        random.between(1.0, 5.0), random.between(0.0, 0.05)};
    }
    if (k % 4 != 1)
    {
      const double generalized {mass * random.between(0.2, 0.5)};
      const double frequency {random.between(6.0, 30.0)};
      // One of the vehicles buckles.
      const double softening {k == 3 ? 1.5 : random.between(0.0, 0.1)};
      bending = BendingMode<double> {
        generalized, frequency, random.between(0.0, 0.03),
        -softening * generalized * frequency * frequency,
        random.between(-1.5, 1.5), random.between(-0.1, 0.1),
        random.between(-0.5, 0.5), random.between(-0.05, 0.05),
        random.between(-0.1, 0.1)};
    }
    const PlanarVehicle<double> vehicle {
      mass, inertia, thrust, arm, slosh, bending};
    const TransferFunction<double> response {
      vehicle.sensed_attitude_response()};
    const AttitudeGains<double> gains {vehicle.attitude_gains(0.8, 0.7)};
    const TransferFunction<double> loop {TransferFunction<double> {
      Polynomial<double> {{gains.proportional, gains.rate}},
      Polynomial<double> {{1.0}}}.in_series_with(response)};
    const SloshStations<double> stations {
      vehicle.unstable_slosh_stations().value_or(
        SloshStations<double> {0.0, 0.0})};
    const SloshMass<double> s {
      slosh.value_or(SloshMass<double> {0.0, 0.0, 0.0, 0.0})};
    const BendingMode<double> b {bending.value_or(
      BendingMode<double> {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0})};
    Row row {};
    row.numbers({mass, inertia, thrust, arm,
      s.mass, s.station, s.natural_frequency, s.damping_ratio,
      b.generalized_mass, b.natural_frequency, b.damping_ratio,
      b.geometric_stiffness, b.gimbal_displacement, b.gimbal_slope,
      b.slosh_displacement, b.slosh_slope, b.sensor_slope});
    for (const Polynomial<double>* const polynomial : {
      &response.numerator, &response.denominator})
    {
      const std::vector<double>& c {polynomial->coefficients()};
      for (std::size_t i {0}; i < 7; ++i)
      {
        row.number(i < c.size() ? c[i] : 0.0);
      }
    }
    row.numbers({gains.proportional, gains.rate, stations.aft,
      stations.forward, vehicle.bending_frequency().value_or(0.0),
      loop.closed_loop_polynomial().is_hurwitz() ? 1.0 : 0.0});
  }
}

struct Table
{
  const char* name;
  void (*emit)();
};

const Table tables[] {
  {"thrust", emit_thrust},
  {"actuator", emit_actuator},
  {"feedback", emit_feedback},
  {"filter", emit_filter},
  {"response", emit_response},
  {"clusters", emit_clusters},
  {"demands", emit_demands},
  {"deflections", emit_deflections},
  {"jets", emit_jets},
  {"planar", emit_planar}};

} // namespace

int main(const int argc, const char* const* const argv)
{
  const std::string name {argc > 1 ? argv[1] : ""};
  for (const Table& table : tables)
  {
    if (name == "list")
    {
      std::printf("%s\n", table.name);
    }
    if (name == table.name)
    {
      table.emit();
      return 0;
    }
  }
  if (name == "list")
  {
    return 0;
  }
  std::fprintf(
    stderr, "usage: emit_attitude_control_golden list|<name of a table>\n");
  return 1;
}
