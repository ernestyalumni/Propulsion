//------------------------------------------------------------------------------
/// \file emit_ascent_guidance_golden.cpp
/// \brief Golden vectors of the laws of Cosmos/Source/Flight/Guidance/Ascent,
///   for the Rust twin cosmos_flight::guidance::ascent.
///
/// Build and run: Cosmos/Rust/tools/emit_vehicle_golden.sh ascent_guidance
///
/// Every row holds all its inputs, with 17 significant digits, so that no row
/// depends on another and errors cannot build up from row to row. SI units and
/// radians. The numbers are chosen for the comparison and describe no vehicle.
/// Never regenerate a table to make a failing comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Planet.h"
#include "Flight/Guidance/Ascent/AtmosphericAscent.h"
#include "Flight/Guidance/Ascent/EigenaxisSlew.h"
#include "Flight/Guidance/Ascent/LaunchAzimuth.h"
#include "Flight/Guidance/Ascent/OrbitInsertion.h"
#include "Flight/Guidance/Ascent/Steering.h"
#include "Flight/Guidance/Ascent/ThrottleLimits.h"
#include "Flight/Guidance/Ascent/ThrustProfile.h"
#include "Flight/Guidance/EngineCapability.h"
#include "Flight/Guidance/NavigationState.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <numbers>
#include <string>
#include <vector>

using namespace Algebra::FixedSize;
using namespace Flight::Guidance;
using namespace Flight::Guidance::Ascent;
using Atmosphere::Planet;
using Dynamics::AttitudeControl::AttitudeCommand;

namespace
{

constexpr double degree {std::numbers::pi / 180.0};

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

    /// Even in the logarithm.
    double magnitude(const double low, const double high)
    {
      return std::exp(between(std::log(low), std::log(high)));
    }

    /// Unit, any direction.
    Vector3<double> direction()
    {
      const double z {between(-1.0, 1.0)};
      const double angle {between(0.0, 2.0 * std::numbers::pi)};
      const double r {std::sqrt((1.0 - z) * (1.0 + z))};
      const Vector3<double> d {{r * std::cos(angle), r * std::sin(angle), z}};
      return scale(d, 1.0 / norm(d));
    }

    /// Of any length, with a scalar part of either sign.
    Quaternion<double> quaternion()
    {
      Quaternion<double> q {};
      for (int i {0}; i < 4; ++i)
      {
        q[i] = between(-1.0, 1.0);
      }
      return q;
    }

  private:

    std::uint64_t state_;
};

/// The cells of one line.
class Row
{
  public:

    Row() = default;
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

    Row& engines(const EngineCapability<double>& e)
    {
      return numbers({
        e.vacuum_thrust,
        e.exit_area,
        e.mass_flow,
        e.minimum_throttle,
        e.maximum_throttle});
    }

    Row& steering(const LinearTangent<double>& s)
    {
      return vector(s.vector).vector(s.slope).number(s.reference_time);
    }

    /// The angular acceleration of these commands is zero and left out.
    Row& attitude(const AttitudeCommand<double>& command)
    {
      return quaternion(command.quaternion).vector(command.angular_velocity);
    }

  private:

    bool is_empty_ {true};
};

/// 0 is the Earth and 1 is Mars, in the first column of a row.
Planet<double> planet_of(const int k)
{
  return k == 0 ? Planet<double>::earth() : Planet<double>::mars();
}

EngineCapability<double> random_engines(Uniform& random, const double mass)
{
  const double thrust {mass * random.between(8.0, 30.0)};
  const double least {random.between(0.2, 0.7)};
  return make_engine_capability(
    thrust,
    thrust * random.between(1.0e-6, 3.0e-6),
    thrust / random.between(2500.0, 4500.0),
    least,
    random.between(least, 1.1));
}

void emit_launch_azimuth()
{
  std::printf(
    "# source: Cosmos/Source/Flight/Guidance/Ascent/LaunchAzimuth.h\n");
  std::printf(
    "planet\trx\try\trz\torbital_speed\tinclination\tcount\t"
    "inertial_1\trelative_1\tspeed_1\tn1x\tn1y\tn1z\t"
    "inertial_2\trelative_2\tspeed_2\tn2x\tn2y\tn2z\n");
  Uniform random {21};
  for (int k {0}; k < 80; ++k)
  {
    const int which {k % 4 == 3 ? 1 : 0};
    const Planet<double> planet {planet_of(which)};
    const Vector3<double> position {scale(
      random.direction(),
      planet.equatorial_radius * random.between(0.99, 1.03))};
    const double speed {random.between(3000.0, 11000.0)};
    const double inclination {random.between(0.0, std::numbers::pi)};
    const LaunchAzimuths<double> azimuths {
      launch_azimuths(planet, position, speed, inclination)};
    Row row {};
    row.number(which).vector(position).numbers({
      speed, inclination, static_cast<double>(azimuths.count)});
    for (const LaunchAzimuth<double>& launch : azimuths.solutions)
    {
      row.numbers({
        launch.inertial_azimuth,
        launch.relative_azimuth,
        launch.relative_speed}).vector(launch.orbit_normal);
    }
  }
}

void emit_steering()
{
  std::printf("# source: Cosmos/Source/Flight/Guidance/Ascent/Steering.h\n");
  std::printf(
    "vx\tvy\tvz\tsx\tsy\tsz\treference_time\tnx\tny\tnz\ttime\t"
    "dx\tdy\tdz\trx\try\trz\tq0\tq1\tq2\tq3\twx\twy\twz\n");
  Uniform random {22};
  for (int k {0}; k < 60; ++k)
  {
    const LinearTangent<double> steering {
      random.direction(),
      scale(random.direction(), random.magnitude(1.0e-5, 0.1)),
      random.between(0.0, 600.0)};
    const Vector3<double> normal {random.direction()};
    const double time {steering.reference_time + random.between(-200.0, 200.0)};
    const DirectionAndRate<double> now {steering.direction_and_rate(time)};
    Row {}.steering(steering)
      .vector(normal)
      .number(time)
      .vector(now.direction)
      .vector(now.rate)
      .attitude(attitude_along(now.direction, now.rate, normal));
  }
}

void emit_throttle()
{
  std::printf(
    "# source: Cosmos/Source/Flight/Guidance/Ascent/ThrottleLimits.h\n");
  std::printf(
    "largest_dynamic_pressure\tdynamic_pressure_fade\tlargest_acceleration\t"
    "throttle_fade\tvacuum_thrust\texit_area\tmass_flow\tminimum_throttle\t"
    "maximum_throttle\tmass\tambient_pressure\tdynamic_pressure\t"
    "throttle\tholds\n");
  Uniform random {23};
  for (int k {0}; k < 80; ++k)
  {
    const double mass {random.magnitude(1.0e5, 5.0e6)};
    const EngineCapability<double> engines {random_engines(random, mass)};
    const double largest {random.between(1.5e4, 4.0e4)};
    const LoadLimits<double> limits {LoadLimits<double>::create(
      largest,
      largest * random.between(0.1, 1.0),
      engines.vacuum_thrust / mass * random.between(0.3, 1.3),
      random.between(0.01, 0.2))};
    const double ambient {random.between(0.0, 1.0e5)};
    const double dynamic {largest * random.between(0.0, 1.1)};
    const ThrottleCommand<double> command {
      limited_throttle(limits, engines, mass, ambient, dynamic)};
    Row {}.numbers({
      limits.largest_dynamic_pressure,
      limits.dynamic_pressure_fade,
      limits.largest_acceleration,
      limits.throttle_fade})
      .engines(engines)
      .numbers({
        mass, ambient, dynamic, command.throttle,
        command.acceleration_limit_holds ? 1.0 : 0.0});
  }
}

/// One call, from a memory in each of the four phases. The pitch table has four
/// knots.
void emit_atmospheric()
{
  std::printf(
    "# source: Cosmos/Source/Flight/Guidance/Ascent/AtmosphericAscent.h\n");
  std::printf(
    "planet\tazimuth\tpitch_over_speed\tlargest_turn_rate\tkind\tkick\t"
    "s0\ts1\ts2\ts3\ta0\ta1\ta2\ta3\t"
    "vacuum_thrust\texit_area\tmass_flow\tminimum_throttle\t"
    "maximum_throttle\t"
    "time\trx\try\trz\tvx\tvy\tvz\tmass\tambient_pressure\t"
    "dynamic_pressure\tphase\tdx\tdy\tdz\tlast_time\t"
    "next_phase\tux\tuy\tuz\tax\tay\taz\tq0\tq1\tq2\tq3\twx\twy\twz\t"
    "throttle\tholds\n");
  Uniform random {24};
  for (int k {0}; k < 160; ++k)
  {
    const int which {k % 5 == 4 ? 1 : 0};
    const Planet<double> planet {planet_of(which)};
    const Vector3<double> position {scale(
      random.direction(),
      planet.equatorial_radius * random.between(1.0, 1.01))};
    const Matrix3<double> local {Atmosphere::east_north_up(
      Atmosphere::geodetic_position(planet, position))};
    const double azimuth {random.between(0.0, 2.0 * std::numbers::pi)};
    const Vector3<double> downrange {add_scaled(
      scale(local[1], std::cos(azimuth)), std::sin(azimuth), local[0])};

    // Speeds from none to 2 km/s, within 60 degrees of the vertical and a
    // little beside the plane.
    const double speed {k % 16 == 0 ? 0.0 : random.magnitude(20.0, 2000.0)};
    const double from_vertical {random.between(-0.1, 1.0)};
    const Vector3<double> velocity {scale(
      add_scaled(
        add_scaled(
          scale(local[2], std::cos(from_vertical)),
          std::sin(from_vertical),
          downrange),
        0.02,
        random.direction()),
      speed)};

    const bool turns {k % 2 == 0};
    const double kick {random.between(0.02, 0.3)};
    const std::vector<double> speeds {
      random.between(0.0, 100.0),
      random.between(110.0, 300.0),
      random.between(310.0, 800.0),
      random.between(810.0, 1600.0)};
    const std::vector<double> angles {
      0.0, random.between(0.0, 0.3), random.between(0.3, 0.8),
      random.between(0.8, 1.3)};
    const PitchProgram<double> pitch {
      turns ? PitchProgram<double>::gravity_turn(kick) :
        PitchProgram<double>::from_table(
          PitchProgram<double>::PitchTable::from_knots(speeds, angles))};
    const double mass {random.magnitude(3.0e5, 5.0e6)};
    const EngineCapability<double> engines {random_engines(random, mass)};
    // The limits, the same in every row; the table throttle varies them.
    const AscentProgram<double> program {AscentProgram<double>::create(
      azimuth,
      random.between(30.0, 150.0),
      random.magnitude(0.002, 0.2),
      pitch,
      LoadLimits<double>::create(3.0e4, 8.0e3, 25.0, 0.05))};

    const AscentPhase phase {
      k % 8 < 2 ? AscentPhase::VerticalRise :
        (!turns ? AscentPhase::PitchTable :
          (k % 8 < 5 ? AscentPhase::PitchOver : AscentPhase::GravityTurn))};
    // The last command, up to 0.2 rad away from what is now asked for.
    const Vector3<double> near {add_scaled(
      speed > 0.0 ? scale(velocity, 1.0 / norm(velocity)) : local[2],
      random.magnitude(1.0e-3, 0.2),
      random.direction())};
    const double last_time {random.between(0.0, 100.0)};
    const AscentMemory<double> memory {
      phase, scale(near, 1.0 / norm(near)), last_time};

    NavigationState<double> navigation {};
    navigation.time =
      last_time + (k % 20 == 7 ? 0.0 : random.magnitude(0.01, 2.0));
    navigation.position = position;
    navigation.air_relative_velocity = velocity;
    navigation.mass = mass;
    navigation.ambient_pressure = random.between(0.0, 1.0e5);
    navigation.dynamic_pressure = random.between(0.0, 3.3e4);
    const AscentUpdate<double> update {
      atmospheric_ascent(program, engines, planet, navigation, memory)};
    Row {}.numbers({
      static_cast<double>(which), azimuth, program.pitch_over_speed,
      program.largest_turn_rate, turns ? 0.0 : 1.0, kick,
      speeds[0], speeds[1], speeds[2], speeds[3],
      angles[0], angles[1], angles[2], angles[3]})
      .engines(engines)
      .number(navigation.time)
      .vector(position)
      .vector(velocity)
      .numbers({
        mass, navigation.ambient_pressure, navigation.dynamic_pressure,
        static_cast<double>(static_cast<int>(phase))})
      .vector(memory.direction)
      .number(memory.time)
      .number(static_cast<int>(update.memory.phase))
      .vector(update.command.direction)
      .vector(update.command.direction_rate)
      .attitude(update.command.attitude)
      .numbers({
        update.command.throttle.throttle,
        update.command.throttle.acceleration_limit_holds ? 1.0 : 0.0});
  }
}

/// Burns that end in each of the three arcs, short ones too.
void emit_thrust_profile()
{
  std::printf(
    "# source: Cosmos/Source/Flight/Guidance/Ascent/ThrustProfile.h\n");
  std::printf(
    "vacuum_thrust\texit_area\tmass_flow\tminimum_throttle\t"
    "maximum_throttle\tmass\tlargest_acceleration\tduration\t"
    "start_2\tstart_3\tvelocity_change\tfirst_moment\tsecond_moment\t"
    "spread\tacceleration\tmass_after\tduration_for\tlongest_duration\n");
  Uniform random {25};
  for (int k {0}; k < 90; ++k)
  {
    const double mass {random.magnitude(1.0e5, 2.0e6)};
    const EngineCapability<double> engines {random_engines(random, mass)};
    const double limit {
      engines.vacuum_thrust / mass * random.between(0.3, 4.0)};
    const ThrustProfile<double> profile {
      ThrustProfile<double>::create(engines, mass, limit)};
    const double duration {
      profile.longest_duration() *
        (k % 3 == 0 ? random.magnitude(1.0e-6, 1.0) :
          random.between(0.05, 0.99))};
    const ThrustIntegrals<double> total {profile.integrals(duration)};
    Row {}.engines(engines).numbers({
      mass,
      limit,
      duration,
      profile.start[1],
      profile.start[2],
      total.velocity_change,
      total.first_moment,
      total.second_moment,
      total.spread(),
      profile.acceleration(duration),
      profile.mass_after(duration),
      profile.duration_for(total.velocity_change),
      profile.longest_duration()});
  }
}

/// Calls out of flights to orbit: the first one, later ones, and the last ones
/// with the direction frozen. Between the calls the state is moved along the
/// prediction, and then by a few metres, so that a correction has work to do.
void emit_insertion()
{
  std::printf(
    "# source: Cosmos/Source/Flight/Guidance/Ascent/OrbitInsertion.h\n");
  std::printf(
    "planet\tradius\tspeed\tflight_path_angle\tnx\tny\tnz\t"
    "largest_acceleration\tlargest_turn_rate\tfreeze_time\t"
    "first_iterations\titerations\t"
    "vacuum_thrust\texit_area\tmass_flow\tminimum_throttle\t"
    "maximum_throttle\t"
    "time\trx\try\trz\tvx\tvy\tvz\tmass\tambient_pressure\t"
    "phase\tlx\tly\tlz\tsx\tsy\tsz\treference_time\tcutoff_time\t"
    "next_phase\tnext_lx\tnext_ly\tnext_lz\tnext_sx\tnext_sy\tnext_sz\t"
    "next_reference_time\tnext_cutoff_time\t"
    "ux\tuy\tuz\tax\tay\taz\tq0\tq1\tq2\tq3\twx\twy\twz\t"
    "throttle\tengine_on\ttime_to_go\tcutoff_mass\tposition_miss\t"
    "velocity_miss\n");
  Uniform random {26};
  for (int flight {0}; flight < 12; ++flight)
  {
    const int which {flight % 6 == 5 ? 1 : 0};
    const Planet<double> planet {planet_of(which)};
    const double r {planet.equatorial_radius};
    // Slower and lighter on Mars.
    const double size {which == 0 ? 1.0 : 0.45};
    const Vector3<double> normal {random.direction()};
    const Vector3<double> up {closest_perpendicular(
      normal, random.direction())};
    const Vector3<double> downrange {cross(normal, up)};
    const double radius {r + random.between(1.8e5, 2.6e5)};
    const InsertionTarget<double> circle {InsertionTarget<double>::at_apsis(
      planet, radius, radius + random.between(0.0, 4.0e5), normal)};
    const InsertionTarget<double> target {
      flight % 3 == 2 ?
        InsertionTarget<double>::create(
          radius, circle.speed, random.between(-0.01, 0.02), normal) :
        circle};
    double mass {random.between(1.0e6, 1.5e6)};
    const EngineCapability<double> engines {make_engine_capability(
      mass * size * random.between(10.0, 14.0),
      12.0,
      mass * size * 12.0 / random.between(3400.0, 3700.0),
      0.4,
      1.0)};
    const InsertionSettings<double> settings {
      InsertionSettings<double>::create(
        flight % 2 == 0 ? 1.0e3 : size * random.between(25.0, 40.0),
        0.035,
        10.0,
        16,
        2)};
    const double speed {size * random.between(1600.0, 2300.0)};
    const double climb {random.between(20.0, 30.0) * degree};
    PointMassState<double> state {
      add_scaled(
        scale(up, r + random.between(6.0e4, 8.0e4)),
        random.between(-5.0e3, 5.0e3),
        normal),
      add_scaled(
        scale(up, speed * std::sin(climb)),
        speed * std::cos(climb),
        downrange)};
    double time {random.between(100.0, 200.0)};
    InsertionMemory<double> memory {InsertionMemory<double>::start()};
    for (int call {0}; call < 7; ++call)
    {
      NavigationState<double> navigation {};
      navigation.time = time;
      navigation.position = state.position;
      navigation.velocity = state.velocity;
      navigation.mass = mass;
      navigation.ambient_pressure = random.between(0.0, 20.0);
      const InsertionUpdate<double> update {orbit_insertion(
        target, settings, engines, planet, navigation, memory)};
      const InsertionMemory<double>& next {update.memory};
      Row {}.numbers({
        static_cast<double>(which), target.radius, target.speed,
        target.flight_path_angle})
        .vector(target.plane_normal)
        .numbers({
          settings.largest_acceleration, settings.largest_turn_rate,
          settings.freeze_time,
          static_cast<double>(settings.first_iterations),
          static_cast<double>(settings.iterations)})
        .engines(engines)
        .number(time)
        .vector(state.position)
        .vector(state.velocity)
        .numbers({
          mass, navigation.ambient_pressure,
          static_cast<double>(static_cast<int>(memory.phase))})
        .steering(memory.steering)
        .number(memory.cutoff_time)
        .number(static_cast<int>(next.phase))
        .steering(next.steering)
        .number(next.cutoff_time)
        .vector(update.command.direction)
        .vector(update.command.direction_rate)
        .attitude(update.command.attitude)
        .numbers({
          update.command.throttle,
          update.command.engine_on ? 1.0 : 0.0,
          update.command.time_to_go,
          update.command.cutoff_mass,
          update.command.position_miss,
          update.command.velocity_miss});

      memory = next;
      // 1 s, then most of what is left, into the frozen seconds, and beyond the
      // end.
      const double left {update.command.time_to_go};
      const double steps[7] {
        1.0, 0.4 * left, 0.6 * left, left - 7.0, 3.0, left, 0.0};
      const double step {steps[call]};
      const ThrustProfile<double> profile {ThrustProfile<double>::create(
        engines, mass, settings.largest_acceleration)};
      state = predicted_cutoff(
        planet, profile, memory.steering, time, state.position,
        state.velocity, step);
      state = PointMassState<double> {
        add_scaled(
          state.position, random.between(0.0, 10.0), random.direction()),
        add_scaled(
          state.velocity, random.between(0.0, 0.1), random.direction())};
      mass = profile.mass_after(step);
      time += step;
    }
  }
}

void emit_slew()
{
  std::printf(
    "# source: Cosmos/Source/Flight/Guidance/Ascent/EigenaxisSlew.h\n");
  std::printf(
    "start_time\tf0\tf1\tf2\tf3\tt0\tt1\tt2\tt3\tchooses\tbx\tby\tbz\t"
    "largest_rate\tlargest_acceleration\ttime\t"
    "axis_x\taxis_y\taxis_z\tangle\tramp_duration\tduration\t"
    "q0\tq1\tq2\tq3\twx\twy\twz\talpha_x\talpha_y\talpha_z\n");
  Uniform random {27};
  for (int k {0}; k < 90; ++k)
  {
    const Quaternion<double> from {random.quaternion()};
    const Quaternion<double> to {
      k % 5 == 0 ?
        hamilton_product(
          normalized_quaternion(from),
          quaternion_from_axis_angle(
            random.direction(), random.magnitude(1.0e-6, 0.1))) :
        random.quaternion()};
    const Vector3<double> body_axis {random.direction()};
    const bool chooses {k % 2 == 1};
    const double start_time {random.between(0.0, 500.0)};
    const double rate {random.magnitude(0.02, 0.5)};
    const double acceleration {random.magnitude(0.005, 0.2)};
    const EigenaxisSlew<double> slew {
      chooses ?
        EigenaxisSlew<double>::about(
          start_time, from, to, body_axis, rate, acceleration) :
        EigenaxisSlew<double>::create(
          start_time, from, to, rate, acceleration)};
    const double time {
      start_time + slew.duration * random.between(-0.05, 1.05)};
    const AttitudeCommand<double> command {slew.command(time)};
    Row {}.number(start_time)
      .quaternion(from)
      .quaternion(to)
      .number(chooses ? 1.0 : 0.0)
      .vector(body_axis)
      .numbers({rate, acceleration, time})
      .vector(slew.axis)
      .numbers({slew.angle, slew.ramp_duration, slew.duration})
      .attitude(command)
      .vector(command.angular_acceleration);
  }
}

struct Table
{
  const char* name;
  void (*emit)();
};

const Table tables[] {
  {"launch_azimuth", emit_launch_azimuth},
  {"steering", emit_steering},
  {"throttle", emit_throttle},
  {"atmospheric", emit_atmospheric},
  {"thrust_profile", emit_thrust_profile},
  {"insertion", emit_insertion},
  {"slew", emit_slew}};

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
    stderr, "usage: emit_ascent_guidance_golden list|<name of a table>\n");
  return 1;
}
