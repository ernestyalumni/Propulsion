//------------------------------------------------------------------------------
/// \file emit_descent_guidance_golden.cpp
/// \brief Golden vectors of the laws of Cosmos/Source/Flight/Guidance/Descent,
///   for the Rust twin cosmos_flight::guidance::descent.
///
/// Build and run: Cosmos/Rust/tools/emit_vehicle_golden.sh descent_guidance
///
/// Every row holds all its inputs, with 17 significant digits, so that no row
/// depends on another and errors cannot build up from row to row. SI units and
/// radians. The numbers are chosen for the comparison and describe no vehicle. A
/// compiler that evaluates arguments from right to left draws other ones.
/// Never regenerate a table to make a failing comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Earth.h"
#include "Atmosphere/Mars.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"
#include "Flight/Guidance/AttitudeReference.h"
#include "Flight/Guidance/Descent/BellyFlop.h"
#include "Flight/Guidance/Descent/CrossflowDrag.h"
#include "Flight/Guidance/Descent/DivertReach.h"
#include "Flight/Guidance/Descent/EntryCorridor.h"
#include "Flight/Guidance/Descent/EntryGuidance.h"
#include "Flight/Guidance/Descent/EntryPrediction.h"
#include "Flight/Guidance/Descent/LandingBurn.h"
#include "Flight/Guidance/Descent/LandingGuidance.h"
#include "Flight/Guidance/Descent/LandingSite.h"
#include "Flight/Guidance/Descent/LiftAndDrag.h"
#include "Flight/Guidance/EngineCapability.h"
#include "Flight/Guidance/NavigationState.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <numbers>
#include <string>

using namespace Algebra::FixedSize;
using namespace Flight::Guidance;
using namespace Flight::Guidance::Descent;
using Atmosphere::GeodeticPosition;
using Atmosphere::Planet;
using Atmosphere::PlanetaryAtmosphere;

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

    /// Even in the logarithm.
    double magnitude(const double low, const double high)
    {
      return std::exp(between(std::log(low), std::log(high)));
    }

    bool chance(const double probability)
    {
      return between(0.0, 1.0) < probability;
    }

    /// Unit, any direction.
    Vector3<double> direction()
    {
      const double z {between(-1.0, 1.0)};
      const double angle {between(0.0, 2.0 * std::numbers::pi)};
      const double r {std::sqrt((1.0 - z) * (1.0 + z))};
      return Vector3<double> {{r * std::cos(angle), r * std::sin(angle), z}};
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
        e.vacuum_thrust, e.exit_area, e.mass_flow, e.minimum_throttle,
        e.maximum_throttle});
    }

    Row& burn(const LandingBurn<double>& b)
    {
      return engines(b.first_engines).engines(b.second_engines).numbers({
        b.switch_speed, b.first_throttle, b.second_throttle, b.turn_time,
        b.turn_throttle, b.falling_drag.broadside_area,
        b.falling_drag.axial_area, b.burning_drag_area, b.touchdown_speed});
    }

    Row& site(const LandingSite<double>& s)
    {
      return vector(s.position).vector(s.up);
    }

    /// Without the angular velocity, which no law of descent reads.
    Row& navigation(const NavigationState<double>& n)
    {
      return number(n.time).vector(n.position).vector(n.velocity)
        .vector(n.air_relative_velocity).quaternion(n.quaternion).numbers({
          n.mass, n.altitude, n.ambient_pressure, n.dynamic_pressure, n.mach});
    }

    Row& relative(const RelativeState<double>& r)
    {
      return vector(r.position).vector(r.velocity).vector(r.up)
        .vector(r.gravity).number(r.height);
    }

    Row& landing(const LandingGuidance<double>& g)
    {
      return numbers({
        g.greatest_tilt, g.touchdown_tilt, g.tilt_rate, g.least_time_to_go,
        g.alignment_angle});
    }

    Row& memory(const LandingMemory<double>& m)
    {
      return numbers({
        m.turned ? 1.0 : 0.0, m.second_engines ? 1.0 : 0.0,
        m.toward_gate ? 1.0 : 0.0, m.tracking ? 1.0 : 0.0, m.deceleration})
        .vector(m.aim_offset).number(m.cut_off ? 1.0 : 0.0);
    }

  private:

    bool is_empty_ {true};
};

/// A planet with its air: 0 is the Earth, 1 is Mars.
struct World
{
  double number;
  Planet<double> planet;
  PlanetaryAtmosphere<double> atmosphere;
};

World world(const int number)
{
  if (number == 0)
  {
    return World {
      0.0, Planet<double>::earth(),
      Atmosphere::Earth::us_standard_atmosphere_1976<double>()};
  }
  return World {
    1.0, Planet<double>::mars().with_level_flattening(),
    Atmosphere::Mars::reference_atmosphere<double>()};
}

/// A vehicle above and beside a site.
struct Flight
{
  LandingSite<double> site;
  NavigationState<double> navigation;
};

/// At a height in m and a horizontal distance in m from a site anywhere, with a
/// descent speed and a sideways speed in m/s in still or moving air.
Flight flight(
  Uniform& random,
  const World& w,
  const double height,
  const double distance,
  const double descent_speed,
  const double sideways_speed)
{
  const GeodeticPosition<double> ground {
    random.between(-1.3, 1.3), random.between(-3.1, 3.1),
    random.between(-500.0, 2000.0)};
  const LandingSite<double> site {
    LandingSite<double>::create(w.planet, ground)};
  const double time {random.between(0.0, 5000.0)};
  const SiteMotion<double> motion {site_motion(w.planet, site, time)};
  const Matrix3<double> axes {Atmosphere::east_north_up(ground)};
  const double toward {random.between(0.0, 2.0 * std::numbers::pi)};
  const double moving {random.between(0.0, 2.0 * std::numbers::pi)};
  const auto turned = [&](const double angle)
  {
    return turned_about_spin_axis(
      add_scaled(
        scale(axes[0], std::sin(angle)), std::cos(angle), axes[1]),
      w.planet.rotation_rate * time);
  };
  const Vector3<double> position {add_scaled(
    add_scaled(motion.position, height, motion.up), distance,
    turned(toward))};
  const Vector3<double> over_ground {add_scaled(
    scale(motion.up, -descent_speed), sideways_speed, turned(moving))};
  const Vector3<double> air_velocity {add_scaled(
    over_ground, random.between(0.0, 20.0), turned(random.between(0.0, 6.0)))};
  const double altitude {
    Atmosphere::geodetic_position(w.planet, position).altitude};
  const Atmosphere::AtmosphereState<double> air {
    w.atmosphere.state_at_altitude(altitude)};
  const double speed {norm(air_velocity)};
  const Quaternion<double> attitude {
    attitude_from_nose(random.direction(), random.direction())};
  return Flight {
    site,
    NavigationState<double> {
      time,
      position,
      add(over_ground, Atmosphere::surface_frame_velocity(w.planet, position)),
      air_velocity,
      attitude,
      zero_vector<double>(),
      random.between(1.0e5, 3.0e5),
      altitude,
      air.pressure,
      0.5 * air.density * speed * speed,
      speed / air.speed_of_sound}};
}

EngineCapability<double> engines(Uniform& random, const double thrust)
{
  return make_engine_capability(
    thrust, random.between(0.0, 6.0), thrust / random.between(3000.0, 3600.0),
    random.between(0.1, 0.45), random.between(0.9, 1.05));
}

/// Engines that can stop some hundred tonnes; one burn in three keeps one set.
LandingBurn<double> burn(Uniform& random, const bool turns)
{
  const EngineCapability<double> first {
    engines(random, random.between(5.0e6, 2.0e7))};
  const bool changes {random.chance(0.67)};
  const EngineCapability<double> second {
    changes ? engines(random, random.between(1.5e6, 5.0e6)) : first};
  return LandingBurn<double>::create(
    first, second, changes ? random.between(10.0, 60.0) : 0.0,
    random.between(0.5, 0.9), random.between(0.5, 0.9),
    turns ? random.between(1.0, 5.0) : 0.0,
    turns && random.chance(0.5) ? random.between(0.45, 0.9) : 0.0,
    CrossflowDrag<double>::create(
      random.between(200.0, 700.0), random.between(30.0, 100.0)),
    random.between(0.0, 60.0), random.between(0.5, 3.0));
}

LandingGuidance<double> landing_law(Uniform& random)
{
  const double greatest {random.between(0.2, 1.3)};
  return LandingGuidance<double>::create(
    greatest, random.between(0.0, 0.05), random.between(0.02, 0.3),
    random.between(0.8, 2.0), random.between(0.1, 0.6));
}

/// planet, latitude, longitude, altitude, time, position, velocity ->
/// relative position, velocity, up, gravity, height.
void landing_site_table()
{
  Uniform random {1001};
  for (int i {0}; i < 60; ++i)
  {
    const World w {world(i % 2)};
    const GeodeticPosition<double> ground {
      random.between(-1.57, 1.57), random.between(-3.1, 3.1),
      random.between(-3000.0, 5000.0)};
    const LandingSite<double> site {
      LandingSite<double>::create(w.planet, ground)};
    NavigationState<double> navigation {};
    navigation.time = random.between(-2.0e4, 2.0e5);
    navigation.position = add_scaled(
      site_motion(w.planet, site, navigation.time).position,
      random.magnitude(0.1, 1.0e7), random.direction());
    navigation.velocity =
      scale(random.direction(), random.magnitude(0.1, 1.0e4));
    const RelativeState<double> relative {
      relative_state(w.planet, site, navigation)};
    Row().numbers({
      w.number, ground.latitude, ground.longitude, ground.altitude,
      navigation.time}).vector(navigation.position)
      .vector(navigation.velocity).relative(relative);
  }
}

/// The closed forms of section 4 and of section 6: heat transfer coefficient,
/// nose radius, density, speed, radius, gravity, lift, drag, end speed, scale
/// height, entry angle, limits (pressure, load, flux), mass, area, tilt, time.
void corridor_table()
{
  Uniform random {1002};
  for (int i {0}; i < 60; ++i)
  {
    const double transfer {i % 2 == 0 ?
      AIR_HEAT_TRANSFER_COEFFICIENT : CARBON_DIOXIDE_HEAT_TRANSFER_COEFFICIENT};
    const double nose_radius {random.magnitude(0.3, 10.0)};
    const double density {random.magnitude(1.0e-7, 1.0)};
    const double radius {random.between(3.3e6, 6.6e6)};
    const double gravity {random.between(3.0, 10.0)};
    const double speed {
      std::sqrt(gravity * radius) * random.between(0.2, 0.98)};
    const double last {speed * random.between(0.05, 0.95)};
    const double lift {random.magnitude(3.0e-4, 1.0e-2)};
    const double drag {random.magnitude(1.0e-3, 2.0e-2)};
    const double scale_height {random.between(6000.0, 12000.0)};
    const double angle {random.between(0.05, 1.5)};
    const EntryLimits<double> limits {EntryLimits<double>::create(
      random.magnitude(3.0e3, 1.0e5), random.magnitude(0.5, 10.0),
      random.magnitude(5.0e4, 5.0e6), nose_radius,
      heat_flux_coefficient(transfer))};
    const double mass {random.between(1.0e5, 3.0e5)};
    const double area {random.between(200.0, 700.0)};
    const double tilt {random.between(-0.4, 0.4)};
    const double time {random.magnitude(0.01, 100.0)};
    const double coefficient {heat_flux_coefficient(transfer)};
    const EquilibriumGlide<double> glide {radius, gravity, lift, drag};
    Row().numbers({
      transfer, nose_radius, density, speed, radius, gravity, lift, drag, last,
      scale_height, angle, limits.dynamic_pressure, limits.load_factor,
      limits.heat_flux, mass, area, tilt, time})
      .numbers({
        coefficient,
        stagnation_point_heat_flux(coefficient, nose_radius, density, speed),
        limits.greatest_density(speed, lift, drag),
        glide_lift_fraction(density, speed, radius, gravity, lift),
        equilibrium_glide_density(speed, radius, gravity, lift),
        glide.circular_speed(),
        glide.range(speed, last),
        glide.duration(speed, last),
        glide.heat_load(speed, last, coefficient, nose_radius),
        glide.flight_path_angle(speed, scale_height),
        ballistic_entry_speed(speed, angle, density, scale_height, drag),
        terminal_speed(mass, gravity, density, area),
        tilt_displacement(tilt, last / 100.0, gravity, time)});
  }
}

/// planet, burn, site, navigation, descent speed, margin -> stops, stop height,
/// displacement, duration, propellant, ignition. With `stops` zero the numbers
/// after it have no meaning.
void burn_table()
{
  Uniform random {1003};
  for (int i {0}; i < 80; ++i)
  {
    const World w {world(i % 2)};
    const LandingBurn<double> b {burn(random, i % 4 > 1)};
    const Flight f {flight(
      random, w, random.magnitude(50.0, 8000.0), random.magnitude(1.0, 3000.0),
      random.between(-20.0, 500.0), random.magnitude(0.1, 600.0))};
    const double margin {random.between(0.0, 100.0)};
    const BurnPrediction<double> found {predict_landing_burn(
      b, w.planet, w.atmosphere, f.site, f.navigation)};
    const RelativeState<double> relative {
      relative_state(w.planet, f.site, f.navigation)};
    const double descent_speed {-dot(relative.velocity, relative.up)};
    Row().number(w.number).burn(b).site(f.site).navigation(f.navigation)
      .numbers({
        descent_speed, margin, found.stops ? 1.0 : 0.0, found.stop_height})
      .vector(found.displacement).numbers({
        found.duration, found.propellant,
        landing_ignition(found, descent_speed, margin) ? 1.0 : 0.0});
  }
}

/// planet, burn, site, navigation, greatest tilt, response time, threshold,
/// heading -> miss, quaternion, angle of attack, acceleration, at greatest
/// tilt, heading.
void belly_flop_table()
{
  Uniform random {1004};
  for (int i {0}; i < 60; ++i)
  {
    const World w {world(i % 2)};
    const LandingBurn<double> b {burn(random, i % 3 != 0)};
    const Flight f {flight(
      random, w, random.magnitude(300.0, 10000.0),
      random.magnitude(1.0, 3000.0), random.between(30.0, 300.0),
      random.magnitude(0.1, 100.0))};
    const BellyFlopGuidance<double> guidance {BellyFlopGuidance<double>::create(
      random.between(0.05, 0.5), random.between(1.0, 8.0),
      random.between(0.0, 0.05))};
    const RelativeState<double> relative {
      relative_state(w.planet, f.site, f.navigation)};
    const BellyFlopMemory<double> memory {i % 2 == 0 ?
      BellyFlopMemory<double>::start(f.navigation, relative.up) :
      BellyFlopMemory<double> {closest_perpendicular(
        relative.up, random.direction())}};
    const Vector3<double> miss {straight_fall_miss(
      b, w.planet, w.atmosphere, f.site, f.navigation)};
    const BellyFlopUpdate<double> next {belly_flop_guidance(
      guidance, relative, f.navigation, miss, memory)};
    Row().number(w.number).burn(b).site(f.site).navigation(f.navigation)
      .numbers({
        guidance.greatest_tilt, guidance.response_time,
        guidance.heading_threshold}).vector(memory.heading)
      .vector(miss).quaternion(next.command.quaternion)
      .number(next.command.angle_of_attack).vector(next.command.acceleration)
      .number(next.command.at_greatest_tilt ? 1.0 : 0.0)
      .vector(next.memory.heading);
  }
}

/// planet, burn, site, navigation, law, memory -> natural displacement, the
/// command, the next memory.
void landing_table()
{
  Uniform random {1005};
  for (int i {0}; i < 240; ++i)
  {
    const World w {world(i % 2)};
    const LandingBurn<double> b {burn(random, false)};
    // Some near a stop with half of the thrust, some anywhere.
    const double height {random.magnitude(0.1, 6000.0)};
    const double descent_speed {i % 5 == 0 ?
      random.between(-10.0, 400.0) :
      std::sqrt(height) * random.between(2.0, 6.0)};
    const Flight f {flight(
      random, w, height, height * random.magnitude(1.0e-3, 3.0), descent_speed,
      descent_speed * random.between(0.0, 1.5))};
    NavigationState<double> navigation {f.navigation};
    const RelativeState<double> relative {
      relative_state(w.planet, f.site, navigation)};
    if (i % 3 != 0)
    {
      // Near the vertical, as in a landing.
      navigation.quaternion = attitude_from_nose(
        add_scaled(relative.up, 0.3, random.direction()), random.direction());
    }
    const LandingGuidance<double> law {landing_law(random)};
    LandingMemory<double> memory {LandingMemory<double>::start()};
    if (i % 4 != 0)
    {
      memory.turned = random.chance(0.8);
      memory.second_engines = b.has_switch() && random.chance(0.4);
      memory.toward_gate = random.chance(0.5);
      memory.tracking = random.chance(0.5);
      memory.deceleration = random.between(0.0, 15.0);
      memory.aim_offset = scale(
        Descent::Details::horizontal_part(random.direction(), relative.up),
        random.magnitude(0.01, 100.0));
      memory.cut_off = random.chance(0.05);
    }
    const LandingUpdate<double> next {
      landing_guidance(law, b, relative, navigation, memory)};
    const LandingCommand<double>& c {next.command};
    Row().number(w.number).burn(b).site(f.site).navigation(navigation)
      .landing(law).memory(memory)
      .vector(natural_displacement(b, relative, navigation))
      .quaternion(c.quaternion).vector(c.thrust_direction).numbers({
        c.throttle, c.second_engines ? 1.0 : 0.0, c.time_to_touchdown,
        c.demand}).vector(c.aim_offset).numbers({
        c.below_least_thrust ? 1.0 : 0.0, c.above_greatest_thrust ? 1.0 : 0.0,
        c.beyond_tilt ? 1.0 : 0.0}).memory(next.memory);
  }
}

/// planet, burn, site, navigation, law, direction, tilt -> authority of the
/// thrust along the nose, reach within the limits, greatest reach.
void reach_table()
{
  Uniform random {1006};
  for (int i {0}; i < 120; ++i)
  {
    const World w {world(i % 2)};
    const LandingBurn<double> b {burn(random, false)};
    const double height {random.magnitude(100.0, 6000.0)};
    const double descent_speed {std::sqrt(height) * random.between(1.0, 5.0)};
    const Flight f {flight(
      random, w, height, random.magnitude(0.1, 1000.0), descent_speed,
      descent_speed * random.magnitude(1.0e-3, 0.8))};
    const LandingGuidance<double> law {LandingGuidance<double>::create(
      random.between(0.3, 1.2), random.between(0.01, 0.05),
      random.between(0.05, 0.4), 1.0, 0.5)};
    const RelativeState<double> relative {
      relative_state(w.planet, f.site, f.navigation)};
    const Vector3<double> direction {
      closest_perpendicular(relative.up, random.direction())};
    const double tilt {random.between(0.1, 1.2)};
    const Vector3<double> thrust {add_scaled(
      scale(relative.up, random.between(5.0, 25.0)), 6.0,
      random.direction())};
    const DivertReach<double> reach {
      divert_reach(law, b, relative, f.navigation, direction)};
    Row().number(w.number).burn(b).site(f.site).navigation(f.navigation)
      .landing(law).vector(direction).number(tilt).vector(thrust).numbers({
        horizontal_authority(thrust, relative.up, direction, 28.0, tilt),
        reach.within_limits, reach.greatest});
  }
}

/// The number of knots of the tables of an entry vehicle and its guidance.
constexpr int KNOTS {4};

/// An entry vehicle: Mach numbers, lift, drag, nose radius, heat transfer.
struct Entry
{
  std::vector<double> mach;
  std::vector<double> lift;
  std::vector<double> drag;
  EntryVehicle<double, KNOTS> vehicle;
};

Entry entry_vehicle(Uniform& random, const World& w)
{
  const std::vector<double> mach {1.0, 3.0, 8.0, 30.0};
  std::vector<double> lift;
  std::vector<double> drag;
  for (int i {0}; i < KNOTS; ++i)
  {
    lift.push_back(random.between(8.0e-4, 2.5e-3));
    drag.push_back(random.between(2.5e-3, 6.0e-3));
  }
  return Entry {
    mach, lift, drag,
    EntryVehicle<double, KNOTS>::create(
      LiftAndDrag<double, KNOTS>::create(mach, lift, drag),
      random.between(1.0, 6.0),
      heat_flux_coefficient(w.number == 0.0 ? AIR_HEAT_TRANSFER_COEFFICIENT :
        CARBON_DIOXIDE_HEAT_TRANSFER_COEFFICIENT))};
}

EntryLimits<double> entry_limits(
  Uniform& random,
  const EntryVehicle<double, KNOTS>& vehicle)
{
  return EntryLimits<double>::create(
    random.magnitude(5.0e3, 3.0e4), random.between(1.5, 5.0),
    random.magnitude(1.0e5, 1.0e6), vehicle.nose_radius,
    vehicle.heat_flux_coefficient);
}

/// Somewhere between the edge of the air and the end of an entry.
struct EntryStart
{
  Vector3<double> position;
  Vector3<double> velocity;
};

EntryStart entry_start(Uniform& random, const World& w, const int number)
{
  const bool earth {w.number == 0.0};
  const GeodeticPosition<double> place {
    random.between(-1.2, 1.2), random.between(-3.1, 3.1),
    number % 3 == 0 ? random.between(4.0e4, 8.0e4) :
      random.between(1.0e5, 1.25e5)};
  const Vector3<double> position {
    Atmosphere::position_from_geodetic(w.planet, place)};
  const Matrix3<double> axes {Atmosphere::east_north_up(place)};
  const double circular {earth ? 7800.0 : 3500.0};
  // Now and then slower than any end speed.
  const double fraction {number % 15 == 14 ? random.between(0.0, 0.07) :
    number % 3 == 0 ? random.between(0.4, 0.9) :
    random.between(0.9, earth ? 1.1 : 1.8)};
  const double speed {circular * fraction};
  const double angle {number % 3 == 0 ? random.between(-0.05, 0.01) :
    random.between(-0.2, -0.02)};
  const double heading {random.between(0.0, 2.0 * std::numbers::pi)};
  const Vector3<double> level {add_scaled(
    scale(axes[0], std::sin(heading)), std::cos(heading), axes[1])};
  return EntryStart {
    position,
    add(
      Atmosphere::surface_frame_velocity(w.planet, position),
      scale(add_scaled(scale(level, std::cos(angle)), std::sin(angle), axes[2]),
        speed))};
}

Row& entry_cells(Row& row, const Entry& entry)
{
  for (const std::vector<double>* const values :
    {&entry.mach, &entry.lift, &entry.drag})
  {
    for (const double value : *values)
    {
      row.number(value);
    }
  }
  return row.numbers({
    entry.vehicle.nose_radius, entry.vehicle.heat_flux_coefficient});
}

/// planet, vehicle, limits, floor, limit time, greatest lift fraction, end
/// speed, bounds, position, velocity, lift fraction, bank cosine and sine ->
/// acceleration of (3.1), the prediction, the energy at its end.
void prediction_table()
{
  Uniform random {1007};
  for (int i {0}; i < 60; ++i)
  {
    const World w {world(i % 2)};
    const Entry entry {entry_vehicle(random, w)};
    const EntryBounds<double> bounds {EntryBounds<double>::create(
      random.between(600.0, 1200.0), random.between(3.0e3, 1.5e4), 1.3e5)};
    const EntryProtection<double> protection {
      entry_limits(random, entry.vehicle), bounds.floor_altitude,
      random.between(10.0, 40.0), random.between(0.6, 1.0)};
    const EntryStart start {entry_start(random, w, i)};
    const double fraction {
      protection.greatest_lift_fraction * random.between(-1.0, 1.0)};
    const double bank {random.between(-3.0, 3.0)};
    const EntryMotion<double> motion {entry_motion(
      w.planet, w.atmosphere, entry.vehicle, start.position, start.velocity,
      std::cos(bank), std::sin(bank))};
    const EntryPrediction<double> found {predict_entry(
      w.planet, w.atmosphere, entry.vehicle, bounds, protection,
      start.position, start.velocity, fraction)};
    Row row {};
    row.number(w.number);
    entry_cells(row, entry).numbers({
      protection.limits.dynamic_pressure, protection.limits.load_factor,
      protection.limits.heat_flux, protection.floor_altitude,
      protection.limit_time, protection.greatest_lift_fraction,
      bounds.end_speed, bounds.ceiling_altitude})
      .vector(start.position).vector(start.velocity)
      .numbers({fraction, std::cos(bank), std::sin(bank)})
      .vector(motion.acceleration).numbers({
        static_cast<double>(found.end), found.duration})
      .vector(found.position).vector(found.velocity).numbers({
        found.heat_load, found.peak_heat_flux, found.peak_dynamic_pressure,
        found.peak_load_factor,
        planet_relative_energy(w.planet, found.position, found.velocity)});
  }
}

/// planet, vehicle, guidance, site, navigation, memory -> command, memory.
void entry_table()
{
  Uniform random {1008};
  for (int i {0}; i < 60; ++i)
  {
    const World w {world(i % 2)};
    const Entry entry {entry_vehicle(random, w)};
    std::vector<double> speeds {700.0, 2000.0, 4000.0, 8000.0};
    std::vector<double> angles;
    std::vector<double> corridor;
    for (int k {0}; k < KNOTS; ++k)
    {
      angles.push_back(random.between(0.7, 1.4));
      corridor.push_back(
        k == 0 ? 1.0e3 : corridor.back() * random.between(1.5, 5.0));
    }
    using Table = Numerical::Interpolation::FixedTable<double, KNOTS>;
    const EntryBounds<double> bounds {EntryBounds<double>::create(
      random.between(600.0, 1200.0), random.between(3.0e3, 1.5e4), 1.3e5)};
    const EntryGuidance<double, KNOTS> guidance {
      EntryGuidance<double, KNOTS>::create(
        Table::from_knots(speeds, angles), Table::from_knots(speeds, corridor),
        random.between(0.1, 0.6), random.between(1.8, 3.0), bounds,
        entry_limits(random, entry.vehicle), random.between(10.0, 40.0),
        random.between(0.0, 4.0e4), random.between(1.0, 20.0))};
    const EntryStart start {entry_start(random, w, i)};
    // A site ahead, and somewhat to a side.
    const Vector3<double> across {closest_perpendicular(
      start.position, cross(start.velocity, start.position))};
    const Vector3<double> along {closest_perpendicular(
      start.position, start.velocity)};
    const double ahead {random.magnitude(0.05, 1.2)};
    const double radius {norm(start.position)};
    const Vector3<double> place {add(
      scale(start.position, std::cos(ahead)),
      add_scaled(
        scale(along, radius * std::sin(ahead)),
        radius * random.between(-0.03, 0.03), across))};
    GeodeticPosition<double> ground {
      Atmosphere::geodetic_position(w.planet, place)};
    ground.altitude = random.between(-500.0, 2000.0);
    const LandingSite<double> site {
      LandingSite<double>::create(w.planet, ground)};
    const double altitude {
      Atmosphere::geodetic_position(w.planet, start.position).altitude};
    const Atmosphere::AtmosphereState<double> air {
      w.atmosphere.state_at_altitude(altitude)};
    const Vector3<double> air_velocity {subtract(
      start.velocity,
      Atmosphere::surface_frame_velocity(w.planet, start.position))};
    const double speed {norm(air_velocity)};
    const double time {0.0};
    const NavigationState<double> navigation {
      time, start.position, start.velocity, air_velocity,
      identity_quaternion<double>(), zero_vector<double>(), 2.0e5, altitude,
      air.pressure, 0.5 * air.density * speed * speed,
      speed / air.speed_of_sound};
    EntryMemory<double> memory {
      EntryMemory<double>::start(random.between(-2.0, 2.0), time)};
    if (i % 4 == 1)
    {
      memory.range_slope = random.between(-0.1, 0.6);
      memory.next_update = random.chance(0.5) ? time + 1.0 : time - 1.0;
    }
    const EntryUpdate<double> next {entry_guidance(
      guidance, w.planet, w.atmosphere, entry.vehicle, site, navigation,
      memory)};
    Row row {};
    row.number(w.number);
    entry_cells(row, entry);
    for (std::vector<double>* const values : {&speeds, &angles, &corridor})
    {
      for (const double value : *values)
      {
        row.number(value);
      }
    }
    row.numbers({
      guidance.least_bank_angle, guidance.greatest_bank_angle,
      bounds.end_speed, bounds.floor_altitude, bounds.ceiling_altitude,
      guidance.limits.dynamic_pressure, guidance.limits.load_factor,
      guidance.limits.heat_flux, guidance.limit_time, guidance.final_range,
      guidance.update_period}).site(site).navigation(navigation).numbers({
      memory.lift_fraction, memory.range_slope, memory.bank_sign,
      memory.next_update}).quaternion(next.command.quaternion).numbers({
      next.command.angle_of_attack, next.command.bank_angle,
      next.command.cross_range, next.command.held_by_limits ? 1.0 : 0.0,
      next.command.ended ? 1.0 : 0.0, next.memory.lift_fraction,
      next.memory.range_slope, next.memory.bank_sign,
      next.memory.next_update});
  }
}

} // namespace

int main(const int count, const char* const* const arguments)
{
  const std::string name {count > 1 ? arguments[1] : ""};
  const struct {const char* name; void (*emit)();} tables[] {
    {"landing_site", landing_site_table},
    {"corridor", corridor_table},
    {"burn", burn_table},
    {"belly_flop", belly_flop_table},
    {"landing", landing_table},
    {"reach", reach_table},
    {"prediction", prediction_table},
    {"entry", entry_table}};
  for (const auto& table : tables)
  {
    if (name == "list")
    {
      std::printf("%s\n", table.name);
    }
    else if (name == table.name)
    {
      table.emit();
      return 0;
    }
  }
  return name == "list" ? 0 : 1;
}
