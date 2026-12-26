//------------------------------------------------------------------------------
/// \file Simulation_tests.cpp
/// \brief Tests of Flight/Simulation against closed forms and against sums over
///   particles that know nothing of its equations.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md. The golden
/// vectors compare this code with its Rust twin; here nothing is compared with
/// either.
//------------------------------------------------------------------------------
#include "Dynamics/FlexibleBody/Invariants.h"
#include "Flight/Simulation/Separation.h"
#include "UnitTests/Flight/SyntheticVehicle.h"
#include "Utilities/Batch.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <vector>

using namespace Algebra::FixedSize;
using namespace Flight::Simulation;
using namespace SyntheticVehicle;
using Flight::Guidance::NavigationState;

namespace
{

/// The same command for ever.
template <std::floating_point Field, int N>
struct Constantly
{
  FlightCommand<Field> command;

  COSMOS_HOST_DEVICE FlightCommand<Field> operator()(
    const NavigationState<Field>&,
    const VehicleState<Field, N>&,
    int& calls) const
  {
    ++calls;
    return command;
  }
};

struct Never
{
  template <typename Navigation, typename State>
  COSMOS_HOST_DEVICE bool operator()(
    const Navigation&,
    const State&,
    const int&) const
  {
    return false;
  }
};

template <std::floating_point Field = double>
FlightCommand<Field> hold(
  const Quaternion<Field>& attitude,
  const Field throttle)
{
  auto command = FlightCommand<Field>::coast(
    AttitudeCommand<Field>::hold(attitude));
  for (Field& of_engine : command.throttle)
  {
    of_engine = throttle;
  }
  return command;
}

/// Nothing steers.
template <std::floating_point Field = double>
PhaseSettings<Field> phase(
  const Field control_period,
  const int steps,
  const Field duration)
{
  const Field one {1};
  const Vector3<Field> ones {{one, one, one}};
  const auto feedback = QuaternionFeedback<Field>::make(
    ones, ones, scale(ones, Field {10}), scale(ones, Field {100}));
  return {
    control_period, steps, AttitudeController<Field>::without_filters(feedback),
    {}, FeedSelection::Main,
    // Half a period early, so that rounding of the time does not matter.
    duration - Field {0.5} * control_period};
}

/// No gravity to speak of.
template <std::floating_point Field = double>
FlightEnvironment<Field> deep_space()
{
  return FlightEnvironment<Field>::calm(
    Atmosphere::Planet<Field>::create(
      Field {1.0e-9}, Field {1.0e6}, Field {0}, Field {0}, Field {0},
      Field {9.8}),
    Atmosphere::Earth::us_standard_atmosphere_1976<Field>());
}

FlightEnvironment<double> calm_earth()
{
  return FlightEnvironment<double>::calm(
    Atmosphere::Planet<double>::earth(),
    Atmosphere::Earth::us_standard_atmosphere_1976<double>());
}

template <std::floating_point Field = double>
FlightDispersions<Field> vacuum()
{
  auto dispersions = FlightDispersions<Field>::none();
  dispersions.density = Field {0};
  return dispersions;
}

template <std::floating_point Field, int N, typename Recorder>
FlightSummary<Field> fly(
  const FlightVehicle<Field, N>& vehicle,
  const FlightEnvironment<Field>& environment,
  const PhaseSettings<Field>& settings,
  const FlightDispersions<Field>& dispersions,
  const FlightCommand<Field>& command,
  VehicleState<Field, N>& state,
  Recorder& recorder)
{
  int calls {0};
  auto summary = FlightSummary<Field>::make();
  const PhaseStatus status {fly_phase(
    vehicle, environment, settings, dispersions, state,
    Constantly<Field, N> {command}, Never {}, calls, recorder, summary,
    std::numeric_limits<int>::max())};
  EXPECT_EQ(status, PhaseStatus::TimeLimit);
  EXPECT_EQ(calls, static_cast<int>(state.control_periods));
  return summary;
}

/// The vehicle with one coordinate that this library needs even for a rigid
/// body: a millionth of the mass on a spring of 1 rad/s at the middle, which
/// moves in y.
template <std::floating_point Field>
void add_token_coordinate(
  FlightVehicleParts<Field, 1>& parts,
  const Field station,
  const Field mass)
{
  auto section = BeamSection<Field, 1>::undeformed(station);
  section.lateral_y[0] = Field {1};
  parts.structure.push_back(
    MassParticle<Field, 1>::make(mass, section.point(Field {0}, Field {0})));
  const Field stiffness[1][1] {{mass}};
  const Field damping[1][1] {{Field {0}}};
  parts.structural_model = StructuralModel<Field, 1>::make(stiffness, damping);
}

/// A uniform tube of `pieces` rings with their middles at even distances.
template <std::floating_point Field, int N>
std::vector<MassParticle<Field, N>> even_tube(
  const int pieces,
  const Field length,
  const Field mass,
  const Field gyration)
{
  std::vector<MassParticle<Field, N>> particles;
  const Field count {static_cast<Field>(pieces)};
  for (int k {0}; k < pieces; ++k)
  {
    const auto section = BeamSection<Field, N>::undeformed(
      length * (static_cast<Field>(k) + Field {0.5}) / count);
    for (const auto& particle :
      section.template ring_of_particles<4>(mass / count, gyration))
    {
      particles.push_back(particle);
    }
  }
  return particles;
}

/// Two tanks whose content weighs nothing to speak of, for engines that must
/// draw from something.
std::vector<TankParts<double>> weightless_tanks()
{
  return {
    tank(2.0, 1000.0, 1.0e-6, 2.0e-6, 2, std::nullopt),
    tank(20.0, 1000.0, 1.0e-6, 2.0e-6, 2, std::nullopt)};
}

/// An engine that gives `thrust` (N) in vacuum and uses next to nothing: its
/// characteristic velocity is 10^18 m/s.
FlightEngine<double> frugal_engine(const double thrust)
{
  auto parameters = engine_parameters();
  parameters.characteristic_velocity = 1.0e18;
  parameters.thrust_coefficient_efficiency = 1.0;
  parameters.design_chamber_pressure = 1.0e6;
  const double at_one {Propulsion::LiquidRocketEngine::engine_output(
    Propulsion::LiquidRocketEngine::make_flight_engine(parameters), 1.0e6, 0.0)
    .thrust};
  parameters.design_chamber_pressure = 1.0e6 * thrust / at_one;
  return Propulsion::LiquidRocketEngine::make_flight_engine(parameters);
}

/// Mass, centre and inertia about the centre of an axisymmetric rigid vehicle.
struct Slender
{
  double mass;
  double center;
  double axial;
  double transverse;

  template <int N>
  static Slender of(const std::vector<MassParticle<double, N>>& particles)
  {
    Slender body {};
    for (const auto& particle : particles)
    {
      body.mass += particle.mass;
      body.center += particle.mass * particle.position[0];
    }
    body.center /= body.mass;
    for (const auto& particle : particles)
    {
      const double x {particle.position[0] - body.center};
      const double y {particle.position[1]};
      const double z {particle.position[2]};
      body.axial += particle.mass * (y * y + z * z);
      body.transverse += particle.mass * (x * x + z * z);
    }
    return body;
  }
};

//------------------------------------------------------------------------------
// Parts
//------------------------------------------------------------------------------

/// The closed form (5.4) against a hundred thousand small steps of
/// delta' = (target - delta) / tau held between -r and r.
TEST(FlightSimulation, SurfaceActuatorSolvesItsEquation)
{
  const auto actuator = SurfaceActuator<double>::make(0.12, 0.5, -0.4, 1.2);
  struct Case
  {
    double start;
    double command;
    double duration;
  };
  for (const Case& given : {
    Case {0.0, 1.0, 1.0}, Case {1.1, -0.2, 3.0}, Case {0.3, 0.33, 0.2},
    Case {0.0, 5.0, 4.0}, Case {0.9, -3.0, 0.7}})
  {
    const double target {std::clamp(given.command, -0.4, 1.2)};
    double deflection {given.start};
    const int steps {100000};
    for (int k {0}; k < steps; ++k)
    {
      deflection += given.duration / steps *
        std::clamp((target - deflection) / 0.12, -0.5, 0.5);
    }
    const double exact {
      actuator.after(given.start, given.command, given.duration)};
    EXPECT_NEAR(exact, deflection, 1.0e-5);
    const double halfway {
      actuator.after(given.start, given.command, 0.5 * given.duration)};
    EXPECT_NEAR(
      actuator.after(halfway, given.command, 0.5 * given.duration), exact,
      1.0e-15);
  }
}

/// A force on a point of the wall is the same force on the axis with a couple.
/// The flexible-body library maps the first by the displacement of the point.
TEST(FlightSimulation, SectionLoadIsThatOfAForceOnTheWall)
{
  auto section = BeamSection<double, 3>::undeformed(7.0);
  const double shapes[6][3] {
    {0.1, -0.2, 0.05}, {0.9, 0.3, -0.4}, {-0.5, 0.8, 0.2},
    {0.03, -0.07, 0.02}, {0.05, 0.01, -0.06}, {0.04, -0.02, 0.09}};
  auto state = FlexibleState<double, 3>::rigid(
    {}, {}, identity_quaternion<double>(), {{0.2, -0.1, 0.3}});
  for (int i {0}; i < 3; ++i)
  {
    section.axial[i] = shapes[0][i];
    section.lateral_y[i] = shapes[1][i];
    section.lateral_z[i] = shapes[2][i];
    section.slope_y[i] = shapes[3][i];
    section.slope_z[i] = shapes[4][i];
    section.torsion[i] = shapes[5][i];
    state.generalized_displacement[i] = 0.3 * (i + 1);
    state.generalized_velocity[i] = 0.7 - 0.4 * i;
  }
  const Vector3<double> arm {{0.0, 1.7, -0.6}};
  const Vector3<double> force {{3.0e5, -2.0e4, 5.0e4}};
  const auto motion = SectionMotion<double>::of(section, state);
  // The arm has turned with the section.
  const auto load = section_load(
    section, motion.position, force, cross(motion.to_body(arm), force));
  const auto point = section.point(arm[1], arm[2]);
  const auto direct =
    GeneralizedForce<double, 3>::point_force(force, point, state);
  double power {dot(load.torque, state.angular_velocity)};
  for (int i {0}; i < 3; ++i)
  {
    EXPECT_NEAR(load.force[i], direct.force[i], 1.0e-9);
    EXPECT_NEAR(load.torque[i], direct.torque[i], 1.0e-8);
    power += load.generalized[i] * state.generalized_velocity[i];
  }
  // The generalized forces differ by f . (theta_i x (theta x arm)), the second
  // order that the linear shapes leave out. At rest they are the same.
  const auto at_rest = section_load(
    section, {{7.0, 0.0, 0.0}}, force, cross(arm, force));
  for (int i {0}; i < 3; ++i)
  {
    EXPECT_NEAR(
      at_rest.generalized[i], dot(point.mode_shapes[i], force), 1.0e-9);
  }
  // And the power is force times velocity plus couple times turning.
  const Vector3<double> couple {cross(motion.to_body(arm), force)};
  EXPECT_NEAR(
    power,
    dot(force, motion.velocity) +
      dot(couple, add(state.angular_velocity, motion.rotation_rate)),
    1.0e-6);
}

/// v = sin(k x): the integral of v'^2 is k^2 (x / 2 + sin(2 k x) / (4 k)).
TEST(FlightSimulation, SlopeProductsOfASineHaveAClosedForm)
{
  class Sine: public VehicleShapes<double, 1>
  {
    public:
      bool section(
        const double station,
        BeamSection<double, 1>& result) const override
      {
        result = BeamSection<double, 1>::undeformed(station);
        result.lateral_z[0] = std::sin(0.2 * station);
        result.slope_z[0] = 0.2 * std::cos(0.2 * station);
        return station < 50.0;
      }
  };
  for (const double x : {-7.0, 0.0, 3.0, 40.0})
  {
    double found[1][1];
    ASSERT_TRUE(Sine {}.slope_products(x, found));
    EXPECT_NEAR(
      found[0][0], 0.04 * (0.5 * x + std::sin(0.4 * x) / 0.8), 1.0e-14);
  }
  double unused[1][1];
  EXPECT_FALSE(Sine {}.slope_products(60.0, unused));
}

/// Mass, centre and lumps of the liquid against an integral over the ellipsoid
/// and the cylinder of the tank.
TEST(FlightSimulation, AKnotHoldsTheLiquidBelowItsSurface)
{
  const auto vehicle = complete_vehicle();
  const auto area = [](const double height)
  {
    // Semi-axes 1.0 m along and 2.5 m across.
    const double below {std::max(1.0 - height, 0.0)};
    return std::numbers::pi * 6.25 * (1.0 - below * below);
  };
  for (const int k : {1, 3, 5})
  {
    const TankKnot<double, FULL>& knot {vehicle->tanks[0].knots[k]};
    double mass {0.0};
    double moment {0.0};
    double level {0.0};
    const double step {1.0e-5};
    while (mass < knot.mass)
    {
      const double slice {1100.0 * area(level + 0.5 * step) * step};
      mass += slice;
      moment += slice * (2.0 + level + 0.5 * step);
      level += step;
    }
    EXPECT_NEAR(knot.integrals.mass / knot.mass, 1.0, 1.0e-14);
    EXPECT_NEAR(knot.integrals.first_moment[0] / moment, 1.0, 2.0e-5);
    double lumped {0.0};
    double lumped_moment {0.0};
    for (int j {0}; j < vehicle->load_station_count; ++j)
    {
      lumped += knot.load_station_mass[j];
      lumped_moment += knot.load_station_mass[j] * 2.0 * j;
    }
    EXPECT_NEAR(lumped / knot.mass, 1.0, 1.0e-12);
    EXPECT_NEAR(lumped_moment / moment, 1.0, 1.0e-3);
  }
}

//------------------------------------------------------------------------------
// Rigid flight
//------------------------------------------------------------------------------

template <std::floating_point Field>
void check_free_precession(const double tolerance)
{
  FlightVehicleParts<Field, 1> parts {};
  parts.structure = even_tube<Field, 1>(
    40, Field {10}, Field {1000}, Field {1.5});
  add_token_coordinate<Field>(parts, Field {5}, Field {1.0e-3});
  const RigidShapes<Field, 1> shapes {};
  const auto vehicle = make_flight_vehicle(parts, shapes);
  // I_x = 2 m k^2, I_t = m (k^2 + l^2/12 (1 - 1/n^2)) for n thin rings.
  const double axial {1000.0 * 2.0 * 2.25};
  const double transverse {
    1000.0 * (2.25 + 100.0 / 12.0 * (1.0 - 1.0 / 1600.0))};
  const Vector3<double> omega {{0.8, 0.25, -0.1}};
  const auto as_field = [](const Vector3<double>& v)
  {
    return Vector3<Field> {{
      static_cast<Field>(v[0]), static_cast<Field>(v[1]),
      static_cast<Field>(v[2])}};
  };
  Field propellant[TANK_CAPACITY] {};
  auto state = VehicleState<Field, 1>::make(
    Field {0},
    FlexibleState<Field, 1>::rigid(
      {}, {}, identity_quaternion<Field>(), as_field(omega)),
    propellant);
  // The centre of mass, at x = 5 m, rests. The planet is far away.
  state.motion.position = {{Field {0}, Field {3.0e6}, Field {0}}};
  state.motion.velocity = as_field(scale(cross(
    omega, Vector3<double> {{5.0, 0.0, 0.0}}), -1.0));
  NoRecorder recorder {};
  fly(
    *vehicle, deep_space<Field>(),
    phase<Field>(Field {0.25}, 10, Field {20}), vacuum<Field>(),
    hold<Field>(identity_quaternion<Field>(), Field {0}), state, recorder);

  // Exact: the body turns about its fixed angular momentum H at |H| / I_t and
  // about its own axis at p (1 - I_x / I_t).
  const Vector3<double> momentum {{
    axial * omega[0], transverse * omega[1], transverse * omega[2]}};
  const double size {norm(momentum)};
  const Quaternion<double> exact {hamilton_product(
    quaternion_from_axis_angle(
      scale(momentum, 1.0 / size), size / transverse * 20.0),
    quaternion_from_axis_angle(
      Vector3<double> {{1.0, 0.0, 0.0}},
      omega[0] * (1.0 - axial / transverse) * 20.0))};
  double overlap {0.0};
  for (int i {0}; i < 4; ++i)
  {
    overlap += exact[i] * static_cast<double>(state.motion.quaternion[i]);
  }
  EXPECT_NEAR(std::abs(overlap), 1.0, tolerance * tolerance + 1.0e-14);
  Quaternion<double> found {};
  for (int i {0}; i < 4; ++i)
  {
    found[i] = overlap < 0.0 ? -state.motion.quaternion[i] :
      state.motion.quaternion[i];
    EXPECT_NEAR(found[i], exact[i], tolerance);
  }
  // The centre of mass has not moved.
  const Vector3<double> center {add(
    Vector3<double> {{
      state.motion.position[0], state.motion.position[1] - 3.0e6,
      state.motion.position[2]}},
    matrix_vector_product(
      rotation_matrix(exact), Vector3<double> {{5.0, 0.0, 0.0}}))};
  EXPECT_NEAR(center[0], 5.0, sizeof(Field) == 4 ? 0.5 : 10.0 * tolerance);
}

/// Free precession of an axisymmetric body, in both precisions.
TEST(FlightSimulation, AFreeBodyPrecessesAboutItsAngularMomentum)
{
  check_free_precession<double>(2.0e-7);
  check_free_precession<float>(2.0e-3);
}

/// Without gravity and air the speed gained is c ln(m_0 / m_1) with c the
/// thrust over the flow, and the tanks lose what the engines burn, split by the
/// mixture ratio.
TEST(FlightSimulation, TheRocketEquationHoldsWithDispersedEngines)
{
  FlightVehicleParts<double, 1> parts {};
  parts.structure = even_tube<double, 1>(20, LENGTH, 2.0e4, 1.8);
  add_token_coordinate(parts, 20.0, 0.02);
  parts.tanks = {
    tank(2.0, 1100.0, 1.0e3, 9.0e4, 8, std::nullopt),
    tank(20.0, 420.0, 1.0e3, 3.0e4, 8, std::nullopt)};
  parts.engines = {installation({{0.0, 0.0, 0.0}})};
  parts.engines[0].actuator = std::nullopt;
  const auto vehicle = make_flight_vehicle(parts, RigidShapes<double, 1> {});
  double propellant[TANK_CAPACITY] {};
  vehicle->full_tanks(propellant);
  auto dispersions = vacuum();
  dispersions.thrust = 1.03;
  dispersions.specific_impulse = 0.98;
  dispersions.dry_mass = 1.1;
  auto state = VehicleState<double, 1>::make(
    0.0,
    FlexibleState<double, 1>::rigid(
      {{3.0e7, 0.0, 0.0}}, {}, identity_quaternion<double>(), {}),
    propellant);
  const auto& engine = vehicle->engines[0].engine;
  state.chamber_pressure[0] = engine.design_chamber_pressure;
  const auto nominal = Propulsion::LiquidRocketEngine::engine_output(
    engine, engine.design_chamber_pressure, 0.0);
  NoRecorder recorder {};
  const auto summary = fly(
    *vehicle, deep_space(), phase(0.1, 5, 60.0), dispersions,
    hold(identity_quaternion<double>(), 1.0), state, recorder);

  const double exhaust {nominal.thrust / nominal.mass_flow * 0.98};
  const double flow {nominal.mass_flow * 1.03 / 0.98};
  const double start {1.1 * (2.0e4 + 0.02) + 1.2e5};
  const double end {start - flow * 60.0};
  EXPECT_NEAR(summary.propellant_used / (flow * 60.0), 1.0, 1.0e-12);
  EXPECT_NEAR(
    (9.0e4 - state.propellant[0]) / (3.0e4 - state.propellant[1]), 3.0,
    1.0e-11);
  // The mass frozen in each step costs (flow h / m)^2 / 12 of the gain.
  const double gained {exhaust * std::log(start / end)};
  EXPECT_GT(gained, 400.0);
  EXPECT_NEAR(state.motion.velocity[0] / gained, 1.0, 1.0e-8);
  EXPECT_NEAR(norm(state.motion.velocity) / gained, 1.0, 1.0e-8);
}

//------------------------------------------------------------------------------
// Slosh and bending
//------------------------------------------------------------------------------

/// The pole of a slosh mass m on a rocket under thrust, from Newton's laws for
/// two bodies. The rest has the mass m_0 and the inertia I_0 about its centre,
/// the slosh mass hangs l ahead of that with the spring m a Lambda, and the
/// axial acceleration a presses it on the tank off the axis by z, which turns
/// the rest by m a z. So
///   z'' = -a [Lambda (1 + m / m_0) + (m l / I_0) (1 + l Lambda)] z.
/// Wie's (9.3a) is the same in other letters.
TEST(FlightSimulation, SloshSwingsWithThePeriodOfTwoBodies)
{
  FlightVehicleParts<double, 2> parts {};
  parts.structure = even_tube<double, 2>(80, LENGTH, 6.0e4, 1.8);
  for (const double base : {4.0, 24.0})
  {
    parts.tanks = weightless_tanks();
    parts.tanks[0] =
      tank(base, 1100.0, 1.0e3, 1.6e5, 9, SloshCoordinates {0, 1});
    parts.tanks[0].kinematic_viscosity = 0.0;
    for (auto& knot : parts.tanks[0].knots)
    {
      knot.baffle_damping_ratio = 0.0;
    }
    parts.engines = {installation({{0.0, 0.0, 0.0}})};
    parts.engines[0].engine = frugal_engine(3.0e6);
    parts.engines[0].actuator = std::nullopt;
    const auto vehicle = make_flight_vehicle(parts, RigidShapes<double, 2> {});

    // A knot, so that the slosh mass is one particle.
    const TankKnot<double, 2>& knot {vehicle->tanks[0].knots[5]};
    // The second tank above what cannot be used, or the engine stops.
    double propellant[TANK_CAPACITY] {knot.mass, 1.5e-6};
    auto rest_particles = parts.structure;
    rest_particles.push_back(knot.particles[0]);
    rest_particles.push_back(knot.particles[1]);
    const Slender rest {Slender::of(rest_particles)};
    const double m {knot.slosh_mass};
    const double l {knot.particles[2].position[0] - rest.center};
    const double lambda {knot.slosh_stiffness_per_acceleration / m};
    const double a {3.0e6 / (rest.mass + m)};
    const double pole {a * (lambda * (1.0 + m / rest.mass) +
      m * l / rest.transverse * (1.0 + l * lambda))};
    ASSERT_GT(pole, 0.0);

    auto state = VehicleState<double, 2>::make(
      0.0,
      FlexibleState<double, 2>::rigid(
        {{3.0e7, 0.0, 0.0}}, {}, identity_quaternion<double>(), {}),
      propellant);
    state.chamber_pressure[0] =
      vehicle->engines[0].engine.design_chamber_pressure;
    state.motion.generalized_displacement[0] = 1.0e-3;
    TimeHistory<double, 2> history {1};
    fly(
      *vehicle, deep_space(), phase(0.02, 2, 30.0), vacuum(),
      hold(identity_quaternion<double>(), 1.0), state, history);
    // Zeros by linear interpolation between samples.
    std::vector<double> zeros;
    for (std::size_t k {1}; k < history.samples().size(); ++k)
    {
      const double before {
        history.samples()[k - 1].state.motion.generalized_displacement[0]};
      const double after {
        history.samples()[k].state.motion.generalized_displacement[0]};
      if (before * after < 0.0)
      {
        zeros.push_back(
          0.02 * (static_cast<double>(k) - after / (after - before)));
      }
    }
    ASSERT_GT(zeros.size(), 6u);
    const double half_period {(zeros.back() - zeros.front()) /
      static_cast<double>(zeros.size() - 1)};
    EXPECT_NEAR(
      std::numbers::pi / half_period / std::sqrt(pole), 1.0, 1.0e-5);
  }
}

/// det(A) by elimination with row exchanges.
template <int N>
double determinant(double (&a)[N][N])
{
  double result {1.0};
  for (int k {0}; k < N; ++k)
  {
    int pivot {k};
    for (int i {k + 1}; i < N; ++i)
    {
      pivot = std::abs(a[i][k]) > std::abs(a[pivot][k]) ? i : pivot;
    }
    if (pivot != k)
    {
      std::swap(a[pivot], a[k]);
      result = -result;
    }
    result *= a[k][k];
    for (int i {k + 1}; i < N; ++i)
    {
      const double factor {a[i][k] / a[k][k]};
      for (int j {k}; j < N; ++j)
      {
        a[i][j] -= factor * a[k][j];
      }
    }
  }
  return result;
}

/// A free uniform beam that a thrust along its bent axis pushes. In units of
/// EI / l^2 the first two bending modes merge at 109.689192. That number comes
/// from a Chebyshev tau solution of the partial differential equation of
/// FreeFreeBeamModes.md with NumPy 2.5.5 and SciPy 1.18.1, not from shapes.
TEST(FlightSimulation, TwoBendingModesMergeUnderTheCriticalThrust)
{
  constexpr int shapes_per_plane {10};
  constexpr int M {2 * shapes_per_plane};
  constexpr double stiffness {4.0e8};
  constexpr double mass {2.0e4};
  const PolynomialBeam<M> shapes {LENGTH, 0, shapes_per_plane};
  const double unit {stiffness / (mass * LENGTH * LENGTH * LENGTH)};

  // The least value of det(A - lambda) between the first two bending
  // frequencies and far above them, for a thrust in units of EI / l^2.
  const auto least_determinant = [&](const double thrust)
  {
    FlightVehicleParts<double, M> parts {};
    parts.structure = tube<20>(shapes, LENGTH, mass, 1.0e-3);
    parts.structural_model = shapes.structural_model(stiffness, 0.0);
    parts.tanks = weightless_tanks();
    parts.engines = {installation({{0.0, 0.0, 0.0}})};
    parts.engines[0].engine =
      frugal_engine(thrust * stiffness / (LENGTH * LENGTH));
    parts.engines[0].actuator = std::nullopt;
    const auto vehicle = make_flight_vehicle(parts, shapes);
    double propellant[TANK_CAPACITY] {};
    vehicle->full_tanks(propellant);
    auto state = VehicleState<double, M>::make(
      0.0,
      FlexibleState<double, M>::rigid(
        {{3.0e7, 0.0, 0.0}}, {}, identity_quaternion<double>(), {}),
      propellant);
    state.chamber_pressure[0] =
      vehicle->engines[0].engine.design_chamber_pressure;
    const auto environment = deep_space();
    const auto dispersions = vacuum();
    MassProperties<double, M> properties;
    mass_properties(*vehicle, 1.0, propellant, properties);
    const StepConditions<double, M> conditions {
      vehicle.get(), &environment, &dispersions, &properties,
      InternalFlow<double>::zero(), {}, nullptr};
    EffectorNode<double> node;
    effectors_now(*vehicle, state, node);
    double matrix[shapes_per_plane][shapes_per_plane];
    for (int j {0}; j < shapes_per_plane; ++j)
    {
      double rates[2][M];
      for (const int side : {0, 1})
      {
        auto bent = state.motion;
        bent.generalized_displacement[2 * j] = side == 0 ? -1.0e-5 : 1.0e-5;
        VehicleLoads<double, M> loads;
        NoLoadItems items {};
        vehicle_loads(conditions, node, bent, nullptr, items, loads);
        FlexibleAcceleration<double, M> acceleration;
        EXPECT_TRUE(Dynamics::FlexibleBody::accelerations(
          properties.integrals, bent, loads.total, acceleration));
        for (int i {0}; i < M; ++i)
        {
          rates[side][i] = acceleration.generalized[i];
        }
      }
      for (int i {0}; i < shapes_per_plane; ++i)
      {
        matrix[i][j] =
          -(rates[1][2 * i] - rates[0][2 * i]) / (2.0e-5 * unit);
      }
    }
    double least {1.0e300};
    for (double square {300.0}; square < 800.0; square += 0.02)
    {
      double shifted[shapes_per_plane][shapes_per_plane];
      for (int i {0}; i < shapes_per_plane; ++i)
      {
        for (int j {0}; j < shapes_per_plane; ++j)
        {
          shifted[i][j] = matrix[i][j] - (i == j ? square : 0.0);
        }
      }
      least = std::min(least, determinant(shifted));
    }
    return least;
  };
  double below {100.0};
  double above {120.0};
  ASSERT_LT(least_determinant(below), 0.0);
  ASSERT_GT(least_determinant(above), 0.0);
  while (above - below > 1.0e-4)
  {
    const double middle {0.5 * (below + above)};
    (least_determinant(middle) < 0.0 ? below : above) = middle;
  }
  // The shapes are polynomials of degree 2 to 11. With eight of them the merge
  // is at 109.7270, with nine at 109.6903, with twelve at 109.68919.
  EXPECT_NEAR(below, 109.689192, 3.0e-4);
}

/// The one shape is a turn eps of the whole vehicle about z at O. Then nothing
/// bends, and an engine at x_e that pushes along the turned axis with F
/// accelerates every particle by F (1, eps) / m. Lagrange's equation of the
/// shape, sum m_p x_p a_y = Q, asks for Q = F x_c eps. The force itself works
/// F eps x_e; that this is taken back, and F x_c eps comes from the inertia,
/// are the two terms with the shortening of the axis.
TEST(FlightSimulation, ATurnOfTheWholeVehicleIsNoDeformation)
{
  class Turn: public VehicleShapes<double, 1>
  {
    public:
      bool section(
        const double station,
        BeamSection<double, 1>& result) const override
      {
        result = BeamSection<double, 1>::undeformed(station);
        result.lateral_y[0] = station;
        result.slope_y[0] = 1.0;
        return true;
      }
  };
  const Turn shapes {};
  FlightVehicleParts<double, 1> parts {};
  parts.structure = tube<12>(shapes, LENGTH, 5.0e4, 1.8);
  parts.tanks = weightless_tanks();
  parts.engines = {installation({{3.0, 0.0, 0.0}})};
  parts.engines[0].engine = frugal_engine(2.0e6);
  parts.engines[0].actuator = std::nullopt;
  // Its mass matrix has no inverse: the turn can be had in two ways.
  EXPECT_THROW(make_flight_vehicle(parts, shapes), std::invalid_argument);
  const auto vehicle = arrange_flight_vehicle(parts, shapes);
  double propellant[TANK_CAPACITY] {};
  vehicle->full_tanks(propellant);
  auto state = VehicleState<double, 1>::make(
    0.0,
    FlexibleState<double, 1>::rigid(
      {{3.0e7, 0.0, 0.0}}, {}, identity_quaternion<double>(), {}),
    propellant);
  const double turn {1.0e-3};
  state.motion.generalized_displacement[0] = turn;
  state.chamber_pressure[0] =
    vehicle->engines[0].engine.design_chamber_pressure;
  const auto environment = deep_space();
  const auto dispersions = vacuum();
  MassProperties<double, 1> properties;
  mass_properties(*vehicle, 1.0, propellant, properties);
  const StepConditions<double, 1> conditions {
    vehicle.get(), &environment, &dispersions, &properties,
    InternalFlow<double>::zero(), {}, nullptr};
  EffectorNode<double> node;
  effectors_now(*vehicle, state, node);
  VehicleLoads<double, 1> loads;
  NoLoadItems items {};
  vehicle_loads(conditions, node, state.motion, nullptr, items, loads);
  EXPECT_NEAR(
    loads.total.generalized[0] / (2.0e6 * 0.5 * LENGTH * turn), 1.0, 1.0e-6);
}

/// The bending moment at a station, straight from the definition: d'Alembert's
/// forces of every particle ahead and the loads ahead, about the station.
TEST(FlightSimulation, BendingMomentIsThatOfTheParticlesAhead)
{
  FlightVehicleParts<double, 2> parts {};
  parts.structure = even_tube<double, 2>(1600, LENGTH, 4.0e4, 1.8);
  parts.tanks = weightless_tanks();
  parts.tanks[0] = tank(3.0, 1100.0, 1.0e3, 1.6e5, 9, SloshCoordinates {0, 1});
  parts.engines = {installation({{0.0, 0.7, -0.4}})};
  parts.engines[0].engine = frugal_engine(3.0e6);
  parts.engines[0].actuator = std::nullopt;
  parts.engines[0].fixed_angles = {0.05, -0.03};
  parts.reaction_jets = ReactionJets<double> {
    33.0,
    Dynamics::AttitudeControl::PulsedJets<double>::make(
      {{1.0e6, 1.0e6, 1.0e6}}, 0.02, 0.1)};
  // Behind the last mass, then every 4/3 m.
  parts.load_stations = {-1.0};
  for (int k {0}; k <= 30; ++k)
  {
    parts.load_stations.push_back(LENGTH * k / 30.0);
  }
  const auto vehicle = make_flight_vehicle(parts, RigidShapes<double, 2> {});
  double propellant[TANK_CAPACITY] {1.13e5, 1.5e-6};
  auto motion = FlexibleState<double, 2>::rigid(
    {{3.0e7, 0.0, 0.0}}, {{50.0, 3.0, -4.0}}, identity_quaternion<double>(),
    {{0.5, -0.2, 0.3}});
  motion.generalized_displacement[0] = 0.3;
  motion.generalized_displacement[1] = -0.2;
  motion.generalized_velocity[0] = 0.4;
  motion.generalized_velocity[1] = 0.5;
  auto state = VehicleState<double, 2>::make(0.0, motion, propellant);
  state.chamber_pressure[0] =
    vehicle->engines[0].engine.design_chamber_pressure;

  const auto environment = deep_space();
  const auto dispersions = vacuum();
  const Vector3<double> jets {{1.0e4, 3.0e5, -2.0e5}};
  MassProperties<double, 2> properties;
  mass_properties(*vehicle, 1.0, propellant, properties);
  const StepConditions<double, 2> conditions {
    vehicle.get(), &environment, &dispersions, &properties,
    InternalFlow<double>::zero(), jets, nullptr};
  EffectorNode<double> node;
  effectors_now(*vehicle, state, node);
  auto items = LoadsBetweenStations<double>::make(
    vehicle->load_stations, vehicle->load_station_count);
  VehicleLoads<double, 2> loads;
  vehicle_loads(conditions, node, motion, nullptr, items, loads);
  FlexibleAcceleration<double, 2> acceleration;
  ASSERT_TRUE(Dynamics::FlexibleBody::accelerations(
    properties.integrals, motion, loads.total, acceleration));
  double moments[LOAD_STATION_CAPACITY];
  bending_moments(
    *vehicle, 1.0, propellant, motion, acceleration, loads.gravity, items,
    moments);

  auto particles = parts.structure;
  vehicle->tanks[0].append_particles(propellant[0], particles);
  const double greatest {
    *std::max_element(moments, moments + LOAD_STATION_CAPACITY)};
  EXPECT_GT(greatest, 5.0e5);
  int compared {0};
  for (int j {0}; j < vehicle->load_station_count; ++j)
  {
    const double at {vehicle->load_stations[j].section.station};
    // Inside the liquid the particles are not where the liquid is.
    if (at > 1.5 && at < 12.0)
    {
      continue;
    }
    const Vector3<double> about {{at, 0.0, 0.0}};
    Vector3<double> sum {at < 33.0 ? jets : zero_vector<double>()};
    if (at < 0.0)
    {
      // The direction of the thrust is that of the gimbal library.
      sum = add(sum, cross(
        subtract(Vector3<double> {{0.0, 0.7, -0.4}}, about), loads.thrust));
    }
    for (const auto& particle : particles)
    {
      if (!(particle.position[0] > at))
      {
        continue;
      }
      Vector3<double> r {particle.position};
      Vector3<double> rate {zero_vector<double>()};
      Vector3<double> second {zero_vector<double>()};
      for (int i {0}; i < 2; ++i)
      {
        const auto& shape = particle.mode_shapes[i];
        r = add_scaled(r, motion.generalized_displacement[i], shape);
        rate = add_scaled(rate, motion.generalized_velocity[i], shape);
        second = add_scaled(second, acceleration.generalized[i], shape);
      }
      const Vector3<double>& w {motion.angular_velocity};
      const Vector3<double> of_particle {add(
        add(acceleration.linear, cross(acceleration.angular, r)),
        add(cross(w, cross(w, r)), add(scale(cross(w, rate), 2.0), second)))};
      sum = add(sum, cross(
        subtract(r, about), scale(of_particle, -particle.mass)));
    }
    const double direct {std::hypot(sum[1], sum[2])};
    // The lumps leave the couple of half an interval at the station itself.
    EXPECT_NEAR(moments[j], direct, 0.012 * greatest) << at;
    ++compared;
    if (at < 0.0)
    {
      // All of the vehicle: nothing is left on either side.
      EXPECT_LT(direct, 1.0e-6 * greatest);
      EXPECT_LT(moments[j], 1.0e-6 * greatest);
    }
  }
  EXPECT_GT(compared, 20);
}

//------------------------------------------------------------------------------
// Air
//------------------------------------------------------------------------------

/// A point that rests on the turning Earth feels the wind and nothing else.
TEST(FlightSimulation, AirAtRestTurnsWithTheEarth)
{
  auto environment = calm_earth();
  const std::vector<double> altitudes {0.0, 2.0e4};
  environment.has_wind = true;
  environment.wind = Atmosphere::WindProfile<double>::create(
    altitudes, std::vector<double> {20.0, 40.0},
    std::vector<double> {0.5, 0.5});
  const Vector3<double> position {Atmosphere::position_from_geodetic(
    environment.planet, {0.5, -1.4, 5.0e3})};
  const Vector3<double> at_rest {
    Atmosphere::surface_frame_velocity(environment.planet, position)};
  auto dispersions = FlightDispersions<double>::none();
  dispersions.density = 1.2;
  dispersions.wind = 1.5;
  const auto condition =
    environment.condition_at(dispersions, nullptr, position, at_rest);
  EXPECT_NEAR(condition.altitude, 5.0e3, 1.0e-6);
  EXPECT_NEAR(condition.airspeed, 1.5 * 25.0, 1.0e-6);
  // The wind blows from 0.5 rad east of north.
  const Vector3<double> local {matrix_vector_product(
    Atmosphere::east_north_up(Atmosphere::GeodeticPosition<double> {
      0.5, -1.4, 5.0e3}),
    condition.air_relative_velocity)};
  EXPECT_NEAR(local[0], 37.5 * std::sin(0.5), 1.0e-6);
  EXPECT_NEAR(local[1], 37.5 * std::cos(0.5), 1.0e-6);
  EXPECT_NEAR(local[2], 0.0, 1.0e-6);
  const auto air = environment.atmosphere.state_at_altitude(5.0e3);
  EXPECT_NEAR(
    condition.dynamic_pressure / (0.5 * 1.2 * air.density * 37.5 * 37.5), 1.0,
    1.0e-7);
  EXPECT_NEAR(condition.atmosphere.pressure / air.pressure, 1.2, 1.0e-9);
  EXPECT_NEAR(
    condition.atmosphere.mean_free_path * 1.2 / air.mean_free_path, 1.0,
    1.0e-9);
  EXPECT_NEAR(condition.atmosphere.temperature / air.temperature, 1.0, 1.0e-9);

  environment.has_gust = true;
  environment.gust = {
    Atmosphere::OneMinusCosineGust<double>::create(8.0, 4.0e3, 1.0e3, 0.0),
    0.5};
  EXPECT_NEAR(
    environment.condition_at(dispersions, nullptr, position, at_rest).airspeed,
    1.5 * 33.0, 1.0e-6);
}

/// The couples (6.8): under an axial load P a uniform tube bends as if its
/// stiffness matrix were smaller by P S, with S the integrals of the products
/// of the slopes behind the load.
TEST(FlightSimulation, AxialLoadSoftensABentTube)
{
  auto parts = complete_parts();
  parts.aerodynamics->surfaces.clear();
  // A blunt cylinder: all of its axial force enters at the front face.
  const std::vector<double> stations {0.0, 10.0, 20.0, 30.0, LENGTH};
  parts.aerodynamics->strips = Aerodynamics::strips_along_profile<double>(
    stations, std::vector<double>(5, 2.5));
  parts.aerodynamics->end_faces = {{
    Aerodynamics::EndFace<double>::create(
      LENGTH, 2.5, Aerodynamics::Facing::Forward),
    std::nullopt}};
  const auto vehicle = make_flight_vehicle(parts, beam());
  const auto air = Atmosphere::Earth::us_standard_atmosphere_1976<double>()
    .state_at_altitude(1.0e3);
  const auto environment =
    AerodynamicEnvironment<double>::with_insulated_wall(air, 250.0);
  const double deflection[SURFACE_CAPACITY] {};
  const EngineExhaust<double> exhaust[ENGINE_SECTION_CAPACITY] {};
  /// Gathers the axial force by station.
  struct Axial
  {
    std::vector<std::pair<double, double>> loads {};
    void add(
      const double station,
      const Vector3<double>& force,
      const Vector3<double>&)
    {
      loads.push_back({station, force[0]});
    }
  };
  // Displacements so small that forces across stay linear in them.
  const auto loads_at = [&](const double eta, Axial& items)
  {
    auto state = FlexibleState<double, FULL>::rigid(
      {}, {}, identity_quaternion<double>(), {});
    state.generalized_displacement[5] = eta;
    return aerodynamic_loads(
      vehicle->aerodynamics, state, Vector3<double> {{250.0, 0.0, 0.0}},
      environment, deflection, exhaust, AerodynamicFactors<double>::nominal(),
      items);
  };
  Axial items {};
  const double eta {1.0e-4};
  const auto bent = loads_at(eta, items);
  // Take the work of the forces on the strips away; the couples (6.8) are left.
  double couples {bent.generalized[5]};
  {
    auto state = FlexibleState<double, FULL>::rigid(
      {}, {}, identity_quaternion<double>(), {});
    state.generalized_displacement[5] = eta;
    const auto& aerodynamics = vehicle->aerodynamics;
    const auto subtract_part = [&](
      const BeamSection<double, FULL>& section,
      const auto& load_of)
    {
      const auto motion = SectionMotion<double>::of(section, state);
      const Vector3<double> local {
        motion.to_section(Vector3<double> {{250.0, 0.0, 0.0}})};
      const AerodynamicLoad<double> load {load_of(local)};
      couples -= section_load(
        section, motion.position, motion.to_body(load.force),
        motion.to_body(load.moment)).generalized[5];
    };
    for (int k {0}; k < aerodynamics.strip_count; ++k)
    {
      const auto& strip = aerodynamics.strips[k];
      subtract_part(strip.section, [&](const Vector3<double>& local)
      {
        return aerodynamics.body.strip_load(
          strip.strip,
          Aerodynamics::LocalFlow<double> {
            local, {{0.0, 0.0, -250.0 * strip.curvature_z[5] * eta}}},
          environment);
      });
    }
    subtract_part(
      aerodynamics.end_faces[0].section, [&](const Vector3<double>& local)
      {
        return aerodynamics.body.end_face_load(
          aerodynamics.end_faces[0].face, local,
          EngineExhaust<double>::none(), environment);
      });
  }
  // The work of an axial force f at x on the shortening of the axis behind it:
  // f times -S(x) eta, by the quadrature of the shapes.
  double expected {0.0};
  for (const auto& [station, force] : items.loads)
  {
    double products[FULL][FULL];
    ASSERT_TRUE(beam().slope_products(station, products));
    expected -= force * products[5][5] * eta;
  }
  ASSERT_GT(expected, 0.0);
  // The slope is taken at the middle of each of the four strips. This shape is
  // a parabola about the middle of the beam, its slope is linear, and the
  // midpoint rule then finds 1 - 1/4^2 of the integral.
  EXPECT_NEAR(couples / expected, 1.0 - 1.0 / 16.0, 1.0e-6);
}

//------------------------------------------------------------------------------
// Control
//------------------------------------------------------------------------------

/// The angular acceleration that the gimbals make when they stand as commanded
/// is the one that the attitude loop asked for.
TEST(FlightSimulation, GimbalsMakeTheAngularAccelerationAskedFor)
{
  FlightVehicleParts<double, 1> parts {};
  parts.structure = even_tube<double, 1>(80, LENGTH, 9.0e4, 1.8);
  add_token_coordinate(parts, 20.0, 1.0e-3);
  parts.tanks = weightless_tanks();
  parts.engines = {
    installation({{0.0, 1.2, 0.0}}), installation({{0.0, -0.6, 1.0}}),
    installation({{0.0, -0.6, -1.0}})};
  for (auto& engine : parts.engines)
  {
    engine.engine = frugal_engine(8.0e5);
  }
  const auto vehicle = make_flight_vehicle(parts, RigidShapes<double, 1> {});
  double propellant[TANK_CAPACITY] {};
  vehicle->full_tanks(propellant);
  const Vector3<double> omega {{0.03, -0.02, 0.01}};
  auto state = VehicleState<double, 1>::make(
    0.0,
    FlexibleState<double, 1>::rigid(
      {{3.0e7, 0.0, 0.0}}, {}, identity_quaternion<double>(), omega),
    propellant);
  for (int i {0}; i < 3; ++i)
  {
    state.chamber_pressure[i] =
      vehicle->engines[i].engine.design_chamber_pressure;
  }
  const auto environment = deep_space();
  const auto dispersions = vacuum();
  const auto controller = feedback(0.4, 0.8);
  EffectorSettings<double> settings {};
  settings.uses_engines = true;
  const auto command = hold(
    quaternion_from_axis_angle(Vector3<double> {{0.0, 0.8, -0.6}}, 0.04), 1.0);
  FlightInstant<double, 1> instant;
  observe(*vehicle, environment, dispersions, state, instant);
  const ControlInputs<double, 1> inputs {
    vehicle.get(), &controller, &settings, FeedSelection::Main, 0.05,
    &instant.mass, &instant.navigation, instant.air_velocity,
    &instant.condition};
  const auto effectors = control(inputs, command, state);
  for (int i {0}; i < 3; ++i)
  {
    state.gimbal[i].pitch = effectors.gimbal[i].pitch;
    state.gimbal[i].yaw = effectors.gimbal[i].yaw;
  }
  EffectorNode<double> node;
  effectors_now(*vehicle, state, node);
  const StepConditions<double, 1> conditions {
    vehicle.get(), &environment, &dispersions, &instant.mass,
    InternalFlow<double>::zero(), {}, nullptr};
  VehicleLoads<double, 1> loads;
  NoLoadItems items {};
  vehicle_loads(conditions, node, state.motion, nullptr, items, loads);
  FlexibleAcceleration<double, 1> found;
  ASSERT_TRUE(Dynamics::FlexibleBody::accelerations(
    instant.mass.integrals, state.motion, loads.total, found));
  // -w_n^2 q_e - 2 zeta w_n omega on each axis, with q_e the vector part of the
  // error doubled: gains 2 w_n^2 on the quaternion.
  const double sine {std::sin(0.02)};
  const Vector3<double> expected {{
    -2.0 * 0.8 * 0.4 * omega[0],
    2.0 * 0.16 * 0.8 * sine - 0.64 * omega[1],
    -2.0 * 0.16 * 0.6 * sine - 0.64 * omega[2]}};
  for (int i {0}; i < 3; ++i)
  {
    EXPECT_NEAR(found.angular[i], expected[i], 1.0e-7) << i;
  }
}

/// Deflections inside the stops satisfy the normal equations of the damped
/// problem; with a stop in the way no feasible neighbour does better.
TEST(FlightSimulation, SurfacesSolveTheDampedLeastSquares)
{
  const Vector3<double> matrix[SURFACE_CAPACITY] {
    {{0.4, 0.1, 1.0}}, {{0.5, 1.1, 0.0}}, {{0.4, -0.2, -0.9}},
    {{0.3, -1.0, 0.1}}};
  double trace {0.0};
  for (const auto& column : matrix)
  {
    trace += dot(column, column);
  }
  const double damping {0.03 * 0.03 * trace / 4.0};
  const auto cost = [&](
    const double (&x)[SURFACE_CAPACITY],
    const Vector3<double>& demand)
  {
    Vector3<double> miss {demand};
    double sum {0.0};
    for (int j {0}; j < 4; ++j)
    {
      miss = add_scaled(miss, -x[j], matrix[j]);
      sum += damping * x[j] * x[j];
    }
    return dot(miss, miss) + sum;
  };
  double lower[SURFACE_CAPACITY];
  double upper[SURFACE_CAPACITY];
  std::fill(lower, lower + SURFACE_CAPACITY, -0.2);
  std::fill(upper, upper + SURFACE_CAPACITY, 0.3);
  for (const Vector3<double>& demand : {
    Vector3<double> {{0.05, 0.1, -0.08}}, Vector3<double> {{0.1, 0.55, 0.1}}})
  {
    double x[SURFACE_CAPACITY];
    solve_deflections(matrix, demand, lower, upper, 4, x);
    const double least {cost(x, demand)};
    for (int j {0}; j < 4; ++j)
    {
      for (const double change : {-1.0e-4, 1.0e-4})
      {
        double moved[SURFACE_CAPACITY];
        std::copy(x, x + SURFACE_CAPACITY, moved);
        moved[j] = std::clamp(moved[j] + change, -0.2, 0.3);
        EXPECT_GE(cost(moved, demand), least) << j << " " << change;
      }
    }
    EXPECT_EQ(x[4], 0.0);
  }
}

//------------------------------------------------------------------------------
// Phases
//------------------------------------------------------------------------------

/// The complete vehicle at 6 km with its engines running.
struct Ascent
{
  std::unique_ptr<FlightVehicle<double, FULL>> vehicle;
  FlightEnvironment<double> environment;
  PhaseSettings<double> settings;
  VehicleState<double, FULL> start;
  FlightCommand<double> command;

  static Ascent make()
  {
    Ascent ascent {
      complete_vehicle(), calm_earth(), phase(0.05, 5, 1.0), {}, {}};
    ascent.environment.turbulence = TurbulenceModel<double>::from(
      DrydenParameters<double>::create(
        {{2.0, 2.0, 1.0}}, {{500.0, 400.0, 200.0}}));
    ascent.settings.controller = feedback(0.6, 0.8);
    ascent.settings.effectors.uses_engines = true;
    ascent.settings.effectors.uses_surfaces = true;
    const auto& planet = ascent.environment.planet;
    const Vector3<double> position {
      Atmosphere::position_from_geodetic(planet, {0.0, 0.0, 6.0e3})};
    double propellant[TANK_CAPACITY] {1.5e5, 5.0e4};
    // On the equator at the meridian of x the nose points up.
    ascent.start = VehicleState<double, FULL>::make(
      0.0,
      FlexibleState<double, FULL>::rigid(
        position,
        add(Atmosphere::surface_frame_velocity(planet, position),
          Vector3<double> {{300.0, 5.0, 0.0}}),
        identity_quaternion<double>(), {}),
      propellant);
    for (int i {0}; i < 3; ++i)
    {
      ascent.start.chamber_pressure[i] = 9.0e6;
    }
    ascent.command = hold(identity_quaternion<double>(), 0.9);
    return ascent;
  }

  PhaseStatus fly_with(
    const PhaseSettings<double>& with,
    const FlightDispersions<double>& dispersions,
    VehicleState<double, FULL>& state,
    FlightSummary<double>& summary,
    const FlightCommand<double>& wanted,
    const int periods) const
  {
    int calls {0};
    NoRecorder recorder {};
    return fly_phase(
      *vehicle, environment, with, dispersions, state,
      Constantly<double, FULL> {wanted}, Never {}, calls, recorder, summary,
      periods);
  }
};

void expect_same_bits(
  const VehicleState<double, FULL>& a,
  const VehicleState<double, FULL>& b)
{
  EXPECT_EQ(a.time, b.time);
  EXPECT_EQ(a.control_periods, b.control_periods);
  EXPECT_EQ(a.turbulence_draws, b.turbulence_draws);
  for (int i {0}; i < 3; ++i)
  {
    EXPECT_EQ(a.motion.position[i], b.motion.position[i]);
    EXPECT_EQ(a.motion.velocity[i], b.motion.velocity[i]);
    EXPECT_EQ(a.motion.angular_velocity[i], b.motion.angular_velocity[i]);
    EXPECT_EQ(a.gimbal[i].pitch, b.gimbal[i].pitch);
    EXPECT_EQ(a.turbulence.second[i], b.turbulence.second[i]);
  }
  for (int i {0}; i < FULL; ++i)
  {
    EXPECT_EQ(
      a.motion.generalized_velocity[i], b.motion.generalized_velocity[i]);
  }
  EXPECT_EQ(a.propellant[0], b.propellant[0]);
  EXPECT_EQ(a.deflection[1], b.deflection[1]);
}

/// Twelve dispersed flights give the same bits one after another, on threads,
/// and cut into pieces.
TEST(FlightSimulation, AFlightHasTheSameBitsHoweverItIsRun)
{
  constexpr int count {12};
  const Ascent ascent {Ascent::make()};
  std::vector<FlightDispersions<double>> dispersions(
    count, FlightDispersions<double>::none());
  for (int i {0}; i < count; ++i)
  {
    auto& of {dispersions[static_cast<std::size_t>(i)]};
    of.thrust = 1.0 + 0.002 * i;
    of.has_turbulence = true;
    of.turbulence = {42u, static_cast<std::uint32_t>(i), 1u};
  }
  struct Work
  {
    const FlightVehicle<double, FULL>* vehicle;
    const FlightEnvironment<double>* environment;
    const PhaseSettings<double>* settings;
    const FlightDispersions<double>* dispersions;
    VehicleState<double, FULL>* states;
    FlightSummary<double>* summaries;
    Constantly<double, FULL> law;
    int periods;

    void operator()(const int i) const
    {
      int calls {0};
      NoRecorder recorder {};
      PhaseStatus status {PhaseStatus::Paused};
      while (status == PhaseStatus::Paused)
      {
        status = fly_phase(
          *vehicle, *environment, *settings, dispersions[i], states[i], law,
          Never {}, calls, recorder, summaries[i], periods);
      }
    }
  };
  const auto run = [&](const int periods, const int threads)
  {
    std::vector<VehicleState<double, FULL>> states(count, ascent.start);
    std::vector<FlightSummary<double>> summaries(
      count, FlightSummary<double>::make());
    const Work work {
      ascent.vehicle.get(), &ascent.environment, &ascent.settings,
      dispersions.data(), states.data(), summaries.data(), {ascent.command},
      periods};
    if (threads == 1)
    {
      Utilities::run_batch(work, count);
    }
    else
    {
      Utilities::run_batch_on_threads(work, count, threads);
    }
    return std::pair {states, summaries};
  };
  const auto [states, summaries] = run(1000, 1);
  const auto [threaded, threaded_summaries] = run(1000, 4);
  const auto [paused, paused_summaries] = run(3, 2);
  for (std::size_t i {0}; i < count; ++i)
  {
    expect_same_bits(states[i], threaded[i]);
    expect_same_bits(states[i], paused[i]);
    EXPECT_EQ(states[i].control_periods, 20u);
    for (const auto* of : {&threaded_summaries[i], &paused_summaries[i]})
    {
      EXPECT_EQ(summaries[i].heat_load, of->heat_load);
      EXPECT_EQ(summaries[i].bending_moment.value, of->bending_moment.value);
      EXPECT_EQ(summaries[i].propellant_used, of->propellant_used);
    }
  }
  // Another stream, another flight.
  EXPECT_NE(
    states[0].motion.velocity[1], states[1].motion.velocity[1]);
}

TEST(FlightSimulation, EveryStatusHasItsCause)
{
  const Ascent ascent {Ascent::make()};
  const auto none = FlightDispersions<double>::none();
  const double nan {std::numeric_limits<double>::quiet_NaN()};
  const auto status_of = [&](const auto& change)
  {
    PhaseSettings<double> settings {ascent.settings};
    FlightDispersions<double> dispersions {none};
    VehicleState<double, FULL> state {ascent.start};
    FlightCommand<double> command {ascent.command};
    change(settings, dispersions, state, command);
    auto summary = FlightSummary<double>::make();
    return ascent.fly_with(settings, dispersions, state, summary, command, 30);
  };
  using Settings = PhaseSettings<double>;
  using Factors = FlightDispersions<double>;
  using State = VehicleState<double, FULL>;
  using Command = FlightCommand<double>;
  EXPECT_EQ(status_of([](Settings&, Factors&, State&, Command&) {}),
    PhaseStatus::TimeLimit);
  EXPECT_EQ(status_of([](Settings& s, Factors&, State&, Command&)
    { s.latest_time = 100.0; }), PhaseStatus::Paused);
  EXPECT_EQ(status_of([](Settings& s, Factors&, State&, Command&)
    { s.steps_per_period = 0; }), PhaseStatus::InvalidSettings);
  EXPECT_EQ(status_of([nan](Settings& s, Factors&, State&, Command&)
    { s.latest_time = nan; }), PhaseStatus::InvalidSettings);
  EXPECT_EQ(status_of([](Settings& s, Factors&, State&, Command&)
    {
      s.controller.set_filter(
        0, 0, SecondOrderFilter<double>::low_pass(5.0, 0.7, 0.1));
    }), PhaseStatus::InvalidSettings);
  EXPECT_EQ(status_of([](Settings&, Factors& d, State&, Command&)
    { d.dry_mass = 0.0; }), PhaseStatus::InvalidSettings);
  EXPECT_EQ(status_of([](Settings&, Factors& d, State&, Command&)
    {
      d.engine_failure_count = 1;
      d.engine_failures[0] = {3, 0.0};
    }), PhaseStatus::InvalidSettings);
  EXPECT_EQ(status_of([](Settings&, Factors&, State& s, Command&)
    { s.propellant[1] = 6.1e4; }), PhaseStatus::InvalidSettings);
  EXPECT_EQ(status_of([nan](Settings&, Factors& d, State&, Command&)
    { d.navigation_errors.velocity[1] = nan; }),
    PhaseStatus::NavigationNotFinite);
  EXPECT_EQ(status_of([nan](Settings&, Factors&, State&, Command& c)
    { c.throttle[7] = nan; }), PhaseStatus::CommandNotFinite);
  EXPECT_EQ(status_of([](Settings&, Factors&, State&, Command& c)
    { c.attitude.quaternion = {}; }), PhaseStatus::CommandNotFinite);
  // Steps far above the limit of stability of the bending modes.
  EXPECT_EQ(status_of([](Settings& s, Factors&, State& state, Command&)
    {
      s.control_period = 5.0;
      s.steps_per_period = 1;
      s.latest_time = 1.0e3;
      state.motion.generalized_displacement[4] = 0.01;
    }), PhaseStatus::StateNotFinite);

  // The end condition comes before the time limit and before the law.
  VehicleState<double, FULL> state {ascent.start};
  auto summary = FlightSummary<double>::make();
  int calls {0};
  NoRecorder recorder {};
  EXPECT_EQ(
    fly_phase(
      *ascent.vehicle, ascent.environment, ascent.settings, none, state,
      Constantly<double, FULL> {ascent.command},
      [](const auto& navigation, const auto&, const int&)
      {
        return navigation.time > 0.42;
      },
      calls, recorder, summary, 1000),
    PhaseStatus::Ended);
  EXPECT_EQ(calls, 9);
  EXPECT_NEAR(state.time, 0.45, 1.0e-12);
}

/// Engines burn a tank down to less than one step above what they cannot use,
/// never below, and an engine that fails stops for good.
TEST(FlightSimulation, EnginesStopOnADryTankAndOnFailure)
{
  const Ascent ascent {Ascent::make()};
  PhaseSettings<double> settings {ascent.settings};
  settings.latest_time = 2.975;
  auto dispersions = FlightDispersions<double>::none();
  dispersions.engine_failure_count = 1;
  dispersions.engine_failures[0] = {2, 0.31};
  VehicleState<double, FULL> state {ascent.start};
  const double least {ascent.vehicle->tanks[1].least_mass()};
  state.propellant[1] = least + 300.0;
  auto summary = FlightSummary<double>::make();
  TimeHistory<double, FULL> history {1};
  int calls {0};
  EXPECT_EQ(
    fly_phase(
      *ascent.vehicle, ascent.environment, settings, dispersions, state,
      Constantly<double, FULL> {ascent.command}, Never {}, calls, history,
      summary, 1000),
    PhaseStatus::TimeLimit);
  EXPECT_FALSE(state.tank_is_dry[0]);
  EXPECT_TRUE(state.tank_is_dry[1]);
  // Fuel at 0.9 of 311 kg/s over 4, two engines, 0.01 s.
  EXPECT_GE(state.propellant[1], least);
  EXPECT_LT(state.propellant[1], least + 1.5);
  EXPECT_NEAR(
    summary.propellant_used,
    1.5e5 - state.propellant[0] + least + 300.0 - state.propellant[1], 1.0e-6);
  // Lost at 0.35 s, the first period after the failure.
  EXPECT_FALSE(history.samples()[6].state.engine_is_lost[2]);
  EXPECT_TRUE(history.samples()[7].state.engine_is_lost[2]);
  EXPECT_EQ(history.samples()[7].state.chamber_pressure[2], 0.0);
  EXPECT_EQ(history.samples().back().mass_flow, 0.0);
  EXPECT_EQ(norm(history.samples().back().thrust), 0.0);
}

//------------------------------------------------------------------------------
// Separation and the builder
//------------------------------------------------------------------------------

/// Two parts without an impulse between them have together the mass, the
/// momentum and the angular momentum of the whole.
TEST(FlightSimulation, TwoPartsShareTheMomentumOfTheWhole)
{
  auto parts = complete_parts();
  parts.aerodynamics = std::nullopt;
  parts.reaction_jets = std::nullopt;
  parts.load_stations.clear();
  const auto whole = make_flight_vehicle(parts, beam());
  auto motion = FlexibleState<double, FULL>::rigid(
    {{7.0e6, 1.0e5, -2.0e5}}, {{100.0, 7000.0, 50.0}},
    normalized_quaternion(Quaternion<double> {{0.8, 0.1, -0.5, 0.3}}),
    {{0.05, -0.1, 0.02}});
  const double displacement[FULL] {
    0.2, -0.1, 0.1, 0.3, 0.02, -0.01, 0.01, 0.005};
  for (int i {0}; i < FULL; ++i)
  {
    motion.generalized_displacement[i] = displacement[i];
    motion.generalized_velocity[i] = -2.0 * displacement[FULL - 1 - i];
  }
  double propellant[TANK_CAPACITY] {7.7e4, 4.1e4};
  auto state = VehicleState<double, FULL>::make(12.0, motion, propellant);
  state.chamber_pressure[1] = 5.0e6;
  state.gimbal[2].yaw = 0.03;
  state.engine_is_lost[0] = true;

  // The lower part keeps O, the upper has its own at 20 m. Neither bends.
  std::vector<MassParticle<double, FULL>> of_whole[2];
  FlightVehicleParts<double, 2> halves[2] {};
  for (const auto& particle : parts.structure)
  {
    const int part {particle.position[0] < 20.0 ? 0 : 1};
    of_whole[part].push_back(particle);
    BodyPoint<double, 2> point {};
    point.position = particle.position;
    point.position[0] -= 20.0 * part;
    halves[part].structure.push_back(
      MassParticle<double, 2>::make(particle.mass, point));
  }
  for (int part {0}; part < 2; ++part)
  {
    halves[part].tanks = {parts.tanks[static_cast<std::size_t>(part)]};
    halves[part].tanks[0].base_station -= 20.0 * part;
    halves[part].tanks[0].slosh = SloshCoordinates {0, 1};
  }
  using Dynamics::FlexibleBody::angular_momentum;
  using Dynamics::FlexibleBody::linear_momentum;
  Vector3<double> momentum {zero_vector<double>()};
  Vector3<double> turning {zero_vector<double>()};
  double mass {0.0};
  for (int part {0}; part < 2; ++part)
  {
    const auto vehicle =
      make_flight_vehicle(halves[part], RigidShapes<double, 2> {});
    const int tanks[] {part};
    const auto split = separate<double, FULL, 2>(
      *whole, state, 1.02, of_whole[part],
      {*vehicle, halves[part].structure, tanks, {}, {}});
    EXPECT_EQ(split.propellant[0], propellant[part]);
    EXPECT_EQ(split.time, 12.0);
    MassProperties<double, 2> properties;
    mass_properties(*vehicle, 1.02, split.propellant, properties);
    momentum =
      add(momentum, linear_momentum(properties.integrals, split.motion));
    turning =
      add(turning, angular_momentum(properties.integrals, split.motion));
    mass += properties.integrals.mass;
  }
  MassProperties<double, FULL> properties;
  mass_properties(*whole, 1.02, state.propellant, properties);
  EXPECT_NEAR(mass / properties.integrals.mass, 1.0, 1.0e-14);
  const Vector3<double> all {linear_momentum(properties.integrals, motion)};
  const Vector3<double> all_turning {
    angular_momentum(properties.integrals, motion)};
  for (int i {0}; i < 3; ++i)
  {
    EXPECT_NEAR(momentum[i], all[i], 1.0e-12 * norm(all));
    EXPECT_NEAR(turning[i], all_turning[i], 1.0e-12 * norm(all_turning));
  }

  // The whole as its own part, with the flaps counted the other way round.
  const auto flying = complete_vehicle();
  auto reversed_parts = complete_parts();
  auto& flaps = reversed_parts.aerodynamics->surfaces;
  std::swap(flaps[0], flaps[1]);
  const auto reversed = make_flight_vehicle(reversed_parts, beam());
  state.deflection[0] = 0.2;
  state.deflection[1] = 0.7;
  state.turbulence_draws = 9;
  const int both[] {0, 1};
  const int all_engines[] {0, 1, 2};
  const int swapped[] {1, 0};
  const auto again = separate<double, FULL, FULL>(
    *flying, state, 1.0, reversed_parts.structure,
    {*reversed, reversed_parts.structure, both, all_engines, swapped});
  EXPECT_EQ(again.deflection[0], 0.7);
  EXPECT_EQ(again.deflection[1], 0.2);
  EXPECT_EQ(again.turbulence_draws, 9u);
  EXPECT_EQ(again.gimbal[2].yaw, 0.03);
  EXPECT_TRUE(again.engine_is_lost[0]);

  // Lists that do not fit.
  const auto upper =
    make_flight_vehicle(halves[1], RigidShapes<double, 2> {});
  const int wrong_tank[] {0};
  const int no_such_tank[] {2};
  for (const auto& tanks : {wrong_tank, no_such_tank})
  {
    EXPECT_THROW((separate<double, FULL, 2>(
      *whole, state, 1.0, of_whole[1],
      {*upper, halves[1].structure, {tanks, 1}, {}, {}})),
      std::invalid_argument);
  }
}

TEST(FlightSimulation, TheBuilderRefusesWhatCannotFly)
{
  const auto refuses = [](const auto& change)
  {
    auto parts = complete_parts();
    change(parts);
    EXPECT_THROW(make_flight_vehicle(parts, beam()), std::invalid_argument);
  };
  using Parts = FlightVehicleParts<double, FULL>;
  EXPECT_NO_THROW(complete_vehicle());
  refuses([](Parts& p) { p.tanks[0].slosh = SloshCoordinates {0, 2}; });
  refuses([](Parts& p) { p.tanks[0].slosh = SloshCoordinates {0, 4}; });
  refuses([](Parts& p) { p.tanks[0].slosh = SloshCoordinates {0, 8}; });
  // Nothing then moves with coordinates 0 and 1.
  refuses([](Parts& p) { p.tanks[0].slosh = std::nullopt; });
  refuses([](Parts& p) { p.tanks[0].knots[0].mass = 0.0; });
  refuses([](Parts& p) { std::swap(
    p.tanks[1].knots[2], p.tanks[1].knots[3]); });
  refuses([](Parts& p) { p.tanks[1].knots.back().mass = 1.0e6; });
  refuses([](Parts& p) { p.engines[1].main_feed = {1, 1}; });
  refuses([](Parts& p) { p.engines[1].landing_feed = {0, 2}; });
  refuses([](Parts& p) { p.engines[0].exit_distance = -1.0; });
  refuses([](Parts& p) { p.engines.resize(41, p.engines[0]); });
  refuses([](Parts& p) { p.load_stations = {0.0, 2.0, 30.0}; });
  refuses([](Parts& p) { std::swap(
    p.aerodynamics->strips[0], p.aerodynamics->strips[1]); });
  refuses([](Parts& p) { p.aerodynamics->end_faces[0].engine_station = 1.0; });
  refuses([](Parts& p) { p.aerodynamics->maximum_wall_temperature = 0.0; });
}

//------------------------------------------------------------------------------
// Places that the golden tables do not reach
//------------------------------------------------------------------------------

/// The external force and torque of a vehicle, its engines as they are.
template <int N>
VehicleLoads<double, N> loads_of(
  const FlightVehicle<double, N>& vehicle,
  const FlightEnvironment<double>& environment,
  const FlightDispersions<double>& dispersions,
  const VehicleState<double, N>& state)
{
  MassProperties<double, N> properties;
  mass_properties(vehicle, dispersions.dry_mass, state.propellant, properties);
  const StepConditions<double, N> conditions {
    &vehicle, &environment, &dispersions, &properties,
    InternalFlow<double>::zero(), {}, nullptr};
  EffectorNode<double> node;
  effectors_now(vehicle, state, node);
  VehicleLoads<double, N> loads;
  NoLoadItems items {};
  vehicle_loads(conditions, node, state.motion, nullptr, items, loads);
  return loads;
}

/// With and without a fin the loads differ by a force at the fin.
TEST(FlightSimulation, AGridFinPullsWhereItIs)
{
  auto parts = complete_parts();
  parts.engines.clear();
  parts.aerodynamics->end_faces[0].engine_station = std::nullopt;
  parts.aerodynamics->surfaces.clear();
  const auto bare = make_flight_vehicle(parts, beam());
  const Vector3<double> place {{33.0, 0.0, 3.5}};
  parts.aerodynamics->surfaces.push_back({
    ControlSurfaceGeometry<double>::from(Aerodynamics::GridFin<double>::create(
      6.0, place, Vector3<double> {{0.0, 0.0, 1.0}})),
    32.0, SurfaceActuator<double>::make(0.1, 0.4, -0.3, 1.4)});
  const auto finned = make_flight_vehicle(parts, beam());
  const auto environment = calm_earth();
  const Vector3<double> position {{6378137.0 + 5000.0, 0.0, 0.0}};
  double propellant[TANK_CAPACITY] {1.0e5, 3.0e4};
  auto state = VehicleState<double, FULL>::make(
    0.0,
    FlexibleState<double, FULL>::rigid(
      position,
      add(Atmosphere::surface_frame_velocity(environment.planet, position),
        Vector3<double> {{300.0, 20.0, 0.0}}),
      identity_quaternion<double>(), {}),
    propellant);
  state.deflection[0] = 0.2;
  const auto none = FlightDispersions<double>::none();
  const auto with = loads_of(*finned, environment, none, state).total;
  const auto without = loads_of(*bare, environment, none, state).total;
  const Vector3<double> force {subtract(with.force, without.force)};
  const Vector3<double> torque {subtract(with.torque, without.torque)};
  const Vector3<double> expected {cross(place, force)};
  EXPECT_LT(force[0], -1.0e4);
  EXPECT_GT(std::abs(force[1]), 1.0e4);
  for (int i {0}; i < 3; ++i)
  {
    EXPECT_NEAR(torque[i], expected[i], 1.0e-8 * norm(expected));
  }
}

/// Broadside: in dense air the factor on crossflow drag doubles the load, in
/// air so thin that molecules hardly meet it changes nothing.
TEST(FlightSimulation, ThinAirKnowsNoCrossflowDrag)
{
  auto parts = complete_parts();
  parts.aerodynamics->surfaces.clear();
  const auto vehicle = make_flight_vehicle(parts, beam());
  const auto environment = calm_earth();
  const auto change = [&](const double altitude)
  {
    const Vector3<double> position {{6378137.0 + altitude, 0.0, 0.0}};
    double propellant[TANK_CAPACITY] {1.0e5, 3.0e4};
    const auto state = VehicleState<double, FULL>::make(
      0.0,
      FlexibleState<double, FULL>::rigid(
        position,
        add(Atmosphere::surface_frame_velocity(environment.planet, position),
          Vector3<double> {{-100.0, 0.0, 0.0}}),
        quaternion_from_axis_angle(
          Vector3<double> {{0.0, 1.0, 0.0}}, -0.5 * std::numbers::pi), {}),
      propellant);
    auto doubled = FlightDispersions<double>::none();
    doubled.crossflow_drag = 2.0;
    return norm(loads_of(*vehicle, environment, doubled, state)
      .external_force) / norm(loads_of(*vehicle, environment,
        FlightDispersions<double>::none(), state).external_force) - 1.0;
  };
  EXPECT_GT(change(1.0e4), 0.9);
  EXPECT_LT(std::abs(change(1.6e5)), 0.02);
}

/// Below the acceleration at which surface tension matters the liquid is held.
/// A tank without a surface keeps a token that swings as in a deep tank, at
/// the first zero of J_1', 1.8411837813, over the radius.
TEST(FlightSimulation, TheSloshModelHasALeastAcceleration)
{
  auto parts = complete_parts();
  parts.aerodynamics = std::nullopt;
  parts.engines.resize(1);
  parts.engines[0].engine = frugal_engine(1.0e6);
  parts.engines[0].gimbal_point = {{0.0, 0.0, 0.0}};
  const auto& geometry = parts.tanks[0].geometry;
  parts.tanks[0].knots.back().mass =
    1100.0 * geometry.volume_below(geometry.height());
  const auto vehicle = make_flight_vehicle(parts, beam());
  const auto& full = vehicle->tanks[0].knots[5];
  EXPECT_NEAR(
    full.slosh_stiffness_per_acceleration / full.slosh_mass,
    1.8411837813 / 2.5, 1.0e-10);

  double propellant[TANK_CAPACITY] {1.0e5, 3.0e4};
  MassProperties<double, FULL> properties;
  mass_properties(*vehicle, 1.0, propellant, properties);
  auto state = VehicleState<double, FULL>::make(
    0.0,
    FlexibleState<double, FULL>::rigid(
      {{3.0e7, 0.0, 0.0}}, {}, identity_quaternion<double>(), {}),
    propellant);
  const double least {properties.slosh[0].minimum_axial_acceleration};
  ASSERT_GT(least, 0.0);
  for (const double share : {0.98, 1.02})
  {
    state.chamber_pressure[0] = share * least * properties.integrals.mass /
      1.0e6 * vehicle->engines[0].engine.design_chamber_pressure;
    EXPECT_EQ(
      loads_of(*vehicle, deep_space(), vacuum(), state).slosh_is_held[0],
      share < 1.0) << share;
  }
}

/// The strips carry the axial force from nose to tail over a gap as well.
TEST(FlightSimulation, CompressionCrossesAGapBetweenTheStrips)
{
  auto parts = complete_parts();
  auto& strips = parts.aerodynamics->strips;
  strips.erase(strips.begin() + 6);
  const auto vehicle = make_flight_vehicle(parts, beam());
  double carried {0.0};
  for (int k {0}; k < vehicle->aerodynamics.strip_count; ++k)
  {
    carried += vehicle->aerodynamics.strips[k].compressed_length;
  }
  EXPECT_NEAR(carried, LENGTH, 1.0e-12);
}

/// A shape that moves only liquid has no mass once the tank is empty.
TEST(FlightSimulation, AShapeThatMovesNothingWhenDryIsRefused)
{
  class LiquidOnly: public VehicleShapes<double, 1>
  {
    public:
      bool section(
        const double station,
        BeamSection<double, 1>& result) const override
      {
        result = BeamSection<double, 1>::undeformed(station);
        return true;
      }

      bool liquid_section(
        const int,
        const double station,
        BeamSection<double, 1>& result) const override
      {
        result = BeamSection<double, 1>::undeformed(station);
        result.axial[0] = 1.0;
        return true;
      }
  };
  FlightVehicleParts<double, 1> parts {};
  parts.structure = even_tube<double, 1>(20, LENGTH, 2.0e4, 1.8);
  const double stiffness[1][1] {{1.0e3}};
  const double damping[1][1] {{0.0}};
  parts.structural_model = StructuralModel<double, 1>::make(stiffness, damping);
  parts.tanks = {tank(2.0, 1100.0, 0.0, 1.0e5, 4, std::nullopt)};
  EXPECT_THROW(make_flight_vehicle(parts, LiquidOnly {}),
    std::invalid_argument);
  parts.tanks = {tank(2.0, 1100.0, 10.0, 1.0e5, 4, std::nullopt)};
  EXPECT_NO_THROW(make_flight_vehicle(parts, LiquidOnly {}));
}

/// Turbulence counts its height from the ground, and an engine that is shut
/// down goes out after about seven time constants.
TEST(FlightSimulation, GroundAltitudeAndExtinction)
{
  Ascent ascent {Ascent::make()};
  const auto model = Atmosphere::EarthTurbulence<double>::create(
    Atmosphere::TurbulenceSeverity::Moderate, 0.5);
  auto environment = calm_earth();
  environment.turbulence = TurbulenceModel<double>::from(model);
  environment.ground_altitude = 1500.0;
  DrydenParameters<double> found;
  ASSERT_TRUE(environment.turbulence_parameters(1600.0, found));
  const auto expected = model.parameters_at(100.0);
  for (int i {0}; i < 3; ++i)
  {
    EXPECT_EQ(found.standard_deviations[i], expected.standard_deviations[i]);
    EXPECT_EQ(found.scale_lengths[i], expected.scale_lengths[i]);
  }

  ascent.command = hold(identity_quaternion<double>(), 0.0);
  for (const bool is_out : {false, true})
  {
    ascent.settings.latest_time = is_out ? 1.775 : 0.975;
    auto state = ascent.start;
    auto summary = FlightSummary<double>::make();
    EXPECT_EQ(
      ascent.fly_with(
        ascent.settings, FlightDispersions<double>::none(), state, summary,
        ascent.command, 1000),
      PhaseStatus::TimeLimit);
    EXPECT_NEAR(
      state.chamber_pressure[0], is_out ? 0.0 : 9.0e6 * std::exp(-5.0),
      1.0e-3);
  }
}

static_assert(std::is_trivially_copyable_v<FlightVehicle<double, FULL>>);
static_assert(std::is_trivially_copyable_v<VehicleState<float, FULL>>);
static_assert(std::is_trivially_copyable_v<Constantly<double, FULL>>);

} // namespace
