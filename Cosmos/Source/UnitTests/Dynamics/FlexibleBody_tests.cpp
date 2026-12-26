//------------------------------------------------------------------------------
// Tests of Dynamics/FlexibleBody by roads that do not lead through its own
// equations of motion: Newton's law for the same particles in the inertial
// frame, Lagrange's equations formed from sums over particles, closed forms,
// quadrature of a flow, and systems that are closed. Equation and section
// numbers are those of
// documents/derivations/FlexibleBodySixDegreesOfFreedom.md.
//------------------------------------------------------------------------------
#include "Dynamics/FlexibleBody/FlexibleBody.h"
#include "Numerical/ODE/StateVector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

using namespace Dynamics::FlexibleBody;
using Algebra::FixedSize::identity_quaternion;
using Algebra::FixedSize::zero_vector;
using Numerical::ODE::runge_kutta_4_step_state;

namespace GoogleUnitTests
{
namespace FlexibleBody
{

using Vector = Vector3<double>;
using Attitude = Quaternion<double>;

constexpr double NOT_A_NUMBER {std::numeric_limits<double>::quiet_NaN()};
constexpr double INFINITE {std::numeric_limits<double>::infinity()};

//------------------------------------------------------------------------------
// Tools
//------------------------------------------------------------------------------

/// The engine's bits are scaled by hand, since the distributions of the
/// standard library differ from one implementation to the next.
class Generator
{
public:

  explicit Generator(const std::uint64_t seed): engine_ {seed}
  {}

  double uniform(const double low, const double high)
  {
    return low + (high - low) * static_cast<double>(engine_() >> 11) *
      0x1.0p-53;
  }

  Vector vector(const double size)
  {
    Vector v;
    for (int i {0}; i < 3; ++i)
    {
      v[i] = uniform(-size, size);
    }
    return v;
  }

  Attitude attitude()
  {
    const Vector axis {vector(1.0)};
    return quaternion_from_axis_angle(
      scale(axis, 1.0 / norm(axis)), uniform(-3.0, 3.0));
  }

  template <int N>
  void fill(double (&values)[N], const double size)
  {
    for (double& value : values)
    {
      value = uniform(-size, size);
    }
  }

  template <int N>
  std::vector<MassParticle<double, N>> particles(const int count)
  {
    std::vector<MassParticle<double, N>> result;
    for (int k {0}; k < count; ++k)
    {
      MassParticle<double, N> particle;
      particle.mass = uniform(0.5, 3.0);
      particle.position = vector(1.5);
      for (Vector& shape : particle.mode_shapes)
      {
        shape = vector(0.7);
      }
      result.push_back(particle);
    }
    return result;
  }

  template <int N>
  FlexibleState<double, N> state(const double size)
  {
    FlexibleState<double, N> result;
    result.position = vector(20.0);
    result.velocity = vector(3.0);
    result.quaternion = attitude();
    result.angular_velocity = vector(size);
    fill(result.generalized_displacement, size);
    fill(result.generalized_velocity, size);
    return result;
  }

private:

  std::mt19937_64 engine_;
};

/// A list of numbers as the state of an ordinary differential equation.
template <int SIZE>
struct Numbers
{
  double at[SIZE];

  Numbers add_scaled(const double factor, const Numbers& direction) const
  {
    Numbers sum;
    for (int i {0}; i < SIZE; ++i)
    {
      sum.at[i] = at[i] + factor * direction.at[i];
    }
    return sum;
  }
};

template <int N>
ShapeIntegrals<double, N> integrals_of(
  const std::vector<MassParticle<double, N>>& particles)
{
  return ShapeIntegrals<double, N>::from_particles(
    particles.data(), static_cast<int>(particles.size()));
}

double distance(const Vector& a, const Vector& b)
{
  return norm(subtract(a, b));
}

/// The largest difference in any component of the motion. Quaternions of
/// opposite sign are the same attitude.
template <int N>
double distance(
  const FlexibleState<double, N>& a,
  const FlexibleState<double, N>& b)
{
  double sign {0.0};
  for (int i {0}; i < 4; ++i)
  {
    sign += a.quaternion[i] * b.quaternion[i];
  }
  sign = sign < 0.0 ? -1.0 : 1.0;
  double largest {std::max({
    distance(a.position, b.position),
    distance(a.velocity, b.velocity),
    distance(a.angular_velocity, b.angular_velocity)})};
  for (int i {0}; i < 4; ++i)
  {
    largest = std::max(
      largest, std::abs(a.quaternion[i] - sign * b.quaternion[i]));
  }
  for (int i {0}; i < N; ++i)
  {
    largest = std::max({
      largest,
      std::abs(a.generalized_displacement[i] - b.generalized_displacement[i]),
      std::abs(a.generalized_velocity[i] - b.generalized_velocity[i])});
  }
  return largest;
}

/// `steps` steps over `duration`. Throws when a step is refused.
template <int N, typename AccelerationAt>
FlexibleState<double, N> fly(
  const AccelerationAt& acceleration_at,
  FlexibleState<double, N> state,
  const double duration,
  const int steps)
{
  const double step {duration / steps};
  for (int n {0}; n < steps; ++n)
  {
    if (!runge_kutta_4_step(acceleration_at, n * step, state, step, state))
    {
      throw std::runtime_error {"a step was refused"};
    }
  }
  return state;
}

template <int N>
FlexibleAcceleration<double, N> solve(
  const ShapeIntegrals<double, N>& integrals,
  const FlexibleState<double, N>& state,
  const GeneralizedForce<double, N>& applied)
{
  FlexibleAcceleration<double, N> result;
  if (!accelerations(integrals, state, applied, result))
  {
    throw std::runtime_error {"the mass matrix is singular"};
  }
  return result;
}

/// Two equal particles at one place that move apart along x: a coordinate with
/// a modal mass and no influence on anything else while it is at rest.
MassParticle<double, 1> idle_particle(const Vector& place, const double shape)
{
  MassParticle<double, 1> particle;
  particle.mass = 0.5;
  particle.position = place;
  particle.mode_shapes[0] = Vector {{shape, 0.0, 0.0}};
  return particle;
}

MassParticle<double, 1> rigid_particle(const double mass, const Vector& place)
{
  MassParticle<double, 1> particle;
  particle.mass = mass;
  particle.position = place;
  particle.mode_shapes[0] = zero_vector<double>();
  return particle;
}

/// Points and weights of Gauss-Legendre quadrature on (-1, 1), by Newton's
/// method on the Legendre polynomial.
std::vector<std::array<double, 2>> gauss_legendre(const int count)
{
  std::vector<std::array<double, 2>> rule;
  for (int i {1}; i <= count; ++i)
  {
    double x {std::cos(std::numbers::pi * (i - 0.25) / (count + 0.5))};
    double derivative {0.0};
    for (int iteration {0}; iteration < 20; ++iteration)
    {
      double previous {1.0};
      double value {x};
      for (int n {2}; n <= count; ++n)
      {
        const double next {
          ((2.0 * n - 1.0) * x * value - (n - 1.0) * previous) / n};
        previous = value;
        value = next;
      }
      derivative = count * (x * value - previous) / (x * x - 1.0);
      x -= value / derivative;
    }
    rule.push_back({x, 2.0 / ((1.0 - x * x) * derivative * derivative)});
  }
  return rule;
}

//------------------------------------------------------------------------------
// Newton's law in the inertial frame
//------------------------------------------------------------------------------

/// A cluster of particles that pull on each other like springs and are pushed
/// by constant inertial forces.
template <int COUNT>
struct Cluster
{
  std::array<double, COUNT> mass;
  double stiffness[COUNT][COUNT];
  double length[COUNT][COUNT];
  std::array<Vector, COUNT> push;

  std::array<Vector, COUNT> forces(
    const std::array<Vector, COUNT>& place) const
  {
    std::array<Vector, COUNT> force {push};
    for (std::size_t k {0}; k < COUNT; ++k)
    {
      for (std::size_t l {0}; l < COUNT; ++l)
      {
        const Vector toward {subtract(place[l], place[k])};
        const double r {norm(toward)};
        if (r > 0.0)
        {
          force[k] = add_scaled(
            force[k], stiffness[k][l] * (r - length[k][l]) / r, toward);
        }
      }
    }
    return force;
  }

  /// Positions, then velocities, of all particles after `duration`.
  Numbers<6 * COUNT> newton(
    Numbers<6 * COUNT> motion,
    const double duration,
    const int steps) const
  {
    const auto rate = [this](const double, const Numbers<6 * COUNT>& y)
    {
      std::array<Vector, COUNT> place;
      for (std::size_t k {0}; k < COUNT; ++k)
      {
        place[k] = Vector {{y.at[3 * k], y.at[3 * k + 1], y.at[3 * k + 2]}};
      }
      const std::array<Vector, COUNT> force {forces(place)};
      Numbers<6 * COUNT> dy;
      for (std::size_t k {0}; k < COUNT; ++k)
      {
        for (int i {0}; i < 3; ++i)
        {
          const std::size_t j {3 * k + static_cast<std::size_t>(i)};
          dy.at[j] = y.at[3 * COUNT + j];
          dy.at[3 * COUNT + j] = force[k][i] / mass[k];
        }
      }
      return dy;
    };
    const double step {duration / steps};
    for (int n {0}; n < steps; ++n)
    {
      motion = runge_kutta_4_step_state(rate, n * step, motion, step);
    }
    return motion;
  }
};

/// COUNT particles need 3 COUNT coordinates. Six of them are the motion of a
/// frame with the first particle at O, the second on the x axis and the third
/// in the plane z = 0; the others are the displacements that keep this rule.
/// Such a vehicle can take every configuration: it is the cluster itself.
template <int COUNT>
std::vector<MassParticle<double, 3 * COUNT - 6>> complete_vehicle(
  const std::array<double, COUNT>& mass,
  const std::array<Vector, COUNT>& place)
{
  std::vector<MassParticle<double, 3 * COUNT - 6>> particles;
  int next {0};
  for (std::size_t k {0}; k < COUNT; ++k)
  {
    MassParticle<double, 3 * COUNT - 6> particle;
    particle.mass = mass[k];
    particle.position = place[k];
    for (Vector& shape : particle.mode_shapes)
    {
      shape = zero_vector<double>();
    }
    for (int axis {0}; axis < 3 && axis < static_cast<int>(k); ++axis)
    {
      particle.mode_shapes[next][axis] = 1.0;
      ++next;
    }
    particles.push_back(particle);
  }
  return particles;
}

template <int COUNT, int N>
Numbers<6 * COUNT> motion_of_particles(
  const std::vector<MassParticle<double, N>>& particles,
  const FlexibleState<double, N>& state)
{
  Numbers<6 * COUNT> motion;
  for (std::size_t k {0}; k < COUNT; ++k)
  {
    const Vector place {particles[k].point().inertial_position(state)};
    const Vector velocity {particles[k].point().inertial_velocity(state)};
    for (int i {0}; i < 3; ++i)
    {
      const std::size_t j {3 * k + static_cast<std::size_t>(i)};
      motion.at[j] = place[i];
      motion.at[3 * COUNT + j] = velocity[i];
    }
  }
  return motion;
}

template <int SIZE>
double distance(const Numbers<SIZE>& a, const Numbers<SIZE>& b)
{
  double largest {0.0};
  for (int i {0}; i < SIZE; ++i)
  {
    largest = std::max(largest, std::abs(a.at[i] - b.at[i]));
  }
  return largest;
}

/// The same cluster as a flexible vehicle: every force acts at its body point.
template <int COUNT>
auto motion_of_cluster(
  const Cluster<COUNT>& cluster,
  const std::vector<MassParticle<double, 3 * COUNT - 6>>& particles)
{
  constexpr int N {3 * COUNT - 6};
  return [&cluster, particles, integrals = integrals_of(particles)](
    const double,
    const FlexibleState<double, N>& state,
    FlexibleAcceleration<double, N>& result)
  {
    std::array<Vector, COUNT> place;
    for (std::size_t k {0}; k < COUNT; ++k)
    {
      place[k] = particles[k].point().inertial_position(state);
    }
    const std::array<Vector, COUNT> force {cluster.forces(place)};
    const Matrix3<double> rotation {rotation_matrix(state.quaternion)};
    GeneralizedForce<double, N> load {GeneralizedForce<double, N>::zero()};
    for (std::size_t k {0}; k < COUNT; ++k)
    {
      load = load.add(GeneralizedForce<double, N>::point_force(
        transpose_vector_product(rotation, force[k]),
        particles[k].point(),
        state));
    }
    return accelerations(integrals, state, load, result);
  };
}

template <int COUNT>
Cluster<COUNT> random_cluster(
  Generator& generator,
  const std::array<Vector, COUNT>& place)
{
  Cluster<COUNT> cluster;
  for (std::size_t k {0}; k < COUNT; ++k)
  {
    cluster.mass[k] = generator.uniform(0.5, 3.0);
    cluster.push[k] = generator.vector(0.8);
    for (std::size_t l {0}; l <= k; ++l)
    {
      cluster.stiffness[k][l] = generator.uniform(3.0, 12.0);
      cluster.stiffness[l][k] = cluster.stiffness[k][l];
      cluster.length[k][l] = distance(place[k], place[l]);
      cluster.length[l][k] = cluster.length[k][l];
    }
  }
  return cluster;
}

/// Four particles and six shapes that can take every configuration. Whatever
/// the frame does, the particles must move as Newton's law moves them without
/// any frame. The distance falls at the order of the integration, so what is
/// left is the integration and not the equations.
TEST(FlexibleBodyTests, ACompleteSetOfShapesReproducesNewtonsLaw)
{
  constexpr int COUNT {4};
  constexpr int N {6};
  const std::array<Vector, COUNT> place {
    Vector {{0.0, 0.0, 0.0}},
    Vector {{1.3, 0.0, 0.0}},
    Vector {{0.4, 1.1, 0.0}},
    Vector {{0.5, 0.3, 1.2}}};
  Generator generator {1};
  const Cluster<COUNT> cluster {random_cluster<COUNT>(generator, place)};
  const auto particles = complete_vehicle<COUNT>(cluster.mass, place);
  FlexibleState<double, N> start {generator.state<N>(0.9)};
  generator.fill(start.generalized_displacement, 0.2);

  const double duration {2.0};
  const auto newton = cluster.newton(
    motion_of_particles<COUNT>(particles, start), duration, 8000);
  double moved {0.0};
  double error[3];
  for (int level {0}; level < 3; ++level)
  {
    const FlexibleState<double, N> end {fly(
      motion_of_cluster<COUNT>(cluster, particles),
      start,
      duration,
      200 << level)};
    error[level] = distance(
      motion_of_particles<COUNT>(particles, end), newton);
    for (int i {0}; i < N; ++i)
    {
      moved = std::max(moved, std::abs(
        end.generalized_displacement[i] - start.generalized_displacement[i]));
    }
  }
  EXPECT_GT(moved, 0.3) << "the test must bend the vehicle";
  EXPECT_GT(norm(start.angular_velocity), 0.5);
  EXPECT_LT(error[2], 1.0e-8);
  EXPECT_NEAR(error[0] / error[1], 16.0, 3.0);
  EXPECT_NEAR(error[1] / error[2], 16.0, 3.0);
}

//------------------------------------------------------------------------------
// Lagrange's equations in quasi-coordinates
//------------------------------------------------------------------------------

/// The kinetic energy as a sum over particles, a function of the six components
/// of (V, omega), the rates and the shape.
template <int N>
struct EnergyOfParticles
{
  std::vector<MassParticle<double, N>> particles;

  using Motion = Numbers<6 + N>;
  using Shape = Numbers<N>;

  double operator()(const Motion& motion, const Shape& shape) const
  {
    const Vector velocity {{motion.at[0], motion.at[1], motion.at[2]}};
    const Vector omega {{motion.at[3], motion.at[4], motion.at[5]}};
    double sum {0.0};
    for (const auto& particle : particles)
    {
      Vector place {particle.position};
      Vector v {velocity};
      for (int i {0}; i < N; ++i)
      {
        place = add_scaled(place, shape.at[i], particle.mode_shapes[i]);
        v = add_scaled(v, motion.at[6 + i], particle.mode_shapes[i]);
      }
      v = add(v, cross(omega, place));
      sum += 0.5 * particle.mass * dot(v, v);
    }
    return sum;
  }

  /// dT/d motion_a. The energy is quadratic in the motion, so the central
  /// difference with a step of one has no error but rounding.
  double momentum(const int a, Motion motion, const Shape& shape) const
  {
    motion.at[a] += 1.0;
    const double above {(*this)(motion, shape)};
    motion.at[a] -= 2.0;
    return (above - (*this)(motion, shape)) / 2.0;
  }

  /// d/dt dT/d motion_a. The momentum is linear in the motion and quadratic in
  /// the shape, so this is exact as well.
  double momentum_rate(
    const int a,
    const Motion& motion,
    const Motion& motion_rate,
    const Shape& shape) const
  {
    Shape shape_rate;
    for (int i {0}; i < N; ++i)
    {
      shape_rate.at[i] = motion.at[6 + i];
    }
    return momentum(a, motion_rate, shape) +
      (momentum(a, motion, shape.add_scaled(1.0, shape_rate)) -
        momentum(a, motion, shape.add_scaled(-1.0, shape_rate))) / 2.0;
  }

  /// dT/d shape_i, exact for the same reason.
  double shape_derivative(const int i, const Motion& motion, Shape shape) const
  {
    shape.at[i] += 1.0;
    const double above {(*this)(motion, shape)};
    shape.at[i] -= 2.0;
    return (above - (*this)(motion, shape)) / 2.0;
  }
};

/// The solution satisfies the Boltzmann-Hamel equations of the kinetic energy:
///
///   d/dt dT/dV + omega x dT/dV = F,
///   d/dt dT/domega + omega x dT/domega + V x dT/dV = T,
///   d/dt dT/deta'_i - dT/deta_i = Q_i.
///
/// Neither a shape integral nor an inertial force enters the check. That
/// dT/deta_i holds the centrifugal force (1/2) omega^T (dJ/d eta_i) omega is
/// what the third line tests.
TEST(FlexibleBodyTests, AccelerationsSatisfyLagrangesEquations)
{
  constexpr int N {5};
  Generator generator {2};
  for (int trial {0}; trial < 20; ++trial)
  {
    const EnergyOfParticles<N> energy {generator.particles<N>(8)};
    const FlexibleState<double, N> state {generator.state<N>(1.2)};
    GeneralizedForce<double, N> load;
    load.force = generator.vector(10.0);
    load.torque = generator.vector(10.0);
    generator.fill(load.generalized, 10.0);
    const FlexibleAcceleration<double, N> acceleration {
      solve(integrals_of(energy.particles), state, load)};

    const Vector velocity {state.velocity_body()};
    const Vector& omega {state.angular_velocity};
    // V = R^T x_O', so V' = a_O - omega x V.
    const Vector velocity_rate {
      subtract(acceleration.linear, cross(omega, velocity))};
    Numbers<6 + N> motion;
    Numbers<6 + N> motion_rate;
    Numbers<N> shape;
    for (int a {0}; a < 3; ++a)
    {
      motion.at[a] = velocity[a];
      motion.at[a + 3] = omega[a];
      motion_rate.at[a] = velocity_rate[a];
      motion_rate.at[a + 3] = acceleration.angular[a];
    }
    for (int i {0}; i < N; ++i)
    {
      motion.at[6 + i] = state.generalized_velocity[i];
      motion_rate.at[6 + i] = acceleration.generalized[i];
      shape.at[i] = state.generalized_displacement[i];
    }

    Vector linear;
    Vector angular;
    Vector linear_rate;
    Vector angular_rate;
    for (int a {0}; a < 3; ++a)
    {
      linear[a] = energy.momentum(a, motion, shape);
      angular[a] = energy.momentum(a + 3, motion, shape);
      linear_rate[a] = energy.momentum_rate(a, motion, motion_rate, shape);
      angular_rate[a] =
        energy.momentum_rate(a + 3, motion, motion_rate, shape);
    }
    const double tolerance {1.0e-13 * (energy(motion, shape) + 100.0)};
    const Vector force {add(linear_rate, cross(omega, linear))};
    const Vector torque {add(
      add(angular_rate, cross(omega, angular)), cross(velocity, linear))};
    EXPECT_LT(distance(force, load.force), tolerance);
    EXPECT_LT(distance(torque, load.torque), tolerance);
    for (int i {0}; i < N; ++i)
    {
      EXPECT_NEAR(
        energy.momentum_rate(6 + i, motion, motion_rate, shape) -
          energy.shape_derivative(i, motion, shape),
        load.generalized[i],
        tolerance);
    }
  }
}

//------------------------------------------------------------------------------
// Closed forms
//------------------------------------------------------------------------------

/// Free motion of a body with two equal moments of inertia, about a body point
/// far from its centre of mass and off its axis. The attitude is a constant
/// precession times a constant spin,
///
///   q(t) = exp(l |L| t / 2 J_t) q(0) exp(e_x nu t / 2),
///   nu = omega_x (1 - J_x / J_t),
///
/// with the constant angular momentum L along l, and the centre of mass flies
/// straight.
TEST(FlexibleBodyTests, ASymmetricTopPrecessesAsInClosedForm)
{
  // The centre of mass, and about it four masses across the axis and two on it.
  const Vector center {{0.9, -0.6, 0.35}};
  const double radius {0.8};
  const double half_length {1.4};
  std::vector<MassParticle<double, 1>> particles;
  for (const double side : {1.0, -1.0})
  {
    particles.push_back(rigid_particle(
      1.5, add(center, Vector {{0.0, side * radius, 0.0}})));
    particles.push_back(rigid_particle(
      1.5, add(center, Vector {{0.0, 0.0, side * radius}})));
    particles.push_back(rigid_particle(
      0.7, add(center, Vector {{side * half_length, 0.0, 0.0}})));
    particles.push_back(idle_particle(center, side));
  }
  const double axial {4.0 * 1.5 * radius * radius};
  const double transverse {
    2.0 * 1.5 * radius * radius + 2.0 * 0.7 * half_length * half_length};

  Generator generator {3};
  const Attitude start_attitude {generator.attitude()};
  const Vector omega {{0.8, 1.1, -0.5}};
  const Vector center_velocity {{0.3, -0.2, 0.6}};
  const Matrix3<double> rotation {rotation_matrix(start_attitude)};
  const auto start = FlexibleState<double, 1>::rigid(
    scale(matrix_vector_product(rotation, center), -1.0),
    subtract(
      center_velocity,
      matrix_vector_product(rotation, cross(omega, center))),
    start_attitude,
    omega);

  const auto integrals = integrals_of(particles);
  const double time {3.0};
  const auto end = fly(
    [&integrals](
      const double,
      const FlexibleState<double, 1>& state,
      FlexibleAcceleration<double, 1>& result)
    {
      return accelerations(
        integrals, state, GeneralizedForce<double, 1>::zero(), result);
    },
    start,
    time,
    3000);

  const Vector angular_momentum_vector {matrix_vector_product(
    rotation,
    Vector {{axial * omega[0], transverse * omega[1], transverse * omega[2]}})};
  const double magnitude {norm(angular_momentum_vector)};
  const double spin {omega[0] * (1.0 - axial / transverse)};
  const Attitude expected {hamilton_product(
    hamilton_product(
      quaternion_from_axis_angle(
        scale(angular_momentum_vector, 1.0 / magnitude),
        magnitude * time / transverse),
      start_attitude),
    quaternion_from_axis_angle(Vector {{1.0, 0.0, 0.0}}, spin * time))};
  double same {0.0};
  for (int i {0}; i < 4; ++i)
  {
    same += expected[i] * end.quaternion[i];
  }
  EXPECT_NEAR(std::abs(same), 1.0, 1.0e-13);
  EXPECT_LT(
    distance(
      add(
        end.position,
        matrix_vector_product(rotation_matrix(end.quaternion), center)),
      scale(center_velocity, time)),
    1.0e-11);
  EXPECT_NEAR(end.angular_velocity[0], omega[0], 1.0e-12);
  EXPECT_EQ(end.generalized_displacement[0], 0.0);
}

/// Five equal rings in a row, joined by equal springs and free at both ends,
/// with the frame riding on the first ring. The normal modes are
/// U_k = cos(j pi (k + 1/2) / n) with Omega_j = 2 sqrt(k/m) sin(j pi / 2n). The
/// motion is along one line, so it is linear at any amplitude, and the test is
/// exact.
TEST(FlexibleBodyTests, AFreeChainHasItsClosedFormFrequencies)
{
  constexpr int COUNT {5};
  constexpr int N {COUNT - 1};
  const double mass {2.5};
  const double spring {40.0};
  std::vector<MassParticle<double, N>> particles;
  double stiffness[N][N] {};
  const double damping[N][N] {};
  for (int k {0}; k < COUNT; ++k)
  {
    auto section = BeamSection<double, N>::undeformed(1.2 * k);
    if (k > 0)
    {
      section.axial[k - 1] = 1.0;
      stiffness[k - 1][k - 1] = k < N ? 2.0 * spring : spring;
    }
    if (k > 1)
    {
      stiffness[k - 1][k - 2] = -spring;
      stiffness[k - 2][k - 1] = -spring;
    }
    for (const auto& particle : section.ring_of_particles<3>(mass, 0.4))
    {
      particles.push_back(particle);
    }
  }
  const auto integrals = integrals_of(particles);
  const auto structure =
    StructuralModel<double, N>::make(stiffness, damping);

  for (int mode {1}; mode < COUNT; ++mode)
  {
    const auto shape = [mode](const int k)
    {
      return std::cos(mode * std::numbers::pi * (k + 0.5) / COUNT);
    };
    const double omega {2.0 * std::sqrt(spring / mass) *
      std::sin(mode * std::numbers::pi / (2.0 * COUNT))};
    auto state = FlexibleState<double, N>::rigid(
      zero_vector<double>(),
      zero_vector<double>(),
      identity_quaternion<double>(),
      zero_vector<double>());
    for (int k {1}; k < COUNT; ++k)
    {
      state.generalized_displacement[k - 1] = shape(k) - shape(0);
    }
    const auto acceleration =
      solve(integrals, state, structure.generalized_force(state));
    const double tolerance {2.0e-13 * spring / mass};
    EXPECT_NEAR(
      acceleration.linear[0], -omega * omega * shape(0), tolerance);
    EXPECT_NEAR(acceleration.linear[1], 0.0, tolerance);
    EXPECT_NEAR(acceleration.linear[2], 0.0, tolerance);
    EXPECT_LT(norm(acceleration.angular), tolerance);
    for (int k {1}; k < COUNT; ++k)
    {
      EXPECT_NEAR(
        acceleration.generalized[k - 1],
        -omega * omega * (shape(k) - shape(0)),
        tolerance);
    }
  }
}

/// A linear triatomic molecule whose middle mass drains. Where the outer masses
/// breathe against each other the middle one rests, so k/m does not change;
/// where they swing together against it, Omega^2 = k (1/m + 2/M) rises.
TEST(FlexibleBodyTests, DrainingShiftsOnlyTheModesThatMoveTheTank)
{
  const double outer {2.0};
  const double spring {30.0};
  const auto molecule = [outer](const double middle)
  {
    std::vector<MassParticle<double, 2>> particles;
    for (int k {-1}; k <= 1; ++k)
    {
      auto section = BeamSection<double, 2>::undeformed(k);
      if (k != 0)
      {
        section.axial[k < 0 ? 0 : 1] = 1.0;
      }
      for (const auto& particle :
        section.ring_of_particles<4>(k == 0 ? middle : outer, 0.3))
      {
        particles.push_back(particle);
      }
    }
    return integrals_of(particles);
  };
  const auto full = molecule(9.0);
  const auto empty = molecule(1.0);
  const auto structure = StructuralModel<double, 2>::make(
    {{spring, 0.0}, {0.0, spring}}, {{0.0, 0.0}, {0.0, 0.0}});
  for (const double fill : {0.0, 0.25, 1.0})
  {
    const auto integrals = empty.blend(full, fill);
    const double middle {1.0 + 8.0 * fill};
    EXPECT_NEAR(integrals.mass, 2.0 * outer + middle, 1.0e-14);
    auto state = FlexibleState<double, 2>::rigid(
      zero_vector<double>(),
      zero_vector<double>(),
      identity_quaternion<double>(),
      zero_vector<double>());
    state.generalized_displacement[0] = -0.1;
    state.generalized_displacement[1] = 0.1;
    auto acceleration =
      solve(integrals, state, structure.generalized_force(state));
    EXPECT_NEAR(acceleration.generalized[1], -spring / outer * 0.1, 1.0e-13);
    EXPECT_NEAR(acceleration.linear[0], 0.0, 1.0e-13);

    state.generalized_displacement[0] = 0.1;
    acceleration = solve(integrals, state, structure.generalized_force(state));
    EXPECT_NEAR(
      acceleration.generalized[1],
      -spring * (1.0 / outer + 2.0 / middle) * 0.1,
      1.0e-12);
  }
}

/// The lowest eigenvalue of the map from a small shape to -eta'', by inverse
/// iteration.
template <int N>
double lowest_free_frequency(
  const ShapeIntegrals<double, N>& integrals,
  const StructuralModel<double, N>& structure)
{
  // At rest eta'' = -D eta with a mass matrix that depends on eta only at
  // second order, which the difference of the two signs removes.
  const double amplitude {1.0e-5};
  double d[N][N];
  for (int j {0}; j < N; ++j)
  {
    FlexibleAcceleration<double, N> acceleration[2];
    for (int side {0}; side < 2; ++side)
    {
      auto state = FlexibleState<double, N>::rigid(
        zero_vector<double>(),
        zero_vector<double>(),
        identity_quaternion<double>(),
        zero_vector<double>());
      state.generalized_displacement[j] = side == 0 ? amplitude : -amplitude;
      acceleration[side] =
        solve(integrals, state, structure.generalized_force(state));
    }
    for (int i {0}; i < N; ++i)
    {
      d[i][j] = (acceleration[1].generalized[i] -
        acceleration[0].generalized[i]) / (2.0 * amplitude);
    }
  }
  double x[N];
  std::fill(x, x + N, 1.0);
  double eigenvalue {0.0};
  for (int iteration {0}; iteration < 60; ++iteration)
  {
    // Solve d y = x by Gaussian elimination; d is near diagonally dominant in
    // its larger eigenvalues, and partial pivoting is cheap.
    double a[N][N + 1];
    for (int i {0}; i < N; ++i)
    {
      std::copy(d[i], d[i] + N, a[i]);
      a[i][N] = x[i];
    }
    for (int j {0}; j < N; ++j)
    {
      int pivot {j};
      for (int i {j + 1}; i < N; ++i)
      {
        pivot = std::abs(a[i][j]) > std::abs(a[pivot][j]) ? i : pivot;
      }
      std::swap(a[j], a[pivot]);
      for (int i {0}; i < N; ++i)
      {
        if (i != j)
        {
          const double factor {a[i][j] / a[j][j]};
          for (int k {j}; k <= N; ++k)
          {
            a[i][k] -= factor * a[j][k];
          }
        }
      }
    }
    double largest {0.0};
    for (int i {0}; i < N; ++i)
    {
      const double y {a[i][N] / a[i][i]};
      largest = std::abs(y) > std::abs(largest) ? y : largest;
      x[i] = y;
    }
    for (double& component : x)
    {
      component /= largest;
    }
    eigenvalue = 1.0 / largest;
  }
  return std::sqrt(eigenvalue);
}

/// A uniform beam in a frame clamped to one of its ends, with the first N modes
/// of a clamped-free beam as shapes (EI = mu = length = 1).
template <int N>
double free_frequency_from_clamped_shapes()
{
  // Roots of cos(l) cosh(l) = -1 (SciPy 1.18.1, scipy.optimize.brentq).
  constexpr double root[5] {
    1.8751040687119611,
    4.694091132974175,
    7.854757438237613,
    10.995540734875469,
    14.13716839104647};
  std::vector<MassParticle<double, N>> particles;
  double modal_mass[N] {};
  double frequency[N];
  const double undamped[N] {};
  for (const auto& [xi, weight] : gauss_legendre(40))
  {
    const double x {0.5 * (1.0 + xi)};
    const double mass {0.5 * weight};
    auto section = BeamSection<double, N>::undeformed(x);
    for (int i {0}; i < N; ++i)
    {
      const double l {root[i]};
      const double sigma {(std::cosh(l) + std::cos(l)) /
        (std::sinh(l) + std::sin(l))};
      section.lateral_y[i] = std::cosh(l * x) - std::cos(l * x) -
        sigma * (std::sinh(l * x) - std::sin(l * x));
      section.slope_y[i] = l * (std::sinh(l * x) + std::sin(l * x) -
        sigma * (std::cosh(l * x) - std::cos(l * x)));
      modal_mass[i] += mass * section.lateral_y[i] * section.lateral_y[i];
      frequency[i] = l * l;
    }
    // Two threads above and below the plane of bending: they give the beam an
    // inertia about its axis and no rotary inertia against bending.
    for (const double z : {0.01, -0.01})
    {
      particles.push_back(MassParticle<double, N>::make(
        0.5 * mass, section.point(0.0, z)));
    }
  }
  return lowest_free_frequency(
    integrals_of(particles),
    StructuralModel<double, N>::from_modes(modal_mass, frequency, undamped));
}

/// Held at one end, the beam vibrates at 3.516; the equations let it go, and
/// the free-free frequency 22.3733 of cos(l) cosh(l) = 1 must emerge from
/// clamped shapes. That is only possible through S and H. The Ritz values for
/// each number of shapes are from SciPy 1.18.1 (scipy.linalg.eigh on the
/// one-dimensional energy of 1, x and the same clamped modes).
TEST(FlexibleBodyTests, AFreeBeamEmergesFromClampedShapes)
{
  const double ritz[5] {
    35.93512244284148,
    22.476623991489184,
    22.399418772636196,
    22.38171540802155,
    22.376576180035293};
  const double found[5] {
    free_frequency_from_clamped_shapes<1>(),
    free_frequency_from_clamped_shapes<2>(),
    free_frequency_from_clamped_shapes<3>(),
    free_frequency_from_clamped_shapes<4>(),
    free_frequency_from_clamped_shapes<5>()};
  const double free_free {22.37328544806};
  for (int n {0}; n < 5; ++n)
  {
    EXPECT_NEAR(found[n], ritz[n], 1.0e-6 * ritz[n]) << n + 1 << " shapes";
    EXPECT_GT(found[n], free_free);
  }
}

//------------------------------------------------------------------------------
// Slosh
//------------------------------------------------------------------------------

/// A pendulum in a tank of a pushed vehicle, in the plane, without any small
/// angle: the hull has its centre of mass at O, the thrust along its axis, and
/// a rod of length `length` pivoted on the axis at `pivot`. The tension follows
/// from the constant length of the rod.
struct PendulumInAHull
{
  double hull_mass;
  double hull_inertia;
  double pivot;
  double length;
  double bob_mass;
  double thrust;

  /// Hull x, y, angle; angle of the rod; then the rates of the four.
  using Motion = Numbers<8>;

  Motion operator()(const double, const Motion& y) const
  {
    const double c {std::cos(y.at[2])};
    const double s {std::sin(y.at[2])};
    // From the pivot to the bob, which hangs toward the tail.
    const double dx {-std::cos(y.at[3])};
    const double dy {-std::sin(y.at[3])};
    const double along {c * dx + s * dy};
    const double across {c * dy - s * dx};
    const double hull_rate {y.at[6]};
    const double rod_rate {y.at[7]};
    const double tension {
      (-thrust * along / hull_mass + hull_rate * hull_rate * pivot * along +
        length * rod_rate * rod_rate) /
      (1.0 / bob_mass + 1.0 / hull_mass +
        pivot * pivot * across * across / hull_inertia)};
    const double ax {(thrust * c + tension * dx) / hull_mass};
    const double ay {(thrust * s + tension * dy) / hull_mass};
    const double turn {pivot * tension * across / hull_inertia};
    const double pivot_ax {
      ax - turn * pivot * s - hull_rate * hull_rate * pivot * c};
    const double pivot_ay {
      ay + turn * pivot * c - hull_rate * hull_rate * pivot * s};
    return Motion {{
      y.at[4], y.at[5], y.at[6], y.at[7],
      ax, ay, turn, (dy * pivot_ax - dx * pivot_ay) / length}};
  }
};

/// The slosh spring with Lambda = 1/length moves the vehicle like the pendulum
/// (Wie, equations 9.1a-d, p. 536, is the same problem). The two differ only by
/// terms the linear model leaves out: with half the amplitude the sideways and
/// turning motion of the hull agree eight times better.
TEST(FlexibleBodyTests, TheSloshSpringIsAPendulumForSmallAmplitudes)
{
  const PendulumInAHull pendulum {8.0, 14.0, 1.5, 0.6, 2.0, 50.0};
  std::vector<MassParticle<double, 2>> particles;
  // A hull with its centre of mass at O and the given inertia about z.
  const double arm {std::sqrt(pendulum.hull_inertia / pendulum.hull_mass)};
  const auto hull = BeamSection<double, 2>::undeformed(0.0);
  for (const double side : {1.0, -1.0})
  {
    MassParticle<double, 2> particle {MassParticle<double, 2>::make(
      0.25 * pendulum.hull_mass, hull.point(0.0, 0.0))};
    particle.position = Vector {{side * arm, 0.0, side * 0.7}};
    particles.push_back(particle);
    particle.position = Vector {{side * arm, 0.0, -side * 0.7}};
    particles.push_back(particle);
  }
  const auto tank =
    BeamSection<double, 2>::undeformed(pendulum.pivot - pendulum.length);
  particles.push_back(MassParticle<double, 2>::make(
    pendulum.bob_mass, tank.slosh_point(0, 1)));
  const auto integrals = integrals_of(particles);
  const auto spring = SloshSpring<double, 2>::make(
    0, pendulum.bob_mass, 1.0 / pendulum.length, 0.0);
  const auto other_spring = SloshSpring<double, 2>::make(
    1, pendulum.bob_mass, 1.0 / pendulum.length, 0.0);
  const double axial {
    pendulum.thrust / (pendulum.hull_mass + pendulum.bob_mass)};
  const double duration {0.6};
  const int steps {600};

  double sideways_error[2];
  double turning_error[2];
  double sideways[2];
  for (int level {0}; level < 2; ++level)
  {
    const double angle {level == 0 ? 0.1 : 0.05};
    Numbers<8> motion {{0.0, 0.0, 0.0, angle, 0.0, 0.0, 0.0, 0.0}};
    for (int n {0}; n < steps; ++n)
    {
      motion = runge_kutta_4_step_state(
        pendulum, 0.0, motion, duration / steps);
    }

    auto start = FlexibleState<double, 2>::rigid(
      zero_vector<double>(),
      zero_vector<double>(),
      identity_quaternion<double>(),
      zero_vector<double>());
    start.generalized_displacement[0] = -pendulum.length * std::sin(angle);
    const auto end = fly(
      [&](
        const double,
        const FlexibleState<double, 2>& state,
        FlexibleAcceleration<double, 2>& result)
      {
        const auto load = GeneralizedForce<double, 2>::point_force(
          Vector {{pendulum.thrust, 0.0, 0.0}},
          BeamSection<double, 2>::undeformed(-1.0).point(0.0, 0.0),
          state)
          .add(spring.generalized_force(state, axial))
          .add(other_spring.generalized_force(state, axial));
        return accelerations(integrals, state, load, result);
      },
      start,
      duration,
      steps);
    const double hull_angle {
      2.0 * std::atan2(end.quaternion[3], end.quaternion[0])};
    sideways[level] = end.position[1];
    sideways_error[level] = std::abs(end.position[1] - motion.at[1]);
    turning_error[level] = std::abs(hull_angle - motion.at[2]);
    EXPECT_GT(std::abs(motion.at[2]), 0.05 * angle);
  }
  EXPECT_GT(std::abs(sideways[0]), 1.0e-3);
  EXPECT_LT(sideways_error[0], 0.02 * std::abs(sideways[0]));
  EXPECT_NEAR(sideways_error[0] / sideways_error[1], 8.0, 0.8);
  EXPECT_NEAR(turning_error[0] / turning_error[1], 8.0, 0.8);
}

//------------------------------------------------------------------------------
// Variable mass
//------------------------------------------------------------------------------

/// A vehicle together with the momentum of everything it has let go, and the
/// angular momentum of that about the inertial origin.
template <int N>
struct RocketAndExhaust
{
  FlexibleState<double, N> vehicle;
  Vector momentum;
  Vector angular_momentum;

  RocketAndExhaust add_scaled(
    const double factor,
    const RocketAndExhaust& direction) const
  {
    return RocketAndExhaust {
      vehicle.add_scaled(factor, direction.vehicle),
      Algebra::FixedSize::add_scaled(momentum, factor, direction.momentum),
      Algebra::FixedSize::add_scaled(
        angular_momentum, factor, direction.angular_momentum)};
  }
};

/// A bending vehicle that burns. One particle is the tank; its propellant runs
/// through a bend to the exit and leaves with a constant velocity relative to
/// the structure. Nothing acts from outside.
struct BurningVehicle
{
  static constexpr int N {2};

  std::vector<MassParticle<double, N>> dry;
  MassParticle<double, N> propellant;
  BodyPoint<double, N> bend;
  BodyPoint<double, N> exit;
  StructuralModel<double, N> structure;
  /// Velocity of the exhaust relative to the structure, body components.
  Vector exhaust_velocity;
  double mass_flow;
  bool uses_feed_line;

  ShapeIntegrals<double, N> integrals(const double time) const
  {
    auto sum = integrals_of(dry);
    MassParticle<double, N> rest {propellant};
    rest.mass = propellant.mass - mass_flow * time;
    sum.add_particle(rest);
    return sum;
  }

  GeneralizedForce<double, N> internal_flow(
    const FlexibleState<double, N>& state) const
  {
    using Run = FeedLineSegment<double, N>;
    if (uses_feed_line)
    {
      return Run::make(mass_flow, propellant.point(), bend)
        .generalized_force(state)
        .add(Run::make(mass_flow, bend, exit).generalized_force(state));
    }
    MassParticle<double, N> drain {propellant};
    drain.mass = -mass_flow;
    auto flow = InternalFlow<double>::zero().add_drain(
      ShapeIntegrals<double, N>::from_particles(&drain, 1),
      state.generalized_displacement);
    if (!flow.add_exhaust(
      mass_flow,
      exit.displaced_position(state.generalized_displacement),
      flow))
    {
      throw std::runtime_error {"an exhaust was refused"};
    }
    return flow.generalized_force(state);
  }

  RocketAndExhaust<N> rate(
    const double time,
    const RocketAndExhaust<N>& all) const
  {
    const auto& state = all.vehicle;
    const auto load = GeneralizedForce<double, N>::point_force(
      scale(exhaust_velocity, -mass_flow), exit, state)
      .add(structure.generalized_force(state))
      .add(internal_flow(state));
    const Vector released {scale(
      add(
        exit.inertial_velocity(state),
        matrix_vector_product(
          rotation_matrix(state.quaternion), exhaust_velocity)),
      mass_flow)};
    return RocketAndExhaust<N> {
      state_derivative(state, solve(integrals(time), state, load)),
      released,
      cross(exit.inertial_position(state), released)};
  }

  /// Momentum and angular momentum of vehicle, stream and exhaust. A straight
  /// run from a to b carries the momentum mdot (b - a) relative to O and the
  /// angular momentum mdot a x b about it.
  std::array<Vector, 2> total(
    const double time,
    const RocketAndExhaust<N>& all) const
  {
    const auto& state = all.vehicle;
    const auto mass = integrals(time);
    const Matrix3<double> rotation {rotation_matrix(state.quaternion)};
    const Vector start {
      propellant.point().displaced_position(state.generalized_displacement)};
    const Vector middle {uses_feed_line ?
      bend.displaced_position(state.generalized_displacement) :
      scale(start, 0.5)};
    const Vector end {exit.displaced_position(state.generalized_displacement)};
    const Vector stream {matrix_vector_product(
      rotation, scale(subtract(end, start), mass_flow))};
    const Vector stream_moment {matrix_vector_product(
      rotation,
      scale(add(cross(start, middle), cross(middle, end)), mass_flow))};
    return {
      add(add(linear_momentum(mass, state), stream), all.momentum),
      add(
        add(angular_momentum(mass, state), all.angular_momentum),
        add(cross(state.position, stream), stream_moment))};
  }

  /// Largest change of the two totals over a flight, relative to the momentum
  /// and angular momentum that went into the exhaust.
  double drift(const double duration, const int steps) const
  {
    Generator generator {5};
    RocketAndExhaust<N> all;
    all.vehicle = generator.state<N>(0.8);
    all.vehicle.generalized_displacement[0] = 0.15;
    all.vehicle.generalized_displacement[1] = -0.1;
    all.momentum = zero_vector<double>();
    all.angular_momentum = zero_vector<double>();
    const auto before = total(0.0, all);
    const auto derivative = [this](
      const double t,
      const RocketAndExhaust<N>& y)
    {
      return rate(t, y);
    };
    const double step {duration / steps};
    for (int n {0}; n < steps; ++n)
    {
      all = runge_kutta_4_step_state(derivative, n * step, all, step);
      all.vehicle = all.vehicle.with_unit_quaternion();
    }
    const auto after = total(duration, all);
    return std::max(
      distance(after[0], before[0]) / norm(all.momentum),
      distance(after[1], before[1]) / norm(all.angular_momentum));
  }
};

BurningVehicle burning_vehicle()
{
  Generator generator {4};
  BurningVehicle rocket;
  rocket.dry = generator.particles<2>(6);
  const auto points = generator.particles<2>(3);
  rocket.propellant = points[0];
  rocket.propellant.mass = 9.0;
  rocket.propellant.position = Vector {{1.6, 0.2, -0.3}};
  rocket.bend = points[1].point();
  rocket.exit = points[2].point();
  rocket.exit.position = Vector {{-1.9, 0.3, 0.1}};
  rocket.structure = StructuralModel<double, 2>::make(
    {{60.0, 5.0}, {5.0, 40.0}}, {{0.6, 0.1}, {0.1, 0.4}});
  rocket.exhaust_velocity = Vector {{-12.0, 1.5, -1.0}};
  rocket.mass_flow = 4.0;
  rocket.uses_feed_line = true;
  return rocket;
}

/// A rocket and all it has thrown out are a closed system: whatever it does,
/// their momentum and angular momentum together stay. The vehicle tumbles,
/// bends, and burns 8 of its 21 kg through a line with a bend. The loads are
/// the thrust and (25).
TEST(FlexibleBodyTests, ARocketAndItsExhaustKeepTheirMomentum)
{
  const BurningVehicle rocket {burning_vehicle()};
  const double coarse {rocket.drift(2.0, 200)};
  const double fine {rocket.drift(2.0, 400)};
  EXPECT_LT(fine, 1.0e-8);
  EXPECT_NEAR(coarse / fine, 16.0, 3.5);
}

/// The same with (22), which knows no path. It is right when the hull is rigid
/// where the propellant runs and the stream has no angular momentum about O:
/// here the tank, O and the exit are in line.
TEST(FlexibleBodyTests, DrainAndExhaustTermsCloseTheMomentumOfARigidHull)
{
  BurningVehicle rocket {burning_vehicle()};
  rocket.uses_feed_line = false;
  const Vector axis {{0.8, -0.36, 0.48}};
  rocket.propellant.position = scale(axis, 1.7);
  rocket.exit.position = scale(axis, -1.2);
  for (int i {0}; i < 2; ++i)
  {
    rocket.propellant.mode_shapes[i] = zero_vector<double>();
    rocket.exit.mode_shapes[i] = zero_vector<double>();
  }
  const double coarse {rocket.drift(2.0, 200)};
  const double fine {rocket.drift(2.0, 400)};
  EXPECT_LT(fine, 1.0e-8);
  EXPECT_NEAR(coarse / fine, 16.0, 3.5);
}

/// A rocket that tumbles end over end while it spins about its axis. The hull
/// has the mass m_d, the transverse inertia J_d and its centre at O; the
/// propellant u is a point at a, the exit is at e. With J_c the transverse
/// inertia about the common centre of mass at c, jet damping says
/// d ln omega / du = [(e - c)^2 - (a - c)^2] / J_c, which is
///
///   (e - a) [(e + a) m_d + (e - a) u] / [J_d m_d + (J_d + m_d a^2) u]
///
/// and has an elementary integral. The spin stays. Along the axis the velocity
/// follows the rocket equation when nothing turns.
TEST(FlexibleBodyTests, JetDampingAndRocketEquationInClosedForm)
{
  const double hull_mass {3.0};
  const double radius {0.5};
  const double half_length {1.1};
  const double tank {0.9};
  const double exit {-1.3};
  const double speed {25.0};
  const double full {5.0};
  const double mass_flow {1.8};
  const double duration {2.0};
  std::vector<MassParticle<double, 1>> hull;
  const double corner {hull_mass / 9.0};
  for (const double side : {1.0, -1.0})
  {
    for (int k {0}; k < 4; ++k)
    {
      const double turn {std::numbers::pi * k / 2.0};
      hull.push_back(rigid_particle(corner, Vector {{
        side * half_length,
        radius * std::cos(turn),
        radius * std::sin(turn)}}));
    }
    hull.push_back(idle_particle(zero_vector<double>(), side));
    hull.back().mass = 0.5 * corner;
  }
  const double transverse {8.0 * corner *
    (half_length * half_length + radius * radius / 2.0)};
  const auto dry = integrals_of(hull);
  ASSERT_NEAR(dry.mass, hull_mass, 1.0e-14);
  ASSERT_NEAR(dry.inertia[1][1], transverse, 1.0e-14);

  const auto motion = [&](
    const double time,
    const FlexibleState<double, 1>& state,
    FlexibleAcceleration<double, 1>& result)
  {
    auto integrals = dry;
    integrals.add_particle(rigid_particle(
      full - mass_flow * time, Vector {{tank, 0.0, 0.0}}));
    const auto drain = rigid_particle(-mass_flow, Vector {{tank, 0.0, 0.0}});
    auto flow = InternalFlow<double>::zero().add_drain(
      ShapeIntegrals<double, 1>::from_particles(&drain, 1),
      state.generalized_displacement);
    const Vector place {{exit, 0.0, 0.0}};
    if (!flow.add_exhaust(mass_flow, place, flow) || flow.net_mass_rate != 0.0)
    {
      return false;
    }
    const auto load = GeneralizedForce<double, 1>::point_force(
      Vector {{mass_flow * speed, 0.0, 0.0}},
      rigid_particle(0.0, place).point(),
      state).add(flow.generalized_force(state));
    return accelerations(integrals, state, load, result);
  };

  const Vector omega {{0.7, 0.4, -0.3}};
  const auto tumbled = fly(
    motion,
    FlexibleState<double, 1>::rigid(
      zero_vector<double>(),
      zero_vector<double>(),
      identity_quaternion<double>(),
      omega),
    duration,
    2000);
  const double rest {full - mass_flow * duration};
  const double a {(exit - tank) * (exit + tank) * hull_mass};
  const double b {(exit - tank) * (exit - tank)};
  const double c {transverse * hull_mass};
  const double d {transverse + hull_mass * tank * tank};
  const double logarithm {b / d * (rest - full) +
    (a / d - b * c / (d * d)) * std::log((c + d * rest) / (c + d * full))};
  const double before {std::hypot(omega[1], omega[2])};
  const double after {std::hypot(
    tumbled.angular_velocity[1], tumbled.angular_velocity[2])};
  EXPECT_LT(logarithm, -0.1) << "the test must damp something";
  EXPECT_NEAR(after / before, std::exp(logarithm), 1.0e-11);
  EXPECT_NEAR(tumbled.angular_velocity[0], omega[0], 1.0e-13);

  const auto straight = fly(
    motion,
    FlexibleState<double, 1>::rigid(
      zero_vector<double>(),
      zero_vector<double>(),
      identity_quaternion<double>(),
      zero_vector<double>()),
    duration,
    2000);
  EXPECT_NEAR(
    straight.velocity[0],
    speed * std::log((hull_mass + full) / (hull_mass + rest)),
    1.0e-10);
}

/// The gas in the port of a solid motor enters at the burning wall r = R and
/// runs to the exit plane x = L with w = g (2x, -y, -z), a steady flow without
/// sources inside. Its Coriolis force on the vehicle is -2 int rho w' dV with
/// w' = omega x w, and its moment -2 int rho p x w' dV. (22) must give both
/// from the mass that leaves the wall and the mass that passes the exit alone.
TEST(FlexibleBodyTests, DrainAndExhaustTermsAreTheCoriolisForceOfAFlow)
{
  const double density {1.7};
  const double g {0.9};
  const double radius {0.6};
  const double length {2.3};
  const Vector omega {{0.7, -1.1, 0.4}};
  const auto rule = gauss_legendre(6);
  constexpr int AROUND {8};

  Vector force {zero_vector<double>()};
  Vector torque {zero_vector<double>()};
  auto drain = ShapeIntegrals<double, 1>::zero();
  const double wall_flow {
    density * g * radius * 2.0 * std::numbers::pi * radius * length};
  for (const auto& [xi, x_weight] : rule)
  {
    const double x {0.5 * length * (1.0 + xi)};
    for (int k {0}; k < AROUND; ++k)
    {
      const double angle {2.0 * std::numbers::pi * k / AROUND};
      const Vector outward {{0.0, std::cos(angle), std::sin(angle)}};
      for (const auto& [rho, r_weight] : rule)
      {
        const double r {0.5 * radius * (1.0 + rho)};
        const double volume {0.5 * length * x_weight *
          0.5 * radius * r_weight * r * 2.0 * std::numbers::pi / AROUND};
        const Vector place {add(Vector {{x, 0.0, 0.0}}, scale(outward, r))};
        const Vector w {{2.0 * g * x, -g * place[1], -g * place[2]}};
        const Vector coriolis {
          scale(cross(omega, w), -2.0 * density * volume)};
        force = add(force, coriolis);
        torque = add(torque, cross(place, coriolis));
      }
      drain.add_particle(rigid_particle(
        -wall_flow * 0.5 * x_weight / AROUND,
        add(Vector {{x, 0.0, 0.0}}, scale(outward, radius))));
    }
  }

  const double at_rest[1] {0.0};
  auto flow = InternalFlow<double>::zero().add_drain(drain, at_rest);
  // The stream fills the exit evenly, so a ring at R / sqrt 2 stands for it.
  for (int k {0}; k < 4; ++k)
  {
    const double angle {std::numbers::pi * k / 2.0};
    const double r {radius / std::numbers::sqrt2};
    ASSERT_TRUE(flow.add_exhaust(
      wall_flow / 4.0,
      Vector {{length, r * std::cos(angle), r * std::sin(angle)}},
      flow));
  }
  EXPECT_NEAR(flow.net_mass_rate, 0.0, 1.0e-14);
  const auto load = flow.generalized_force(FlexibleState<double, 1>::rigid(
    zero_vector<double>(),
    zero_vector<double>(),
    identity_quaternion<double>(),
    omega));
  EXPECT_GT(norm(torque), 1.0);
  EXPECT_LT(distance(load.force, force), 1.0e-13 * norm(force));
  EXPECT_LT(distance(load.torque, torque), 1.0e-13 * norm(torque));
  EXPECT_EQ(load.generalized[0], 0.0);
}

//------------------------------------------------------------------------------
// Separation
//------------------------------------------------------------------------------

/// Six particles held by springs fly as one vehicle with twelve shapes. Then
/// all springs between the first three and the last three break, and each half
/// flies on as a vehicle of three particles with three shapes, in a frame of
/// its own that is turned against that of the parent. Both halves can take
/// every configuration, so all six particles must follow Newton's law through
/// the cut.
TEST(FlexibleBodyTests, PartsFlyOnAsNewtonsLawTellsTheirParticles)
{
  constexpr int COUNT {6};
  constexpr int N {12};
  const std::array<Vector, COUNT> place {
    Vector {{0.0, 0.0, 0.0}},
    Vector {{1.2, 0.0, 0.0}},
    Vector {{0.5, 1.0, 0.0}},
    Vector {{2.4, 0.3, 0.7}},
    Vector {{3.1, -0.6, 0.2}},
    Vector {{2.7, 0.8, -0.9}}};
  Generator generator {6};
  Cluster<COUNT> cluster {random_cluster<COUNT>(generator, place)};
  const auto particles = complete_vehicle<COUNT>(cluster.mass, place);
  FlexibleState<double, N> start {generator.state<N>(0.4)};
  generator.fill(start.generalized_displacement, 0.05);
  const double duration {1.0};
  const auto joined = fly(
    motion_of_cluster<COUNT>(cluster, particles), start, duration, 1000);
  auto newton = cluster.newton(
    motion_of_particles<COUNT>(particles, start), duration, 4000);
  EXPECT_LT(
    distance(motion_of_particles<COUNT>(particles, joined), newton), 1.0e-9);

  for (int k {0}; k < COUNT; ++k)
  {
    for (int l {0}; l < COUNT; ++l)
    {
      cluster.stiffness[k][l] = (k < 3) == (l < 3) ? cluster.stiffness[k][l] :
        0.0;
    }
  }
  newton = cluster.newton(newton, duration, 4000);

  for (std::size_t part {0}; part < 2; ++part)
  {
    const std::size_t first {3 * part};
    // The frame of the part: its first particle, the second on the x axis, the
    // third in the plane z = 0, from the undeformed places.
    const Vector origin {place[first]};
    Vector x_axis {subtract(place[first + 1], origin)};
    x_axis = scale(x_axis, 1.0 / norm(x_axis));
    Vector y_axis {subtract(place[first + 2], origin)};
    y_axis = add_scaled(y_axis, -dot(y_axis, x_axis), x_axis);
    y_axis = scale(y_axis, 1.0 / norm(y_axis));
    Cluster<3> half;
    std::array<Vector, 3> own_place;
    for (std::size_t k {0}; k < 3; ++k)
    {
      const Vector from_origin {subtract(place[first + k], origin)};
      own_place[k] = Vector {{
        dot(from_origin, x_axis), dot(from_origin, y_axis), 0.0}};
      half.mass[k] = cluster.mass[first + k];
      half.push[k] = cluster.push[first + k];
      for (std::size_t l {0}; l < 3; ++l)
      {
        half.stiffness[k][l] = cluster.stiffness[first + k][first + l];
        half.length[k][l] = cluster.length[first + k][first + l];
      }
    }
    const auto own_particles = complete_vehicle<3>(half.mass, own_place);
    FlexibleState<double, 3> state;
    ASSERT_EQ(
      separated_state(
        joined, particles.data() + first, 3, own_particles.data(), 3, state),
      FlexibleBodyError::None);
    const auto end = fly(
      motion_of_cluster<3>(half, own_particles), state, duration, 1000);
    for (std::size_t k {0}; k < 3; ++k)
    {
      const BodyPoint<double, 3> point {own_particles[k].point()};
      const std::size_t j {3 * (first + k)};
      EXPECT_LT(
        distance(
          point.inertial_position(end),
          Vector {{newton.at[j], newton.at[j + 1], newton.at[j + 2]}}),
        1.0e-9);
      const std::size_t i {3 * COUNT + j};
      EXPECT_LT(
        distance(
          point.inertial_velocity(end),
          Vector {{newton.at[i], newton.at[i + 1], newton.at[i + 2]}}),
        1.0e-9);
    }
  }
}

/// A part that is a rigid body cannot follow the motion its particles had. It
/// still has their momentum and angular momentum, in orbit as on the ground,
/// and where it starts and how it turns does not depend on where it is.
TEST(FlexibleBodyTests, ARigidPartKeepsMomentumAndForgetsTheRest)
{
  Generator generator {7};
  for (int trial {0}; trial < 20; ++trial)
  {
    const auto particles = generator.particles<3>(7);
    FlexibleState<double, 3> parent {generator.state<3>(0.6)};
    generator.fill(parent.generalized_displacement, 0.3);
    std::vector<MassParticle<double, 1>> part;
    const Vector origin {generator.vector(1.0)};
    for (const auto& particle : particles)
    {
      MassParticle<double, 1> own {rigid_particle(
        particle.mass, subtract(particle.position, origin))};
      own.mode_shapes[0] = generator.vector(0.2);
      part.push_back(own);
    }
    const auto before = integrals_of(particles);
    const auto after = integrals_of(part);
    FlexibleState<double, 1> state;
    ASSERT_EQ(
      separated_state(parent, particles.data(), 7, part.data(), 7, state),
      FlexibleBodyError::None);
    const Vector p {linear_momentum(before, parent)};
    const Vector l {angular_momentum(before, parent)};
    EXPECT_LT(distance(linear_momentum(after, state), p), 1.0e-13 * norm(p));
    EXPECT_LT(distance(angular_momentum(after, state), l), 1.0e-13 * norm(l));

    FlexibleState<double, 3> in_orbit {parent};
    in_orbit.position = Vector {{4.0e6, -5.0e6, 1.0e6}};
    in_orbit.velocity = Vector {{5.0e3, 4.0e3, -4.5e3}};
    FlexibleState<double, 1> orbiting;
    ASSERT_EQ(
      separated_state(in_orbit, particles.data(), 7, part.data(), 7, orbiting),
      FlexibleBodyError::None);
    EXPECT_LT(
      distance(orbiting.angular_velocity, state.angular_velocity), 1.0e-14);
    EXPECT_NEAR(
      orbiting.generalized_velocity[0], state.generalized_velocity[0], 1.0e-14);
    EXPECT_LT(
      distance(
        subtract(orbiting.position, in_orbit.position),
        subtract(state.position, parent.position)),
      2.0e-9);
  }
}

TEST(FlexibleBodyTests, SeparationNamesWhatIsWrong)
{
  Generator generator {8};
  const auto particles = generator.particles<1>(5);
  const auto parent = generator.state<1>(0.2);
  FlexibleState<double, 1> result {parent};
  const auto separate = [&](
    const FlexibleState<double, 1>& whole,
    const std::vector<MassParticle<double, 1>>& before,
    const std::vector<MassParticle<double, 1>>& after)
  {
    const FlexibleBodyError error {separated_state(
      whole,
      before.data(),
      static_cast<int>(before.size()),
      after.data(),
      static_cast<int>(after.size()),
      result)};
    EXPECT_EQ(distance(result, parent), 0.0) << "a refusal writes nothing";
    return error;
  };
  auto fewer = particles;
  fewer.pop_back();
  EXPECT_EQ(
    separate(parent, particles, fewer),
    FlexibleBodyError::ParticleCountMismatch);
  EXPECT_EQ(separate(parent, {}, {}), FlexibleBodyError::ParticleCountMismatch);
  auto heavier = particles;
  heavier[2].mass *= 1.01;
  EXPECT_EQ(
    separate(parent, particles, heavier),
    FlexibleBodyError::ParticleMassMismatch);
  auto negative = particles;
  negative[1].mass = -1.0;
  EXPECT_EQ(
    separate(parent, negative, negative), FlexibleBodyError::NegativeMass);
  EXPECT_EQ(
    separate(parent, negative, particles), FlexibleBodyError::NegativeMass);
  auto odd = particles;
  odd[0].mass = NOT_A_NUMBER;
  EXPECT_EQ(separate(parent, odd, odd), FlexibleBodyError::NonFiniteInput);
  auto broken = particles;
  broken[3].mode_shapes[0][1] = NOT_A_NUMBER;
  EXPECT_EQ(
    separate(parent, broken, particles), FlexibleBodyError::NonFiniteInput);
  EXPECT_EQ(
    separate(parent, particles, broken), FlexibleBodyError::NonFiniteInput);
  auto lost = parent;
  lost.position[0] = INFINITE;
  EXPECT_EQ(
    separate(lost, particles, particles), FlexibleBodyError::NonFiniteInput);
  // A shape that is a turn about the z axis, no mass at all, and one point.
  auto turning = particles;
  auto weightless = particles;
  auto together = particles;
  for (std::size_t k {0}; k < particles.size(); ++k)
  {
    turning[k].mode_shapes[0] =
      cross(Vector {{0.0, 0.0, 1.0}}, particles[k].position);
    weightless[k].mass = 0.0;
    together[k].position = particles[0].position;
  }
  EXPECT_EQ(
    separate(parent, particles, turning),
    FlexibleBodyError::SingularMassMatrix);
  EXPECT_EQ(
    separate(parent, weightless, weightless),
    FlexibleBodyError::SingularMassMatrix);
  EXPECT_NE(separate(parent, particles, together), FlexibleBodyError::None);
}

//------------------------------------------------------------------------------
// Symmetries of space and time
//------------------------------------------------------------------------------

/// In a uniform field everything falls together: the motion is that without
/// gravity plus the parabola of a dropped stone, for the shape as well.
TEST(FlexibleBodyTests, UniformGravityAddsAParabolaAndNothingElse)
{
  constexpr int N {3};
  Generator generator {9};
  const auto integrals = integrals_of(generator.particles<N>(7));
  const auto structure = StructuralModel<double, N>::make(
    {{20.0, 2.0, 0.0}, {2.0, 15.0, 1.0}, {0.0, 1.0, 25.0}},
    {{0.2, 0.0, 0.0}, {0.0, 0.1, 0.0}, {0.0, 0.0, 0.3}});
  const FlexibleState<double, N> start {generator.state<N>(0.8)};
  const Vector gravity {{1.5, -7.0, 4.0}};
  const double duration {1.5};
  const auto flown = [&](const Vector& field)
  {
    return fly(
      [&](
        const double,
        const FlexibleState<double, N>& state,
        FlexibleAcceleration<double, N>& result)
      {
        const auto load = structure.generalized_force(state).add(
          GeneralizedForce<double, N>::uniform_gravity(
            integrals, state, field));
        return accelerations(integrals, state, load, result);
      },
      start,
      duration,
      1500);
  };
  auto expected = flown(zero_vector<double>());
  expected.position =
    add_scaled(expected.position, 0.5 * duration * duration, gravity);
  expected.velocity = add_scaled(expected.velocity, duration, gravity);
  EXPECT_LT(distance(flown(gravity), expected), 1.0e-9);
}

/// Without friction the film runs backward: turn all velocities round and the
/// vehicle finds its way home.
TEST(FlexibleBodyTests, FrictionlessMotionRunsBackward)
{
  constexpr int N {2};
  Generator generator {10};
  const auto integrals = integrals_of(generator.particles<N>(6));
  const auto structure = StructuralModel<double, N>::make(
    {{20.0, 2.0}, {2.0, 15.0}}, {{0.0, 0.0}, {0.0, 0.0}});
  const auto motion = [&](
    const double,
    const FlexibleState<double, N>& state,
    FlexibleAcceleration<double, N>& result)
  {
    return accelerations(
      integrals, state, structure.generalized_force(state), result);
  };
  const auto turned_round = [](FlexibleState<double, N> state)
  {
    state.velocity = scale(state.velocity, -1.0);
    state.angular_velocity = scale(state.angular_velocity, -1.0);
    for (double& rate : state.generalized_velocity)
    {
      rate = -rate;
    }
    return state;
  };
  const FlexibleState<double, N> start {generator.state<N>(1.0)};
  const auto there = fly(motion, start, 2.0, 2000);
  const auto back = turned_round(fly(motion, turned_round(there), 2.0, 2000));
  EXPECT_GT(distance(there, start), 1.0);
  EXPECT_LT(distance(back, start), 1.0e-9);
}

/// A thousand times the mass under a thousand times the load moves the same.
TEST(FlexibleBodyTests, AccelerationsDependOnLoadPerMass)
{
  Generator generator {11};
  const auto integrals = integrals_of(generator.particles<4>(8));
  const auto state = generator.state<4>(1.0);
  GeneralizedForce<double, 4> load;
  load.force = generator.vector(5.0);
  load.torque = generator.vector(5.0);
  generator.fill(load.generalized, 5.0);
  const auto light = solve(integrals, state, load);
  GeneralizedForce<double, 4> heavier_load {load};
  for (int i {0}; i < 9; ++i)
  {
    heavier_load = heavier_load.add(load);
  }
  const auto heavy = solve(integrals.scale(10.0), state, heavier_load);
  EXPECT_LT(distance(light.linear, heavy.linear), 1.0e-13);
  EXPECT_LT(distance(light.angular, heavy.angular), 1.0e-13);
  for (int i {0}; i < 4; ++i)
  {
    EXPECT_NEAR(light.generalized[i], heavy.generalized[i], 1.0e-13);
  }
}

/// (14), and with it the signs of the energies: over a flight with every
/// passive load the kinetic, strain, spring and gravitational energy fall by
/// what the dampers took.
TEST(FlexibleBodyTests, DampersTakeTheEnergyThatIsMissing)
{
  constexpr int N {3};
  Generator generator {12};
  const auto integrals = integrals_of(generator.particles<N>(7));
  const auto structure = StructuralModel<double, N>::make(
    {{20.0, 2.0, 0.0}, {2.0, 15.0, 0.0}, {0.0, 0.0, 0.0}},
    {{0.4, 0.1, 0.0}, {0.1, 0.3, 0.0}, {0.0, 0.0, 0.0}});
  const auto spring = SloshSpring<double, N>::make(2, 3.0, 0.8, 0.05);
  const double axial {6.0};
  const Vector gravity {{0.5, -2.0, 1.0}};
  FlexibleState<double, N> state {generator.state<N>(0.8)};
  const auto energy = [&](const FlexibleState<double, N>& y)
  {
    return kinetic_energy(integrals, y) + structure.strain_energy(y) +
      spring.potential_energy(y, axial) +
      gravitational_energy(integrals, y, gravity);
  };
  const auto dissipation = [&](const FlexibleState<double, N>& y)
  {
    const double rate {y.generalized_velocity[2]};
    return structure.dissipated_power(y) +
      2.0 * 0.05 * 3.0 * spring.frequency(axial) * rate * rate;
  };
  const auto motion = [&](
    const double,
    const FlexibleState<double, N>& y,
    FlexibleAcceleration<double, N>& result)
  {
    return accelerations(
      integrals,
      y,
      structure.generalized_force(y)
        .add(spring.generalized_force(y, axial))
        .add(GeneralizedForce<double, N>::uniform_gravity(
          integrals, y, gravity)),
      result);
  };
  const double before {energy(state)};
  double taken {0.0};
  const double step {1.0e-3};
  for (int n {0}; n < 1000; ++n)
  {
    // Simpson's rule over two half steps.
    taken += step / 6.0 * dissipation(state);
    ASSERT_TRUE(runge_kutta_4_step(motion, 0.0, state, step / 2.0, state));
    taken += step * 4.0 / 6.0 * dissipation(state);
    ASSERT_TRUE(runge_kutta_4_step(motion, 0.0, state, step / 2.0, state));
    taken += step / 6.0 * dissipation(state);
  }
  EXPECT_GT(taken, 0.1);
  EXPECT_NEAR(before - energy(state), taken, 1.0e-9);
}

//------------------------------------------------------------------------------
// Refusals and precision
//------------------------------------------------------------------------------

/// A shape that repeats a rigid motion, a coordinate that moves no mass, mass
/// on one line, and input that is not a number: no answer, and the place for it
/// is left alone.
TEST(FlexibleBodyTests, NoAnswerIsGivenWhereThereIsNone)
{
  Generator generator {13};
  const auto particles = generator.particles<2>(6);
  auto state = generator.state<2>(0.5);
  state.generalized_displacement[0] = 0.0;
  state.generalized_displacement[1] = 0.0;
  GeneralizedForce<double, 2> load;
  load.force = generator.vector(3.0);
  load.torque = generator.vector(3.0);
  generator.fill(load.generalized, 3.0);
  const auto is_refused = [](
    const std::vector<MassParticle<double, 2>>& vehicle,
    const FlexibleState<double, 2>& y,
    const GeneralizedForce<double, 2>& push)
  {
    FlexibleAcceleration<double, 2> result;
    result.linear = Vector {{1.0, 2.0, 3.0}};
    result.angular = Vector {{4.0, 5.0, 6.0}};
    result.generalized[0] = 7.0;
    result.generalized[1] = 8.0;
    if (accelerations(integrals_of(vehicle), y, push, result))
    {
      return false;
    }
    EXPECT_EQ(result.linear[2], 3.0);
    EXPECT_EQ(result.angular[0], 4.0);
    EXPECT_EQ(result.generalized[1], 8.0);
    return true;
  };
  EXPECT_FALSE(is_refused(particles, state, load));

  const Vector axis {{0.6, 0.0, 0.8}};
  auto sliding = particles;
  auto turning = particles;
  auto still = particles;
  auto doubled = particles;
  auto on_a_line = particles;
  for (std::size_t k {0}; k < particles.size(); ++k)
  {
    sliding[k].mode_shapes[1] = axis;
    turning[k].mode_shapes[0] = add(axis, cross(axis, particles[k].position));
    still[k].mode_shapes[1] = zero_vector<double>();
    doubled[k].mode_shapes[1] = scale(particles[k].mode_shapes[0], -2.0);
    on_a_line[k].position = scale(axis, static_cast<double>(k));
    on_a_line[k].mode_shapes[0] = scale(axis, static_cast<double>(k * k));
    on_a_line[k].mode_shapes[1] = scale(axis, static_cast<double>(k * k * k));
  }
  EXPECT_TRUE(is_refused(sliding, state, load));
  EXPECT_TRUE(is_refused(turning, state, load));
  EXPECT_TRUE(is_refused(still, state, load));
  EXPECT_TRUE(is_refused(doubled, state, load));
  EXPECT_TRUE(is_refused(on_a_line, state, load));
  EXPECT_TRUE(is_refused({}, state, load));

  for (const double bad : {NOT_A_NUMBER, INFINITE})
  {
    auto broken = state;
    broken.angular_velocity[1] = bad;
    EXPECT_TRUE(is_refused(particles, broken, load));
    broken = state;
    broken.generalized_velocity[0] = bad;
    EXPECT_TRUE(is_refused(particles, broken, load));
    auto push = load;
    push.torque[2] = bad;
    EXPECT_TRUE(is_refused(particles, state, push));
    auto odd = particles;
    odd[2].mass = bad;
    EXPECT_TRUE(is_refused(odd, state, load));

    // The accelerations do not look at the attitude, so the step has to.
    const auto motion = [integrals = integrals_of(particles), &load](
      const double,
      const FlexibleState<double, 2>& y,
      FlexibleAcceleration<double, 2>& result)
    {
      return accelerations(integrals, y, load, result);
    };
    broken = state;
    broken.quaternion[3] = bad;
    auto next = state;
    EXPECT_FALSE(runge_kutta_4_step(motion, 0.0, broken, 1.0e-3, next));
    EXPECT_FALSE(runge_kutta_4_step(motion, 0.0, state, bad, next));
    EXPECT_EQ(distance(next, state), 0.0);
    EXPECT_TRUE(runge_kutta_4_step(motion, 0.0, state, 1.0e-3, next));
    EXPECT_GT(distance(next, state), 0.0);
  }

  // One stage without an answer spoils the step.
  int calls {0};
  auto next = state;
  EXPECT_FALSE(runge_kutta_4_step(
    [&](
      const double,
      const FlexibleState<double, 2>& y,
      FlexibleAcceleration<double, 2>& result)
    {
      ++calls;
      return calls != 3 &&
        accelerations(integrals_of(particles), y, load, result);
    },
    0.0,
    state,
    1.0e-3,
    next));
  EXPECT_EQ(calls, 3) << "nothing is asked after the first failure";
  EXPECT_EQ(distance(next, state), 0.0);
}

/// With fewer particle coordinates than unknowns there is always a motion that
/// moves nothing. Rounding lets some of these matrices past the pivots; the
/// look at the solution, (29a), catches them.
TEST(FlexibleBodyTests, TooFewParticlesAreRefusedEveryTime)
{
  Generator generator {14};
  int past_the_pivots {0};
  for (int trial {0}; trial < 2000; ++trial)
  {
    const auto integrals = integrals_of(generator.particles<4>(3));
    const auto state = generator.state<4>(1.0);
    GeneralizedForce<double, 4> load;
    load.force = generator.vector(1.0);
    load.torque = generator.vector(1.0);
    generator.fill(load.generalized, 1.0);
    FlexibleAcceleration<double, 4> result;
    EXPECT_FALSE(accelerations(integrals, state, load, result));
    MassMatrixFactorization<double, 4> factorization;
    past_the_pivots += MassMatrixFactorization<double, 4>::factorize(
      integrals, integrals.at(state.generalized_displacement), factorization);
  }
  EXPECT_GT(past_the_pivots, 0);
}

/// All mass on a line through O has no inertia about it, whatever the direction
/// of the line. Neither has a ring that its own shape has drawn onto its axis,
/// where an inertia that was there has cancelled down to rounding.
TEST(FlexibleBodyTests, MassOnALineIsRefusedInEveryDirection)
{
  Generator generator {16};
  int past_the_pivots {0};
  for (int trial {0}; trial < 2000; ++trial)
  {
    Vector axis {generator.vector(1.0)};
    axis[2] *= 0.05;
    std::vector<MassParticle<double, 1>> line;
    std::vector<MassParticle<double, 1>> ring;
    for (int k {0}; k < 6; ++k)
    {
      const double mass {generator.uniform(0.5, 3.0)};
      line.push_back(rigid_particle(mass, scale(axis, k - 1.5)));
      line.back().mode_shapes[0] = scale(axis, static_cast<double>(k * k));
      const Vector from_axis {{
        0.0, generator.uniform(-1.0, 1.0), generator.uniform(-1.0, 1.0)}};
      ring.push_back(rigid_particle(
        mass, add(Vector {{k - 2.0, 0.0, 0.0}}, from_axis)));
      ring.back().mode_shapes[0] = scale(from_axis, -1.0);
    }
    GeneralizedForce<double, 1> load;
    load.force = generator.vector(1.0);
    load.torque = generator.vector(1.0);
    generator.fill(load.generalized, 1.0);
    auto state = FlexibleState<double, 1>::rigid(
      zero_vector<double>(),
      zero_vector<double>(),
      identity_quaternion<double>(),
      zero_vector<double>());
    FlexibleAcceleration<double, 1> result;
    const auto on_the_line = integrals_of(line);
    EXPECT_FALSE(accelerations(on_the_line, state, load, result));
    MassMatrixFactorization<double, 1> factorization;
    past_the_pivots += MassMatrixFactorization<double, 1>::factorize(
      on_the_line,
      on_the_line.at(state.generalized_displacement),
      factorization);

    const auto shrinking = integrals_of(ring);
    EXPECT_TRUE(accelerations(shrinking, state, load, result));
    state.generalized_displacement[0] = 1.0;
    EXPECT_FALSE(accelerations(shrinking, state, load, result));
  }
  EXPECT_GT(past_the_pivots, 0) << "(29a) had nothing to do";
}

/// Mass a centimetre off the axis and up to 60 m along it, in single precision:
/// the inertia about the axis is formed from the small distances alone. As
/// m |p|^2 - m x^2 it would be wrong by several percent. The same for the
/// exhaust.
TEST(FlexibleBodyTests, ASlenderVehicleKeepsItsRollInertiaInSinglePrecision)
{
  auto integrals = ShapeIntegrals<float, 1>::zero();
  auto flow = InternalFlow<float>::zero();
  double expected {0.0};
  for (int k {0}; k < 20; ++k)
  {
    MassParticle<float, 1> particle;
    particle.mass = 1.0F + 0.1F * static_cast<float>(k);
    particle.position = Vector3<float> {{
      -60.3F + 6.37F * static_cast<float>(k), 0.0123F, -0.0071F}};
    particle.mode_shapes[0] = zero_vector<float>();
    integrals.add_particle(particle);
    ASSERT_TRUE(flow.add_exhaust(particle.mass, particle.position, flow));
    const double y {particle.position[1]};
    const double z {particle.position[2]};
    expected += particle.mass * (y * y + z * z);
  }
  EXPECT_NEAR(integrals.inertia[0][0], expected, 1.0e-6 * expected);
  EXPECT_NEAR(flow.inertia_rate[0][0], expected, 1.0e-6 * expected);
}

TEST(FlexibleBodyTests, FactoriesThrowOutsideTheirDomain)
{
  using Point = BodyPoint<double, 2>;
  using Particle = MassParticle<double, 2>;
  using Section = BeamSection<double, 2>;
  using Structure = StructuralModel<double, 2>;
  using Spring = SloshSpring<double, 2>;
  using Run = FeedLineSegment<double, 2>;
  const Vector zero {zero_vector<double>()};
  const Vector shapes[2] {zero, zero};
  const Vector bad_shapes[2] {zero, Vector {{0.0, INFINITE, 0.0}}};
  const Point point {Point::make(zero, shapes)};
  const Section section {Section::undeformed(1.0)};

  EXPECT_THROW(
    Point::make(Vector {{NOT_A_NUMBER, 0.0, 0.0}}, shapes),
    std::invalid_argument);
  EXPECT_THROW(Point::make(zero, bad_shapes), std::invalid_argument);
  EXPECT_THROW(Particle::make(-1.0, point), std::invalid_argument);
  EXPECT_THROW(Particle::make(NOT_A_NUMBER, point), std::invalid_argument);
  EXPECT_NO_THROW(Particle::make(0.0, point));

  EXPECT_THROW(section.ring_of_particles<2>(1.0, 1.0), std::invalid_argument);
  EXPECT_THROW(section.ring_of_particles<3>(1.0, -1.0), std::invalid_argument);
  EXPECT_THROW(section.ring_of_particles<3>(-1.0, 1.0), std::invalid_argument);
  EXPECT_THROW(
    section.ring_of_particles<3>(1.0, NOT_A_NUMBER), std::invalid_argument);
  EXPECT_THROW(section.slosh_point(0, 2), std::invalid_argument);
  EXPECT_THROW(section.slosh_point(-1, 0), std::invalid_argument);
  EXPECT_THROW(section.slosh_point(1, 1), std::invalid_argument);
  EXPECT_THROW(
    Section::undeformed(NOT_A_NUMBER).slosh_point(0, 1),
    std::invalid_argument);

  const double none[2][2] {};
  EXPECT_NO_THROW(Structure::make({{-2.0, 1.0}, {1.0, 3.0}}, none));
  EXPECT_THROW(
    Structure::make({{2.0, 1.0}, {1.1, 3.0}}, none), std::invalid_argument);
  EXPECT_THROW(
    Structure::make(none, {{0.1, 0.0}, {0.0, -0.1}}), std::invalid_argument);
  EXPECT_THROW(
    Structure::make({{NOT_A_NUMBER, 0.0}, {0.0, 1.0}}, none),
    std::invalid_argument);
  EXPECT_THROW(
    Structure::from_modes({1.0, -1.0}, {1.0, 1.0}, {0.0, 0.0}),
    std::invalid_argument);
  EXPECT_THROW(
    Structure::from_modes({1.0, 1.0}, {-1.0, 1.0}, {0.0, 0.0}),
    std::invalid_argument);
  EXPECT_THROW(
    Structure::from_modes({1.0, 1.0}, {1.0, 1.0}, {0.0, -0.1}),
    std::invalid_argument);

  EXPECT_NO_THROW(Spring::make(1, 1.0, 0.5, 0.01));
  EXPECT_THROW(Spring::make(2, 1.0, 0.5, 0.01), std::invalid_argument);
  EXPECT_THROW(Spring::make(-1, 1.0, 0.5, 0.01), std::invalid_argument);
  EXPECT_THROW(Spring::make(1, -1.0, 0.5, 0.01), std::invalid_argument);
  EXPECT_THROW(Spring::make(1, 1.0, -0.5, 0.01), std::invalid_argument);
  EXPECT_THROW(Spring::make(1, 1.0, 0.5, -0.01), std::invalid_argument);
  EXPECT_THROW(Spring::make(1, INFINITE, 0.5, 0.01), std::invalid_argument);

  EXPECT_THROW(Run::make(-1.0, point, point), std::invalid_argument);
  EXPECT_THROW(Run::make(NOT_A_NUMBER, point, point), std::invalid_argument);

  auto flow = InternalFlow<double>::zero();
  EXPECT_FALSE(flow.add_exhaust(-1.0, zero, flow));
  EXPECT_FALSE(flow.add_exhaust(NOT_A_NUMBER, zero, flow));
  EXPECT_FALSE(flow.add_exhaust(1.0, Vector {{0.0, INFINITE, 0.0}}, flow));
  EXPECT_EQ(flow.net_mass_rate, 0.0);
}

/// Nothing presses the liquid on the bottom of a tank that is falling or held
/// back. An acceleration that is not a number is not taken for zero.
TEST(FlexibleBodyTests, TheSloshSpringNeedsAnAxialAcceleration)
{
  const auto spring = SloshSpring<double, 1>::make(0, 40.0, 0.5, 0.02);
  auto state = FlexibleState<double, 1>::rigid(
    zero_vector<double>(),
    zero_vector<double>(),
    identity_quaternion<double>(),
    zero_vector<double>());
  state.generalized_displacement[0] = 0.3;
  state.generalized_velocity[0] = 0.7;
  for (const double a : {0.0, -5.0})
  {
    EXPECT_EQ(spring.frequency(a), 0.0);
    EXPECT_EQ(spring.generalized_force(state, a).generalized[0], 0.0);
    EXPECT_EQ(spring.potential_energy(state, a), 0.0);
  }
  EXPECT_TRUE(std::isnan(
    spring.generalized_force(state, NOT_A_NUMBER).generalized[0]));
}

/// Single precision, as a kernel may use it: the same accelerations to about
/// seven digits, and momentum that stays over a flight.
TEST(FlexibleBodyTests, SinglePrecisionKeepsSevenDigits)
{
  Generator generator {15};
  const auto particles = generator.particles<2>(8);
  const auto state = generator.state<2>(0.8);
  const auto single = [](const Vector& v)
  {
    return Vector3<float> {{
      static_cast<float>(v[0]),
      static_cast<float>(v[1]),
      static_cast<float>(v[2])}};
  };
  auto light = ShapeIntegrals<float, 2>::zero();
  for (const auto& particle : particles)
  {
    MassParticle<float, 2> own;
    own.mass = static_cast<float>(particle.mass);
    own.position = single(particle.position);
    own.mode_shapes[0] = single(particle.mode_shapes[0]);
    own.mode_shapes[1] = single(particle.mode_shapes[1]);
    light.add_particle(own);
  }
  FlexibleState<float, 2> start;
  start.position = single(state.position);
  start.velocity = single(state.velocity);
  start.angular_velocity = single(state.angular_velocity);
  for (int i {0}; i < 4; ++i)
  {
    start.quaternion[i] = static_cast<float>(state.quaternion[i]);
  }
  for (int i {0}; i < 2; ++i)
  {
    start.generalized_displacement[i] =
      static_cast<float>(state.generalized_displacement[i]);
    start.generalized_velocity[i] =
      static_cast<float>(state.generalized_velocity[i]);
  }
  const auto motion = [&light](
    const float,
    const FlexibleState<float, 2>& y,
    FlexibleAcceleration<float, 2>& result)
  {
    return accelerations(
      light, y, GeneralizedForce<float, 2>::zero(), result);
  };
  FlexibleAcceleration<float, 2> found;
  ASSERT_TRUE(motion(0.0F, start, found));
  const auto expected = solve(
    integrals_of(particles), state, GeneralizedForce<double, 2>::zero());
  for (int i {0}; i < 3; ++i)
  {
    EXPECT_NEAR(found.linear[i], expected.linear[i], 1.0e-5);
    EXPECT_NEAR(found.angular[i], expected.angular[i], 1.0e-5);
  }
  EXPECT_NEAR(found.generalized[0], expected.generalized[0], 1.0e-5);
  EXPECT_NEAR(found.generalized[1], expected.generalized[1], 1.0e-5);

  auto moved = start;
  for (int n {0}; n < 200; ++n)
  {
    ASSERT_TRUE(runge_kutta_4_step(motion, 0.0F, moved, 0.01F, moved));
  }
  const Vector3<float> before {linear_momentum(light, start)};
  const Vector3<float> after {linear_momentum(light, moved)};
  EXPECT_LT(norm(subtract(after, before)), 1.0e-5F * norm(before));
}

} // namespace FlexibleBody
} // namespace GoogleUnitTests
