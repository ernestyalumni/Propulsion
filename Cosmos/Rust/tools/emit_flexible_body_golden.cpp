//------------------------------------------------------------------------------
/// \file emit_flexible_body_golden.cpp
/// \brief Emit golden vectors of the flexible six-degree-of-freedom vehicle
///   from the C++ side (Cosmos/Source/Dynamics/FlexibleBody), for the Rust twin
///   (cosmos_dynamics::flexible_body) to check against.
///
/// Run Cosmos/Rust/tools/emit_vehicle_golden.sh flexible_body. The argument
/// `list` prints the names of the tables; the name of a table prints the table.
///
/// Every table has the columns case, name and values. The values of one row are
/// numbers separated by blanks, vectors and matrices written out row by row. A
/// case holds its inputs as well as its results, so the reader needs no copy of
/// the generator below. The inputs are arbitrary: they are not data about any
/// vehicle.
///
/// Never regenerate a table to make a failing Rust comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Algebra/FixedSize/FixedSize.h"
#include "Dynamics/FlexibleBody/FlexibleBody.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace Algebra::FixedSize;
using namespace Dynamics::FlexibleBody;

namespace
{

/// Knuth's MMIX linear congruential generator, so that a table is the same on
/// every machine.
class Generator
{
  public:

    explicit Generator(const std::uint64_t seed):
      state_{seed}
    {}

    double uniform(const double lowest, const double highest)
    {
      state_ = state_ * 6364136223846793005u + 1442695040888963407u;
      const double fraction {
        static_cast<double>(state_ >> 11) / 9007199254740992.0};
      return lowest + (highest - lowest) * fraction;
    }

    Vector3<double> vector(const double size)
    {
      const double x {uniform(-size, size)};
      const double y {uniform(-size, size)};
      const double z {uniform(-size, size)};
      return Vector3<double> {{x, y, z}};
    }

    Quaternion<double> attitude()
    {
      Quaternion<double> q;
      for (int i {0}; i < 4; ++i)
      {
        q[i] = uniform(-1.0, 1.0);
      }
      return normalized_quaternion(q);
    }

  private:

    std::uint64_t state_;
};

/// The values of one row.
class Row
{
  public:

    Row& add(const double value)
    {
      values_.push_back(value);
      return *this;
    }

    Row& add(const Vector3<double>& v)
    {
      return add(v[0]).add(v[1]).add(v[2]);
    }

    Row& add(const Quaternion<double>& q)
    {
      return add(q[0]).add(q[1]).add(q[2]).add(q[3]);
    }

    Row& add(const Matrix3<double>& m)
    {
      return add(m[0]).add(m[1]).add(m[2]);
    }

    template <typename Entry, std::size_t N>
    Row& add(const Entry (&entries)[N])
    {
      for (const Entry& entry : entries)
      {
        add(entry);
      }
      return *this;
    }

    template <int N>
    Row& add(const BodyPoint<double, N>& point)
    {
      return add(point.position).add(point.mode_shapes);
    }

    template <int N>
    Row& add(const MassParticle<double, N>& particle)
    {
      return add(particle.mass).add(particle.position)
        .add(particle.mode_shapes);
    }

    template <int N>
    Row& add(const FlexibleState<double, N>& state)
    {
      return add(state.position).add(state.velocity).add(state.quaternion)
        .add(state.angular_velocity).add(state.generalized_displacement)
        .add(state.generalized_velocity);
    }

    template <int N>
    Row& add(const GeneralizedForce<double, N>& load)
    {
      return add(load.force).add(load.torque).add(load.generalized);
    }

    template <int N>
    Row& add(const FlexibleAcceleration<double, N>& acceleration)
    {
      return add(acceleration.linear).add(acceleration.angular)
        .add(acceleration.generalized);
    }

    void print(const int case_number, const char* const name) const
    {
      std::printf("%d\t%s\t", case_number, name);
      for (std::size_t i {0}; i < values_.size(); ++i)
      {
        std::printf(i == 0 ? "%.17g" : " %.17g", values_[i]);
      }
      std::printf("\n");
    }

  private:

    std::vector<double> values_;
};

template <typename Content>
void emit(const int case_number, const char* const name, const Content& content)
{
  Row row;
  row.add(content);
  row.print(case_number, name);
}

void header(const char* const table)
{
  std::printf(
    "# source: Cosmos/Source/Dynamics/FlexibleBody (%s)\ncase\tname\tvalues\n",
    table);
}

template <int N>
std::vector<MassParticle<double, N>> random_particles(
  Generator& generator,
  const int count)
{
  std::vector<MassParticle<double, N>> particles;
  for (int k {0}; k < count; ++k)
  {
    MassParticle<double, N> particle;
    particle.mass = generator.uniform(0.5, 3.0);
    particle.position = generator.vector(1.5);
    for (int i {0}; i < N; ++i)
    {
      particle.mode_shapes[i] = generator.vector(1.0);
    }
    particles.push_back(particle);
  }
  return particles;
}

template <int N>
ShapeIntegrals<double, N> sum(
  const std::vector<MassParticle<double, N>>& particles)
{
  return ShapeIntegrals<double, N>::from_particles(
    particles.data(), static_cast<int>(particles.size()));
}

template <int N>
FlexibleState<double, N> random_state(
  Generator& generator,
  const double amplitude,
  const double rate)
{
  FlexibleState<double, N> state;
  state.position = generator.vector(4.0);
  state.velocity = generator.vector(3.0);
  state.quaternion = generator.attitude();
  state.angular_velocity = generator.vector(rate);
  for (int i {0}; i < N; ++i)
  {
    state.generalized_displacement[i] =
      generator.uniform(-amplitude, amplitude);
    state.generalized_velocity[i] = generator.uniform(-rate, rate);
  }
  return state;
}

template <int N>
StructuralModel<double, N> random_structure(
  Generator& generator,
  const double stiffness,
  const double damping)
{
  double k[N][N];
  double c[N][N];
  for (int i {0}; i < N; ++i)
  {
    for (int j {0}; j <= i; ++j)
    {
      const double diagonal {i == j ? 1.0 : 0.0};
      k[i][j] = stiffness * (diagonal + generator.uniform(-0.1, 0.1));
      c[i][j] = damping * (diagonal + generator.uniform(-0.1, 0.1));
      k[j][i] = k[i][j];
      c[j][i] = c[i][j];
    }
  }
  return StructuralModel<double, N>::make(k, c);
}

template <int N>
BeamSection<double, N> random_section(Generator& generator)
{
  BeamSection<double, N> section {
    BeamSection<double, N>::undeformed(generator.uniform(-20.0, 60.0))};
  for (int i {0}; i < N; ++i)
  {
    section.axial[i] = generator.uniform(-1.0, 1.0);
    section.lateral_y[i] = generator.uniform(-1.0, 1.0);
    section.lateral_z[i] = generator.uniform(-1.0, 1.0);
    section.slope_y[i] = generator.uniform(-0.1, 0.1);
    section.slope_z[i] = generator.uniform(-0.1, 0.1);
    section.torsion[i] = generator.uniform(-0.1, 0.1);
  }
  return section;
}

//------------------------------------------------------------------------------
// sections: equation (30), rings and slosh points.
//------------------------------------------------------------------------------

void emit_sections()
{
  constexpr int N {4};
  header("sections");
  Generator generator {11};
  for (int c {0}; c < 6; ++c)
  {
    const BeamSection<double, N> section {random_section<N>(generator)};
    Row inputs;
    inputs.add(section.station).add(section.axial).add(section.lateral_y)
      .add(section.lateral_z).add(section.slope_y).add(section.slope_z)
      .add(section.torsion);
    inputs.print(c, "section");
    const double y {generator.uniform(-4.5, 4.5)};
    const double z {generator.uniform(-4.5, 4.5)};
    Row().add(y).add(z).print(c, "offset");
    emit(c, "point", section.point(y, z));
    const double mass {generator.uniform(100.0, 9000.0)};
    const double radius_of_gyration {generator.uniform(0.0, 3.2)};
    Row().add(mass).add(radius_of_gyration).print(c, "ring");
    for (const auto& particle :
      section.ring_of_particles<5>(mass, radius_of_gyration))
    {
      emit(c, "ring_particle", particle);
    }
    const int coordinate_y {c % N};
    const int coordinate_z {(c + 1 + c / N) % N};
    Row().add(static_cast<double>(coordinate_y))
      .add(static_cast<double>(coordinate_z)).print(c, "slosh_coordinates");
    emit(c, "slosh_point", section.slosh_point(coordinate_y, coordinate_z));
  }
}

//------------------------------------------------------------------------------
// integrals: the sums of note section 4 and their values at one shape.
//------------------------------------------------------------------------------

void emit_integrals()
{
  constexpr int N {4};
  header("integrals");
  Generator generator {12};
  for (int c {0}; c < 4; ++c)
  {
    const auto first = random_particles<N>(generator, 9);
    const auto second = random_particles<N>(generator, 3);
    for (const auto& particle : first)
    {
      emit(c, "particle", particle);
    }
    for (const auto& particle : second)
    {
      emit(c, "other_particle", particle);
    }
    const double fraction {generator.uniform(0.0, 1.0)};
    emit(c, "fraction", fraction);
    const FlexibleState<double, N> state {random_state<N>(generator, 1.0, 1.0)};
    emit(c, "displacement", state.generalized_displacement);

    const ShapeIntegrals<double, N> integrals {
      sum<N>(first).blend(sum<N>(second), fraction)};
    emit(c, "mass", integrals.mass);
    emit(c, "first_moment", integrals.first_moment);
    emit(c, "inertia", integrals.inertia);
    emit(c, "inertia_linear", integrals.inertia_linear);
    emit(c, "inertia_quadratic", integrals.inertia_quadratic);
    emit(c, "translation_coupling", integrals.translation_coupling);
    emit(c, "rotation_coupling", integrals.rotation_coupling);
    emit(c, "gyroscopic_coupling", integrals.gyroscopic_coupling);
    emit(c, "modal_mass", integrals.modal_mass);

    const DeformedIntegrals<double, N> deformed {
      integrals.at(state.generalized_displacement)};
    emit(c, "deformed_first_moment", deformed.first_moment);
    emit(c, "deformed_inertia", deformed.inertia);
    emit(c, "deformed_inertia_derivative", deformed.inertia_derivative);
    emit(c, "deformed_rotation_coupling", deformed.rotation_coupling);
    emit(c, "center_of_mass", deformed.center_of_mass());
  }
}

//------------------------------------------------------------------------------
// loads: each load of note sections 6 and 7 by itself, and the invariants.
//------------------------------------------------------------------------------

void emit_loads()
{
  constexpr int N {4};
  header("loads");
  Generator generator {13};
  for (int c {0}; c < 8; ++c)
  {
    const auto particles = random_particles<N>(generator, 6);
    for (const auto& particle : particles)
    {
      emit(c, "particle", particle);
    }
    const ShapeIntegrals<double, N> integrals {sum<N>(particles)};
    const FlexibleState<double, N> state {random_state<N>(generator, 0.8, 2.0)};
    emit(c, "state", state);

    const Vector3<double> gravity {generator.vector(10.0)};
    emit(c, "gravity", gravity);
    emit(c, "gravity_load", GeneralizedForce<double, N>::uniform_gravity(
      integrals, state, gravity));

    const BodyPoint<double, N> point {
      random_particles<N>(generator, 1)[0].point()};
    const Vector3<double> force {generator.vector(50.0)};
    emit(c, "point", point);
    emit(c, "force", force);
    const GeneralizedForce<double, N> thrust {
      GeneralizedForce<double, N>::point_force(force, point, state)};
    emit(c, "point_load", thrust);
    emit(c, "power", thrust.power(state));

    const StructuralModel<double, N> structure {
      random_structure<N>(generator, 300.0, 2.0)};
    emit(c, "stiffness", structure.stiffness);
    emit(c, "damping", structure.damping);
    emit(c, "structural_load", structure.generalized_force(state));
    Row().add(structure.strain_energy(state))
      .add(structure.dissipated_power(state)).print(c, "structural_energy");

    const int coordinate {c % N};
    const SloshSpring<double, N> spring {SloshSpring<double, N>::make(
      coordinate, 40.0, generator.uniform(0.05, 0.5), 0.01)};
    const double axial_acceleration {generator.uniform(-5.0, 20.0)};
    Row().add(static_cast<double>(coordinate)).add(spring.mass)
      .add(spring.reciprocal_pendulum_length).add(spring.damping_ratio)
      .add(axial_acceleration).print(c, "slosh");
    emit(c, "slosh_load", spring.generalized_force(state, axial_acceleration));
    Row().add(spring.frequency(axial_acceleration))
      .add(spring.potential_energy(state, axial_acceleration))
      .print(c, "slosh_energy");

    auto drained = particles;
    double mass_flow {0.0};
    for (auto& particle : drained)
    {
      particle.mass = -generator.uniform(0.0, 0.2);
      mass_flow -= particle.mass;
    }
    Row rates;
    for (const auto& particle : drained)
    {
      rates.add(particle.mass);
    }
    rates.print(c, "drain");
    InternalFlow<double> flow {InternalFlow<double>::zero().add_drain(
      sum<N>(drained), state.generalized_displacement)};
    const Vector3<double> exit {
      point.displaced_position(state.generalized_displacement)};
    if (!flow.add_exhaust(mass_flow, exit, flow))
    {
      std::fprintf(stderr, "an exhaust was refused\n");
      std::exit(1);
    }
    emit(c, "mass_flow", mass_flow);
    Row().add(flow.net_mass_rate).add(flow.relative_momentum)
      .add(flow.inertia_rate).print(c, "internal_flow");
    emit(c, "internal_flow_load", flow.generalized_force(state));

    const FeedLineSegment<double, N> line {FeedLineSegment<double, N>::make(
      mass_flow, particles[0].point(), point)};
    emit(c, "feed_line_load", line.generalized_force(state));

    emit(c, "linear_momentum", linear_momentum(integrals, state));
    emit(c, "angular_momentum", angular_momentum(integrals, state));
    Row().add(kinetic_energy(integrals, state))
      .add(gravitational_energy(integrals, state, gravity))
      .print(c, "energy");
  }
}

//------------------------------------------------------------------------------
// accelerations: the solution of (8), and the systems that have none.
//------------------------------------------------------------------------------

template <int N>
void emit_acceleration_case(
  const int c,
  const std::vector<MassParticle<double, N>>& particles,
  const FlexibleState<double, N>& state,
  const GeneralizedForce<double, N>& applied)
{
  for (const auto& particle : particles)
  {
    emit(c, "particle", particle);
  }
  emit(c, "state", state);
  emit(c, "applied", applied);
  const ShapeIntegrals<double, N> integrals {sum<N>(particles)};
  emit(c, "inertial_force", inertial_force(
    integrals, integrals.at(state.generalized_displacement), state));
  FlexibleAcceleration<double, N> acceleration;
  const bool accepted {accelerations(integrals, state, applied, acceleration)};
  emit(c, "accepted", accepted ? 1.0 : 0.0);
  if (accepted)
  {
    emit(c, "acceleration", acceleration);
    emit(c, "derivative", state_derivative(state, acceleration));
  }
}

void emit_accelerations()
{
  constexpr int N {4};
  header("accelerations");
  Generator generator {14};
  int c {0};
  const auto random_load = [&generator]()
  {
    GeneralizedForce<double, N> load;
    load.force = generator.vector(20.0);
    load.torque = generator.vector(20.0);
    for (int i {0}; i < N; ++i)
    {
      load.generalized[i] = generator.uniform(-20.0, 20.0);
    }
    return load;
  };
  for (; c < 12; ++c)
  {
    const auto particles = random_particles<N>(generator, 9);
    const auto state = random_state<N>(generator, 1.0, 2.0);
    emit_acceleration_case<N>(c, particles, state, random_load());
  }
  // A shape that is a translation, a coordinate that moves no mass, and too few
  // particles for the unknowns.
  for (int refused {0}; refused < 3; ++refused, ++c)
  {
    auto particles = random_particles<N>(generator, refused == 2 ? 3 : 9);
    const Vector3<double> direction {generator.vector(1.0)};
    for (auto& particle : particles)
    {
      if (refused == 0)
      {
        particle.mode_shapes[2] = direction;
      }
      if (refused == 1)
      {
        particle.mode_shapes[1] = zero_vector<double>();
      }
    }
    const auto state = random_state<N>(generator, 1.0, 2.0);
    emit_acceleration_case<N>(c, particles, state, random_load());
  }
}

//------------------------------------------------------------------------------
// trajectory: a vehicle that turns, bends, sloshes, drains and thrusts.
//------------------------------------------------------------------------------

/// Everything one flight needs. Coordinates 0 to 3 are structure, 4 and 5 the
/// two directions of one slosh mass.
struct Flight
{
  static constexpr int N {6};

  ShapeIntegrals<double, N> empty;
  ShapeIntegrals<double, N> full;
  StructuralModel<double, N> structure;
  SloshSpring<double, N> springs[2];
  FeedLineSegment<double, N> line;
  Vector3<double> thrust;
  Vector3<double> gravity;
  double burn_time;
  bool uses_feed_line;

  bool operator()(
    const double time,
    const FlexibleState<double, N>& state,
    FlexibleAcceleration<double, N>& acceleration) const
  {
    const double fill {1.0 - time / burn_time};
    const ShapeIntegrals<double, N> integrals {empty.blend(full, fill)};
    const ShapeIntegrals<double, N> rate {
      full.add_scaled(-1.0, empty).scale(-1.0 / burn_time)};
    GeneralizedForce<double, N> applied {
      GeneralizedForce<double, N>::point_force(thrust, line.end, state)
        .add(GeneralizedForce<double, N>::uniform_gravity(
          integrals, state, gravity))
        .add(structure.generalized_force(state))};
    for (const SloshSpring<double, N>& spring : springs)
    {
      applied = applied.add(
        spring.generalized_force(state, thrust[0] / integrals.mass));
    }
    if (uses_feed_line)
    {
      applied = applied.add(line.generalized_force(state));
    }
    else
    {
      InternalFlow<double> flow {InternalFlow<double>::zero().add_drain(
        rate, state.generalized_displacement)};
      if (!flow.add_exhaust(
        line.mass_flow,
        line.end.displaced_position(state.generalized_displacement),
        flow))
      {
        return false;
      }
      applied = applied.add(flow.generalized_force(state));
    }
    return accelerations(integrals, state, applied, acceleration);
  }
};

void emit_trajectory()
{
  constexpr int N {Flight::N};
  constexpr int steps {400};
  constexpr int samples {8};
  constexpr double step {0.01};
  header("trajectory");
  for (int c {0}; c < 2; ++c)
  {
    Generator generator {15};
    // Eleven sections along 10 m, bent and twisted by polynomials.
    std::vector<MassParticle<double, N>> structure_particles;
    const auto section_at = [](const double x)
    {
      const double xi {x / 10.0};
      BeamSection<double, N> section {BeamSection<double, N>::undeformed(x)};
      section.lateral_y[0] = 1.0 - 6.0 * xi + 6.0 * xi * xi;
      section.slope_y[0] = (-6.0 + 12.0 * xi) / 10.0;
      section.lateral_z[1] = section.lateral_y[0];
      section.slope_z[1] = section.slope_y[0];
      section.axial[2] = 1.0 - 2.0 * xi;
      section.torsion[3] = 1.0 - 2.0 * xi;
      return section;
    };
    for (int k {0}; k < 11; ++k)
    {
      for (const auto& particle : section_at(static_cast<double>(k))
        .ring_of_particles<4>(generator.uniform(6.0, 14.0), 0.5))
      {
        structure_particles.push_back(particle);
      }
    }
    std::vector<MassParticle<double, N>> full_particles {structure_particles};
    std::vector<MassParticle<double, N>> empty_particles {structure_particles};
    const double slosh_mass {30.0};
    const MassParticle<double, N> slosh {MassParticle<double, N>::make(
      slosh_mass, section_at(7.0).slosh_point(4, 5))};
    full_particles.push_back(slosh);
    empty_particles.push_back(slosh);
    const double propellant {120.0};
    full_particles.push_back(MassParticle<double, N>::make(
      propellant, section_at(6.0).point(0.0, 0.0)));
    for (const auto& particle : full_particles)
    {
      emit(c, "full_particle", particle);
    }
    for (const auto& particle : empty_particles)
    {
      emit(c, "empty_particle", particle);
    }

    Flight flight;
    flight.empty = sum<N>(empty_particles);
    flight.full = sum<N>(full_particles);
    const double zero[N][N] {};
    flight.structure = StructuralModel<double, N>::make(zero, zero);
    const double frequency[4] {14.0, 14.0, 30.0, 25.0};
    for (int i {0}; i < 4; ++i)
    {
      const double modal_mass {flight.empty.modal_mass[i][i]};
      flight.structure.stiffness[i][i] =
        modal_mass * frequency[i] * frequency[i];
      flight.structure.damping[i][i] =
        2.0 * 0.01 * modal_mass * frequency[i];
    }
    emit(c, "stiffness", flight.structure.stiffness);
    emit(c, "damping", flight.structure.damping);
    for (int i {0}; i < 2; ++i)
    {
      flight.springs[i] =
        SloshSpring<double, N>::make(4 + i, slosh_mass, 0.4, 0.02);
      const SloshSpring<double, N>& spring {flight.springs[i]};
      Row().add(static_cast<double>(spring.coordinate)).add(spring.mass)
        .add(spring.reciprocal_pendulum_length).add(spring.damping_ratio)
        .print(c, "slosh");
    }
    flight.burn_time = 8.0;
    flight.line = FeedLineSegment<double, N>::make(
      propellant / flight.burn_time,
      section_at(6.0).point(0.0, 0.0),
      section_at(0.0).point(0.0, 0.0));
    flight.thrust = Vector3<double> {{4000.0, 60.0, -90.0}};
    flight.gravity = Vector3<double> {{-9.0, 1.0, 2.0}};
    flight.uses_feed_line = c == 1;
    Row().add(flight.line.mass_flow).add(flight.line.start)
      .add(flight.line.end).print(c, "feed_line");
    emit(c, "thrust", flight.thrust);
    emit(c, "gravity", flight.gravity);
    Row().add(flight.burn_time).add(flight.uses_feed_line ? 1.0 : 0.0)
      .add(step).add(static_cast<double>(steps / samples))
      .print(c, "schedule");

    FlexibleState<double, N> state {random_state<N>(generator, 0.05, 0.4)};
    emit(c, "state", state);
    for (int n {0}; n < steps; ++n)
    {
      if (!runge_kutta_4_step(
        flight, static_cast<double>(n) * step, state, step, state))
      {
        std::fprintf(stderr, "a step of the trajectory was refused\n");
        std::exit(1);
      }
      if ((n + 1) % (steps / samples) == 0)
      {
        emit(c, "state", state);
      }
    }
  }
}

//------------------------------------------------------------------------------
// separation: note section 11, for parts that can and cannot keep the shape.
//------------------------------------------------------------------------------

void emit_separation()
{
  constexpr int N {4};
  constexpr int M {2};
  header("separation");
  Generator generator {16};
  for (int c {0}; c < 6; ++c)
  {
    const auto parent_particles = random_particles<N>(generator, 7);
    FlexibleState<double, N> parent {
      random_state<N>(generator, c < 3 ? 0.02 : 0.1, 1.0)};
    if (c % 3 == 2)
    {
      // A low orbit of the Earth: 6.6e6 m from the origin at 7.8e3 m/s.
      parent.position = add(parent.position, {{6.6e6, 0.0, 0.0}});
      parent.velocity = add(parent.velocity, {{0.0, 7.8e3, 0.0}});
    }
    const Vector3<double> origin {generator.vector(1.0)};
    std::vector<MassParticle<double, M>> part_particles;
    for (const auto& particle : parent_particles)
    {
      MassParticle<double, M> copy;
      copy.mass = particle.mass;
      copy.position = subtract(particle.position, origin);
      copy.mode_shapes[0] = particle.mode_shapes[0];
      copy.mode_shapes[1] =
        add_scaled(particle.mode_shapes[1], 0.5, particle.mode_shapes[3]);
      part_particles.push_back(copy);
    }
    emit(c, "parent_state", parent);
    for (std::size_t k {0}; k < parent_particles.size(); ++k)
    {
      emit(c, "parent_particle", parent_particles[k]);
      emit(c, "part_particle", part_particles[k]);
    }
    FlexibleState<double, M> part;
    const FlexibleBodyError error {separated_state(
      parent,
      parent_particles.data(),
      static_cast<int>(parent_particles.size()),
      part_particles.data(),
      static_cast<int>(part_particles.size()),
      part)};
    if (error != FlexibleBodyError::None)
    {
      std::fprintf(stderr, "a separation failed: %s\n", describe(error));
      std::exit(1);
    }
    emit(c, "part_state", part);
  }
}

} // namespace

int main(int argc, char** argv)
{
  const std::string table {argc > 1 ? argv[1] : ""};
  if (table == "list")
  {
    std::printf(
      "sections\nintegrals\nloads\naccelerations\ntrajectory\nseparation\n");
  }
  else if (table == "sections")
  {
    emit_sections();
  }
  else if (table == "integrals")
  {
    emit_integrals();
  }
  else if (table == "loads")
  {
    emit_loads();
  }
  else if (table == "accelerations")
  {
    emit_accelerations();
  }
  else if (table == "trajectory")
  {
    emit_trajectory();
  }
  else if (table == "separation")
  {
    emit_separation();
  }
  else
  {
    std::fprintf(stderr, "usage: emit_flexible_body_golden list|<table>\n");
    return 1;
  }
  return 0;
}
