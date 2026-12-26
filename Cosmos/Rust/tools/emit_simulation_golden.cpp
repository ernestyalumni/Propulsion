//------------------------------------------------------------------------------
/// \file emit_simulation_golden.cpp
/// \brief Golden vectors of Cosmos/Source/Flight/Simulation, for the Rust twin
///   cosmos_flight::simulation.
///
/// Build and run: Cosmos/Rust/tools/emit_vehicle_golden.sh simulation
///
/// Both languages build the vehicle of UnitTests/Flight/SyntheticVehicle.h on
/// their own, so the tables compare the builder too. Apart from that every row
/// holds all its inputs, with 17 significant digits. SI units and radians. The
/// numbers are chosen for the comparison and describe no vehicle. Never
/// regenerate a table to make a failing comparison pass (story 16).
//------------------------------------------------------------------------------
#include "UnitTests/Flight/SyntheticVehicle.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <string>
#include <vector>

using namespace Algebra::FixedSize;
using namespace Flight::Simulation;
using namespace SyntheticVehicle;

namespace
{

constexpr int N {FULL};
constexpr int ENGINES {3};
constexpr int TANKS {2};
constexpr int SURFACES {2};
constexpr int STATIONS {21};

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

    double around(const double size) { return between(-size, size); }

    Vector3<double> vector(const double size)
    {
      Vector3<double> v {};
      for (int i {0}; i < 3; ++i)
      {
        v[i] = around(size);
      }
      return v;
    }

    Quaternion<double> quaternion()
    {
      Quaternion<double> q {};
      for (int i {0}; i < 4; ++i)
      {
        q[i] = around(1.0);
      }
      return normalized_quaternion(q);
    }

  private:

    std::uint64_t state_;
};

/// One table: named columns, then rows.
class Table
{
  public:

    explicit Table(const char* const source):
      source_{source}
    {}

    Table& number(const std::string& name, const double value)
    {
      if (!has_header_)
      {
        names_.push_back(name);
      }
      row_.push_back(value);
      return *this;
    }

    Table& numbers(
      const std::string& name,
      const double* const values,
      const int count)
    {
      for (int i {0}; i < count; ++i)
      {
        number(name + std::to_string(i), values[i]);
      }
      return *this;
    }

    Table& vector(const std::string& name, const Vector3<double>& v)
    {
      for (int i {0}; i < 3; ++i)
      {
        number(name + std::to_string(i), v[i]);
      }
      return *this;
    }

    Table& flag(const std::string& name, const bool value)
    {
      return number(name, value ? 1.0 : 0.0);
    }

    template <int ROWS, int COLUMNS>
    Table& matrix(
      const std::string& name,
      const double (&m)[ROWS][COLUMNS])
    {
      for (int i {0}; i < ROWS; ++i)
      {
        numbers(name + std::to_string(i) + "_", m[i], COLUMNS);
      }
      return *this;
    }

    void end_row()
    {
      if (!has_header_)
      {
        std::printf("# source: %s\n", source_);
        for (std::size_t i {0}; i < names_.size(); ++i)
        {
          std::printf("%s%s", i == 0 ? "" : "\t", names_[i].c_str());
        }
        std::printf("\n");
        has_header_ = true;
      }
      for (std::size_t i {0}; i < row_.size(); ++i)
      {
        std::printf("%s%.17g", i == 0 ? "" : "\t", row_[i]);
      }
      std::printf("\n");
      row_.clear();
    }

  private:

    const char* source_;
    std::vector<std::string> names_ {};
    std::vector<double> row_ {};
    bool has_header_ {false};
};

void emit_integrals(Table& table, const ShapeIntegrals<double, N>& integrals)
{
  table.number("mass", integrals.mass)
    .vector("first_moment", integrals.first_moment);
  for (int i {0}; i < 3; ++i)
  {
    table.vector("inertia" + std::to_string(i) + "_", integrals.inertia[i]);
  }
  for (int i {0}; i < N; ++i)
  {
    const std::string index {std::to_string(i) + "_"};
    table.vector("translation" + index, integrals.translation_coupling[i])
      .vector("rotation" + index, integrals.rotation_coupling[i]);
  }
  table.matrix("modal", integrals.modal_mass);
}

/// Wind, a gust and turbulence whose numbers mean nothing.
FlightEnvironment<double> windy_earth()
{
  auto environment = FlightEnvironment<double>::calm(
    Atmosphere::Planet<double>::earth(),
    Atmosphere::Earth::us_standard_atmosphere_1976<double>());
  const std::vector<double> altitudes {0.0, 1.0e4, 5.0e4};
  const std::vector<double> speeds {5.0, 40.0, 10.0};
  const std::vector<double> directions {1.0, 1.5, 2.0};
  environment.has_wind = true;
  environment.wind =
    Atmosphere::WindProfile<double>::create(altitudes, speeds, directions);
  environment.has_gust = true;
  environment.gust = {
    Atmosphere::OneMinusCosineGust<double>::create(9.0, 8.0e3, 300.0, 500.0),
    0.7};
  environment.turbulence = TurbulenceModel<double>::from(
    DrydenParameters<double>::create(
      {{2.0, 2.0, 1.0}}, {{500.0, 400.0, 200.0}}));
  return environment;
}

FlightDispersions<double> random_dispersions(
  Uniform& random,
  const bool is_nominal)
{
  auto dispersions = FlightDispersions<double>::none();
  if (!is_nominal)
  {
    dispersions.density = random.between(0.8, 1.2);
    dispersions.wind = random.between(0.0, 1.5);
    dispersions.thrust = random.between(0.98, 1.02);
    dispersions.specific_impulse = random.between(0.99, 1.01);
    dispersions.dry_mass = random.between(0.95, 1.05);
    dispersions.aerodynamic_force = random.between(0.8, 1.2);
    dispersions.crossflow_drag = random.between(0.7, 1.8);
  }
  return dispersions;
}

void emit_dispersions(Table& table, const FlightDispersions<double>& d)
{
  table.number("density", d.density).number("wind", d.wind)
    .number("thrust", d.thrust).number("impulse", d.specific_impulse)
    .number("dry_mass", d.dry_mass).number("air_force", d.aerodynamic_force)
    .number("crossflow_drag", d.crossflow_drag);
}

/// A state at `altitude` (m) that moves with `speed` (m/s) through the air at
/// rest, at most `attack` (rad) off the axis.
VehicleState<double, N> random_state(
  Uniform& random,
  const FlightVehicle<double, N>& vehicle,
  const double altitude,
  const double speed,
  const double attack,
  const double fill)
{
  const auto planet = Atmosphere::Planet<double>::earth();
  const Vector3<double> position {Atmosphere::position_from_geodetic(
    planet, {random.around(1.4), random.around(3.0), altitude})};
  const Quaternion<double> q {random.quaternion()};
  const double angle {random.around(attack)};
  const double plane {random.around(std::numbers::pi)};
  const Vector3<double> through_air {{
    speed * std::cos(angle),
    speed * std::sin(angle) * std::cos(plane),
    speed * std::sin(angle) * std::sin(plane)}};
  auto motion = FlexibleState<double, N>::rigid(
    position,
    add(Atmosphere::surface_frame_velocity(planet, position),
      matrix_vector_product(rotation_matrix(q), through_air)),
    q, random.vector(0.1));
  for (int i {0}; i < N; ++i)
  {
    const double size {i < 4 ? 0.2 : 0.02};
    motion.generalized_displacement[i] = random.around(size);
    motion.generalized_velocity[i] = random.around(2.0 * size);
  }
  double propellant[TANK_CAPACITY] {};
  for (int k {0}; k < TANKS; ++k)
  {
    const double least {vehicle.tanks[k].least_mass()};
    propellant[k] = least + (vehicle.tanks[k].greatest_mass() - least) * fill *
      random.between(0.7, 1.0);
  }
  auto state = VehicleState<double, N>::make(
    random.between(0.0, 100.0), motion, propellant);
  for (int i {0}; i < ENGINES; ++i)
  {
    state.gimbal[i].pitch = random.around(0.1);
    state.gimbal[i].yaw = random.around(0.1);
    state.gimbal[i].pitch_rate = random.around(0.1);
    state.gimbal[i].yaw_rate = random.around(0.1);
  }
  for (int j {0}; j < SURFACES; ++j)
  {
    state.deflection[j] = random.between(-0.2, 1.3);
  }
  state.turbulence.first = random.vector(1.0);
  state.turbulence.second = random.vector(1.0);
  state.turbulence_draws = 1;
  return state;
}

void emit_state(
  Table& table,
  const std::string& name,
  const VehicleState<double, N>& state)
{
  const FlexibleState<double, N>& motion {state.motion};
  table.number(name + "time", state.time)
    .vector(name + "position", motion.position)
    .vector(name + "velocity", motion.velocity);
  for (int i {0}; i < 4; ++i)
  {
    table.number(name + "q" + std::to_string(i), motion.quaternion[i]);
  }
  table.vector(name + "omega", motion.angular_velocity)
    .numbers(name + "eta", motion.generalized_displacement, N)
    .numbers(name + "eta_rate", motion.generalized_velocity, N)
    .numbers(name + "propellant", state.propellant, TANKS)
    .numbers(name + "chamber_pressure", state.chamber_pressure, ENGINES);
  for (int i {0}; i < ENGINES; ++i)
  {
    const std::string index {name + "gimbal" + std::to_string(i)};
    table.number(index + "pitch", state.gimbal[i].pitch)
      .number(index + "yaw", state.gimbal[i].yaw)
      .number(index + "pitch_rate", state.gimbal[i].pitch_rate)
      .number(index + "yaw_rate", state.gimbal[i].yaw_rate);
  }
  table.numbers(name + "deflection", state.deflection, SURFACES)
    .vector(name + "turbulence_first", state.turbulence.first)
    .vector(name + "turbulence_second", state.turbulence.second);
}

EffectorCommand<double> random_command(Uniform& random)
{
  auto command = EffectorCommand<double>::none();
  for (int i {0}; i < ENGINES; ++i)
  {
    command.throttle[i] =
      random.between(0.0, 1.0) < 0.25 ? 0.0 : random.between(0.3, 1.1);
    command.gimbal[i] = {random.around(0.2), random.around(0.2)};
  }
  for (int j {0}; j < SURFACES; ++j)
  {
    command.deflection[j] = random.between(-0.5, 1.6);
  }
  command.jet_couple = random.vector(1.0e4);
  return command;
}

void emit_command(Table& table, const EffectorCommand<double>& command)
{
  table.numbers("throttle", command.throttle, ENGINES);
  for (int i {0}; i < ENGINES; ++i)
  {
    const std::string index {"command" + std::to_string(i)};
    table.number(index + "pitch", command.gimbal[i].pitch)
      .number(index + "yaw", command.gimbal[i].yaw);
  }
  table.numbers("command_deflection", command.deflection, SURFACES)
    .vector("jet_couple", command.jet_couple);
}

constexpr const char* source {"Cosmos/Source/Flight/Simulation"};

/// What the builder makes of the structure: one row.
void emit_structure()
{
  const auto vehicle = complete_vehicle();
  Table table {source};
  emit_integrals(table, vehicle->structure_integrals);
  table.matrix("g", vehicle->structure_geometric_stiffness)
    .matrix("slopes", vehicle->engine_sections[0].slope_products);
  for (int j {0}; j < STATIONS; ++j)
  {
    const std::string index {std::to_string(j)};
    table.number("mass_at" + index, vehicle->load_stations[j].structure_mass)
      .number(
        "rotary_at" + index, vehicle->load_stations[j].structure_rotary_inertia)
      .number(
        "axial_at" + index, vehicle->load_stations[j].structure_axial_inertia);
  }
  for (int k {0}; k < vehicle->aerodynamics.strip_count; ++k)
  {
    const auto& strip = vehicle->aerodynamics.strips[k];
    table.numbers("strip" + std::to_string(k) + "y", strip.curvature_y, N)
      .numbers("strip" + std::to_string(k) + "z", strip.curvature_z, N)
      .number("strip" + std::to_string(k) + "length", strip.compressed_length);
  }
  table.end_row();
}

/// Every knot of both tanks.
void emit_tanks()
{
  const auto vehicle = complete_vehicle();
  Table table {source};
  for (int k {0}; k < TANKS; ++k)
  {
    for (int j {0}; j < vehicle->tanks[k].knot_count; ++j)
    {
      const TankKnot<double, N>& knot {vehicle->tanks[k].knots[j]};
      table.number("tank", k).number("knot", j)
        .number("knot_mass", knot.mass);
      emit_integrals(table, knot.integrals);
      table.matrix("g", knot.geometric_stiffness)
        .number("slosh_mass", knot.slosh_mass)
        .number("slosh_moment", knot.slosh_moment)
        .number("stiffness", knot.slosh_stiffness_per_acceleration)
        .number("holding", knot.holding_stiffness_per_acceleration)
        .number("viscous", knot.viscous_damping)
        .number("baffles", knot.baffle_damping)
        .number("least_acceleration", knot.minimum_axial_acceleration)
        .flag("bulkhead", knot.bulkhead_near_surface)
        .numbers("mass_at", knot.load_station_mass, STATIONS);
      for (int i {0}; i < TANK_PARTICLE_COUNT; ++i)
      {
        table.number("particle" + std::to_string(i), knot.particles[i].mass)
          .vector(
            "particle" + std::to_string(i) + "_", knot.particles[i].position);
      }
      table.end_row();
    }
  }
}

/// Mass properties and internal flow, masses outside the tables included.
void emit_mass()
{
  Uniform random {1501};
  const auto vehicle = complete_vehicle();
  Table table {source};
  for (int row {0}; row < 24; ++row)
  {
    const double factor {row % 3 == 0 ? 1.0 : random.between(0.9, 1.1)};
    double propellant[TANK_CAPACITY] {};
    double tank_flow[TANK_CAPACITY] {};
    double engine_flow[ENGINE_CAPACITY] {};
    for (int k {0}; k < TANKS; ++k)
    {
      propellant[k] = vehicle->tanks[k].greatest_mass() *
        (row < 20 ? random.between(0.02, 1.0) : random.between(-0.1, 1.2));
    }
    for (int i {0}; i < ENGINES; ++i)
    {
      const double flow {random.between(0.0, 400.0)};
      engine_flow[i] = flow;
      add_tank_flow(vehicle->engines[i], {0, 1}, flow, tank_flow);
    }
    MassProperties<double, N> mass;
    mass_properties(*vehicle, factor, propellant, mass);
    InternalFlow<double> flow;
    if (!internal_flow(*vehicle, propellant, tank_flow, engine_flow, flow))
    {
      std::fprintf(stderr, "no internal flow\n");
    }
    table.number("factor", factor).numbers("propellant", propellant, TANKS)
      .numbers("engine_flow", engine_flow, ENGINES);
    emit_integrals(table, mass.integrals);
    table.matrix("g", mass.geometric_stiffness);
    for (int k {0}; k < TANKS; ++k)
    {
      const SloshParameters<double>& slosh {mass.slosh[k]};
      const std::string index {"slosh" + std::to_string(k)};
      table.number(index + "mass", slosh.mass)
        .number(index + "station", slosh.station)
        .number(index + "stiffness", slosh.stiffness_per_acceleration)
        .number(index + "holding", slosh.holding_stiffness_per_acceleration)
        .number(index + "viscous", slosh.viscous_damping)
        .number(index + "baffles", slosh.baffle_damping)
        .number(index + "least", slosh.minimum_axial_acceleration)
        .flag(index + "bulkhead", slosh.bulkhead_near_surface);
    }
    table.number("net_mass_rate", flow.net_mass_rate)
      .vector("relative_momentum", flow.relative_momentum);
    for (int i {0}; i < 3; ++i)
    {
      table.vector(
        "inertia_rate" + std::to_string(i) + "_", flow.inertia_rate[i]);
    }
    table.end_row();
  }
}

/// Engines, gimbals and surfaces over one step. Every third row runs a tank dry
/// or nearly so.
void emit_effectors()
{
  Uniform random {1502};
  const auto vehicle = complete_vehicle();
  Table table {source};
  for (int row {0}; row < 36; ++row)
  {
    auto state = random_state(random, *vehicle, 1.0e4, 100.0, 0.1, 0.8);
    for (int i {0}; i < ENGINES; ++i)
    {
      state.chamber_pressure[i] =
        random.between(0.0, 1.0) < 0.2 ? 0.0 : random.between(3.0e6, 1.0e7);
    }
    if (row % 3 == 0)
    {
      const int k {row % 2};
      state.propellant[k] =
        vehicle->tanks[k].least_mass() + random.between(0.0, 25.0);
    }
    const EffectorCommand<double> command {random_command(random)};
    const auto dispersions = random_dispersions(random, row % 4 == 0);
    const double ambient {random.between(0.0, 1.0e5)};
    const double step {random.between(0.005, 0.1)};
    EffectorStep<double> result;
    advance_effectors(
      *vehicle, state, command, FeedSelection::Main, dispersions, ambient, step,
      result);
    emit_state(table, "", state);
    emit_command(table, command);
    emit_dispersions(table, dispersions);
    table.number("ambient_pressure", ambient).number("step", step);
    for (int node {0}; node < 3; ++node)
    {
      const std::string index {"node" + std::to_string(node)};
      const EffectorNode<double>& at {result.nodes[node]};
      table.numbers(index + "pressure", at.chamber_pressure, ENGINES)
        .numbers(index + "deflection", at.deflection, SURFACES);
      for (int i {0}; i < ENGINES; ++i)
      {
        table.vector(
          index + "direction" + std::to_string(i), at.thrust_direction[i]);
      }
    }
    table.numbers("middle", result.propellant_middle, TANKS)
      .numbers("end", result.propellant_end, TANKS)
      .numbers("engine_flow", result.engine_flow, ENGINES)
      .numbers("tank_flow", result.tank_flow, TANKS)
      .flag("dry0", result.tank_is_dry[0])
      .flag("dry1", result.tank_is_dry[1]);
    table.end_row();
  }
}

/// A flight regime of the tables below.
struct Regime
{
  double lowest;
  double highest;
  double slowest;
  double fastest;
  double attack;
};

constexpr Regime regimes[] {
  {0.0, 1.2e4, 10.0, 400.0, 0.15},
  {1.0e4, 5.0e4, 300.0, 2500.0, 0.15},
  {0.0, 2.0e4, 20.0, 250.0, std::numbers::pi},
  {6.0e4, 1.3e5, 2000.0, 7000.0, 1.6},
  {2.0e5, 6.0e5, 7000.0, 8000.0, std::numbers::pi}};

VehicleState<double, N> state_in(
  Uniform& random,
  const FlightVehicle<double, N>& vehicle,
  const int row)
{
  const Regime& regime {regimes[row % 5]};
  auto state = random_state(
    random, vehicle, random.between(regime.lowest, regime.highest),
    random.between(regime.slowest, regime.fastest), regime.attack,
    random.between(0.1, 1.0));
  for (int i {0}; i < ENGINES; ++i)
  {
    state.chamber_pressure[i] = row % 5 > 1 && random.between(0.0, 1.0) < 0.7 ?
      0.0 : random.between(4.0e6, 1.0e7);
  }
  return state;
}

/// Loads, accelerations and bending moments at one instant.
void emit_loads()
{
  Uniform random {1503};
  const auto vehicle = complete_vehicle();
  const auto environment = windy_earth();
  Table table {source};
  for (int row {0}; row < 60; ++row)
  {
    const auto state = state_in(random, *vehicle, row);
    const auto dispersions = random_dispersions(random, row % 4 == 0);
    MassProperties<double, N> mass;
    mass_properties(*vehicle, dispersions.dry_mass, state.propellant, mass);
    const Vector3<double> jets {row % 2 == 0 ?
      zero_vector<double>() : random.vector(2.0e4)};
    const bool is_turbulent {row % 3 != 0};
    const StepConditions<double, N> conditions {
      vehicle.get(), &environment, &dispersions, &mass,
      InternalFlow<double>::zero(), jets,
      is_turbulent ? &state.turbulence : nullptr};
    EffectorNode<double> node;
    effectors_now(*vehicle, state, node);
    auto items = LoadsBetweenStations<double>::make(
      vehicle->load_stations, vehicle->load_station_count);
    VehicleLoads<double, N> loads;
    vehicle_loads(conditions, node, state.motion, nullptr, items, loads);
    FlexibleAcceleration<double, N> acceleration;
    double moments[LOAD_STATION_CAPACITY] {};
    if (!Dynamics::FlexibleBody::accelerations(
      mass.integrals, state.motion, loads.total, acceleration))
    {
      std::fprintf(stderr, "no acceleration\n");
      continue;
    }
    bending_moments(
      *vehicle, dispersions.dry_mass, state.propellant, state.motion,
      acceleration, loads.gravity, items, moments);
    emit_state(table, "", state);
    emit_dispersions(table, dispersions);
    table.vector("jet_couple", jets).flag("is_turbulent", is_turbulent)
      .vector("force", loads.total.force)
      .vector("torque", loads.total.torque)
      .numbers("generalized", loads.total.generalized, N)
      .vector("external", loads.external_force)
      .vector("engines", loads.thrust)
      .vector("air_velocity", loads.air_velocity)
      .vector("gravity", loads.gravity)
      .number("altitude", loads.condition.altitude)
      .number("dynamic_pressure", loads.condition.dynamic_pressure)
      .number("mach", loads.condition.mach)
      .number("mean_free_path", loads.condition.atmosphere.mean_free_path)
      .flag("held0", loads.slosh_is_held[0])
      .flag("held1", loads.slosh_is_held[1])
      .vector("linear", acceleration.linear)
      .vector("angular", acceleration.angular)
      .numbers("eta_acceleration", acceleration.generalized, N)
      .numbers("moment", moments, STATIONS);
    table.end_row();
  }
}

/// The attitude loop of the tables: filters on every axis.
AttitudeController<double> filtered_controller(const double period)
{
  AttitudeController<double> controller {feedback(0.6, 0.8)};
  for (int axis {0}; axis < 3; ++axis)
  {
    controller.set_filter(
      axis, 0, SecondOrderFilter<double>::notch(9.0, 0.05, 0.5, period));
    controller.set_filter(
      axis, 1, SecondOrderFilter<double>::low_pass(12.0, 0.7, period));
  }
  return controller;
}

/// Bits 0 to 3 of `choice`: engines, surfaces, jets, compensation.
EffectorSettings<double> settings_of(const int choice)
{
  EffectorSettings<double> settings {};
  settings.uses_engines = (choice & 1) != 0;
  settings.uses_surfaces = (choice & 2) != 0;
  settings.uses_jets = (choice & 4) != 0;
  settings.compensates_aerodynamic_torque = (choice & 8) != 0;
  settings.neutral_deflection[0] = 0.3;
  settings.neutral_deflection[1] = 0.3;
  return settings;
}

/// Commands of the attitude loop in every combination of effectors.
void emit_control()
{
  constexpr double period {0.05};
  Uniform random {1504};
  const auto vehicle = complete_vehicle();
  const auto environment = windy_earth();
  const auto controller = filtered_controller(period);
  Table table {source};
  for (int row {0}; row < 48; ++row)
  {
    auto state = state_in(random, *vehicle, row);
    const auto dispersions = random_dispersions(random, row % 4 == 0);
    const int choice {row % 16};
    const EffectorSettings<double> settings {settings_of(choice)};
    const auto command = [&]()
    {
      auto result = FlightCommand<double>::coast(
        AttitudeCommand<double>::hold(hamilton_product(
          state.motion.quaternion,
          normalized_quaternion(Quaternion<double> {{
            1.0, random.around(0.05), random.around(0.05),
            random.around(0.05)}}))));
      result.attitude.angular_velocity = random.vector(0.05);
      result.attitude.angular_acceleration = random.vector(0.01);
      for (int i {0}; i < ENGINES; ++i)
      {
        result.throttle[i] = random.between(0.4, 1.0);
      }
      return result;
    }();
    emit_state(table, "", state);
    emit_dispersions(table, dispersions);
    table.number("choice", choice);
    for (int i {0}; i < 4; ++i)
    {
      table.number(
        "wanted_q" + std::to_string(i), command.attitude.quaternion[i]);
    }
    table.vector("wanted_omega", command.attitude.angular_velocity)
      .vector("wanted_alpha", command.attitude.angular_acceleration)
      .numbers("throttle", command.throttle, ENGINES);

    FlightInstant<double, N> instant;
    observe(*vehicle, environment, dispersions, state, instant);
    const ControlInputs<double, N> inputs {
      vehicle.get(), &controller, &settings, FeedSelection::Main, period,
      &instant.mass, &instant.navigation, instant.air_velocity,
      &instant.condition};
    // The second call finds filters that have moved on.
    control(inputs, command, state);
    instant.navigation.angular_velocity[1] += 0.01;
    const EffectorCommand<double> result {control(inputs, command, state)};
    for (int i {0}; i < ENGINES; ++i)
    {
      table.number("pitch" + std::to_string(i), result.gimbal[i].pitch)
        .number("yaw" + std::to_string(i), result.gimbal[i].yaw);
    }
    table.numbers("command_deflection", result.deflection, SURFACES)
      .vector("jet_couple", result.jet_couple);
    for (int axis {0}; axis < 3; ++axis)
    {
      for (int k {0}; k < FILTER_CAPACITY; ++k)
      {
        const std::string index {
          "memory" + std::to_string(axis) + std::to_string(k)};
        table.number(index + "band", state.filter_memory[axis][k].band_memory)
          .number(index + "low", state.filter_memory[axis][k].low_memory);
      }
    }
    table.end_row();
  }
}

/// One integration step.
void emit_steps()
{
  Uniform random {1505};
  const auto vehicle = complete_vehicle();
  const auto environment = windy_earth();
  Table table {source};
  for (int row {0}; row < 40; ++row)
  {
    auto state = state_in(random, *vehicle, row);
    auto dispersions = random_dispersions(random, row % 4 == 0);
    dispersions.has_turbulence = row % 3 != 0;
    dispersions.turbulence = {
      1505u, static_cast<std::uint32_t>(row), 7u};
    const EffectorCommand<double> command {random_command(random)};
    const double step {random.between(0.002, 0.02)};
    const double ambient {environment.atmosphere.state_at_altitude(
      Atmosphere::geodetic_position(environment.planet, state.motion.position)
        .altitude).pressure};
    emit_state(table, "", state);
    emit_command(table, command);
    emit_dispersions(table, dispersions);
    table.flag("is_turbulent", dispersions.has_turbulence)
      .number("ambient_pressure", ambient).number("step", step);
    StepReport<double> report {};
    const StepStatus status {flight_step(
      *vehicle, environment, dispersions, command, FeedSelection::Main, ambient,
      step, state, report)};
    table.number("status", static_cast<int>(status))
      .number("used", report.propellant_used)
      .flag("was_held", report.slosh_was_held);
    emit_state(table, "end_", state);
    table.end_row();
  }
}

/// Holds an attitude and turns the throttle down by a hundredth of its value in
/// every period.
struct GoldenLaw
{
  FlightCommand<double> command;

  FlightCommand<double> operator()(
    const Flight::Guidance::NavigationState<double>&,
    const VehicleState<double, N>&,
    double& factor) const
  {
    FlightCommand<double> now {command};
    for (double& throttle : now.throttle)
    {
      throttle *= factor;
    }
    factor *= 0.99;
    return now;
  }
};

/// Whole phases: ascent with a failed engine, a fall across the stream on
/// flaps, a coast on jets, and a burn that runs a tank dry.
void emit_flights()
{
  constexpr double period {0.05};
  Uniform random {1506};
  const auto vehicle = complete_vehicle();
  const auto environment = windy_earth();
  struct Case
  {
    double altitude;
    double speed;
    double attack;
    int choice;
    double throttle;
    double fill;
  };
  const Case cases[] {
    {6.0e3, 300.0, 0.03, 3, 0.9, 0.9}, {9.0e3, 90.0, 1.5, 14, 0.0, 0.2},
    {4.0e5, 7600.0, 0.5, 4, 0.0, 0.5}, {3.0e4, 1500.0, 0.03, 1, 1.0, 0.004}};
  Table table {source};
  for (const Case& given : cases)
  {
    auto state = random_state(
      random, *vehicle, given.altitude, given.speed, given.attack, given.fill);
    auto dispersions = random_dispersions(random, false);
    dispersions.has_turbulence = true;
    dispersions.turbulence = {1506u, 3u, 7u};
    state.turbulence_draws = 0;
    dispersions.engine_failure_count = 1;
    dispersions.engine_failures[0] = {1, state.time + 1.0};
    dispersions.navigation_errors = {
      random.vector(10.0), random.vector(0.1), random.vector(0.002),
      random.vector(0.0005)};
    PhaseSettings<double> settings {
      period, 5, filtered_controller(period), settings_of(given.choice),
      FeedSelection::Main, state.time + 2.0 - 0.5 * period};
    GoldenLaw law {FlightCommand<double>::coast(
      AttitudeCommand<double>::hold(state.motion.quaternion))};
    for (int i {0}; i < ENGINES; ++i)
    {
      law.command.throttle[i] = given.throttle;
    }
    emit_state(table, "", state);
    emit_dispersions(table, dispersions);
    table.vector("error_position", dispersions.navigation_errors.position)
      .vector("error_velocity", dispersions.navigation_errors.velocity)
      .vector("error_attitude", dispersions.navigation_errors.attitude)
      .vector("error_omega", dispersions.navigation_errors.angular_velocity)
      .number("choice", given.choice).number("throttle", given.throttle);
    double factor {1.0};
    NoRecorder recorder {};
    auto summary = FlightSummary<double>::make();
    const PhaseStatus status {fly_phase(
      *vehicle, environment, settings, dispersions, state, law,
      [](const auto&, const auto&, const double&) { return false; }, factor,
      recorder, summary, 1000)};
    table.number("status", static_cast<int>(status))
      .number("periods", state.control_periods);
    emit_state(table, "end_", state);
    const auto peak = [&table](
      const std::string& name, const Peak<double>& value)
    {
      table.number(name, value.value).number(name + "_time", value.time);
    };
    peak("peak_dynamic_pressure", summary.dynamic_pressure);
    peak("peak_mach", summary.mach);
    peak("peak_axial", summary.axial_specific_force);
    peak("peak_lateral", summary.lateral_specific_force);
    peak("peak_heat_flux", summary.heat_flux);
    peak("peak_moment", summary.bending_moment);
    peak("peak_altitude", summary.altitude);
    table.number("moment_station", summary.bending_moment_station)
      .numbers("envelope", summary.bending_moment_envelope, STATIONS)
      .number("heat_load", summary.heat_load)
      .number("propellant_used", summary.propellant_used)
      .number("jet_impulse", summary.jet_impulse)
      .number("held_time", summary.slosh_held_time)
      .number("extrapolated_time", summary.extrapolated_atmosphere_time);
    table.end_row();
  }
}

struct NamedTable
{
  const char* name;
  void (*emit)();
};

const NamedTable tables[] {
  {"structure", emit_structure},
  {"tanks", emit_tanks},
  {"mass", emit_mass},
  {"effectors", emit_effectors},
  {"loads", emit_loads},
  {"control", emit_control},
  {"steps", emit_steps},
  {"flights", emit_flights}};

} // namespace

int main(const int argc, const char* const* const argv)
{
  const std::string name {argc > 1 ? argv[1] : ""};
  for (const NamedTable& table : tables)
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
    stderr, "usage: emit_simulation_golden list|<name of a table>\n");
  return 1;
}
