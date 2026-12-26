//------------------------------------------------------------------------------
/// \file emit_starship_golden.cpp
/// \brief Golden vectors of Cosmos/Source/Flight/Starship, for the Rust twin
///   cosmos_flight::starship.
///
/// Build and run: Cosmos/Rust/tools/emit_vehicle_golden.sh starship
///
/// Each language holds the data of the vehicles itself; the table `data`
/// compares them. A row of the other tables begins with the factors by which
/// some data are multiplied, so that agreement does not hang on one set of
/// numbers. Factors other than one describe no vehicle. SI units and radians,
/// 17 significant digits. Never regenerate a table to make a failing comparison
/// pass (story 16).
//------------------------------------------------------------------------------
#include "Atmosphere/Earth.h"
#include "Dynamics/FlexibleBody/ShapeIntegrals.h"
#include "Dynamics/StructuralModes/BendingModes.h"
#include "Flight/Starship/AerodynamicShape.h"
#include "Flight/Starship/AnnularSlosh.h"
#include "Flight/Starship/Data.h"
#include "Flight/Starship/LinearStability.h"
#include "Flight/Starship/MassModel.h"
#include "Flight/Starship/Outline.h"
#include "Flight/Starship/Raptor.h"
#include "Flight/Starship/Structure.h"
#include "Flight/Starship/Tanks.h"
#include "Flight/Starship/Vehicle.h"

#include <array>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Flight::Starship;
using Dynamics::FlexibleBody::ShapeIntegrals;

namespace
{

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

    template <typename Values>
    Table& numbers(const std::string& name, const Values& values)
    {
      int i {0};
      for (const double value : values)
      {
        number(name + std::to_string(i++), value);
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

    template <int ROWS, int COLUMNS>
    Table& matrix(
      const std::string& name,
      const double (&m)[ROWS][COLUMNS])
    {
      for (int i {0}; i < ROWS; ++i)
      {
        numbers(name + std::to_string(i) + "_", m[i]);
      }
      return *this;
    }

    template <int ROWS>
    Table& vectors(
      const std::string& name,
      const Vector3<double> (&v)[ROWS])
    {
      for (int i {0}; i < ROWS; ++i)
      {
        vector(name + std::to_string(i) + "_", v[i]);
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

constexpr std::size_t FACTORS {11};
using Factors = std::array<double, FACTORS>;

constexpr Factors ONES {
  1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
constexpr Factors VARIED {
  0.8, 0.9, 1.7, 1.12, 1.05, 0.7, 1.15, 1.03, 0.99, 1.3, 0.96};
constexpr Factors VARIED_AGAIN {
  1.2, 1.01, 0.4, 0.95, 0.9, 1.25, 0.9, 0.995, 1.04, 0.85, 1.05};

Starship<double> varied(const Factors& f)
{
  auto ship = ShipData<double>::version_3();
  auto booster = BoosterData<double>::version_3();
  auto materials = MaterialData<double>::published();
  auto unpublished = UnpublishedData<double>::estimates();
  ship.dome_depth *= f[0];
  booster.common_dome_depth *= f[0];
  ship.header_propellant_mass *= f[1];
  ship.ullage_fraction *= f[2];
  ship.dry_mass *= f[3];
  booster.dry_mass *= f[3];
  ship.nose_length *= f[4];
  booster.transfer_tube_radius *= f[5];
  materials.wall_thickness *= f[6];
  materials.oxygen_density *= f[7];
  materials.methane_density *= f[8];
  unpublished.stiffness_factor *= f[9];
  ship.forward_flaps.plane_azimuth *= f[10];
  return Starship<double>::make(ship, booster, materials, unpublished);
}

template <std::size_t COUNT>
void append(
  std::vector<double>& all,
  const std::array<EnginePlace<double>, COUNT>& places)
{
  for (const EnginePlace<double>& place : places)
  {
    all.insert(all.end(), {place.exit_height, place.radius, place.azimuth,
      place.gimballed ? 1.0 : 0.0});
  }
}

/// Every number of the data in the order of the declarations.
void emit_data()
{
  std::vector<double> all;
  for (const RaptorData<double>& d :
    {RaptorData<double>::sea_level(), RaptorData<double>::vacuum()})
  {
    all.insert(all.end(), {d.vacuum_thrust, d.vacuum_specific_impulse,
      d.exit_diameter, d.chamber_pressure, d.mixture_ratio,
      d.ideal_characteristic_velocity, d.characteristic_velocity_efficiency,
      d.ideal_vacuum_thrust_coefficient, d.minimum_throttle, d.installed_mass,
      d.mount_height, d.center_of_mass_height});
  }
  const auto ship = ShipData<double>::version_3();
  all.insert(all.end(), {ship.radius, ship.length, ship.nose_length,
    ship.gimbal_plane_height, ship.forward_dome_height,
    ship.payload_bay_height, ship.dome_depth, ship.propellant_mass,
    ship.header_propellant_mass, ship.oxygen_header_volume,
    ship.methane_header_volume, ship.residual_masses[0],
    ship.residual_masses[1], ship.ullage_fraction, ship.dry_mass,
    ship.payload_mass, ship.heat_shield_mass, ship.heat_shield_half_angle});
  append(all, ship.sea_level_engines);
  append(all, ship.vacuum_engines);
  for (const FlapData<double>& flap : {ship.forward_flaps, ship.aft_flaps})
  {
    all.insert(all.end(), {flap.area, flap.reach, flap.hinge_aft[0],
      flap.hinge_aft[1], flap.hinge_forward[0], flap.hinge_forward[1],
      flap.hinge_azimuth, flap.plane_azimuth, flap.centroid[0],
      flap.centroid[1], flap.largest_deflection, flap.mass});
  }
  const auto booster = BoosterData<double>::version_3();
  all.insert(all.end(), {booster.radius, booster.skirt_height,
    booster.thrust_plate_height, booster.gimbal_plane_height,
    booster.wall_top_height, booster.truss_top_height,
    booster.common_dome_depth, booster.forward_dome_depth,
    booster.transfer_tube_radius, booster.propellant_mass,
    booster.residual_masses[0], booster.residual_masses[1],
    booster.return_propellant_mass, booster.dry_mass, booster.truss_mass});
  append(all, booster.engines);
  for (const GridFinData<double>& fin : booster.grid_fins)
  {
    all.insert(all.end(), {fin.area, fin.height, fin.radius, fin.azimuth,
      fin.largest_deflection, fin.mass});
  }
  const auto m = MaterialData<double>::published();
  all.insert(all.end(), {m.wall_thickness, m.steel_density,
    m.cold_youngs_modulus, m.warm_youngs_modulus, m.poisson_ratio,
    m.oxygen_density, m.methane_density, m.oxygen_bulk_modulus,
    m.methane_bulk_modulus, m.oxygen_kinematic_viscosity,
    m.methane_kinematic_viscosity, m.oxygen_surface_tension,
    m.methane_surface_tension});
  const auto u = UnpublishedData<double>::estimates();
  all.insert(all.end(), {u.stiffness_factor, u.structural_damping_ratio,
    u.ship_sensor_height, u.booster_sensor_height, u.slosh_damping_ratio,
    u.throttle_time_constant, u.gimbal_natural_frequency,
    u.gimbal_damping_ratio, u.gimbal_angle_limit, u.gimbal_rate_limit,
    u.surface_time_constant, u.surface_rate_limit,
    u.maximum_wall_temperature});
  using Control = ControlData<double>;
  for (const Control& c :
    {Control::stack_at_lift_off(),
      Control::stack_at_greatest_dynamic_pressure(),
      Control::stack_at_burnout(), Control::booster_alone(),
      Control::ship_in_ascent(), Control::ship_at_landing()})
  {
    all.insert(all.end(), {c.natural_frequency, c.damping_ratio,
      c.low_pass_frequency, c.low_pass_damping});
  }
  Table table {"Flight/Starship/Data.h"};
  for (std::size_t i {0}; i < all.size(); ++i)
  {
    table.number("index", static_cast<double>(i)).number("value", all[i])
      .end_row();
  }
}

void emit_engines()
{
  Table table {"Flight/Starship/Raptor.h"};
  constexpr double factors[][5] {
    {1.0, 1.0, 1.0, 1.0, 1.0},
    {0.9, 0.97, 0.8, 1.1, 0.96},
    {1.2, 0.99, 1.4, 0.7, 1.01},
    {0.5, 1.0, 1.0, 0.5, 1.002}};
  for (const bool is_vacuum : {false, true})
  {
    for (const auto& f : factors)
    {
      auto data = is_vacuum ? RaptorData<double>::vacuum() :
        RaptorData<double>::sea_level();
      data.vacuum_thrust *= f[0];
      data.vacuum_specific_impulse *= f[1];
      data.exit_diameter *= f[2];
      data.chamber_pressure *= f[3];
      data.ideal_characteristic_velocity *= f[4];
      const auto closure = RaptorClosure<double>::make(data);
      const auto engine = raptor_flight_engine(data, 0.25);
      const auto output = Propulsion::LiquidRocketEngine::engine_output(
        engine, 0.8 * data.chamber_pressure, 5.0e4);
      table.number("is_vacuum", is_vacuum ? 1.0 : 0.0).numbers("factor", f)
        .number("mass_flow", closure.mass_flow)
        .number("characteristic_velocity", closure.characteristic_velocity)
        .number("throat_area", closure.throat_area)
        .number("exit_area", closure.exit_area)
        .number("efficiency", closure.thrust_coefficient_efficiency)
        .number("heat_capacity_ratio", closure.heat_capacity_ratio)
        .number("exit_mach_number", engine.exit_mach_number)
        .number("onset", engine.separation_onset_pressure_ratio)
        .number("thrust", output.thrust)
        .number("flow", output.mass_flow);
      table.end_row();
    }
  }
}

void emit_outline()
{
  Table table {"Flight/Starship/Outline.h"};
  for (const double length : {4.5, 9.0, 13.7, 40.0})
  {
    const TangentOgive<double> nose {4.5, length};
    for (const double share : {-0.1, 0.0, 0.2, 0.55, 0.9, 0.999, 1.0, 1.2})
    {
      const double radius {0.2 + 3.0 * std::abs(share)};
      table.number("base_radius", 4.5).number("length", length)
        .number("distance", share * length).number("sphere", radius)
        .number("arc_radius", nose.arc_radius())
        .number("radius", nose.radius(share * length))
        .number("lateral_area", nose.lateral_area())
        .number("sphere_at", nose.distance_of_inscribed_sphere(radius))
        .number("dome_area", dome_area(4.5, radius));
      table.end_row();
    }
  }
}

void emit_slosh()
{
  Table table {"Flight/Starship/AnnularSlosh.h"};
  constexpr double radii[][2] {
    {0.0, 4.5}, {0.4, 4.5}, {1.5, 4.5}, {2.9, 3.0}, {0.5, 1.0}};
  for (const auto& r : radii)
  {
    const auto ring = AnnularSlosh<double>::make(r[0], r[1]);
    for (const double depth : {0.1, 1.0, 4.0, 40.0})
    {
      table.number("inner", r[0]).number("outer", r[1]).number("depth", depth)
        .number("wave_number", ring.wave_number)
        .number("deep_volume", ring.deep_volume)
        .number("frequency", ring.frequency_squared_per_acceleration(depth))
        .number("volume", ring.volume(depth))
        .number("height", ring.height(depth));
      table.end_row();
    }
  }
}

template <int N>
void emit_integrals(
  Table& table,
  const std::string& name,
  const ShapeIntegrals<double, N>& integrals)
{
  table.number(name + "mass", integrals.mass)
    .vector(name + "first_moment", integrals.first_moment);
  for (int i {0}; i < 3; ++i)
  {
    for (int j {0}; j < 3; ++j)
    {
      table.number(
        name + "inertia" + std::to_string(i) + "_" + std::to_string(j),
        integrals.inertia[i][j]);
    }
  }
  table.vectors(name + "translation", integrals.translation_coupling)
    .vectors(name + "rotation", integrals.rotation_coupling)
    .matrix(name + "modal", integrals.modal_mass);
}

/// The tanks, and the two structures as rigid bodies.
void emit_stages()
{
  Table table {"Flight/Starship/Tanks.h, MassModel.h"};
  for (const Factors& factors : {ONES, VARIED, VARIED_AGAIN})
  {
    const Starship<double> data {varied(factors)};
    table.numbers("factor", factors);
    const ShipTanks<double>& ship {data.ship_tanks};
    const BoosterTanks<double>& booster {data.booster_tanks};
    table.number("aft_dome", ship.aft_dome_station)
      .number("common_dome", ship.common_dome_station);
    int k {0};
    for (const PlacedTank<double>& tank :
      {ship.oxygen, ship.methane, booster.methane})
    {
      const std::string name {"tank" + std::to_string(k++) + "_"};
      table.number(name + "bottom", tank.bottom_station)
        .number(name + "lower", tank.geometry.lower_dome_height)
        .number(name + "barrel", tank.geometry.barrel_length)
        .number(name + "upper", tank.geometry.upper_dome_height)
        .number(name + "mass", tank.propellant_mass);
    }
    for (const HeaderTank<double>& tank :
      {ship.oxygen_header, ship.methane_header})
    {
      const std::string name {"header" + std::to_string(k++) + "_"};
      table.number(name + "station", tank.station)
        .number(name + "radius", tank.radius)
        .number(name + "mass", tank.propellant_mass);
    }
    table.number("bottom", booster.bottom_station)
      .number("dome", booster.common_dome_station)
      .number("oxygen_height", booster.oxygen_height)
      .number("oxygen_mass", booster.oxygen_mass)
      .number("tube_length", booster.tube_length)
      .number("tube_mass", booster.tube_mass)
      .number("ullage", booster.ullage_fraction);
    for (const auto* const structure :
      {&data.ship_structure, &data.booster_structure})
    {
      // One coordinate whose shape is any function of the station.
      const auto particles = structure->template particles<1>(
        [](const double station)
        {
          BeamSection<double, 1> section {
            BeamSection<double, 1>::undeformed(station)};
          section.axial[0] = 0.3;
          section.lateral_y[0] = 1.0e-4 * station * station;
          section.lateral_z[0] = 0.02 * station - 0.4;
          section.slope_y[0] = 2.0e-4 * station;
          section.slope_z[0] = 0.02;
          return std::optional {section};
        });
      emit_integrals(
        table, structure == &data.ship_structure ? "ship_" : "booster_",
        ShapeIntegrals<double, 1>::from_particles(
          particles.data(), static_cast<int>(particles.size())));
    }
    table.end_row();
  }
}

constexpr Configuration configurations[] {
  Configuration::FullStack, Configuration::Booster, Configuration::Ship,
  Configuration::ShipWithPayload};

void emit_beams()
{
  Table table {"Flight/Starship/Structure.h, Vehicle.h"};
  for (const Factors& factors : {ONES, VARIED})
  {
    const Starship<double> data {varied(factors)};
    for (int k {0}; k < 4; ++k)
    {
      for (const double share : {1.0, 0.3, 0.02})
      {
        MainPropellant<double> propellant {data.full_propellant()};
        propellant.booster_oxygen *= share;
        propellant.booster_methane *= share;
        if (k != 0)
        {
          propellant.ship_oxygen *= share;
          propellant.ship_methane *= share;
        }
        const auto beam = data.beam(configurations[k], propellant);
        const Dynamics::StructuralModes::BendingModes<double> modes {
          beam, beam_model<double>(), 3};
        table.numbers("factor", factors).number("configuration", k)
          .number("share", share).number("mass", beam.total_mass())
          .number("aft", beam.aft_station()).number("fore", beam.fore_station())
          .numbers("frequency", modes.angular_frequencies());
        table.end_row();
      }
    }
  }
}

template <int N>
void emit_section(
  Table& table,
  const std::string& name,
  const BeamSection<double, N>& section)
{
  table.number(name + "station", section.station)
    .numbers(name + "axial", section.axial)
    .numbers(name + "y", section.lateral_y)
    .numbers(name + "z", section.lateral_z)
    .numbers(name + "slope_y", section.slope_y)
    .numbers(name + "slope_z", section.slope_z);
}

template <int N>
void emit_vehicle(Table& table, const ShapedVehicle<double, N>& shaped)
{
  const auto& vehicle = *shaped.vehicle;
  emit_integrals(table, "", vehicle.structure_integrals);
  table.matrix("geometric", vehicle.structure_geometric_stiffness)
    .matrix("stiffness", vehicle.structural_model.stiffness)
    .matrix("damping", vehicle.structural_model.damping);
  emit_section(table, "sensor_", vehicle.sensor_section);
  emit_section(table, "engine_", vehicle.engine_sections[0].section);
  table.matrix("products", vehicle.engine_sections[0].slope_products);
  for (int k {0}; k < 5; ++k)
  {
    // Stages alone have fewer tanks than the stack.
    if (k >= vehicle.tank_count)
    {
      break;
    }
    const auto& tank = vehicle.tanks[k];
    for (const int i : {0, 7, tank.knot_count - 1})
    {
      const auto& knot = tank.knots[i];
      const std::string name {
        "tank" + std::to_string(k) + "_knot" + std::to_string(i) + "_"};
      emit_integrals(table, name, knot.integrals);
      table.matrix(name + "geometric", knot.geometric_stiffness)
        .number(name + "slosh_mass", knot.slosh_mass)
        .number(name + "spring", knot.slosh_stiffness_per_acceleration)
        .number(name + "holding", knot.holding_stiffness_per_acceleration)
        .number(name + "viscous", knot.viscous_damping)
        .number(name + "baffle", knot.baffle_damping);
    }
  }
}

void emit_stack()
{
  Table table {"Flight/Starship/Vehicle.h"};
  for (const Factors& factors : {ONES, VARIED})
  {
    table.numbers("factor", factors);
    emit_vehicle(table, varied(factors).full_stack());
    table.end_row();
  }
}

/// The booster has three tanks and the ship four, so one table each.
void emit_booster()
{
  Table table {"Flight/Starship/Vehicle.h"};
  for (const Factors& factors : {ONES, VARIED})
  {
    table.numbers("factor", factors);
    emit_vehicle(table, varied(factors).booster_alone());
    table.end_row();
  }
}

void emit_ship()
{
  Table table {"Flight/Starship/Vehicle.h"};
  for (const Factors& factors : {ONES, VARIED})
  {
    for (const bool with_payload : {false, true})
    {
      table.numbers("factor", factors)
        .number("with_payload", with_payload ? 1.0 : 0.0);
      emit_vehicle(table, varied(factors).ship_alone(with_payload));
      table.end_row();
    }
  }
}

AerodynamicEnvironment<double> air_at(const double altitude)
{
  return AerodynamicEnvironment<double>::create(
    Atmosphere::Earth::us_standard_atmosphere_1976<double>()
      .state_at_altitude(altitude), 900.0);
}

void emit_aerodynamics()
{
  Table table {"Flight/Starship/AerodynamicShape.h"};
  constexpr double cases[][4] {
    {500.0, 80.0, 0.02, -0.01},
    {12.0e3, 470.0, 0.1, 0.03},
    {60.0e3, 5500.0, 1.2, 0.02},
    {5.0e3, 90.0, 1.6, -0.1},
    {30.0e3, 1500.0, 3.0, 0.05}};
  const std::vector<double> deflections {
    0.1, -0.2, 0.3, 0.5, 0.7, 1.1, 0.9};
  for (const Factors& factors : {ONES, VARIED_AGAIN})
  {
    const Starship<double> data {varied(factors)};
    const std::array<AerodynamicParts<double>, 3> shapes {
      stack_aerodynamics(data.booster, data.ship, data.unpublished),
      booster_aerodynamics(data.booster, data.unpublished),
      ship_aerodynamics(data.ship, data.unpublished)};
    for (std::size_t k {0}; k < 3; ++k)
    {
      for (const auto& c : cases)
      {
        const auto environment = air_at(c[0]);
        const Vector3<double> velocity {{
          c[1] * std::cos(c[2]) * std::cos(c[3]),
          c[1] * std::sin(c[3]),
          c[1] * std::sin(c[2]) * std::cos(c[3])}};
        const auto load =
          rigid_load(shapes[k], velocity, deflections, environment);
        const std::vector<double> flaps {
          deflections.begin() + 3, deflections.end()};
        // Only the ship alone is flown without engines at every angle.
        const std::vector<double> trims {k != 2 ? std::vector<double> {} :
          stable_trim_angles<double>(
            [&](const double angle)
            {
              return pitching_moment<double>(
                shapes[k], {{22.5, 0.0, 0.1}}, angle, c[1], flaps,
                environment);
            },
            0.0, std::numbers::pi)};
        table.numbers("factor", factors)
          .number("shape", static_cast<double>(k))
          .number("altitude", c[0]).vector("velocity", velocity)
          .number("speed", c[1])
          .vector("force", load.force).vector("moment", load.moment)
          .number("strips", static_cast<double>(shapes[k].strips.size()))
          .number("trims", static_cast<double>(trims.size()))
          .number("trim", trims.empty() ? 0.0 : trims.front());
        table.end_row();
      }
    }
  }
}

/// One loop: what the plane is, what the loop does at some frequencies, and its
/// margins.
template <int N>
void emit_loop(
  Table& table,
  const Starship<double>& data,
  const ShapedVehicle<double, N>& shaped,
  const int configuration,
  const double fullness,
  const double thrust,
  const double speed,
  const double altitude,
  const ControlData<double>& gains)
{
  const auto& vehicle = *shaped.vehicle;
  double full[Flight::Simulation::TANK_CAPACITY];
  vehicle.full_tanks(full);
  double dry[Flight::Simulation::TANK_CAPACITY];
  vehicle.dry_tanks(dry);
  Loading<double> loading {{}, thrust, 0.4 * thrust, 0.05 * thrust};
  for (int k {0}; k < vehicle.tank_count; ++k)
  {
    loading.tank_masses.push_back(dry[k] + fullness * (full[k] - dry[k]));
  }
  std::optional<AirStream<double>> air;
  if (speed > 0.0)
  {
    air = AirStream<double> {speed, air_at(altitude)};
  }
  const PitchLoop<double> loop {
    PitchPlane<double> {vehicle, loading, air},
    ControlDesign<double>::make(gains, data.unpublished, 0.02)};
  const auto margins = loop.margins();
  const auto [up, down] = margins.gain_margins();
  const auto [side_force, pressure_center] = loop.plane.normal_force_slope();
  table.number("configuration", configuration).number("fullness", fullness)
    .number("thrust", thrust).number("speed", speed)
    .number("altitude", altitude)
    .number("natural_frequency", gains.natural_frequency)
    .number("damping_ratio", gains.damping_ratio)
    .number("low_pass_frequency", gains.low_pass_frequency)
    .number("low_pass_damping", gains.low_pass_damping)
    .number("acceleration", loop.plane.axial_acceleration())
    .number("center", loop.plane.center_of_mass())
    .number("inertia", loop.plane.inertia())
    .number("side_force", side_force)
    .number("pressure_center", speed > 0.0 ? pressure_center : 0.0)
    .number("instability", loop.plane.aerodynamic_instability())
    .number("effectiveness", loop.plane.control_effectiveness())
    .number("first_bending", loop.plane.free_angular_frequencies()[2])
    .number("second_bending", loop.plane.free_angular_frequencies()[3])
    .number("highest",
      highest_angular_frequency(vehicle, loading.tank_masses));
  int i {0};
  for (const double w : {0.1, 1.0, 2.2, 5.0, 20.0})
  {
    const auto gain = loop.loop_gain(w);
    const std::string name {"gain" + std::to_string(i++) + "_"};
    table.number(name + "real", gain.real)
      .number(name + "imaginary", gain.imaginary);
  }
  table.number("phase_margin", margins.phase_margin().value_or(0.0))
    .number("gain_up", up.value_or(0.0)).number("gain_down", down.value_or(0.0))
    .number("unstable_poles", margins.unstable_poles);
  table.end_row();
}

void emit_stability()
{
  Table table {"Flight/Starship/LinearStability.h"};
  const Starship<double> data {Starship<double>::version_3()};
  using Control = ControlData<double>;
  const auto stack = data.full_stack();
  emit_loop(
    table, data, stack, 0, 1.0, 8.0e7, 0.0, 0.0, Control::stack_at_lift_off());
  emit_loop(
    table, data, stack, 0, 0.55, 8.4e7, 480.0, 13.0e3,
    Control::stack_at_greatest_dynamic_pressure());
  emit_loop(
    table, data, stack, 0, 0.55, 8.4e7, 480.0, 13.0e3,
    Control::from_numbers(1.5, 0.3, 9.0, 0.5));
  const auto booster = data.booster_alone();
  emit_loop(
    table, data, booster, 1, 0.05, 7.0e6, 300.0, 3.0e3,
    Control::booster_alone());
  const auto ship = data.ship_alone(false);
  emit_loop(
    table, data, ship, 2, 0.8, 1.5e7, 0.0, 0.0,
    Control::from_numbers(1.0, 0.7, 12.0, 0.8));
  const auto loaded = data.ship_alone(true);
  emit_loop(
    table, data, loaded, 3, 0.5, 1.5e7, 0.0, 0.0, Control::ship_in_ascent());
  // Engines 20 m ahead of O, where the axis has shortened when it bends.
  const auto displaced = data.full_stack();
  for (int i {0}; i < displaced.vehicle->engine_section_count; ++i)
  {
    auto& engines = displaced.vehicle->engine_sections[i];
    if (!displaced.shapes.section(20.0, engines.section) ||
      !displaced.shapes.slope_products(20.0, engines.slope_products))
    {
      throw std::logic_error {"no shapes at 20 m"};
    }
  }
  emit_loop(
    table, data, displaced, 4, 0.55, 8.4e7, 0.0, 0.0,
    Control::stack_at_lift_off());
}

struct NamedTable
{
  const char* name;
  void (*emit)();
};

const NamedTable tables[] {
  {"data", emit_data},
  {"engines", emit_engines},
  {"outline", emit_outline},
  {"slosh", emit_slosh},
  {"stages", emit_stages},
  {"beams", emit_beams},
  {"stack", emit_stack},
  {"booster", emit_booster},
  {"ship", emit_ship},
  {"aerodynamics", emit_aerodynamics},
  {"stability", emit_stability}};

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
  std::fprintf(stderr, "usage: emit_starship_golden list|<name of a table>\n");
  return 1;
}
