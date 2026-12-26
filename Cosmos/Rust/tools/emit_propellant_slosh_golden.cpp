//------------------------------------------------------------------------------
/// \file emit_propellant_slosh_golden.cpp
/// \brief Golden vectors of the slosh model, from
///   Cosmos/Source/Dynamics/PropellantSlosh, for the Rust twin
///   cosmos_dynamics::propellant_slosh.
///
/// Tables:
///   system     tanks from empty to full, and the equivalent system
///   springs    the spring at an instant, or the reason why there is none
///   functions  the free functions, one per row
///
/// Build and run: Cosmos/Rust/tools/emit_vehicle_golden.sh propellant_slosh
//------------------------------------------------------------------------------
#include "Dynamics/PropellantSlosh/LateralSlosh.h"

#include <cstdio>
#include <initializer_list>
#include <string>

using namespace Dynamics::PropellantSlosh;

namespace
{

constexpr int modes {3};
using System = LateralSlosh<double, modes>;

const char* name_of(const SurfaceLocation location)
{
  switch (location)
  {
    case SurfaceLocation::Empty: return "Empty";
    case SurfaceLocation::Annulus: return "Annulus";
    case SurfaceLocation::LowerDome: return "LowerDome";
    case SurfaceLocation::Barrel: return "Barrel";
    case SurfaceLocation::UpperDome: return "UpperDome";
    case SurfaceLocation::Full: return "Full";
  }
  return "";
}

const char* name_of(const SloshRegime regime)
{
  switch (regime)
  {
    case SloshRegime::Linear: return "Linear";
    case SloshRegime::NoFreeSurface: return "NoFreeSurface";
    case SloshRegime::BulkheadNearSurface: return "BulkheadNearSurface";
    case SloshRegime::Unsettled: return "Unsettled";
    case SloshRegime::CapillaryInfluenced: return "CapillaryInfluenced";
    case SloshRegime::LargeSurfaceTilt: return "LargeSurfaceTilt";
  }
  return "";
}

void print(const std::initializer_list<double> values)
{
  for (const double value : values)
  {
    std::printf("\t%.17g", value);
  }
}

/// Liquids at their normal boiling points, rounded: note, section 16.
struct Liquid
{
  double density;
  double kinematic_viscosity;
  double surface_tension;
};

constexpr Liquid oxygen {1141.2, 1.706e-7, 0.01315};
constexpr Liquid methane {422.4, 2.765e-7, 0.01292};

struct Tank
{
  TankGeometry<double> geometry;
  Liquid liquid;
};

/// Tanks of 9 m diameter with every kind of end.
const Tank tanks[] {
  {make_upright_cylinder(4.5, 20.0), oxygen},
  {make_tank_geometry(4.5, 3.18, 12.0, 3.18), oxygen},
  {make_tank_geometry(4.5, 4.5, 0.0, 4.5), oxygen},
  {make_tank_geometry(4.5, 0.0, 2.0, 9.0), methane},
  {make_tank_geometry(4.5, -3.0, 14.0, 2.5), methane},
  {make_tank_geometry(4.5, 1.0, 0.5, 0.0), methane}};

void print_input(const Tank& tank, const double mass)
{
  std::printf("%.17g", tank.geometry.radius);
  print({
    tank.geometry.lower_dome_height,
    tank.geometry.barrel_length,
    tank.geometry.upper_dome_height,
    tank.liquid.density,
    tank.liquid.kinematic_viscosity,
    tank.liquid.surface_tension,
    mass});
}

System evaluate(const Tank& tank, const double mass)
{
  return System::evaluate(
    tank.geometry,
    make_liquid_state_with_mass(
      tank.geometry,
      tank.liquid.density,
      tank.liquid.kinematic_viscosity,
      tank.liquid.surface_tension,
      mass));
}

double mass_at(const Tank& tank, const double fill)
{
  return tank.liquid.density * tank.geometry.capacity() * fill;
}

constexpr const char* input_columns {
  "radius\tlower\tbarrel\tupper\tdensity\tviscosity\ttension\tmass"};

void emit_system()
{
  std::printf("# source: Cosmos/Source/Dynamics/PropellantSlosh/LateralSlosh.h"
    ", LateralSlosh::evaluate; SI\n");
  std::printf("%s\tlocation\tbulkhead\tapproximate\tlevel\tsurface_radius"
    "\tcentroid\tdepth\tgroup_coefficient\tminimum_axial\trigid_mass"
    "\trigid_station\trigid_inertia\tlower_particle\tupper_particle",
    input_columns);
  for (int n {1}; n <= modes; ++n)
  {
    std::printf("\tmass_%d\tstation_%d\tlambda_%d\twave_%d\tfactor_%d",
      n, n, n, n, n);
  }
  std::printf("\n");
  for (const Tank& tank : tanks)
  {
    for (const double fill : {0.0, 1.0e-9, 1.0e-4, 0.02, 0.1, 0.3, 0.5, 0.7,
      0.9, 0.98, 0.9999, 1.0})
    {
      const double mass {mass_at(tank, fill)};
      const System s {evaluate(tank, mass)};
      double particles[2];
      s.rigid_mass_particle_stations(particles);
      print_input(tank, mass);
      std::printf("\t%s\t%d\t%d", name_of(s.surface.location),
        s.bulkhead_near_surface, s.equal_volume_approximation);
      print({
        s.surface.station,
        s.surface.radius,
        s.surface.centroid_station,
        s.equivalent_depth,
        s.viscous_group_coefficient,
        s.minimum_axial_acceleration,
        s.rigid_mass,
        s.rigid_mass_station,
        s.rigid_mass_inertia,
        particles[0],
        particles[1]});
      for (const SloshMode<double>& mode : s.modes)
      {
        print({
          mode.mass,
          mode.station,
          mode.frequency_squared_per_acceleration,
          mode.wave_height_per_displacement,
          mode.viscous_damping_factor});
      }
      std::printf("\n");
    }
  }
}

/// Columns after the regime are zero where there is no spring.
void emit_springs()
{
  std::printf("# source: Cosmos/Source/Dynamics/PropellantSlosh/LateralSlosh.h"
    ", LateralSlosh::springs, ring_baffle_damping; SI\n");
  std::printf("%s\taxial\tlateral\tring_station\tring_width\twave_height"
    "\tbaffle_ratio\tbaffle_tested\tregime", input_columns);
  for (int n {1}; n <= modes; ++n)
  {
    std::printf("\tfrequency_%d\tratio_%d\tstiffness_%d\tdamping_%d",
      n, n, n, n);
  }
  std::printf("\n");
  for (const Tank& tank : tanks)
  {
    for (const double fill : {0.05, 0.12, 0.4, 0.8, 1.0})
    {
      const double mass {mass_at(tank, fill)};
      System s {evaluate(tank, mass)};
      const RingBaffle<double> ring {make_ring_baffle(
        tank.geometry,
        tank.geometry.barrel_base_station()
          + 0.2 * tank.geometry.barrel_length,
        0.35)};
      const double wave_height {0.6};
      const DampingEstimate<double> baffle {
        s.ring_baffle_damping(&ring, 1, wave_height)};
      s.modes[0].baffle_damping_ratio = baffle.damping_ratio;
      for (const double axial : {-3.0, 0.0, 2.0e-5, 0.3, 9.80665, 35.0})
      {
        for (const double lateral : {0.0, -2.0})
        {
          SloshSpring<double> springs[modes] {};
          const SloshRegime regime {s.springs(axial, lateral, springs)};
          print_input(tank, mass);
          print({
            axial,
            lateral,
            ring.station,
            ring.width,
            wave_height,
            baffle.damping_ratio});
          std::printf(
            "\t%d\t%s", baffle.within_tested_range, name_of(regime));
          for (const SloshSpring<double>& spring : springs)
          {
            print({
              spring.natural_frequency,
              spring.damping_ratio,
              spring.stiffness,
              spring.damping});
          }
          std::printf("\n");
        }
      }
    }
  }
}

/// One row per call: name, up to five arguments, value, and whether the value
/// is inside the range of the tests (one if the function does not say).
void emit_functions()
{
  std::printf("# source: Cosmos/Source/Dynamics/PropellantSlosh/Cylinder.h"
    ", Damping.h, Tank.h; SI\n");
  std::printf("function\tx1\tx2\tx3\tx4\tx5\tvalue\ttested\n");
  const auto row = [](
    const char* const name,
    const std::initializer_list<double> arguments,
    const double value,
    const bool tested = true)
  {
    std::printf("%s", name);
    print(arguments);
    for (std::size_t i {arguments.size()}; i < 5; ++i)
    {
      std::printf("\t0");
    }
    std::printf("\t%.17g\t%d\n", value, tested);
  };
  constexpr double radius {4.5};
  for (int mode {0}; mode < lateral_mode_count; ++mode)
  {
    const double root {lateral_mode_root(mode)};
    row("root", {static_cast<double>(mode)}, root);
    for (const double depth : {0.001, 0.4, 3.0, 14.0})
    {
      const double lambda {
        frequency_squared_per_acceleration(root, radius, depth)};
      row("lambda", {root, radius, depth}, lambda);
      row("volume", {root, radius, lambda}, slosh_volume(root, radius, lambda));
      row("submergence", {root, radius, depth},
        slosh_mass_submergence(root, radius, depth));
      row("wave", {root, radius, lambda},
        wave_height_per_displacement(root, radius, lambda));
      row("laminar", {root, depth / radius},
        laminar_damping_factor(root, depth / radius));
    }
    for (const double ratio : {0.0, 0.3, 0.9, 1.0})
    {
      row("constriction", {static_cast<double>(mode), ratio},
        constriction_factor(mode, ratio));
    }
  }
  for (const double depth : {0.001, 0.02, 0.2, 1.0, 4.0, 15.0, 60.0})
  {
    row("inertia", {radius, depth}, contained_liquid_inertia(radius, depth));
    row("measured", {depth / radius},
      measured_fundamental_damping_factor(depth / radius));
  }
  for (const double viscosity : {0.0, 1.706e-7, 1.0e-3})
  {
    for (const double axial : {1.0e-4, 1.0, 30.0})
    {
      row("group", {viscosity, radius, axial},
        viscous_group(viscosity, radius, axial));
    }
  }
  for (const double submergence : {0.2, 0.5, 1.5, 6.5, 7.9})
  {
    row("decay", {radius, 8.0, submergence},
      vertical_flow_decay(radius, 8.0, submergence));
    for (const double width : {0.1, 0.4, 0.8})
    {
      for (const double height : {-0.7, 0.0, 0.01, 0.3, 1.1})
      {
        const DampingEstimate<double> estimate {
          ring_damping(radius, 8.0, submergence, width, height)};
        row("ring", {radius, 8.0, submergence, width, height},
          estimate.damping_ratio, estimate.within_tested_range);
      }
    }
  }
}

} // namespace

int main(const int argc, const char* const* const argv)
{
  const std::string table {argc > 1 ? argv[1] : ""};
  if (table == "list")
  {
    std::printf("system\nsprings\nfunctions\n");
    return 0;
  }
  if (table == "system")
  {
    emit_system();
    return 0;
  }
  if (table == "springs")
  {
    emit_springs();
    return 0;
  }
  if (table == "functions")
  {
    emit_functions();
    return 0;
  }
  std::fprintf(stderr,
    "usage: emit_propellant_slosh_golden list|system|springs|functions\n");
  return 1;
}
