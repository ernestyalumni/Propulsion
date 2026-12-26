//------------------------------------------------------------------------------
/// \file emit_thrust_chamber_golden.cpp
/// \brief Golden vectors of the injector, the chamber and its wall from the C++
///   reference (Cosmos/Source/Propulsion/LiquidRocketEngine/ThrustChamber), for
///   the Rust twin (cosmos_propulsion::liquid_engine::thrust_chamber).
///
///   Cosmos/Rust/tools/emit_vehicle_golden.sh thrust_chamber
///   Cosmos/Rust/tools/emit_vehicle_golden.sh thrust_chamber --check
///
/// orifice             a fluid, C_d and two pressures, then the flow and what
///                     follows from it; `choked` where a jet has no speed
/// holes               an area and a pattern, then the holes; none if refused
/// elements            two impinging jets, then a coaxial element
/// swirl               an element and a pressure drop, then its film
/// finite_contraction  a chamber, then the nozzle entrance and the face
/// geometry            a thrust and proportions, then the chamber
/// strength            the points of the table, then values between them
/// wall                a channel wall, its material and its load, then stresses
///                     and the least margin with the strength of that table
/// design              requirements, then the design; refused ones have
///                     `accepted` = 0 and no more
///
/// Columns are inputs first, then outputs. Never regenerate these to make a
/// failing Rust comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Propulsion/LiquidRocketEngine/ThrustChamber/ChamberDesign.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/ChamberGeometry.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/CoaxialElement.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/FiniteContraction.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/ImpingingJets.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/MaterialStrength.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Orifice.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/SwirlElement.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/WallStress.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <numbers>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace Propulsion::LiquidRocketEngine::ThrustChamber;

using Propulsion::SolidRocketMotor::critical_pressure_ratio;

namespace
{

constexpr double degree {std::numbers::pi / 180.0};

void print_header(
  const std::string& header,
  const std::vector<std::string>& columns)
{
  std::printf(
    "# source: Cosmos/Source/Propulsion/LiquidRocketEngine/ThrustChamber/%s\n",
    header.c_str());
  const char* separator {""};
  for (const std::string& column : columns)
  {
    std::printf("%s%s", separator, column.c_str());
    separator = "\t";
  }
  std::printf("\n");
}

void print_row(const std::vector<double>& values)
{
  const char* separator {""};
  for (const double value : values)
  {
    std::printf("%s%.17g", separator, value);
    separator = "\t";
  }
  std::printf("\n");
}

/// Numbers from the minimal standard generator. The C++ standard fixes its
/// sequence, so every machine writes the same inputs.
class Draw
{
  public:

    explicit Draw(const unsigned int seed):
      engine_{seed}
    {}

    double between(const double low, const double high)
    {
      return low + (high - low) * (static_cast<double>(engine_()) /
        static_cast<double>(std::minstd_rand::max()));
    }

    template <typename Value>
    const Value& one_of(const std::vector<Value>& values)
    {
      return values[engine_() % values.size()];
    }

  private:

    std::minstd_rand engine_;
};

/// A liquid as its density, or a gas as temperature, molar mass and gamma.
struct FluidData
{
  bool is_gas;
  double density_or_temperature;
  double molar_mass;
  double heat_capacity_ratio;

  InjectedFluid<double> fluid() const
  {
    if (is_gas)
    {
      return CombustionProducts<double> {
        density_or_temperature,
        molar_mass,
        heat_capacity_ratio};
    }
    return IncompressibleLiquid<double> {density_or_temperature};
  }
};

/// Oxygen, kerosene and methane, then exhausts and gases in round numbers.
const std::vector<FluidData> fluids {
  {false, 1140.0, 0.0, 0.0},
  {false, 810.0, 0.0, 0.0},
  {false, 424.0, 0.0, 0.0},
  {true, 750.0, 0.032, 1.33},
  {true, 850.0, 0.018, 1.2},
  {true, 300.0, 0.002016, 1.4},
  {true, 3000.0, 0.02, 1.05},
  {true, 700.0, 0.04, 5.0 / 3.0}};

void emit_orifice()
{
  print_header(
    "Orifice.h",
    {"is_gas", "density_or_temperature", "molar_mass", "heat_capacity_ratio",
      "discharge_coefficient", "manifold_pressure", "face_pressure",
      "mass_flux", "manifold_pressure_of_that_flux", "flow_sensitivity",
      "jet_velocity"});
  for (const FluidData& data : fluids)
  {
    const InjectedFluid<double> fluid {data.fluid()};
    const double critical {
      data.is_gas ? critical_pressure_ratio(data.heat_capacity_ratio) : 0.5};
    for (const auto& [coefficient, manifold] : {
      std::pair {0.62, 6.0e6}, std::pair {1.0, 3.45e7}})
    {
      for (const double ratio : {0.0, 0.3, critical - 1.0e-6,
        critical + 1.0e-6, 0.65, 0.8, 0.95, 0.999})
      {
        const double face {ratio * manifold};
        const double flux {fluid.mass_flux(coefficient, manifold, face)};
        std::printf(
          "%d\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t%.17g\t",
          data.is_gas ? 1 : 0,
          data.density_or_temperature,
          data.molar_mass,
          data.heat_capacity_ratio,
          coefficient,
          manifold,
          face,
          flux,
          fluid.manifold_pressure(coefficient, flux, face),
          fluid.flow_sensitivity(stiffness_ratio(manifold - face, face)));
        if (data.is_gas && ratio < critical)
        {
          std::printf("choked\n");
        }
        else
        {
          std::printf(
            "%.17g\n",
            fluid.jet_velocity(coefficient, manifold, face));
        }
      }
    }
  }
}

void emit_holes()
{
  print_header(
    "Orifice.h",
    {"area", "discharge_coefficient", "target_diameter",
      "orifices_per_element", "count", "diameter", "total_area"});
  Draw draw {1};
  for (int row {0}; row < 60; ++row)
  {
    const double area {draw.between(1.0e-6, 1.0e-4) *
      draw.one_of(std::vector<double> {1.0, 30.0, 1000.0})};
    const double coefficient {draw.between(0.6, 1.0)};
    const double diameter {draw.between(4.0e-4, 1.2e-2)};
    const std::size_t per_element {
      draw.one_of(std::vector<std::size_t> {1, 2, 3, 5})};
    std::optional<OrificeGroup<double>> holes {};
    try
    {
      holes = OrificeGroup<double>::for_area(
        area,
        OrificePattern<double> {coefficient, diameter, per_element});
    }
    catch (const std::invalid_argument&)
    {
    }
    print_row({
      area,
      coefficient,
      diameter,
      static_cast<double>(per_element),
      holes ? static_cast<double>(holes->count()) : 0.0,
      holes ? holes->diameter() : 0.0,
      holes ? holes->total_area() : 0.0});
  }
}

void emit_elements()
{
  print_header(
    "ImpingingJets.h, CoaxialElement.h",
    {"oxidizer_flow", "oxidizer_velocity", "oxidizer_inclination", "fuel_flow",
      "fuel_velocity", "fuel_inclination", "post_area", "post_wall",
      "annulus_area", "axial_momentum", "transverse_momentum", "deflection",
      "mean_velocity", "kinetic_power_lost", "axial_oxidizer_inclination",
      "axial_fuel_inclination", "post_inner_radius", "post_outer_radius",
      "annulus_gap", "post_area_of_the_element", "annulus_area_of_the_element",
      "momentum_flux_ratio"});
  Draw draw {2};
  for (int row {0}; row < 40; ++row)
  {
    const Jet<double> oxidizer {
      draw.between(0.01, 2.0),
      draw.between(10.0, 60.0),
      draw.between(0.0, 60.0) * degree};
    const Jet<double> fuel {
      draw.between(0.01, 2.0),
      draw.between(10.0, 400.0),
      draw.between(0.0, 29.0) * degree};
    const JetResultant<double> spray {impinge(oxidizer, fuel)};
    // The angle between the two jets stays below 90 degrees, so both answers
    // exist.
    const auto [oxidizer_axial, fuel_axial] = axial_impingement_angles(
      oxidizer.momentum(),
      fuel.momentum(),
      oxidizer.inclination() + fuel.inclination());
    const double post_area {draw.between(1.0e-6, 1.0e-4)};
    const double post_wall {draw.between(2.0e-4, 2.0e-3)};
    const double annulus_area {draw.between(1.0e-9, 1.0e-4)};
    const CoaxialElement<double> element {
      CoaxialElement<double>::from_areas(post_area, post_wall, annulus_area)};
    print_row({
      oxidizer.mass_flow(),
      oxidizer.velocity(),
      oxidizer.inclination(),
      fuel.mass_flow(),
      fuel.velocity(),
      fuel.inclination(),
      post_area,
      post_wall,
      annulus_area,
      spray.axial_momentum,
      spray.transverse_momentum,
      spray.deflection,
      spray.mean_velocity,
      spray.kinetic_power_lost,
      oxidizer_axial,
      fuel_axial,
      element.post_inner_radius(),
      element.post_outer_radius(),
      element.annulus_gap(),
      element.post_area(),
      element.annulus_area(),
      momentum_flux_ratio(
        fuel.mass_flow() / (fuel.velocity() * element.annulus_area()),
        fuel.velocity(),
        oxidizer.mass_flow() / (oxidizer.velocity() * element.post_area()),
        oxidizer.velocity())});
  }
}

void emit_swirl()
{
  print_header(
    "SwirlElement.h",
    {"nozzle_radius", "swirl_arm", "inlet_area", "density", "pressure_drop",
      "geometric_characteristic", "mass_flow", "filling_coefficient",
      "discharge_coefficient", "gas_core_radius", "film_thickness",
      "axial_velocity", "core_swirl_velocity", "spray_half_angle",
      "characteristic_of_that_filling", "nozzle_radius_for_that_flow"});
  Draw draw {3};
  for (const double characteristic :
    {1.0e-6, 1.0e-3, 0.05, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 15.0, 40.0, 1.0e3,
      1.0e6, 1.0e9})
  {
    for (int i {0}; i < 2; ++i)
    {
      const double radius {draw.between(5.0e-4, 1.0e-2)};
      const double arm {radius * draw.between(0.8, 4.0)};
      const double inlet_area {
        std::numbers::pi * radius * arm / characteristic};
      const IncompressibleLiquid<double> liquid {draw.between(70.0, 1200.0)};
      const double drop {draw.between(1.0e5, 8.0e6)};
      const SwirlElement<double> element {radius, arm, inlet_area};
      const SwirlFlow<double> film {element.flow(liquid, drop)};
      print_row({
        radius,
        arm,
        inlet_area,
        liquid.density(),
        drop,
        element.geometric_characteristic(),
        film.mass_flow,
        film.filling_coefficient,
        film.discharge_coefficient,
        film.gas_core_radius,
        film.film_thickness,
        film.axial_velocity,
        film.core_swirl_velocity,
        film.spray_half_angle,
        geometric_characteristic(film.filling_coefficient),
        swirl_nozzle_radius(film.mass_flow, liquid, drop, characteristic)});
    }
  }
}

void emit_finite_contraction()
{
  print_header(
    "FiniteContraction.h",
    {"chamber_pressure", "characteristic_velocity", "heat_capacity_ratio",
      "contraction_ratio", "gas_momentum_flux", "liquid_momentum_coefficient",
      "mach", "pressure", "velocity", "impulse", "stagnation_pressure_ratio",
      "injector_face_pressure"});
  Draw draw {4};
  for (const double gamma : {1.02, 1.1, 1.14, 1.2, 1.24, 1.4, 5.0 / 3.0})
  {
    for (const double contraction :
      {1.0, 1.0000001, 1.0005, 1.02, 1.3, 1.58, 2.5, 4.0, 12.0, 1.0e3})
    {
      const double pressure {draw.between(5.0e5, 3.5e7)};
      const double velocity {draw.between(1400.0, 2400.0)};
      const NozzleEntranceState<double> entrance {
        nozzle_entrance_state(pressure, velocity, gamma, contraction)};
      const double gas_flux {draw.between(0.0, 0.1) * pressure};
      const double coefficient {draw.between(0.0, 0.05) * std::sqrt(pressure)};
      print_row({
        pressure,
        velocity,
        gamma,
        contraction,
        gas_flux,
        coefficient,
        entrance.mach,
        entrance.pressure,
        entrance.velocity,
        entrance.impulse,
        rayleigh_stagnation_pressure_ratio(entrance.mach, gamma),
        injector_face_pressure(entrance.impulse, gas_flux, coefficient)});
    }
  }
}

void emit_geometry()
{
  print_header(
    "ChamberGeometry.h",
    {"thrust", "thrust_coefficient", "chamber_pressure", "contraction_ratio",
      "convergent_half_angle", "characteristic_length",
      "characteristic_velocity", "heat_capacity_ratio", "throat_area",
      "throat_radius", "chamber_radius", "chamber_area", "cylinder_length",
      "convergent_length", "cylinder_volume", "convergent_volume", "volume",
      "length", "wall_area", "radius_in_the_cone", "stay_time"});
  Draw draw {5};
  for (int row {0}; row < 40; ++row)
  {
    const double thrust {
      draw.one_of(std::vector<double> {1.0e2, 5.0e4, 2.0e6, 7.0e6})};
    const double coefficient {draw.between(1.2, 1.95)};
    const double pressure {draw.between(1.0e6, 3.5e7)};
    const double contraction {
      row % 8 == 0 ? 1.0 : draw.between(1.05, 8.0)};
    const double angle {draw.between(20.0, 70.0) * degree};
    const double characteristic_length {draw.between(1.8, 3.0)};
    const double velocity {draw.between(1400.0, 2400.0)};
    const double gamma {draw.between(1.08, 1.35)};
    const double throat_area {
      throat_area_for_thrust(thrust, coefficient, pressure)};
    const ChamberGeometry<double> chamber {
      ChamberGeometry<double>::from_characteristic_length(
        throat_area,
        contraction,
        angle,
        characteristic_length)};
    print_row({
      thrust,
      coefficient,
      pressure,
      contraction,
      angle,
      characteristic_length,
      velocity,
      gamma,
      throat_area,
      chamber.throat_radius(),
      chamber.chamber_radius(),
      chamber.chamber_area(),
      chamber.cylinder_length(),
      chamber.convergent_length(),
      chamber.cylinder_volume(),
      chamber.convergent_volume(),
      chamber.volume(),
      chamber.length(),
      chamber.wall_area(),
      chamber.radius_at(
        chamber.cylinder_length() + 0.3 * chamber.convergent_length()),
      stay_time(characteristic_length, velocity, gamma)});
  }
}

/// The copper alloy of section 8.5 of the note, NASA/TM-2012-217108, Eq. 6b.
TemperatureDependentStrength<double> copper_alloy_strength()
{
  return TemperatureDependentStrength<double> {
    {{298.0, 156.2e6},
      {473.0, 146.2e6},
      {673.0, 121.7e6},
      {873.0, 83.3e6},
      {1073.0, 31.0e6}}};
}

void emit_strength()
{
  print_header(
    "MaterialStrength.h",
    {"is_point", "temperature", "strength"});
  const TemperatureDependentStrength<double> strength {copper_alloy_strength()};
  for (const StrengthPoint<double>& point : strength.points())
  {
    print_row({1.0, point.temperature, point.strength});
  }
  for (const double temperature :
    {298.0, 299.0, 385.5, 473.0, 500.0, 672.9, 673.0, 700.0, 900.0, 1072.9,
      1073.0})
  {
    print_row({0.0, temperature, strength.at(temperature)});
  }
}

void emit_wall()
{
  print_header(
    "WallStress.h",
    {"elastic_modulus", "thermal_expansion_coefficient", "poisson_ratio",
      "thermal_conductivity", "heat_flux", "channel_width", "thickness",
      "rib_restraint", "coolant_pressure", "gas_pressure",
      "coolant_side_temperature", "inner_radius", "temperature_drop",
      "thermal_bending_stress", "restrained_membrane_stress",
      "mean_hoop_stress", "inner_surface_hoop_stress", "shell_thickness",
      "rib_root_gas_side_hoop", "rib_root_gas_side_axial",
      "rib_root_coolant_side_normal", "rib_root_middle_shear",
      "mid_channel_gas_side_hoop", "mid_channel_gas_side_axial",
      "rib_root_gas_side", "rib_root_coolant_side", "rib_root_middle",
      "mid_channel_gas_side", "mid_channel_coolant_side", "minimum_margin"});
  const TemperatureDependentStrength<double> strength {copper_alloy_strength()};
  Draw draw {6};
  for (int row {0}; row < 60; ++row)
  {
    const WallMaterial<double> material {
      draw.between(9.0e10, 2.1e11),
      draw.between(1.2e-5, 1.9e-5),
      draw.between(0.25, 0.36),
      draw.between(250.0, 390.0)};
    // Every third wall is cold, so that pressure alone has to govern it.
    const double heat_flux {
      row % 3 == 0 ? 0.0 : draw.between(1.0e6, 1.6e8)};
    const double thickness {draw.between(4.0e-4, 1.2e-3)};
    const double width {thickness * draw.between(0.5, 5.0)};
    const ChannelWall<double> wall {width, thickness, draw.between(0.0, 1.0)};
    const double gas_pressure {draw.between(1.0e5, 3.5e7)};
    const double coolant_pressure {gas_pressure * draw.between(0.9, 3.0)};
    const double coolant_side {draw.between(300.0, 600.0)};
    const double drop {material.temperature_drop(heat_flux, thickness)};
    const ChannelWallLoad<double> load {
      coolant_pressure,
      gas_pressure,
      coolant_side + drop,
      coolant_side};
    const double radius {draw.between(0.02, 0.4)};
    const ChannelWallStress<double> at {wall.stress(material, load)};
    print_row({
      material.elastic_modulus(),
      material.thermal_expansion_coefficient(),
      material.poisson_ratio(),
      material.thermal_conductivity(),
      heat_flux,
      width,
      thickness,
      wall.rib_restraint(),
      coolant_pressure,
      gas_pressure,
      coolant_side,
      radius,
      drop,
      material.thermal_bending_stress(drop),
      material.restrained_membrane_stress(drop / 2.0),
      mean_hoop_stress(gas_pressure, radius, thickness),
      inner_surface_hoop_stress(gas_pressure, radius, thickness),
      shell_thickness(gas_pressure, radius, 2.0e8),
      at.rib_root_gas_side.hoop,
      at.rib_root_gas_side.axial,
      at.rib_root_coolant_side.normal,
      at.rib_root_middle.shear,
      at.mid_channel_gas_side.hoop,
      at.mid_channel_gas_side.axial,
      at.rib_root_gas_side.effective(),
      at.rib_root_coolant_side.effective(),
      at.rib_root_middle.effective(),
      at.mid_channel_gas_side.effective(),
      at.mid_channel_coolant_side.effective(),
      wall.minimum_margin(material, load, strength)});
  }
}

/// One propellant of a design, in the order of the columns.
struct SideData
{
  FluidData fluid;
  double stiffness_ratio;
  double discharge_coefficient;
  double target_diameter;
  std::size_t orifices_per_element;
  double jet_inclination;

  InjectorRequirement<double> requirement() const
  {
    return InjectorRequirement<double> {
      fluid.fluid(),
      stiffness_ratio,
      OrificePattern<double> {
        discharge_coefficient,
        target_diameter,
        orifices_per_element},
      jet_inclination};
  }

  std::vector<double> values() const
  {
    return {
      fluid.is_gas ? 1.0 : 0.0,
      fluid.density_or_temperature,
      fluid.molar_mass,
      fluid.heat_capacity_ratio,
      stiffness_ratio,
      discharge_coefficient,
      target_diameter,
      static_cast<double>(orifices_per_element),
      jet_inclination};
  }
};

/// Thrust, p_c, C_F, c*, gamma, mixture ratio, L*, A_c / A_t, half-angle and
/// allowable stress, then the two propellants.
struct DesignData
{
  std::vector<double> chamber;
  SideData oxidizer;
  SideData fuel;
};

SideData random_side(Draw& draw)
{
  return SideData {
    draw.one_of(fluids),
    draw.between(0.05, 0.9),
    draw.between(0.6, 1.0),
    draw.between(1.0e-3, 9.0e-3),
    draw.one_of(std::vector<std::size_t> {1, 2, 3}),
    draw.between(0.0, 45.0) * degree};
}

/// The two worked cases of the note, one with a liquid and a gas, then sets
/// drawn from a range that reaches beyond what can be built.
std::vector<DesignData> design_data()
{
  std::vector<DesignData> data {
    {{50.0e3, 4.826e6, 1.90, 50.0e3 / (1.90 * 15.446), 1.24, 2.30, 1.1, 4.0,
        35.88 * degree, 200.0e6},
      {fluids[0], 0.2, 0.8, 2.0e-3, 2, 25.0 * degree},
      {fluids[1], 0.2, 0.8, 1.5e-3, 2, 25.0 * degree}},
    {{2.0e6, 30.0e6, 1.85, 1800.0, 1.14, 2.0, 1.0, 2.5, 30.0 * degree, 400.0e6},
      {fluids[3], 0.15, 0.85, 8.0e-3, 1, 0.0},
      {fluids[4], 0.20, 0.85, 8.0e-3, 1, 0.0}},
    {{2.0e6, 10.0e6, 1.85, 1800.0, 1.14, 5.5, 1.0, 2.5, 30.0 * degree, 400.0e6},
      {fluids[0], 0.25, 0.7, 4.0e-3, 1, 0.1},
      {fluids[4], 0.20, 0.85, 8.0e-3, 1, 0.0}}};
  Draw draw {7};
  for (int row {0}; row < 120; ++row)
  {
    data.push_back({
      {draw.one_of(std::vector<double> {1.0e3, 2.2e4, 5.0e5, 2.0e6, 1.2e7}),
        draw.between(5.0e5, 3.5e7),
        draw.between(1.2, 1.95),
        draw.between(1400.0, 2400.0),
        draw.between(1.08, 1.35),
        draw.between(0.4, 6.0),
        draw.between(0.6, 2.5),
        draw.between(1.0, 6.0),
        draw.between(20.0, 60.0) * degree,
        draw.between(1.0e8, 5.0e8)},
      random_side(draw),
      random_side(draw)});
  }
  return data;
}

void emit_design()
{
  std::vector<std::string> columns {
    "thrust", "chamber_pressure", "thrust_coefficient",
    "characteristic_velocity", "heat_capacity_ratio", "mixture_ratio",
    "characteristic_length", "contraction_ratio", "convergent_half_angle",
    "allowable_hoop_stress"};
  const std::vector<std::string> sides {"oxidizer", "fuel"};
  for (const std::string& side : sides)
  {
    for (const char* const name : {"is_gas", "density_or_temperature",
      "molar_mass", "heat_capacity_ratio", "stiffness_ratio",
      "discharge_coefficient", "target_diameter", "orifices_per_element",
      "jet_inclination"})
    {
      columns.push_back(side + "_" + name);
    }
  }
  for (const char* const name : {"accepted", "mass_flow", "throat_radius",
    "chamber_radius", "cylinder_length", "mach", "pressure", "velocity",
    "impulse", "injector_face_pressure", "stay_time", "shell_thickness"})
  {
    columns.push_back(name);
  }
  for (const std::string& side : sides)
  {
    for (const char* const name : {"mass_flow", "manifold_pressure",
      "pressure_drop", "jet_velocity", "count", "diameter"})
    {
      columns.push_back(side + "_" + name);
    }
  }
  print_header("ChamberDesign.h", columns);

  for (const DesignData& data : design_data())
  {
    std::vector<double> row {data.chamber};
    for (const SideData* const side : {&data.oxidizer, &data.fuel})
    {
      const std::vector<double> values {side->values()};
      row.insert(row.end(), values.begin(), values.end());
    }
    const std::vector<double>& c {data.chamber};
    try
    {
      const ThrustChamberDesign<double> design {design_thrust_chamber(
        ThrustChamberRequirements<double> {
          c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9],
          data.oxidizer.requirement(),
          data.fuel.requirement()})};
      row.insert(row.end(), {
        1.0,
        design.mass_flow,
        design.geometry.throat_radius(),
        design.geometry.chamber_radius(),
        design.geometry.cylinder_length(),
        design.nozzle_entrance.mach,
        design.nozzle_entrance.pressure,
        design.nozzle_entrance.velocity,
        design.nozzle_entrance.impulse,
        design.injector_face_pressure,
        design.stay_time,
        design.shell_thickness});
      for (const InjectorSide<double>* const side :
        {&design.oxidizer, &design.fuel})
      {
        row.insert(row.end(), {
          side->mass_flow,
          side->manifold_pressure,
          side->pressure_drop,
          side->jet_velocity,
          static_cast<double>(side->orifices.count()),
          side->orifices.diameter()});
      }
    }
    catch (const std::invalid_argument&)
    {
      row.resize(columns.size(), 0.0);
    }
    print_row(row);
  }
}

const std::vector<std::pair<std::string, std::function<void()>>> tables {
  {"orifice", emit_orifice},
  {"holes", emit_holes},
  {"elements", emit_elements},
  {"swirl", emit_swirl},
  {"finite_contraction", emit_finite_contraction},
  {"geometry", emit_geometry},
  {"strength", emit_strength},
  {"wall", emit_wall},
  {"design", emit_design}};

} // namespace

int main(int argument_count, char** arguments)
{
  const std::string name {argument_count == 2 ? arguments[1] : ""};
  for (const auto& [table, emit] : tables)
  {
    if (name == "list")
    {
      std::printf("%s\n", table.c_str());
    }
    else if (name == table)
    {
      emit();
      return 0;
    }
  }
  if (name != "list")
  {
    std::fprintf(stderr, "usage: %s list | <table>\n", arguments[0]);
    return 1;
  }
  return 0;
}
