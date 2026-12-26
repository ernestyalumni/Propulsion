//------------------------------------------------------------------------------
/// \file emit_structural_modes_golden.cpp
/// \brief Golden vectors of the elastic modes of a free vehicle, from
///   Cosmos/Source/Dynamics/StructuralModes, for the Rust twin
///   cosmos_dynamics::structural_modes.
///
/// Tables:
///   walls        shells as beams, and liquid in them, or the reason for none
///   vehicles     the vehicles of the other tables, one part per row
///   frequencies  of every vehicle for several supports, and its critical load
///   shapes       of the vehicles in flight, at stations
///   matrices     slope products and geometric stiffness in those shapes
///
/// The vehicles are invented: random proportions, and a few made to sit on the
/// rules of the mesh. Rust reads them from their table.
///
/// Build and run: Cosmos/Rust/tools/emit_vehicle_golden.sh structural_modes
//------------------------------------------------------------------------------
#include "Dynamics/StructuralModes/StructuralModes.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

using namespace Dynamics::StructuralModes;

namespace
{

using Beam = VehicleBeam<double>;
using Section = SectionProperties<double>;

constexpr std::size_t MODES {3};

void print(const std::initializer_list<double> values)
{
  for (const double value : values)
  {
    std::printf("\t%.17g", value);
  }
}

const char* name_of(const BeamTheory theory)
{
  return theory == BeamTheory::Timoshenko ? "Timoshenko" : "EulerBernoulli";
}

const char* name_of(const EndCondition end)
{
  switch (end)
  {
    case EndCondition::Free: return "Free";
    case EndCondition::Pinned: return "Pinned";
    case EndCondition::Clamped: return "Clamped";
  }
  return "";
}

struct Case
{
  Beam beam;
  AxialLoad<double> load;
};

/// The engine is specified by the standard, its distributions are not.
class RandomNumbers
{
  public:

    explicit RandomNumbers(const std::uint64_t seed):
      engine_{seed}
    {}

    double between(const double lower, const double upper)
    {
      return lower + (upper - lower) *
        (static_cast<double>(engine_() >> 11) * 0x1.0p-53);
    }

    int integer(const int lower, const int upper)
    {
      return lower + static_cast<int>(
        engine_() % static_cast<std::uint64_t>(upper - lower + 1));
    }

  private:

    std::mt19937_64 engine_;
};

/// Metres, tonnes and meganewtons of a launch vehicle, in SI.
Case random_case(RandomNumbers& random)
{
  const double length {random.between(20.0, 120.0)};
  const double aft {random.between(-10.0, 10.0)};
  const auto section = [&]() -> Section
  {
    return Section {
      random.between(0.5e11, 3.0e11),
      random.between(2.0e9, 1.2e10),
      random.between(5.0e9, 2.5e10),
      random.between(0.5e11, 2.0e11),
      random.between(500.0, 5000.0),
      random.between(0.0, 5.0e4)};
  };
  const int intervals {random.integer(1, 4)};
  std::vector<BeamStation<double>> rows {{aft, section()}};
  for (int i {1}; i < intervals; ++i)
  {
    const double station {
      aft + length * (i + random.between(-0.3, 0.3)) / intervals};
    rows.push_back({station, section()});
    if (random.integer(0, 1) == 1)
    {
      rows.push_back({station, section()});
    }
  }
  rows.push_back({aft + length, section()});
  std::vector<PointMass<double>> points {
    {aft, random.between(1.0e4, 6.0e4), random.between(0.0, 5.0e5),
      random.between(1.0e5, 6.0e5)}};
  for (int i {random.integer(0, 2)}; i > 0; --i)
  {
    points.push_back({
      aft + length * random.between(0.05, 0.95), random.between(1.0e3, 1.0e5),
      random.between(0.0, 5.0e5), random.between(0.0, 5.0e5)});
  }
  std::vector<LiquidColumn<double>> columns;
  for (int i {random.integer(0, 2)}; i > 0; --i)
  {
    const double bottom {random.between(0.02, 0.6)};
    columns.push_back({
      aft + length * bottom,
      length * random.between(0.1, 0.95 - bottom),
      random.between(10.0, 64.0),
      random.between(400.0, 1300.0),
      random.between(5.0e7, 1.5e9),
      random.between(0.0, 0.4),
      random.between(1.0e8, 1.0e10)});
  }
  Beam beam {rows, points, columns};
  const double acceleration {random.between(5.0, 40.0)};
  const double weight {acceleration * beam.total_mass()};
  AxialLoad<double> load {acceleration, {}};
  for (int i {random.integer(0, 2)}; i > 0; --i)
  {
    load.forces.push_back({
      aft + length * random.between(0.1, 1.0),
      weight * random.between(-0.4, 0.2)});
  }
  return Case {beam, load};
}

/// Things that meet: a mass and a force on stations, an interval of three
/// elements up to rounding, two columns that share an end, and masses on both
/// sides of the distance below which there is no node.
Case meeting_case()
{
  const Section aft {1.0, 200.0, 8.0, 0.7, 1.0, 0.002};
  const Section fore {0.25, 80.0, 5.0, 0.3, 0.5, 0.0};
  const double nearest {
    4.0 * std::pow(std::numeric_limits<double>::epsilon(), 0.25)};
  return Case {
    Beam {
      {{0.0, aft}, {0.3, aft}, {0.3, fore}, {1.0, aft}},
      {{0.3, 0.2, 0.001, 0.002}, {0.3 + 0.9 * nearest, 0.1, 0.0, 0.001},
        {0.6, 0.1, 0.0005, 0.001}, {0.6 + 1.1 * nearest, 0.1, 0.0, 0.0},
        {1.0, 0.05, 0.0, 0.001}},
      {{0.0, 0.3, 0.05, 60.0, 40.0, 0.3, 6.0},
        {0.3, 0.4, 0.05, 40.0, 40.0, 0.0, 6.0}}},
    AxialLoad<double> {10.0, {{0.3, 2.0}, {1.0, -3.0}, {0.0, 20.0}}}};
}

/// Bare, without rotary inertia: no torsional mode.
Case bare_case()
{
  const Section section {2.0, 50.0, 30.0, 1.0, 3.0, 0.0};
  return Case {
    Beam {{{-1.0, section}, {1.0, section}}, {}, {}},
    AxialLoad<double>::from_acceleration(-1.0)};
}

/// A film of liquid between two nodes that are one, and a stiff short part.
Case film_case()
{
  const Section soft {1.0, 200.0, 8.0, 0.7, 1.0, 0.002};
  Section stiff {soft};
  stiff.bending_stiffness = 1.0e4;
  stiff.axial_stiffness = 1.0e4;
  return Case {
    Beam {
      {{0.0, soft}, {0.4, soft}, {0.4, stiff}, {0.42, stiff}, {0.42, soft},
        {1.0, soft}},
      {},
      {{0.1, 0.2, 0.05, 20.0, 40.0, 0.3, 6.0},
        {0.6, 1.0e-9, 0.05, 20.0, 40.0, 0.3, 6.0}}},
    AxialLoad<double> {9.0, {{0.9, -1.0}}}};
}

std::vector<Case> cases()
{
  std::vector<Case> result {meeting_case(), bare_case(), film_case()};
  RandomNumbers random {20261226};
  for (int i {0}; i < 12; ++i)
  {
    result.push_back(random_case(random));
  }
  return result;
}

void emit_walls()
{
  std::printf(
    "# source: emit_structural_modes_golden.cpp, table walls, SI units\n"
    "radius\tthickness\tyoungs_modulus\tpoisson_ratio\tdensity\tcore_area\t"
    "liquid_density\tbulk_modulus\tbending_stiffness\tshear_stiffness\t"
    "axial_stiffness\ttorsional_stiffness\tmass_per_length\t"
    "rotary_inertia_per_length\themispherical_bottom_stiffness\tliquid_area\t"
    "effective_bulk_modulus\twall_poisson_ratio\tliquid_mass\twave_speed\n");
  for (const double radius : {4.5, 0.6})
  {
    for (const double thickness : {0.004, 0.0601})
    {
      for (const double poisson_ratio : {0.0, 0.3, 0.5})
      {
        for (const double core : {0.0, 0.2, 0.45})
        {
          const ThinCircularShell<double> shell {
            radius, thickness, 2.1e11, poisson_ratio, 7900.0};
          const double core_area {core * 3.0 * radius * radius};
          std::printf("%.17g", radius);
          print({thickness, 2.1e11, poisson_ratio, 7900.0, core_area, 1141.0,
            1.0e9});
          try
          {
            const Section section {shell.section()};
            const double bottom {shell.hemispherical_bottom_stiffness()};
            const auto column = LiquidColumn<double>::around_core(
              shell, core_area, 2.0, 15.0, 1141.0, 1.0e9, bottom);
            print({section.bending_stiffness, section.shear_stiffness,
              section.axial_stiffness, section.torsional_stiffness,
              section.mass_per_length, section.rotary_inertia_per_length,
              bottom, column.area, column.effective_bulk_modulus,
              column.wall_poisson_ratio, column.mass(), column.wave_speed()});
          }
          catch (const StructuralModesException& refusal)
          {
            std::printf("\t%s", name_of(refusal.error()));
          }
          std::printf("\n");
        }
      }
    }
  }
}

void emit_vehicles()
{
  std::printf(
    "# source: emit_structural_modes_golden.cpp, table vehicles, SI units\n"
    "vehicle\tpart\tstation, then the fields of the part in their order; a load "
    "has only its acceleration\n");
  const std::vector<Case> all {cases()};
  for (std::size_t v {0}; v < all.size(); ++v)
  {
    for (const auto& row : all[v].beam.stations())
    {
      const Section& s {row.section};
      std::printf("%zu\tstation", v);
      print({row.station, s.bending_stiffness, s.shear_stiffness,
        s.axial_stiffness, s.torsional_stiffness, s.mass_per_length,
        s.rotary_inertia_per_length});
      std::printf("\n");
    }
    for (const auto& point : all[v].beam.point_masses())
    {
      std::printf("%zu\tpoint_mass", v);
      print({point.station, point.mass, point.transverse_inertia,
        point.axial_inertia});
      std::printf("\n");
    }
    for (const auto& column : all[v].beam.liquid_columns())
    {
      std::printf("%zu\tliquid_column", v);
      print({column.bottom_station, column.height, column.area, column.density,
        column.effective_bulk_modulus, column.wall_poisson_ratio,
        column.bottom_stiffness});
      std::printf("\n");
    }
    std::printf("%zu\tload", v);
    print({all[v].load.acceleration});
    std::printf("\n");
    for (const auto& force : all[v].load.forces)
    {
      std::printf("%zu\tforce", v);
      print({force.station, force.force});
      std::printf("\n");
    }
  }
}

/// `count` values, or the reason why there are none in the first place.
template <typename Values>
void print_or_refuse(const std::size_t count, Values&& values)
{
  try
  {
    for (const double value : values())
    {
      print({value});
    }
  }
  catch (const StructuralModesException& refusal)
  {
    std::printf("\t%s", name_of(refusal.error()));
    for (std::size_t i {1}; i < count; ++i)
    {
      std::printf("\t-");
    }
  }
}

void emit_frequencies()
{
  std::printf(
    "# source: emit_structural_modes_golden.cpp, table frequencies, rad/s\n"
    "vehicle\ttheory\taft_end\tfore_end\tmaximum_element_length");
  for (const char* const family : {"bending", "axial", "torsion"})
  {
    for (std::size_t i {0}; i < MODES; ++i)
    {
      std::printf("\t%s_%zu", family, i);
    }
  }
  std::printf("\tcritical_load_factor\n");
  struct Support
  {
    BeamTheory theory;
    EndCondition aft_end;
    EndCondition fore_end;
    double elements;
  };
  const std::array<Support, 7> supports {{
    {BeamTheory::Timoshenko, EndCondition::Free, EndCondition::Free, 10.0},
    {BeamTheory::EulerBernoulli, EndCondition::Free, EndCondition::Free, 13.0},
    {BeamTheory::Timoshenko, EndCondition::Clamped, EndCondition::Free, 7.0},
    {BeamTheory::EulerBernoulli, EndCondition::Pinned, EndCondition::Pinned,
      10.0},
    {BeamTheory::Timoshenko, EndCondition::Pinned, EndCondition::Free, 6.0},
    {BeamTheory::Timoshenko, EndCondition::Free, EndCondition::Pinned, 8.0},
    {BeamTheory::EulerBernoulli, EndCondition::Free, EndCondition::Clamped,
      4.0}}};
  const std::vector<Case> all {cases()};
  for (std::size_t v {0}; v < all.size(); ++v)
  {
    const Beam& beam {all[v].beam};
    for (const Support& support : supports)
    {
      const BeamModel<double> model {support.theory, support.aft_end,
        support.fore_end, beam.length() / support.elements};
      std::printf("%zu\t%s\t%s\t%s\t%.17g", v, name_of(model.theory),
        name_of(model.aft_end), name_of(model.fore_end),
        model.maximum_element_length);
      print_or_refuse(MODES, [&]
      {
        return BendingModes<double> {beam, model, MODES}.angular_frequencies();
      });
      print_or_refuse(MODES, [&]
      {
        return AxialModes<double> {beam, model, MODES}.angular_frequencies();
      });
      print_or_refuse(MODES, [&]
      {
        return TorsionalModes<double> {beam, model, MODES}
          .angular_frequencies();
      });
      print_or_refuse(1, [&]
      {
        // Infinite if the load never buckles the beam.
        return std::array<double, 1> {
          critical_load_factor(beam, model, all[v].load).value_or(
            std::numeric_limits<double>::infinity())};
      });
      std::printf("\n");
    }
  }
}

/// Vehicles 1 and 2 have no torsional and no axial mode.
bool has_all_modes(const std::size_t vehicle)
{
  return vehicle != 1 && vehicle != 2;
}

void emit_shapes()
{
  std::printf(
    "# source: emit_structural_modes_golden.cpp, table shapes, 1/sqrt(kg) and "
    "1/(m sqrt(kg))\n"
    "vehicle\tmaximum_element_length\tmode\tstation\tdisplacement\trotation\t"
    "slope\taxial\ttwist\tliquid of every column that reaches there\n");
  const std::vector<Case> all {cases()};
  for (std::size_t v {0}; v < all.size(); ++v)
  {
    if (!has_all_modes(v))
    {
      continue;
    }
    const Beam& beam {all[v].beam};
    const auto model = BeamModel<double>::in_flight(beam.length() / 12.0);
    const BendingModes<double> bending {beam, model, MODES};
    const AxialModes<double> axial {beam, model, MODES};
    const TorsionalModes<double> torsion {beam, model, MODES};
    for (std::size_t mode {0}; mode < MODES; ++mode)
    {
      for (const double part : {0.0, 0.13, 0.29, 0.5, 0.71, 0.88, 1.0})
      {
        const double x {part == 1.0 ? beam.fore_station() :
          beam.aft_station() + part * beam.length()};
        std::printf("%zu\t%.17g\t%zu", v, model.maximum_element_length, mode);
        print({x, bending.displacement(mode, x), bending.rotation(mode, x),
          bending.slope(mode, x), axial.displacement(mode, x),
          torsion.twist(mode, x)});
        for (std::size_t c {0}; c < beam.liquid_columns().size(); ++c)
        {
          const auto& column = beam.liquid_columns()[c];
          if (x >= column.bottom_station && x <= column.surface_station())
          {
            print({axial.liquid_displacement(mode, c, x)});
          }
          else
          {
            std::printf("\t-");
          }
        }
        std::printf("\n");
      }
    }
  }
}

void emit_matrices()
{
  std::printf(
    "# source: emit_structural_modes_golden.cpp, table matrices, SI units. A "
    "level scales the height of every column under the load.\n"
    "vehicle\tmaximum_element_length\tlower\tupper\tlevel");
  for (const char* const matrix : {"slope_products", "geometric_stiffness"})
  {
    for (std::size_t i {0}; i < MODES; ++i)
    {
      for (std::size_t j {0}; j < MODES; ++j)
      {
        std::printf("\t%s_%zu%zu", matrix, i, j);
      }
    }
  }
  std::printf("\n");
  const std::vector<Case> all {cases()};
  for (std::size_t v {0}; v < all.size(); ++v)
  {
    const Beam& beam {all[v].beam};
    const auto model = BeamModel<double>::in_flight(beam.length() / 12.0);
    const BendingModes<double> bending {beam, model, MODES};
    const auto at = [&beam](const double part)
    {
      return beam.aft_station() + part * beam.length();
    };
    for (const auto& [lower, upper, level] : {
      std::array {0.0, 0.37, 1.0}, std::array {0.81, 0.22, 0.4}})
    {
      std::vector<LiquidColumn<double>> columns {beam.liquid_columns()};
      for (auto& column : columns)
      {
        column.height *= level;
      }
      const Beam filled {beam.stations(), beam.point_masses(), columns};
      const auto products = bending.slope_products(at(lower), at(upper));
      const auto softening =
        bending.geometric_stiffness(filled, all[v].load);
      std::printf("%zu\t%.17g", v, model.maximum_element_length);
      print({at(lower), at(upper), level});
      for (const auto* const matrix : {&products, &softening})
      {
        for (std::size_t i {0}; i < MODES; ++i)
        {
          for (std::size_t j {0}; j < MODES; ++j)
          {
            print({matrix->get(i, j)});
          }
        }
      }
      std::printf("\n");
    }
  }
}

} // namespace

int main(const int argc, const char* const* const argv)
{
  const std::string table {argc > 1 ? argv[1] : ""};
  if (table == "list")
  {
    std::printf("walls\nvehicles\nfrequencies\nshapes\nmatrices\n");
    return 0;
  }
  if (table == "walls")
  {
    emit_walls();
    return 0;
  }
  if (table == "vehicles")
  {
    emit_vehicles();
    return 0;
  }
  if (table == "frequencies")
  {
    emit_frequencies();
    return 0;
  }
  if (table == "shapes")
  {
    emit_shapes();
    return 0;
  }
  if (table == "matrices")
  {
    emit_matrices();
    return 0;
  }
  std::fprintf(stderr, "usage: emit_structural_modes_golden "
    "list|walls|vehicles|frequencies|shapes|matrices\n");
  return 1;
}
