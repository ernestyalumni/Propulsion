//------------------------------------------------------------------------------
/// \file Structure.h
/// \brief The vehicle as a beam, and its lowest modes as assumed shapes.
///
/// Derivation: documents/derivations/StarshipConfiguration.md, section 8.
/// Rust twin: cosmos_flight::starship::structure.
//------------------------------------------------------------------------------
#ifndef FLIGHT_STARSHIP_STRUCTURE_H
#define FLIGHT_STARSHIP_STRUCTURE_H

#include "Dynamics/FlexibleBody/BeamSection.h"
#include "Dynamics/StructuralModes/BendingModes.h"
#include "Dynamics/StructuralModes/LiquidColumn.h"
#include "Dynamics/StructuralModes/ModalBasis.h"
#include "Dynamics/StructuralModes/SectionProperties.h"
#include "Dynamics/StructuralModes/StructuralModesError.h"
#include "Dynamics/StructuralModes/ThinShell.h"
#include "Dynamics/StructuralModes/VehicleBeam.h"
#include "Flight/Simulation/VehicleShapes.h"
#include "Flight/Starship/Data.h"
#include "Flight/Starship/MassModel.h"
#include "Flight/Starship/StarshipError.h"
#include "Flight/Starship/Tanks.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <optional>
#include <utility>
#include <vector>

namespace Flight
{
namespace Starship
{

using Dynamics::StructuralModes::AssumedShape;
using Dynamics::StructuralModes::BeamModel;
using Dynamics::StructuralModes::BeamStation;
using Dynamics::StructuralModes::LiquidColumn;
using Dynamics::StructuralModes::ModalBasis;
using Dynamics::StructuralModes::PointMass;
using Dynamics::StructuralModes::SectionProperties;
using Dynamics::StructuralModes::ThinCircularShell;
using Dynamics::StructuralModes::VehicleBeam;

/// Longest finite element, m. The first three bending frequencies of the stack
/// change by less than 3e-3 when it is a fifth of this.
inline constexpr double LONGEST_ELEMENT {20.0};
/// Radius of the tip where its mass is concerned, m: a beam must have some
/// everywhere.
inline constexpr double TIP_RADIUS {1.0e-3};
/// Parts this close to the first of a group, m, are one mass of the beam.
inline constexpr double NEIGHBOUR_DISTANCE {2.0};
/// Least radius for the stiffness of the nose, m. It keeps the last metre from
/// having none; nothing hangs there.
inline constexpr double LEAST_BEAM_RADIUS {0.5};
/// Coordinates taken by the structure: two bending modes in each plane and one
/// axial mode.
inline constexpr int STRUCTURAL_COORDINATES {5};

/// Liquid in the main tanks, kg. The methane of the booster fills the tube
/// first.
template <std::floating_point Field = double>
struct MainPropellant
{
  Field booster_oxygen;
  Field booster_methane;
  Field ship_oxygen;
  Field ship_methane;
};

/// The liquid of a tank, or nothing.
template <std::floating_point Field = double>
using TankColumn = std::optional<LiquidColumn<Field>>;

namespace Details
{

template <std::floating_point Field>
ThinCircularShell<Field> shell(
  const Field radius,
  const MaterialData<Field>& materials,
  const bool is_cold)
{
  return ThinCircularShell<Field> {
    radius,
    materials.wall_thickness,
    is_cold ? materials.cold_youngs_modulus : materials.warm_youngs_modulus,
    materials.poisson_ratio,
    materials.steel_density};
}

/// The column of a liquid that stands in the wall of the vehicle, around a core
/// of `core_area` m^2, on a dome whose edge is at `dome_station`. A bottom at
/// two thirds of the depth leaves the volume right. Equation (8.2) is that of
/// LiquidColumn::around_core.
template <std::floating_point Field>
TankColumn<Field> column_in_hull(
  const Field radius,
  const Field core_area,
  const MaterialData<Field>& materials,
  const Field dome_station,
  const Field dome_depth,
  const Field mass,
  const Field density,
  const Field bulk_modulus)
{
  if (!(mass > static_cast<Field>(0)))
  {
    return std::nullopt;
  }
  const ThinCircularShell<Field> wall {shell(radius, materials, true)};
  return LiquidColumn<Field>::around_core(
    wall,
    core_area,
    dome_station - static_cast<Field>(2.0 / 3.0) * dome_depth,
    mass / density / (cylinder_area(radius) - core_area),
    density,
    bulk_modulus,
    wall.hemispherical_bottom_stiffness());
}

} // namespace Details

/// The columns of the ship's tanks, oxygen and methane, `distance` m forward of
/// its own frame.
/// \throws std::invalid_argument.
template <std::floating_point Field>
std::array<TankColumn<Field>, 2> ship_columns(
  const ShipTanks<Field>& tanks,
  const MaterialData<Field>& materials,
  const MainPropellant<Field>& propellant,
  const Field distance)
{
  const Field zero {static_cast<Field>(0)};
  return {
    Details::column_in_hull(
      tanks.oxygen.geometry.radius, zero, materials,
      tanks.aft_dome_station + distance,
      tanks.oxygen.geometry.lower_dome_height, propellant.ship_oxygen,
      materials.oxygen_density, materials.oxygen_bulk_modulus),
    Details::column_in_hull(
      tanks.methane.geometry.radius, zero, materials,
      tanks.common_dome_station + distance,
      tanks.methane.geometry.lower_dome_height, propellant.ship_methane,
      materials.methane_density, materials.methane_bulk_modulus)};
}

/// The columns of the booster's tanks: oxygen around the tube, methane above
/// the common dome, methane in the tube.
/// \throws std::invalid_argument.
template <std::floating_point Field>
std::array<TankColumn<Field>, 3> booster_columns(
  const BoosterTanks<Field>& tanks,
  const MaterialData<Field>& materials,
  const MainPropellant<Field>& propellant)
{
  const Field zero {static_cast<Field>(0)};
  const Field inner {tanks.oxygen_radii[0]};
  const Field outer {tanks.oxygen_radii[1]};
  const Field in_tube {std::min(propellant.booster_methane, tanks.tube_mass)};
  std::array<TankColumn<Field>, 3> columns {
    // The hoops of the hull give, those of the tube, with liquid on both sides,
    // do not.
    Details::column_in_hull(
      outer, Details::cylinder_area(inner), materials, tanks.bottom_station,
      zero, propellant.booster_oxygen, materials.oxygen_density,
      materials.oxygen_bulk_modulus),
    Details::column_in_hull(
      outer, zero, materials, tanks.common_dome_station,
      tanks.methane.geometry.lower_dome_height,
      propellant.booster_methane - in_tube, materials.methane_density,
      materials.methane_bulk_modulus),
    std::nullopt};
  if (inner > zero)
  {
    columns[2] = Details::column_in_hull(
      inner, zero, materials, tanks.bottom_station, zero, in_tube,
      materials.methane_density, materials.methane_bulk_modulus);
    if (columns[2].has_value())
    {
      // The tube is not the wall of the vehicle.
      columns[2]->wall_poisson_ratio = zero;
    }
  }
  return columns;
}

/// Stages one on top of the other, each already in its place. Walls meet
/// exactly.
template <std::floating_point Field>
StageMassModel<Field> joined(const std::vector<StageMassModel<Field>>& stages)
{
  StageMassModel<Field> whole;
  for (const StageMassModel<Field>& stage : stages)
  {
    for (WallSegment<Field> wall : stage.walls)
    {
      if (!whole.walls.empty())
      {
        wall.aft_station = whole.walls.back().forward_station;
      }
      whole.walls.push_back(wall);
    }
    whole.parts.insert(
      whole.parts.end(), stage.parts.begin(), stage.parts.end());
  }
  return whole;
}

namespace Details
{

/// Neighbours as one mass: mass, first moment and inertia stay. What lies
/// behind `aft`, the edge of the first wall, is put there with the inertia of
/// its distance.
template <std::floating_point Field>
std::vector<PointMass<Field>> lumped_parts(
  std::vector<Part<Field>> parts,
  const Field aft)
{
  const Field zero {static_cast<Field>(0)};
  const Field half {static_cast<Field>(0.5)};
  std::stable_sort(
    parts.begin(), parts.end(),
    [](const Part<Field>& a, const Part<Field>& b)
    {
      return a.position[0] < b.position[0];
    });
  std::vector<PointMass<Field>> points;
  std::size_t first {0};
  while (first < parts.size())
  {
    const Field end {std::max(parts[first].position[0], aft) +
      static_cast<Field>(NEIGHBOUR_DISTANCE)};
    std::size_t last {first};
    PointMass<Field> point {zero, zero, zero, zero};
    Field moment {zero};
    while (last < parts.size() && parts[last].position[0] <= end)
    {
      point.mass += parts[last].mass;
      moment += parts[last].mass * parts[last].position[0];
      ++last;
    }
    if (last == first)
    {
      // Only a station that is not a number is not before its own end.
      throw StarshipException {StarshipError::ShapesUndefined};
    }
    point.station = std::max(moment / point.mass, aft);
    for (std::size_t i {first}; i < last; ++i)
    {
      const Part<Field>& part {parts[i]};
      const Field square {part.position[1] * part.position[1] +
        part.position[2] * part.position[2] +
        part.ring_radius * part.ring_radius};
      const Field distance {part.position[0] - point.station};
      point.transverse_inertia +=
        part.mass * (half * square + distance * distance);
      point.axial_inertia += part.mass * square;
    }
    points.push_back(point);
    first = last;
  }
  return points;
}

} // namespace Details

/// The vehicle as a table for StructuralModes: walls with the stiffness of the
/// bare skin times `stiffness_factor`, parts as point masses. Section 8.1.
/// \throws std::invalid_argument.
template <std::floating_point Field>
VehicleBeam<Field> vehicle_beam(
  const StageMassModel<Field>& model,
  const MaterialData<Field>& materials,
  const Field stiffness_factor,
  std::vector<LiquidColumn<Field>> columns)
{
  if (model.walls.empty())
  {
    throw StarshipException {StarshipError::NoWalls};
  }
  std::vector<BeamStation<Field>> stations;
  const auto add_station = [&](
    const WallSegment<Field>& wall,
    const Field station,
    const Field radius)
  {
    const SectionProperties<Field> skin {Details::shell(
      std::max(radius, static_cast<Field>(LEAST_BEAM_RADIUS)), materials,
      wall.is_cold).section()};
    const Field mass_radius {
      std::max(radius, static_cast<Field>(TIP_RADIUS))};
    const Field mass_per_length {wall.mass_per_length(mass_radius)};
    stations.push_back(BeamStation<Field> {
      station,
      SectionProperties<Field> {
        stiffness_factor * skin.bending_stiffness,
        stiffness_factor * skin.shear_stiffness,
        stiffness_factor * skin.axial_stiffness,
        stiffness_factor * skin.torsional_stiffness,
        mass_per_length,
        static_cast<Field>(0.5) * mass_per_length * mass_radius *
          mass_radius}});
  };
  for (const WallSegment<Field>& wall : model.walls)
  {
    add_station(wall, wall.aft_station, wall.aft_radius);
    add_station(wall, wall.forward_station, wall.forward_radius);
  }
  std::vector<PointMass<Field>> points {
    Details::lumped_parts(model.parts, stations.front().station)};
  return VehicleBeam<Field> {
    std::move(stations), std::move(points), std::move(columns)};
}

/// Free at both ends, with shear.
template <std::floating_point Field = double>
BeamModel<Field> beam_model()
{
  return BeamModel<Field>::in_flight(static_cast<Field>(LONGEST_ELEMENT));
}

/// The shapes of a vehicle on N generalized coordinates: two bending modes in
/// each plane and one axial mode, then slosh.
///
/// Behind the first wall the vehicle is a rigid extension of it: there hang the
/// engines.
template <std::floating_point Field, int N>
requires (N >= STRUCTURAL_COORDINATES)
class StarshipShapes : public Simulation::VehicleShapes<Field, N>
{
  public:

    /// `beam` is the vehicle in the loading whose modes are to be the shapes.
    /// `tank_columns` holds the column of each tank in the order of the
    /// vehicle's tanks, those without liquid left out of the beam.
    /// \throws std::invalid_argument.
    StarshipShapes(
      const VehicleBeam<Field>& beam,
      const std::vector<TankColumn<Field>>& tank_columns):
      basis_{beam, beam_model<Field>(), coordinates()},
      aft_station_{beam.aft_station()},
      forward_station_{beam.fore_station()}
    {
      std::size_t next {0};
      for (const TankColumn<Field>& column : tank_columns)
      {
        columns_.push_back(!column.has_value() ? std::nullopt :
          std::optional<PlacedColumn> {PlacedColumn {
            next++, column->bottom_station, column->surface_station()}});
      }
    }

    const ModalBasis<Field, N>& basis() const { return basis_; }

    /// The tip, m.
    Field forward_station() const { return forward_station_; }

    bool section(
      const Field station,
      BeamSection<Field, N>& result) const override
    {
      const std::optional<Field> at {on_beam(station)};
      if (!at.has_value())
      {
        return false;
      }
      result = basis_.structure_section(*at);
      const Field beyond {station - *at};
      result.station = station;
      for (int i {0}; i < N; ++i)
      {
        result.lateral_y[i] += beyond * result.slope_y[i];
        result.lateral_z[i] += beyond * result.slope_z[i];
      }
      return true;
    }

    /// Above the surface of the reference loading the liquid moves along the
    /// axis like its surface there, below the bottom of the column like that
    /// bottom.
    bool liquid_section(
      const int tank,
      const Field station,
      BeamSection<Field, N>& result) const override
    {
      if (!section(station, result))
      {
        return false;
      }
      const auto index = static_cast<std::size_t>(tank);
      if (index < columns_.size() && columns_[index].has_value())
      {
        const PlacedColumn& column {*columns_[index]};
        const BeamSection<Field, N> liquid {basis_.liquid_section(
          column.index,
          std::min(std::max(station, column.bottom), column.surface))};
        for (int i {0}; i < N; ++i)
        {
          result.axial[i] = liquid.axial[i];
        }
      }
      return true;
    }

    /// With the slope of the displaced axis: section 8.5.
    bool slope_products(
      const Field station,
      Field (&result)[N][N]) const override
    {
      Field to_station[N][N];
      Field to_origin[N][N];
      if (!products_from_aft_end(station, to_station) ||
        !products_from_aft_end(static_cast<Field>(0), to_origin))
      {
        return false;
      }
      for (int i {0}; i < N; ++i)
      {
        for (int j {0}; j < N; ++j)
        {
          result[i][j] = to_station[i][j] - to_origin[i][j];
        }
      }
      return true;
    }

  private:

    struct PlacedColumn
    {
      /// In the beam.
      std::size_t index;
      Field bottom;
      Field surface;
    };

    static typename ModalBasis<Field, N>::Coordinates coordinates()
    {
      typename ModalBasis<Field, N>::Coordinates shapes;
      shapes.fill(AssumedShape::unassigned());
      shapes[0] = AssumedShape::bending_y(0);
      shapes[1] = AssumedShape::bending_z(0);
      shapes[2] = AssumedShape::bending_y(1);
      shapes[3] = AssumedShape::bending_z(1);
      shapes[4] = AssumedShape::axial(0);
      return shapes;
    }

    /// `station` within the beam, if it lies there up to rounding, or the aft
    /// end if it lies behind.
    std::optional<Field> on_beam(const Field station) const
    {
      const Field slack {
        static_cast<Field>(1.0e-6) * (forward_station_ - aft_station_)};
      if (!(station <= forward_station_ + slack))
      {
        return std::nullopt;
      }
      return std::max(std::min(station, forward_station_), aft_station_);
    }

    bool products_from_aft_end(
      const Field station,
      Field (&result)[N][N]) const
    {
      const std::optional<Field> at {on_beam(station)};
      if (!at.has_value())
      {
        return false;
      }
      if (station <= aft_station_)
      {
        // The extension is straight.
        const BeamSection<Field, N> edge {basis_.structure_section(*at)};
        const Field length {station - aft_station_};
        for (int i {0}; i < N; ++i)
        {
          for (int j {0}; j < N; ++j)
          {
            result[i][j] = length * (edge.slope_y[i] * edge.slope_y[j] +
              edge.slope_z[i] * edge.slope_z[j]);
          }
        }
        return true;
      }
      const auto products = basis_.slope_products(aft_station_, *at);
      for (int i {0}; i < N; ++i)
      {
        for (int j {0}; j < N; ++j)
        {
          result[i][j] = products.entries[i][j];
        }
      }
      return true;
    }

    ModalBasis<Field, N> basis_;
    Field aft_station_;
    Field forward_station_;
    /// Of every tank of the vehicle in the reference beam.
    std::vector<std::optional<PlacedColumn>> columns_;
};

} // namespace Starship
} // namespace Flight

#endif // FLIGHT_STARSHIP_STRUCTURE_H
