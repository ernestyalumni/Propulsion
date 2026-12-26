//------------------------------------------------------------------------------
/// \file AxialLoad.h
/// \brief What compresses the vehicle, and the compression at a station.
///
/// Derivation: documents/derivations/FreeFreeBeamModes.md, section 7.1.
/// Rust twin: cosmos_dynamics::structural_modes::axial_load, which also holds
/// what is in CriticalLoadFactor.h here.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_STRUCTURAL_MODES_AXIAL_LOAD_H
#define DYNAMICS_STRUCTURAL_MODES_AXIAL_LOAD_H

#include "Dynamics/StructuralModes/LiquidColumn.h"
#include "Dynamics/StructuralModes/StructuralModesError.h"
#include "Dynamics/StructuralModes/VehicleBeam.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <vector>

namespace Dynamics
{
namespace StructuralModes
{

/// An external force along the axis.
template <std::floating_point Field = double>
struct AxialForce
{
  /// m.
  Field station;
  /// N, positive toward the nose. Drag is negative.
  Field force;
};

/// The acceleration and the forces belong together: with the thrust they
/// satisfy acceleration * mass = sum of forces. Thrust at the aft end lies ahead
/// of nothing and may be left out; at any other station it must be given.
template <std::floating_point Field = double>
struct AxialLoad
{
  /// Along the axis, as an accelerometer reads it, m/s^2, positive toward the
  /// nose. On the pad it is the acceleration of gravity.
  Field acceleration;
  std::vector<AxialForce<Field>> forces;

  /// Thrust at the aft end against the inertia of the vehicle, no drag.
  static AxialLoad from_acceleration(const Field acceleration)
  {
    return AxialLoad {acceleration, {}};
  }

  /// N(x) of equation (40), N: compression in the whole section, liquid
  /// included. Negative means tension.
  Field compression(const VehicleBeam<Field>& beam, const Field station) const
  {
    Field result {acceleration * beam.mass_ahead(station)};
    for (const AxialForce<Field>& force : forces)
    {
      if (force.station > station)
      {
        result -= force.force;
      }
    }
    return result;
  }

  /// \throws StructuralModesException.
  void validate(const VehicleBeam<Field>& beam) const
  {
    bool is_finite {std::isfinite(acceleration)};
    for (const AxialForce<Field>& force : forces)
    {
      is_finite = is_finite && std::isfinite(force.force);
    }
    if (!is_finite)
    {
      throw StructuralModesException {StructuralModesError::NonFiniteLoad};
    }
    for (const AxialForce<Field>& force : forces)
    {
      if (!beam.contains(force.station))
      {
        throw StructuralModesException {StructuralModesError::LoadOutsideBeam};
      }
    }
  }

  /// Where N(x) or a derivative of it jumps, ascending, m. The stations are
  /// among them: the modes may come from another table than this beam.
  std::vector<Field> breaks(const VehicleBeam<Field>& beam) const
  {
    std::vector<Field> result;
    for (const AxialForce<Field>& force : forces)
    {
      result.push_back(force.station);
    }
    for (const BeamStation<Field>& row : beam.stations())
    {
      result.push_back(row.station);
    }
    for (const PointMass<Field>& point : beam.point_masses())
    {
      result.push_back(point.station);
    }
    for (const LiquidColumn<Field>& column : beam.liquid_columns())
    {
      result.push_back(column.bottom_station);
      result.push_back(column.surface_station());
    }
    std::sort(result.begin(), result.end());
    return result;
  }
};

} // namespace StructuralModes
} // namespace Dynamics

#endif // DYNAMICS_STRUCTURAL_MODES_AXIAL_LOAD_H
