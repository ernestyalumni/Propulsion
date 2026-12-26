//------------------------------------------------------------------------------
/// \file VehicleBeam.h
/// \brief The vehicle as a table over the station: stiffness and mass of the
///   structure, point masses, and columns of liquid.
///
/// Derivation: documents/derivations/FreeFreeBeamModes.md, sections 1 and 7.1.
/// Rust twin: cosmos_dynamics::structural_modes::vehicle_beam.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_STRUCTURAL_MODES_VEHICLE_BEAM_H
#define DYNAMICS_STRUCTURAL_MODES_VEHICLE_BEAM_H

#include "Dynamics/StructuralModes/LiquidColumn.h"
#include "Dynamics/StructuralModes/SectionProperties.h"
#include "Dynamics/StructuralModes/StructuralModesError.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>

namespace Dynamics
{
namespace StructuralModes
{

/// A row of the table. Between rows every property is linear in the station.
template <std::floating_point Field = double>
struct BeamStation
{
  /// m.
  Field station;
  SectionProperties<Field> section;
};

/// A mass on the axis, for example the engines.
template <std::floating_point Field = double>
struct PointMass
{
  /// m.
  Field station;
  /// kg.
  Field mass;
  /// About a transverse axis through the station, kg m^2.
  Field transverse_inertia;
  /// About the vehicle's axis, kg m^2.
  Field axial_inertia;
};

/// A checked vehicle: every property is positive and everything lies between
/// its ends.
template <std::floating_point Field = double>
class VehicleBeam
{
  public:

    /// \param stations Ascending. A station that occurs twice is a jump from
    ///   the first row to the second.
    /// \throws StructuralModesException with the reason and the index.
    VehicleBeam(
      std::vector<BeamStation<Field>> stations,
      std::vector<PointMass<Field>> point_masses,
      std::vector<LiquidColumn<Field>> liquid_columns):
      stations_{std::move(stations)},
      point_masses_{std::move(point_masses)},
      liquid_columns_{std::move(liquid_columns)}
    {
      check_table();
      check_point_masses();
      check_liquid_columns();
    }

    const std::vector<BeamStation<Field>>& stations() const
    {
      return stations_;
    }

    const std::vector<PointMass<Field>>& point_masses() const
    {
      return point_masses_;
    }

    const std::vector<LiquidColumn<Field>>& liquid_columns() const
    {
      return liquid_columns_;
    }

    /// m.
    Field aft_station() const
    {
      return stations_.front().station;
    }

    /// m.
    Field fore_station() const
    {
      return stations_.back().station;
    }

    /// m.
    Field length() const
    {
      return fore_station() - aft_station();
    }

    /// Whether the station (m) lies between the ends, both included.
    bool contains(const Field station) const
    {
      return station >= aft_station() && station <= fore_station();
    }

    /// Everything ahead of the station (m), kg: structure, liquid at its own
    /// station, and point masses, those exactly at the station left out.
    Field mass_ahead(const Field station) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field half {static_cast<Field>(1) / static_cast<Field>(2)};
      Field mass {zero};
      for (std::size_t i {0}; i + 1 < stations_.size(); ++i)
      {
        const BeamStation<Field>& aft {stations_[i]};
        const BeamStation<Field>& fore {stations_[i + 1]};
        const Field length {fore.station - aft.station};
        if (length > zero && fore.station > station)
        {
          const Field start {std::max(aft.station, station)};
          const SectionProperties<Field> at_start {
            SectionProperties<Field>::blend(
              aft.section, fore.section, (start - aft.station) / length)};
          mass += half * (fore.station - start) *
            (at_start.mass_per_length + fore.section.mass_per_length);
        }
      }
      for (const LiquidColumn<Field>& column : liquid_columns_)
      {
        const Field start {std::max(column.bottom_station, station)};
        const Field depth {column.surface_station() - start};
        mass += column.mass_per_length() * std::max(depth, zero);
      }
      for (const PointMass<Field>& point : point_masses_)
      {
        if (point.station > station)
        {
          mass += point.mass;
        }
      }
      return mass;
    }

    /// kg.
    Field total_mass() const
    {
      Field mass {mass_ahead(aft_station())};
      for (const PointMass<Field>& point : point_masses_)
      {
        if (!(point.station > aft_station()))
        {
          mass += point.mass;
        }
      }
      return mass;
    }

    /// Mass per length of the liquid that moves sideways with the wall at the
    /// station, kg/m.
    Field liquid_mass_per_length(const Field station) const
    {
      Field sum {static_cast<Field>(0)};
      for (const LiquidColumn<Field>& column : liquid_columns_)
      {
        if (station >= column.bottom_station &&
          station < column.surface_station())
        {
          sum += column.mass_per_length();
        }
      }
      return sum;
    }

  private:

    using Error = StructuralModesError;

    static bool is_positive(const Field value)
    {
      return value > static_cast<Field>(0) && std::isfinite(value);
    }

    static bool is_not_negative(const Field value)
    {
      return value >= static_cast<Field>(0) && std::isfinite(value);
    }

    void check_table() const
    {
      if (stations_.size() < 2)
      {
        throw StructuralModesException {Error::TooFewStations};
      }
      for (std::size_t i {0}; i < stations_.size(); ++i)
      {
        const Field station {stations_[i].station};
        if (!std::isfinite(station) ||
          (i > 0 && !(station >= stations_[i - 1].station)) ||
          (i > 1 && station == stations_[i - 2].station))
        {
          throw StructuralModesException {Error::StationsNotAscending, i};
        }
        const SectionProperties<Field>& section {stations_[i].section};
        if (!is_positive(section.bending_stiffness) ||
          !is_positive(section.shear_stiffness) ||
          !is_positive(section.axial_stiffness) ||
          !is_positive(section.torsional_stiffness) ||
          !is_positive(section.mass_per_length))
        {
          throw StructuralModesException {
            Error::NonPositiveSectionProperty, i};
        }
        if (!is_not_negative(section.rotary_inertia_per_length))
        {
          throw StructuralModesException {Error::NegativeRotaryInertia, i};
        }
      }
      const std::size_t last {stations_.size() - 1};
      if (stations_[0].station == stations_[1].station ||
        stations_[last - 1].station == stations_[last].station)
      {
        throw StructuralModesException {Error::JumpAtEnd};
      }
    }

    void check_point_masses() const
    {
      for (std::size_t i {0}; i < point_masses_.size(); ++i)
      {
        const PointMass<Field>& point {point_masses_[i]};
        if (!is_not_negative(point.mass) ||
          !is_not_negative(point.transverse_inertia) ||
          !is_not_negative(point.axial_inertia))
        {
          throw StructuralModesException {Error::InvalidPointMass, i};
        }
        if (!contains(point.station))
        {
          throw StructuralModesException {Error::PointMassOutsideBeam, i};
        }
      }
    }

    void check_liquid_columns() const
    {
      for (std::size_t i {0}; i < liquid_columns_.size(); ++i)
      {
        const LiquidColumn<Field>& column {liquid_columns_[i]};
        if (!column.is_valid())
        {
          throw StructuralModesException {Error::InvalidLiquidColumn, i};
        }
        if (!contains(column.bottom_station) ||
          !contains(column.surface_station()))
        {
          throw StructuralModesException {Error::LiquidColumnOutsideBeam, i};
        }
      }
    }

    std::vector<BeamStation<Field>> stations_;
    std::vector<PointMass<Field>> point_masses_;
    std::vector<LiquidColumn<Field>> liquid_columns_;
};

} // namespace StructuralModes
} // namespace Dynamics

#endif // DYNAMICS_STRUCTURAL_MODES_VEHICLE_BEAM_H
