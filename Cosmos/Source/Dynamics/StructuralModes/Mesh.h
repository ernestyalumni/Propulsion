//------------------------------------------------------------------------------
/// \file Mesh.h
/// \brief Where the elements begin and end, and integrals over them.
///
/// Derivation: documents/derivations/FreeFreeBeamModes.md, sections 9.1, 9.2.
/// Rust twin: cosmos_dynamics::structural_modes::mesh.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_STRUCTURAL_MODES_MESH_H
#define DYNAMICS_STRUCTURAL_MODES_MESH_H

#include "Dynamics/StructuralModes/SectionProperties.h"
#include "Dynamics/StructuralModes/StructuralModesError.h"
#include "Dynamics/StructuralModes/VehicleBeam.h"
#include "Numerical/Quadrature/GaussLegendre.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <vector>

namespace Dynamics
{
namespace StructuralModes
{

/// The matrices are dense and the eigenvalue method costs about 10 n^3
/// operations: note, section 9.4.
inline constexpr std::size_t MAXIMUM_ELEMENT_COUNT {500};

namespace Details
{

/// Exact to degree 7. The largest that occurs is that of m N_v^T N_v with a
/// linear m: note, section 9.2.
inline constexpr std::size_t QUADRATURE_POINTS {4};

template <std::floating_point Field>
std::vector<Field> sorted(std::vector<Field> values)
{
  std::sort(values.begin(), values.end());
  return values;
}

/// Where an element lies, and the row of the station table at its aft end.
template <std::floating_point Field>
struct Element
{
  Field aft;
  Field fore;
  std::size_t interval;

  Field length() const
  {
    return fore - aft;
  }

  /// (x - x_e) / l.
  Field fraction(const Field station) const
  {
    return (station - aft) / length();
  }
};

template <std::floating_point Field>
class Mesh
{
  public:

    /// \param extra Stations that should be nodes besides those of the table.
    /// \param nearest One of them within this distance (m) of a station of the
    ///   table, or of the last extra node aft of it, gets no node.
    /// \throws StructuralModesException.
    Mesh(
      const VehicleBeam<Field>& beam,
      const Field maximum_element_length,
      const std::vector<Field>& extra,
      const Field nearest)
    {
      if (!(maximum_element_length > static_cast<Field>(0)) ||
        !std::isfinite(maximum_element_length))
      {
        throw StructuralModesException {
          StructuralModesError::NonPositiveElementLength};
      }
      const std::vector<Field> wanted {sorted(extra)};
      const std::vector<BeamStation<Field>>& rows {beam.stations()};
      nodes_.push_back(rows.front().station);
      for (std::size_t interval {0}; interval + 1 < rows.size(); ++interval)
      {
        const Field aft {rows[interval].station};
        const Field fore {rows[interval + 1].station};
        if (!(fore > aft))
        {
          continue;
        }
        Field last {aft};
        for (const Field station : wanted)
        {
          if (station - last > nearest && fore - station > nearest)
          {
            divide(last, station, interval, maximum_element_length);
            last = station;
          }
        }
        divide(last, fore, interval, maximum_element_length);
      }
    }

    std::size_t element_count() const
    {
      return intervals_.size();
    }

    const std::vector<Field>& nodes() const
    {
      return nodes_;
    }

    Element<Field> element(const std::size_t index) const
    {
      return Element<Field> {
        nodes_[index], nodes_[index + 1], intervals_[index]};
    }

    /// The element that holds the station, at a node the one ahead of it and at
    /// the fore end the last.
    /// \throws StructuralModesException for a station outside the beam.
    std::size_t element_at(const Field station) const
    {
      if (!(station >= nodes_.front() && station <= nodes_.back()))
      {
        throw StructuralModesException {
          StructuralModesError::StationOutsideBeam};
      }
      const std::size_t nodes_not_ahead {static_cast<std::size_t>(
        std::upper_bound(nodes_.begin(), nodes_.end(), station) -
          nodes_.begin())};
      return std::min(nodes_not_ahead - 1, element_count() - 1);
    }

    std::size_t nearest_node(const Field station) const
    {
      std::size_t nearest {0};
      for (std::size_t i {1}; i < nodes_.size(); ++i)
      {
        if (std::abs(nodes_[i] - station) <
          std::abs(nodes_[nearest] - station))
        {
          nearest = i;
        }
      }
      return nearest;
    }

    /// The table of the beam at a station of an element of this mesh.
    static SectionProperties<Field> properties(
      const VehicleBeam<Field>& beam,
      const Element<Field>& element,
      const Field station)
    {
      const BeamStation<Field>& aft {beam.stations()[element.interval]};
      const BeamStation<Field>& fore {beam.stations()[element.interval + 1]};
      return SectionProperties<Field>::blend(
        aft.section,
        fore.section,
        (station - aft.station) / (fore.station - aft.station));
    }

  private:

    /// Equal elements at or below the largest length, as few as possible. A
    /// quotient that is a whole number up to rounding is that number.
    void divide(
      const Field aft,
      const Field fore,
      const std::size_t interval,
      const Field maximum_element_length)
    {
      const Field one {static_cast<Field>(1)};
      const Field margin {
        one - std::sqrt(std::numeric_limits<Field>::epsilon())};
      const Field count {std::max(
        one,
        std::ceil((fore - aft) / maximum_element_length * margin))};
      // Compared before the conversion: the count may be past any integer.
      if (!(count + static_cast<Field>(element_count()) <=
        static_cast<Field>(MAXIMUM_ELEMENT_COUNT)))
      {
        throw StructuralModesException {
          StructuralModesError::TooManyElements};
      }
      const std::size_t elements {static_cast<std::size_t>(count)};
      for (std::size_t i {1}; i <= elements; ++i)
      {
        nodes_.push_back(i == elements ? fore :
          aft + (fore - aft) * (static_cast<Field>(i) / count));
        intervals_.push_back(interval);
      }
    }

    std::vector<Field> nodes_;
    std::vector<std::size_t> intervals_;
};

/// Call visit(station, weight) at the Gauss points between lower and upper,
/// with a rule of its own between every two of the breaks. The weight has the
/// unit of the station.
template <std::floating_point Field, typename Visit>
void visit_quadrature_points(
  const Field lower,
  const Field upper,
  const std::vector<Field>& ascending_breaks,
  Visit&& visit)
{
  static const Numerical::Quadrature::GaussLegendreRule<Field> rule {
    QUADRATURE_POINTS};
  const Field half {static_cast<Field>(1) / static_cast<Field>(2)};
  const auto piece = [&visit, half](const Field from, const Field to)
  {
    const Field centre {half * (from + to)};
    const Field half_width {half * (to - from)};
    for (std::size_t k {0}; k < QUADRATURE_POINTS; ++k)
    {
      visit(
        centre + half_width * rule.nodes()[k],
        half_width * rule.weights()[k]);
    }
  };
  Field from {lower};
  for (const Field to : ascending_breaks)
  {
    if (to > from && to < upper)
    {
      piece(from, to);
      from = to;
    }
  }
  if (upper > from)
  {
    piece(from, upper);
  }
}

} // namespace Details
} // namespace StructuralModes
} // namespace Dynamics

#endif // DYNAMICS_STRUCTURAL_MODES_MESH_H
