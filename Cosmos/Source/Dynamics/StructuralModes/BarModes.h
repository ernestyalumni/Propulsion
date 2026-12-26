//------------------------------------------------------------------------------
/// \file BarModes.h
/// \brief Elastic modes along the axis, with the liquid sliding in its tanks,
///   and about the axis.
///
/// Derivation: documents/derivations/FreeFreeBeamModes.md, sections 4 and 5.
/// Rust twin: cosmos_dynamics::structural_modes::bar_modes.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_STRUCTURAL_MODES_BAR_MODES_H
#define DYNAMICS_STRUCTURAL_MODES_BAR_MODES_H

#include "Dynamics/StructuralModes/BendingModes.h"
#include "Dynamics/StructuralModes/ElasticModes.h"
#include "Dynamics/StructuralModes/LiquidColumn.h"
#include "Dynamics/StructuralModes/Mesh.h"
#include "Dynamics/StructuralModes/SectionProperties.h"
#include "Dynamics/StructuralModes/StructuralModesError.h"
#include "Dynamics/StructuralModes/VehicleBeam.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace Dynamics
{
namespace StructuralModes
{
namespace Details
{

inline constexpr std::size_t BAR_ELEMENT_VALUES {3};

/// The quadratic between three equally spaced nodes, equation (35).
template <std::floating_point Field>
struct BarElement
{
  using Row = std::array<Field, BAR_ELEMENT_VALUES>;

  Row displacement;
  /// 1/m.
  Row strain;

  static BarElement at(const Field length, const Field xi)
  {
    const Field one {static_cast<Field>(1)};
    const Field two {static_cast<Field>(2)};
    const Field three {static_cast<Field>(3)};
    const Field four {static_cast<Field>(4)};
    const Field eight {static_cast<Field>(8)};
    return BarElement {
      Row {
        (one - xi) * (one - two * xi),
        four * xi * (one - xi),
        xi * (two * xi - one)},
      Row {
        (four * xi - three) / length,
        (four - eight * xi) / length,
        (four * xi - one) / length}};
  }
};

/// A field with one value at each node of some consecutive elements and one in
/// the middle of each: the wall, or the liquid of one column.
struct BarField
{
  std::size_t first_value;
  std::size_t first_element;
  std::size_t element_count;

  std::size_t value_count() const
  {
    return 2 * element_count + 1;
  }

  bool covers(const std::size_t e) const
  {
    return e >= first_element && e < first_element + element_count;
  }

  /// Where entry i of a row of element e is.
  std::size_t value_of(const std::size_t e, const std::size_t i) const
  {
    return first_value + 2 * (e - first_element) + i;
  }

  std::size_t value_at_node(const std::size_t node) const
  {
    return value_of(node, 0);
  }
};

/// The mesh of a bar: point masses are nodes, and so are other places where the
/// strain jumps. Nearer than sqrt(epsilon) lengths to a station they are not,
/// and act at that station: note, section 9.1.
template <std::floating_point Field>
Mesh<Field> bar_mesh(
  const VehicleBeam<Field>& beam,
  const BeamModel<Field>& model,
  std::vector<Field> extra)
{
  for (const PointMass<Field>& point : beam.point_masses())
  {
    extra.push_back(point.station);
  }
  return Mesh<Field> {
    beam,
    model.maximum_element_length,
    extra,
    std::sqrt(std::numeric_limits<Field>::epsilon()) * beam.length()};
}

/// matrix += factor a^T b for rows over the values of two fields.
template <std::floating_point Field>
void add_bar_product(
  DenseMatrix<Field>& matrix,
  const std::size_t e,
  const Field factor,
  const BarField& row_field,
  const typename BarElement<Field>::Row& a,
  const BarField& column_field,
  const typename BarElement<Field>::Row& b)
{
  for (std::size_t i {0}; i < BAR_ELEMENT_VALUES; ++i)
  {
    for (std::size_t j {0}; j < BAR_ELEMENT_VALUES; ++j)
    {
      matrix.add_to(
        row_field.value_of(e, i),
        column_field.value_of(e, j),
        factor * a[i] * b[j]);
    }
  }
}

template <std::floating_point Field>
Field evaluate_bar(
  const Mesh<Field>& mesh,
  const BarField& field,
  const std::size_t e,
  const Field station,
  const std::vector<Field>& values)
{
  const Element<Field> element {mesh.element(e)};
  const typename BarElement<Field>::Row row {BarElement<Field>::at(
    element.length(), element.fraction(station)).displacement};
  Field sum {static_cast<Field>(0)};
  for (std::size_t i {0}; i < BAR_ELEMENT_VALUES; ++i)
  {
    sum += row[i] * values[field.value_of(e, i)];
  }
  return sum;
}

} // namespace Details

/// The lowest elastic modes along the axis, of unit modal mass, structure and
/// liquid together.
template <std::floating_point Field = double>
class AxialModes
{
  public:

    /// \throws StructuralModesException.
    AxialModes(
      const VehicleBeam<Field>& beam,
      const BeamModel<Field>& model,
      const std::size_t count):
      mesh_{Details::bar_mesh(beam, model, ends_of_liquid(beam))},
      wall_{0, 0, mesh_.element_count()},
      columns_{beam.liquid_columns()}
    {
      if (count == 0)
      {
        // A nearly empty tank does not stand in the way of a basis without
        // axial modes.
        return;
      }
      std::size_t value_count {wall_.value_count()};
      for (std::size_t c {0}; c < columns_.size(); ++c)
      {
        const std::size_t bottom {
          mesh_.nearest_node(columns_[c].bottom_station)};
        const std::size_t surface {
          mesh_.nearest_node(columns_[c].surface_station())};
        if (bottom == surface)
        {
          throw StructuralModesException {
            StructuralModesError::LiquidColumnTooShort, c};
        }
        liquids_.push_back(
          Details::BarField {value_count, bottom, surface - bottom});
        value_count += liquids_.back().value_count();
      }

      std::vector<std::size_t> left_out;
      if (model.aft_end != EndCondition::Free)
      {
        left_out.push_back(wall_.value_at_node(0));
      }
      if (model.fore_end != EndCondition::Free)
      {
        left_out.push_back(wall_.value_at_node(mesh_.element_count()));
      }
      std::vector<std::vector<Field>> rigid;
      if (left_out.empty())
      {
        rigid.push_back(
          std::vector<Field>(value_count, static_cast<Field>(1)));
        left_out.push_back(wall_.value_at_node(0));
      }
      modes_ = Details::elastic_modes(
        stiffness(beam, value_count),
        mass(beam, value_count),
        std::move(rigid),
        left_out,
        count);
    }

    /// Ascending, rad/s.
    const std::vector<Field>& angular_frequencies() const
    {
      return modes_.angular_frequencies;
    }

    /// u of the wall, 1/sqrt(kg).
    /// \throws StructuralModesException for a mode that was not computed and a
    ///   station (m) outside the beam.
    Field displacement(const std::size_t mode, const Field station) const
    {
      check_mode(mode);
      return Details::evaluate_bar(
        mesh_,
        wall_,
        mesh_.element_at(station),
        station,
        modes_.shapes[mode]);
    }

    /// w of the liquid of one column, 1/sqrt(kg).
    /// \throws StructuralModesException for a mode or column that does not
    ///   exist and a station (m) outside the liquid.
    Field liquid_displacement(
      const std::size_t mode,
      const std::size_t column,
      const Field station) const
    {
      check_mode(mode);
      check_liquid_station(column, station);
      const Details::BarField& liquid {liquids_[column]};
      // The nodes may lie beside the ends by the distance below which an end
      // gets no node of its own.
      const std::size_t e {std::clamp(
        mesh_.element_at(station),
        liquid.first_element,
        liquid.first_element + liquid.element_count - 1)};
      return Details::evaluate_bar(
        mesh_, liquid, e, station, modes_.shapes[mode]);
    }

    /// Whether or not there are axial modes.
    /// \throws StructuralModesException unless the station (m) lies in the
    ///   liquid of the column.
    void check_liquid_station(
      const std::size_t column,
      const Field station) const
    {
      if (column >= columns_.size())
      {
        throw StructuralModesException {
          StructuralModesError::LiquidColumnOutOfRange};
      }
      if (!(station >= columns_[column].bottom_station &&
        station <= columns_[column].surface_station()))
      {
        throw StructuralModesException {
          StructuralModesError::StationOutsideLiquid};
      }
    }

  private:

    using Rows = Details::BarElement<Field>;

    static std::vector<Field> ends_of_liquid(const VehicleBeam<Field>& beam)
    {
      std::vector<Field> ends;
      for (const LiquidColumn<Field>& column : beam.liquid_columns())
      {
        ends.push_back(column.bottom_station);
        ends.push_back(column.surface_station());
      }
      return ends;
    }

    void check_mode(const std::size_t mode) const
    {
      if (mode >= modes_.shapes.size())
      {
        throw StructuralModesException {StructuralModesError::ModeOutOfRange};
      }
    }

    /// Equation (27).
    Details::DenseMatrix<Field> stiffness(
      const VehicleBeam<Field>& beam,
      const std::size_t value_count) const
    {
      Details::DenseMatrix<Field> result {
        Details::DenseMatrix<Field>::zeros(value_count, value_count)};
      for (std::size_t e {0}; e < mesh_.element_count(); ++e)
      {
        const Details::Element<Field> element {mesh_.element(e)};
        Details::visit_quadrature_points(element.aft, element.fore, {},
          [&](const Field station, const Field weight)
          {
            const Rows rows {
              Rows::at(element.length(), element.fraction(station))};
            const SectionProperties<Field> section {
              Details::Mesh<Field>::properties(beam, element, station)};
            Details::add_bar_product<Field>(
              result, e, weight * section.axial_stiffness,
              wall_, rows.strain, wall_, rows.strain);
            for (std::size_t c {0}; c < columns_.size(); ++c)
            {
              if (liquids_[c].covers(e))
              {
                add_pressure_energy(result, e, weight, rows, c);
              }
            }
          });
      }
      for (std::size_t c {0}; c < columns_.size(); ++c)
      {
        const std::size_t w {liquids_[c].first_value};
        const std::size_t u {wall_.value_at_node(liquids_[c].first_element)};
        const Field spring {columns_[c].bottom_stiffness};
        result.add_to(w, w, spring);
        result.add_to(u, u, spring);
        result.add_to(w, u, -spring);
        result.add_to(u, w, -spring);
      }
      return result;
    }

    /// A K_e (w' - 2 nu u')^2 / 2 per length.
    void add_pressure_energy(
      Details::DenseMatrix<Field>& result,
      const std::size_t e,
      const Field weight,
      const Rows& rows,
      const std::size_t c) const
    {
      const Field factor {
        weight * columns_[c].area * columns_[c].effective_bulk_modulus};
      typename Rows::Row squeeze;
      for (std::size_t i {0}; i < Details::BAR_ELEMENT_VALUES; ++i)
      {
        squeeze[i] = -static_cast<Field>(2) * columns_[c].wall_poisson_ratio *
          rows.strain[i];
      }
      const Details::BarField& liquid {liquids_[c]};
      Details::add_bar_product<Field>(
        result, e, factor, liquid, rows.strain, liquid, rows.strain);
      Details::add_bar_product<Field>(
        result, e, factor, liquid, rows.strain, wall_, squeeze);
      Details::add_bar_product<Field>(
        result, e, factor, wall_, squeeze, liquid, rows.strain);
      Details::add_bar_product<Field>(
        result, e, factor, wall_, squeeze, wall_, squeeze);
    }

    /// Equation (28).
    Details::DenseMatrix<Field> mass(
      const VehicleBeam<Field>& beam,
      const std::size_t value_count) const
    {
      Details::DenseMatrix<Field> result {
        Details::DenseMatrix<Field>::zeros(value_count, value_count)};
      for (std::size_t e {0}; e < mesh_.element_count(); ++e)
      {
        const Details::Element<Field> element {mesh_.element(e)};
        Details::visit_quadrature_points(element.aft, element.fore, {},
          [&](const Field station, const Field weight)
          {
            const Rows rows {
              Rows::at(element.length(), element.fraction(station))};
            const SectionProperties<Field> section {
              Details::Mesh<Field>::properties(beam, element, station)};
            Details::add_bar_product<Field>(
              result, e, weight * section.mass_per_length,
              wall_, rows.displacement, wall_, rows.displacement);
            for (std::size_t c {0}; c < columns_.size(); ++c)
            {
              if (liquids_[c].covers(e))
              {
                Details::add_bar_product<Field>(
                  result, e, weight * columns_[c].mass_per_length(),
                  liquids_[c], rows.displacement,
                  liquids_[c], rows.displacement);
              }
            }
          });
      }
      for (const PointMass<Field>& point : beam.point_masses())
      {
        const std::size_t u {
          wall_.value_at_node(mesh_.nearest_node(point.station))};
        result.add_to(u, u, point.mass);
      }
      return result;
    }

    Details::Mesh<Field> mesh_;
    Details::BarField wall_;
    std::vector<LiquidColumn<Field>> columns_;
    std::vector<Details::BarField> liquids_;
    Details::ElasticModes<Field> modes_;
};

/// The lowest elastic modes about the axis, of unit modal mass. The liquid is
/// inviscid and does not turn.
template <std::floating_point Field = double>
class TorsionalModes
{
  public:

    /// \throws StructuralModesException.
    TorsionalModes(
      const VehicleBeam<Field>& beam,
      const BeamModel<Field>& model,
      const std::size_t count):
      mesh_{Details::bar_mesh(beam, model, {})},
      wall_{0, 0, mesh_.element_count()}
    {
      const std::size_t value_count {wall_.value_count()};
      std::vector<std::size_t> left_out;
      if (model.aft_end == EndCondition::Clamped)
      {
        left_out.push_back(wall_.value_at_node(0));
      }
      if (model.fore_end == EndCondition::Clamped)
      {
        left_out.push_back(wall_.value_at_node(mesh_.element_count()));
      }
      std::vector<std::vector<Field>> rigid;
      if (left_out.empty())
      {
        rigid.push_back(
          std::vector<Field>(value_count, static_cast<Field>(1)));
        left_out.push_back(wall_.value_at_node(0));
      }

      Details::DenseMatrix<Field> stiffness {
        Details::DenseMatrix<Field>::zeros(value_count, value_count)};
      Details::DenseMatrix<Field> inertia {stiffness};
      for (std::size_t e {0}; e < mesh_.element_count(); ++e)
      {
        const Details::Element<Field> element {mesh_.element(e)};
        Details::visit_quadrature_points(element.aft, element.fore, {},
          [&](const Field station, const Field weight)
          {
            const Rows rows {
              Rows::at(element.length(), element.fraction(station))};
            const SectionProperties<Field> section {
              Details::Mesh<Field>::properties(beam, element, station)};
            Details::add_bar_product<Field>(
              stiffness, e, weight * section.torsional_stiffness,
              wall_, rows.strain, wall_, rows.strain);
            // Equation (24): J_x = 2 J.
            Details::add_bar_product<Field>(
              inertia,
              e,
              weight * (static_cast<Field>(2) *
                section.rotary_inertia_per_length),
              wall_, rows.displacement, wall_, rows.displacement);
          });
      }
      for (const PointMass<Field>& point : beam.point_masses())
      {
        const std::size_t twist {
          wall_.value_at_node(mesh_.nearest_node(point.station))};
        inertia.add_to(twist, twist, point.axial_inertia);
      }
      modes_ = Details::elastic_modes(
        stiffness, inertia, std::move(rigid), left_out, count);
    }

    /// Ascending, rad/s.
    const std::vector<Field>& angular_frequencies() const
    {
      return modes_.angular_frequencies;
    }

    /// Rotation about +x, 1/(m sqrt(kg)).
    /// \throws StructuralModesException for a mode that was not computed and a
    ///   station (m) outside the beam.
    Field twist(const std::size_t mode, const Field station) const
    {
      if (mode >= modes_.shapes.size())
      {
        throw StructuralModesException {StructuralModesError::ModeOutOfRange};
      }
      return Details::evaluate_bar(
        mesh_,
        wall_,
        mesh_.element_at(station),
        station,
        modes_.shapes[mode]);
    }

  private:

    using Rows = Details::BarElement<Field>;

    Details::Mesh<Field> mesh_;
    Details::BarField wall_;
    Details::ElasticModes<Field> modes_;
};

} // namespace StructuralModes
} // namespace Dynamics

#endif // DYNAMICS_STRUCTURAL_MODES_BAR_MODES_H
