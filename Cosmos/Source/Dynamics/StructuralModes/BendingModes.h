//------------------------------------------------------------------------------
/// \file BendingModes.h
/// \brief Elastic modes of the vehicle in one lateral plane, and what an axial
///   load does to them.
///
/// Derivation: documents/derivations/FreeFreeBeamModes.md, sections 3, 6-9.
/// Rust twin: cosmos_dynamics::structural_modes::bending_modes.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_STRUCTURAL_MODES_BENDING_MODES_H
#define DYNAMICS_STRUCTURAL_MODES_BENDING_MODES_H

#include "Dynamics/StructuralModes/AxialLoad.h"
#include "Dynamics/StructuralModes/BendingElement.h"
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

enum class BeamTheory
{
  /// No shear strain. Rotary inertia counts if the table has any.
  EulerBernoulli,
  /// Shear strain and rotary inertia.
  Timoshenko
};

/// In bending Pinned holds the displacement and Clamped the rotation of the
/// section too. Both hold axial motion, and only Clamped holds twist.
enum class EndCondition
{
  Free,
  Pinned,
  Clamped
};

template <std::floating_point Field = double>
struct BeamModel
{
  BeamTheory theory;
  EndCondition aft_end;
  EndCondition fore_end;
  /// m.
  Field maximum_element_length;

  /// Timoshenko, both ends free.
  static BeamModel in_flight(const Field maximum_element_length)
  {
    return BeamModel {
      BeamTheory::Timoshenko,
      EndCondition::Free,
      EndCondition::Free,
      maximum_element_length};
  }
};

namespace Details
{

/// Distance over length below which a point mass or an axial force gets no node
/// in bending, in units of the fourth root of epsilon. There the loss by
/// rounding, epsilon (l / d)^3, meets the loss by the missing node, d / l. The
/// factor leaves a margin of 64 in rounding: note, section 9.1.
inline constexpr double NEAREST_NODE {4.0};

/// The mesh, the numbering of its values and what the ends allow.
///
/// Values are counted from the aft end: v and psi of a node, then, with shear,
/// s_0 and s_1 of the element ahead of it.
template <std::floating_point Field>
class BendingSystem
{
  public:

    using Rows = BendingElement<Field>;
    using Row = typename Rows::Row;

    /// \param forces Stations of axial forces, m. They get nodes too.
    /// \throws StructuralModesException.
    BendingSystem(
      const VehicleBeam<Field>& beam,
      const BeamModel<Field>& model,
      const std::vector<Field>& forces):
      has_shear_{model.theory == BeamTheory::Timoshenko},
      mesh_{
        beam,
        model.maximum_element_length,
        extra_nodes(beam, forces),
        static_cast<Field>(NEAREST_NODE) * beam.length() *
          std::sqrt(std::sqrt(std::numeric_limits<Field>::epsilon()))}
    {
      const std::size_t last {mesh_.element_count()};
      const auto hold = [this](const EndCondition end, const std::size_t node)
      {
        if (end != EndCondition::Free)
        {
          left_out_.push_back(displacement_value(node));
        }
        if (end == EndCondition::Clamped)
        {
          left_out_.push_back(displacement_value(node) + 1);
        }
      };
      hold(model.aft_end, 0);
      hold(model.fore_end, last);

      if (left_out_.empty())
      {
        translation_ = rigid_motion(
          static_cast<Field>(1), static_cast<Field>(0), Field {});
        rotation_ = rigid_motion(
          static_cast<Field>(0), static_cast<Field>(1), mesh_.nodes().front());
        left_out_ = {displacement_value(0), displacement_value(0) + 1};
      }
      else if (left_out_.size() == 1)
      {
        // One pin: the beam turns about it.
        const std::size_t node {
          model.aft_end == EndCondition::Pinned ? 0 : last};
        rotation_ = rigid_motion(
          static_cast<Field>(0), static_cast<Field>(1), mesh_.nodes()[node]);
        left_out_.push_back(displacement_value(node) + 1);
      }
    }

    const Mesh<Field>& mesh() const
    {
      return mesh_;
    }

    std::size_t value_count() const
    {
      return displacement_value(mesh_.element_count()) + 2;
    }

    /// Held by the ends, or suppressed to take the rigid motions away.
    const std::vector<std::size_t>& left_out() const
    {
      return left_out_;
    }

    /// v = x - x_0 and psi = 1, or empty if the ends forbid it.
    const std::vector<Field>& rotation() const
    {
      return rotation_;
    }

    std::vector<std::vector<Field>> rigid_motions() const
    {
      std::vector<std::vector<Field>> result;
      for (const std::vector<Field>* motion : {&translation_, &rotation_})
      {
        if (!motion->empty())
        {
          result.push_back(*motion);
        }
      }
      return result;
    }

    /// The first equation of (21).
    DenseMatrix<Field> stiffness(const VehicleBeam<Field>& beam) const
    {
      DenseMatrix<Field> result {empty_matrix()};
      for (std::size_t e {0}; e < mesh_.element_count(); ++e)
      {
        const Element<Field> element {mesh_.element(e)};
        visit_quadrature_points(element.aft, element.fore, {},
          [&](const Field station, const Field weight)
          {
            const SectionProperties<Field> section {
              Mesh<Field>::properties(beam, element, station)};
            const Rows rows {
              Rows::at(element.length(), element.fraction(station))};
            add_product(
              result, e, weight * section.bending_stiffness, rows.curvature);
            if (has_shear_)
            {
              add_product(
                result, e, weight * section.shear_stiffness,
                rows.shear_strain);
            }
          });
      }
      return result;
    }

    /// The second equation of (21).
    DenseMatrix<Field> mass(const VehicleBeam<Field>& beam) const
    {
      DenseMatrix<Field> result {empty_matrix()};
      std::vector<Field> ends_of_liquid;
      for (const LiquidColumn<Field>& column : beam.liquid_columns())
      {
        ends_of_liquid.push_back(column.bottom_station);
        ends_of_liquid.push_back(column.surface_station());
      }
      ends_of_liquid = sorted(std::move(ends_of_liquid));
      for (std::size_t e {0}; e < mesh_.element_count(); ++e)
      {
        const Element<Field> element {mesh_.element(e)};
        visit_quadrature_points(element.aft, element.fore, ends_of_liquid,
          [&](const Field station, const Field weight)
          {
            const SectionProperties<Field> section {
              Mesh<Field>::properties(beam, element, station)};
            const Rows rows {
              Rows::at(element.length(), element.fraction(station))};
            add_product(
              result,
              e,
              weight * (section.mass_per_length +
                beam.liquid_mass_per_length(station)),
              rows.displacement);
            add_product(
              result, e, weight * section.rotary_inertia_per_length,
              rows.rotation);
          });
      }
      for (const PointMass<Field>& point : beam.point_masses())
      {
        const std::size_t e {mesh_.element_at(point.station)};
        const Element<Field> element {mesh_.element(e)};
        const Rows rows {
          Rows::at(element.length(), element.fraction(point.station))};
        add_product(result, e, point.mass, rows.displacement);
        add_product(result, e, point.transverse_inertia, rows.rotation);
      }
      return result;
    }

    /// K_N of equation (41) in the values of the mesh.
    DenseMatrix<Field> load_matrix(
      const VehicleBeam<Field>& beam,
      const AxialLoad<Field>& load) const
    {
      DenseMatrix<Field> result {empty_matrix()};
      const std::vector<Field> breaks {load.breaks(beam)};
      for (std::size_t e {0}; e < mesh_.element_count(); ++e)
      {
        const Element<Field> element {mesh_.element(e)};
        visit_quadrature_points(element.aft, element.fore, breaks,
          [&](const Field station, const Field weight)
          {
            add_product(
              result,
              e,
              weight * load.compression(beam, station),
              Rows::at(element.length(), element.fraction(station)).slope());
          });
      }
      return result;
    }

    /// The sum of a row times the values of element e.
    Field evaluate(
      const std::size_t e,
      const Row& row,
      const std::vector<Field>& values) const
    {
      Field sum {static_cast<Field>(0)};
      for (std::size_t i {0}; i < row_length(); ++i)
      {
        sum += row[i] * values[value_of(e, i)];
      }
      return sum;
    }

  private:

    static std::vector<Field> extra_nodes(
      const VehicleBeam<Field>& beam,
      std::vector<Field> stations)
    {
      for (const PointMass<Field>& point : beam.point_masses())
      {
        stations.push_back(point.station);
      }
      return stations;
    }

    std::size_t values_per_element() const
    {
      return has_shear_ ? 4 : 2;
    }

    std::size_t row_length() const
    {
      return has_shear_ ? ELEMENT_VALUES : ELEMENT_VALUES - 2;
    }

    /// Where v of a node is; psi follows it.
    std::size_t displacement_value(const std::size_t node) const
    {
      return values_per_element() * node;
    }

    /// Where entry i of the rows of element e is.
    std::size_t value_of(const std::size_t e, const std::size_t i) const
    {
      if (i < 2)
      {
        return displacement_value(e) + i;
      }
      if (i < 4)
      {
        return displacement_value(e + 1) + i - 2;
      }
      return displacement_value(e) + i - 2;
    }

    DenseMatrix<Field> empty_matrix() const
    {
      return DenseMatrix<Field>::zeros(value_count(), value_count());
    }

    /// matrix += factor row^T row.
    void add_product(
      DenseMatrix<Field>& matrix,
      const std::size_t e,
      const Field factor,
      const Row& row) const
    {
      for (std::size_t i {0}; i < row_length(); ++i)
      {
        for (std::size_t j {0}; j < row_length(); ++j)
        {
          matrix.add_to(
            value_of(e, i), value_of(e, j), factor * row[i] * row[j]);
        }
      }
    }

    /// v = displacement + angle (x - centre), psi = angle, no strain.
    std::vector<Field> rigid_motion(
      const Field displacement,
      const Field angle,
      const Field centre) const
    {
      std::vector<Field> values(value_count(), static_cast<Field>(0));
      for (std::size_t node {0}; node < mesh_.nodes().size(); ++node)
      {
        values[displacement_value(node)] =
          displacement + angle * (mesh_.nodes()[node] - centre);
        values[displacement_value(node) + 1] = angle;
      }
      return values;
    }

    bool has_shear_;
    Mesh<Field> mesh_;
    std::vector<std::size_t> left_out_;
    std::vector<Field> translation_;
    std::vector<Field> rotation_;
};

} // namespace Details

/// The lowest elastic modes in one lateral plane, of unit modal mass. Rigid
/// motions that the ends allow are not among them.
template <std::floating_point Field = double>
class BendingModes
{
  public:

    /// \throws StructuralModesException.
    BendingModes(
      const VehicleBeam<Field>& beam,
      const BeamModel<Field>& model,
      const std::size_t count):
      system_{beam, model, {}},
      modes_{Details::elastic_modes(
        system_.stiffness(beam),
        system_.mass(beam),
        system_.rigid_motions(),
        system_.left_out(),
        count)}
    {}

    /// Ascending, rad/s.
    const std::vector<Field>& angular_frequencies() const
    {
      return modes_.angular_frequencies;
    }

    /// v of the axis, 1/sqrt(kg).
    /// \throws StructuralModesException for a mode that was not computed and a
    ///   station (m) outside the beam. So do the next two.
    Field displacement(const std::size_t mode, const Field station) const
    {
      return evaluate(mode, station, [](const Rows& rows)
      {
        return rows.displacement;
      });
    }

    /// psi, by which the section and what is mounted on it turn,
    /// 1/(m sqrt(kg)).
    Field rotation(const std::size_t mode, const Field station) const
    {
      return evaluate(mode, station, [](const Rows& rows)
      {
        return rows.rotation;
      });
    }

    /// v' of the axis, 1/(m sqrt(kg)). At a node that of the element ahead.
    Field slope(const std::size_t mode, const Field station) const
    {
      return evaluate(mode, station, [](const Rows& rows)
      {
        return rows.slope();
      });
    }

    /// S_ij of equation (41): the integral of v_i' v_j' from lower to upper
    /// (m), 1/(kg m).
    /// \throws StructuralModesException for a station outside the beam.
    Details::DenseMatrix<Field> slope_products(
      const Field lower,
      const Field upper) const
    {
      // Refuses what is outside.
      system_.mesh().element_at(lower);
      system_.mesh().element_at(upper);
      Details::DenseMatrix<Field> result {empty_matrix()};
      const Field sign {static_cast<Field>(upper < lower ? -1 : 1)};
      add_slope_products(
        result,
        std::min(lower, upper),
        std::max(lower, upper),
        {},
        [sign](const Field)
        {
          return sign;
        });
      return result;
    }

    /// K_N of equation (41), 1/s^2, to be subtracted from diag(omega^2).
    /// \param beam May be filled otherwise than the beam of the modes, but must
    ///   have the same ends.
    /// \throws StructuralModesException.
    Details::DenseMatrix<Field> geometric_stiffness(
      const VehicleBeam<Field>& beam,
      const AxialLoad<Field>& load) const
    {
      load.validate(beam);
      const Field aft {system_.mesh().nodes().front()};
      const Field fore {system_.mesh().nodes().back()};
      if (beam.aft_station() != aft || beam.fore_station() != fore)
      {
        throw StructuralModesException {StructuralModesError::DifferentEnds};
      }
      Details::DenseMatrix<Field> result {empty_matrix()};
      add_slope_products(
        result,
        aft,
        fore,
        load.breaks(beam),
        [&beam, &load](const Field station)
        {
          return load.compression(beam, station);
        });
      return result;
    }

  private:

    using Rows = Details::BendingElement<Field>;

    Details::DenseMatrix<Field> empty_matrix() const
    {
      const std::size_t count {modes_.shapes.size()};
      return Details::DenseMatrix<Field>::zeros(count, count);
    }

    template <typename Select>
    Field evaluate(
      const std::size_t mode,
      const Field station,
      Select&& select) const
    {
      if (mode >= modes_.shapes.size())
      {
        throw StructuralModesException {StructuralModesError::ModeOutOfRange};
      }
      const std::size_t e {system_.mesh().element_at(station)};
      const Details::Element<Field> element {system_.mesh().element(e)};
      return system_.evaluate(
        e,
        select(Rows::at(element.length(), element.fraction(station))),
        modes_.shapes[mode]);
    }

    /// result_ij += integral of weight(x) v_i' v_j'.
    template <typename Weight>
    void add_slope_products(
      Details::DenseMatrix<Field>& result,
      const Field lower,
      const Field upper,
      const std::vector<Field>& breaks,
      Weight&& weight_at) const
    {
      const std::size_t count {modes_.shapes.size()};
      std::vector<Field> slopes(count, static_cast<Field>(0));
      for (std::size_t e {0}; e < system_.mesh().element_count(); ++e)
      {
        const Details::Element<Field> element {system_.mesh().element(e)};
        Details::visit_quadrature_points(
          std::max(element.aft, lower),
          std::min(element.fore, upper),
          breaks,
          [&](const Field station, const Field weight)
          {
            const typename Rows::Row row {
              Rows::at(element.length(), element.fraction(station)).slope()};
            for (std::size_t i {0}; i < count; ++i)
            {
              slopes[i] = system_.evaluate(e, row, modes_.shapes[i]);
            }
            const Field factor {weight * weight_at(station)};
            for (std::size_t i {0}; i < count; ++i)
            {
              for (std::size_t j {0}; j < count; ++j)
              {
                result.add_to(i, j, factor * slopes[i] * slopes[j]);
              }
            }
          });
      }
    }

    Details::BendingSystem<Field> system_;
    Details::ElasticModes<Field> modes_;
};

} // namespace StructuralModes
} // namespace Dynamics

#endif // DYNAMICS_STRUCTURAL_MODES_BENDING_MODES_H
