//------------------------------------------------------------------------------
/// \file ModalBasis.h
/// \brief Elastic modes as the assumed shapes of FlexibleBody.
///
/// Derivation: documents/derivations/FreeFreeBeamModes.md, section 8.
/// Rust twin: cosmos_dynamics::structural_modes::modal_basis.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_STRUCTURAL_MODES_MODAL_BASIS_H
#define DYNAMICS_STRUCTURAL_MODES_MODAL_BASIS_H

#include "Dynamics/FlexibleBody/BeamSection.h"
#include "Dynamics/FlexibleBody/StructuralModel.h"
#include "Dynamics/StructuralModes/AxialLoad.h"
#include "Dynamics/StructuralModes/BarModes.h"
#include "Dynamics/StructuralModes/BendingModes.h"
#include "Dynamics/StructuralModes/StructuralModesError.h"
#include "Dynamics/StructuralModes/VehicleBeam.h"

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>

namespace Dynamics
{
namespace StructuralModes
{

/// What one generalized coordinate does. Modes are counted from 0, the lowest
/// elastic one.
struct AssumedShape
{
  enum class Kind
  {
    /// v, in the plane of x and y.
    BendingY,
    /// w, in the plane of x and z.
    BendingZ,
    Axial,
    Torsion,
    /// Moves no structure: the coordinate of a slosh mass, for example.
    Unassigned
  };

  Kind kind;
  std::size_t mode;

  static AssumedShape bending_y(const std::size_t mode)
  {
    return AssumedShape {Kind::BendingY, mode};
  }

  static AssumedShape bending_z(const std::size_t mode)
  {
    return AssumedShape {Kind::BendingZ, mode};
  }

  static AssumedShape axial(const std::size_t mode)
  {
    return AssumedShape {Kind::Axial, mode};
  }

  static AssumedShape torsion(const std::size_t mode)
  {
    return AssumedShape {Kind::Torsion, mode};
  }

  static AssumedShape unassigned()
  {
    return AssumedShape {Kind::Unassigned, 0};
  }

  bool operator==(const AssumedShape&) const = default;
};

/// A square matrix over the generalized coordinates, as FlexibleBody takes it.
template <std::floating_point Field, int N>
struct ModalMatrix
{
  Field entries[N][N];
};

template <std::floating_point Field, int N>
requires (N >= 1)
class ModalBasis
{
  public:

    using Coordinates = std::array<AssumedShape, static_cast<std::size_t>(N)>;
    using Vector = std::array<Field, static_cast<std::size_t>(N)>;

    /// Coordinate i is given the shape coordinates[i], of unit modal mass.
    /// \throws StructuralModesException, for a shape that is there twice too.
    ModalBasis(
      const VehicleBeam<Field>& beam,
      const BeamModel<Field>& model,
      const Coordinates& coordinates):
      coordinates_{checked(coordinates)},
      bending_{beam, model, std::max(
        count_of(Kind::BendingY), count_of(Kind::BendingZ))},
      axial_{beam, model, count_of(Kind::Axial)},
      torsion_{beam, model, count_of(Kind::Torsion)}
    {}

    const Coordinates& coordinates() const
    {
      return coordinates_;
    }

    const BendingModes<Field>& bending() const
    {
      return bending_;
    }

    const AxialModes<Field>& axial() const
    {
      return axial_;
    }

    const TorsionalModes<Field>& torsion() const
    {
      return torsion_;
    }

    /// rad/s, zero for a coordinate without a shape.
    Vector angular_frequencies() const
    {
      Vector result;
      for (std::size_t i {0}; i < coordinates_.size(); ++i)
      {
        const std::size_t mode {coordinates_[i].mode};
        switch (coordinates_[i].kind)
        {
          case Kind::BendingY:
          case Kind::BendingZ:
            result[i] = bending_.angular_frequencies()[mode];
            break;
          case Kind::Axial:
            result[i] = axial_.angular_frequencies()[mode];
            break;
          case Kind::Torsion:
            result[i] = torsion_.angular_frequencies()[mode];
            break;
          case Kind::Unassigned:
            result[i] = static_cast<Field>(0);
            break;
        }
      }
      return result;
    }

    /// The shapes at a station (m) as the structure moves there. The slope is
    /// the rotation of the section, by which what is mounted on it turns.
    /// \throws StructuralModesException for a station outside the beam.
    FlexibleBody::BeamSection<Field, N> structure_section(
      const Field station) const
    {
      auto result {lateral_section(station)};
      for (int i {0}; i < N; ++i)
      {
        const AssumedShape& shape {coordinates_[static_cast<std::size_t>(i)]};
        if (shape.kind == Kind::Axial)
        {
          result.axial[i] = axial_.displacement(shape.mode, station);
        }
        else if (shape.kind == Kind::Torsion)
        {
          result.torsion[i] = torsion_.twist(shape.mode, station);
        }
      }
      return result;
    }

    /// The shapes for the slice of liquid of one column that rests at a station
    /// (m). It follows the wall sideways, has its own displacement along the
    /// axis and does not turn about it. Its particle is section.point(0, 0).
    /// \throws StructuralModesException for a column that does not exist and a
    ///   station (m) outside it.
    FlexibleBody::BeamSection<Field, N> liquid_section(
      const std::size_t column,
      const Field station) const
    {
      axial_.check_liquid_station(column, station);
      auto result {lateral_section(station)};
      for (int i {0}; i < N; ++i)
      {
        const AssumedShape& shape {coordinates_[static_cast<std::size_t>(i)]};
        if (shape.kind == Kind::Axial)
        {
          result.axial[i] =
            axial_.liquid_displacement(shape.mode, column, station);
        }
      }
      return result;
    }

    /// K = diag(omega_i^2) and C = diag(2 zeta_i omega_i), without axial load.
    /// \throws std::invalid_argument for a negative damping ratio.
    FlexibleBody::StructuralModel<Field, N> structural_model(
      const Field (&damping_ratios)[N]) const
    {
      Field modal_mass[N];
      Field frequency[N];
      const Vector frequencies {angular_frequencies()};
      for (int i {0}; i < N; ++i)
      {
        modal_mass[i] = static_cast<Field>(1);
        frequency[i] = frequencies[static_cast<std::size_t>(i)];
      }
      return FlexibleBody::StructuralModel<Field, N>::from_modes(
        modal_mass, frequency, damping_ratios);
    }

    /// K_N of equation (41), 1/s^2, to be subtracted from the stiffness.
    /// \throws StructuralModesException.
    ModalMatrix<Field, N> geometric_stiffness(
      const VehicleBeam<Field>& beam,
      const AxialLoad<Field>& load) const
    {
      return in_coordinates(bending_.geometric_stiffness(beam, load));
    }

    /// The integral of v_i' v_j' + w_i' w_j' from lower to upper (m), 1/(kg m).
    /// \throws StructuralModesException for a station outside the beam.
    ModalMatrix<Field, N> slope_products(
      const Field lower,
      const Field upper) const
    {
      return in_coordinates(bending_.slope_products(lower, upper));
    }

  private:

    using Kind = AssumedShape::Kind;

    static const Coordinates& checked(const Coordinates& coordinates)
    {
      for (std::size_t i {0}; i < coordinates.size(); ++i)
      {
        for (std::size_t j {0}; j < i; ++j)
        {
          if (coordinates[i].kind != Kind::Unassigned &&
            coordinates[i] == coordinates[j])
          {
            throw StructuralModesException {
              StructuralModesError::RepeatedShape};
          }
        }
      }
      return coordinates;
    }

    /// One more than the highest mode of a kind.
    std::size_t count_of(const Kind kind) const
    {
      std::size_t count {0};
      for (const AssumedShape& shape : coordinates_)
      {
        if (shape.kind == kind)
        {
          count = std::max(count, shape.mode + 1);
        }
      }
      return count;
    }

    FlexibleBody::BeamSection<Field, N> lateral_section(
      const Field station) const
    {
      auto result {
        FlexibleBody::BeamSection<Field, N>::undeformed(station)};
      for (int i {0}; i < N; ++i)
      {
        const AssumedShape& shape {coordinates_[static_cast<std::size_t>(i)]};
        if (shape.kind == Kind::BendingY)
        {
          result.lateral_y[i] = bending_.displacement(shape.mode, station);
          result.slope_y[i] = bending_.rotation(shape.mode, station);
        }
        else if (shape.kind == Kind::BendingZ)
        {
          result.lateral_z[i] = bending_.displacement(shape.mode, station);
          result.slope_z[i] = bending_.rotation(shape.mode, station);
        }
      }
      return result;
    }

    /// Bending in one plane does not work on bending in the other.
    ModalMatrix<Field, N> in_coordinates(
      const Details::DenseMatrix<Field>& by_mode) const
    {
      ModalMatrix<Field, N> result;
      for (int i {0}; i < N; ++i)
      {
        for (int j {0}; j < N; ++j)
        {
          const AssumedShape& a {coordinates_[static_cast<std::size_t>(i)]};
          const AssumedShape& b {coordinates_[static_cast<std::size_t>(j)]};
          const bool in_one_plane {a.kind == b.kind &&
            (a.kind == Kind::BendingY || a.kind == Kind::BendingZ)};
          result.entries[i][j] = in_one_plane ?
            by_mode.get(a.mode, b.mode) : static_cast<Field>(0);
        }
      }
      return result;
    }

    Coordinates coordinates_;
    BendingModes<Field> bending_;
    AxialModes<Field> axial_;
    TorsionalModes<Field> torsion_;
};

} // namespace StructuralModes
} // namespace Dynamics

#endif // DYNAMICS_STRUCTURAL_MODES_MODAL_BASIS_H
