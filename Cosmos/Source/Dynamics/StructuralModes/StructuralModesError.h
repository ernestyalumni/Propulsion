//------------------------------------------------------------------------------
/// \file StructuralModesError.h
/// \brief Why an input of the structural-modes module is refused.
///
/// Derivation: documents/derivations/FreeFreeBeamModes.md, section 10.
/// Rust twin: cosmos_dynamics::structural_modes::StructuralModesError. Its
/// index is a field of the variant, here it is a member of the exception.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_STRUCTURAL_MODES_STRUCTURAL_MODES_ERROR_H
#define DYNAMICS_STRUCTURAL_MODES_STRUCTURAL_MODES_ERROR_H

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>

namespace Dynamics
{
namespace StructuralModes
{

/// Infinite values and NaN fail the same check as a value of the wrong sign.
enum class StructuralModesError
{
  /// A radius, thickness, modulus or density of a shell that is not positive.
  NonPositiveShellProperty,
  /// A wall thicker than a tenth of the radius. A thickness in millimetres ends
  /// here.
  ShellNotThin,
  /// Outside [0, 1/2].
  PoissonRatioOutOfRange,
  /// A height, density, modulus or stiffness that is not positive, given to
  /// LiquidColumn::in_shell, or a core that leaves too little room.
  NonPositiveLiquidProperty,
  /// A beam needs two stations.
  TooFewStations,
  /// Not finite, below its predecessor, or the third at one place.
  StationsNotAscending,
  /// A repeated station at an end of the beam, where a jump means nothing.
  JumpAtEnd,
  /// A stiffness or a mass per length that is not positive.
  NonPositiveSectionProperty,
  NegativeRotaryInertia,
  /// A negative mass or moment of inertia.
  InvalidPointMass,
  PointMassOutsideBeam,
  /// A height, area, density, modulus or stiffness that is not positive.
  InvalidLiquidColumn,
  LiquidColumnOutsideBeam,
  /// Both ends of the column fall on one node: note, section 9.1.
  LiquidColumnTooShort,
  NonPositiveElementLength,
  /// More than MAXIMUM_ELEMENT_COUNT.
  TooManyElements,
  /// More modes than the mesh has values with inertia, or one so far above the
  /// first that the solver cannot tell it from a value without inertia.
  TooManyModes,
  /// By equation (49) rounding may have changed a squared frequency or a load
  /// factor by a part in 1000.
  LostToRoundOff,
  /// The stiffness matrix lost even its definiteness to rounding.
  StiffnessNotPositiveDefinite,
  /// A matrix entry overflowed, or the eigenvalues did not settle.
  EigenvaluesNotFound,
  /// Nothing is extrapolated.
  StationOutsideBeam,
  StationOutsideLiquid,
  ModeOutOfRange,
  LiquidColumnOutOfRange,
  /// One mode on two generalized coordinates: they could not be told apart.
  RepeatedShape,
  NonFiniteLoad,
  LoadOutsideBeam,
  /// The masses belong to a beam that ends elsewhere than that of the modes.
  DifferentEnds,
  /// The beam is free to turn and the integral of the compression is zero.
  LoadWithoutNetCompression
};

/// The name of the enumerator, which is that of the Rust variant.
inline const char* name_of(const StructuralModesError error)
{
  switch (error)
  {
    case StructuralModesError::NonPositiveShellProperty:
      return "NonPositiveShellProperty";
    case StructuralModesError::ShellNotThin:
      return "ShellNotThin";
    case StructuralModesError::PoissonRatioOutOfRange:
      return "PoissonRatioOutOfRange";
    case StructuralModesError::NonPositiveLiquidProperty:
      return "NonPositiveLiquidProperty";
    case StructuralModesError::TooFewStations:
      return "TooFewStations";
    case StructuralModesError::StationsNotAscending:
      return "StationsNotAscending";
    case StructuralModesError::JumpAtEnd:
      return "JumpAtEnd";
    case StructuralModesError::NonPositiveSectionProperty:
      return "NonPositiveSectionProperty";
    case StructuralModesError::NegativeRotaryInertia:
      return "NegativeRotaryInertia";
    case StructuralModesError::InvalidPointMass:
      return "InvalidPointMass";
    case StructuralModesError::PointMassOutsideBeam:
      return "PointMassOutsideBeam";
    case StructuralModesError::InvalidLiquidColumn:
      return "InvalidLiquidColumn";
    case StructuralModesError::LiquidColumnOutsideBeam:
      return "LiquidColumnOutsideBeam";
    case StructuralModesError::LiquidColumnTooShort:
      return "LiquidColumnTooShort";
    case StructuralModesError::NonPositiveElementLength:
      return "NonPositiveElementLength";
    case StructuralModesError::TooManyElements:
      return "TooManyElements";
    case StructuralModesError::TooManyModes:
      return "TooManyModes";
    case StructuralModesError::LostToRoundOff:
      return "LostToRoundOff";
    case StructuralModesError::StiffnessNotPositiveDefinite:
      return "StiffnessNotPositiveDefinite";
    case StructuralModesError::EigenvaluesNotFound:
      return "EigenvaluesNotFound";
    case StructuralModesError::StationOutsideBeam:
      return "StationOutsideBeam";
    case StructuralModesError::StationOutsideLiquid:
      return "StationOutsideLiquid";
    case StructuralModesError::ModeOutOfRange:
      return "ModeOutOfRange";
    case StructuralModesError::LiquidColumnOutOfRange:
      return "LiquidColumnOutOfRange";
    case StructuralModesError::RepeatedShape:
      return "RepeatedShape";
    case StructuralModesError::NonFiniteLoad:
      return "NonFiniteLoad";
    case StructuralModesError::LoadOutsideBeam:
      return "LoadOutsideBeam";
    case StructuralModesError::DifferentEnds:
      return "DifferentEnds";
    case StructuralModesError::LoadWithoutNetCompression:
      return "LoadWithoutNetCompression";
  }
  return "UnknownError";
}

/// What every function of this module throws. The index counts from zero in the
/// list that holds the refused entry.
class StructuralModesException : public std::invalid_argument
{
  public:

    explicit StructuralModesException(
      const StructuralModesError error,
      const std::optional<std::size_t> index = std::nullopt):
      std::invalid_argument{
        std::string {"StructuralModes: "} + name_of(error) +
        (index ? " at index " + std::to_string(*index) : std::string {})},
      error_{error},
      index_{index}
    {}

    StructuralModesError error() const
    {
      return error_;
    }

    std::optional<std::size_t> index() const
    {
      return index_;
    }

  private:

    StructuralModesError error_;
    std::optional<std::size_t> index_;
};

} // namespace StructuralModes
} // namespace Dynamics

#endif // DYNAMICS_STRUCTURAL_MODES_STRUCTURAL_MODES_ERROR_H
