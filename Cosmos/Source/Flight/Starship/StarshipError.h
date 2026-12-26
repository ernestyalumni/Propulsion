//------------------------------------------------------------------------------
/// \file StarshipError.h
/// \brief Why a vehicle could not be built from the data.
///
/// Rust twin: the enum of the same name in cosmos_flight::starship. There a
/// refusal by another module is wrapped; here that module's own exception
/// passes through. All of them are std::invalid_argument.
//------------------------------------------------------------------------------
#ifndef FLIGHT_STARSHIP_STARSHIP_ERROR_H
#define FLIGHT_STARSHIP_STARSHIP_ERROR_H

#include <stdexcept>
#include <string>

namespace Flight
{
namespace Starship
{

enum class StarshipError
{
  /// Thrust, specific impulse, pressure, diameter, c* or C_F of an engine that
  /// is not positive.
  NonPositiveEngineData,
  /// An efficiency above one: the published numbers contradict each other.
  EngineBetterThanIdeal,
  /// No constant heat capacity ratio gives the ideal thrust coefficient.
  NoHeatCapacityRatio,
  /// A nose that is not longer than wide, or a sphere wider than it.
  InvalidOutline,
  /// A share outside its range, or a negative depth or mass of a tank.
  InvalidTankData,
  /// The volumes are too small for the masses.
  PropellantDoesNotFit,
  /// The eigenvalues of the slosh wave were not found.
  NoSloshMode,
  /// Engines, domes and the like weigh more than the stage they belong to.
  PartsHeavierThanStage,
  /// No shapes at the station of some part.
  ShapesUndefined,
  /// A vehicle without any wall.
  NoWalls,
  /// Fewer or more tanks than the vehicle has, no thrust that turns, drag
  /// above thrust, or an airspeed that is not positive.
  InvalidLoading,
  /// The frequencies of the vehicle in its shapes were not found.
  NoModes
};

/// The name of the enumerator, which is that of the Rust variant.
inline const char* name_of(const StarshipError error)
{
  switch (error)
  {
    case StarshipError::NonPositiveEngineData:
      return "NonPositiveEngineData";
    case StarshipError::EngineBetterThanIdeal:
      return "EngineBetterThanIdeal";
    case StarshipError::NoHeatCapacityRatio:
      return "NoHeatCapacityRatio";
    case StarshipError::InvalidOutline:
      return "InvalidOutline";
    case StarshipError::InvalidTankData:
      return "InvalidTankData";
    case StarshipError::PropellantDoesNotFit:
      return "PropellantDoesNotFit";
    case StarshipError::NoSloshMode:
      return "NoSloshMode";
    case StarshipError::PartsHeavierThanStage:
      return "PartsHeavierThanStage";
    case StarshipError::ShapesUndefined:
      return "ShapesUndefined";
    case StarshipError::NoWalls:
      return "NoWalls";
    case StarshipError::InvalidLoading:
      return "InvalidLoading";
    case StarshipError::NoModes:
      return "NoModes";
  }
  return "UnknownError";
}

class StarshipException : public std::invalid_argument
{
  public:

    explicit StarshipException(const StarshipError error):
      std::invalid_argument{std::string {"Starship: "} + name_of(error)},
      error_{error}
    {}

    StarshipError error() const
    {
      return error_;
    }

  private:

    StarshipError error_;
};

} // namespace Starship
} // namespace Flight

#endif // FLIGHT_STARSHIP_STARSHIP_ERROR_H
