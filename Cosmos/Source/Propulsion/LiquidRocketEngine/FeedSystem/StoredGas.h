//------------------------------------------------------------------------------
/// \file StoredGas.h
/// \brief A bottle of pressurant that empties through a regulator, and how
///   large it has to be.
///
/// The regulator keeps the enthalpy of the gas. The gas that stays in the
/// bottle expands and takes up heat from the surroundings.
///
/// Derivation: documents/derivations/PropellantFeedSystem.md, section 4.
/// Rust twin: cosmos_propulsion::liquid_engine::feed_system::stored_gas.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_STORED_GAS_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_STORED_GAS_H

#include "Propulsion/LiquidRocketEngine/FeedSystem/FeedSystemError.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/UllageGas.h"

#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace FeedSystem
{

/// The gas in a bottle, or its rate of change.
template <std::floating_point Field = double>
struct BottleState
{
  Field mass; ///< kg
  Field temperature; ///< K

  BottleState add_scaled(const Field factor, const BottleState& other) const
  {
    return BottleState {
      mass + factor * other.mass,
      temperature + factor * other.temperature};
  }
};

template <std::floating_point Field = double>
class GasBottle
{
  public:

    /// \param volume m^3.
    /// \param heat_conductance Between gas and surroundings, W/K.
    /// \param surroundings_temperature K.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    GasBottle(
      const Field volume,
      const Field heat_conductance,
      const Field surroundings_temperature
      ):
      volume_{Details::positive("bottle volume", volume)},
      heat_conductance_{
        Details::not_negative("bottle heat conductance", heat_conductance)},
      surroundings_temperature_{Details::positive(
        "temperature of the surroundings",
        surroundings_temperature)}
    {}

    Field volume() const
    {
      return volume_;
    }

    Field heat_conductance() const
    {
      return heat_conductance_;
    }

    Field surroundings_temperature() const
    {
      return surroundings_temperature_;
    }

    /// \throws What the gas throws.
    template <UllageGas<Field> Gas>
    BottleState<Field> filled(
      const Gas& gas,
      const Field temperature,
      const Field pressure) const
    {
      return BottleState<Field> {
        volume_ * gas.state_at_pressure(temperature, pressure).density,
        temperature};
    }

    /// \throws What the gas throws.
    template <UllageGas<Field> Gas>
    GasState<Field> gas_state(
      const Gas& gas,
      const BottleState<Field>& state) const
    {
      return gas.state_at_density(state.temperature, state.mass / volume_);
    }

    /// (4.1). \param outflow kg/s.
    BottleState<Field> rates(
      const BottleState<Field>& state,
      const GasState<Field>& gas,
      const Field outflow) const
    {
      return BottleState<Field> {
        -outflow,
        (heat_conductance_ * (surroundings_temperature_ - state.temperature) -
          outflow * state.temperature * gas.thermal_pressure_coefficient) /
          (state.mass * gas.isochoric_heat_capacity)};
    }

  private:

    Field volume_;
    Field heat_conductance_;
    Field surroundings_temperature_;
};

/// Volume of the bottle that pushes a volume out of a tank at constant
/// pressure, for a perfect gas, m^3, (4.2).
/// \param initial_pressure Of the bottle, Pa.
/// \param end_pressure Of the bottle, Pa.
/// \param tank_pressure Pa, at most the end pressure.
/// \param displaced_volume m^3.
/// \param exponent The heat capacity ratio if nothing takes up or gives off
///   heat, 1 if bottle and ullage stay at their temperature.
/// \throws FeedSystemError<Field>::InvalidArgument.
template <std::floating_point Field>
Field stored_gas_volume(
  const Field initial_pressure,
  const Field end_pressure,
  const Field tank_pressure,
  const Field displaced_volume,
  const Field exponent)
{
  using Invalid = typename FeedSystemError<Field>::InvalidArgument;
  Details::positive("tank pressure", tank_pressure);
  Details::positive("displaced volume", displaced_volume);
  Details::positive("end pressure", end_pressure);
  Details::positive("initial pressure", initial_pressure);
  Details::positive("exponent", exponent);
  if (end_pressure < tank_pressure)
  {
    throw Invalid {"end pressure", end_pressure};
  }
  if (!(initial_pressure > end_pressure))
  {
    throw Invalid {"initial pressure", initial_pressure};
  }
  if (exponent < static_cast<Field>(1))
  {
    throw Invalid {"exponent", exponent};
  }
  return exponent * tank_pressure * displaced_volume /
    (initial_pressure - end_pressure);
}

} // namespace FeedSystem
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_STORED_GAS_H
