//------------------------------------------------------------------------------
/// \file Rotor.h
/// \brief The shaft that joins a turbine and its pumps: angular acceleration,
///   steady speed, power balance and critical speed.
///
/// Derivation: documents/derivations/Turbopumps.md, sections 9 to 12. Torque
/// and power balance of a geared shaft: Sutton 9e Eqs. 10-1 to 10-6. Margin on
/// the critical speed: NASA SP-8109, p. 10.
/// Rust twin: cosmos_propulsion::liquid_engine::turbopump::rotor.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_ROTOR_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_ROTOR_H

#include "Propulsion/LiquidRocketEngine/Turbopump/Pump.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Requirements.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/SignChange.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Turbine.h"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <optional>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Turbopump
{

/// The operating speed keeps out of 0.8 to 1.2 times a critical speed.
inline constexpr double critical_speed_margin {0.2};

/// The rotating assembly, referred to the turbine shaft.
template <std::floating_point Field = double>
class Rotor
{
  public:

    /// moment_of_inertia in kg m^2: the sum of g_i^2 J_i over the geared
    /// rotors. drag_torque in N m, of bearings, seals and gears. Throws
    /// std::invalid_argument unless the first is positive and the second finite
    /// and not negative.
    Rotor(const Field moment_of_inertia, const Field drag_torque):
      moment_of_inertia_{moment_of_inertia},
      drag_torque_{drag_torque}
    {
      require(
        is_positive_and_finite(moment_of_inertia),
        "the moment of inertia must be positive and finite");
      require(
        drag_torque >= static_cast<Field>(0) && std::isfinite(drag_torque),
        "the drag torque must be finite and not negative");
    }

    Field moment_of_inertia() const
    {
      return moment_of_inertia_;
    }

    Field drag_torque() const
    {
      return drag_torque_;
    }

    /// d omega / dt in rad/s^2, from torques in N m on the turbine shaft. At
    /// rest the drag is static friction and nothing turns the rotor backward,
    /// so the result is not negative there.
    Field angular_acceleration(
      const Field speed,
      const Field turbine_torque,
      const Field load_torque) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field acceleration {
        (turbine_torque - load_torque - drag_torque_) / moment_of_inertia_};
      return speed <= zero && acceleration <= zero ? zero : acceleration;
    }

  private:

    Field moment_of_inertia_;
    Field drag_torque_;
};

/// (P_t - P_absorbed) / P_t: zero at a steady state, positive while the rotor
/// speeds up. Empty when the turbine gives no power.
template <std::floating_point Field>
std::optional<Field> power_balance_error(
  const Field turbine_power,
  const Field absorbed_power)
{
  if (!(turbine_power > static_cast<Field>(0)))
  {
    return std::nullopt;
  }
  return (turbine_power - absorbed_power) / turbine_power;
}

/// omega_c = sqrt(k / m), rad/s, of one disk of mass m, kg, on a shaft and
/// bearings of lateral stiffness k, N/m.
template <std::floating_point Field>
Field critical_speed(const Field lateral_stiffness, const Field rotor_mass)
{
  return std::sqrt(lateral_stiffness / rotor_mass);
}

/// True when the speed keeps the margin of critical_speed_margin.
template <std::floating_point Field>
bool is_clear_of_critical_speed(const Field speed, const Field critical_speed)
{
  return std::abs(speed - critical_speed) >=
    static_cast<Field>(critical_speed_margin) * critical_speed;
}

/// A speed, rad/s, at which the net torque turns from positive to negative, so
/// that the rotor returns to it from both sides. The first bound is a guess of
/// its size, not a limit. If there are several such speeds this is one of them,
/// not always the one that a rotor reaches from rest (section 10 of the note).
/// Throws std::invalid_argument when the rotor does not start, when its net
/// torque stays positive at every speed, and when the net torque is not a
/// number.
template <std::floating_point Field, typename NetTorque>
Field steady_speed(
  const NetTorque& net_torque,
  const Field first_upper_bound)
{
  const Field zero {static_cast<Field>(0)};
  require(net_torque(zero) > zero, "the rotor does not start");
  const std::optional<Field> speed {sign_change(
    net_torque,
    is_positive_and_finite(first_upper_bound) ?
      first_upper_bound :
      static_cast<Field>(1))};
  require(speed.has_value(), "the rotor has no steady speed");
  return *speed;
}

/// A pump on the shaft. speed_ratio is pump speed over turbine speed.
template <std::floating_point Field = double>
struct ShaftPump
{
  Pump<Field> pump;
  Field speed_ratio;
};

template <std::floating_point Field, std::size_t PUMPS>
struct TurbopumpState
{
  TurbineState<Field> turbine;
  std::array<PumpState<Field>, PUMPS> pumps;
  /// N m on the turbine shaft: pump torques times their speed ratios.
  Field load_torque;
  /// N m: turbine torque less load and drag.
  Field net_torque;
  Field angular_acceleration; ///< rad/s^2
};

/// One turbine and PUMPS pumps on one shaft, directly or through gears.
template <std::floating_point Field, std::size_t PUMPS>
class Turbopump
{
  public:

    /// Throws std::invalid_argument unless every speed ratio is positive.
    Turbopump(
      const Turbine<Field>& turbine,
      const std::array<ShaftPump<Field>, PUMPS>& pumps,
      const Rotor<Field>& rotor
      ):
      turbine_{turbine},
      pumps_{pumps},
      rotor_{rotor}
    {
      for (const ShaftPump<Field>& shaft_pump : pumps)
      {
        require(
          is_positive_and_finite(shaft_pump.speed_ratio),
          "the speed ratio of a pump must be positive and finite");
      }
    }

    const Turbine<Field>& turbine() const
    {
      return turbine_;
    }

    const std::array<ShaftPump<Field>, PUMPS>& pumps() const
    {
      return pumps_;
    }

    const Rotor<Field>& rotor() const
    {
      return rotor_;
    }

    /// The machine at a turbine speed >= 0, rad/s, with each pump at the flow
    /// its line lets through.
    TurbopumpState<Field, PUMPS> state(
      const Field speed,
      const TurbineSupply<Field>& supply,
      const std::array<DischargeLine<Field>, PUMPS>& lines) const
    {
      TurbopumpState<Field, PUMPS> result {};
      result.turbine = turbine_.state(speed, supply);
      result.load_torque = static_cast<Field>(0);
      for (std::size_t i {0}; i < PUMPS; ++i)
      {
        const Pump<Field>& pump {pumps_[i].pump};
        const Field speed_ratio {pumps_[i].speed_ratio};
        const Field pump_speed {speed_ratio * speed};
        result.pumps[i] = pump.state(
          pump_speed,
          pump.flow_through(pump_speed, lines[i]),
          lines[i].density);
        result.load_torque += speed_ratio * result.pumps[i].torque;
      }
      result.net_torque = result.turbine.torque - result.load_torque -
        rotor_.drag_torque();
      result.angular_acceleration = rotor_.angular_acceleration(
        speed,
        result.turbine.torque,
        result.load_torque);
      return result;
    }

    /// A speed, rad/s, at which turbine, pumps, lines and drag balance, as the
    /// free function describes it. Read state() there: if a check valve opens
    /// exactly at this speed the net torque jumps across zero and is not zero.
    Field steady_speed(
      const TurbineSupply<Field>& supply,
      const std::array<DischargeLine<Field>, PUMPS>& lines) const
    {
      // The free function, which this member hides.
      return LiquidRocketEngine::Turbopump::steady_speed(
        [&](const Field speed)
        {
          return state(speed, supply, lines).net_torque;
        },
        turbine_.runaway_speed(supply));
    }

  private:

    Turbine<Field> turbine_;
    std::array<ShaftPump<Field>, PUMPS> pumps_;
    Rotor<Field> rotor_;
};

} // namespace Turbopump
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_ROTOR_H
