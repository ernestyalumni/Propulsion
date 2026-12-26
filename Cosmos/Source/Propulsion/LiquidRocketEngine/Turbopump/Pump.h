//------------------------------------------------------------------------------
/// \file Pump.h
/// \brief A pump that has a head and a torque at every speed and flow, also at
///   rest, and the flow it drives through a line.
///
/// Derivation: documents/derivations/Turbopumps.md, sections 5 and 6. Power and
/// efficiency: Sutton 9e Eq. 10-16, Humble Eq. 5.26 (p. 212). Affinity: Sutton
/// Eq. 10-8.
/// Rust twin: cosmos_propulsion::liquid_engine::turbopump::pump.
///
/// Head and torque are homogeneous quadratics in speed and flow. Nothing is
/// divided by either, so a pump at rest is an orifice and not a 0/0.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_PUMP_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_PUMP_H

#include "Propulsion/LiquidRocketEngine/Turbopump/Requirements.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Similarity.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <optional>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Turbopump
{

/// Shutoff head ratio, head slope and shutoff torque ratio of a centrifugal
/// pump. **Estimate**: fitted to NASA TM-107318 Fig. 4.1.9, read by eye, for
/// industrial pumps on water. Data of the actual pump should replace it.
inline constexpr double generic_centrifugal_shape[] {1.32, -0.89, 0.49};

/// P = mdot Delta p / (rho eta), W.
template <std::floating_point Field>
Field pump_shaft_power(
  const Field mass_flow,
  const Field pressure_rise,
  const Field density,
  const Field efficiency)
{
  return mass_flow * pressure_rise / (density * efficiency);
}

/// Properties at the mean state in the pump.
template <std::floating_point Field = double>
struct PumpedLiquid
{
  Field density; ///< kg/m^3
  Field specific_heat; ///< J/(kg K), at constant pressure
  Field thermal_expansion; ///< 1/K, -(1/rho) (d rho / dT)_p
  Field temperature; ///< K
};

/// Delta T = Delta p / (rho c_p) (1/eta - 1 + beta_T T), K. The last term is
/// the reversible heating of compression. For propellants near their boiling
/// points it is half of the rise.
template <std::floating_point Field>
Field pump_temperature_rise(
  const Field pressure_rise,
  const Field efficiency,
  const PumpedLiquid<Field>& liquid)
{
  const Field one {static_cast<Field>(1)};
  return pressure_rise / (liquid.density * liquid.specific_heat) *
    (one / efficiency - one + liquid.thermal_expansion * liquid.temperature);
}

/// The shape of a pump: head and torque over their design values as functions
/// of n = omega / omega_d and q = Q / Q_d,
///   h = a n^2 + b n q + c q^2,  t = a_t n^2 + b_t n q + c_t q^2,  q >= 0.
/// Four of the six coefficients follow from h(1, 1) = t(1, 1) = 1, from the
/// slope of the head, and from an efficiency that is stationary at (1, 1).
template <std::floating_point Field = double>
class PumpCharacteristic
{
  public:

    /// shutoff_head_ratio is h(1, 0); head_slope is dh/dq at (1, 1);
    /// shutoff_torque_ratio is t(1, 0). Throws std::invalid_argument unless the
    /// first is positive, the last is finite and not negative, and the head
    /// falls at large flow.
    PumpCharacteristic(
      const Field shutoff_head_ratio,
      const Field head_slope,
      const Field shutoff_torque_ratio
      ):
      head_slope_{head_slope},
      head_coefficients_{
        shutoff_head_ratio,
        static_cast<Field>(2) *
          (static_cast<Field>(1) - shutoff_head_ratio) - head_slope,
        head_slope - static_cast<Field>(1) + shutoff_head_ratio},
      torque_coefficients_{
        shutoff_torque_ratio,
        static_cast<Field>(1) - static_cast<Field>(2) * shutoff_torque_ratio -
          head_slope,
        head_slope + shutoff_torque_ratio}
    {
      require(
        is_positive_and_finite(shutoff_head_ratio),
        "the shutoff head ratio must be positive and finite");
      require(
        shutoff_torque_ratio >= static_cast<Field>(0) &&
          std::isfinite(shutoff_torque_ratio),
        "the shutoff torque ratio must be finite and not negative");
      require(
        head_coefficients_[2] < static_cast<Field>(0) &&
          std::isfinite(head_coefficients_[2]),
        "the head must fall at large flow: slope < 1 - shutoff head ratio");
    }

    /// The shape of generic_centrifugal_shape, an **estimate**.
    static PumpCharacteristic generic_centrifugal()
    {
      return PumpCharacteristic{
        static_cast<Field>(generic_centrifugal_shape[0]),
        static_cast<Field>(generic_centrifugal_shape[1]),
        static_cast<Field>(generic_centrifugal_shape[2])};
    }

    Field shutoff_head_ratio() const
    {
      return head_coefficients_[0];
    }

    Field head_slope() const
    {
      return head_slope_;
    }

    Field shutoff_torque_ratio() const
    {
      return torque_coefficients_[0];
    }

    /// a, b, c.
    const std::array<Field, 3>& head_coefficients() const
    {
      return head_coefficients_;
    }

    /// a_t, b_t, c_t.
    const std::array<Field, 3>& torque_coefficients() const
    {
      return torque_coefficients_;
    }

    /// h(n, q), for n >= 0 and either sign of q. Flow in reverse keeps the
    /// centrifugal term and the resistance; the term in n q belongs to an exit
    /// velocity along the blades and is dropped.
    Field head_ratio(const Field speed_ratio, const Field flow_ratio) const
    {
      const auto& [a, b, c] = head_coefficients_;
      if (flow_ratio >= static_cast<Field>(0))
      {
        return a * speed_ratio * speed_ratio + b * speed_ratio * flow_ratio +
          c * flow_ratio * flow_ratio;
      }
      return a * speed_ratio * speed_ratio - c * flow_ratio * flow_ratio;
    }

    /// t(n, q), for n >= 0 and either sign of q.
    Field torque_ratio(const Field speed_ratio, const Field flow_ratio) const
    {
      const auto& [a, b, c] = torque_coefficients_;
      if (flow_ratio >= static_cast<Field>(0))
      {
        return a * speed_ratio * speed_ratio + b * speed_ratio * flow_ratio +
          c * flow_ratio * flow_ratio;
      }
      return a * speed_ratio * speed_ratio +
        std::abs(c) * flow_ratio * flow_ratio;
    }

    /// q/n at which the head is greatest; zero when it falls from shutoff on.
    /// Operation is stable at larger flows.
    Field peak_head_flow_ratio() const
    {
      const auto& [a, b, c] = head_coefficients_;
      return std::max(
        static_cast<Field>(0),
        -b / (static_cast<Field>(2) * c));
    }

    /// The least of shaft power minus hydraulic power over all forward flows at
    /// design speed, in units of the hydraulic power at the design point. A
    /// negative value would be a pump that creates energy.
    Field minimum_dissipation(const Field design_efficiency) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field three {static_cast<Field>(3)};
      const auto& [a, b, c] = head_coefficients_;
      const auto& [a_t, b_t, c_t] = torque_coefficients_;
      // t / eta_d - h x as a cubic in x; its constant is the value at shutoff.
      const Field d_1 {b_t / design_efficiency - a};
      const Field d_2 {c_t / design_efficiency - b};
      const Field d_3 {-c};
      const Field at_shutoff {dissipation(zero, design_efficiency)};
      const Field discriminant {d_2 * d_2 - three * d_1 * d_3};
      if (!(discriminant >= zero))
      {
        return at_shutoff;
      }
      const Field root {std::sqrt(discriminant)};
      // The larger root of the derivative, in the form that does not cancel.
      const Field x {d_2 <= zero ?
        (root - d_2) / (three * d_3) :
        -d_1 / (d_2 + root)};
      if (!(x > zero))
      {
        return at_shutoff;
      }
      return std::min(at_shutoff, dissipation(x, design_efficiency));
    }

  private:

    /// D(x) = (1/eta_d - 1) t(x) + (x - 1)^2 (a_t + |c| x) at design speed.
    /// The second part is t - h x, written so that it cannot be negative.
    Field dissipation(const Field x, const Field design_efficiency) const
    {
      const Field one {static_cast<Field>(1)};
      const Field from_design {x - one};
      return (one / design_efficiency - one) * torque_ratio(one, x) +
        from_design * from_design *
          (torque_coefficients_[0] - head_coefficients_[2] * x);
    }

    Field head_slope_;
    std::array<Field, 3> head_coefficients_;
    std::array<Field, 3> torque_coefficients_;
};

/// The best-efficiency point of a pump, not merely its operating point.
template <std::floating_point Field = double>
struct PumpDesignPoint
{
  Field speed; ///< rad/s
  Field volumetric_flow; ///< m^3/s
  Field head; ///< m, of the whole pump
  Field efficiency; ///< overall
};

/// What a pump has to push against: Delta p_s + k Q^2 behind a check valve.
template <std::floating_point Field = double>
struct DischargeLine
{
  Field density; ///< kg/m^3, of the liquid
  Field static_pressure_rise; ///< Pa; negative when the tank is above
  /// Pa/(m^3/s)^2, not negative. Infinite when a valve in the line is closed.
  Field resistance;
};

template <std::floating_point Field = double>
struct PumpState
{
  Field volumetric_flow; ///< m^3/s
  Field head; ///< m
  Field pressure_rise; ///< Pa
  Field torque; ///< N m, on the shaft of the pump
  Field hydraulic_power; ///< W, into the liquid
  Field shaft_power; ///< W

  /// Hydraulic over shaft power, when both are positive.
  std::optional<Field> efficiency() const
  {
    if (hydraulic_power > static_cast<Field>(0) &&
      shaft_power > static_cast<Field>(0))
    {
      return hydraulic_power / shaft_power;
    }
    return std::nullopt;
  }
};

template <std::floating_point Field = double>
class Pump
{
  public:

    /// Throws std::invalid_argument unless speed, flow and head are positive,
    /// the efficiency is in (0, 1], and the pump dissipates at every flow.
    Pump(
      const PumpDesignPoint<Field>& design_point,
      const PumpCharacteristic<Field>& characteristic
      ):
      design_point_{design_point},
      characteristic_{characteristic}
    {
      require(
        is_positive_and_finite(design_point.speed),
        "the design speed must be positive and finite");
      require(
        is_positive_and_finite(design_point.volumetric_flow),
        "the design flow must be positive and finite");
      require(
        is_positive_and_finite(design_point.head),
        "the design head must be positive and finite");
      require(
        is_positive_fraction(design_point.efficiency),
        "the design efficiency must lie in (0, 1]");
      require(
        characteristic.minimum_dissipation(design_point.efficiency) >=
          static_cast<Field>(0),
        "this characteristic creates energy at some flow");
    }

    const PumpDesignPoint<Field>& design_point() const
    {
      return design_point_;
    }

    const PumpCharacteristic<Field>& characteristic() const
    {
      return characteristic_;
    }

    /// tau_d = rho g_0 H_d Q_d / (eta_d omega_d), N m.
    Field design_torque(const Field density) const
    {
      return pressure_rise_from_head(design_point_.head, density) *
        design_point_.volumetric_flow /
        (design_point_.efficiency * design_point_.speed);
    }

    /// The pump at any speed >= 0 and any flow, forward or reversed.
    PumpState<Field> state(
      const Field speed,
      const Field volumetric_flow,
      const Field density) const
    {
      const Field speed_ratio {speed / design_point_.speed};
      const Field flow_ratio {volumetric_flow / design_point_.volumetric_flow};
      const Field head {design_point_.head *
        characteristic_.head_ratio(speed_ratio, flow_ratio)};
      const Field pressure_rise {pressure_rise_from_head(head, density)};
      const Field torque {design_torque(density) *
        characteristic_.torque_ratio(speed_ratio, flow_ratio)};
      return PumpState<Field>{
        volumetric_flow,
        head,
        pressure_rise,
        torque,
        volumetric_flow * pressure_rise,
        speed * torque};
    }

    /// The flow, m^3/s, at which the pressure rise is what the line asks. Zero
    /// while the check valve is shut, which opens when the pressure at no flow
    /// exceeds the static pressure rise, and through an infinite resistance.
    Field flow_through(
      const Field speed,
      const DischargeLine<Field>& line) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field two {static_cast<Field>(2)};
      const Field four {static_cast<Field>(4)};
      const auto& [a, b, c] = characteristic_.head_coefficients();
      const Field design_flow {design_point_.volumetric_flow};
      const Field design_pressure_rise {
        pressure_rise_from_head(design_point_.head, line.density)};
      const Field speed_ratio {speed / design_point_.speed};
      // In units of the design point: alpha q^2 - b n q - surplus = 0.
      const Field alpha {
        line.resistance * design_flow * design_flow / design_pressure_rise - c};
      const Field surplus {a * speed_ratio * speed_ratio -
        line.static_pressure_rise / design_pressure_rise};
      if (surplus <= zero || std::isinf(line.resistance))
      {
        return zero;
      }
      const Field linear {b * speed_ratio};
      const Field root {
        std::sqrt(linear * linear + four * alpha * surplus)};
      // The positive root, in the form that does not cancel.
      const Field flow_ratio {linear >= zero ?
        (linear + root) / (two * alpha) :
        two * surplus / (root - linear)};
      return flow_ratio * design_flow;
    }

  private:

    PumpDesignPoint<Field> design_point_;
    PumpCharacteristic<Field> characteristic_;
};

} // namespace Turbopump
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_PUMP_H
