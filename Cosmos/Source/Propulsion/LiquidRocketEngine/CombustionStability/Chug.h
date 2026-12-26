//------------------------------------------------------------------------------
/// \file Chug.h
/// \brief The slow instability in which the whole chamber and the flow through
///   the injector drive each other.
///
/// Derivation: documents/derivations/CombustionStability.md, section 7: mass
/// balance of a chamber at uniform pressure, one combustion lag per propellant,
/// injector and line with a loss proportional to the square of the flow and an
/// inertance. With one lag and no inertance this is the equation of NASA
/// SP-194, section 5.5.1; two lags: NASA TN D-3080.
/// Rust twin: cosmos_propulsion::liquid_engine::combustion_stability::chug.
///
/// The gas of the chamber keeps its temperature. That is the published model;
/// it puts the critical lag 7 to 18 percent too high (section 7.7).
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_CHUG_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_CHUG_H

#include "Numerical/RootFinding/BracketedRoot.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/DelayCharacteristic.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/DelayIntegration.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Orifice.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"

#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <optional>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace CombustionStability
{

namespace Detail
{

/// Brent's method needs a dozen; more would be a defect.
inline constexpr int chug_root_iterations {200};

} // namespace Detail

using ThrustChamber::InjectedFluid;

/// A liquid propellant on its way from a tank at constant pressure.
template <std::floating_point Field = double>
struct LiquidFeed
{
  Field mass_flow; ///< kg/s
  Field face_pressure; ///< Pa, at the injector face
  Field injector_pressure_drop; ///< Pa
  Field line_pressure_drop; ///< Pa, zero for a large manifold
  Field line_inertance; ///< 1/m, length over area summed along the line
};

/// How the burning rate of one propellant follows the chamber pressure:
/// T dmu/dt + mu = -g pi, burnt a time tau later.
template <std::floating_point Field = double>
class PropellantLoop
{
  public:

    /// Relative loss of flow per relative rise of pressure, then s and s.
    /// Throws std::invalid_argument unless all are finite and not negative.
    PropellantLoop(
      const Field flow_gain,
      const Field inertia_time,
      const Field combustion_lag
      ):
      flow_gain_{flow_gain},
      inertia_time_{inertia_time},
      combustion_lag_{combustion_lag}
    {
      const Field zero {static_cast<Field>(0)};
      require(
        flow_gain >= zero && std::isfinite(flow_gain),
        "the flow gain must be finite and not negative");
      require(
        inertia_time >= zero && std::isfinite(inertia_time),
        "the inertia time must be finite and not negative");
      require(
        combustion_lag >= zero && std::isfinite(combustion_lag),
        "the combustion lag must be finite and not negative");
    }

    /// Throws std::invalid_argument unless flow, face pressure and injector
    /// drop are positive and the numbers of the line are not negative.
    static PropellantLoop liquid(
      const LiquidFeed<Field>& feed,
      const Field combustion_lag)
    {
      const Field zero {static_cast<Field>(0)};
      require_positive(feed.mass_flow, "the mass flow of the propellant");
      require_positive(feed.face_pressure, "the pressure at the injector face");
      require_positive(
        feed.injector_pressure_drop, "the pressure drop of the injector");
      require(
        feed.line_pressure_drop >= zero && feed.line_inertance >= zero,
        "the loss and the inertance of a line must not be negative");
      const Field resistance {static_cast<Field>(2) *
        (feed.injector_pressure_drop + feed.line_pressure_drop)};
      return PropellantLoop{
        feed.face_pressure / resistance,
        feed.line_inertance * feed.mass_flow / resistance,
        combustion_lag};
    }

    /// A liquid or a gas from a manifold large enough to hold its pressure,
    /// with the stiffness of the injector, pressure drop over face pressure.
    static PropellantLoop from_manifold(
      const InjectedFluid<Field>& fluid,
      const Field stiffness_ratio,
      const Field combustion_lag)
    {
      require_positive(stiffness_ratio, "the stiffness of the injector");
      return PropellantLoop{
        std::abs(fluid.flow_sensitivity(stiffness_ratio)),
        static_cast<Field>(0),
        combustion_lag};
    }

    Field flow_gain() const
    {
      return flow_gain_;
    }

    /// s
    Field inertia_time() const
    {
      return inertia_time_;
    }

    /// s
    Field combustion_lag() const
    {
      return combustion_lag_;
    }

  private:

    Field flow_gain_;
    Field inertia_time_;
    Field combustion_lag_;
};

/// Where a loop with one lag starts to oscillate.
template <std::floating_point Field = double>
struct NeutralLag
{
  Field combustion_lag; ///< s
  Field angular_frequency; ///< rad/s
};

template <std::floating_point Field = double>
class ChugModel
{
  public:

    /// Residence time theta of the gas in s, oxidizer over fuel by mass of the
    /// two injected streams, and d ln c* / d ln r for that ratio. Throws
    /// std::invalid_argument unless time and ratio are positive and the slope
    /// is finite.
    ChugModel(
      const Field gas_residence_time,
      const Field mixture_ratio,
      const Field characteristic_velocity_slope,
      const PropellantLoop<Field>& oxidizer,
      const PropellantLoop<Field>& fuel
      ):
      residence_time_{require_positive(
        gas_residence_time, "the residence time of the gas")},
      oxidizer_weight_{},
      fuel_weight_{},
      oxidizer_{oxidizer},
      fuel_{fuel}
    {
      const Field one {static_cast<Field>(1)};
      require_positive(mixture_ratio, "the mixture ratio of the streams");
      require(
        std::isfinite(characteristic_velocity_slope),
        "the slope of the characteristic velocity must be finite");
      oxidizer_weight_ = mixture_ratio / (one + mixture_ratio) +
        characteristic_velocity_slope;
      fuel_weight_ = one / (one + mixture_ratio) -
        characteristic_velocity_slope;
    }

    /// K_o
    Field oxidizer_gain() const
    {
      return oxidizer_weight_ * oxidizer_.flow_gain();
    }

    /// K_f
    Field fuel_gain() const
    {
      return fuel_weight_ * fuel_.flow_gain();
    }

    /// 1 + theta s + sum of K e^(-s tau) / (1 + T s), times both (1 + T s).
    DelayCharacteristic<Field> characteristic() const
    {
      const Field one {static_cast<Field>(1)};
      const Field theta {residence_time_};
      const Field t_o {oxidizer_.inertia_time()};
      const Field t_f {fuel_.inertia_time()};
      const Field k_o {oxidizer_gain()};
      const Field k_f {fuel_gain()};
      return DelayCharacteristic<Field> {
        {
          one,
          theta + t_o + t_f,
          theta * (t_o + t_f) + t_o * t_f,
          theta * t_o * t_f},
        {
          {oxidizer_.combustion_lag(), {k_o, k_o * t_f}},
          {fuel_.combustion_lag(), {k_f, k_f * t_o}}}};
    }

    std::size_t unstable_root_count() const
    {
      return characteristic().roots_right_of(static_cast<Field>(0));
    }

    /// Growth rate in 1/s and angular frequency in rad/s.
    std::complex<Field> dominant_root() const
    {
      return characteristic().dominant_root();
    }

    /// The shortest lag at which this chamber starts to chug if both
    /// propellants have the same one; their own lags are ignored. Empty if no
    /// lag does it. Throws std::invalid_argument if a gain is negative.
    std::optional<NeutralLag<Field>> neutral_common_lag() const
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field pi {std::numbers::pi_v<Field>};
      const Field k_o {oxidizer_gain()};
      const Field k_f {fuel_gain()};
      require(
        k_o >= zero && k_f >= zero,
        "one crossing is certain only if no gain is negative");
      const Field gain {k_o + k_f};
      if (gain <= one)
      {
        return std::nullopt;
      }
      const auto feed = [&](const Field omega)
      {
        return k_o / std::complex<Field> {one, omega * oxidizer_.inertia_time()}
          + k_f / std::complex<Field> {one, omega * fuel_.inertia_time()};
      };
      const Field highest {
        std::sqrt((gain - one) * (gain + one)) / residence_time_};
      const auto excess = [&](const Field omega)
      {
        return std::hypot(one, omega * residence_time_) -
          std::abs(feed(omega));
      };
      // Without inertia the bound is the root itself, up to rounding.
      const Field omega {excess(highest) <= zero ? highest :
        Numerical::RootFinding::brent_root(
          excess, zero, highest, zero, Detail::chug_root_iterations)};
      return NeutralLag<Field> {
        (pi + std::arg(feed(omega)) - std::atan(omega * residence_time_)) /
          omega,
        omega};
    }

    /// Relative disturbances of the pressure, the oxidizer flow and the fuel
    /// flow, after a steady chamber is disturbed by `initial_pressure`. Throws
    /// std::invalid_argument if the step in s exceeds a positive lag, a
    /// positive inertia time or theta / (1 + |K_o| + |K_f|).
    DelayTrajectory<Field, 3> simulate(
      const Field initial_pressure,
      const Field step,
      const std::size_t steps) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      require(
        std::isfinite(initial_pressure),
        "the initial pressure must be finite");
      require(
        step * (one + std::abs(oxidizer_gain()) + std::abs(fuel_gain())) <=
          residence_time_,
        "the time step is too long for the filling of the chamber");
      for (const Field inertia_time :
        {oxidizer_.inertia_time(), fuel_.inertia_time()})
      {
        require(
          inertia_time == zero || step <= inertia_time,
          "the time step must not exceed the inertia time of a line");
      }

      using State = std::array<Field, 3>;
      // Without inertia the flow follows the pressure and is not a state.
      const auto flow = [zero](
        const PropellantLoop<Field>& loop,
        const Field pressure,
        const Field state)
      {
        return loop.inertia_time() == zero ?
          -loop.flow_gain() * pressure : state;
      };
      const auto flow_rate = [zero](
        const PropellantLoop<Field>& loop,
        const Field pressure,
        const Field state)
      {
        return loop.inertia_time() == zero ? zero :
          -(loop.flow_gain() * pressure + state) / loop.inertia_time();
      };
      const ChugModel model {*this};
      DelayTrajectory<Field, 3> trajectory {integrate_delay_equation<3>(
        [=](const Field time) -> State
        {
          return State{time < zero ? zero : initial_pressure, zero, zero};
        },
        [=](const Field, const State& state, const auto& earlier) -> State
        {
          const State oxidizer {earlier(model.oxidizer_.combustion_lag())};
          const State fuel {earlier(model.fuel_.combustion_lag())};
          return State{
            (model.oxidizer_weight_ *
                flow(model.oxidizer_, oxidizer[0], oxidizer[1]) +
              model.fuel_weight_ * flow(model.fuel_, fuel[0], fuel[2]) -
              state[0]) / model.residence_time_,
            flow_rate(model.oxidizer_, state[0], state[1]),
            flow_rate(model.fuel_, state[0], state[2])};
        },
        std::vector<Field> {
          oxidizer_.combustion_lag(), fuel_.combustion_lag()},
        step,
        steps)};
      for (State& state : trajectory.states)
      {
        state[1] = flow(oxidizer_, state[0], state[1]);
        state[2] = flow(fuel_, state[0], state[2]);
      }
      return trajectory;
    }

  private:

    Field residence_time_;
    Field oxidizer_weight_; ///< y_o + e
    Field fuel_weight_; ///< y_f - e
    PropellantLoop<Field> oxidizer_;
    PropellantLoop<Field> fuel_;
};

/// The longest stable lag over the residence time of the gas, for one stiffness
/// of both injectors, no inertia and a c* that does not depend on the mixture.
/// Empty from a stiffness of one half on. Throws std::invalid_argument unless
/// the stiffness is positive.
template <std::floating_point Field>
std::optional<Field> neutral_lag_ratio(const Field stiffness_ratio)
{
  require_positive(stiffness_ratio, "the stiffness of the injector");
  const Field one {static_cast<Field>(1)};
  const Field gain {one / (static_cast<Field>(2) * stiffness_ratio)};
  if (gain <= one)
  {
    return std::nullopt;
  }
  const Field turning {std::sqrt((gain - one) * (gain + one))};
  return (std::numbers::pi_v<Field> - std::atan(turning)) / turning;
}

/// The stiffness that a lag needs, given over the residence time of the gas.
/// The inverse of `neutral_lag_ratio`. Throws std::invalid_argument unless the
/// lag is positive.
template <std::floating_point Field>
Field neutral_stiffness_ratio(const Field lag_ratio)
{
  require_positive(lag_ratio, "the lag over the residence time");
  const Field pi {std::numbers::pi_v<Field>};
  const Field two {static_cast<Field>(2)};
  const Field turning {Numerical::RootFinding::brent_root(
    [&](const Field value)
    {
      return value * lag_ratio + std::atan(value) - pi;
    },
    pi / (two * lag_ratio),
    pi / lag_ratio,
    static_cast<Field>(0),
    Detail::chug_root_iterations)};
  return static_cast<Field>(1) /
    (two * std::hypot(static_cast<Field>(1), turning));
}

} // namespace CombustionStability
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_CHUG_H
