//------------------------------------------------------------------------------
/// \file Screech.h
/// \brief Growth of one acoustic mode under combustion with a sensitive time
///   lag.
///
/// Derivation: documents/derivations/CombustionStability.md, sections 4 and 5:
/// first order in the Mach number from the equations of a flow with
/// combustion. Time lag and interaction index: NASA SP-194, Eqs. 4.2.1-1 to
/// 4.2.1-4; its loss terms, Eqs. 4.2.2-23 and 4.2.2-29, as a check.
/// Rust twin: cosmos_propulsion::liquid_engine::combustion_stability::screech.
///
/// The combustion here answers the pressure and not the velocity along the
/// drops, which also drives transverse modes. A transverse mode that this model
/// calls stable is therefore not proven stable; one that it calls unstable is
/// suspect.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_SCREECH_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_SCREECH_H

#include "Propulsion/LiquidRocketEngine/CombustionStability/Absorber.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/AcousticModes.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/DelayCharacteristic.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/DelayIntegration.h"
#include "Propulsion/LiquidRocketEngine/CombustionStability/NozzleAdmittance.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"

#include <algorithm>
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

/// The mean flow that a mode lives in.
template <std::floating_point Field = double>
struct ChamberFlow
{
  Field mach; ///< at the nozzle entrance
  Field heat_capacity_ratio;
  Field burning_length; ///< m from the injector face, zero for a thin zone
};

/// W'/W = n (p'(t) - p'(t - tau)) / p.
template <std::floating_point Field = double>
struct CombustionResponse
{
  Field interaction_index; ///< n
  Field sensitive_lag; ///< tau in s
};

/// A response on the border between growth and decay.
template <std::floating_point Field = double>
struct NeutralResponse
{
  CombustionResponse<Field> response;
  Field angular_frequency; ///< rad/s of the oscillation that neither grows nor
                           ///< decays
};

/// s^2 + 2 D s + omega_0^2 = 2 G n s (1 - e^(-s tau)) for one mode.
template <std::floating_point Field = double>
class ModalStability
{
  public:

    /// Throws std::invalid_argument unless 0 < M < 1, gamma > 1, the burning
    /// zone fits in the cavity, the mode is a sound wave, and the losses and
    /// the shifted frequency are positive.
    ///
    /// `nozzle_admittance` is that of section 3 for a longitudinal mode; for a
    /// transverse or mixed one it is zero unless something better is known.
    ModalStability(
      const CavityMode<Field>& mode,
      const ChamberFlow<Field>& flow,
      const std::complex<Field>& nozzle_admittance
      ):
      mode_{mode},
      angular_frequency_{},
      driving_rate_{},
      damping_rate_{}
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field length {mode.cavity().length()};
      require(
        flow.mach > zero && flow.mach < one,
        "the Mach number at the nozzle entrance must lie in (0, 1)");
      require(
        flow.heat_capacity_ratio > one &&
          std::isfinite(flow.heat_capacity_ratio),
        "the heat capacity ratio must be finite and above 1");
      require(
        flow.burning_length >= zero && flow.burning_length <= length,
        "the burning zone must fit in the chamber");
      require(
        mode.angular_frequency() > zero,
        "the uniform mode is not a sound wave");
      require(
        std::isfinite(nozzle_admittance.real()) &&
          std::isfinite(nozzle_admittance.imag()),
        "the admittance of the nozzle must be finite");

      const Field gamma {flow.heat_capacity_ratio};
      const Field sigma {mode.axial_fraction()};
      const Field burning_mean {mean_over_burning_zone(
        mode.axial_wavenumber() * flow.burning_length,
        mode.mode().longitudinal)};
      // a / (2 epsilon L)
      const Field rate {mode.cavity().speed_of_sound() /
        (two * mode.axial_mean_square() * length)};
      driving_rate_ = gamma * burning_mean * flow.mach * rate;
      damping_rate_ = rate * (flow.mach *
        (one + sigma + (gamma - two * sigma) * burning_mean) +
        nozzle_admittance.real());
      angular_frequency_ =
        mode.angular_frequency() - rate * nozzle_admittance.imag();
      require(
        damping_rate_ > zero,
        "the nozzle feeds the mode more than the flow takes from it");
      require(
        angular_frequency_ > zero,
        "the nozzle shifts the frequency of the mode below zero");
    }

    /// A longitudinal mode between the injector face and this nozzle: the
    /// closed cylinder of the same frequency, damped by what the nozzle does
    /// not return. Lengths in m.
    static ModalStability longitudinal(
      const Field cylinder_length,
      const Field speed_of_sound,
      const Field burning_length,
      const ConvergentNozzle<Field>& nozzle,
      const std::size_t half_waves)
    {
      const LongitudinalEnd<Field> end {nozzle.longitudinal_end(
        cylinder_length,
        speed_of_sound,
        half_waves)};
      require(
        burning_length <= cylinder_length,
        "the burning zone must fit in the cylinder");
      const CylindricalCavity<Field> cavity {
        nozzle.entrance_radius(),
        end.acoustic_length,
        speed_of_sound};
      return ModalStability{
        cavity.mode(AcousticMode{half_waves, 0, 0}),
        ChamberFlow<Field> {
          nozzle.entrance_mach(),
          nozzle.heat_capacity_ratio(),
          burning_length},
        std::complex<Field> {end.attenuation, static_cast<Field>(0)}};
    }

    /// The mode, with the acoustic length in use.
    const CavityMode<Field>& mode() const
    {
      return mode_;
    }

    /// omega_0 in rad/s, with the shift by the nozzle.
    Field angular_frequency() const
    {
      return angular_frequency_;
    }

    /// G in 1/s: growth per unit of the response in phase with the pressure.
    Field driving_rate() const
    {
      return driving_rate_;
    }

    /// D in 1/s: decay without a response of the combustion.
    Field damping_rate() const
    {
      return damping_rate_;
    }

    /// Below D / (2 G) no lag makes the mode grow.
    Field minimum_interaction_index() const
    {
      return damping_rate_ / (static_cast<Field>(2) * driving_rate_);
    }

    /// Half a period, in s.
    Field most_sensitive_lag() const
    {
      return std::numbers::pi_v<Field> / angular_frequency_;
    }

    /// The response that keeps an oscillation of this frequency in rad/s, on
    /// the branch with `branch` more periods of lag. Throws
    /// std::invalid_argument unless the frequency is positive.
    NeutralResponse<Field> neutral_response(
      const Field angular_frequency,
      const std::size_t branch) const
    {
      require_positive(angular_frequency, "the frequency of the oscillation");
      const Field two {static_cast<Field>(2)};
      const Field detuning {
        (angular_frequency - angular_frequency_) *
          (angular_frequency + angular_frequency_) / (two * angular_frequency)};
      const Field phase {two * std::atan2(damping_rate_, detuning) +
        two * std::numbers::pi_v<Field> * static_cast<Field>(branch)};
      return NeutralResponse<Field> {
        CombustionResponse<Field> {
          (damping_rate_ * damping_rate_ + detuning * detuning) /
            (two * driving_rate_ * damping_rate_),
          phase / angular_frequency},
        angular_frequency};
    }

    /// Change of s from i omega_0 to first order: growth rate in 1/s and shift
    /// of the frequency in rad/s. Like every method that takes a response it
    /// throws std::invalid_argument unless index and lag are finite and not
    /// negative.
    std::complex<Field> first_order_change(
      const CombustionResponse<Field>& response) const
    {
      require_response(response);
      const Field gain {driving_rate_ * response.interaction_index};
      const Field phase {angular_frequency_ * response.sensitive_lag};
      const Field half_sine {std::sin(phase / static_cast<Field>(2))};
      return std::complex<Field> {
        static_cast<Field>(2) * gain * half_sine * half_sine - damping_rate_,
        gain * std::sin(phase)};
    }

    /// The modal equation as a quasi-polynomial, with or without an absorber.
    DelayCharacteristic<Field> characteristic(
      const CombustionResponse<Field>& response,
      const std::optional<ModalAbsorber<Field>>& absorber = std::nullopt) const
    {
      require_response(response);
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field drive {
        two * driving_rate_ * response.interaction_index};
      const Field friction {two * damping_rate_ - drive};
      const Field stiffness {angular_frequency_ * angular_frequency_};
      if (!absorber)
      {
        return DelayCharacteristic<Field> {
          {stiffness, friction, one},
          {{response.sensitive_lag, {zero, drive}}}};
      }
      const Field delta {absorber->bandwidth()};
      const Field resonance {
        absorber->angular_frequency() * absorber->angular_frequency()};
      const Field coupling {absorber->coupling() * absorber->coupling()};
      return DelayCharacteristic<Field> {
        {
          stiffness * resonance,
          stiffness * delta + friction * resonance,
          stiffness + resonance + friction * delta + coupling,
          friction + delta,
          one},
        {{
          response.sensitive_lag,
          {zero, drive * resonance, drive * delta, drive}}}};
    }

    /// Growth rate in 1/s and angular frequency in rad/s of what grows fastest.
    std::complex<Field> dominant_root(
      const CombustionResponse<Field>& response,
      const std::optional<ModalAbsorber<Field>>& absorber = std::nullopt) const
    {
      return characteristic(response, absorber).dominant_root();
    }

    /// The amplitude P, its rate, and the coordinate of the absorber and its
    /// rate, after a chamber at rest is disturbed by P(0). Throws
    /// std::invalid_argument if the step in s exceeds a positive lag or one
    /// radian of the fastest rate.
    DelayTrajectory<Field, 4> simulate(
      const CombustionResponse<Field>& response,
      const std::optional<ModalAbsorber<Field>>& absorber,
      const Field initial_pressure,
      const Field step,
      const std::size_t steps) const
    {
      require_response(response);
      require(
        std::isfinite(initial_pressure),
        "the initial pressure must be finite");
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field drive {two * driving_rate_ * response.interaction_index};
      const Field delta {absorber ? absorber->bandwidth() : zero};
      const Field resonance {absorber ? absorber->angular_frequency() : zero};
      const Field coupling {absorber ? absorber->coupling() : zero};
      const Field fastest {std::max({
        angular_frequency_,
        two * damping_rate_ + drive,
        delta,
        resonance,
        coupling})};
      require(
        step * fastest <= one,
        "the time step exceeds one radian of the fastest rate");

      const Field damping {damping_rate_};
      const Field frequency {angular_frequency_};
      const Field lag {response.sensitive_lag};
      using State = std::array<Field, 4>;
      return integrate_delay_equation<4>(
        [=](const Field time) -> State
        {
          return State{time < zero ? zero : initial_pressure, zero, zero, zero};
        },
        [=](const Field, const State& state, const auto& earlier) -> State
        {
          const Field absorbed {state[0] - delta * state[3] -
            resonance * resonance * state[2]};
          return State{
            state[1],
            drive * (state[1] - earlier(lag)[1]) -
              two * damping * state[1] - frequency * frequency * state[0] -
              coupling * coupling * absorbed,
            state[3],
            absorbed};
        },
        std::vector<Field> {lag},
        step,
        steps);
    }

  private:

    static void require_response(const CombustionResponse<Field>& response)
    {
      require(
        response.interaction_index >= static_cast<Field>(0) &&
          std::isfinite(response.interaction_index),
        "the interaction index must be finite and not negative");
      require(
        response.sensitive_lag >= static_cast<Field>(0) &&
          std::isfinite(response.sensitive_lag),
        "the sensitive time lag must be finite and not negative");
    }

    /// Mean of cos^2(k_x x) for 0 <= k_x x <= phase.
    static Field mean_over_burning_zone(
      const Field phase,
      const std::size_t half_waves)
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      if (half_waves == 0 || phase == static_cast<Field>(0))
      {
        return one;
      }
      return (one + std::sin(two * phase) / (two * phase)) / two;
    }

    CavityMode<Field> mode_;
    Field angular_frequency_;
    Field driving_rate_;
    Field damping_rate_;
};

} // namespace CombustionStability
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_SCREECH_H
