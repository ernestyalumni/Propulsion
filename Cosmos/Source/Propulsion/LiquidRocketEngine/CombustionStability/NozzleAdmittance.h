//------------------------------------------------------------------------------
/// \file NozzleAdmittance.h
/// \brief The converging part of a choked nozzle as the end of the chamber that
///   a plane sound wave meets.
///
/// Derivation: documents/derivations/CombustionStability.md, section 3, from
/// the linearized equations of one-dimensional isentropic flow. The limit of
/// low frequency and the effect of length: NASA SP-194, sections 3.6 and
/// 4.2.2.3.
/// Rust twin:
/// cosmos_propulsion::liquid_engine::combustion_stability::nozzle_admittance.
///
/// Y = u' / (a P) with u' into the nozzle and P = p' / (gamma p). Not for waves
/// that vary across the nozzle.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_NOZZLE_ADMITTANCE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_NOZZLE_ADMITTANCE_H

#include "Propulsion/LiquidRocketEngine/ThrustChamber/Bisection.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/ChamberGeometry.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/FiniteContraction.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <numbers>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace CombustionStability
{

using ThrustChamber::ChamberGeometry;
using ThrustChamber::require;
using ThrustChamber::require_positive;

/// The integration starts this fraction of the throat arc upstream of the
/// throat, with the solution that is regular there.
inline constexpr double throat_offset {1.0e-5};

/// Steps over ln(1 / throat_offset) at low frequency.
inline constexpr double nozzle_steps {400.0};

/// Radians that the solution may turn in the nozzle. Beyond it the frequency is
/// in the wrong unit or the wave is too short for a plane wave. An estimate.
inline constexpr double maximum_phase {1000.0};

/// No longitudinal mode is said to exist when less than e^-2 of the wave
/// returns from the nozzle. A convention.
inline constexpr double maximum_attenuation {1.0};

/// (gamma - 1) M / 2, the limit of a nozzle much shorter than the wave.
template <std::floating_point Field>
Field compact_nozzle_admittance(
  const Field mach,
  const Field heat_capacity_ratio)
{
  return (heat_capacity_ratio - static_cast<Field>(1)) * mach /
    static_cast<Field>(2);
}

/// What the nozzle does to a plane wave of one frequency.
template <std::floating_point Field = double>
struct NozzleEnd
{
  std::complex<Field> admittance; ///< Y at the nozzle entrance
  Field reflection_phase; ///< rad, imaginary part of artanh Y, continuous

  /// Real part of artanh Y: a wave returns with e^(-2 attenuation) of its
  /// amplitude.
  Field attenuation() const
  {
    const std::complex<Field> one {static_cast<Field>(1)};
    return static_cast<Field>(0.5) * std::log(
      std::abs(one + admittance) / std::abs(one - admittance));
  }
};

/// A longitudinal mode of a cylinder that this nozzle closes.
template <std::floating_point Field = double>
struct LongitudinalEnd
{
  Field angular_frequency; ///< rad/s
  Field acoustic_length; ///< m, of the closed cylinder with this frequency
  Field attenuation; ///< decay rate times cylinder length over speed of sound
};

/// A cone that a circular arc joins to the throat.
template <std::floating_point Field = double>
class ConvergentNozzle
{
  public:

    /// gamma, radii in m of the entrance and the throat, half-angle of the cone
    /// in rad, radius of curvature in m of the wall at the throat. Throws
    /// std::invalid_argument unless gamma > 1, the lengths are positive, the
    /// angle lies in (0, pi/2) and the arc ends inside the entrance radius.
    ConvergentNozzle(
      const Field heat_capacity_ratio,
      const Field entrance_radius,
      const Field throat_radius,
      const Field half_angle,
      const Field throat_curvature_radius
      ):
      gamma_{heat_capacity_ratio},
      entrance_radius_{require_positive(
        entrance_radius, "the radius of the nozzle entrance")},
      throat_radius_{require_positive(
        throat_radius, "the radius of the throat")},
      half_angle_{half_angle},
      curvature_radius_{require_positive(
        throat_curvature_radius, "the radius of curvature at the throat")}
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      require(
        heat_capacity_ratio > one && std::isfinite(heat_capacity_ratio),
        "the heat capacity ratio must be finite and above 1");
      require(
        half_angle > static_cast<Field>(0) &&
          half_angle < std::numbers::pi_v<Field> / two,
        "the half-angle of the convergent cone must lie in (0, pi/2) rad");
      arc_length_ = curvature_radius_ * std::sin(half_angle_);
      arc_end_radius_ = throat_radius_ + rise(arc_length_);
      require(
        arc_end_radius_ <= entrance_radius_,
        "the arc of the throat does not fit inside the nozzle entrance");
      length_ = arc_length_ +
        (entrance_radius_ - arc_end_radius_) / std::tan(half_angle_);
      const Field ratio {entrance_radius_ / throat_radius_};
      entrance_mach_ =
        ThrustChamber::subsonic_mach_at_area_ratio(ratio * ratio, gamma_);
      entrance_temperature_factor_ = temperature_factor(entrance_mach_);
      throat_mach_gradient_ = std::sqrt((gamma_ + one) /
        (two * throat_radius_ * curvature_radius_));
      throat_velocity_gradient_ =
        std::sqrt(two * entrance_temperature_factor_ / (gamma_ + one)) *
        two / (gamma_ + one) * throat_mach_gradient_;
    }

    /// The cone of a chamber, with its sharp throat rounded.
    static ConvergentNozzle of_chamber(
      const ChamberGeometry<Field>& geometry,
      const Field heat_capacity_ratio,
      const Field throat_curvature_radius)
    {
      return ConvergentNozzle{
        heat_capacity_ratio,
        geometry.chamber_radius(),
        geometry.throat_radius(),
        geometry.convergent_half_angle(),
        throat_curvature_radius};
    }

    Field heat_capacity_ratio() const
    {
      return gamma_;
    }

    Field entrance_radius() const
    {
      return entrance_radius_;
    }

    /// Mach number of the mean flow where the cone begins.
    Field entrance_mach() const
    {
      return entrance_mach_;
    }

    /// From the entrance to the throat, in m.
    Field length() const
    {
      return length_;
    }

    /// The admittance at a frequency in rad/s; the speed of sound in m/s is
    /// that of the gas at the entrance. Throws std::invalid_argument for a
    /// negative frequency and for a wave that turns by more than
    /// `maximum_phase` in the nozzle.
    NozzleEnd<Field> end_condition(
      const Field angular_frequency,
      const Field speed_of_sound) const
    {
      require_positive(speed_of_sound, "the speed of sound");
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field wavenumber {angular_frequency / speed_of_sound};
      const Field phase {wavenumber *
        std::max(length_ / entrance_mach_, one / throat_velocity_gradient_)};
      require(
        phase >= zero && phase <= static_cast<Field>(maximum_phase),
        "the frequency must not be negative, nor so high that the wave turns "
        "by more than 1000 rad in the nozzle");

      const Complex i_wavenumber {zero, wavenumber};
      Wave wave {
        throat_mach_gradient_ * static_cast<Field>(throat_offset) *
          arc_length_,
        (i_wavenumber + (gamma_ - one) * throat_velocity_gradient_) /
          (i_wavenumber + two * throat_velocity_gradient_),
        zero};
      wave.echo_angle = std::arg(echo(wave));

      const Field start {std::log(static_cast<Field>(throat_offset))};
      const Field steps {
        static_cast<Field>(nozzle_steps) * std::max(one, phase)};
      const Field entrance {std::log(length_ / arc_length_)};
      integrate(wave, i_wavenumber, start, zero, steps, true);
      integrate(
        wave,
        i_wavenumber,
        zero,
        entrance,
        steps * entrance / -start,
        false);
      // The Mach number of the area ratio is exact, the integrated one is not.
      const Complex before {echo(wave)};
      wave.mach_deficit = one - entrance_mach_;
      wave.echo_angle += std::arg(echo(wave) * std::conj(before));
      const NozzleEnd<Field> end {
        entrance_mach_ * wave.velocity_over_pressure,
        wave.echo_angle / two};
      require(
        std::isfinite(std::abs(end.admittance)) &&
          std::isfinite(end.reflection_phase),
        "the admittance of this nozzle cannot be computed");
      return end;
    }

    /// The mode with `half_waves` along a cylinder of this length in m between
    /// a rigid face and this nozzle. Throws std::invalid_argument without a
    /// half-wave, and if so little of the wave returns that there is no mode.
    LongitudinalEnd<Field> longitudinal_end(
      const Field cylinder_length,
      const Field speed_of_sound,
      const std::size_t half_waves) const
    {
      require_positive(cylinder_length, "the length of the cylinder");
      require_positive(speed_of_sound, "the speed of sound");
      require(
        half_waves >= 1,
        "a longitudinal mode has at least one half-wave");
      const Field turn {
        static_cast<Field>(half_waves) * std::numbers::pi_v<Field>};
      const Field highest {turn * speed_of_sound / cylinder_length};
      // The end condition exists on the whole bracket if it does at its top.
      end_condition(highest, speed_of_sound);
      const Field frequency {ThrustChamber::bisect(
        static_cast<Field>(0),
        highest,
        [&](const Field omega)
        {
          return omega * cylinder_length / speed_of_sound +
            end_condition(omega, speed_of_sound).reflection_phase < turn;
        })};
      const Field attenuation {
        end_condition(frequency, speed_of_sound).attenuation()};
      require(
        attenuation <= static_cast<Field>(maximum_attenuation),
        "the nozzle returns too little of the wave for a longitudinal mode");
      return LongitudinalEnd<Field> {
        frequency,
        turn * speed_of_sound / frequency,
        attenuation};
    }

  private:

    using Complex = std::complex<Field>;

    /// What is carried from the throat to the entrance.
    struct Wave
    {
      Field mach_deficit; ///< 1 - Mach number
      Complex velocity_over_pressure; ///< zeta = (u'/u) / P
      Field echo_angle; ///< arg((1 + Y) / (1 - Y)), followed continuously
    };

    struct Slope
    {
      Field mach_deficit;
      Complex velocity_over_pressure;
    };

    /// 1 + (gamma - 1) M^2 / 2
    Field temperature_factor(const Field mach) const
    {
      return static_cast<Field>(1) + (gamma_ - static_cast<Field>(1)) /
        static_cast<Field>(2) * mach * mach;
    }

    /// Height of the arc over the throat radius.
    Field rise(const Field distance) const
    {
      return distance * distance / (curvature_radius_ + std::sqrt(
        curvature_radius_ * curvature_radius_ - distance * distance));
    }

    /// Has the argument of (1 + Y) / (1 - Y) for the local Y = M zeta.
    Complex echo(const Wave& wave) const
    {
      const Complex admittance {
        (static_cast<Field>(1) - wave.mach_deficit) *
          wave.velocity_over_pressure};
      return Complex{
        static_cast<Field>(1) - std::norm(admittance),
        static_cast<Field>(2) * admittance.imag()};
    }

    /// d/d eta for eta = ln(z / arc length), z upstream of the throat.
    Slope slope(
      const Field eta,
      const Field deficit,
      const Complex& zeta,
      const Complex& i_wavenumber,
      const bool on_arc) const
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field z {arc_length_ * std::exp(eta)};
      const Field wall_slope {on_arc ?
        z / std::sqrt(curvature_radius_ * curvature_radius_ - z * z) :
        std::tan(half_angle_)};
      const Field radius {on_arc ?
        throat_radius_ + rise(z) :
        arc_end_radius_ + (z - arc_length_) * std::tan(half_angle_)};
      const Field mach {one - deficit};
      const Field factor {temperature_factor(mach)};
      // 1 - M^2 without cancellation at the throat
      const Field subsonic {deficit * (two - deficit)};
      const Field deficit_gradient {
        mach * factor / subsonic * two * wall_slope / radius};
      const Field sound {std::sqrt(entrance_temperature_factor_ / factor)};
      const Field velocity {mach * sound};
      const Field velocity_gradient {sound / factor * deficit_gradient};
      const Complex pressure_gradient {-velocity *
        (i_wavenumber * (zeta - one) +
          (two * zeta - gamma_ + one) * velocity_gradient) /
        (sound * sound * subsonic)};
      return Slope{
        z * deficit_gradient,
        z * (i_wavenumber / velocity + (one + zeta) * pressure_gradient)};
    }

    void integrate(
      Wave& wave,
      const Complex& i_wavenumber,
      const Field from,
      const Field to,
      const Field least_steps,
      const bool on_arc) const
    {
      const Field half {static_cast<Field>(0.5)};
      const Field two {static_cast<Field>(2)};
      const Field six {static_cast<Field>(6)};
      const std::size_t steps {
        static_cast<std::size_t>(std::ceil(least_steps))};
      if (steps == 0)
      {
        // The arc reaches to the entrance and there is no cone.
        return;
      }
      const Field h {(to - from) / static_cast<Field>(steps)};
      const auto stage = [&](const Field eta, const Field factor,
        const Slope& previous)
      {
        return slope(
          eta,
          wave.mach_deficit + factor * previous.mach_deficit,
          wave.velocity_over_pressure +
            factor * previous.velocity_over_pressure,
          i_wavenumber,
          on_arc);
      };
      const Slope none {static_cast<Field>(0), Complex{}};
      for (std::size_t step {0}; step < steps; ++step)
      {
        const Field eta {from + static_cast<Field>(step) * h};
        // The last stage must not step over the end of the arc by rounding.
        const Field end {step + 1 == steps ? to : eta + h};
        const Slope k1 {stage(eta, static_cast<Field>(0), none)};
        const Slope k2 {stage(eta + half * h, half * h, k1)};
        const Slope k3 {stage(eta + half * h, half * h, k2)};
        const Slope k4 {stage(end, h, k3)};
        const Complex before {echo(wave)};
        wave.mach_deficit += h / six * (k1.mach_deficit +
          two * k2.mach_deficit + two * k3.mach_deficit + k4.mach_deficit);
        wave.velocity_over_pressure += h / six * (k1.velocity_over_pressure +
          two * k2.velocity_over_pressure + two * k3.velocity_over_pressure +
          k4.velocity_over_pressure);
        wave.echo_angle += std::arg(echo(wave) * std::conj(before));
      }
    }

    Field gamma_;
    Field entrance_radius_;
    Field throat_radius_;
    Field half_angle_;
    Field curvature_radius_;
    Field arc_length_;
    Field arc_end_radius_;
    Field length_;
    Field entrance_mach_;
    Field entrance_temperature_factor_;
    Field throat_mach_gradient_;
    Field throat_velocity_gradient_;
};

} // namespace CombustionStability
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_NOZZLE_ADMITTANCE_H
