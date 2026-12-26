//------------------------------------------------------------------------------
/// \file Absorber.h
/// \brief Cavities in the wall of a chamber: impedance, tuning, bandwidth, and
///   what a ring of them does to one acoustic mode.
///
/// Derivation: documents/derivations/CombustionStability.md, section 6.
/// Resonance of a Helmholtz cavity: Sutton 9e Eq. 9-2 (pp. 359-360). Impedances
/// for comparison: NASA SP-8113, appendix A. End correction: NASA SP-194,
/// section 8.3.2, an empirical formula.
/// Rust twin: cosmos_propulsion::liquid_engine::combustion_stability::absorber.
///
/// Impedance z = p' / u' in Pa s/m, u' into the opening, for e^(i omega t).
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_ABSORBER_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_ABSORBER_H

#include "Propulsion/LiquidRocketEngine/CombustionStability/AcousticModes.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"

#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <optional>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace CombustionStability
{

using ThrustChamber::require;
using ThrustChamber::require_positive;

/// Length in m of the gas that moves in a round opening, both ends included.
/// Throws std::invalid_argument unless the length is not negative, the diameter
/// is positive and the open share of the wall lies in [0, 1).
template <std::floating_point Field>
Field effective_opening_length(
  const Field length,
  const Field diameter,
  const Field open_area_ratio)
{
  require(
    length >= static_cast<Field>(0) && std::isfinite(length),
    "the length of an opening must be finite and not negative");
  require_positive(diameter, "the diameter of an opening");
  require(
    open_area_ratio >= static_cast<Field>(0) &&
      open_area_ratio < static_cast<Field>(1),
    "the open share of the wall must lie in [0, 1)");
  return length + static_cast<Field>(0.85) * diameter *
    (static_cast<Field>(1) -
      static_cast<Field>(0.7) * std::sqrt(open_area_ratio));
}

/// Resistance in Pa s/m of an opening that the gas leaves as a jet, at the
/// velocity amplitude in m/s: the first harmonic of K rho |u| u / 2.
template <std::floating_point Field>
Field jet_resistance(
  const Field loss_coefficient,
  const Field density,
  const Field velocity_amplitude)
{
  require_positive(loss_coefficient, "the loss coefficient of an opening");
  require_positive(density, "the density in an opening");
  require(
    velocity_amplitude >= static_cast<Field>(0) &&
      std::isfinite(velocity_amplitude),
    "the velocity amplitude must be finite and not negative");
  return static_cast<Field>(4) * loss_coefficient * density *
    velocity_amplitude /
    (static_cast<Field>(3) * std::numbers::pi_v<Field>);
}

/// The same at resonance, where the resistance alone balances the pressure
/// amplitude in Pa.
template <std::floating_point Field>
Field resonant_jet_resistance(
  const Field loss_coefficient,
  const Field density,
  const Field pressure_amplitude)
{
  require_positive(loss_coefficient, "the loss coefficient of an opening");
  require_positive(density, "the density in an opening");
  require(
    pressure_amplitude >= static_cast<Field>(0) &&
      std::isfinite(pressure_amplitude),
    "the pressure amplitude must be finite and not negative");
  return std::sqrt(static_cast<Field>(4) * loss_coefficient * density *
    pressure_amplitude /
    (static_cast<Field>(3) * std::numbers::pi_v<Field>));
}

/// The gas in the cavities, usually colder than that of the chamber.
template <std::floating_point Field = double>
struct AbsorberGas
{
  Field density; ///< kg/m^3
  Field speed_of_sound; ///< m/s
};

/// Finite and not negative, in Pa s/m.
template <std::floating_point Field>
Field require_resistance(const Field resistance)
{
  require(
    resistance >= static_cast<Field>(0) && std::isfinite(resistance),
    "the resistance of an opening must be finite and not negative");
  return resistance;
}

/// An opening before a volume much smaller than the wave: mass and spring.
template <std::floating_point Field = double>
class HelmholtzResonator
{
  public:

    /// m^2, m, m^3 and Pa s/m. Throws std::invalid_argument unless all of them
    /// are positive; the resistance may be zero.
    HelmholtzResonator(
      const Field opening_area,
      const Field effective_length,
      const Field volume,
      const AbsorberGas<Field>& gas,
      const Field resistance
      ):
      opening_area_{require_positive(opening_area, "the area of an opening")},
      effective_length_{require_positive(
        effective_length, "the effective length of an opening")},
      volume_{require_positive(volume, "the volume of a cavity")},
      gas_{gas},
      resistance_{require_resistance(resistance)}
    {
      require_positive(gas.density, "the density in the absorber");
      require_positive(
        gas.speed_of_sound, "the speed of sound in the absorber");
    }

    /// With the volume that resonates at the frequency in rad/s.
    static HelmholtzResonator tuned(
      const Field opening_area,
      const Field effective_length,
      const Field angular_frequency,
      const AbsorberGas<Field>& gas,
      const Field resistance)
    {
      require_positive(angular_frequency, "the frequency of a resonator");
      const Field wavenumber {angular_frequency / gas.speed_of_sound};
      return HelmholtzResonator{
        opening_area,
        effective_length,
        opening_area / (effective_length * wavenumber * wavenumber),
        gas,
        resistance};
    }

    Field opening_area() const
    {
      return opening_area_;
    }

    Field effective_length() const
    {
      return effective_length_;
    }

    Field volume() const
    {
      return volume_;
    }

    const AbsorberGas<Field>& gas() const
    {
      return gas_;
    }

    Field resistance() const
    {
      return resistance_;
    }

    /// rad/s
    Field angular_frequency() const
    {
      return gas_.speed_of_sound *
        std::sqrt(opening_area_ / (volume_ * effective_length_));
    }

    /// rad/s between the frequencies where the reactance equals the resistance.
    Field bandwidth() const
    {
      return resistance_ / (gas_.density * effective_length_);
    }

    /// Pa s/m at a frequency in rad/s.
    std::complex<Field> impedance(const Field angular_frequency) const
    {
      const Field stiffness {gas_.density * gas_.speed_of_sound *
        gas_.speed_of_sound * opening_area_ / volume_};
      return std::complex<Field> {
        resistance_,
        angular_frequency * gas_.density * effective_length_ -
          stiffness / angular_frequency};
    }

  private:

    Field opening_area_;
    Field effective_length_;
    Field volume_;
    AbsorberGas<Field> gas_;
    Field resistance_;
};

/// A slot closed at the bottom, a quarter of a wave deep.
template <std::floating_point Field = double>
class QuarterWaveResonator
{
  public:

    /// m^2, m and Pa s/m. Throws std::invalid_argument unless all of them are
    /// positive; the resistance may be zero.
    QuarterWaveResonator(
      const Field opening_area,
      const Field depth,
      const AbsorberGas<Field>& gas,
      const Field resistance
      ):
      opening_area_{require_positive(opening_area, "the area of a slot")},
      depth_{require_positive(depth, "the depth of a slot")},
      gas_{gas},
      resistance_{require_resistance(resistance)}
    {
      require_positive(gas.density, "the density in the absorber");
      require_positive(
        gas.speed_of_sound, "the speed of sound in the absorber");
    }

    /// With the depth that resonates at the frequency in rad/s.
    static QuarterWaveResonator tuned(
      const Field opening_area,
      const Field angular_frequency,
      const AbsorberGas<Field>& gas,
      const Field resistance)
    {
      require_positive(angular_frequency, "the frequency of a resonator");
      return QuarterWaveResonator{
        opening_area,
        std::numbers::pi_v<Field> * gas.speed_of_sound /
          (static_cast<Field>(2) * angular_frequency),
        gas,
        resistance};
    }

    Field opening_area() const
    {
      return opening_area_;
    }

    Field depth() const
    {
      return depth_;
    }

    const AbsorberGas<Field>& gas() const
    {
      return gas_;
    }

    Field resistance() const
    {
      return resistance_;
    }

    /// rad/s
    Field angular_frequency() const
    {
      return std::numbers::pi_v<Field> * gas_.speed_of_sound /
        (static_cast<Field>(2) * depth_);
    }

    /// rad/s between the frequencies where the reactance equals the resistance.
    Field bandwidth() const
    {
      return static_cast<Field>(2) * gas_.speed_of_sound / depth_ *
        std::atan(resistance_ / (gas_.density * gas_.speed_of_sound));
    }

    /// Pa s/m at a frequency in rad/s.
    std::complex<Field> impedance(const Field angular_frequency) const
    {
      return std::complex<Field> {
        resistance_,
        -gas_.density * gas_.speed_of_sound /
          std::tan(angular_frequency * depth_ / gas_.speed_of_sound)};
    }

    /// The Helmholtz resonator with the same opening, resonance and slope of
    /// the reactance there: l_e = d / 2, V = 8 A d / pi^2.
    HelmholtzResonator<Field> equivalent_helmholtz() const
    {
      const Field pi {std::numbers::pi_v<Field>};
      return HelmholtzResonator<Field> {
        opening_area_,
        depth_ / static_cast<Field>(2),
        static_cast<Field>(8) * opening_area_ * depth_ / (pi * pi),
        gas_,
        resistance_};
    }

  private:

    Field opening_area_;
    Field depth_;
    AbsorberGas<Field> gas_;
    Field resistance_;
};

/// A ring of equal resonators as a second oscillator on the mode: the term
/// kappa^2 s^2 / (s^2 + delta s + omega_r^2) of the modal equation.
template <std::floating_point Field = double>
class ModalAbsorber
{
  public:

    /// `count` resonators spread evenly around the side wall next to the
    /// injector face, for a chamber gas of this density in kg/m^3. Throws
    /// std::invalid_argument without a resonator, if the openings are larger
    /// than the cross-section of the chamber, for the uniform mode, unless the
    /// density is positive, and if `count` divides twice the number of nodal
    /// diameters: such a mode can turn until its nodes lie on every opening,
    /// and then no absorber acts on it.
    static ModalAbsorber around_the_face(
      const HelmholtzResonator<Field>& resonator,
      const std::size_t count,
      const CavityMode<Field>& mode,
      const Field chamber_density)
    {
      require_positive(chamber_density, "the density of the chamber gas");
      require(count >= 1, "an absorber has at least one resonator");
      require(
        mode.angular_frequency() > static_cast<Field>(0),
        "the uniform mode is not a sound wave");
      require(
        mode.mode().tangential == 0 ||
          (2 * mode.mode().tangential) % count != 0,
        "a tangential mode can turn its nodes onto so few resonators");
      const CylindricalCavity<Field>& cavity {mode.cavity()};
      const Field opening {
        static_cast<Field>(count) * resonator.opening_area()};
      require(
        opening <= cavity.cross_section(),
        "the openings are larger than the cross-section of the chamber");
      const Field coupling_squared {
        mode.wall_weight() / mode.axial_mean_square() *
        opening / cavity.volume() *
        chamber_density * cavity.speed_of_sound() * cavity.speed_of_sound() /
        (resonator.gas().density * resonator.effective_length())};
      return ModalAbsorber{
        resonator.angular_frequency(),
        resonator.bandwidth(),
        std::sqrt(coupling_squared)};
    }

    /// omega_r in rad/s.
    Field angular_frequency() const
    {
      return angular_frequency_;
    }

    /// delta in rad/s.
    Field bandwidth() const
    {
      return bandwidth_;
    }

    /// kappa in rad/s.
    Field coupling() const
    {
      return coupling_;
    }

    /// Change of s of a mode at this frequency in rad/s, to first order: a
    /// growth rate in 1/s and a shift of the frequency in rad/s.
    std::complex<Field> first_order_change(const Field angular_frequency) const
    {
      const std::complex<Field> numerator {
        static_cast<Field>(0),
        -coupling_ * coupling_ * angular_frequency / static_cast<Field>(2)};
      const std::complex<Field> denominator {
        angular_frequency_ * angular_frequency_ -
          angular_frequency * angular_frequency,
        bandwidth_ * angular_frequency};
      return numerator / denominator;
    }

    /// The bandwidth in rad/s that makes a mode decay fastest which by itself
    /// decays at the given rate in 1/s, negative if it grows. Empty if the mode
    /// grows too fast for this coupling.
    std::optional<Field> best_bandwidth(const Field decay_rate) const
    {
      if (!(decay_rate > -greatest_added_damping()))
      {
        return std::nullopt;
      }
      return static_cast<Field>(2) * (coupling_ + decay_rate);
    }

    /// kappa / 2 in 1/s.
    Field greatest_added_damping() const
    {
      return coupling_ / static_cast<Field>(2);
    }

  private:

    ModalAbsorber(
      const Field angular_frequency,
      const Field bandwidth,
      const Field coupling
      ):
      angular_frequency_{angular_frequency},
      bandwidth_{bandwidth},
      coupling_{coupling}
    {}

    Field angular_frequency_;
    Field bandwidth_;
    Field coupling_;
};

} // namespace CombustionStability
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_ABSORBER_H
