//------------------------------------------------------------------------------
/// \file AcousticModes.h
/// \brief Standing sound waves in a closed cylinder.
///
/// Derivation: documents/derivations/CombustionStability.md, section 2, from
/// the wave equation with rigid walls. Frequency as speed over wavelength:
/// Sutton 9e Eq. 9-1 (p. 354); names of the modes: Sutton Table 9-3 (p. 355).
/// Rust twin:
/// cosmos_propulsion::liquid_engine::combustion_stability::acoustic_modes.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_ACOUSTIC_MODES_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_ACOUSTIC_MODES_H

#include "Propulsion/LiquidRocketEngine/CombustionStability/Bessel.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/ChamberGeometry.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace CombustionStability
{

using ThrustChamber::ChamberGeometry;

/// (q, m, n), in the order (L, T, R) of Sutton's Table 9-3.
struct AcousticMode
{
  std::size_t longitudinal; ///< half-waves along the axis
  std::size_t tangential; ///< nodal diameters
  std::size_t radial; ///< nodal circles

  static const AcousticMode FIRST_LONGITUDINAL;
  static const AcousticMode FIRST_TANGENTIAL;
  static const AcousticMode SECOND_TANGENTIAL;
  static const AcousticMode FIRST_RADIAL;

  bool operator==(const AcousticMode&) const = default;

  /// Whether the pressure varies over the cross-section.
  constexpr bool is_transverse() const
  {
    return tangential > 0 || radial > 0;
  }
};

inline constexpr AcousticMode AcousticMode::FIRST_LONGITUDINAL {1, 0, 0};
inline constexpr AcousticMode AcousticMode::FIRST_TANGENTIAL {0, 1, 0};
inline constexpr AcousticMode AcousticMode::SECOND_TANGENTIAL {0, 2, 0};
inline constexpr AcousticMode AcousticMode::FIRST_RADIAL {0, 0, 1};

template <std::floating_point Field>
class CavityMode;

/// A cylinder with rigid walls, filled with gas at rest.
template <std::floating_point Field = double>
class CylindricalCavity
{
  public:

    /// m, m and m/s. Throws std::invalid_argument unless they are positive.
    CylindricalCavity(
      const Field radius,
      const Field length,
      const Field speed_of_sound
      ):
      radius_{require_positive(radius, "the radius of the cavity")},
      length_{require_positive(length, "the length of the cavity")},
      speed_of_sound_{require_positive(speed_of_sound, "the speed of sound")}
    {}

    /// The cylinder of the radius and the volume of a chamber, cone included.
    static CylindricalCavity of_equal_volume(
      const ChamberGeometry<Field>& geometry,
      const Field speed_of_sound)
    {
      return CylindricalCavity{
        geometry.chamber_radius(),
        geometry.volume() / geometry.chamber_area(),
        speed_of_sound};
    }

    Field radius() const
    {
      return radius_;
    }

    Field length() const
    {
      return length_;
    }

    Field speed_of_sound() const
    {
      return speed_of_sound_;
    }

    /// pi R^2 in m^2.
    Field cross_section() const
    {
      return std::numbers::pi_v<Field> * radius_ * radius_;
    }

    /// m^3
    Field volume() const
    {
      return cross_section() * length_;
    }

    /// Throws std::invalid_argument if a number of the mode exceeds
    /// `maximum_order`.
    CavityMode<Field> mode(const AcousticMode& mode) const;

    /// All modes with 0 < f <= `highest_frequency` in Hz, lowest first. Throws
    /// std::invalid_argument if a mode with a number above `maximum_order` is
    /// among them, and for a frequency that is not a number.
    std::vector<CavityMode<Field>> modes_up_to(
      const Field highest_frequency) const;

  private:

    Field radius_;
    Field length_;
    Field speed_of_sound_;
};

/// P = J_m(alpha r / R) cos(m phi) cos(q pi x / L).
template <std::floating_point Field = double>
class CavityMode
{
  public:

    const CylindricalCavity<Field>& cavity() const
    {
      return cavity_;
    }

    const AcousticMode& mode() const
    {
      return mode_;
    }

    /// alpha, with J_m'(alpha) = 0.
    Field transverse_root() const
    {
      return transverse_root_;
    }

    /// k_x = q pi / L in 1/m.
    Field axial_wavenumber() const
    {
      return static_cast<Field>(mode_.longitudinal) *
        std::numbers::pi_v<Field> / cavity_.length();
    }

    /// k_r = alpha / R in 1/m.
    Field transverse_wavenumber() const
    {
      return transverse_root_ / cavity_.radius();
    }

    /// rad/s
    Field angular_frequency() const
    {
      return cavity_.speed_of_sound() *
        std::hypot(axial_wavenumber(), transverse_wavenumber());
    }

    /// Hz
    Field frequency() const
    {
      return angular_frequency() /
        (static_cast<Field>(2) * std::numbers::pi_v<Field>);
    }

    /// sigma = k_x^2 / (k_x^2 + k_r^2): 1 for a longitudinal mode, 0 for a
    /// transverse one. Zero for the uniform mode (0, 0, 0).
    Field axial_fraction() const
    {
      const Field axial {axial_wavenumber() * axial_wavenumber()};
      const Field transverse {
        transverse_wavenumber() * transverse_wavenumber()};
      return mode_.longitudinal == 0 ?
        static_cast<Field>(0) : axial / (axial + transverse);
    }

    /// Mean of cos^2(k_x x) over the length.
    Field axial_mean_square() const
    {
      return mode_.longitudinal == 0 ?
        static_cast<Field>(1) : static_cast<Field>(0.5);
    }

    /// Mean of J_m^2(alpha r / R) over the cross-section.
    Field radial_mean_square() const
    {
      const Field edge {bessel_j(mode_.tangential, transverse_root_)};
      return edge * edge / wall_weight();
    }

    /// Mean square of the pressure at the side wall over that of the
    /// cross-section, 1 / (1 - m^2 / alpha^2).
    Field wall_weight() const
    {
      const Field one {static_cast<Field>(1)};
      if (mode_.tangential == 0)
      {
        return one;
      }
      const Field ratio {
        static_cast<Field>(mode_.tangential) / transverse_root_};
      return one / (one - ratio * ratio);
    }

    /// P at the radius in m, the azimuth in rad and the distance from the face
    /// in m.
    Field pressure_shape(
      const Field radius,
      const Field azimuth,
      const Field distance_from_face) const
    {
      return bessel_j(mode_.tangential, transverse_wavenumber() * radius) *
        std::cos(static_cast<Field>(mode_.tangential) * azimuth) *
        std::cos(axial_wavenumber() * distance_from_face);
    }

  private:

    /// Made by its cavity, with the root of J_m' that belongs to the mode.
    friend class CylindricalCavity<Field>;

    CavityMode(
      const CylindricalCavity<Field>& cavity,
      const AcousticMode& mode,
      const Field transverse_root
      ):
      cavity_{cavity},
      mode_{mode},
      transverse_root_{transverse_root}
    {}

    CylindricalCavity<Field> cavity_;
    AcousticMode mode_;
    Field transverse_root_;
};

template <std::floating_point Field>
CavityMode<Field> CylindricalCavity<Field>::mode(const AcousticMode& mode) const
{
  require(
    mode.longitudinal <= maximum_order,
    "a mode has at most 100 half-waves along the axis");
  return CavityMode<Field>{
    *this,
    mode,
    stationary_point<Field>(mode.tangential, mode.radial)};
}

template <std::floating_point Field>
std::vector<CavityMode<Field>> CylindricalCavity<Field>::modes_up_to(
  const Field highest_frequency) const
{
  require(
    !std::isnan(highest_frequency),
    "the highest frequency must be a number");
  std::vector<CavityMode<Field>> modes {};
  // The roots grow with m and with n, so the first mode above the limit ends
  // the search in its direction.
  bool order_has_modes {true};
  for (std::size_t m {0}; order_has_modes; ++m)
  {
    order_has_modes = false;
    for (std::size_t n {0}; ; ++n)
    {
      const CavityMode<Field> transverse {mode(AcousticMode{0, m, n})};
      if (transverse.frequency() > highest_frequency)
      {
        break;
      }
      order_has_modes = true;
      for (std::size_t q {0}; ; ++q)
      {
        const CavityMode<Field> candidate {
          *this,
          AcousticMode{q, m, n},
          transverse.transverse_root()};
        if (candidate.frequency() > highest_frequency)
        {
          break;
        }
        require(
          q <= maximum_order,
          "that frequency needs a mode with more than 100 half-waves");
        if (q + m + n > 0)
        {
          modes.push_back(candidate);
        }
      }
    }
  }
  std::stable_sort(
    modes.begin(),
    modes.end(),
    [](const CavityMode<Field>& left, const CavityMode<Field>& right)
    {
      return left.frequency() < right.frequency();
    });
  return modes;
}

} // namespace CombustionStability
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_ACOUSTIC_MODES_H
