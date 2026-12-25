//------------------------------------------------------------------------------
/// \file Contour.h
/// \brief The wall of a bell nozzle: two throat arcs and a canted parabola,
///   with its length, wetted surface and volume.
///
/// Derivation: documents/derivations/NozzlePerformance.md, section 5; an
/// equation number in parentheses is one of that note. Construction: Humble
/// p. 224, Sutton 9e p. 77, both after Rao; NASA SP-8120 p. 15.
/// Rust twin: cosmos_propulsion::liquid_engine::nozzle::contour.
///
/// Origin at the throat centre, x downstream, y the radius. Lengths in m,
/// angles in rad. For design, on the host only.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_NOZZLE_CONTOUR_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_NOZZLE_CONTOUR_H

#include "Propulsion/LiquidRocketEngine/Nozzle/Divergence.h"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <optional>
#include <stdexcept>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Nozzle
{

/// Radius of the wall upstream of the throat over the throat radius, after Rao
/// (Humble p. 224).
inline constexpr double rao_upstream_arc_ratio {1.5};

/// Radius of the wall downstream of the throat over the throat radius, after
/// Rao (Humble p. 224).
inline constexpr double rao_downstream_arc_ratio {0.382};

/// Half-angle of the cone whose length is the unit of the percent bell (Sutton
/// p. 75, Humble p. 224, SP-8120 p. 12).
inline constexpr double reference_cone_half_angle_degrees {15.0};

/// Panels of the five-point Gauss-Legendre rule on the parabola (section 5.4).
inline constexpr int quadrature_panels {32};

/// Length in m of the 15-degree cone from throat radius to exit radius, without
/// a throat arc.
template <std::floating_point Field>
Field reference_cone_length(
  const Field throat_radius,
  const Field expansion_ratio)
{
  const Field half_angle {
    static_cast<Field>(reference_cone_half_angle_degrees) *
      std::numbers::pi_v<Field> / static_cast<Field>(180)};
  return (std::sqrt(expansion_ratio) - static_cast<Field>(1)) * throat_radius /
    std::tan(half_angle);
}

/// Radius in m and slope dy/dx of the wall at one station.
template <std::floating_point Field = double>
struct WallPoint
{
  Field radius;
  Field slope;
};

/// A circular arc of wall that starts at the throat, parallel to the axis, and
/// turns away from it by `angle`.
template <std::floating_point Field = double>
class ThroatArc
{
  public:

    /// Throws std::invalid_argument unless both radii are positive and finite
    /// and the angle lies in [0, pi/2].
    ThroatArc(
      const Field throat_radius,
      const Field radius,
      const Field angle
      ):
      throat_radius_{throat_radius},
      radius_{radius},
      angle_{angle}
    {
      const Field zero {static_cast<Field>(0)};
      if (!(throat_radius > zero) || !std::isfinite(throat_radius))
      {
        throw std::invalid_argument(
          "the throat radius must be positive and finite");
      }
      if (!(radius > zero) || !std::isfinite(radius))
      {
        throw std::invalid_argument(
          "the radius of a throat arc must be positive and finite");
      }
      if (!(angle >= zero) ||
        !(angle <= std::numbers::pi_v<Field> / static_cast<Field>(2)))
      {
        throw std::invalid_argument(
          "a throat arc turns by an angle in [0, pi/2]");
      }
    }

    Field radius() const
    {
      return radius_;
    }

    Field angle() const
    {
      return angle_;
    }

    Field axial_extent() const
    {
      return radius_ * std::sin(angle_);
    }

    /// Radius of the wall where the arc ends.
    Field end_radius() const
    {
      return throat_radius_ +
        radius_ * (static_cast<Field>(1) - std::cos(angle_));
    }

    Field length() const
    {
      return radius_ * angle_;
    }

    /// Surface of revolution in m^2.
    Field surface_area() const
    {
      const Field centre {throat_radius_ + radius_};
      return static_cast<Field>(2) * std::numbers::pi_v<Field> * radius_ *
        (centre * angle_ - radius_ * std::sin(angle_));
    }

    /// Enclosed volume in m^3.
    Field volume() const
    {
      const Field centre {throat_radius_ + radius_};
      const Field sine {std::sin(angle_)};
      const Field cosine {std::cos(angle_)};
      return std::numbers::pi_v<Field> * radius_ *
        (centre * centre * sine -
          centre * radius_ * (angle_ + sine * cosine) +
          radius_ * radius_ *
            (sine - sine * sine * sine / static_cast<Field>(3)));
    }

  private:

    Field throat_radius_;
    Field radius_;
    Field angle_;
};

/// What defines a bell. The two wall angles come from charts (section 5.5) and
/// have no default.
template <std::floating_point Field = double>
struct BellContourParameters
{
  Field throat_radius; ///< m
  Field expansion_ratio; ///< exit area over throat area
  Field length_fraction; ///< of the 15-degree cone, throat to exit
  Field inflection_angle; ///< rad, wall angle where the parabola starts
  Field exit_angle; ///< rad, wall angle at the lip
  Field convergence_angle; ///< rad, of the cone upstream of the throat arc
  Field upstream_arc_ratio; ///< arc radius over throat radius
  Field downstream_arc_ratio; ///< arc radius over throat radius
};

template <std::floating_point Field = double>
class BellContour
{
  public:

    using Point = std::array<Field, 2>;

    /// Throws std::invalid_argument when a parameter is out of its domain or
    /// no parabola joins the arc to the lip at these angles, Eq. (5.4).
    explicit BellContour(const BellContourParameters<Field>& parameters):
      throat_radius_{parameters.throat_radius},
      exit_radius_{checked(parameters).throat_radius *
        std::sqrt(parameters.expansion_ratio)},
      length_{parameters.length_fraction * reference_cone_length(
        parameters.throat_radius,
        parameters.expansion_ratio)},
      exit_angle_{parameters.exit_angle},
      upstream_arc_{
        parameters.throat_radius,
        parameters.upstream_arc_ratio * parameters.throat_radius,
        parameters.convergence_angle},
      downstream_arc_{
        parameters.throat_radius,
        parameters.downstream_arc_ratio * parameters.throat_radius,
        parameters.inflection_angle},
      inflection_point_{
        downstream_arc_.axial_extent(),
        downstream_arc_.end_radius()},
      control_point_{},
      linear_{},
      quadratic_{}
    {
      const Field run {length_ - inflection_point_[0]};
      const Field rise {exit_radius_ - inflection_point_[1]};
      const Field inflection_slope {std::tan(parameters.inflection_angle)};
      const Field exit_slope {std::tan(parameters.exit_angle)};
      if (!(run > static_cast<Field>(0)) ||
        !(exit_slope * run < rise) ||
        !(rise < inflection_slope * run))
      {
        throw std::invalid_argument(
          "the mean slope of the parabola must lie between its end slopes");
      }
      // Eq. (5.2), from N, which cancels less.
      const Field advance {
        (rise - exit_slope * run) / (inflection_slope - exit_slope)};
      control_point_[0] = inflection_point_[0] + advance;
      control_point_[1] = inflection_point_[1] + inflection_slope * advance;
      const Point exit {exit_point()};
      for (std::size_t i {0}; i < 2; ++i)
      {
        linear_[i] = control_point_[i] - inflection_point_[i];
        quadratic_[i] = inflection_point_[i] -
          static_cast<Field>(2) * control_point_[i] + exit[i];
      }
    }

    Field throat_radius() const
    {
      return throat_radius_;
    }

    Field exit_radius() const
    {
      return exit_radius_;
    }

    /// m, throat to exit plane.
    Field length() const
    {
      return length_;
    }

    const ThroatArc<Field>& upstream_arc() const
    {
      return upstream_arc_;
    }

    const ThroatArc<Field>& downstream_arc() const
    {
      return downstream_arc_;
    }

    /// N, where the arc ends and the parabola starts.
    Point inflection_point() const
    {
      return inflection_point_;
    }

    /// Q, where the tangents at both ends of the parabola meet, Eq. (5.2).
    Point control_point() const
    {
      return control_point_;
    }

    /// E, the lip.
    Point exit_point() const
    {
      return Point {length_, exit_radius_};
    }

    /// The wall at x = axial_position in m, or nothing where there is no wall.
    std::optional<WallPoint<Field>> wall_point(const Field axial_position) const
    {
      const Field zero {static_cast<Field>(0)};
      if (!(axial_position >= -upstream_arc_.axial_extent()) ||
        !(axial_position <= length_))
      {
        return std::nullopt;
      }
      if (axial_position <= inflection_point_[0])
      {
        const Field radius {axial_position <= zero ?
          upstream_arc_.radius() :
          downstream_arc_.radius()};
        // Of the centre of the arc from the station, along the radius.
        const Field height {
          std::sqrt(radius * radius - axial_position * axial_position)};
        return WallPoint<Field> {
          throat_radius_ + radius - height,
          axial_position / height};
      }
      const Field distance {axial_position - inflection_point_[0]};
      // Eq. (5.5), the root that is zero at N.
      const Field t {distance /
        (linear_[0] + std::sqrt(
          linear_[0] * linear_[0] + quadratic_[0] * distance))};
      return WallPoint<Field> {
        radius_at(t),
        (linear_[1] + quadratic_[1] * t) / (linear_[0] + quadratic_[0] * t)};
    }

    /// Arc length of the divergent wall in m, throat to lip.
    Field wall_length() const
    {
      return downstream_arc_.length() + integrate_over_parabola(
        [this](const Field t)
        {
          return speed_at(t);
        });
    }

    /// Wetted surface of the divergent part in m^2.
    Field surface_area() const
    {
      return downstream_arc_.surface_area() +
        static_cast<Field>(2) * std::numbers::pi_v<Field> *
          integrate_over_parabola(
            [this](const Field t)
            {
              return radius_at(t) * speed_at(t);
            });
    }

    /// Enclosed volume of the divergent part in m^3, Eq. (5.6).
    Field volume() const
    {
      const Field two {static_cast<Field>(2)};
      const Field three {static_cast<Field>(3)};
      const Field four {static_cast<Field>(4)};
      const Field five {static_cast<Field>(5)};
      const Field six {static_cast<Field>(6)};
      const Field y {inflection_point_[1]};
      const Field a {linear_[1]};
      const Field b {quadratic_[1]};
      const Field square {four * a * a + two * y * b};
      const Field with_linear {
        y * y + two * y * a + square / three + a * b + b * b / five};
      const Field with_quadratic {
        y * y / two + four * y * a / three + square / four +
          four * a * b / five + b * b / six};
      return downstream_arc_.volume() + two * std::numbers::pi_v<Field> *
        (linear_[0] * with_linear + quadratic_[0] * with_quadratic);
    }

    /// alpha of Eq. (3.5) in rad: the cone from the throat edge to the lip.
    Field inscribed_cone_half_angle() const
    {
      return std::atan((exit_radius_ - throat_radius_) / length_);
    }

    /// lambda of Eq. (3.5).
    Field divergence_factor() const
    {
      return contoured_divergence_factor(
        inscribed_cone_half_angle(),
        exit_angle_);
    }

  private:

    /// Checks what the arcs do not. Written so that a NaN fails.
    static const BellContourParameters<Field>& checked(
      const BellContourParameters<Field>& parameters)
    {
      const Field zero {static_cast<Field>(0)};
      if (!(parameters.expansion_ratio > static_cast<Field>(1)) ||
        !std::isfinite(parameters.expansion_ratio))
      {
        throw std::invalid_argument(
          "the expansion ratio of a bell must be finite and above one");
      }
      if (!(parameters.length_fraction > zero) ||
        !std::isfinite(parameters.length_fraction))
      {
        throw std::invalid_argument(
          "the length fraction must be positive and finite");
      }
      if (!(parameters.exit_angle >= zero) ||
        !(parameters.exit_angle < parameters.inflection_angle) ||
        !(parameters.inflection_angle <
          std::numbers::pi_v<Field> / static_cast<Field>(2)))
      {
        throw std::invalid_argument(
          "wall angles need 0 <= exit < inflection < pi/2");
      }
      return parameters;
    }

    /// y(t) of Eq. (5.3).
    Field radius_at(const Field t) const
    {
      return inflection_point_[1] +
        t * (static_cast<Field>(2) * linear_[1] + t * quadratic_[1]);
    }

    /// |P'(t)|.
    Field speed_at(const Field t) const
    {
      const Field x {linear_[0] + quadratic_[0] * t};
      const Field y {linear_[1] + quadratic_[1] * t};
      return static_cast<Field>(2) * std::sqrt(x * x + y * y);
    }

    /// Five-point Gauss-Legendre rule on equal panels of [0, 1]. The nodes are
    /// the roots of P_5 = (63 x^5 - 70 x^3 + 15 x) / 8.
    template <typename Integrand>
    Field integrate_over_parabola(const Integrand& integrand) const
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field root {
        std::sqrt(static_cast<Field>(10) / static_cast<Field>(7))};
      const Field seventy {std::sqrt(static_cast<Field>(70))};
      const Field inner {
        std::sqrt(static_cast<Field>(5) - two * root) / static_cast<Field>(3)};
      const Field outer {
        std::sqrt(static_cast<Field>(5) + two * root) / static_cast<Field>(3)};
      const Field inner_weight {
        (static_cast<Field>(322) + static_cast<Field>(13) * seventy) /
          static_cast<Field>(900)};
      const Field outer_weight {
        (static_cast<Field>(322) - static_cast<Field>(13) * seventy) /
          static_cast<Field>(900)};
      const Field middle_weight {
        static_cast<Field>(128) / static_cast<Field>(225)};
      const Field half_panel {
        one / (two * static_cast<Field>(quadrature_panels))};
      Field sum {static_cast<Field>(0)};
      for (int panel {0}; panel < quadrature_panels; ++panel)
      {
        const Field middle {
          static_cast<Field>(2 * panel + 1) * half_panel};
        const Field inner_pair {integrand(middle - half_panel * inner) +
          integrand(middle + half_panel * inner)};
        const Field outer_pair {integrand(middle - half_panel * outer) +
          integrand(middle + half_panel * outer)};
        sum = sum + middle_weight * integrand(middle) +
          inner_weight * inner_pair + outer_weight * outer_pair;
      }
      return half_panel * sum;
    }

    Field throat_radius_;
    Field exit_radius_;
    Field length_;
    Field exit_angle_;
    ThroatArc<Field> upstream_arc_;
    ThroatArc<Field> downstream_arc_;
    Point inflection_point_;
    Point control_point_;
    // A and B of Eq. (5.3), P(t) = N + 2 A t + B t^2.
    Point linear_;
    Point quadratic_;
};

} // namespace Nozzle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_NOZZLE_CONTOUR_H
