//------------------------------------------------------------------------------
/// \file WallProfile.h
/// \brief The gas-side wall of the cooled part of a thrust chamber, as points
///   along the axis.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, section 11.
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::wall_profile.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_WALL_PROFILE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_WALL_PROFILE_H

#include "Propulsion/LiquidRocketEngine/Cooling/CoolingError.h"
#include "Propulsion/LiquidRocketEngine/Nozzle/Contour.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/ChamberGeometry.h"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <optional>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cooling
{

/// Relative difference allowed between the throat radii, and between the
/// angles, of a chamber and a nozzle that are joined.
inline constexpr double JOINT_TOLERANCE {1.0e-9};

/// Points of the wall in the direction of the gas.
template <std::floating_point Field = double>
class WallProfile
{
  public:

    using Point = std::array<Field, 2>;

    /// At least two points of axial position, zero at the throat and
    /// increasing downstream, and radius, in m. Corners of the wall have to be
    /// points: between points the march is accurate to second order only where
    /// the wall is smooth. The throat should be a point too: a march reports
    /// nothing between points, and the hottest wall is there.
    explicit WallProfile(const std::vector<Point>& points):
      axial_positions_{},
      radii_{},
      arc_lengths_{}
    {
      using Error = CoolingError<Field>;
      if (points.size() < 2)
      {
        throw typename Error::InvalidInput {
          "number of wall points",
          static_cast<Field>(points.size())};
      }
      axial_positions_.reserve(points.size());
      radii_.reserve(points.size());
      arc_lengths_.reserve(points.size());
      Field arc_length {static_cast<Field>(0)};
      for (const auto& [axial_position, radius] : points)
      {
        positive("wall radius", radius);
        if (!std::isfinite(axial_position))
        {
          throw typename Error::InvalidInput {
            "axial position", axial_position};
        }
        if (!radii_.empty())
        {
          const Field step {
            positive("axial step", axial_position - axial_positions_.back())};
          const Field rise {radius - radii_.back()};
          arc_length += std::sqrt(step * step + rise * rise);
        }
        axial_positions_.push_back(axial_position);
        radii_.push_back(radius);
        arc_lengths_.push_back(arc_length);
      }
    }

    /// Cylinder and cone of a chamber, the two arcs of a bell nozzle, and its
    /// parabola as far as `end`, m downstream of the throat, with `panels`
    /// equal steps each.
    ///
    /// The arc before the throat replaces the sharp throat of the chamber: the
    /// cone starts where the arc ends and keeps its angle, so the injector
    /// moves upstream while the cylinder keeps its length.
    static WallProfile from_chamber(
      const ThrustChamber::ChamberGeometry<Field>& chamber,
      const Nozzle::BellContour<Field>& nozzle,
      const Field end,
      const std::size_t panels)
    {
      using Error = CoolingError<Field>;
      const auto& arc = nozzle.upstream_arc();
      check_agreement(
        "throat radius of the chamber",
        chamber.throat_radius(),
        nozzle.throat_radius());
      check_agreement(
        "convergent angle of the chamber",
        chamber.convergent_half_angle(),
        arc.angle());
      const Field cone_rise {positive(
        "rise of the cone",
        chamber.chamber_radius() - arc.end_radius())};
      const Field count {
        positive("number of panels", static_cast<Field>(panels))};
      const Field downstream_arc_end {nozzle.downstream_arc().axial_extent()};
      if (!(end > downstream_arc_end) || !(end <= nozzle.length()))
      {
        throw typename Error::InvalidInput {"end of the cooled nozzle", end};
      }

      const Field zero {static_cast<Field>(0)};
      const Field arc_start {-arc.axial_extent()};
      const Field slope {std::tan(arc.angle())};
      const Field cone_start {arc_start - cone_rise / slope};
      std::vector<Field> corners {};
      if (chamber.cylinder_length() > zero)
      {
        corners.push_back(cone_start - chamber.cylinder_length());
      }
      corners.insert(
        corners.end(),
        {cone_start, arc_start, zero, downstream_arc_end, end});
      const auto radius_at = [&](const Field axial_position)
      {
        if (axial_position <= cone_start)
        {
          return chamber.chamber_radius();
        }
        if (axial_position < arc_start)
        {
          return arc.end_radius() + (arc_start - axial_position) * slope;
        }
        const auto point = nozzle.wall_point(axial_position);
        if (!point)
        {
          throw typename Error::InvalidInput {
            "axial position", axial_position};
        }
        return point->radius;
      };
      std::vector<Point> points {};
      for (std::size_t i {0}; i + 1 < corners.size(); ++i)
      {
        for (std::size_t panel {0}; panel < panels; ++panel)
        {
          const Field share {static_cast<Field>(panel) / count};
          const Field axial_position {
            corners[i] + (corners[i + 1] - corners[i]) * share};
          points.push_back({axial_position, radius_at(axial_position)});
        }
      }
      points.push_back({end, radius_at(end)});
      return WallProfile {points};
    }

    /// Number of points; all lists have this length.
    std::size_t size() const
    {
      return radii_.size();
    }

    /// m from the throat, negative before it.
    const std::vector<Field>& axial_positions() const
    {
      return axial_positions_;
    }

    /// m.
    const std::vector<Field>& radii() const
    {
      return radii_;
    }

    /// Along the wall from the first point, sums of chords, m.
    const std::vector<Field>& arc_lengths() const
    {
      return arc_lengths_;
    }

    /// Surface of revolution by the trapezoidal rule over the arc length, m^2.
    /// For straight parts this is the exact area of a cone.
    Field surface_area() const
    {
      Field sum {static_cast<Field>(0)};
      for (std::size_t i {1}; i < size(); ++i)
      {
        sum += std::numbers::pi_v<Field> * (radii_[i - 1] + radii_[i]) *
          (arc_lengths_[i] - arc_lengths_[i - 1]);
      }
      return sum;
    }

    /// Throws StationCountMismatch unless a list has one entry per point.
    void check_count(const std::size_t found) const
    {
      if (found != size())
      {
        throw typename CoolingError<Field>::StationCountMismatch {
          size(), found};
      }
    }

  private:

    static void check_agreement(
      const char* const name,
      const Field found,
      const Field expected)
    {
      if (!(std::abs(found - expected) <=
        static_cast<Field>(JOINT_TOLERANCE) * expected))
      {
        throw typename CoolingError<Field>::InvalidInput {name, found};
      }
    }

    std::vector<Field> axial_positions_; ///< m, increasing, zero at the throat
    std::vector<Field> radii_; ///< m
    std::vector<Field> arc_lengths_; ///< m, from the first point
};

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_WALL_PROFILE_H
