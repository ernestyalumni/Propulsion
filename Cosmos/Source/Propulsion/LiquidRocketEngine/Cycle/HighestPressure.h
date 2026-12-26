//------------------------------------------------------------------------------
/// \file HighestPressure.h
/// \brief The highest chamber pressure at which the turbines of a closed cycle
///   can drive its pumps.
///
/// Along the solutions of the design balance the sum s of the logarithms of the
/// turbine pressure ratios grows without bound, while the chamber pressure
/// rises, has a maximum and falls. With s given and the chamber pressure among
/// the unknowns the equations stay regular through that maximum, so it is the
/// root of an ordinary function: d p_c / d s = 0.
///
/// Derivation: documents/derivations/EngineCycles.md, section 7.
/// Rust twin: cosmos_propulsion::liquid_engine::cycle::highest_pressure.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_HIGHEST_PRESSURE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_HIGHEST_PRESSURE_H

#include "Numerical/LinearAlgebra/DenseMatrix.h"
#include "Numerical/LinearAlgebra/LuFactorization.h"
#include "Numerical/RootFinding/BracketedRoot.h"
#include "Propulsion/LiquidRocketEngine/Cycle/CycleError.h"
#include "Propulsion/LiquidRocketEngine/Cycle/DesignEquations.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Engine.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <exception>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cycle
{

/// What ends the rise of the chamber pressure.
enum class Bound
{
  /// More inlet pressure of a turbine costs its pump more than the gas gives.
  TurbinePower,
  /// A pump has reached the highest discharge pressure that was allowed.
  PumpDischarge
};

/// The highest chamber pressure and the engine there.
template <std::floating_point Field = double>
struct ChamberPressureLimit
{
  Field chamber_pressure; ///< Pa
  EngineState<Field> state; ///< for a total mass flow of 1 kg/s
  Bound bound;
  std::optional<Drive> drive; ///< the turbine, for Bound::TurbinePower
};

namespace Details
{

/// The solutions of one engine from low chamber pressures on.
template <std::floating_point Field>
class SolutionPath
{
  public:

    using Vector = std::vector<Field>;

    /// Refers to the equations.
    explicit SolutionPath(const DesignEquations<Field>& equations):
      equations_{equations},
      count_{equations.unknown_count()}
    {}

    explicit SolutionPath(const DesignEquations<Field>&& equations) = delete;

    /// d ln p_c / d s along the path at a solution. It is positive on the lower
    /// of the two branches of solutions.
    Field chamber_pressure_slope(
      const Field chamber_pressure,
      const Vector& unknowns) const
    {
      return responses(
        equations_.loads(unknowns),
        [this](const Vector& z) { return parameter(z); },
        chamber_pressure,
        unknowns).back();
    }

    /// The balance at `target`, Pa, reached along the path.
    /// \throws CycleError<Field>::PowerLimit if it lies above the maximum.
    EngineState<Field> follow_to(const Field target) const
    {
      const Goal goal {Goal::Kind::ChamberPressure, target};
      Path path {};
      try
      {
        path = walk(goal);
      }
      catch (const typename Error::DataEndBelowLimit& error)
      {
        // Below the target the data ended: that is why there is no answer.
        std::rethrow_exception(error.cause);
      }
      std::vector<Point>& points {path.points};
      if (points.back().chamber_pressure() < target)
      {
        const Summit summit {maximum(path)};
        if (summit.point.chamber_pressure() < target)
        {
          throw typename Error::PowerLimit {
            target,
            summit.point.chamber_pressure(),
            summit.drive};
        }
        // The chamber pressure rises up to the summit.
        keep_up_to(points, summit.point);
      }
      split_at_corner(points, goal);
      // The first point of the path may be the target.
      const Point nearest {points.size() > 1 ?
        between_last_two(
          points,
          "way to a chamber pressure",
          [target](const Point& point)
          {
            return point.chamber_pressure() / target - one;
          }) :
        points.back()};
      return equations_.solve_at(target, without_pressure(nearest)).state;
    }

    ChamberPressureLimit<Field> highest(
      const std::optional<Field> highest_discharge_pressure) const
    {
      if (!highest_discharge_pressure)
      {
        return limit_at(maximum(walk(Goal {Goal::Kind::None, one})));
      }
      const Field allowed {positive(
        "highest discharge pressure",
        *highest_discharge_pressure)};
      const Goal goal {Goal::Kind::DischargePressure, allowed};
      Path path {walk(goal)};
      std::vector<Point>& points {path.points};
      const Point& last {points.back()};
      // Whether the walk ended at the bound with the maximum still ahead.
      // Behind the maximum the discharge pressure can fall again, so that the
      // last point alone does not tell whether the bound was passed.
      const bool is_rising {!path.corner && goal.is_reached(last) &&
        (points.size() < 2 || last.chamber_pressure() >
          points[points.size() - 2].chamber_pressure()) &&
        chamber_pressure_slope(
          last.chamber_pressure(),
          without_pressure(last)) > zero};
      if (!is_rising)
      {
        const Summit summit {maximum(path)};
        if (!goal.is_reached(summit.point))
        {
          return limit_at(summit);
        }
        keep_up_to(points, summit.point);
      }
      // Up to here both pressures rise.
      split_at_corner(points, goal);
      const Point point {between_last_two(
        points,
        "highest discharge pressure",
        [allowed](const Point& at)
        {
          return at.discharge_pressure() / allowed - one;
        })};
      return ChamberPressureLimit<Field> {
        point.chamber_pressure(),
        point.state,
        Bound::PumpDischarge,
        std::nullopt};
    }

  private:

    using Error = CycleError<Field>;

    static constexpr Field zero {static_cast<Field>(0)};
    static constexpr Field one {static_cast<Field>(1)};
    static constexpr Field two {static_cast<Field>(2)};

    /// Where the path is entered, Pa. Chosen: low enough that every staged
    /// cycle with sensible machines has a solution there. With poor ones the
    /// pressure is halved up to `entry_trials` times.
    static constexpr double first_chamber_pressure {3.0e6};
    static constexpr int entry_trials {3};

    /// Growth of s in one step along the path, and its largest value for each
    /// turbine. Chosen: some ten steps to the maximum.
    static constexpr double path_growth {0.6};
    static constexpr double largest_path_step {0.25};

    /// Where the data end inside a step the rest of the way is taken in halves,
    /// down to this share of a step: 0.4 % in the pressure ratio of a turbine.
    static constexpr double smallest_step_share {1.0 / 64.0};

    /// More steps than any path to a maximum has taken.
    static constexpr int maximum_path_steps {60};

    /// Of s at the maximum. The chamber pressure is flat there, so its error is
    /// of the order of the square.
    static constexpr double path_tolerance {1.0e-5};
    static constexpr int maximum_root_iterations {60};

    /// Of s where a pump reaches its highest discharge pressure, or the chamber
    /// the pressure that is sought.
    static constexpr double bound_tolerance {1.0e-10};

    /// Step in a logarithm for a difference quotient, near the cube root of
    /// the machine epsilon of double.
    static constexpr double difference_step {1.0e-5};

    /// A solution on the path.
    struct Point
    {
      Field s; ///< sum of the logarithms of the turbine pressure ratios
      /// The unknowns of the balance and the logarithm of the chamber pressure.
      Vector unknowns;
      EngineState<Field> state;

      Field chamber_pressure() const
      {
        return state.point.chamber_pressure;
      }

      /// The highest pressure behind any pump, Pa.
      Field discharge_pressure() const
      {
        return std::max({
          state.point.oxidizer_discharge_pressure,
          state.point.fuel_discharge_pressure,
          state.point.kick_discharge_pressure});
      }
    };

    /// Where a walk along the path ends, if not behind the maximum.
    struct Goal
    {
      enum class Kind
      {
        None,
        ChamberPressure,
        DischargePressure
      };

      Kind kind;
      Field pressure;

      bool is_reached(const Point& point) const
      {
        switch (kind)
        {
          case Kind::None:
            return false;
          case Kind::ChamberPressure:
            return point.chamber_pressure() >= pressure;
          case Kind::DischargePressure:
            return point.discharge_pressure() >= pressure;
        }
        return false;
      }
    };

    /// A corner of the path of a full-flow engine, where the two demands on a
    /// pump are equal.
    struct Corner
    {
      Point point;
      /// The turbine that gives out if the corner is the maximum: the one that
      /// has to lift its own gas from there on, or that feeds the pumps of the
      /// other one too.
      Drive drive;
      /// Whether the chamber pressure rises towards the corner.
      bool is_rising_before;
      /// Whether it falls away from it on the other side.
      bool is_falling_behind;

      /// It then is one whether or not s grows on.
      bool is_maximum() const
      {
        return is_rising_before && is_falling_behind;
      }
    };

    struct Path
    {
      std::vector<Point> points;
      /// The turbine that gives out at the last point, if that is a maximum in
      /// a corner.
      std::optional<Drive> corner;
    };

    struct Summit
    {
      Point point;
      Drive drive;
    };

    Vector without_pressure(const Point& point) const
    {
      return Vector(point.unknowns.begin(), point.unknowns.end() - 1);
    }

    Field parameter(const Vector& extended) const
    {
      const Field outlet {std::log(
        equations_.turbine_outlet_pressure(std::exp(extended[count_])))};
      Field sum {zero};
      for (const std::size_t j : equations_.pressure_unknowns())
      {
        sum += extended[j] - outlet;
      }
      return sum;
    }

    /// The balance at a given s, from `start`.
    Point solve_on_path(const Field s, const Vector& start) const
    {
      const BalancedPoint<Field> found {equations_.solve(
        start,
        [this](const Vector& z)
        {
          return DesignPoint<Field> {
            std::exp(z[count_]),
            Vector(z.begin(), z.begin() + count_offset())};
        },
        [this, s](const Vector& z, Vector& residuals)
        {
          residuals.push_back(parameter(z) - s);
        })};
      return Point {s, found.solution.unknowns, found.state};
    }

    std::ptrdiff_t count_offset() const
    {
      return static_cast<std::ptrdiff_t>(count_);
    }

    /// How the logarithm of the chamber pressure answers to a unit in each
    /// residual, with `measure` held, and last to a unit of `measure` with the
    /// balance held. From the implicit function theorem with central
    /// differences, for the pump demands that `loads` name.
    template <typename Measure>
    Vector responses(
      const std::optional<Loads> loads,
      const Measure& measure,
      const Field chamber_pressure,
      const Vector& unknowns) const
    {
      using Numerical::LinearAlgebra::DenseMatrix;
      using Numerical::LinearAlgebra::LuFactorization;
      const std::size_t size {count_ + 1};
      const Field step {static_cast<Field>(difference_step)};
      Vector z {unknowns};
      z.push_back(std::log(chamber_pressure));
      auto matrix = DenseMatrix<Field>::zeros(size, size);
      for (std::size_t column {0}; column < size; ++column)
      {
        const auto values = [&](const Field shift)
        {
          Vector moved {z};
          moved[column] += shift;
          const Vector balance(moved.begin(), moved.begin() + count_offset());
          Vector result {equations_.residuals(equations_.engine().evaluate(
            equations_.point_with(loads, std::exp(moved[count_]), balance)))};
          result.push_back(measure(moved));
          return result;
        };
        const Vector above {values(step)};
        const Vector below {values(-step)};
        for (std::size_t row {0}; row < size; ++row)
        {
          matrix.set(row, column, (above[row] - below[row]) / (step + step));
        }
      }
      const auto factors = attempt([&matrix]()
      {
        return LuFactorization<Field>::factorize(matrix);
      });
      if (!factors.value)
      {
        throw typename Error::NotForThisCycle {
          "derivative along the path of solutions"};
      }
      Vector all {};
      for (std::size_t row {0}; row < size; ++row)
      {
        Vector unit(size, zero);
        unit[row] = one;
        all.push_back(factors.value->solve(unit)[count_]);
      }
      return all;
    }

    /// The first point of the path. It lies below the goal, or at it if that is
    /// a chamber pressure.
    Point enter(const Goal& goal) const
    {
      Field pressure {static_cast<Field>(first_chamber_pressure)};
      if (goal.kind == Goal::Kind::ChamberPressure)
      {
        pressure = std::min(pressure, goal.pressure);
      }
      else if (goal.kind == Goal::Kind::DischargePressure)
      {
        // No pump of low losses discharges at twice a low chamber pressure.
        pressure = std::min(pressure, goal.pressure / two);
      }
      for (int trial {1};; ++trial)
      {
        const auto found = attempt([this, pressure]()
        {
          return equations_.solve_at(pressure, equations_.start(pressure));
        });
        if (found.value)
        {
          Vector unknowns {found.value->solution.unknowns};
          unknowns.push_back(std::log(pressure));
          const Point point {parameter(unknowns), unknowns, found.value->state};
          if (goal.kind != Goal::Kind::DischargePressure ||
            !goal.is_reached(point))
          {
            return point;
          }
        }
        if (trial > entry_trials)
        {
          if (found.failure)
          {
            std::rethrow_exception(found.failure);
          }
          throw typename Error::InvalidInput {
            "highest discharge pressure",
            goal.pressure};
        }
        pressure /= two;
      }
    }

    /// The length in s of a full step from `last`.
    Field full_step(const Point& last) const
    {
      const Field turbines {
        static_cast<Field>(equations_.pressure_unknowns().size())};
      return std::min(
        last.s * static_cast<Field>(path_growth),
        turbines * static_cast<Field>(largest_path_step));
    }

    /// The point of the path that lies `step` behind the last of `points`,
    /// predicted on the line through the last two.
    Point advance(const std::vector<Point>& points, const Field step) const
    {
      const Point& last {points.back()};
      Vector start {last.unknowns};
      if (points.size() > 1)
      {
        const Point& previous {points[points.size() - 2]};
        const Field share {step / (last.s - previous.s)};
        for (std::size_t j {0}; j < start.size(); ++j)
        {
          start[j] += share * (start[j] - previous.unknowns[j]);
        }
      }
      else
      {
        const std::vector<std::size_t> pressures {
          equations_.pressure_unknowns()};
        for (const std::size_t j : pressures)
        {
          start[j] += step / static_cast<Field>(pressures.size());
        }
      }
      return solve_on_path(last.s + step, start);
    }

    /// The corner within `span` behind `last` that the path reaches first.
    ///
    /// The balance has other solutions too, with corners of their own. So the
    /// demand that ends there must be the one that holds at `last`.
    std::optional<Corner> corner_behind(
      const Point& last,
      const Field span) const
    {
      const std::optional<Loads> before {equations_.loads(last.unknowns)};
      if (!before)
      {
        return std::nullopt;
      }
      if (*before != Loads::Own)
      {
        return corner_between(last, span, *before, true);
      }
      const auto one_side =
        corner_between(last, span, Loads::ByFuelRich, false);
      const auto other =
        corner_between(last, span, Loads::ByOxidizerRich, false);
      return !one_side || (other && other->point.s < one_side->point.s) ?
        other :
        one_side;
    }

    /// The corner between the system in which one burner sets both demands on a
    /// pump, as `shared` names it, and the one in which each sets its own.
    /// `is_left` if the path comes from the first of the two.
    std::optional<Corner> corner_between(
      const Point& last,
      const Field span,
      const Loads shared,
      const bool is_left) const
    {
      const Drive drive {shared == Loads::ByFuelRich ?
        Drive::OxidizerRich :
        Drive::FuelRich};
      const Drive other_drive {shared == Loads::ByFuelRich ?
        Drive::FuelRich :
        Drive::OxidizerRich};
      const std::vector<std::size_t> pressures {equations_.pressure_unknowns()};
      const std::size_t of_oxidizer_rich {pressures[0]};
      const std::size_t of_fuel_rich {pressures[1]};
      const auto logarithm_of_equal_demand = [this, drive](const Field value)
      {
        return std::log(equations_.equal_demand(drive, std::exp(value)));
      };
      const auto place = [of_oxidizer_rich](Vector& z)
      {
        return z.begin() + static_cast<std::ptrdiff_t>(of_oxidizer_rich);
      };
      // All unknowns and the chamber pressure but the oxidizer-rich pressure.
      Vector start {last.unknowns};
      start.erase(place(start));
      const auto complete = [&](const Vector& z)
      {
        Vector all {z};
        all.insert(
          place(all),
          logarithm_of_equal_demand(z[of_fuel_rich - 1]));
        return all;
      };
      const auto solved = attempt([&]()
      {
        return equations_.solve_with(
          Loads::Own,
          start,
          [&](const Vector& z)
          {
            Vector unknowns {complete(z)};
            const Field pressure {std::exp(unknowns.back())};
            unknowns.pop_back();
            return DesignPoint<Field> {pressure, unknowns};
          },
          [](const Vector&, Vector&) {});
      });
      if (!solved.value)
      {
        return std::nullopt;
      }
      const Vector unknowns {complete(solved.value->solution.unknowns)};
      const Field s {parameter(unknowns)};
      if (s < last.s || s > last.s + span)
      {
        return std::nullopt;
      }
      const Point point {s, unknowns, solved.value->state};
      // Slope towards the side where the turbine lifts its own gas.
      const auto slope = [&](const Loads loads)
      {
        return attempt([&]()
        {
          return responses(
            loads,
            [&](const Vector& z)
            {
              const Field excess {z[of_oxidizer_rich] -
                logarithm_of_equal_demand(z[of_fuel_rich])};
              return drive == Drive::OxidizerRich ? excess : -excess;
            },
            point.chamber_pressure(),
            without_pressure(point)).back();
        });
      };
      const auto of_shared = slope(shared);
      const auto of_own = slope(Loads::Own);
      if (!of_shared.value || !of_own.value)
      {
        return std::nullopt;
      }
      if (is_left)
      {
        return Corner {
          point, drive, *of_shared.value > zero, *of_own.value < zero};
      }
      // The path runs the other way.
      return Corner {
        point, other_drive, *of_own.value < zero, *of_shared.value > zero};
    }

    /// Puts a corner between the last two points among them, or in place of the
    /// last one if the goal is reached there already. A search between the last
    /// two then stays on one side of it.
    void split_at_corner(std::vector<Point>& points, const Goal& goal) const
    {
      if (points.size() < 2)
      {
        return;
      }
      const Point& last {points.back()};
      const Point& before {points[points.size() - 2]};
      if (equations_.loads(before.unknowns) == equations_.loads(last.unknowns))
      {
        return;
      }
      const std::optional<Corner> corner {
        corner_behind(before, last.s - before.s)};
      if (!corner)
      {
        return;
      }
      if (goal.is_reached(corner->point))
      {
        points.back() = corner->point;
      }
      else
      {
        points.insert(points.end() - 1, corner->point);
      }
    }

    /// The path from its entry to the first point behind the maximum, which it
    /// ends with, or to a corner with the maximum, or to the first point that
    /// reaches the goal.
    Path walk(const Goal& goal) const
    {
      if (equations_.pressure_unknowns().empty())
      {
        throw typename Error::NotForThisCycle {"highest chamber pressure"};
      }
      std::vector<Point> path {enter(goal)};
      Field share {one};
      for (int k {0}; k < maximum_path_steps; ++k)
      {
        const Point last {path.back()};
        if (goal.is_reached(last))
        {
          return Path {path, std::nullopt};
        }
        const Field step {full_step(last) * share};
        const auto next = attempt([this, &path, step]()
        {
          return advance(path, step);
        });
        if (!next.value)
        {
          const std::optional<Corner> corner {corner_behind(last, step)};
          const bool is_shortest {
            !(share > static_cast<Field>(smallest_step_share))};
          // With the shortest step the path turns back in s at the corner. Its
          // maximum is there or a little before. (Behind it the chamber
          // pressure could rise by some 1e-5 of itself; note, section 7.)
          if (corner && (corner->is_maximum() || is_shortest))
          {
            path.push_back(corner->point);
            return Path {
              path,
              corner->is_rising_before ?
                std::optional<Drive> {corner->drive} :
                std::nullopt};
          }
          if (is_shortest)
          {
            throw typename Error::DataEndBelowLimit {
              last.chamber_pressure(),
              next.failure};
          }
          share /= two;
          continue;
        }
        path.push_back(*next.value);
        if (next.value->chamber_pressure() < last.chamber_pressure())
        {
          return Path {path, std::nullopt};
        }
      }
      throw typename Error::DataEndBelowLimit {
        path.back().chamber_pressure(),
        std::make_exception_ptr(no_maximum())};
    }

    static typename Error::NotForThisCycle no_maximum()
    {
      return typename Error::NotForThisCycle {"path without a maximum"};
    }

    /// The turbine that gives out at a smooth maximum: the one whose shaft
    /// would raise the highest chamber pressure most if it had more power.
    ///
    /// At a maximum the slope along s vanishes, so the responses to the
    /// residuals no longer depend on what is held: they are Lagrange's
    /// multipliers.
    Drive limiting_drive(const Point& point) const
    {
      const Vector unknowns {without_pressure(point)};
      const Vector all {responses(
        equations_.loads(unknowns),
        [this](const Vector& z) { return parameter(z); },
        point.chamber_pressure(),
        unknowns)};
      const std::vector<TurbineDuty<Field>> turbines {point.state.turbines()};
      // The shafts are the last residuals.
      const std::size_t shafts {count_ - turbines.size()};
      std::size_t largest {0};
      for (std::size_t k {1}; k < turbines.size(); ++k)
      {
        if (std::abs(all[shafts + k]) > std::abs(all[shafts + largest]))
        {
          largest = k;
        }
      }
      return turbines[largest].drive;
    }

    /// The unknowns at s on the straight line between the points around it. The
    /// balance has two solutions and corners, so every start is taken close by.
    static Vector between(const std::vector<Point>& points, const Field s)
    {
      std::size_t k {1};
      while (k + 1 < points.size() && !(points[k].s >= s))
      {
        ++k;
      }
      const Point& low {points[k - 1]};
      const Point& high {points[k]};
      const Field share {(s - low.s) / (high.s - low.s)};
      Vector unknowns {low.unknowns};
      for (std::size_t j {0}; j < unknowns.size(); ++j)
      {
        unknowns[j] += share * (high.unknowns[j] - low.unknowns[j]);
      }
      return unknowns;
    }

    /// The root in s of `excess`, a function of a point of the path. The first
    /// refusal of a state ends the search and is reported.
    template <typename Excess>
    Point root_on_path(
      const std::vector<Point>& points,
      const Field lower,
      const Field upper,
      const Field tolerance,
      const char* const operation,
      const Excess& excess) const
    {
      std::exception_ptr refusal {};
      const auto s = attempt([&]()
      {
        return Numerical::RootFinding::brent_root(
          [&](const Field at)
          {
            const auto value = attempt([&]()
            {
              return excess(solve_on_path(at, between(points, at)));
            });
            if (!value.value)
            {
              refusal = value.failure;
              return std::numeric_limits<Field>::quiet_NaN();
            }
            return *value.value;
          },
          lower,
          upper,
          tolerance,
          maximum_root_iterations);
      });
      if (!s.value)
      {
        if (refusal)
        {
          std::rethrow_exception(refusal);
        }
        throw typename Error::NotForThisCycle {operation};
      }
      return solve_on_path(*s.value, between(points, *s.value));
    }

    template <typename Excess>
    Point between_last_two(
      const std::vector<Point>& points,
      const char* const operation,
      const Excess& excess) const
    {
      return root_on_path(
        points,
        points[points.size() - 2].s,
        points.back().s,
        static_cast<Field>(bound_tolerance),
        operation,
        excess);
    }

    /// The maximum of the smooth curve on which the demands that `loads` name
    /// always hold, between the first and the last of `path`. None if those
    /// demands are not the larger ones there: then it is none of the path.
    std::optional<Point> maximum_on_branch(
      const std::vector<Point>& path,
      const Loads loads) const
    {
      const auto at = [&](const Field s)
      {
        const BalancedPoint<Field> found {equations_.solve_with(
          loads,
          between(path, s),
          [this](const Vector& z)
          {
            return DesignPoint<Field> {
              std::exp(z[count_]),
              Vector(z.begin(), z.begin() + count_offset())};
          },
          [this, s](const Vector& z, Vector& residuals)
          {
            residuals.push_back(parameter(z) - s);
          })};
        return Point {s, found.solution.unknowns, found.state};
      };
      const auto found = attempt([&]()
      {
        return at(Numerical::RootFinding::brent_root(
          [&](const Field s)
          {
            const Point point {at(s)};
            return responses(
              loads,
              [this](const Vector& z) { return parameter(z); },
              point.chamber_pressure(),
              without_pressure(point)).back();
          },
          path.front().s,
          path.back().s,
          static_cast<Field>(path_tolerance),
          maximum_root_iterations));
      });
      if (!found.value || equations_.loads(found.value->unknowns) != loads)
      {
        return std::nullopt;
      }
      return found.value;
    }

    /// The maximum between the last points of a path, with the turbine that
    /// gives out there.
    Summit maximum(const Path& whole) const
    {
      const std::vector<Point>& path {whole.points};
      if (whole.corner)
      {
        return Summit {path.back(), *whole.corner};
      }
      if (path.size() < 2)
      {
        throw no_maximum();
      }
      const std::size_t first {path.size() < 3 ? 0 : path.size() - 3};
      for (std::size_t k {first}; k + 1 < path.size(); ++k)
      {
        if (equations_.loads(path[k].unknowns) !=
          equations_.loads(path[k + 1].unknowns))
        {
          const std::optional<Corner> corner {
            corner_behind(path[k], path[k + 1].s - path[k].s)};
          if (corner && corner->is_maximum())
          {
            return Summit {corner->point, corner->drive};
          }
          if (!corner)
          {
            continue;
          }
          // The maximum is on a side to which the chamber pressure rises, and
          // there can be one on both. A search across the corner could meet
          // values of s without a solution where the path turns back.
          const auto here = path.begin() + static_cast<std::ptrdiff_t>(k);
          std::optional<Point> highest {};
          if (!corner->is_rising_before)
          {
            std::vector<Point> side(
              path.begin() + static_cast<std::ptrdiff_t>(first), here + 1);
            side.push_back(corner->point);
            highest =
              maximum_on_branch(side, *equations_.loads(here->unknowns));
          }
          if (!corner->is_falling_behind)
          {
            std::vector<Point> side {corner->point};
            side.insert(side.end(), here + 1, path.end());
            const std::optional<Point> behind {
              maximum_on_branch(side, *equations_.loads(here[1].unknowns))};
            if (behind && (!highest ||
              behind->chamber_pressure() > highest->chamber_pressure()))
            {
              highest = behind;
            }
          }
          if (highest)
          {
            return Summit {*highest, limiting_drive(*highest)};
          }
        }
      }
      const Field tolerance {static_cast<Field>(path_tolerance)};
      const Point point {root_on_path(
        path,
        path[first].s,
        // Not the end itself, which may be a corner.
        path.back().s - tolerance,
        tolerance,
        "path without a maximum",
        [this](const Point& at)
        {
          return chamber_pressure_slope(
            at.chamber_pressure(),
            without_pressure(at));
        })};
      return Summit {point, limiting_drive(point)};
    }

    static ChamberPressureLimit<Field> limit_at(const Summit& summit)
    {
      return ChamberPressureLimit<Field> {
        summit.point.chamber_pressure(),
        summit.point.state,
        Bound::TurbinePower,
        summit.drive};
    }

    /// Ends the points of a path with its maximum.
    static void keep_up_to(std::vector<Point>& points, const Point& summit)
    {
      std::erase_if(
        points,
        [&summit](const Point& point) { return !(point.s < summit.s); });
      points.push_back(summit);
    }

    const DesignEquations<Field>& equations_;
    std::size_t count_;
};

} // namespace Details

/// The highest chamber pressure of a closed cycle at its turbine temperatures,
/// with pumps that reach at most `highest_discharge_pressure`, Pa, if given.
///
/// \throws CycleError<Field>::NotForThisCycle for a pressure-fed engine and a
///   gas generator: there the gas is not lifted by its own pumps to a pressure
///   above the chamber, and a higher chamber pressure only costs more
///   propellant. DataEndBelowLimit if the propellant data end first.
///   InvalidInput for a discharge pressure below those at the lowest chamber
///   pressure that is tried.
template <std::floating_point Field>
ChamberPressureLimit<Field> highest_chamber_pressure(
  const Engine<Field>& engine,
  const std::optional<Field> highest_discharge_pressure = std::nullopt)
{
  const DesignEquations<Field> equations {engine};
  return Details::SolutionPath<Field> {equations}.highest(
    highest_discharge_pressure);
}

} // namespace Cycle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_HIGHEST_PRESSURE_H
