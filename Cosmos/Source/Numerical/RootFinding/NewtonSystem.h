//------------------------------------------------------------------------------
/// \file NewtonSystem.h
/// \brief n equations F(x) = 0 in n unknowns of different units: Newton's
///   method on scaled quantities, damped by a line search.
///
/// The caller gives a typical size X_j of each unknown and R_i of the terms
/// that cancel in each equation. With rho_i = F_i / R_i and
/// J_ij = (dF_i / dx_j) X_j / R_i a step solves
///   J sigma = -rho,   x_j <- x_j + lambda X_j sigma_j,
/// with lambda = 1 unless that fails to reduce |rho|. The search ends when the
/// residual is small, or when a full step is small and the residual after it
/// is small too. A short step alone proves nothing: for ln(x / 1e-12) = 0 at
/// x = 1e-9 with X = 1 it is 7e-9, a thousand times the root away from it.
///
/// Derivation: documents/derivations/NumericalFoundations.md, section 6.
/// Rust twin: cosmos_numerical::root_finding::newton_system.
//------------------------------------------------------------------------------
#ifndef NUMERICAL_ROOT_FINDING_NEWTON_SYSTEM_H
#define NUMERICAL_ROOT_FINDING_NEWTON_SYSTEM_H

#include "Numerical/LinearAlgebra/DenseMatrix.h"
#include "Numerical/LinearAlgebra/LuFactorization.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace Numerical
{
namespace RootFinding
{

/// The part of the decrease promised by the slope that a step has to deliver
/// (KINSOL documentation, section 7.2.5).
inline constexpr double sufficient_decrease {1.0e-4};

/// The least fraction a step is shortened to at once. A choice: any fraction
/// well below 1/2 leads to the same solution.
inline constexpr double shortest_backtrack {0.1};

/// Typical sizes, each in the unit of its own unknown or residual.
template <std::floating_point Field = double>
class NewtonScales
{
  public:

    /// \throws std::invalid_argument if there is no unknown, not one residual
    ///   for each, or a size that is not positive and finite.
    NewtonScales(std::vector<Field> unknowns, std::vector<Field> residuals):
      unknowns_{std::move(unknowns)},
      residuals_{std::move(residuals)}
    {
      if (unknowns_.empty())
      {
        throw std::invalid_argument("NewtonScales: no unknowns");
      }
      if (residuals_.size() != unknowns_.size())
      {
        throw std::invalid_argument(
          "NewtonScales: " + std::to_string(residuals_.size()) +
          " residuals for " + std::to_string(unknowns_.size()) + " unknowns");
      }
      check(unknowns_, "unknown");
      check(residuals_, "residual");
    }

    const std::vector<Field>& unknowns() const
    {
      return unknowns_;
    }

    const std::vector<Field>& residuals() const
    {
      return residuals_;
    }

  private:

    static void check(const std::vector<Field>& sizes, const std::string& name)
    {
      for (std::size_t i {0}; i < sizes.size(); ++i)
      {
        if (!(sizes[i] > static_cast<Field>(0)) || !std::isfinite(sizes[i]))
        {
          throw std::invalid_argument(
            "NewtonScales: the scale of " + name + " " + std::to_string(i) +
            " is not positive and finite");
        }
      }
    }

    std::vector<Field> unknowns_;
    std::vector<Field> residuals_;
};

/// When to stop. The tolerances are dimensionless.
template <std::floating_point Field = double>
class NewtonSettings
{
  public:

    /// \throws std::invalid_argument for a tolerance that is negative or not
    ///   finite, or a negative number of iterations.
    NewtonSettings(
      const Field residual_tolerance,
      const Field step_tolerance,
      const int maximum_iterations
      ):
      residual_tolerance_{residual_tolerance},
      step_tolerance_{step_tolerance},
      maximum_iterations_{maximum_iterations}
    {
      const Field zero {static_cast<Field>(0)};
      if (!(residual_tolerance >= zero) || !std::isfinite(residual_tolerance) ||
        !(step_tolerance >= zero) || !std::isfinite(step_tolerance) ||
        maximum_iterations < 0)
      {
        throw std::invalid_argument("NewtonSettings: a value is not valid");
      }
    }

    /// The error after a last step of size sqrt(eps) is of order eps.
    static NewtonSettings to_working_precision(const int maximum_iterations)
    {
      const Field epsilon {std::numeric_limits<Field>::epsilon()};
      return NewtonSettings {epsilon, std::sqrt(epsilon), maximum_iterations};
    }

    Field residual_tolerance() const
    {
      return residual_tolerance_;
    }

    Field step_tolerance() const
    {
      return step_tolerance_;
    }

    int maximum_iterations() const
    {
      return maximum_iterations_;
    }

  private:

    Field residual_tolerance_;
    Field step_tolerance_;
    int maximum_iterations_;
};

template <std::floating_point Field = double>
struct NewtonSolution
{
  std::vector<Field> unknowns;
  /// F at the unknowns, each in its own unit.
  std::vector<Field> residuals;
  /// max |F_i| / R_i.
  Field residual_norm;
  /// max |sigma_j| of the last full step, 0 if there was none.
  Field step_norm;
  /// The number of Jacobians factored.
  int iterations;
  /// The number of calls of F, those for differences included.
  int evaluations;
};

/// Why there is no solution. Input that is not valid throws a plain
/// std::invalid_argument.
template <std::floating_point Field = double>
struct NewtonError
{
  /// The base of every failure after the start.
  struct Failure : public std::runtime_error
  {
    Failure(const std::string& reason, NewtonSolution<Field> best):
      std::runtime_error{"solve_system: " + reason},
      estimate{std::move(best)}
    {}

    /// The best point found.
    NewtonSolution<Field> estimate;
  };

  /// The initial point, or the residual with this index there, is not finite.
  struct NotFiniteAtStart : public std::invalid_argument
  {
    explicit NotFiniteAtStart(const std::size_t component):
      std::invalid_argument{
        "solve_system: unknown or residual " + std::to_string(component) +
        " is not finite at the initial point"},
      index{component}
    {}

    std::size_t index;
  };

  struct JacobianNotFinite : public Failure
  {
    JacobianNotFinite(
      const std::size_t row,
      const std::size_t column,
      NewtonSolution<Field> best
      ):
      Failure{
        "the derivative of residual " + std::to_string(row) +
        " with respect to unknown " + std::to_string(column) +
        " is not finite",
        std::move(best)},
      residual{row},
      unknown{column}
    {}

    std::size_t residual;
    std::size_t unknown;
  };

  /// The equations do not determine this unknown, given those before it.
  struct SingularJacobian : public Failure
  {
    SingularJacobian(const std::size_t column, NewtonSolution<Field> best):
      Failure{
        "the Jacobian is singular at unknown " + std::to_string(column),
        std::move(best)},
      unknown{column}
    {}

    std::size_t unknown;
  };

  /// No step along the Newton direction reduces the residual: a minimum of its
  /// norm that is no root, a wrong Jacobian, or a residual that is noisier than
  /// the tolerances assume.
  struct NoDescent : public Failure
  {
    explicit NoDescent(NewtonSolution<Field> best):
      Failure{"no step reduces the residual", std::move(best)}
    {}
  };

  struct DidNotConverge : public Failure
  {
    explicit DidNotConverge(NewtonSolution<Field> best):
      Failure{"the iterations are used up", std::move(best)}
    {}
  };
};

namespace Details
{

template <std::floating_point Field>
bool all_finite(const std::vector<Field>& vector)
{
  return std::all_of(
    vector.begin(),
    vector.end(),
    [](const Field x)
    {
      return std::isfinite(x);
    });
}

template <std::floating_point Field>
Field maximum_norm(const std::vector<Field>& vector)
{
  Field largest {static_cast<Field>(0)};
  for (const Field x : vector)
  {
    largest = std::max(largest, std::abs(x));
  }
  return largest;
}

/// A point x with F(x) in two forms.
template <std::floating_point Field>
struct NewtonPoint
{
  std::vector<Field> unknowns;
  std::vector<Field> residuals;
  /// rho_i = F_i / R_i.
  std::vector<Field> scaled;
  /// |rho|^2, not finite if a component is not.
  Field norm_squared;
};

/// The iteration with its function, its scales and its counts.
template <std::floating_point Field, typename Function>
class NewtonIteration
{
  public:

    NewtonIteration(
      Function& f,
      const NewtonScales<Field>& scales,
      const NewtonSettings<Field>& settings
      ):
      f_{f},
      scales_{scales},
      settings_{settings}
    {}

    /// \param jacobian Called with a point; returns the scaled Jacobian there.
    template <typename Jacobian>
    NewtonSolution<Field> run(
      const std::vector<Field>& initial,
      Jacobian&& jacobian)
    {
      const Field one {static_cast<Field>(1)};
      for (std::size_t j {0}; j < initial.size(); ++j)
      {
        if (!std::isfinite(initial[j]))
        {
          throw typename NewtonError<Field>::NotFiniteAtStart {j};
        }
      }
      NewtonPoint<Field> at {evaluate(initial)};
      for (std::size_t i {0}; i < at.residuals.size(); ++i)
      {
        if (!std::isfinite(at.residuals[i]) || !std::isfinite(at.scaled[i]))
        {
          throw typename NewtonError<Field>::NotFiniteAtStart {i};
        }
      }
      while (maximum_norm(at.scaled) > settings_.residual_tolerance())
      {
        if (iterations_ == settings_.maximum_iterations())
        {
          throw typename NewtonError<Field>::DidNotConverge {solution(at)};
        }
        const std::vector<Field> step {full_step(at, jacobian(at))};
        const NewtonPoint<Field> trial {evaluate(moved(at, one, step))};
        if (step_norm_ <= settings_.step_tolerance())
        {
          const NewtonPoint<Field>& best {
            trial.norm_squared < at.norm_squared ? trial : at};
          if (maximum_norm(best.scaled) <= std::max(
            settings_.step_tolerance(),
            settings_.residual_tolerance()))
          {
            return solution(best);
          }
        }
        at = search(at, step, trial);
      }
      return solution(at);
    }

    /// The columns (rho(x + h e_j) - rho(x)) / (h / X_j).
    LinearAlgebra::DenseMatrix<Field> difference_jacobian(
      const NewtonPoint<Field>& at)
    {
      const std::size_t n {at.unknowns.size()};
      auto result = LinearAlgebra::DenseMatrix<Field>::zeros(n, n);
      const Field relative_increment {
        std::sqrt(std::numeric_limits<Field>::epsilon())};
      for (std::size_t j {0}; j < n; ++j)
      {
        const Field scale {scales_.unknowns()[j]};
        const Field increment {
          relative_increment * std::max(std::abs(at.unknowns[j]), scale)};
        std::vector<Field> shifted {at.unknowns};
        shifted[j] = at.unknowns[j] + increment;
        NewtonPoint<Field> neighbour {evaluate(shifted)};
        if (!all_finite(neighbour.scaled))
        {
          // The point left the domain of F.
          shifted[j] = at.unknowns[j] - increment;
          neighbour = evaluate(shifted);
        }
        // The increment that was really applied.
        const Field scaled_increment {
          (shifted[j] - at.unknowns[j]) / scale};
        for (std::size_t i {0}; i < n; ++i)
        {
          result.set(
            i,
            j,
            (neighbour.scaled[i] - at.scaled[i]) / scaled_increment);
        }
      }
      return result;
    }

    /// (dF_i / dx_j) X_j / R_i.
    LinearAlgebra::DenseMatrix<Field> scaled_jacobian(
      LinearAlgebra::DenseMatrix<Field> jacobian) const
    {
      const std::size_t n {scales_.unknowns().size()};
      if (jacobian.rows() != n || jacobian.columns() != n)
      {
        throw std::invalid_argument(
          "solve_system_with_jacobian: a Jacobian of " +
          std::to_string(jacobian.rows()) + " x " +
          std::to_string(jacobian.columns()) + " for " + std::to_string(n) +
          " unknowns");
      }
      for (std::size_t i {0}; i < n; ++i)
      {
        for (std::size_t j {0}; j < n; ++j)
        {
          jacobian.set(
            i,
            j,
            jacobian.get(i, j) *
              (scales_.unknowns()[j] / scales_.residuals()[i]));
        }
      }
      return jacobian;
    }

  private:

    /// F at a point. A step may end beyond the largest number: F is not called
    /// there, and its value counts as NaN.
    NewtonPoint<Field> evaluate(std::vector<Field> unknowns)
    {
      if (!all_finite(unknowns))
      {
        const Field nothing {std::numeric_limits<Field>::quiet_NaN()};
        const std::vector<Field> no_value(unknowns.size(), nothing);
        return NewtonPoint<Field> {
          std::move(unknowns),
          no_value,
          no_value,
          nothing};
      }
      ++evaluations_;
      NewtonPoint<Field> point {
        std::move(unknowns),
        {},
        {},
        static_cast<Field>(0)};
      point.residuals = f_(point.unknowns);
      if (point.residuals.size() != scales_.residuals().size())
      {
        throw std::invalid_argument(
          "solve_system: " + std::to_string(point.residuals.size()) +
          " residuals for " + std::to_string(scales_.residuals().size()) +
          " scales");
      }
      point.scaled = point.residuals;
      for (std::size_t i {0}; i < point.scaled.size(); ++i)
      {
        point.scaled[i] /= scales_.residuals()[i];
        point.norm_squared += point.scaled[i] * point.scaled[i];
      }
      return point;
    }

    /// x + lambda X sigma.
    std::vector<Field> moved(
      const NewtonPoint<Field>& at,
      const Field fraction,
      const std::vector<Field>& step) const
    {
      std::vector<Field> unknowns {at.unknowns};
      for (std::size_t j {0}; j < unknowns.size(); ++j)
      {
        unknowns[j] += fraction * scales_.unknowns()[j] * step[j];
      }
      return unknowns;
    }

    /// sigma with J sigma = -rho.
    std::vector<Field> full_step(
      const NewtonPoint<Field>& at,
      const LinearAlgebra::DenseMatrix<Field>& jacobian)
    {
      ++iterations_;
      for (std::size_t i {0}; i < jacobian.rows(); ++i)
      {
        for (std::size_t j {0}; j < jacobian.columns(); ++j)
        {
          if (!std::isfinite(jacobian.get(i, j)))
          {
            throw typename NewtonError<Field>::JacobianNotFinite {
              i,
              j,
              solution(at)};
          }
        }
      }
      std::vector<Field> step {at.scaled};
      for (Field& component : step)
      {
        component = -component;
      }
      try
      {
        step = LinearAlgebra::LuFactorization<Field>::factorize(jacobian)
          .solve(step);
      }
      catch (const LinearAlgebra::SingularMatrix& error)
      {
        throw typename NewtonError<Field>::SingularJacobian {
          error.pivot_index(),
          solution(at)};
      }
      for (std::size_t j {0}; j < step.size(); ++j)
      {
        // Longer than the largest number: singular in this precision.
        if (!std::isfinite(step[j]))
        {
          throw typename NewtonError<Field>::SingularJacobian {
            j,
            solution(at)};
        }
      }
      step_norm_ = maximum_norm(step);
      return step;
    }

    /// Shorten the step until |rho|^2 has fallen by enough.
    /// \param trial The point after the full step.
    NewtonPoint<Field> search(
      const NewtonPoint<Field>& at,
      const std::vector<Field>& step,
      NewtonPoint<Field> trial)
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field g {at.norm_squared};
      Field fraction {one};
      while (true)
      {
        if (std::isfinite(trial.norm_squared))
        {
          const Field demanded {
            one - two * static_cast<Field>(sufficient_decrease) * fraction};
          // The bound rounds to g itself for a very short step.
          if (trial.norm_squared < g && trial.norm_squared <= demanded * g)
          {
            return trial;
          }
          // The minimum of the parabola through g(0), g'(0) and this value.
          const Field minimum {
            g * fraction * fraction /
              (trial.norm_squared - g + two * g * fraction)};
          fraction = std::max(
            minimum,
            static_cast<Field>(shortest_backtrack) * fraction);
        }
        else
        {
          fraction /= two;
        }
        if (!(fraction * step_norm_ > std::numeric_limits<Field>::epsilon()))
        {
          throw typename NewtonError<Field>::NoDescent {solution(at)};
        }
        trial = evaluate(moved(at, fraction, step));
      }
    }

    NewtonSolution<Field> solution(const NewtonPoint<Field>& at) const
    {
      return NewtonSolution<Field> {
        at.unknowns,
        at.residuals,
        maximum_norm(at.scaled),
        step_norm_,
        iterations_,
        evaluations_};
    }

    Function& f_;
    const NewtonScales<Field>& scales_;
    const NewtonSettings<Field>& settings_;
    Field step_norm_ {static_cast<Field>(0)};
    int iterations_ {0};
    int evaluations_ {0};
};

template <std::floating_point Field>
void check_sizes(
  const std::vector<Field>& initial,
  const NewtonScales<Field>& scales)
{
  if (scales.unknowns().size() != initial.size())
  {
    throw std::invalid_argument(
      "solve_system: " + std::to_string(initial.size()) + " unknowns with " +
      std::to_string(scales.unknowns().size()) + " scales");
  }
}

} // namespace Details

/// Solve F(x) = 0 with a Jacobian by differences.
/// \param f Takes the unknowns, returns as many residuals, each in its own
///   unit. It may return NaN to forbid a point.
/// \throws std::invalid_argument if sizes do not match.
/// \throws NewtonError<Field>::NotFiniteAtStart, and the classes derived from
///   NewtonError<Field>::Failure with the best point found.
template <std::floating_point Field, typename Function>
requires std::invocable<Function&, const std::vector<Field>&>
NewtonSolution<Field> solve_system(
  Function&& f,
  const std::vector<Field>& initial,
  const NewtonScales<Field>& scales,
  const NewtonSettings<Field>& settings)
{
  Details::check_sizes(initial, scales);
  Details::NewtonIteration<Field, std::remove_reference_t<Function>> iteration {
    f,
    scales,
    settings};
  return iteration.run(
    initial,
    [&iteration](const Details::NewtonPoint<Field>& at)
    {
      return iteration.difference_jacobian(at);
    });
}

/// The same with a Jacobian that is known.
/// \param jacobian Takes the unknowns, returns dF_i / dx_j in row i, column j,
///   in physical units.
template <std::floating_point Field, typename Function, typename Jacobian>
requires std::invocable<Function&, const std::vector<Field>&> &&
  std::invocable<Jacobian&, const std::vector<Field>&>
NewtonSolution<Field> solve_system_with_jacobian(
  Function&& f,
  Jacobian&& jacobian,
  const std::vector<Field>& initial,
  const NewtonScales<Field>& scales,
  const NewtonSettings<Field>& settings)
{
  Details::check_sizes(initial, scales);
  Details::NewtonIteration<Field, std::remove_reference_t<Function>> iteration {
    f,
    scales,
    settings};
  return iteration.run(
    initial,
    [&iteration, &jacobian](const Details::NewtonPoint<Field>& at)
    {
      return iteration.scaled_jacobian(jacobian(at.unknowns));
    });
}

} // namespace RootFinding
} // namespace Numerical

#endif // NUMERICAL_ROOT_FINDING_NEWTON_SYSTEM_H
