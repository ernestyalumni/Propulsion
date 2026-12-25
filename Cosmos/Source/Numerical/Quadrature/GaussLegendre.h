//------------------------------------------------------------------------------
/// \file GaussLegendre.h
/// \brief The integral of a smooth function from n values, exact for a
///   polynomial of degree 2 n - 1.
///
/// The nodes are the zeros of the Legendre polynomial P_n, found by Newton's
/// method from cos(pi (k - 1/4) / (n + 1/2)). With
/// D = (1 - x^2) P_n' = n (P_{n-1} - x P_n) the step is P_n (1 - x^2) / D and
/// the weight 2 (1 - x^2) / D^2.
///
/// Derivation: documents/derivations/NumericalFoundations.md, section 8.
/// Rust twin: cosmos_numerical::quadrature::gauss_legendre.
//------------------------------------------------------------------------------
#ifndef NUMERICAL_QUADRATURE_GAUSS_LEGENDRE_H
#define NUMERICAL_QUADRATURE_GAUSS_LEGENDRE_H

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace Numerical
{
namespace Quadrature
{

/// Four are the most needed. More means that a zero rounds to 1.
inline constexpr int maximum_newton_steps {10};

template <std::floating_point Field = double>
class GaussLegendreRule
{
  public:

    /// \param count The number of nodes. Building the rule costs O(count^2).
    /// \throws std::invalid_argument if count is 0.
    /// \throws std::runtime_error if a zero of P_n cannot be told from 1 or
    ///   from its neighbour in this precision.
    explicit GaussLegendreRule(const std::size_t count):
      nodes_(count, static_cast<Field>(0)),
      weights_(count, static_cast<Field>(0))
    {
      if (count == 0)
      {
        throw std::invalid_argument("GaussLegendreRule: no nodes");
      }
      // The k-th largest zero and its mirror image.
      Field before {static_cast<Field>(1)};
      for (std::size_t k {1}; k <= count / 2; ++k)
      {
        const Field x {zero_of_legendre(count, k)};
        if (!(x > static_cast<Field>(0) && x < before))
        {
          throw_no_such_rule(count, k);
        }
        before = x;
        const Field weight {weight_at(count, x)};
        nodes_[count - k] = x;
        nodes_[k - 1] = -x;
        weights_[count - k] = weight;
        weights_[k - 1] = weight;
      }
      if (count % 2 == 1)
      {
        weights_[count / 2] = weight_at(count, static_cast<Field>(0));
      }
    }

    /// Ascending, inside (-1, 1).
    const std::vector<Field>& nodes() const
    {
      return nodes_;
    }

    /// Positive, with the sum 2.
    const std::vector<Field>& weights() const
    {
      return weights_;
    }

    /// The integral of f from lower to upper, in the unit of f times that of x.
    /// Negative intervals change the sign. Limits that are not finite give NaN.
    template <typename Function>
    requires std::invocable<Function&, Field>
    Field integrate(
      Function&& f,
      const Field lower,
      const Field upper) const
    {
      if (!std::isfinite(lower) || !std::isfinite(upper))
      {
        return std::numeric_limits<Field>::quiet_NaN();
      }
      const Field half {static_cast<Field>(1) / static_cast<Field>(2)};
      const Field centre {half * lower + half * upper};
      const Field half_width {half * upper - half * lower};
      Field sum {static_cast<Field>(0)};
      for (std::size_t k {0}; k < nodes_.size(); ++k)
      {
        sum += weights_[k] *
          static_cast<Field>(f(centre + half_width * nodes_[k]));
      }
      return half_width * sum;
    }

  private:

    /// P_n and D = (1 - x^2) P_n' at x.
    struct Legendre
    {
      Field value;
      Field scaled_derivative;
    };

    static Legendre legendre(const std::size_t n, const Field x)
    {
      const Field one {static_cast<Field>(1)};
      Field previous {one};
      Field current {x};
      for (std::size_t degree {1}; degree < n; ++degree)
      {
        const Field j {static_cast<Field>(degree)};
        const Field next {
          ((j + j + one) * x * current - j * previous) / (j + one)};
        previous = current;
        current = next;
      }
      return Legendre {
        current,
        static_cast<Field>(n) * (previous - x * current)};
    }

    /// 1 - x^2, without the loss of digits next to the ends.
    static Field distance_to_ends(const Field x)
    {
      const Field one {static_cast<Field>(1)};
      return (one - x) * (one + x);
    }

    static Field zero_of_legendre(const std::size_t n, const std::size_t k)
    {
      const Field quarter {static_cast<Field>(1) / static_cast<Field>(4)};
      const Field half {static_cast<Field>(1) / static_cast<Field>(2)};
      const Field epsilon {std::numeric_limits<Field>::epsilon()};
      const Field half_turns {
        (static_cast<Field>(k) - quarter) / (static_cast<Field>(n) + half)};
      Field x {std::cos(std::numbers::pi_v<Field> * half_turns)};
      for (int step {0}; step < maximum_newton_steps; ++step)
      {
        const Legendre at {legendre(n, x)};
        const Field distance {distance_to_ends(x)};
        const Field change {at.value * distance / at.scaled_derivative};
        x -= change;
        if (std::abs(change) <= std::sqrt(epsilon) * distance ||
          std::abs(change) <= epsilon)
        {
          return x;
        }
      }
      throw_no_such_rule(n, k);
    }

    [[noreturn]] static void throw_no_such_rule(
      const std::size_t n,
      const std::size_t k)
    {
      throw std::runtime_error(
        "GaussLegendreRule: zero " + std::to_string(k) + " of " +
        std::to_string(n) + " does not exist in this precision");
    }

    static Field weight_at(const std::size_t n, const Field x)
    {
      const Field d {legendre(n, x).scaled_derivative};
      return static_cast<Field>(2) * distance_to_ends(x) / (d * d);
    }

    std::vector<Field> nodes_;
    std::vector<Field> weights_;
};

/// The integral of f from lower to upper with count nodes. To integrate more
/// than one function keep a GaussLegendreRule.
/// \throws std::invalid_argument if count is 0 or a limit is not finite.
template <std::floating_point Field, typename Function>
requires std::invocable<Function&, Field>
Field integrate(
  Function&& f,
  const Field lower,
  const Field upper,
  const std::size_t count)
{
  if (!std::isfinite(lower) || !std::isfinite(upper))
  {
    throw std::invalid_argument("integrate: a limit is not finite");
  }
  return GaussLegendreRule<Field> {count}.integrate(f, lower, upper);
}

} // namespace Quadrature
} // namespace Numerical

#endif // NUMERICAL_QUADRATURE_GAUSS_LEGENDRE_H
