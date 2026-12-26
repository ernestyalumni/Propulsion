//------------------------------------------------------------------------------
/// \file Polynomial.h
/// \brief A polynomial with real coefficients and the number of its roots in
///   the right half plane, from the turn of its value along the imaginary axis.
///
/// Derivation: documents/derivations/PropellantFeedSystem.md, section 8.4.
/// Rust twin: cosmos_propulsion::liquid_engine::feed_system::polynomial.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_POLYNOMIAL_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_POLYNOMIAL_H

#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace FeedSystem
{

template <std::floating_point Field = double>
class Polynomial
{
  public:

    using Complex = std::complex<Field>;

    /// \param coefficients Of 1, s, s^2, ... Leading ones that are exactly zero
    ///   are dropped; none at all is the zero polynomial.
    explicit Polynomial(std::vector<Field> coefficients):
      coefficients_{std::move(coefficients)}
    {
      while (!coefficients_.empty() &&
        coefficients_.back() == static_cast<Field>(0))
      {
        coefficients_.pop_back();
      }
    }

    static Polynomial zero()
    {
      return Polynomial {std::vector<Field> {}};
    }

    static Polynomial constant(const Field value)
    {
      return Polynomial {std::vector<Field> {value}};
    }

    /// Ascending, the last one not zero.
    const std::vector<Field>& coefficients() const
    {
      return coefficients_;
    }

    /// Empty for the zero polynomial.
    std::optional<std::size_t> degree() const
    {
      return coefficients_.empty() ?
        std::nullopt :
        std::optional<std::size_t> {coefficients_.size() - 1};
    }

    Polynomial plus(const Polynomial& other) const
    {
      std::vector<Field> sum(
        std::max(coefficients_.size(), other.coefficients_.size()),
        static_cast<Field>(0));
      for (std::size_t k {0}; k < coefficients_.size(); ++k)
      {
        sum[k] += coefficients_[k];
      }
      for (std::size_t k {0}; k < other.coefficients_.size(); ++k)
      {
        sum[k] += other.coefficients_[k];
      }
      return Polynomial {std::move(sum)};
    }

    Polynomial minus(const Polynomial& other) const
    {
      return plus(other.scaled(static_cast<Field>(-1)));
    }

    Polynomial times(const Polynomial& other) const
    {
      if (coefficients_.empty() || other.coefficients_.empty())
      {
        return zero();
      }
      std::vector<Field> product(
        coefficients_.size() + other.coefficients_.size() - 1,
        static_cast<Field>(0));
      for (std::size_t i {0}; i < coefficients_.size(); ++i)
      {
        for (std::size_t j {0}; j < other.coefficients_.size(); ++j)
        {
          product[i + j] += coefficients_[i] * other.coefficients_[j];
        }
      }
      return Polynomial {std::move(product)};
    }

    Polynomial scaled(const Field factor) const
    {
      std::vector<Field> result {coefficients_};
      for (Field& coefficient : result)
      {
        coefficient *= factor;
      }
      return Polynomial {std::move(result)};
    }

    Polynomial derivative() const
    {
      std::vector<Field> result {};
      for (std::size_t k {1}; k < coefficients_.size(); ++k)
      {
        result.push_back(static_cast<Field>(k) * coefficients_[k]);
      }
      return Polynomial {std::move(result)};
    }

    Complex evaluate(const Complex s) const
    {
      Complex value {};
      for (std::size_t k {coefficients_.size()}; k-- > 0;)
      {
        value = value * s + coefficients_[k];
      }
      return value;
    }

    /// The sum of |c_k| d^k: the size of the terms at a distance from zero.
    Field magnitude(const Field distance) const
    {
      Field value {static_cast<Field>(0)};
      for (std::size_t k {coefficients_.size()}; k-- > 0;)
      {
        value = value * distance + std::abs(coefficients_[k]);
      }
      return value;
    }

    /// How many roots have a positive real part, (8.9). Empty if a root is so
    /// close to the imaginary axis that rounding hides its side, also for a
    /// root at zero.
    std::optional<std::size_t> right_half_plane_roots() const
    {
      if (coefficients_.empty() ||
        !(std::abs(coefficients_.front()) > static_cast<Field>(0)))
      {
        return std::nullopt;
      }
      std::vector<Field> reversed(coefficients_.rbegin(), coefficients_.rend());
      const std::optional<Field> inner {turn_to_one(*this)};
      const std::optional<Field> outer {
        turn_to_one(Polynomial {std::move(reversed)})};
      if (!inner || !outer)
      {
        return std::nullopt;
      }
      const Field half {static_cast<Field>(1.0 / 2.0)};
      const Field count {half * (static_cast<Field>(*degree()) -
        (*inner + *outer) / (half * std::numbers::pi_v<Field>))};
      const Field nearest {std::round(count)};
      if (!(std::abs(count - nearest) <=
        static_cast<Field>(count_tolerance)) ||
        nearest < static_cast<Field>(0))
      {
        return std::nullopt;
      }
      return static_cast<std::size_t>(nearest);
    }

  private:

    /// The count is an integer; rounding of the turns stays far below this.
    static constexpr double count_tolerance {0.01};

    /// The turn of the value on the way from 0 to i, rad. Every step is so
    /// short that Taylor's series bounds its turn by 30 degrees.
    static std::optional<Field> turn_to_one(const Polynomial& f)
    {
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Field rounding {
        static_cast<Field>(4) * static_cast<Field>(f.coefficients_.size()) *
        std::numeric_limits<Field>::epsilon()};
      Field at {static_cast<Field>(0)};
      Field turn {static_cast<Field>(0)};
      std::vector<Complex> taylor {f.taylor_at(Complex {})};
      while (true)
      {
        const Complex value {taylor.front()};
        const Field size {std::abs(value)};
        if (!(size > rounding * f.magnitude(at)))
        {
          return std::nullopt;
        }
        if (at >= one)
        {
          return turn;
        }
        Field step {two};
        for (std::size_t k {1}; k < taylor.size(); ++k)
        {
          const Field slope {std::abs(taylor[k])};
          if (slope > static_cast<Field>(0))
          {
            step = std::min(step, std::pow(
              size / (two * slope),
              one / static_cast<Field>(k)));
          }
        }
        const Field next {std::min(one, at + step / two)};
        if (!(next > at))
        {
          return std::nullopt;
        }
        taylor = f.taylor_at(Complex {static_cast<Field>(0), next});
        // Of the quotient, whose size is near one.
        turn += std::arg(taylor.front() / value);
        at = next;
      }
    }

    /// f(s + d) in powers of d, by repeated synthetic division.
    std::vector<Complex> taylor_at(const Complex s) const
    {
      std::vector<Complex> result(coefficients_.begin(), coefficients_.end());
      for (std::size_t first {0}; first + 1 < result.size(); ++first)
      {
        for (std::size_t k {result.size() - 1}; k-- > first;)
        {
          result[k] += s * result[k + 1];
        }
      }
      return result;
    }

    std::vector<Field> coefficients_;
};

} // namespace FeedSystem
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_POLYNOMIAL_H
