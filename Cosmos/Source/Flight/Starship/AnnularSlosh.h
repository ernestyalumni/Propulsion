//------------------------------------------------------------------------------
/// \file AnnularSlosh.h
/// \brief Lateral slosh in the ring of liquid between two upright cylinders:
///   the booster's oxygen around the methane tube.
///
/// Dynamics::PropellantSlosh knows tanks without a tube. In a ring the first
/// wave is longer, so it is slower: by 9 % for a tube of a third of the
/// diameter.
///
/// Derivation: documents/derivations/StarshipConfiguration.md, section 6.2.
/// Rust twin: cosmos_flight::starship::annular_slosh.
//------------------------------------------------------------------------------
#ifndef FLIGHT_STARSHIP_ANNULAR_SLOSH_H
#define FLIGHT_STARSHIP_ANNULAR_SLOSH_H

#include "Flight/Starship/StarshipError.h"
#include "Numerical/LinearAlgebra/DenseMatrix.h"
#include "Numerical/LinearAlgebra/SymmetricEigen.h"
#include "Numerical/Quadrature/GaussLegendre.h"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <stdexcept>

namespace Flight
{
namespace Starship
{

/// Terms of the Ritz series for the radial shape, equation (6.3). Fourteen give
/// the root to 2e-12 for a tube of a third of the tank, 6e-6 for one of 9 %,
/// and at worst 1.5e-4 for one of 2 % (against SciPy's Bessel functions).
inline constexpr std::size_t ANNULAR_SLOSH_TERMS {14};
/// Nodes that integrate the products of the terms, equation (6.4).
inline constexpr std::size_t ANNULAR_SLOSH_NODES {28};

/// The first wave across a ring of liquid.
template <std::floating_point Field = double>
struct AnnularSlosh
{
  /// kappa, 1/m.
  Field wave_number;
  /// Slosh mass of infinitely deep liquid over its density, m^3.
  Field deep_volume;

  /// From the radii in m. An inner radius of zero is a plain cylinder.
  /// \throws StarshipException.
  static AnnularSlosh make(const Field inner_radius, const Field outer_radius)
  {
    using Numerical::LinearAlgebra::DenseMatrix;
    constexpr std::size_t TERMS {ANNULAR_SLOSH_TERMS};
    const Field zero {static_cast<Field>(0)};
    const Field two {static_cast<Field>(2)};
    if (!(inner_radius >= zero) || !(inner_radius < outer_radius) ||
      !std::isfinite(outer_radius))
    {
      throw StarshipException {StarshipError::InvalidTankData};
    }
    const Numerical::Quadrature::GaussLegendreRule<Field> rule {
      ANNULAR_SLOSH_NODES};
    const Field half_width {
      (outer_radius - inner_radius) / (two * outer_radius)};
    const Field middle {(outer_radius + inner_radius) / (two * outer_radius)};

    // Terms f_k = r P_k(t), r = middle + half_width t, in units of the outer
    // radius. The weak form (6.2) has the integrand r f'^2 + f^2 / r, and
    // f / r is the polynomial alone.
    auto stiffness = DenseMatrix<Field>::zeros(TERMS, TERMS);
    auto mass = DenseMatrix<Field>::zeros(TERMS, TERMS);
    std::array<Field, TERMS> moment {};
    for (std::size_t node {0}; node < rule.nodes().size(); ++node)
    {
      const Field t {rule.nodes()[node]};
      const Field r {middle + half_width * t};
      const Field w {half_width * rule.weights()[node]};
      std::array<Field, TERMS> values;
      std::array<Field, TERMS> slopes;
      legendre(t, values, slopes);
      std::array<Field, TERMS> term;
      std::array<Field, TERMS> term_slope;
      for (std::size_t k {0}; k < TERMS; ++k)
      {
        term[k] = r * values[k];
        term_slope[k] = values[k] + r * slopes[k] / half_width;
      }
      for (std::size_t i {0}; i < TERMS; ++i)
      {
        moment[i] += w * r * r * term[i];
        for (std::size_t j {0}; j < TERMS; ++j)
        {
          stiffness.add_to(i, j, w * r *
            (term_slope[i] * term_slope[j] + values[i] * values[j]));
          mass.add_to(i, j, w * r * term[i] * term[j]);
        }
      }
    }
    const auto modes = decomposed(stiffness, mass);
    const Field root {std::sqrt(modes.values[0])};
    // The eigenvectors have unit mass, so the integral of f^2 r is one.
    Field participation {zero};
    for (std::size_t k {0}; k < TERMS; ++k)
    {
      participation += modes.vectors.get(k, 0) * moment[k];
    }
    if (!(root > zero) || !std::isfinite(root))
    {
      throw StarshipException {StarshipError::NoSloshMode};
    }
    const Field cube {outer_radius * outer_radius * outer_radius};
    return AnnularSlosh {
      root / outer_radius,
      std::numbers::pi_v<Field> * cube * root * participation * participation};
  }

  /// omega^2 / a, 1/m, over a flat bottom under `depth` m of liquid, equation
  /// (6.5).
  Field frequency_squared_per_acceleration(const Field depth) const
  {
    return wave_number * std::tanh(wave_number * depth);
  }

  /// Slosh mass over density, m^3, equation (6.6).
  Field volume(const Field depth) const
  {
    return deep_volume * std::tanh(wave_number * depth);
  }

  /// Of the slosh mass over the bottom, m, equation (6.7).
  Field height(const Field depth) const
  {
    const Field two {static_cast<Field>(2)};
    return depth - two / wave_number * std::tanh(wave_number * depth / two);
  }

  private:

    static auto decomposed(
      const Numerical::LinearAlgebra::DenseMatrix<Field>& stiffness,
      const Numerical::LinearAlgebra::DenseMatrix<Field>& mass)
    {
      try
      {
        return Numerical::LinearAlgebra::
          generalized_symmetric_eigen_decomposition(stiffness, mass);
      }
      catch (const std::exception&)
      {
        throw StarshipException {StarshipError::NoSloshMode};
      }
    }

    /// P_k(t) and its derivative.
    static void legendre(
      const Field t,
      std::array<Field, ANNULAR_SLOSH_TERMS>& values,
      std::array<Field, ANNULAR_SLOSH_TERMS>& slopes)
    {
      const Field one {static_cast<Field>(1)};
      values[0] = one;
      values[1] = t;
      slopes[0] = static_cast<Field>(0);
      slopes[1] = one;
      for (std::size_t k {2}; k < ANNULAR_SLOSH_TERMS; ++k)
      {
        const Field degree {static_cast<Field>(k)};
        const Field odd {static_cast<Field>(2 * k - 1)};
        values[k] =
          (odd * t * values[k - 1] - (degree - one) * values[k - 2]) / degree;
        slopes[k] = slopes[k - 2] + odd * values[k - 1];
      }
    }
};

} // namespace Starship
} // namespace Flight

#endif // FLIGHT_STARSHIP_ANNULAR_SLOSH_H
