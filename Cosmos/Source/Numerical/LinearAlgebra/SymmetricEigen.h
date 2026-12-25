//------------------------------------------------------------------------------
/// \file SymmetricEigen.h
/// \brief Eigenvalues and eigenvectors of a symmetric matrix by Jacobi's
///   rotations, and the vibration problem K phi = lambda M phi.
///
/// A rotation in the plane (p, q) that makes a_pq zero has, with
/// theta = (a_qq - a_pp) / (2 a_pq),
///   t = sgn(theta) / (|theta| + sqrt(theta^2 + 1)),   the tangent of its angle,
/// and each one lowers the sum of squares off the diagonal by 2 a_pq^2.
///
/// The vibration problem is reduced with M = L L^T to C y = lambda y for
/// C = L^-1 K L^-T, and phi = L^-T y. Then phi_i^T M phi_j = delta_ij, and K may
/// be semidefinite: rigid-body modes come out with the others.
///
/// What a caller has to know:
///   - A rigid-body eigenvalue is a number of either sign of the order
///     eps lambda_max, not zero. Set it to zero, or drop the mode, before
///     taking a root.
///   - Of a repeated eigenvalue only the space of its vectors is determined.
///   - Sign: the first component above sqrt(eps) times the largest is positive.
///     This is fixed column by column, so the determinant of the vectors may be
///     -1. Negate one column before using them as a rotation.
///
/// Derivation: documents/derivations/NumericalFoundations.md, section 4.
/// Rust twin: cosmos_numerical::linear_algebra::symmetric_eigen.
//------------------------------------------------------------------------------
#ifndef NUMERICAL_LINEAR_ALGEBRA_SYMMETRIC_EIGEN_H
#define NUMERICAL_LINEAR_ALGEBRA_SYMMETRIC_EIGEN_H

#include "Numerical/LinearAlgebra/CholeskyFactorization.h"
#include "Numerical/LinearAlgebra/DenseMatrix.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace Numerical
{
namespace LinearAlgebra
{

/// Enough for the classical order of rotations up to a million rows. For the
/// cyclic order used here it is a guard; 17 is the most seen.
inline constexpr int maximum_sweeps {100};

template <std::floating_point Field = double>
struct SymmetricEigenDecomposition
{
  /// Ascending.
  std::vector<Field> values;
  /// Column i belongs to values[i].
  DenseMatrix<Field> vectors;
  /// Passes over all pairs, the last one without a rotation included.
  int sweeps;
};

/// The mass matrix gives some motion no kinetic energy. A coordinate without
/// mass has to be eliminated statically first.
template <std::floating_point Field = double>
class MassNotPositiveDefinite : public std::invalid_argument
{
  public:

    explicit MassNotPositiveDefinite(const NotPositiveDefinite<Field>& pivot):
      std::invalid_argument{
        "generalized_symmetric_eigen_decomposition: the pivot of the mass "
        "matrix at " + std::to_string(pivot.pivot_index) + " is " +
        std::to_string(pivot.pivot_value)},
      pivot_{pivot}
    {}

    const NotPositiveDefinite<Field>& pivot() const
    {
      return pivot_;
    }

  private:

    NotPositiveDefinite<Field> pivot_;
};

namespace Details
{

/// Round-off is of relative size eps and a mistake of relative size 1; the
/// square root of eps separates them (note, section 2).
template <std::floating_point Field>
Field square_root_of_epsilon()
{
  return std::sqrt(std::numeric_limits<Field>::epsilon());
}

[[noreturn]] inline void throw_not_symmetric(
  const std::string& name,
  const std::size_t row,
  const std::size_t column)
{
  throw std::invalid_argument(
    name + " is not symmetric in row " + std::to_string(row) + ", column " +
    std::to_string(column));
}

/// (A + A^T) / 2 of a matrix that is symmetric up to round-off.
/// \throws std::invalid_argument if it is not.
template <std::floating_point Field>
DenseMatrix<Field> symmetric_part(
  const DenseMatrix<Field>& a,
  const std::string& name)
{
  const Field half {static_cast<Field>(1) / static_cast<Field>(2)};
  const Field tolerance {
    square_root_of_epsilon<Field>() * a.maximum_absolute_entry()};
  DenseMatrix<Field> result {a};
  for (std::size_t i {0}; i < a.rows(); ++i)
  {
    for (std::size_t j {i + 1}; j < a.columns(); ++j)
    {
      if (!(std::abs(a.get(i, j) - a.get(j, i)) <= tolerance))
      {
        throw_not_symmetric(name, i, j);
      }
      const Field average {half * a.get(i, j) + half * a.get(j, i)};
      result.set(i, j, average);
      result.set(j, i, average);
    }
  }
  return result;
}

/// (x_p, x_q) <- (c x_p - s x_q, s x_p + c x_q) with tau = s / (1 + c), written
/// as old value plus correction.
template <std::floating_point Field>
void rotate_pair(Field& x_p, Field& x_q, const Field s, const Field tau)
{
  const Field old_p {x_p};
  const Field old_q {x_q};
  x_p = old_p - s * (old_q + tau * old_p);
  x_q = old_q + s * (old_p - tau * old_q);
}

/// A <- G^T A G and V <- V G for the rotation in the plane (p, q) after which
/// a_pq is zero.
template <std::floating_point Field>
void eliminate(
  DenseMatrix<Field>& a,
  DenseMatrix<Field>& vectors,
  const std::size_t p,
  const std::size_t q)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Field half {one / static_cast<Field>(2)};
  const Field a_pq {a.get(p, q)};
  // The halves first: the difference of two large numbers of opposite sign
  // would overflow.
  const Field theta {(half * a.get(q, q) - half * a.get(p, p)) / a_pq};
  const Field size {
    one / (std::abs(theta) + std::sqrt(theta * theta + one))};
  const Field t {theta < zero ? -size : size};
  const Field c {one / std::sqrt(t * t + one)};
  const Field s {t * c};
  const Field tau {s / (one + c)};

  a.set(p, p, a.get(p, p) - t * a_pq);
  a.set(q, q, a.get(q, q) + t * a_pq);
  a.set(p, q, zero);
  a.set(q, p, zero);
  for (std::size_t r {0}; r < a.rows(); ++r)
  {
    if (r != p && r != q)
    {
      Field a_rp {a.get(r, p)};
      Field a_rq {a.get(r, q)};
      rotate_pair(a_rp, a_rq, s, tau);
      a.set(r, p, a_rp);
      a.set(p, r, a_rp);
      a.set(r, q, a_rq);
      a.set(q, r, a_rq);
    }
    Field v_rp {vectors.get(r, p)};
    Field v_rq {vectors.get(r, q)};
    rotate_pair(v_rp, v_rq, s, tau);
    vectors.set(r, p, v_rp);
    vectors.set(r, q, v_rq);
  }
}

/// Eigenvalues in ascending order with their vectors, signs as they come.
/// \param a Exactly symmetric and finite.
/// \throws std::runtime_error if the rotations do not end, or an eigenvalue is
///   larger than the largest number.
template <std::floating_point Field>
SymmetricEigenDecomposition<Field> jacobi(DenseMatrix<Field> a)
{
  const std::size_t n {a.rows()};
  const Field threshold {
    std::numeric_limits<Field>::epsilon() * a.maximum_absolute_entry()};
  DenseMatrix<Field> vectors {DenseMatrix<Field>::identity(n)};
  int sweeps {0};
  bool rotated {true};
  while (rotated)
  {
    if (sweeps == maximum_sweeps)
    {
      throw std::runtime_error("symmetric_eigen: the sweeps did not converge");
    }
    rotated = false;
    ++sweeps;
    for (std::size_t p {0}; p + 1 < n; ++p)
    {
      for (std::size_t q {p + 1}; q < n; ++q)
      {
        // Not "<= threshold: skip", so that a NaN goes on to the limit above.
        if (!(std::abs(a.get(p, q)) <= threshold))
        {
          eliminate(a, vectors, p, q);
          rotated = true;
        }
      }
    }
  }

  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), std::size_t {0});
  for (const std::size_t i : order)
  {
    if (!std::isfinite(a.get(i, i)))
    {
      throw std::runtime_error("symmetric_eigen: an eigenvalue overflows");
    }
  }
  std::stable_sort(
    order.begin(),
    order.end(),
    [&a](const std::size_t i, const std::size_t j)
    {
      return a.get(i, i) < a.get(j, j);
    });
  SymmetricEigenDecomposition<Field> result {
    std::vector<Field>(n, static_cast<Field>(0)),
    DenseMatrix<Field>::zeros(n, n),
    sweeps};
  for (std::size_t k {0}; k < n; ++k)
  {
    result.values[k] = a.get(order[k], order[k]);
    for (std::size_t i {0}; i < n; ++i)
    {
      result.vectors.set(i, k, vectors.get(i, order[k]));
    }
  }
  return result;
}

/// Turn each column so that its first component above sqrt(eps) times its
/// largest is positive. "Largest component positive" would fail for an
/// antisymmetric mode, whose two largest differ only in round-off.
template <std::floating_point Field>
void fix_signs(DenseMatrix<Field>& vectors)
{
  for (std::size_t j {0}; j < vectors.columns(); ++j)
  {
    Field largest {static_cast<Field>(0)};
    for (std::size_t i {0}; i < vectors.rows(); ++i)
    {
      largest = std::max(largest, std::abs(vectors.get(i, j)));
    }
    const Field threshold {square_root_of_epsilon<Field>() * largest};
    std::size_t first {0};
    while (first + 1 < vectors.rows() &&
      !(std::abs(vectors.get(first, j)) > threshold))
    {
      ++first;
    }
    if (vectors.get(first, j) < static_cast<Field>(0))
    {
      for (std::size_t i {0}; i < vectors.rows(); ++i)
      {
        vectors.set(i, j, -vectors.get(i, j));
      }
    }
  }
}

/// The factor L of the mass matrix.
/// \throws std::invalid_argument if it is not symmetric. The scale of entry
///   (i, j) is sqrt(m_ii m_jj), which has its unit.
/// \throws MassNotPositiveDefinite with the first pivot that is not positive.
template <std::floating_point Field>
DenseMatrix<Field> mass_factor(const DenseMatrix<Field>& mass)
{
  const std::size_t n {mass.rows()};
  // The recurrence below reads one triangle and would not notice the other.
  for (std::size_t i {0}; i < n; ++i)
  {
    for (std::size_t j {i + 1}; j < n; ++j)
    {
      const Field scale {
        std::sqrt(std::abs(mass.get(i, i))) *
          std::sqrt(std::abs(mass.get(j, j)))};
      if (!(std::abs(mass.get(i, j) - mass.get(j, i)) <=
        square_root_of_epsilon<Field>() * scale))
      {
        throw_not_symmetric("The mass matrix", i, j);
      }
    }
  }

  DenseMatrix<Field> lower {DenseMatrix<Field>::zeros(n, n)};
  for (std::size_t j {0}; j < n; ++j)
  {
    Field diagonal {mass.get(j, j)};
    for (std::size_t k {0}; k < j; ++k)
    {
      diagonal -= lower.get(j, k) * lower.get(j, k);
    }
    if (!(diagonal > static_cast<Field>(0)) || !std::isfinite(diagonal))
    {
      throw MassNotPositiveDefinite<Field> {
        NotPositiveDefinite<Field> {static_cast<int>(j), diagonal}};
    }
    const Field pivot {std::sqrt(diagonal)};
    lower.set(j, j, pivot);
    for (std::size_t i {j + 1}; i < n; ++i)
    {
      Field off_diagonal {mass.get(i, j)};
      for (std::size_t k {0}; k < j; ++k)
      {
        off_diagonal -= lower.get(i, k) * lower.get(j, k);
      }
      lower.set(i, j, off_diagonal / pivot);
    }
  }
  return lower;
}

/// Solve L y = b.
template <std::floating_point Field>
std::vector<Field> solve_lower(
  const DenseMatrix<Field>& lower,
  std::vector<Field> b)
{
  for (std::size_t i {0}; i < b.size(); ++i)
  {
    Field sum {b[i]};
    for (std::size_t k {0}; k < i; ++k)
    {
      sum -= lower.get(i, k) * b[k];
    }
    b[i] = sum / lower.get(i, i);
  }
  return b;
}

/// Solve L^T x = y.
template <std::floating_point Field>
std::vector<Field> solve_upper(
  const DenseMatrix<Field>& lower,
  std::vector<Field> y)
{
  for (std::size_t i {y.size()}; i-- > 0;)
  {
    Field sum {y[i]};
    for (std::size_t k {i + 1}; k < y.size(); ++k)
    {
      sum -= lower.get(k, i) * y[k];
    }
    y[i] = sum / lower.get(i, i);
  }
  return y;
}

/// C = L^-1 K L^-T: solve L W = K by columns, then L C^T = W^T.
template <std::floating_point Field>
DenseMatrix<Field> reduced_stiffness(
  const DenseMatrix<Field>& lower,
  const DenseMatrix<Field>& stiffness)
{
  const std::size_t n {stiffness.rows()};
  DenseMatrix<Field> half_reduced {DenseMatrix<Field>::zeros(n, n)};
  for (std::size_t j {0}; j < n; ++j)
  {
    const std::vector<Field> column {solve_lower(lower, stiffness.column(j))};
    for (std::size_t i {0}; i < n; ++i)
    {
      half_reduced.set(i, j, column[i]);
    }
  }
  DenseMatrix<Field> reduced {DenseMatrix<Field>::zeros(n, n)};
  for (std::size_t i {0}; i < n; ++i)
  {
    const std::vector<Field> row {solve_lower(lower, half_reduced.row(i))};
    for (std::size_t j {0}; j < n; ++j)
    {
      reduced.set(i, j, row[j]);
    }
  }
  return reduced;
}

} // namespace Details

/// A v_i = values[i] v_i with orthonormal v_i in the columns of vectors.
/// \throws std::invalid_argument if a is empty, not square, not finite or not
///   symmetric.
/// \throws std::runtime_error if the rotations do not end or a value overflows.
template <std::floating_point Field>
SymmetricEigenDecomposition<Field> symmetric_eigen_decomposition(
  const DenseMatrix<Field>& a)
{
  check_square_and_finite(a, "symmetric_eigen_decomposition: the matrix");
  SymmetricEigenDecomposition<Field> result {
    Details::jacobi(Details::symmetric_part(a, "The matrix"))};
  Details::fix_signs(result.vectors);
  return result;
}

/// K phi_i = values[i] M phi_i with phi_i^T M phi_j = delta_ij.
/// \param stiffness K, symmetric, in N/m for displacements. It may be
///   semidefinite (rigid-body modes) or indefinite (beyond buckling).
/// \param mass M, symmetric and positive definite, in kg for displacements.
/// \return values in rad^2/s^2; vectors in 1/sqrt(kg) for displacements.
/// \throws std::invalid_argument as symmetric_eigen_decomposition, and if the
///   shapes differ.
/// \throws MassNotPositiveDefinite with the first pivot that is not positive.
/// \throws std::runtime_error if the rotations do not end or a value overflows.
template <std::floating_point Field>
SymmetricEigenDecomposition<Field> generalized_symmetric_eigen_decomposition(
  const DenseMatrix<Field>& stiffness,
  const DenseMatrix<Field>& mass)
{
  check_square_and_finite(
    stiffness,
    "generalized_symmetric_eigen_decomposition: the stiffness matrix");
  check_square_and_finite(
    mass,
    "generalized_symmetric_eigen_decomposition: the mass matrix");
  if (stiffness.rows() != mass.rows())
  {
    throw std::invalid_argument(
      "generalized_symmetric_eigen_decomposition: " +
      std::to_string(stiffness.rows()) + " coordinates in the stiffness and " +
      std::to_string(mass.rows()) + " in the mass matrix");
  }
  const DenseMatrix<Field> lower {Details::mass_factor(mass)};
  const DenseMatrix<Field> reduced {
    Details::reduced_stiffness(lower, stiffness)};
  check_square_and_finite(
    reduced,
    "generalized_symmetric_eigen_decomposition: the reduced stiffness");
  // Its entries share the unit of the eigenvalues, those of K do not.
  SymmetricEigenDecomposition<Field> result {
    Details::jacobi(Details::symmetric_part(reduced, "The stiffness matrix"))};
  for (std::size_t j {0}; j < result.values.size(); ++j)
  {
    const std::vector<Field> shape {
      Details::solve_upper(lower, result.vectors.column(j))};
    for (std::size_t i {0}; i < shape.size(); ++i)
    {
      result.vectors.set(i, j, shape[i]);
    }
  }
  Details::fix_signs(result.vectors);
  return result;
}

} // namespace LinearAlgebra
} // namespace Numerical

#endif // NUMERICAL_LINEAR_ALGEBRA_SYMMETRIC_EIGEN_H
