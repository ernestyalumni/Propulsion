//------------------------------------------------------------------------------
/// \file CholeskyFactorization.h
/// \brief A = L L^T for a symmetric positive definite N x N matrix, on the host
///   and in CUDA kernels.
///
/// Column by column,
///   l_jj = sqrt(a_jj - sum_{k<j} l_jk^2),
///   l_ij = (a_ij - sum_{k<j} l_ik l_jk) / l_jj   for i > j.
/// The number under the root is a pivot of A. It is positive for every j
/// exactly when A is positive definite, so the factorization is also the test.
/// Only the lower triangle of A is read: symmetry is the caller's promise.
///
/// A kernel cannot throw, so the outcome is part of the value. Ask
/// is_positive_definite() before using the factor. A caller who forgets gets
/// NaN from every solve, not a plausible number.
///
/// The solves write to a second array. It may be the same one: every entry is
/// read before it is overwritten.
///
/// Derivation: documents/derivations/CholeskyFactorization.md, sections 3 and 5;
/// the interface is section 9 of NumericalFoundations.md.
/// Rust twin: cosmos_numerical::linear_algebra::cholesky.
//------------------------------------------------------------------------------
#ifndef NUMERICAL_LINEAR_ALGEBRA_CHOLESKY_FACTORIZATION_H
#define NUMERICAL_LINEAR_ALGEBRA_CHOLESKY_FACTORIZATION_H

#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <limits>

namespace Numerical
{
namespace LinearAlgebra
{

namespace Details
{

/// A variable, because nvcc does not call numeric_limits in device code.
template <std::floating_point Field>
inline constexpr Field not_a_number {std::numeric_limits<Field>::quiet_NaN()};

} // namespace Details

/// The first pivot that is not positive or not finite.
template <std::floating_point Field = double>
struct NotPositiveDefinite
{
  int pivot_index;
  Field pivot_value;
};

template <std::floating_point Field, int N>
struct CholeskyFactorization
{
  static_assert(N > 0);

  /// The pivot index of a factorization that succeeded. No pivot has it.
  static constexpr int no_failed_pivot {-1};

  /// L, with zeros above the diagonal.
  Field lower[N][N];
  NotPositiveDefinite<Field> failure;

  COSMOS_HOST_DEVICE static CholeskyFactorization factorize(
    const Field (&a)[N][N])
  {
    const Field zero {static_cast<Field>(0)};
    CholeskyFactorization result {};
    for (int j {0}; j < N; ++j)
    {
      Field diagonal {a[j][j]};
      for (int k {0}; k < j; ++k)
      {
        diagonal -= result.lower[j][k] * result.lower[j][k];
      }
      if (!(diagonal > zero) || !std::isfinite(diagonal))
      {
        // Every solve divides by this entry, so nothing finite comes out.
        result.lower[j][j] = Details::not_a_number<Field>;
        result.failure.pivot_index = j;
        result.failure.pivot_value = diagonal;
        return result;
      }
      const Field pivot {std::sqrt(diagonal)};
      result.lower[j][j] = pivot;
      for (int i {j + 1}; i < N; ++i)
      {
        Field off_diagonal {a[i][j]};
        for (int k {0}; k < j; ++k)
        {
          off_diagonal -= result.lower[i][k] * result.lower[j][k];
        }
        result.lower[i][j] = off_diagonal / pivot;
      }
    }
    result.failure.pivot_index = no_failed_pivot;
    return result;
  }

  COSMOS_HOST_DEVICE bool is_positive_definite() const
  {
    return failure.pivot_index == no_failed_pivot;
  }

  /// Solve L y = b. This is also L^-1 b, the map that whitens a correlated
  /// vector: the Mahalanobis norm of b is |y|.
  COSMOS_HOST_DEVICE void solve_lower(const Field (&b)[N], Field (&y)[N]) const
  {
    for (int i {0}; i < N; ++i)
    {
      Field sum {b[i]};
      for (int k {0}; k < i; ++k)
      {
        sum -= lower[i][k] * y[k];
      }
      y[i] = sum / lower[i][i];
    }
  }

  /// Solve L^T x = y.
  COSMOS_HOST_DEVICE void solve_upper(const Field (&y)[N], Field (&x)[N]) const
  {
    for (int i {N - 1}; i >= 0; --i)
    {
      Field sum {y[i]};
      for (int k {i + 1}; k < N; ++k)
      {
        sum -= lower[k][i] * x[k];
      }
      x[i] = sum / lower[i][i];
    }
  }

  /// Solve A x = b.
  COSMOS_HOST_DEVICE void solve(const Field (&b)[N], Field (&x)[N]) const
  {
    solve_lower(b, x);
    solve_upper(x, x);
  }

  /// x = L z. If z has the covariance 1, x has the covariance A.
  COSMOS_HOST_DEVICE void transform(const Field (&z)[N], Field (&x)[N]) const
  {
    // From the last row up, because row i needs z_0 to z_i.
    for (int i {N - 1}; i >= 0; --i)
    {
      Field sum {static_cast<Field>(0)};
      for (int k {0}; k <= i; ++k)
      {
        sum += lower[i][k] * z[k];
      }
      x[i] = sum;
    }
  }

  /// log det A = 2 sum log l_jj, which cannot overflow where det A would.
  COSMOS_HOST_DEVICE Field log_determinant() const
  {
    Field sum {static_cast<Field>(0)};
    for (int j {0}; j < N; ++j)
    {
      sum += std::log(lower[j][j]);
    }
    return sum + sum;
  }

  /// a = L L^T, for tests and diagnostics.
  COSMOS_HOST_DEVICE void reconstruct(Field (&a)[N][N]) const
  {
    for (int i {0}; i < N; ++i)
    {
      for (int j {0}; j < N; ++j)
      {
        Field sum {static_cast<Field>(0)};
        for (int k {0}; k <= i && k <= j; ++k)
        {
          sum += lower[i][k] * lower[j][k];
        }
        a[i][j] = sum;
      }
    }
  }
};

} // namespace LinearAlgebra
} // namespace Numerical

#endif // NUMERICAL_LINEAR_ALGEBRA_CHOLESKY_FACTORIZATION_H
