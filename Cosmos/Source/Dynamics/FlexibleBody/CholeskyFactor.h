//------------------------------------------------------------------------------
/// \file CholeskyFactor.h
/// \brief A = L L^T for a small symmetric positive definite matrix, on the host
///   and in CUDA kernels.
///
/// Derivation: documents/derivations/CholeskyFactorization.md, sections 2
/// and 3.
/// The pivot of column j is the Schur complement a_jj - sum_{k<j} l_jk^2. A
/// matrix is positive definite exactly when every pivot is positive, so the
/// factorization is also the test.
///
/// Only the lower triangle is read. Rust twin:
/// cosmos_numerical::linear_algebra::cholesky.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_FLEXIBLE_BODY_CHOLESKY_FACTOR_H
#define DYNAMICS_FLEXIBLE_BODY_CHOLESKY_FACTOR_H

#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Dynamics
{
namespace FlexibleBody
{

template <std::floating_point Field, int SIZE>
requires (SIZE >= 1)
struct CholeskyFactor
{
  /// L, with zeros above the diagonal.
  Field lower[SIZE][SIZE];

  /// False when a pivot is not positive or not finite. `result` is then partly
  /// written and means nothing.
  [[nodiscard]] COSMOS_HOST_DEVICE static bool factorize(
    const Field (&a)[SIZE][SIZE],
    CholeskyFactor& result)
  {
    for (int i {0}; i < SIZE; ++i)
    {
      for (int j {0}; j < SIZE; ++j)
      {
        result.lower[i][j] = static_cast<Field>(0);
      }
    }
    for (int j {0}; j < SIZE; ++j)
    {
      Field pivot {a[j][j]};
      for (int k {0}; k < j; ++k)
      {
        pivot -= result.lower[j][k] * result.lower[j][k];
      }
      if (!(pivot > static_cast<Field>(0)) || !std::isfinite(pivot))
      {
        return false;
      }
      const Field diagonal {std::sqrt(pivot)};
      result.lower[j][j] = diagonal;
      for (int i {j + 1}; i < SIZE; ++i)
      {
        Field entry {a[i][j]};
        for (int k {0}; k < j; ++k)
        {
          entry -= result.lower[i][k] * result.lower[j][k];
        }
        result.lower[i][j] = entry / diagonal;
      }
    }
    return true;
  }

  /// L y = b by forward substitution. y may be b.
  COSMOS_HOST_DEVICE void solve_lower(
    const Field (&b)[SIZE],
    Field (&y)[SIZE]) const
  {
    for (int i {0}; i < SIZE; ++i)
    {
      Field sum {b[i]};
      for (int k {0}; k < i; ++k)
      {
        sum -= lower[i][k] * y[k];
      }
      y[i] = sum / lower[i][i];
    }
  }

  /// L^T x = y by back substitution. x may be y.
  COSMOS_HOST_DEVICE void solve_upper(
    const Field (&y)[SIZE],
    Field (&x)[SIZE]) const
  {
    for (int i {SIZE - 1}; i >= 0; --i)
    {
      Field sum {y[i]};
      for (int k {i + 1}; k < SIZE; ++k)
      {
        sum -= lower[k][i] * x[k];
      }
      x[i] = sum / lower[i][i];
    }
  }
};

static_assert(std::is_trivially_copyable_v<CholeskyFactor<double, 6>>);
static_assert(std::is_aggregate_v<CholeskyFactor<double, 6>>);

} // namespace FlexibleBody
} // namespace Dynamics

#endif // DYNAMICS_FLEXIBLE_BODY_CHOLESKY_FACTOR_H
