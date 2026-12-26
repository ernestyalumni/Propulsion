//------------------------------------------------------------------------------
/// \file ElasticModes.h
/// \brief The eigenproblems K q = lambda M q and K q = f K_N q of a structure
///   that may be free to move as a rigid body.
///
/// The rigid motions are known, so they are taken out before the solver runs.
/// Every elastic motion is q = q_c + R alpha with q_c zero in the values that
/// would let the structure move without strain, and orthogonality to R gives
///
///   W_c q_c = mu K_c q_c,  W = M - (M R)(M R)^T,  mu = 1 / lambda.      (38)
///
/// K_c is positive definite, so it takes the place of the mass matrix in the
/// solver, and the largest mu, which are the accurate ones, are the lowest
/// frequencies.
///
/// Derivation: documents/derivations/FreeFreeBeamModes.md, sections 6, 7.4 and
/// 9.3.
/// Rust twin: cosmos_dynamics::structural_modes::elastic_modes.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_STRUCTURAL_MODES_ELASTIC_MODES_H
#define DYNAMICS_STRUCTURAL_MODES_ELASTIC_MODES_H

#include "Dynamics/StructuralModes/StructuralModesError.h"
#include "Numerical/LinearAlgebra/DenseMatrix.h"
#include "Numerical/LinearAlgebra/SymmetricEigen.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <exception>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace Dynamics
{
namespace StructuralModes
{

/// Largest relative error of lambda or of a load factor that rounding may have
/// caused, by the estimate (49). A frequency then keeps three digits.
inline constexpr double LARGEST_ROUND_OFF {1.0e-3};

namespace Details
{

template <std::floating_point Field>
using DenseMatrix = Numerical::LinearAlgebra::DenseMatrix<Field>;

/// The lowest modes that strain the structure.
template <std::floating_point Field>
struct ElasticModes
{
  /// Ascending, rad/s.
  std::vector<Field> angular_frequencies;
  /// One vector of assembled values for each mode, of unit modal mass.
  std::vector<std::vector<Field>> shapes;
};

template <std::floating_point Field>
Field dot(const std::vector<Field>& a, const std::vector<Field>& b)
{
  Field sum {static_cast<Field>(0)};
  for (std::size_t i {0}; i < a.size(); ++i)
  {
    sum += a[i] * b[i];
  }
  return sum;
}

/// a <- a + factor b.
template <std::floating_point Field>
void add_multiple(
  std::vector<Field>& a,
  const Field factor,
  const std::vector<Field>& b)
{
  for (std::size_t i {0}; i < a.size(); ++i)
  {
    a[i] += factor * b[i];
  }
}

template <std::floating_point Field>
void scale_by(std::vector<Field>& a, const Field factor)
{
  for (Field& value : a)
  {
    value *= factor;
  }
}

/// Turn a shape so that its first value above sqrt(epsilon) times the largest
/// is positive: note, section 8.
template <std::floating_point Field>
void fix_sign(std::vector<Field>& shape)
{
  Field largest {static_cast<Field>(0)};
  for (const Field value : shape)
  {
    largest = std::max(largest, std::abs(value));
  }
  const Field threshold {
    std::sqrt(std::numeric_limits<Field>::epsilon()) * largest};
  for (const Field value : shape)
  {
    if (std::abs(value) > threshold)
    {
      if (value < static_cast<Field>(0))
      {
        scale_by(shape, -static_cast<Field>(1));
      }
      return;
    }
  }
}

/// W_c q_c = mu K_c q_c in the values that are kept, and what rounding may have
/// done to its solution.
template <std::floating_point Field>
class ReducedProblem
{
  public:

    /// \param stiffness K, singular for the rigid motions.
    /// \param load The matrix M of the inertia, or K_N of the compression.
    /// \param images Vectors g_k with W = load - sum_k sign g_k g_k^T.
    /// \param sign +1, or -1 for a free beam in net tension.
    /// \param kept The values that are neither held nor suppressed.
    /// \throws StructuralModesException.
    ReducedProblem(
      const DenseMatrix<Field>& stiffness,
      const DenseMatrix<Field>& load,
      const std::vector<std::vector<Field>>& images,
      const Field sign,
      const std::vector<std::size_t>& kept):
      stiffness_{DenseMatrix<Field>::zeros(kept.size(), kept.size())},
      load_{stiffness_},
      size_of_load_{stiffness_},
      kept_{kept}
    {
      for (std::size_t i {0}; i < kept.size(); ++i)
      {
        for (std::size_t j {0}; j < kept.size(); ++j)
        {
          Field removed {static_cast<Field>(0)};
          Field size {std::abs(load.get(kept[i], kept[j]))};
          for (const std::vector<Field>& image : images)
          {
            const Field product {image[kept[i]] * image[kept[j]]};
            removed += product;
            size += std::abs(product);
          }
          stiffness_.set(i, j, stiffness.get(kept[i], kept[j]));
          load_.set(i, j, load.get(kept[i], kept[j]) - sign * removed);
          size_of_load_.set(i, j, size);
        }
      }
      solve();
    }

    /// The number of values that are kept.
    std::size_t size() const
    {
      return kept_.size();
    }

    /// The i-th largest mu.
    Field value(const std::size_t i) const
    {
      return values_[size() - 1 - i];
    }

    /// max |mu|.
    Field largest_magnitude() const
    {
      return std::max(std::abs(values_.front()), std::abs(values_.back()));
    }

    /// Whether mu_i stands out of the solver's own error, epsilon n max |mu|.
    bool is_resolved(const std::size_t i) const
    {
      return value(i) > std::numeric_limits<Field>::epsilon() *
        static_cast<Field>(size()) * largest_magnitude();
    }

    /// q_c of mu_i with q_c^T K_c q_c = 1, in all values of the structure.
    std::vector<Field> shape(
      const std::size_t i,
      const std::size_t value_count) const
    {
      std::vector<Field> result(value_count, static_cast<Field>(0));
      for (std::size_t j {0}; j < size(); ++j)
      {
        result[kept_[j]] = vectors_.get(j, size() - 1 - i);
      }
      return result;
    }

    /// Equation (49).
    Field round_off(const std::size_t i) const
    {
      Field sum {static_cast<Field>(0)};
      const std::size_t column {size() - 1 - i};
      for (std::size_t j {0}; j < size(); ++j)
      {
        for (std::size_t k {0}; k < size(); ++k)
        {
          const Field product {
            vectors_.get(j, column) * vectors_.get(k, column)};
          const Field elastic {product * stiffness_.get(j, k)};
          const Field inertial {product * size_of_load_.get(j, k) / value(i)};
          sum += elastic * elastic + inertial * inertial;
        }
      }
      return std::numeric_limits<Field>::epsilon() * std::sqrt(sum);
    }

    bool is_lost(const std::size_t i) const
    {
      return !(round_off(i) <= static_cast<Field>(LARGEST_ROUND_OFF));
    }

    /// \throws StructuralModesException if (49) exceeds LARGEST_ROUND_OFF.
    void check_round_off(const std::size_t i) const
    {
      if (is_lost(i))
      {
        throw StructuralModesException {StructuralModesError::LostToRoundOff};
      }
    }

  private:

    void solve()
    {
      try
      {
        auto solution =
          Numerical::LinearAlgebra::generalized_symmetric_eigen_decomposition(
            load_, stiffness_);
        values_ = std::move(solution.values);
        vectors_ = std::move(solution.vectors);
      }
      catch (const Numerical::LinearAlgebra::MassNotPositiveDefinite<Field>&)
      {
        throw StructuralModesException {
          StructuralModesError::StiffnessNotPositiveDefinite};
      }
      catch (const std::exception&)
      {
        throw StructuralModesException {
          StructuralModesError::EigenvaluesNotFound};
      }
    }

    DenseMatrix<Field> stiffness_;
    DenseMatrix<Field> load_;
    DenseMatrix<Field> size_of_load_;
    std::vector<std::size_t> kept_;
    std::vector<Field> values_;
    DenseMatrix<Field> vectors_ {DenseMatrix<Field>::zeros(0, 0)};
};

/// The values that are neither held by the ends nor suppressed.
inline std::vector<std::size_t> values_kept(
  const std::size_t count,
  const std::vector<std::size_t>& left_out)
{
  std::vector<std::size_t> kept;
  for (std::size_t i {0}; i < count; ++i)
  {
    if (std::find(left_out.begin(), left_out.end(), i) == left_out.end())
    {
      kept.push_back(i);
    }
  }
  return kept;
}

/// The lowest modes with strain.
/// \param rigid Motions with K r = 0 that the ends allow, not yet normalized.
/// \param left_out Values held by the ends, and as many more as there are rigid
///   motions, whose suppression leaves no rigid motion.
/// \throws StructuralModesException.
template <std::floating_point Field>
ElasticModes<Field> elastic_modes(
  const DenseMatrix<Field>& stiffness,
  const DenseMatrix<Field>& mass,
  std::vector<std::vector<Field>> rigid,
  const std::vector<std::size_t>& left_out,
  const std::size_t count)
{
  const Field one {static_cast<Field>(1)};
  const std::vector<std::size_t> kept {
    values_kept(stiffness.rows(), left_out)};
  if (count > kept.size())
  {
    throw StructuralModesException {StructuralModesError::TooManyModes};
  }
  ElasticModes<Field> result;
  if (count == 0)
  {
    return result;
  }

  // Gram-Schmidt in the inner product of the mass, twice against rounding.
  std::vector<std::vector<Field>> images;
  for (std::size_t k {0}; k < rigid.size(); ++k)
  {
    for (int pass {0}; pass < 2; ++pass)
    {
      for (std::size_t j {0}; j < k; ++j)
      {
        add_multiple(rigid[k], -dot(images[j], rigid[k]), rigid[j]);
      }
      const Field square {dot(rigid[k], mass.multiply_vector(rigid[k]))};
      if (!(square > static_cast<Field>(0)))
      {
        // Nothing has inertia, for example a shaft with J = 0.
        throw StructuralModesException {StructuralModesError::TooManyModes};
      }
      scale_by(rigid[k], one / std::sqrt(square));
    }
    images.push_back(mass.multiply_vector(rigid[k]));
  }

  const ReducedProblem<Field> problem {stiffness, mass, images, one, kept};
  for (std::size_t i {0}; i < count; ++i)
  {
    if (!problem.is_resolved(i))
    {
      throw StructuralModesException {StructuralModesError::TooManyModes};
    }
    problem.check_round_off(i);
    std::vector<Field> shape {problem.shape(i, stiffness.rows())};
    // Once for (36), and once more for its rounding.
    for (int pass {0}; pass < 2; ++pass)
    {
      for (std::size_t k {0}; k < rigid.size(); ++k)
      {
        add_multiple(shape, -dot(images[k], shape), rigid[k]);
      }
    }
    // This is 1 / sqrt(mu) up to rounding, which it leaves out.
    const Field modal_mass {dot(shape, mass.multiply_vector(shape))};
    scale_by(shape, one / std::sqrt(modal_mass));
    fix_sign(shape);
    result.angular_frequencies.push_back(one / std::sqrt(problem.value(i)));
    result.shapes.push_back(std::move(shape));
  }
  return result;
}

/// The smallest f > 0 with K q = f K_N q for a q that is not a rigid motion,
/// equation (44); nothing if the load never bends the beam.
/// \param rotation The rigid rotation that the ends allow, or empty. The rigid
///   translation is in the null space of both matrices and needs no care.
/// \param left_out As in elastic_modes.
/// \throws StructuralModesException.
template <std::floating_point Field>
std::optional<Field> smallest_load_factor(
  const DenseMatrix<Field>& stiffness,
  const DenseMatrix<Field>& load,
  const std::vector<Field>& rotation,
  const std::vector<std::size_t>& left_out)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  if (!(load.maximum_absolute_entry() > zero))
  {
    return std::nullopt;
  }
  std::vector<std::vector<Field>> images;
  Field sign {one};
  if (!rotation.empty())
  {
    std::vector<Field> image {load.multiply_vector(rotation)};
    const Field net {dot(rotation, image)};
    Field size {zero};
    for (std::size_t i {0}; i < image.size(); ++i)
    {
      size += std::abs(rotation[i] * image[i]);
    }
    if (!(std::abs(net) >
      std::numeric_limits<Field>::epsilon() *
        static_cast<Field>(image.size()) * size))
    {
      throw StructuralModesException {
        StructuralModesError::LoadWithoutNetCompression};
    }
    sign = net > zero ? one : -one;
    scale_by(image, one / std::sqrt(std::abs(net)));
    images.push_back(std::move(image));
  }
  const ReducedProblem<Field> problem {
    stiffness, load, images, sign, values_kept(stiffness.rows(), left_out)};
  // What is lost and small is rounding, in a beam that is pulled: note, section
  // 9.3.
  if (!problem.is_resolved(0) ||
    (problem.is_lost(0) &&
      problem.value(0) < std::sqrt(std::numeric_limits<Field>::epsilon()) *
        problem.largest_magnitude()))
  {
    return std::nullopt;
  }
  problem.check_round_off(0);
  return one / problem.value(0);
}

} // namespace Details
} // namespace StructuralModes
} // namespace Dynamics

#endif // DYNAMICS_STRUCTURAL_MODES_ELASTIC_MODES_H
