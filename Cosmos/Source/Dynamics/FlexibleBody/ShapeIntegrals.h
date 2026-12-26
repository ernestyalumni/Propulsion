//------------------------------------------------------------------------------
/// \file ShapeIntegrals.h
/// \brief The sums over particles that the equations of motion are made of.
///
/// Derivation: documents/derivations/FlexibleBodySixDegreesOfFreedom.md,
/// section 4. With <a, b> = (a . b) 1 - (a b^T + b a^T) / 2, every inertia term
/// is a sum of m <., .>, because the inertia of a unit mass at p is <p, p>:
///
///   J0 = sum m <rho, rho>,  J1_i = 2 sum m <rho, Phi_i>,
///   J2_ij = sum m <Phi_i, Phi_j>.                                      (11)
///
/// Every integral is linear in the masses. So the sets of two fill levels blend
/// into the set of any level between them, the rate of a drain is a set with
/// mass rates in place of masses, and stages, tanks and payload add.
///
/// Rust twin: cosmos_dynamics::flexible_body::shape_integrals.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_FLEXIBLE_BODY_SHAPE_INTEGRALS_H
#define DYNAMICS_FLEXIBLE_BODY_SHAPE_INTEGRALS_H

#include "Dynamics/FlexibleBody/Particle.h"

#include <concepts>
#include <type_traits>

namespace Dynamics
{
namespace FlexibleBody
{

/// <a, b> = (a . b) 1 - (a b^T + b a^T) / 2, symmetric in a and b.
///
/// A diagonal entry is the sum of the two products that are left of a . b.
/// Subtracting the third would cost a slender vehicle its roll inertia: of a
/// mass 1 cm off the axis and 60 m along it single precision keeps one digit.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Matrix3<Field> inertia_form(
  const Vector3<Field>& a,
  const Vector3<Field>& b)
{
  const Field half {static_cast<Field>(1) / static_cast<Field>(2)};
  Matrix3<Field> form;
  for (int row {0}; row < 3; ++row)
  {
    const int next {(row + 1) % 3};
    const int last {(row + 2) % 3};
    form[row][row] = a[next] * b[next] + a[last] * b[last];
    form[row][next] = -half * (a[row] * b[next] + b[row] * a[next]);
    form[row][last] = -half * (a[row] * b[last] + b[row] * a[last]);
  }
  return form;
}

/// a + factor b, entry by entry.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Matrix3<Field> matrix_add_scaled(
  const Matrix3<Field>& a,
  const Field factor,
  const Matrix3<Field>& b)
{
  return Matrix3<Field> {{
    add_scaled(a[0], factor, b[0]),
    add_scaled(a[1], factor, b[1]),
    add_scaled(a[2], factor, b[2])}};
}

/// The integrals that depend on the shape, at one shape. The others,
/// translation_coupling, gyroscopic_coupling and modal_mass, are constant and
/// stay in ShapeIntegrals.
template <std::floating_point Field, int N>
requires (N >= 1)
struct DeformedIntegrals
{
  /// m, kg.
  Field mass;
  /// s = sum m p, kg m.
  Vector3<Field> first_moment;
  /// J about O, kg m^2.
  Matrix3<Field> inertia;
  /// dJ/d eta_i, kg m^2/[eta_i].
  Matrix3<Field> inertia_derivative[N];
  /// H_i = sum m p x Phi_i, kg m^2/[eta_i].
  Vector3<Field> rotation_coupling[N];

  /// s/m, m from O.
  COSMOS_HOST_DEVICE Vector3<Field> center_of_mass() const
  {
    return Vector3<Field> {{
      first_moment[0] / mass,
      first_moment[1] / mass,
      first_moment[2] / mass}};
  }
};

/// Sums over the particles: rho is an undeformed position, Phi_i a mode shape,
/// m a mass. The same type holds rates of change of these sums, with mass rates
/// in place of masses.
template <std::floating_point Field, int N>
requires (N >= 1)
struct ShapeIntegrals
{
  /// sum m, kg.
  Field mass;
  /// s0 = sum m rho, kg m.
  Vector3<Field> first_moment;
  /// J0 = sum m (|rho|^2 1 - rho rho^T) about O, kg m^2.
  Matrix3<Field> inertia;
  /// J1_i, the part of the inertia linear in eta_i, kg m^2/[eta_i].
  Matrix3<Field> inertia_linear[N];
  /// J2_ij, the part quadratic in eta, kg m^2/([eta_i][eta_j]).
  Matrix3<Field> inertia_quadratic[N][N];
  /// S_i = sum m Phi_i, kg m/[eta_i].
  Vector3<Field> translation_coupling[N];
  /// H0_i = sum m rho x Phi_i, kg m^2/[eta_i].
  Vector3<Field> rotation_coupling[N];
  /// G_ij = sum m Phi_i x Phi_j = -G_ji, kg m^2/([eta_i][eta_j]).
  Vector3<Field> gyroscopic_coupling[N][N];
  /// M_ij = sum m Phi_i . Phi_j, kg m^2/([eta_i][eta_j]).
  Field modal_mass[N][N];

  COSMOS_HOST_DEVICE static ShapeIntegrals zero()
  {
    ShapeIntegrals integrals;
    integrals.mass = static_cast<Field>(0);
    integrals.first_moment = Algebra::FixedSize::zero_vector<Field>();
    integrals.inertia = Algebra::FixedSize::zero_matrix<Field>();
    for (int i {0}; i < N; ++i)
    {
      integrals.inertia_linear[i] = Algebra::FixedSize::zero_matrix<Field>();
      integrals.translation_coupling[i] =
        Algebra::FixedSize::zero_vector<Field>();
      integrals.rotation_coupling[i] =
        Algebra::FixedSize::zero_vector<Field>();
      for (int j {0}; j < N; ++j)
      {
        integrals.inertia_quadratic[i][j] =
          Algebra::FixedSize::zero_matrix<Field>();
        integrals.gyroscopic_coupling[i][j] =
          Algebra::FixedSize::zero_vector<Field>();
        integrals.modal_mass[i][j] = static_cast<Field>(0);
      }
    }
    return integrals;
  }

  /// The sums over particles[0] ... particles[count - 1].
  COSMOS_HOST_DEVICE static ShapeIntegrals from_particles(
    const MassParticle<Field, N>* const particles,
    const int count)
  {
    ShapeIntegrals integrals {zero()};
    for (int k {0}; k < count; ++k)
    {
      integrals.add_particle(particles[k]);
    }
    return integrals;
  }

  COSMOS_HOST_DEVICE void add_particle(const MassParticle<Field, N>& particle)
  {
    using Algebra::FixedSize::add_scaled;

    const Field m {particle.mass};
    const Vector3<Field>& rho {particle.position};
    const Field two {static_cast<Field>(2)};
    mass += m;
    first_moment = add_scaled(first_moment, m, rho);
    inertia = matrix_add_scaled(inertia, m, inertia_form(rho, rho));
    for (int i {0}; i < N; ++i)
    {
      const Vector3<Field>& phi_i {particle.mode_shapes[i]};
      inertia_linear[i] = matrix_add_scaled(
        inertia_linear[i], two * m, inertia_form(rho, phi_i));
      translation_coupling[i] = add_scaled(translation_coupling[i], m, phi_i);
      rotation_coupling[i] =
        add_scaled(rotation_coupling[i], m, cross(rho, phi_i));
      for (int j {0}; j < N; ++j)
      {
        const Vector3<Field>& phi_j {particle.mode_shapes[j]};
        inertia_quadratic[i][j] = matrix_add_scaled(
          inertia_quadratic[i][j], m, inertia_form(phi_i, phi_j));
        gyroscopic_coupling[i][j] =
          add_scaled(gyroscopic_coupling[i][j], m, cross(phi_i, phi_j));
        modal_mass[i][j] += m * dot(phi_i, phi_j);
      }
    }
  }

  /// this + other: two parts of one vehicle, with one origin and one basis.
  COSMOS_HOST_DEVICE ShapeIntegrals add(const ShapeIntegrals& other) const
  {
    return add_scaled(static_cast<Field>(1), other);
  }

  /// this + factor other.
  COSMOS_HOST_DEVICE ShapeIntegrals add_scaled(
    const Field factor,
    const ShapeIntegrals& other) const
  {
    ShapeIntegrals sum;
    sum.mass = mass + factor * other.mass;
    sum.first_moment = Algebra::FixedSize::add_scaled(
      first_moment, factor, other.first_moment);
    sum.inertia = matrix_add_scaled(inertia, factor, other.inertia);
    for (int i {0}; i < N; ++i)
    {
      sum.inertia_linear[i] = matrix_add_scaled(
        inertia_linear[i], factor, other.inertia_linear[i]);
      sum.translation_coupling[i] = Algebra::FixedSize::add_scaled(
        translation_coupling[i], factor, other.translation_coupling[i]);
      sum.rotation_coupling[i] = Algebra::FixedSize::add_scaled(
        rotation_coupling[i], factor, other.rotation_coupling[i]);
      for (int j {0}; j < N; ++j)
      {
        sum.inertia_quadratic[i][j] = matrix_add_scaled(
          inertia_quadratic[i][j], factor, other.inertia_quadratic[i][j]);
        sum.gyroscopic_coupling[i][j] = Algebra::FixedSize::add_scaled(
          gyroscopic_coupling[i][j], factor, other.gyroscopic_coupling[i][j]);
        sum.modal_mass[i][j] =
          modal_mass[i][j] + factor * other.modal_mass[i][j];
      }
    }
    return sum;
  }

  /// factor this.
  COSMOS_HOST_DEVICE ShapeIntegrals scale(const Field factor) const
  {
    return zero().add_scaled(factor, *this);
  }

  /// (1 - fraction) this + fraction other. For two fill levels of a tank whose
  /// liquid slices keep their places this is exact, not an interpolation error.
  COSMOS_HOST_DEVICE ShapeIntegrals blend(
    const ShapeIntegrals& other,
    const Field fraction) const
  {
    return scale(static_cast<Field>(1) - fraction).add_scaled(fraction, other);
  }

  /// s = s0 + sum_i S_i eta_i, kg m.
  COSMOS_HOST_DEVICE Vector3<Field> first_moment_at(
    const Field (&generalized_displacement)[N]) const
  {
    return Algebra::FixedSize::add(
      first_moment,
      combination(translation_coupling, generalized_displacement));
  }

  /// The integrals at the shape eta. One pass over the pairs forms
  /// A_i = J1_i + sum_j J2_ij eta_j, which gives both J = J0 + sum_i eta_i A_i
  /// and dJ/d eta_i = 2 A_i - J1_i.
  COSMOS_HOST_DEVICE DeformedIntegrals<Field, N> at(
    const Field (&generalized_displacement)[N]) const
  {
    const Field two {static_cast<Field>(2)};
    DeformedIntegrals<Field, N> deformed;
    deformed.mass = mass;
    deformed.first_moment = first_moment_at(generalized_displacement);
    deformed.inertia = inertia;
    for (int i {0}; i < N; ++i)
    {
      Matrix3<Field> partial {inertia_linear[i]};
      deformed.rotation_coupling[i] = rotation_coupling[i];
      for (int j {0}; j < N; ++j)
      {
        partial = matrix_add_scaled(
          partial, generalized_displacement[j], inertia_quadratic[i][j]);
        // H_i = H0_i + sum_j G_ji eta_j
        deformed.rotation_coupling[i] = Algebra::FixedSize::add_scaled(
          deformed.rotation_coupling[i],
          generalized_displacement[j],
          gyroscopic_coupling[j][i]);
      }
      deformed.inertia = matrix_add_scaled(
        deformed.inertia, generalized_displacement[i], partial);
      for (int row {0}; row < 3; ++row)
      {
        for (int column {0}; column < 3; ++column)
        {
          deformed.inertia_derivative[i][row][column] =
            two * partial[row][column] - inertia_linear[i][row][column];
        }
      }
    }
    return deformed;
  }
};

static_assert(std::is_trivially_copyable_v<ShapeIntegrals<double, 3>>);
static_assert(std::is_aggregate_v<ShapeIntegrals<double, 3>>);
static_assert(std::is_trivially_copyable_v<DeformedIntegrals<double, 3>>);
static_assert(std::is_aggregate_v<DeformedIntegrals<double, 3>>);

} // namespace FlexibleBody
} // namespace Dynamics

#endif // DYNAMICS_FLEXIBLE_BODY_SHAPE_INTEGRALS_H
