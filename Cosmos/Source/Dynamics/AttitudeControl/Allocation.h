//------------------------------------------------------------------------------
/// \file Allocation.h
/// \brief Control allocation: the gimbal angles of a cluster of engines that
///   make a demanded torque about the centre of mass.
///
/// Weighted least squares in the small-angle limit, in closed form, with limits
/// that keep pitch and yaw before roll, then corrected against the exact
/// torque. Engines may be gimbaled, fixed or failed.
///
/// Derivation: documents/derivations/ThrustVectorControl.md, section 7. Sutton,
/// section 18.2, p. 683, describes the two motions that come out: all nozzles
/// in parallel for pitch and yaw, and tangentially for roll.
///
/// Rust twin: cosmos_dynamics::attitude_control, allocation.rs.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_ATTITUDE_CONTROL_ALLOCATION_H
#define DYNAMICS_ATTITUDE_CONTROL_ALLOCATION_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Dynamics/Gimbal/ClampSymmetric.h"
#include "Dynamics/Gimbal/ThrustWrench.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace Dynamics
{
namespace AttitudeControl
{

/// The largest number of engines of a cluster. Super Heavy has 33.
inline constexpr int ENGINE_CAPACITY {40};

/// The largest number of corrections of the small-angle solution against the
/// exact torque, (7.11).
inline constexpr int CORRECTION_SWEEPS {4};

/// The spacing of the numbers of a type at one. A constant and not a call:
/// device code may read a constexpr scalar, but std::numeric_limits is a host
/// function to nvcc.
template <std::floating_point Field>
inline constexpr Field MACHINE_EPSILON {std::numeric_limits<Field>::epsilon()};

/// Where an engine is mounted and how it can turn.
template <std::floating_point Field = double>
struct EngineMount
{
  /// The point where the thrust acts, body components, m.
  Algebra::FixedSize::Vector3<Field> gimbal_point;
  /// The largest deflection in pitch and in yaw, rad. Zero for an engine that
  /// does not turn.
  Field angle_limit;
  /// The deflections of an engine that does not turn, rad. Ignored if
  /// angle_limit is positive.
  Gimbal::GimbalAngles<Field> fixed_angles;

  /// An engine that turns by up to angle_limit, rad, on each axis.
  COSMOS_HOST_DEVICE static EngineMount gimbaled(
    const Algebra::FixedSize::Vector3<Field>& gimbal_point,
    const Field angle_limit)
  {
    return EngineMount {
      gimbal_point, angle_limit, Gimbal::GimbalAngles<Field>::zero()};
  }

  /// An engine with constant deflections: a fixed or a canted one, or one whose
  /// actuator is stuck.
  COSMOS_HOST_DEVICE static EngineMount fixed(
    const Algebra::FixedSize::Vector3<Field>& gimbal_point,
    const Gimbal::GimbalAngles<Field>& fixed_angles)
  {
    return EngineMount {gimbal_point, static_cast<Field>(0), fixed_angles};
  }

  COSMOS_HOST_DEVICE bool is_gimbaled() const
  {
    return angle_limit > static_cast<Field>(0);
  }
};

/// The commanded deflections of all engines and the torque they make.
template <std::floating_point Field = double>
struct Allocation
{
  /// rad. Those of a fixed engine are its fixed ones; entries past the last
  /// engine are zero.
  Gimbal::GimbalAngles<Field> angles[ENGINE_CAPACITY];
  /// The exact torque about the centre of mass at these deflections, N m, body
  /// components. Compare it with the demand to see what the limits took away.
  Algebra::FixedSize::Vector3<Field> torque;
};

/// The engines of a vehicle, in a fixed order. The members are public only so
/// that the type is an aggregate, which a kernel can take by value: build one
/// with make(), which checks them.
template <std::floating_point Field = double>
struct EngineCluster
{
  EngineMount<Field> mounts_[ENGINE_CAPACITY];
  int engine_count_;

  /// Host only. The engines in the order of `mounts`. Throws
  /// std::invalid_argument for no engine or more than ENGINE_CAPACITY, and for
  /// a mount that with_engine() refuses.
  static EngineCluster make(const std::span<const EngineMount<Field>> mounts)
  {
    if (mounts.empty() ||
      mounts.size() > static_cast<std::size_t>(ENGINE_CAPACITY))
    {
      throw std::invalid_argument(
        "A cluster needs between one engine and ENGINE_CAPACITY engines");
    }
    EngineCluster cluster {};
    cluster.engine_count_ = static_cast<int>(mounts.size());
    for (int i {0}; i < cluster.engine_count_; ++i)
    {
      cluster = cluster.with_engine(i, mounts[static_cast<std::size_t>(i)]);
    }
    return cluster;
  }

  /// Host only. The same cluster with another mount at `index`; for example a
  /// fixed one where an actuator has stuck. Throws std::invalid_argument for an
  /// index without engine, a gimbal point that is not finite, an angle limit
  /// outside [0, pi/2) and a fixed angle outside (-pi/2, pi/2).
  EngineCluster with_engine(
    const int index,
    const EngineMount<Field>& mount) const
  {
    if (index < 0 || index >= engine_count_)
    {
      throw std::invalid_argument("There is no engine with this index");
    }
    for (int i {0}; i < 3; ++i)
    {
      if (!std::isfinite(mount.gimbal_point[i]))
      {
        throw std::invalid_argument("A gimbal point must be finite");
      }
    }
    const Field right_angle {
      std::numbers::pi_v<Field> / static_cast<Field>(2)};
    if (!(mount.angle_limit >= static_cast<Field>(0) &&
      mount.angle_limit < right_angle &&
      std::fabs(mount.fixed_angles.pitch) < right_angle &&
      std::fabs(mount.fixed_angles.yaw) < right_angle))
    {
      throw std::invalid_argument(
        "The angles of an engine must be within a right angle");
    }
    EngineCluster changed {*this};
    changed.mounts_[index] = mount;
    return changed;
  }

  COSMOS_HOST_DEVICE int engine_count() const
  {
    return engine_count_;
  }

  /// The mounts in use are the first engine_count() entries.
  COSMOS_HOST_DEVICE const EngineMount<Field>* mounts() const
  {
    return mounts_;
  }

  /// The force of all running engines, N, and its torque about `reference` (m),
  /// N m, exact, (7.10). `thrusts` in N; an engine whose thrust is not greater
  /// than zero does not run.
  ///
  /// `angles`, rad, holds the deflection of every engine from the body axis, of
  /// the fixed ones too: allocate() fills it that way, and on a flexible
  /// vehicle the rotation of the structure at the mount is added to all of
  /// them. The fixed angles of the mounts are not read here.
  COSMOS_HOST_DEVICE Gimbal::ThrustWrench<Field> wrench(
    const Field (&thrusts)[ENGINE_CAPACITY],
    const Gimbal::GimbalAngles<Field> (&angles)[ENGINE_CAPACITY],
    const Algebra::FixedSize::Vector3<Field>& reference) const
  {
    using namespace Algebra::FixedSize;
    Gimbal::ThrustWrench<Field> total {
      zero_vector<Field>(), zero_vector<Field>()};
    for (int i {0}; i < engine_count_; ++i)
    {
      if (thrusts[i] > static_cast<Field>(0))
      {
        const Gimbal::ThrustWrench<Field> one {Gimbal::thrust_wrench(
          thrusts[i], angles[i], mounts_[i].gimbal_point, reference)};
        total.force = add(total.force, one.force);
        total.torque = add(total.torque, one.torque);
      }
    }
    return total;
  }

  /// The deflections that make `demanded_torque`, N m, body components, about
  /// `center_of_mass`, m, with the present `thrusts`, N.
  ///
  /// Pitch and yaw come first; roll gets what the limits leave. An engine whose
  /// thrust is not greater than zero has failed: it is not counted on, and
  /// turns with its neighbours.
  COSMOS_HOST_DEVICE Allocation<Field> allocate(
    const Field (&thrusts)[ENGINE_CAPACITY],
    const Algebra::FixedSize::Vector3<Field>& center_of_mass,
    const Algebra::FixedSize::Vector3<Field>& demanded_torque) const
  {
    using namespace Algebra::FixedSize;
    const Leverage lever {leverage(thrusts, center_of_mass)};
    const Vector3<Field> centered_torque {
      wrench(thrusts, centered_angles().angles, center_of_mass).torque};
    Vector3<Field> target {demanded_torque};
    LimitedSolution best {
      small_angle_solution(lever, subtract(target, centered_torque))};
    Vector3<Field> torque {
      wrench(thrusts, best.angles, center_of_mass).torque};
    Vector3<Field> residual {subtract(demanded_torque, torque)};
    for (int sweep {0}; sweep < CORRECTION_SWEEPS; ++sweep)
    {
      target = add(target, residual);
      const LimitedSolution candidate {
        small_angle_solution(lever, subtract(target, centered_torque))};
      const Vector3<Field> candidate_torque {
        wrench(thrusts, candidate.angles, center_of_mass).torque};
      const Vector3<Field> candidate_residual {
        subtract(demanded_torque, candidate_torque)};
      // Judge the sweep by the axes that no limit holds back: a shortfall in
      // roll must not keep pitch and yaw from being corrected.
      Vector3<Field> free_residual {residual};
      Vector3<Field> free_candidate_residual {candidate_residual};
      for (int axis {0}; axis < 3; ++axis)
      {
        if (best.is_limited[axis] || candidate.is_limited[axis])
        {
          free_residual[axis] = static_cast<Field>(0);
          free_candidate_residual[axis] = static_cast<Field>(0);
        }
      }
      if (!(norm_squared(free_candidate_residual) <=
        norm_squared(free_residual)))
      {
        break;
      }
      best = candidate;
      torque = candidate_torque;
      residual = candidate_residual;
    }
    Allocation<Field> allocation {};
    for (int i {0}; i < engine_count_; ++i)
    {
      allocation.angles[i] = best.angles[i];
    }
    allocation.torque = torque;
    return allocation;
  }

  /// The largest torque, N m, about the roll, pitch and yaw axes that turning
  /// the running engines adds to the torque of the centred cluster, each axis
  /// alone, in the small-angle limit.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> torque_authority(
    const Field (&thrusts)[ENGINE_CAPACITY],
    const Algebra::FixedSize::Vector3<Field>& center_of_mass) const
  {
    const Field zero {static_cast<Field>(0)};
    const Leverage lever {leverage(thrusts, center_of_mass)};
    const Field lateral {
      lever.lateral > zero ? lever.lateral / lever.longest_arm : zero};
    Field roll {zero};
    for (int k {0}; k < 2; ++k)
    {
      Field longest {zero};
      for (int i {0}; i < engine_count_; ++i)
      {
        if (lever.steers[i])
        {
          longest = larger(longest, std::fabs(lever.roll_arms[i][k]));
        }
      }
      if (longest > zero)
      {
        roll = roll + lever.roll[k] / longest;
      }
    }
    return Algebra::FixedSize::Vector3<Field> {{roll, lateral, lateral}};
  }

  /// The sums of (7.3) and (7.4), over the running gimbaled engines.
  struct Leverage
  {
    /// Whether an engine runs and can turn. Only such engines make torque and
    /// set limits.
    bool steers[ENGINE_CAPACITY];
    /// r_i, gimbal point minus centre of mass, m.
    Algebra::FixedSize::Vector3<Field> arms[ENGINE_CAPACITY];
    /// (y-hat_i, z-hat_i), the arms that make roll, m.
    Field roll_arms[ENGINE_CAPACITY][2];
    /// g_L; zero if the cluster cannot make pitch and yaw torque.
    Field lateral;
    /// (g_1, g_2).
    Field coupling[2];
    /// (S_y, S_z).
    Field roll[2];
    /// X, the largest |r_x|, m.
    Field longest_arm;
  };

  /// A small-angle solution, with the axes (roll, pitch, yaw) that fell short
  /// of their target.
  struct LimitedSolution
  {
    Gimbal::GimbalAngles<Field> angles[ENGINE_CAPACITY];
    bool is_limited[3];
  };

  struct AllAngles
  {
    Gimbal::GimbalAngles<Field> angles[ENGINE_CAPACITY];
  };

  struct RollShare
  {
    Field factors[2]; // (kappa_y, kappa_z)
    bool is_limited;
  };

  /// b if it is larger than a, otherwise a; a when b is NaN.
  COSMOS_HOST_DEVICE static Field larger(const Field a, const Field b)
  {
    return b > a ? b : a;
  }

  /// b if it is smaller than a, otherwise a; a when b is NaN.
  COSMOS_HOST_DEVICE static Field smaller(const Field a, const Field b)
  {
    return b < a ? b : a;
  }

  /// Gimbaled engines straight, fixed ones as they are.
  COSMOS_HOST_DEVICE AllAngles centered_angles() const
  {
    AllAngles centered {};
    for (int i {0}; i < engine_count_; ++i)
    {
      if (!mounts_[i].is_gimbaled())
      {
        centered.angles[i] = mounts_[i].fixed_angles;
      }
    }
    return centered;
  }

  /// (7.3) and (7.4).
  COSMOS_HOST_DEVICE Leverage leverage(
    const Field (&thrusts)[ENGINE_CAPACITY],
    const Algebra::FixedSize::Vector3<Field>& center_of_mass) const
  {
    using namespace Algebra::FixedSize;
    const Field zero {static_cast<Field>(0)};
    Leverage lever {};
    Field size {zero};
    for (int i {0}; i < engine_count_; ++i)
    {
      const Vector3<Field> r {
        subtract(mounts_[i].gimbal_point, center_of_mass)};
      lever.arms[i] = r;
      lever.steers[i] = mounts_[i].is_gimbaled() && thrusts[i] > zero;
      if (lever.steers[i])
      {
        const Field c {thrusts[i] * mounts_[i].angle_limit};
        size = size + c * norm_squared(r);
        lever.lateral = lever.lateral + c * r[0] * r[0];
        lever.coupling[0] = lever.coupling[0] - c * r[0] * r[1];
        lever.coupling[1] = lever.coupling[1] - c * r[0] * r[2];
        lever.longest_arm = larger(lever.longest_arm, std::fabs(r[0]));
      }
    }
    // A cluster whose arms are, in the mean, below sqrt(epsilon) of their
    // distance from the centre of mass has round-off there, not leverage.
    const Field smallest {MACHINE_EPSILON<Field> * size};
    if (!(lever.lateral > smallest))
    {
      lever.lateral = zero;
      lever.coupling[0] = zero;
      lever.coupling[1] = zero;
    }
    for (int k {0}; k < 2; ++k)
    {
      const Field ratio {
        lever.lateral > zero ? lever.coupling[k] / lever.lateral : zero};
      Field sum {zero};
      for (int i {0}; i < engine_count_; ++i)
      {
        const Field arm {lever.arms[i][k + 1] + lever.arms[i][0] * ratio};
        lever.roll_arms[i][k] = arm;
        if (lever.steers[i])
        {
          sum = sum + thrusts[i] * mounts_[i].angle_limit * arm * arm;
        }
      }
      if (sum > smallest)
      {
        lever.roll[k] = sum;
      }
      else
      {
        for (int i {0}; i < engine_count_; ++i)
        {
          lever.roll_arms[i][k] = zero;
        }
      }
    }
    return lever;
  }

  /// Sections 7.2 and 7.3: the deflections whose small-angle torque differs
  /// from that of the centred cluster by `target`, as far as the limits allow.
  COSMOS_HOST_DEVICE LimitedSolution small_angle_solution(
    const Leverage& lever,
    const Algebra::FixedSize::Vector3<Field>& target) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    LimitedSolution solution {};

    // Pitch and yaw, each to its own limit: mu_y and mu_z of (7.5).
    Field lateral[2] {zero, zero};
    for (int k {0}; k < 2; ++k)
    {
      if (lever.lateral > zero)
      {
        const Field largest {one / lever.longest_arm};
        const Field needed {target[k + 1] / lever.lateral};
        solution.is_limited[k + 1] = std::fabs(needed) > largest;
        lateral[k] = Gimbal::clamp_symmetric(needed, largest);
      }
      else
      {
        solution.is_limited[k + 1] = true;
      }
    }

    // Roll, in the room that is left.
    const Field remainder {target[0] -
      (lever.coupling[0] * lateral[0] + lever.coupling[1] * lateral[1])};
    const Field sign {remainder < zero ? -one : one};
    const Field demand {std::fabs(remainder)};
    Field room[2] {zero, zero};
    for (int k {0}; k < 2; ++k)
    {
      if (!(lever.roll[k] > zero))
      {
        continue;
      }
      // No direction ever needs more than to make all the roll by itself.
      room[k] = demand / lever.roll[k];
      for (int i {0}; i < engine_count_; ++i)
      {
        const Field arm {sign * lever.roll_arms[i][k]};
        // An engine whose own arm is round-off sets no limit; the clamp below
        // is enough for it.
        const Field smallest {MACHINE_EPSILON<Field> *
          Algebra::FixedSize::norm_squared(lever.arms[i])};
        if (lever.steers[i] && arm * arm > smallest)
        {
          const Field used {lever.arms[i][0] * lateral[k]};
          const Field free {arm > zero ? one + used : one - used};
          room[k] = smaller(room[k], larger(free, zero) / std::fabs(arm));
        }
      }
    }
    const RollShare share {share_roll(demand, lever.roll, room)};
    solution.is_limited[0] = share.is_limited;

    // (7.7), and the clamp that catches round-off and failed engines.
    for (int i {0}; i < engine_count_; ++i)
    {
      if (!mounts_[i].is_gimbaled())
      {
        solution.angles[i] = mounts_[i].fixed_angles;
        continue;
      }
      const Field fraction_pitch {lever.arms[i][0] * lateral[0] -
        sign * share.factors[0] * lever.roll_arms[i][0]};
      const Field fraction_yaw {lever.arms[i][0] * lateral[1] -
        sign * share.factors[1] * lever.roll_arms[i][1]};
      solution.angles[i].pitch =
        mounts_[i].angle_limit * Gimbal::clamp_symmetric(fraction_pitch, one);
      solution.angles[i].yaw =
        mounts_[i].angle_limit * Gimbal::clamp_symmetric(fraction_yaw, one);
    }
    return solution;
  }

  /// (7.9): how much of the roll torque `demand` the pitch and the yaw
  /// deflections make, and whether they fall short of it.
  ///
  /// Both get the same factor, the least-squares one, unless one runs out of
  /// `room`; then the other takes over what it can.
  COSMOS_HOST_DEVICE static RollShare share_roll(
    const Field demand,
    const Field (&roll)[2],
    const Field (&room)[2])
  {
    const Field zero {static_cast<Field>(0)};
    if (!(roll[0] + roll[1] > zero))
    {
      return RollShare {{zero, zero}, true};
    }
    const Field equal {demand / (roll[0] + roll[1])};
    for (int k {0}; k < 2; ++k)
    {
      if (roll[k] > zero && room[k] < equal)
      {
        const int other {1 - k};
        RollShare share {{zero, zero}, true};
        share.factors[k] = room[k];
        if (roll[other] > zero)
        {
          const Field needed {(demand - room[k] * roll[k]) / roll[other]};
          share.factors[other] = smaller(needed, room[other]);
          share.is_limited = room[other] < needed;
        }
        return share;
      }
    }
    return RollShare {{equal, equal}, false};
  }
};

static_assert(std::is_trivially_copyable_v<EngineMount<double>>);
static_assert(std::is_aggregate_v<EngineMount<double>>);
static_assert(std::is_trivially_copyable_v<Allocation<double>>);
static_assert(std::is_aggregate_v<Allocation<double>>);
static_assert(std::is_trivially_copyable_v<EngineCluster<double>>);
static_assert(std::is_aggregate_v<EngineCluster<double>>);

} // namespace AttitudeControl
} // namespace Dynamics

#endif // DYNAMICS_ATTITUDE_CONTROL_ALLOCATION_H
