//! Control allocation: the gimbal angles of a cluster of engines that make a
//! demanded torque about the centre of mass.
//!
//! Weighted least squares in the small-angle limit, in closed form, with limits
//! that keep pitch and yaw before roll, then corrected against the exact
//! torque. Engines may be gimbaled, fixed or failed.
//!
//! Derivation note, section 7. Sutton section 18.2 (p. 683) describes the
//! two motions that come out: all nozzles in parallel for pitch and yaw, and
//! tangentially for roll. C++ twin: `Dynamics/AttitudeControl/Allocation.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, norm_squared, subtract, zero_vector, Vector3,
};

use super::AttitudeControlError;
use crate::gimbal::{thrust_wrench, GimbalAngles, ThrustWrench};

/// The largest number of engines of a cluster. Super Heavy has 33.
pub const ENGINE_CAPACITY: usize = 40;

/// The largest number of corrections of the small-angle solution against the
/// exact torque, (7.11) of the note.
pub const CORRECTION_SWEEPS: usize = 4;

const ROLL: usize = 0;
const PITCH: usize = 1;
const YAW: usize = 2;

/// Where an engine is mounted and how it can turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineMount<T: RealField>
{
  /// The point where the thrust acts, body components, m.
  pub gimbal_point: Vector3<T>,
  /// The largest deflection in pitch and in yaw, rad. Zero for an engine that
  /// does not turn.
  pub angle_limit: T,
  /// The deflections of an engine that does not turn, rad. Ignored if
  /// `angle_limit` is positive.
  pub fixed_angles: GimbalAngles<T>,
}

impl<T: RealField> EngineMount<T>
{
  /// An engine that turns by up to `angle_limit` (rad) on each axis.
  pub fn gimbaled(gimbal_point: Vector3<T>, angle_limit: T) -> Self
  {
    Self { gimbal_point, angle_limit, fixed_angles: GimbalAngles::zero() }
  }

  /// An engine with constant deflections: a fixed or a canted one, or one whose
  /// actuator is stuck.
  pub fn fixed(gimbal_point: Vector3<T>, fixed_angles: GimbalAngles<T>) -> Self
  {
    Self { gimbal_point, angle_limit: T::zero(), fixed_angles }
  }

  pub fn is_gimbaled(&self) -> bool { self.angle_limit > T::zero() }
}

/// The commanded deflections of all engines and the torque they make.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Allocation<T: RealField>
{
  /// rad. Those of a fixed engine are its fixed ones; entries past the last
  /// engine are zero.
  pub angles: [GimbalAngles<T>; ENGINE_CAPACITY],
  /// The exact torque about the centre of mass at these deflections, N m, body
  /// components. Compare it with the demand to see what the limits took away.
  pub torque: Vector3<T>,
}

/// The engines of a vehicle, in a fixed order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineCluster<T: RealField>
{
  mounts: [EngineMount<T>; ENGINE_CAPACITY],
  engine_count: usize,
}

/// The sums of (7.3) and (7.4) of the note, over the running gimbaled engines.
struct Leverage<T: RealField>
{
  /// Whether an engine runs and can turn. Only such engines make torque and
  /// set limits.
  steers: [bool; ENGINE_CAPACITY],
  /// `r_i`, gimbal point minus centre of mass, m.
  arms: [Vector3<T>; ENGINE_CAPACITY],
  /// `(y^_i, z^_i)`, the arms that make roll, m.
  roll_arms: [[T; 2]; ENGINE_CAPACITY],
  /// `g_L`; zero if the cluster cannot make pitch and yaw torque.
  lateral: T,
  /// `(g_1, g_2)`.
  coupling: [T; 2],
  /// `(S_y, S_z)`.
  roll: [T; 2],
  /// `X`, the largest `|r_x|`, m.
  longest_arm: T,
}

/// A small-angle solution, with the axes (roll, pitch, yaw) that fell short of
/// their target.
struct LimitedSolution<T: RealField>
{
  angles: [GimbalAngles<T>; ENGINE_CAPACITY],
  is_limited: [bool; 3],
}

impl<T: RealField> EngineCluster<T>
{
  /// The engines in the order of `mounts`.
  pub fn new(mounts: &[EngineMount<T>]) -> Result<Self, AttitudeControlError>
  {
    if mounts.is_empty()
    {
      return Err(AttitudeControlError::NoEngines);
    }
    if mounts.len() > ENGINE_CAPACITY
    {
      return Err(AttitudeControlError::EngineIndexOutOfRange);
    }
    let unused = EngineMount::fixed(zero_vector(), GimbalAngles::zero());
    let mut cluster = Self
    {
      mounts: [unused; ENGINE_CAPACITY],
      engine_count: mounts.len(),
    };
    for (index, mount) in mounts.iter().enumerate()
    {
      cluster = cluster.with_engine(index, *mount)?;
    }
    Ok(cluster)
  }

  /// The same cluster with another mount at `index`; for example a fixed one
  /// where an actuator has stuck.
  pub fn with_engine(
    &self,
    index: usize,
    mount: EngineMount<T>) -> Result<Self, AttitudeControlError>
  {
    if index >= self.engine_count
    {
      return Err(AttitudeControlError::EngineIndexOutOfRange);
    }
    if mount.gimbal_point.iter().any(|x| !x.is_finite())
    {
      return Err(AttitudeControlError::InvalidGimbalPoint);
    }
    let right_angle = T::pi() / (T::one() + T::one());
    let fixed_angle_is_valid =
      |x: T| x > -right_angle && x < right_angle;
    if !(mount.angle_limit >= T::zero())
      || !(mount.angle_limit < right_angle)
      || !fixed_angle_is_valid(mount.fixed_angles.pitch)
      || !fixed_angle_is_valid(mount.fixed_angles.yaw)
    {
      return Err(AttitudeControlError::GimbalAngleOutOfRange);
    }
    let mut changed = *self;
    changed.mounts[index] = mount;
    Ok(changed)
  }

  pub fn engine_count(&self) -> usize { self.engine_count }
  /// The mounts in use.
  pub fn mounts(&self) -> &[EngineMount<T>]
  {
    &self.mounts[..self.engine_count]
  }

  /// The force of all running engines and its torque about `reference` (m),
  /// exact, (7.10) of the note. `thrusts` in N; an engine whose thrust is not
  /// greater than zero does not run. `angles` in rad.
  pub fn wrench(
    &self,
    thrusts: &[T; ENGINE_CAPACITY],
    angles: &[GimbalAngles<T>; ENGINE_CAPACITY],
    reference: &Vector3<T>) -> ThrustWrench<T>
  {
    let mut total =
      ThrustWrench { force: zero_vector(), torque: zero_vector() };
    for i in 0..self.engine_count
    {
      if thrusts[i] > T::zero()
      {
        let one = thrust_wrench(
          thrusts[i], &angles[i], &self.mounts[i].gimbal_point, reference);
        total.force = add(&total.force, &one.force);
        total.torque = add(&total.torque, &one.torque);
      }
    }
    total
  }

  /// The deflections that make `demanded_torque` (N m, body components, about
  /// `center_of_mass`, m) with the present `thrusts` (N).
  ///
  /// Pitch and yaw come first; roll gets what the limits leave. An engine whose
  /// thrust is not greater than zero has failed: it is not counted on, and
  /// turns with its neighbours.
  pub fn allocate(
    &self,
    thrusts: &[T; ENGINE_CAPACITY],
    center_of_mass: &Vector3<T>,
    demanded_torque: &Vector3<T>) -> Allocation<T>
  {
    let leverage = self.leverage(thrusts, center_of_mass);
    let torque_of = |angles: &[GimbalAngles<T>; ENGINE_CAPACITY]| {
      self.wrench(thrusts, angles, center_of_mass).torque
    };
    let centered_torque = torque_of(&self.centered_angles());
    let solve = |target: &Vector3<T>| {
      self.small_angle_solution(&leverage, &subtract(target, &centered_torque))
    };
    let mut target = *demanded_torque;
    let mut best = solve(&target);
    let mut torque = torque_of(&best.angles);
    let mut residual = subtract(demanded_torque, &torque);
    for _ in 0..CORRECTION_SWEEPS
    {
      target = add(&target, &residual);
      let candidate = solve(&target);
      let candidate_torque = torque_of(&candidate.angles);
      let candidate_residual = subtract(demanded_torque, &candidate_torque);
      // Judge the sweep by the axes that no limit holds back: a shortfall in
      // roll must not keep pitch and yaw from being corrected.
      let size = |r: &Vector3<T>| {
        let free: Vector3<T> = core::array::from_fn(|axis| {
          if best.is_limited[axis] || candidate.is_limited[axis]
          {
            T::zero()
          }
          else
          {
            r[axis]
          }
        });
        norm_squared(&free)
      };
      if !(size(&candidate_residual) <= size(&residual))
      {
        break;
      }
      best = candidate;
      torque = candidate_torque;
      residual = candidate_residual;
    }
    Allocation { angles: best.angles, torque }
  }

  /// The largest torque (N m) about the roll, pitch and yaw axes that turning
  /// the running engines adds to the torque of the centred cluster, each axis
  /// alone, in the small-angle limit.
  pub fn torque_authority(
    &self,
    thrusts: &[T; ENGINE_CAPACITY],
    center_of_mass: &Vector3<T>) -> Vector3<T>
  {
    let leverage = self.leverage(thrusts, center_of_mass);
    let lateral = if leverage.lateral > T::zero()
    {
      leverage.lateral / leverage.longest_arm
    }
    else
    {
      T::zero()
    };
    let mut roll = T::zero();
    for k in 0..2
    {
      let mut longest = T::zero();
      for i in 0..self.engine_count
      {
        if leverage.steers[i]
        {
          longest = longest.maximum(leverage.roll_arms[i][k].absolute_value());
        }
      }
      if longest > T::zero()
      {
        roll = roll + leverage.roll[k] / longest;
      }
    }
    [roll, lateral, lateral]
  }

  /// Gimbaled engines straight, fixed ones as they are.
  fn centered_angles(&self) -> [GimbalAngles<T>; ENGINE_CAPACITY]
  {
    core::array::from_fn(|i| {
      if self.mounts[i].is_gimbaled()
      {
        GimbalAngles::zero()
      }
      else
      {
        self.mounts[i].fixed_angles
      }
    })
  }

  /// (7.3) and (7.4) of the note.
  fn leverage(
    &self,
    thrusts: &[T; ENGINE_CAPACITY],
    center_of_mass: &Vector3<T>) -> Leverage<T>
  {
    let zero = T::zero();
    let mut leverage = Leverage
    {
      steers: core::array::from_fn(|i| {
        i < self.engine_count
          && self.mounts[i].is_gimbaled()
          && thrusts[i] > zero
      }),
      arms: core::array::from_fn(|i| {
        subtract(&self.mounts[i].gimbal_point, center_of_mass)
      }),
      roll_arms: [[zero; 2]; ENGINE_CAPACITY],
      lateral: zero,
      coupling: [zero; 2],
      roll: [zero; 2],
      longest_arm: zero,
    };
    // c_i = T_i Lambda_i
    let weight = |i: usize| thrusts[i] * self.mounts[i].angle_limit;
    let mut size = zero;
    for i in 0..self.engine_count
    {
      if leverage.steers[i]
      {
        let r = leverage.arms[i];
        let c = weight(i);
        size = size + c * norm_squared(&r);
        leverage.lateral = leverage.lateral + c * r[0] * r[0];
        leverage.coupling[0] = leverage.coupling[0] - c * r[0] * r[1];
        leverage.coupling[1] = leverage.coupling[1] - c * r[0] * r[2];
        leverage.longest_arm =
          leverage.longest_arm.maximum(r[0].absolute_value());
      }
    }
    // A cluster whose arms are, in the mean, below sqrt(epsilon) of their
    // distance from the centre of mass has round-off there, not leverage.
    let smallest = T::machine_epsilon() * size;
    if !(leverage.lateral > smallest)
    {
      leverage.lateral = zero;
      leverage.coupling = [zero; 2];
    }
    for k in 0..2
    {
      let ratio = if leverage.lateral > zero
      {
        leverage.coupling[k] / leverage.lateral
      }
      else
      {
        zero
      };
      let mut sum = zero;
      for i in 0..self.engine_count
      {
        let arm = leverage.arms[i][k + 1] + leverage.arms[i][0] * ratio;
        leverage.roll_arms[i][k] = arm;
        if leverage.steers[i]
        {
          sum = sum + weight(i) * arm * arm;
        }
      }
      if sum > smallest
      {
        leverage.roll[k] = sum;
      }
      else
      {
        for i in 0..self.engine_count
        {
          leverage.roll_arms[i][k] = zero;
        }
      }
    }
    leverage
  }

  /// Sections 7.2 and 7.3 of the note: the deflections whose small-angle torque
  /// differs from that of the centred cluster by `target`, as far as the limits
  /// allow.
  fn small_angle_solution(
    &self,
    leverage: &Leverage<T>,
    target: &Vector3<T>) -> LimitedSolution<T>
  {
    let zero = T::zero();
    let one = T::one();
    let mut is_limited = [false; 3];

    // Pitch and yaw, each to its own limit: mu_y and mu_z of (7.5).
    let mut lateral = [zero; 2];
    for (k, axis) in [PITCH, YAW].into_iter().enumerate()
    {
      if leverage.lateral > zero
      {
        let largest = one / leverage.longest_arm;
        let needed = target[axis] / leverage.lateral;
        is_limited[axis] = needed.absolute_value() > largest;
        lateral[k] = clamp(needed, largest);
      }
      else
      {
        is_limited[axis] = true;
      }
    }

    // Roll, in the room that is left.
    let remainder = target[ROLL]
      - (leverage.coupling[0] * lateral[0] + leverage.coupling[1] * lateral[1]);
    let sign = if remainder < zero { -one } else { one };
    let demand = remainder.absolute_value();
    let mut room = [zero; 2];
    for k in 0..2
    {
      if leverage.roll[k] > zero
      {
        // No direction ever needs more than to make all the roll by itself.
        room[k] = demand / leverage.roll[k];
        for i in 0..self.engine_count
        {
          let arm = sign * leverage.roll_arms[i][k];
          // An engine whose own arm is round-off sets no limit; the clamp below
          // is enough for it.
          let smallest =
            T::machine_epsilon() * norm_squared(&leverage.arms[i]);
          if leverage.steers[i] && arm * arm > smallest
          {
            let used = leverage.arms[i][0] * lateral[k];
            let free = if arm > zero { one + used } else { one - used };
            room[k] = room[k]
              .minimum(free.maximum(zero) / arm.absolute_value());
          }
        }
      }
    }
    let (roll, roll_is_limited) = share_roll(demand, &leverage.roll, &room);
    is_limited[ROLL] = roll_is_limited;

    // (7.7), and the clamp that catches round-off and failed engines.
    let angles = core::array::from_fn(|i| {
      let mount = &self.mounts[i];
      if !mount.is_gimbaled()
      {
        return mount.fixed_angles;
      }
      let deflection = |k: usize| {
        mount.angle_limit
          * clamp(
              leverage.arms[i][0] * lateral[k]
                - sign * roll[k] * leverage.roll_arms[i][k],
              one)
      };
      GimbalAngles { pitch: deflection(0), yaw: deflection(1) }
    });
    LimitedSolution { angles, is_limited }
  }
}

/// `value` moved into `[-limit, limit]`; NaN stays NaN.
fn clamp<T: RealField>(value: T, limit: T) -> T
{
  value.maximum(-limit).minimum(limit)
}

/// (7.9) of the note: how much of the roll torque `demand` the pitch and the
/// yaw deflections make, as the factors `(kappa_y, kappa_z)`, and whether they
/// fall short of it.
///
/// Both get the same factor, the least-squares one, unless one runs out of
/// `room`; then the other takes over what it can.
fn share_roll<T: RealField>(
  demand: T,
  roll: &[T; 2],
  room: &[T; 2]) -> ([T; 2], bool)
{
  let zero = T::zero();
  if !(roll[0] + roll[1] > zero)
  {
    return ([zero; 2], true);
  }
  let equal = demand / (roll[0] + roll[1]);
  for k in 0..2
  {
    if roll[k] > zero && room[k] < equal
    {
      let other = 1 - k;
      let mut factors = [zero; 2];
      factors[k] = room[k];
      if !(roll[other] > zero)
      {
        return (factors, true);
      }
      let needed = (demand - room[k] * roll[k]) / roll[other];
      factors[other] = needed.minimum(room[other]);
      return (factors, room[other] < needed);
    }
  }
  ([equal; 2], false)
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::attitude_control::random_numbers::RandomNumbers;
  use cosmos_numerical::linear_algebra::fixed_size::{norm, scale};

  const LIMIT: f64 = 0.26;
  const THRUST: f64 = 2.3e6;

  /// Three rings on the plane `x = 0`: 3 and 10 gimbaled engines and 20 fixed
  /// ones. The count and the split are those of Super Heavy; the radii, the
  /// limit and the thrust are round numbers chosen for these tests.
  fn three_rings() -> EngineCluster<f64>
  {
    let ring = |count: usize, radius: f64| {
      (0..count).map(move |i| {
        let angle = std::f64::consts::TAU * i as f64 / count as f64;
        [0.0, radius * angle.cos(), radius * angle.sin()]
      })
    };
    let mounts: Vec<EngineMount<f64>> = ring(3, 1.0).chain(ring(10, 2.6))
      .map(|point| EngineMount::gimbaled(point, LIMIT))
      .chain(ring(20, 4.1)
        .map(|point| EngineMount::fixed(point, GimbalAngles::zero())))
      .collect();
    EngineCluster::new(&mounts).unwrap()
  }

  const CENTER_OF_MASS: Vector3<f64> = [28.0, 0.15, -0.1];

  fn all_running(cluster: &EngineCluster<f64>) -> [f64; ENGINE_CAPACITY]
  {
    core::array::from_fn(
      |i| if i < cluster.engine_count() { THRUST } else { 0.0 })
  }

  fn assert_within_limits(
    cluster: &EngineCluster<f64>,
    allocation: &Allocation<f64>)
  {
    for (mount, angles) in cluster.mounts().iter().zip(&allocation.angles)
    {
      if mount.is_gimbaled()
      {
        assert!(angles.pitch.abs() <= mount.angle_limit);
        assert!(angles.yaw.abs() <= mount.angle_limit);
      }
      else
      {
        assert_eq!(*angles, mount.fixed_angles);
      }
    }
  }

  /// The torque of the answer, recomputed from the cross products.
  fn independent_torque(
    cluster: &EngineCluster<f64>,
    thrusts: &[f64; ENGINE_CAPACITY],
    allocation: &Allocation<f64>) -> Vector3<f64>
  {
    let mut total = [0.0; 3];
    for (i, mount) in cluster.mounts().iter().enumerate()
    {
      let (p, y) = (allocation.angles[i].pitch, allocation.angles[i].yaw);
      let force = [
        thrusts[i] * p.cos() * y.cos(),
        thrusts[i] * p.cos() * y.sin(),
        -thrusts[i] * p.sin(),
      ];
      let r = [
        mount.gimbal_point[0] - CENTER_OF_MASS[0],
        mount.gimbal_point[1] - CENTER_OF_MASS[1],
        mount.gimbal_point[2] - CENTER_OF_MASS[2],
      ];
      total[0] += r[1] * force[2] - r[2] * force[1];
      total[1] += r[2] * force[0] - r[0] * force[2];
      total[2] += r[0] * force[1] - r[1] * force[0];
    }
    total
  }

  /// Unsaturated demands on all axes at once are met by the exact torque.
  #[test]
  fn unsaturated_demand_is_met_exactly()
  {
    let cluster = three_rings();
    let thrusts = all_running(&cluster);
    let authority = cluster.torque_authority(&thrusts, &CENTER_OF_MASS);
    for fractions in [
      [0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.0, 0.6, -0.2], [-0.2, 0.3, 0.4],
      [0.1, -0.5, 0.5],
    ]
    {
      let demand: Vector3<f64> =
        core::array::from_fn(|i| fractions[i] * authority[i]);
      let allocation = cluster.allocate(&thrusts, &CENTER_OF_MASS, &demand);
      assert_within_limits(&cluster, &allocation);
      let exact = independent_torque(&cluster, &thrusts, &allocation);
      for i in 0..3
      {
        assert!(
          (allocation.torque[i] - exact[i]).abs() < 1.0e-9 * authority[1]);
        assert!(
          (exact[i] - demand[i]).abs() < 1.0e-6 * authority[i],
          "{fractions:?} axis {i}: {} against {}", exact[i], demand[i]);
      }
    }
  }

  fn solve_small_angle(
    cluster: &EngineCluster<f64>,
    thrusts: &[f64; ENGINE_CAPACITY],
    center_of_mass: &Vector3<f64>,
    demand: &Vector3<f64>) -> LimitedSolution<f64>
  {
    let centered = cluster
      .wrench(thrusts, &cluster.centered_angles(), center_of_mass).torque;
    cluster.small_angle_solution(
      &cluster.leverage(thrusts, center_of_mass), &subtract(demand, &centered))
  }

  /// Six engines without any symmetry: unequal thrusts, limits and stations,
  /// the fourth failed, the sixth fixed and canted.
  fn irregular() -> (EngineCluster<f64>, [f64; ENGINE_CAPACITY], Vector3<f64>)
  {
    let cluster = EngineCluster::new(&[
      EngineMount::gimbaled([0.0, 1.2, 0.3], 0.20),
      EngineMount::gimbaled([0.4, -1.1, 0.9], 0.15),
      EngineMount::gimbaled([-0.2, 0.2, -1.6], 0.26),
      EngineMount::gimbaled([0.1, 2.0, 2.0], 0.2),
      EngineMount::gimbaled([0.6, -2.2, -0.7], 0.10),
      EngineMount::fixed(
        [0.3, 1.5, -2.4], GimbalAngles { pitch: 0.05, yaw: -0.03 }),
    ]).unwrap();
    let mut thrusts = [0.0; ENGINE_CAPACITY];
    thrusts[..6]
      .copy_from_slice(&[2.0e6, 1.5e6, 2.2e6, 0.0, 1.0e6, 0.8e6]);
    (cluster, thrusts, [25.0, 0.2, -0.1])
  }

  /// The closed form is the minimum of (7.2) under (7.1).
  ///
  /// Reference: NumPy 2.5.5, `numpy.linalg.pinv` of the weighted Jacobian of
  /// the exact torque at zero deflection (central differences, step 1e-6 rad),
  /// for the irregular cluster above and the demand below.
  #[test]
  fn closed_form_is_the_weighted_least_squares_solution()
  {
    let (cluster, thrusts, center_of_mass) = irregular();
    let demand = [4.0e5, -6.0e6, 3.5e6];
    let solution =
      solve_small_angle(&cluster, &thrusts, &center_of_mass, &demand);
    assert_eq!(solution.is_limited, [false; 3]);
    for (i, pitch, yaw) in [
      (0, -0.032_586_468_249, -0.041_534_429_817),
      (1, 0.042_205_360_631, -0.048_242_834_439),
      (2, 0.007_981_394_791, 0.041_267_052_950),
      (4, 0.049_385_045_788, -0.001_115_814_557),
    ]
    {
      assert!((solution.angles[i].pitch - pitch).abs() < 1.0e-10);
      assert!((solution.angles[i].yaw - yaw).abs() < 1.0e-10);
    }
    assert_eq!(
      solution.angles[5], GimbalAngles { pitch: 0.05, yaw: -0.03 });
  }

  /// The exact torque converges to the demand, and one solution without
  /// correction is off at second order.
  #[test]
  fn corrections_remove_the_small_angle_error()
  {
    let (cluster, thrusts, center_of_mass) = irregular();
    let demand = [4.0e5, -6.0e6, 3.5e6];
    let error = |angles: &[GimbalAngles<f64>; ENGINE_CAPACITY]| {
      let torque = cluster.wrench(&thrusts, angles, &center_of_mass).torque;
      norm(&subtract(&torque, &demand))
    };
    let first =
      solve_small_angle(&cluster, &thrusts, &center_of_mass, &demand);
    let corrected = cluster.allocate(&thrusts, &center_of_mass, &demand);
    let (before, after) = (error(&first.angles), error(&corrected.angles));
    assert!(before > 1.0e-4 * norm(&demand), "already exact: {before}");
    assert!(after < 1.0e-8 * norm(&demand), "still off by {after} N m");
  }

  /// Pitch and yaw come first: whatever roll is asked for, they are met, and
  /// nothing exceeds its limit. Roll is met until the room runs out, then it
  /// stays at what is left.
  #[test]
  fn saturation_takes_roll_and_leaves_pitch_and_yaw()
  {
    let cluster = three_rings();
    let thrusts = all_running(&cluster);
    let authority = cluster.torque_authority(&thrusts, &CENTER_OF_MASS);
    let mut last_roll = 0.0;
    for roll_fraction in [0.0, 0.1, 0.3, 1.0, 10.0, 1.0e6]
    {
      for sign in [1.0, -1.0]
      {
        let demand = [
          sign * roll_fraction * authority[0],
          0.6 * authority[1],
          -0.45 * authority[2],
        ];
        let allocation = cluster.allocate(&thrusts, &CENTER_OF_MASS, &demand);
        assert_within_limits(&cluster, &allocation);
        for axis in [PITCH, YAW]
        {
          let error = allocation.torque[axis] - demand[axis];
          assert!(
            error.abs() < 1.0e-4 * authority[axis],
            "roll {roll_fraction}, axis {axis}: off by {error} N m");
        }
        let roll = sign * allocation.torque[ROLL];
        if roll_fraction <= 0.3
        {
          assert!((roll - sign * demand[ROLL]).abs() < 1.0e-4 * authority[0]);
        }
        else
        {
          // Some roll is left, and less than was asked for.
          assert!(roll > 0.3 * authority[0] && roll < authority[0]);
        }
        if sign > 0.0
        {
          assert!(roll >= last_roll - 1.0e-3 * authority[0]);
          last_roll = roll;
        }
      }
    }
  }

  /// With pitch at its limit, roll is still made by the yaw deflections.
  #[test]
  fn roll_uses_the_direction_that_has_room()
  {
    let cluster = three_rings();
    let thrusts = all_running(&cluster);
    let authority = cluster.torque_authority(&thrusts, &CENTER_OF_MASS);
    let demand = [0.2 * authority[0], 5.0 * authority[1], 0.0];
    let solution =
      solve_small_angle(&cluster, &thrusts, &CENTER_OF_MASS, &demand);
    assert_eq!(solution.is_limited, [false, true, false]);
    let allocation = cluster.allocate(&thrusts, &CENTER_OF_MASS, &demand);
    assert_within_limits(&cluster, &allocation);
    for i in 0..13
    {
      // A tail engine turned by a negative pitch makes a positive torque.
      assert_eq!(allocation.angles[i].pitch, -LIMIT);
    }
    assert!((allocation.torque[ROLL] - demand[ROLL]).abs()
      < 1.0e-3 * authority[0]);
    assert!(allocation.torque[YAW].abs() < 1.0e-3 * authority[2]);
    // The exact share of the small-angle authority at the limit, on top of the
    // torque of the centred cluster.
    let centered = cluster
      .wrench(&thrusts, &cluster.centered_angles(), &CENTER_OF_MASS).torque;
    let share = (allocation.torque[PITCH] - centered[PITCH]) / authority[1];
    assert!((share - LIMIT.sin() / LIMIT).abs() < 2.0e-3, "{share}");
  }

  /// Clusters without any order: 2 to 40 engines, behind, beside and ahead of
  /// the centre of mass, with random thrusts and limits, some fixed, some
  /// failed. In the small-angle limit (2.1) an axis that is not limited gets
  /// its torque, pitch and yaw never depend on roll, and a limited pitch or yaw
  /// axis gets its whole authority.
  #[test]
  fn random_clusters_obey_the_small_angle_equations()
  {
    let mut numbers = RandomNumbers::new(2);
    let mut random = |low: f64, high: f64| numbers.between(low, high);
    let (mut roll_limited, mut lateral_limited, mut free) = (0, 0, 0);
    for _ in 0..2000
    {
      let count = random(2.0, 41.0) as usize;
      let mut thrusts = [0.0; ENGINE_CAPACITY];
      let mounts: Vec<EngineMount<f64>> = (0..count)
        .map(|i| {
          thrusts[i] =
            if random(0.0, 1.0) < 0.15 { 0.0 } else { random(1.0e4, 3.0e6) };
          let point =
            [random(-3.0, 45.0), random(-5.0, 5.0), random(-5.0, 5.0)];
          if random(0.0, 1.0) < 0.2
          {
            EngineMount::fixed(
              point, GimbalAngles { pitch: random(-0.3, 0.3), yaw: 0.1 })
          }
          else
          {
            EngineMount::gimbaled(point, random(0.02, 0.35))
          }
        })
        .collect();
      let cluster = EngineCluster::new(&mounts).unwrap();
      let center = [random(5.0, 40.0), random(-0.5, 0.5), random(-0.5, 0.5)];
      let authority = cluster.torque_authority(&thrusts, &center);
      let change = [
        random(-3.0, 3.0) * authority[0],
        random(-1.2, 1.2) * authority[1],
        random(-1.2, 1.2) * authority[2],
      ];
      let leverage = cluster.leverage(&thrusts, &center);
      let solution = cluster.small_angle_solution(&leverage, &change);
      let other = cluster.small_angle_solution(
        &leverage, &[-3.0 * change[0], change[1], change[2]]);
      let torque = |angles: &[GimbalAngles<f64>; ENGINE_CAPACITY]| {
        let mut total = [0.0; 3];
        for i in 0..count
        {
          if mounts[i].is_gimbaled()
          {
            let r = subtract(&mounts[i].gimbal_point, &center);
            let GimbalAngles { pitch, yaw } = angles[i];
            assert!(pitch.abs() <= mounts[i].angle_limit);
            assert!(yaw.abs() <= mounts[i].angle_limit);
            total[0] -= thrusts[i] * (r[1] * pitch + r[2] * yaw);
            total[1] += thrusts[i] * r[0] * pitch;
            total[2] += thrusts[i] * r[0] * yaw;
          }
        }
        total
      };
      let (found, found_other) =
        (torque(&solution.angles), torque(&other.angles));
      let size = 1.0e-9 * (authority[1] + authority[0]);
      for axis in [PITCH, YAW]
      {
        assert!((found[axis] - found_other[axis]).abs() <= size);
        if solution.is_limited[axis]
        {
          lateral_limited += 1;
          assert!((found[axis].abs() - authority[axis]).abs() <= size);
        }
        else
        {
          assert!((found[axis] - change[axis]).abs() <= size);
        }
      }
      if solution.is_limited[ROLL]
      {
        roll_limited += 1;
      }
      else
      {
        free += 1;
        assert!((found[ROLL] - change[ROLL]).abs() <= size);
      }
    }
    assert!(
      roll_limited > 200 && lateral_limited > 200 && free > 200,
      "{roll_limited} {lateral_limited} {free}");
  }

  /// Section 7.4: each correction shrinks the error of the exact torque at
  /// least tenfold for an ordinary cluster behind the centre of mass, with
  /// deflections up to 15 degrees.
  #[test]
  fn corrections_contract_tenfold()
  {
    let cluster = three_rings();
    let thrusts = all_running(&cluster);
    let authority = cluster.torque_authority(&thrusts, &CENTER_OF_MASS);
    let demand = [0.1 * authority[0], -0.8 * authority[1], 0.7 * authority[2]];
    let mut target = demand;
    let mut last = f64::INFINITY;
    for sweep in 0..=CORRECTION_SWEEPS
    {
      let solution =
        solve_small_angle(&cluster, &thrusts, &CENTER_OF_MASS, &target);
      assert_eq!(solution.is_limited, [false; 3]);
      let torque =
        cluster.wrench(&thrusts, &solution.angles, &CENTER_OF_MASS).torque;
      let residual = subtract(&demand, &torque);
      let error = norm(&residual);
      assert!(error < 0.1 * last, "sweep {sweep}: {last} to {error}");
      last = error;
      target = add(&target, &residual);
    }
  }

  /// Demands far beyond the limits, of any size and direction.
  #[test]
  fn limits_hold_exactly_for_any_demand()
  {
    let (irregular, irregular_thrusts, irregular_center) = irregular();
    let rings = three_rings();
    let mut random = RandomNumbers::new(3);
    for _ in 0..5000
    {
      let size = 10.0_f64.powf(random.between(-2.0, 14.0));
      let demand = scale(&random.signed::<3>(), size);
      for (cluster, thrusts, center) in [
        (&irregular, &irregular_thrusts, &irregular_center),
        (&rings, &all_running(&rings), &CENTER_OF_MASS),
      ]
      {
        let allocation = cluster.allocate(thrusts, center, &demand);
        assert_within_limits(cluster, &allocation);
        assert!(allocation.torque.iter().all(|x| x.is_finite()));
      }
    }
  }

  /// An infinite demand is only a direction: all the engines go to their
  /// limits.
  #[test]
  fn infinite_demand_gives_the_limits()
  {
    let cluster = three_rings();
    let thrusts = all_running(&cluster);
    let allocation = cluster.allocate(
      &thrusts, &CENTER_OF_MASS, &[f64::INFINITY, f64::NEG_INFINITY, 0.0]);
    assert_within_limits(&cluster, &allocation);
    assert!(allocation.torque.iter().all(|x| x.is_finite()));
    for angles in &allocation.angles[..13]
    {
      assert_eq!(angles.pitch, LIMIT);
    }
  }

  /// A gimbaled engine out: the others make the demand, also the bias of the
  /// lost thrust, and the failed one turns with its neighbours.
  #[test]
  fn gimbaled_engine_out_is_trimmed()
  {
    let cluster = three_rings();
    let mut thrusts = all_running(&cluster);
    thrusts[3] = 0.0;
    let authority = cluster.torque_authority(&thrusts, &CENTER_OF_MASS);
    let demand = [0.05 * authority[0], -0.3 * authority[1], 0.2 * authority[2]];
    let allocation = cluster.allocate(&thrusts, &CENTER_OF_MASS, &demand);
    assert_within_limits(&cluster, &allocation);
    let exact = independent_torque(&cluster, &thrusts, &allocation);
    for i in 0..3
    {
      assert!((exact[i] - demand[i]).abs() < 1.0e-6 * authority[i]);
    }
    // Engine 3 sits at (y, z) = (2.6, 0). Its deflections are those of the
    // same formula: between those of its neighbours in yaw, where the roll part
    // vanishes for it, and not zero.
    let yaw = |i: usize| allocation.angles[i].yaw;
    let (low, high) = (yaw(4).min(yaw(12)), yaw(4).max(yaw(12)));
    assert!(yaw(3) > low && yaw(3) < high);
    // A thrust that is not a positive number means the same.
    for silent in [-1.0, f64::NAN]
    {
      thrusts[3] = silent;
      assert_eq!(
        cluster.allocate(&thrusts, &CENTER_OF_MASS, &demand), allocation);
    }
  }

  /// A fixed outer engine out makes a large bias; a gimbaled engine stuck at an
  /// angle makes another.
  #[test]
  fn fixed_engine_out_and_stuck_actuator_are_trimmed()
  {
    let rings = three_rings();
    let mut thrusts = all_running(&rings);
    thrusts[13] = 0.0;
    let stuck = EngineMount::fixed(
      rings.mounts()[5].gimbal_point,
      GimbalAngles { pitch: 0.2, yaw: -0.15 });
    let cluster = rings.with_engine(5, stuck).unwrap();
    let bias = cluster
      .wrench(&thrusts, &cluster.centered_angles(), &CENTER_OF_MASS).torque;
    let authority = cluster.torque_authority(&thrusts, &CENTER_OF_MASS);
    assert!(norm(&bias) > 0.05 * authority[1]);
    let allocation = cluster.allocate(&thrusts, &CENTER_OF_MASS, &[0.0; 3]);
    assert_within_limits(&cluster, &allocation);
    assert_eq!(allocation.angles[5], GimbalAngles { pitch: 0.2, yaw: -0.15 });
    let exact = independent_torque(&cluster, &thrusts, &allocation);
    for i in 0..3
    {
      assert!(exact[i].abs() < 1.0e-6 * authority[i], "axis {i}: {}", exact[i]);
    }
  }

  /// One engine makes pitch and yaw but no roll (Sutton section 18.2); none
  /// makes nothing.
  #[test]
  fn single_engine_has_no_roll_and_no_engine_has_no_authority()
  {
    let cluster = three_rings();
    for index in [0, 7]
    {
      let mut thrusts = [0.0; ENGINE_CAPACITY];
      thrusts[index] = THRUST;
      let authority = cluster.torque_authority(&thrusts, &CENTER_OF_MASS);
      assert_eq!(authority[ROLL], 0.0);
      let expected = THRUST * CENTER_OF_MASS[0] * LIMIT;
      assert!((authority[PITCH] / expected - 1.0).abs() < 1.0e-14);
      let demand = [1.0e6, 0.4 * authority[PITCH], 0.3 * authority[YAW]];
      let allocation = cluster.allocate(&thrusts, &CENTER_OF_MASS, &demand);
      assert_within_limits(&cluster, &allocation);
      for axis in [PITCH, YAW]
      {
        assert!((allocation.torque[axis] - demand[axis]).abs()
          < 1.0e-6 * authority[axis]);
      }
    }
    let none = [0.0; ENGINE_CAPACITY];
    assert_eq!(cluster.torque_authority(&none, &CENTER_OF_MASS), [0.0; 3]);
    let allocation =
      cluster.allocate(&none, &CENTER_OF_MASS, &[1.0e6, 2.0e6, 3.0e6]);
    assert_eq!(allocation.torque, [0.0; 3]);
    assert!(
      allocation.angles.iter().all(|&angles| angles == GimbalAngles::zero()));
  }

  /// Two engines side by side: the authority in each axis from the geometry.
  #[test]
  fn authority_of_two_engines_is_the_lever_rule()
  {
    let cluster = EngineCluster::new(&[
      EngineMount::gimbaled([0.0_f64, 1.5, 0.0], 0.1),
      EngineMount::gimbaled([0.0, -1.5, 0.0], 0.1),
    ]).unwrap();
    let mut thrusts = [0.0; ENGINE_CAPACITY];
    thrusts[0] = 1.0e6;
    thrusts[1] = 1.0e6;
    let authority = cluster.torque_authority(&thrusts, &[20.0, 0.0, 0.0]);
    let lateral = 2.0 * 1.0e6 * 20.0 * 0.1;
    let roll = 2.0 * 1.0e6 * 1.5 * 0.1;
    for (found, expected) in authority.iter().zip([roll, lateral, lateral])
    {
      assert!((found / expected - 1.0).abs() < 1.0e-14);
    }
    // They make roll by turning in opposite pitch directions.
    let allocation = cluster.allocate(
      &thrusts, &[20.0, 0.0, 0.0], &[0.5 * roll, 0.0, 0.0]);
    assert!((allocation.angles[0].pitch + 0.05).abs() < 1.0e-4);
    assert!((allocation.angles[1].pitch - 0.05).abs() < 1.0e-4);
    assert_eq!(allocation.angles[0].yaw, 0.0);
  }

  /// Engines beside the centre of mass have no arm for pitch and yaw. The
  /// allocation still makes the roll, and does not divide by zero.
  #[test]
  fn cluster_beside_the_centre_of_mass_makes_roll_only()
  {
    let cluster = EngineCluster::new(&[
      EngineMount::gimbaled([12.0_f64, 3.0, 0.0], 0.2),
      EngineMount::gimbaled([12.0, -3.0, 0.0], 0.2),
    ]).unwrap();
    let mut thrusts = [0.0; ENGINE_CAPACITY];
    thrusts[0] = 1.0e5;
    thrusts[1] = 1.0e5;
    let center = [12.0, 0.0, 0.0];
    let authority = cluster.torque_authority(&thrusts, &center);
    assert!((authority[ROLL] - 2.0 * 1.0e5 * 3.0 * 0.2).abs() < 1.0e-6);
    assert_eq!(&authority[1..], &[0.0, 0.0]);
    let allocation = cluster.allocate(&thrusts, &center, &[3.0e4, 5.0e5, 0.0]);
    assert_within_limits(&cluster, &allocation);
    assert!((allocation.torque[ROLL] - 3.0e4).abs() < 1.0);
  }

  /// Scaling all thrusts and the demand leaves the angles alone, and a demand
  /// that is not a number shows in the torque.
  #[test]
  fn angles_depend_on_torque_over_thrust_and_nan_is_visible()
  {
    let (cluster, thrusts, center_of_mass) = irregular();
    let demand = [4.0e5, -6.0e6, 3.5e6];
    let reference = cluster.allocate(&thrusts, &center_of_mass, &demand);
    let smaller = thrusts.map(|x| x / 1024.0);
    let scaled = cluster.allocate(
      &smaller, &center_of_mass, &scale(&demand, 1.0 / 1024.0));
    assert_eq!(scaled.angles, reference.angles);
    let invalid =
      cluster.allocate(&thrusts, &center_of_mass, &[0.0, f64::NAN, 0.0]);
    assert!(invalid.torque.iter().any(|x| x.is_nan()));
  }

  #[test]
  fn rejects_mounts_outside_their_domain()
  {
    let good = EngineMount::gimbaled([0.0_f64, 1.0, 0.0], 0.2);
    assert_eq!(
      EngineCluster::<f64>::new(&[]), Err(AttitudeControlError::NoEngines));
    assert!(EngineCluster::new(&[good; ENGINE_CAPACITY]).is_ok());
    assert_eq!(
      EngineCluster::new(&[good; ENGINE_CAPACITY + 1]),
      Err(AttitudeControlError::EngineIndexOutOfRange));
    let cluster = EngineCluster::new(&[good]).unwrap();
    assert_eq!(
      cluster.with_engine(1, good),
      Err(AttitudeControlError::EngineIndexOutOfRange));
    // The third is 15 degrees given in degrees.
    for limit in [-0.1, f64::NAN, 15.0, std::f64::consts::FRAC_PI_2]
    {
      assert_eq!(
        EngineCluster::new(&[EngineMount::gimbaled([0.0; 3], limit)]),
        Err(AttitudeControlError::GimbalAngleOutOfRange));
    }
    assert_eq!(
      EngineCluster::new(&[EngineMount::fixed(
        [0.0; 3], GimbalAngles { pitch: 2.0, yaw: 0.0 })]),
      Err(AttitudeControlError::GimbalAngleOutOfRange));
    assert_eq!(
      EngineCluster::new(
        &[EngineMount::gimbaled([0.0, f64::INFINITY, 0.0], 0.2)]),
      Err(AttitudeControlError::InvalidGimbalPoint));
  }
}
