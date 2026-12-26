//! The highest chamber pressure at which the turbines of a closed cycle can
//! drive its pumps.
//!
//! Along the solutions of the design balance the sum `s` of the logarithms of
//! the turbine pressure ratios grows without bound, while the chamber pressure
//! rises, has a maximum and falls. With `s` given and the chamber pressure
//! among the unknowns the equations stay regular through that maximum, so it is
//! the root of an ordinary function: `d p_c / d s = 0`. Derivation:
//! `documents/derivations/EngineCycles.md` section 7. C++ twin:
//! `Cycle/HighestPressure.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;
use cosmos_numerical::linear_algebra::lu::LuFactorization;
use cosmos_numerical::root_finding::bracketed::brent_root;

use super::design_balance::{DesignEquations, Loads};
use super::engine::{Engine, EngineState};
use super::{positive, CycleError, Drive};

/// Where the path of solutions is entered, Pa. Chosen: low enough that every
/// staged cycle with sensible machines has a solution there. With poor ones the
/// pressure is halved up to `ENTRY_TRIALS` times.
const FIRST_CHAMBER_PRESSURE: f64 = 3.0e6;
const ENTRY_TRIALS: usize = 3;

/// Growth of `s` in one step along the path, and its largest value for each
/// turbine. Chosen: some ten steps to the maximum.
const PATH_GROWTH: f64 = 0.6;
const LARGEST_PATH_STEP: f64 = 0.25;

/// Where the data end inside a step the rest of the way is taken in halves,
/// down to this share of a step: 0.4 % in the pressure ratio of a turbine.
const SMALLEST_STEP_SHARE: f64 = 1.0 / 64.0;

/// More steps than any path to a maximum has taken. The pressure ratio at the
/// limit is below `e` for an ideal gas (note, section 7).
const MAXIMUM_PATH_STEPS: usize = 60;

/// Of `s` at the maximum. The chamber pressure is flat there, so its error is
/// of the order of the square.
const PATH_TOLERANCE: f64 = 1.0e-5;
const MAXIMUM_ROOT_ITERATIONS: usize = 60;

/// Of `s` where a pump reaches its highest discharge pressure, or the chamber
/// the pressure that is sought.
const BOUND_TOLERANCE: f64 = 1.0e-10;

/// Step in a logarithm for a difference quotient, near the cube root of the
/// machine epsilon of `f64`.
const DIFFERENCE_STEP: f64 = 1.0e-5;

/// What ends the rise of the chamber pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound
{
  /// More inlet pressure of this turbine costs its pump more than the gas
  /// gives.
  TurbinePower(Drive),
  /// A pump has reached the highest discharge pressure that was allowed.
  PumpDischarge,
}

/// The highest chamber pressure and the engine there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChamberPressureLimit<T>
{
  /// Pa
  pub chamber_pressure: T,
  /// For a total mass flow of 1 kg/s.
  pub state: EngineState<T>,
  pub bound: Bound,
}

/// A solution on the path.
#[derive(Clone, Debug)]
struct PathPoint<T>
{
  /// Sum of the logarithms of the turbine pressure ratios.
  s: T,
  /// The unknowns of the balance and the logarithm of the chamber pressure.
  unknowns: Vec<T>,
  state: EngineState<T>,
}

impl<T: RealField> PathPoint<T>
{
  fn chamber_pressure(&self) -> T { self.state.point.chamber_pressure }

  /// The highest pressure behind any pump, Pa.
  fn discharge_pressure(&self) -> T
  {
    let point = &self.state.point;
    point.oxidizer_discharge_pressure
      .maximum(point.fuel_discharge_pressure)
      .maximum(point.kick_discharge_pressure)
  }
}

/// Where a walk along the path ends, if not behind the maximum.
enum Goal<T>
{
  None,
  ChamberPressure(T),
  DischargePressure(T),
}

impl<T: RealField> Goal<T>
{
  fn is_reached(&self, point: &PathPoint<T>) -> bool
  {
    match self
    {
      Self::None => false,
      Self::ChamberPressure(goal) => point.chamber_pressure() >= *goal,
      Self::DischargePressure(goal) => point.discharge_pressure() >= *goal,
    }
  }
}

fn path_parameter<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, extended: &[T]) -> T
{
  let count = equations.unknown_count();
  let outlet = equations
    .turbine_outlet_pressure(extended[count].exponential()).natural_logarithm();
  equations.pressure_unknowns().iter()
    .fold(T::zero(), |sum, &j| sum + extended[j] - outlet)
}

/// The balance at a given `s`, from `start`.
fn solve_on_path<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, s: T, start: &[T])
  -> Result<PathPoint<T>, CycleError<T>>
{
  let count = equations.unknown_count();
  let (solution, state) = equations.solve(
    start,
    |z: &[T]| (z[count].exponential(), z[..count].to_vec()),
    |z: &[T]| Some(path_parameter(equations, z) - s))?;
  Ok(PathPoint { s, unknowns: solution.unknowns, state })
}

/// How the logarithm of the chamber pressure answers to a unit in each
/// residual, with `measure` held, and last to a unit of `measure` with the
/// balance held. From the implicit function theorem with central differences,
/// for the pump demands that `loads` name.
fn responses<T, M>(
  equations: &DesignEquations<'_, '_, T>,
  loads: Option<Loads>,
  measure: M,
  chamber_pressure: T,
  unknowns: &[T]) -> Result<Vec<T>, CycleError<T>>
where
  T: RealField,
  M: Fn(&[T]) -> T,
{
  let count = equations.unknown_count();
  let mut z = unknowns.to_vec();
  z.push(chamber_pressure.natural_logarithm());
  let size = count + 1;
  let step = T::from_f64(DIFFERENCE_STEP);
  let mut matrix = DenseMatrix::zeros(size, size);
  let engine = equations.engine();
  for column in 0..size
  {
    let values = |shift: T| -> Result<Vec<T>, CycleError<T>>
    {
      let mut moved = z.clone();
      moved[column] = moved[column] + shift;
      let state = engine.evaluate(&equations.point_with(
        loads, moved[count].exponential(), &moved[..count]))?;
      let mut values = equations.residuals(&state);
      values.push(measure(&moved));
      Ok(values)
    };
    let (above, below) = (values(step)?, values(-step)?);
    for row in 0..size
    {
      matrix.set(
        row, column, (above[row] - below[row]) / (step + step));
    }
  }
  let factors = LuFactorization::factorize(&matrix)
    .map_err(|_| CycleError::NotForThisCycle {
      operation: "derivative along the path of solutions" })?;
  Ok((0..size).map(|row|
  {
    let mut unit = vec![T::zero(); size];
    unit[row] = T::one();
    factors.solve(&unit)[count]
  }).collect())
}

/// `d ln p_c / d s` along the path at a solution. It is positive on the lower
/// of the two branches of solutions.
pub(super) fn chamber_pressure_slope<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, chamber_pressure: T, unknowns: &[T])
  -> Result<T, CycleError<T>>
{
  let all = responses(
    equations, equations.loads(unknowns),
    |z: &[T]| path_parameter(equations, z), chamber_pressure, unknowns)?;
  Ok(all[all.len() - 1])
}

/// The first point of the path. It lies below the goal, or at it if that is a
/// chamber pressure.
fn enter<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, goal: &Goal<T>)
  -> Result<PathPoint<T>, CycleError<T>>
{
  let two = T::from_f64(2.0);
  // no pump of low losses discharges at twice a low chamber pressure
  let highest = match goal
  {
    Goal::None => T::from_f64(f64::INFINITY),
    Goal::ChamberPressure(goal) => *goal,
    Goal::DischargePressure(goal) => *goal / two,
  };
  let mut pressure = T::from_f64(FIRST_CHAMBER_PRESSURE).minimum(highest);
  let mut trial = 0;
  loop
  {
    let found = equations.start(pressure)
      .and_then(|start| equations.solve_at(pressure, &start))
      .map(|(solution, state)|
      {
        let mut unknowns = solution.unknowns;
        unknowns.push(pressure.natural_logarithm());
        PathPoint { s: path_parameter(equations, &unknowns), unknowns, state }
      });
    trial += 1;
    match (found, goal)
    {
      (Ok(point), Goal::DischargePressure(allowed))
        if goal.is_reached(&point) =>
      {
        if trial > ENTRY_TRIALS
        {
          return Err(CycleError::InvalidInput {
            name: "highest discharge pressure", value: *allowed });
        }
      }
      (Ok(point), _) => return Ok(point),
      (Err(error), _) if trial > ENTRY_TRIALS => return Err(error),
      (Err(_), _) => {}
    }
    pressure = pressure / two;
  }
}

/// The length in `s` of a full step from `last`.
fn full_step<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, last: &PathPoint<T>) -> T
{
  let turbines = T::from_f64(equations.pressure_unknowns().len() as f64);
  (last.s * T::from_f64(PATH_GROWTH))
    .minimum(turbines * T::from_f64(LARGEST_PATH_STEP))
}

/// The point of the path that lies `step` behind the last of `points`,
/// predicted on the line through the last two.
fn advance<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, points: &[PathPoint<T>], step: T)
  -> Result<PathPoint<T>, CycleError<T>>
{
  let last = &points[points.len() - 1];
  let mut start = last.unknowns.clone();
  if points.len() > 1
  {
    let previous = &points[points.len() - 2];
    let share = step / (last.s - previous.s);
    for (value, &old) in start.iter_mut().zip(&previous.unknowns)
    {
      *value = *value + share * (*value - old);
    }
  }
  else
  {
    let pressures = equations.pressure_unknowns();
    for &j in pressures
    {
      start[j] = start[j] + step / T::from_f64(pressures.len() as f64);
    }
  }
  solve_on_path(equations, last.s + step, &start)
}

/// A corner of the path of a full-flow engine, where the two demands on a pump
/// are equal.
struct Corner<T>
{
  point: PathPoint<T>,
  /// The turbine that gives out if the corner is the maximum: the one that has
  /// to lift its own gas from there on, or that feeds the pumps of the other
  /// one too.
  drive: Drive,
  /// Whether the chamber pressure rises towards the corner.
  is_rising_before: bool,
  /// Whether it falls away from it on the other side.
  is_falling_behind: bool,
}

impl<T: RealField> Corner<T>
{
  /// It then is one whether or not `s` grows on.
  fn is_maximum(&self) -> bool
  {
    self.is_rising_before && self.is_falling_behind
  }
}

/// The corner within `span` behind `last` that the path reaches first.
///
/// The balance has other solutions too, with corners of their own. So the
/// demand that ends there must be the one that holds at `last`.
fn corner_behind<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, last: &PathPoint<T>, span: T)
  -> Option<Corner<T>>
{
  let before = equations.loads(&last.unknowns)?;
  if before != Loads::Own
  {
    return corner_between(equations, last, span, before, true);
  }
  let one_side =
    corner_between(equations, last, span, Loads::ByFuelRich, false);
  let other =
    corner_between(equations, last, span, Loads::ByOxidizerRich, false);
  match (one_side, other)
  {
    (Some(one_side), Some(other)) =>
      Some(if other.point.s < one_side.point.s { other } else { one_side }),
    (one_side, other) => one_side.or(other),
  }
}

/// The corner between the system in which one burner sets both demands on a
/// pump, as `shared` names it, and the one in which each sets its own.
/// `is_left` if the path comes from the first of the two.
fn corner_between<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, last: &PathPoint<T>, span: T,
  shared: Loads, is_left: bool) -> Option<Corner<T>>
{
  let &[of_oxidizer_rich, of_fuel_rich] = equations.pressure_unknowns() else
  {
    return None;
  };
  let (drive, other_drive) = match shared
  {
    Loads::ByFuelRich => (Drive::OxidizerRich, Drive::FuelRich),
    _ => (Drive::FuelRich, Drive::OxidizerRich),
  };
  let count = equations.unknown_count();
  // all unknowns and the chamber pressure but the oxidizer-rich pressure
  let mut start = last.unknowns.clone();
  start.remove(of_oxidizer_rich);
  let logarithm_of_equal_demand = |fuel_rich: T| equations
    .equal_demand(drive, fuel_rich.exponential()).natural_logarithm();
  let complete = |z: &[T]|
  {
    let mut all = z.to_vec();
    all.insert(
      of_oxidizer_rich, logarithm_of_equal_demand(z[of_fuel_rich - 1]));
    all
  };
  let design = |z: &[T]|
  {
    let mut unknowns = complete(z);
    let logarithm = unknowns.remove(count);
    (logarithm.exponential(), unknowns)
  };
  let (solution, state) = equations.solve_with(
    Some(Loads::Own), &start, &design, &|_: &[T]| None).ok()?;
  let unknowns = complete(&solution.unknowns);
  let s = path_parameter(equations, &unknowns);
  if s < last.s || s > last.s + span
  {
    return None;
  }
  let point = PathPoint { s, unknowns, state };
  // slope towards the side where the turbine lifts its own gas
  let slope = |loads: Loads| responses(
    equations, Some(loads),
    |z: &[T]|
    {
      let excess =
        z[of_oxidizer_rich] - logarithm_of_equal_demand(z[of_fuel_rich]);
      if drive == Drive::OxidizerRich { excess } else { -excess }
    },
    point.chamber_pressure(), &point.unknowns[..count])
    .map(|all| all[count]).ok();
  let (of_shared, of_own) = (slope(shared)?, slope(Loads::Own)?);
  let (rises_with_shared, falls_with_own) =
    (of_shared > T::zero(), of_own < T::zero());
  Some(if is_left
  {
    Corner {
      point,
      drive,
      is_rising_before: rises_with_shared,
      is_falling_behind: falls_with_own,
    }
  }
  else
  {
    // the path runs the other way
    Corner {
      point,
      drive: other_drive,
      is_rising_before: falls_with_own,
      is_falling_behind: rises_with_shared,
    }
  })
}

/// Points on the path of solutions from low chamber pressures on.
struct Path<T>
{
  points: Vec<PathPoint<T>>,
  /// The turbine that gives out at the last point, if that is a maximum in a
  /// corner.
  corner: Option<Drive>,
}

/// The path from its entry to the first point behind the maximum, which it
/// ends with, or to a corner with the maximum, or to the first point that
/// reaches the goal.
fn walk<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, goal: &Goal<T>)
  -> Result<Path<T>, CycleError<T>>
{
  if equations.pressure_unknowns().is_empty()
  {
    return Err(CycleError::NotForThisCycle {
      operation: "highest chamber pressure" });
  }
  let mut path = vec![enter(equations, goal)?];
  let mut share = T::one();
  for _ in 0..MAXIMUM_PATH_STEPS
  {
    let last = &path[path.len() - 1];
    if goal.is_reached(last)
    {
      return Ok(Path { points: path, corner: None });
    }
    let step = full_step(equations, last) * share;
    let next = match advance(equations, &path, step)
    {
      Ok(next) => next,
      Err(cause) =>
      {
        let corner = corner_behind(equations, last, step);
        let is_shortest = !(share > T::from_f64(SMALLEST_STEP_SHARE));
        match corner
        {
          // With the shortest step the path turns back in `s` at the corner.
          // Its maximum is there or a little before. (Behind it the chamber
          // pressure could rise by some 1e-5 of itself; note, section 7.)
          Some(corner) if corner.is_maximum() || is_shortest =>
          {
            let summit = corner.is_rising_before.then_some(corner.drive);
            path.push(corner.point);
            return Ok(Path { points: path, corner: summit });
          }
          _ if is_shortest => return Err(CycleError::DataEndBelowLimit {
            chamber_pressure: last.chamber_pressure(),
            cause: Box::new(cause),
          }),
          _ =>
          {
            share = share / T::from_f64(2.0);
            continue;
          }
        }
      }
    };
    let is_behind = next.chamber_pressure() < last.chamber_pressure();
    path.push(next);
    if is_behind
    {
      return Ok(Path { points: path, corner: None });
    }
  }
  Err(CycleError::DataEndBelowLimit {
    chamber_pressure: path[path.len() - 1].chamber_pressure(),
    cause: Box::new(CycleError::NotForThisCycle {
      operation: "path without a maximum" }),
  })
}

/// The turbine that gives out at a smooth maximum: the one whose shaft would
/// raise the highest chamber pressure most if it had more power.
///
/// At a maximum the slope along `s` vanishes, so the responses to the residuals
/// no longer depend on what is held: they are Lagrange's multipliers.
fn limiting_drive<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, point: &PathPoint<T>)
  -> Result<Option<Drive>, CycleError<T>>
{
  let count = equations.unknown_count();
  let unknowns = &point.unknowns[..count];
  let all = responses(
    equations, equations.loads(unknowns),
    |z: &[T]| path_parameter(equations, z), point.chamber_pressure(),
    unknowns)?;
  // the shafts are the last residuals
  let shafts = count - equations.pressure_unknowns().len();
  let mut largest: Option<(T, Drive)> = None;
  for (response, turbine) in all[shafts..count].iter()
    .zip(point.state.turbines())
  {
    let weight = response.absolute_value();
    if largest.is_none_or(|(other, _)| weight > other)
    {
      largest = Some((weight, turbine.drive));
    }
  }
  Ok(largest.map(|(_, drive)| drive))
}

/// The unknowns at `s` on the straight line between the points around it. The
/// balance has two solutions and corners, so every start is taken close by.
fn between<T: RealField>(points: &[PathPoint<T>], s: T) -> Vec<T>
{
  let last = points.len() - 1;
  let k = (1..last).find(|&k| points[k].s >= s).unwrap_or(last).max(1);
  let (low, high) = (&points[k - 1], &points[k]);
  let share = (s - low.s) / (high.s - low.s);
  low.unknowns.iter().zip(&high.unknowns)
    .map(|(&a, &b)| a + share * (b - a)).collect()
}

/// The maximum of the smooth curve on which the demands that `loads` name
/// always hold, between the first and the last of `path`. None if those demands
/// are not the larger ones there: then it is none of the path.
fn maximum_on_branch<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, path: &[PathPoint<T>],
  loads: Loads) -> Option<PathPoint<T>>
{
  let count = equations.unknown_count();
  let at = |s: T| equations.solve_with(
    Some(loads), &between(path, s),
    &|z: &[T]| (z[count].exponential(), z[..count].to_vec()),
    &|z: &[T]| Some(path_parameter(equations, z) - s))
    .map(|(solution, state)|
      PathPoint { s, unknowns: solution.unknowns, state });
  let s = brent_root(
    |s: T| at(s)
      .and_then(|point| responses(
        equations, Some(loads), |z: &[T]| path_parameter(equations, z),
        point.chamber_pressure(), &point.unknowns[..count]))
      .map_or(T::from_f64(f64::NAN), |all| all[count]),
    path[0].s, path[path.len() - 1].s, T::from_f64(PATH_TOLERANCE),
    MAXIMUM_ROOT_ITERATIONS).ok()?;
  let point = at(s).ok()?;
  (equations.loads(&point.unknowns) == Some(loads)).then_some(point)
}

/// The maximum between the last points of a path, with the turbine that gives
/// out there.
fn maximum<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, path: &Path<T>)
  -> Result<(PathPoint<T>, Drive), CycleError<T>>
{
  let Path { points: path, corner } = path;
  if let Some(drive) = corner
  {
    return Ok((path[path.len() - 1].clone(), *drive));
  }
  let no_maximum =
    CycleError::NotForThisCycle { operation: "path without a maximum" };
  let count = equations.unknown_count();
  let end = &path[path.len() - 1];
  let first = path.len().saturating_sub(3);
  let begin = &path[first];
  for k in first..path.len() - 1
  {
    let (here, next) = (&path[k], &path[k + 1]);
    if equations.loads(&here.unknowns) == equations.loads(&next.unknowns)
    {
      continue;
    }
    let Some(corner) = corner_behind(equations, here, next.s - here.s) else
    {
      continue;
    };
    if corner.is_maximum()
    {
      return Ok((corner.point, corner.drive));
    }
    // The maximum is on a side to which the chamber pressure rises, and there
    // can be one on both. A search across the corner could meet values of `s`
    // without a solution where the path turns back.
    let on_side = |side: &[PathPoint<T>], inside: &PathPoint<T>| equations
      .loads(&inside.unknowns)
      .and_then(|loads| maximum_on_branch(equations, side, loads));
    let mut highest = None;
    if !corner.is_rising_before
    {
      let mut side = path[first..=k].to_vec();
      side.push(corner.point.clone());
      highest = on_side(&side, here);
    }
    if !corner.is_falling_behind
    {
      let mut side = vec![corner.point];
      side.extend_from_slice(&path[k + 1..]);
      let behind = on_side(&side, next);
      highest = match (highest, behind)
      {
        (Some(before), Some(behind)) => Some(
          if behind.chamber_pressure() > before.chamber_pressure() { behind }
          else { before }),
        (before, behind) => before.or(behind),
      };
    }
    if let Some(point) = highest
    {
      let drive = limiting_drive(equations, &point)?.ok_or(no_maximum)?;
      return Ok((point, drive));
    }
  }
  let mut failure = None;
  let root = brent_root(
    |s: T| solve_on_path(equations, s, &between(path, s))
      .and_then(|point| chamber_pressure_slope(
        equations, point.chamber_pressure(), &point.unknowns[..count]))
      .unwrap_or_else(|error|
      {
        failure = Some(error);
        T::from_f64(f64::NAN)
      }),
    // not the end itself, which may be a corner
    begin.s, end.s - T::from_f64(PATH_TOLERANCE),
    T::from_f64(PATH_TOLERANCE), MAXIMUM_ROOT_ITERATIONS);
  let s = root.map_err(|_| failure.take().unwrap_or(no_maximum.clone()))?;
  let point = solve_on_path(equations, s, &between(path, s))?;
  let drive = limiting_drive(equations, &point)?.ok_or(no_maximum)?;
  Ok((point, drive))
}

/// Puts a corner between the last two points among them, or in place of the
/// last one if the goal is reached there already. A search between the last two
/// then stays on one side of it.
fn split_at_corner<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, points: &mut Vec<PathPoint<T>>,
  goal: &Goal<T>)
{
  let end = points.len() - 1;
  if end == 0
  {
    return;
  }
  let (before, last) = (&points[end - 1], &points[end]);
  if equations.loads(&before.unknowns) == equations.loads(&last.unknowns)
  {
    return;
  }
  if let Some(corner) = corner_behind(equations, before, last.s - before.s)
  {
    if goal.is_reached(&corner.point)
    {
      points[end] = corner.point;
    }
    else
    {
      points.insert(end, corner.point);
    }
  }
}

/// The balance at `target`, Pa, reached along the path, or `PowerLimit`.
pub(super) fn follow_to<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, target: T)
  -> Result<EngineState<T>, CycleError<T>>
{
  let count = equations.unknown_count();
  let goal = Goal::ChamberPressure(target);
  let mut path = match walk(equations, &goal)
  {
    // below the target the data ended: that is the reason there is no answer
    Err(CycleError::DataEndBelowLimit { cause, .. }) => return Err(*cause),
    other => other?,
  };
  if path.points[path.points.len() - 1].chamber_pressure() < target
  {
    let (summit, drive) = maximum(equations, &path)?;
    if summit.chamber_pressure() < target
    {
      return Err(CycleError::PowerLimit {
        chamber_pressure: target,
        highest: summit.chamber_pressure(),
        drive,
      });
    }
    // the chamber pressure rises up to the summit
    path.points.retain(|point| point.s < summit.s);
    path.points.push(summit);
  }
  split_at_corner(equations, &mut path.points, &goal);
  let points = &path.points;
  let last = &points[points.len() - 1];
  // the first point of the path may be the target
  let mut nearest = last.clone();
  if points.len() > 1
  {
    let before = &points[points.len() - 2];
    let mut failure = None;
    let root = brent_root(
      |s: T| match solve_on_path(equations, s, &between(points, s))
      {
        Ok(point) => point.chamber_pressure() / target - T::one(),
        Err(error) =>
        {
          failure = Some(error);
          T::from_f64(f64::NAN)
        }
      },
      before.s, last.s, T::from_f64(BOUND_TOLERANCE),
      MAXIMUM_ROOT_ITERATIONS);
    let s = root.map_err(|_| failure.take().unwrap_or(
      CycleError::NotForThisCycle { operation: "way to a chamber pressure" }))?;
    nearest = solve_on_path(equations, s, &between(points, s))?;
  }
  equations.solve_at(target, &nearest.unknowns[..count])
    .map(|(_, state)| state)
}

/// The highest chamber pressure of a closed cycle at its turbine temperatures,
/// with pumps that reach at most `highest_discharge_pressure`, Pa, if given.
///
/// `NotForThisCycle` for a pressure-fed engine and a gas generator: there the
/// gas is not lifted by its own pumps to a pressure above the chamber, and a
/// higher chamber pressure only costs more propellant. `DataEndBelowLimit` if
/// the propellant data end first. `InvalidInput` for a discharge pressure below
/// those at the lowest chamber pressure that is tried.
pub fn highest_chamber_pressure<T: RealField>(
  engine: &Engine<'_, T>, highest_discharge_pressure: Option<T>)
  -> Result<ChamberPressureLimit<T>, CycleError<T>>
{
  let equations = DesignEquations::new(engine);
  let goal = match highest_discharge_pressure
  {
    Some(pressure) => Goal::DischargePressure(
      positive("highest discharge pressure", pressure)?),
    None => Goal::None,
  };
  let mut path = walk(&equations, &goal)?;
  let count = equations.unknown_count();
  let end = path.points.len() - 1;
  let last = &path.points[end];
  // Whether the walk ended at the bound with the maximum still ahead. Behind
  // the maximum the discharge pressure can fall again, so that the last point
  // alone does not tell whether the bound was passed.
  let is_rising = path.corner.is_none() && goal.is_reached(last)
    && (end == 0
      || last.chamber_pressure() > path.points[end - 1].chamber_pressure())
    && chamber_pressure_slope(
      &equations, last.chamber_pressure(), &last.unknowns[..count])?
      > T::zero();
  if !is_rising
  {
    let (summit, drive) = maximum(&equations, &path)?;
    if !goal.is_reached(&summit)
    {
      return Ok(ChamberPressureLimit {
        chamber_pressure: summit.chamber_pressure(),
        state: summit.state,
        bound: Bound::TurbinePower(drive),
      });
    }
    path.points.retain(|point| point.s < summit.s);
    path.points.push(summit);
  }
  // up to here both pressures rise
  split_at_corner(&equations, &mut path.points, &goal);
  let path = &path.points;
  let (before, last) = (&path[path.len() - 2], &path[path.len() - 1]);
  let allowed = highest_discharge_pressure.unwrap_or_else(T::one);
  let mut failure = None;
  let root = brent_root(
    |s: T| match solve_on_path(&equations, s, &between(path, s))
    {
      Ok(point) => point.discharge_pressure() / allowed - T::one(),
      Err(error) =>
      {
        failure = Some(error);
        T::from_f64(f64::NAN)
      }
    },
    before.s, last.s, T::from_f64(BOUND_TOLERANCE), MAXIMUM_ROOT_ITERATIONS);
  let s = root.map_err(|_| failure.take().unwrap_or(
    CycleError::NotForThisCycle { operation: "highest discharge pressure" }))?;
  let point = solve_on_path(&equations, s, &between(path, s))?;
  Ok(ChamberPressureLimit {
    chamber_pressure: point.chamber_pressure(),
    state: point.state,
    bound: Bound::PumpDischarge,
  })
}
