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

use super::design_balance::DesignEquations;
use super::engine::{Engine, EngineState};
use super::{positive, CycleError, Drive};

/// Where the path of solutions is entered, Pa. Chosen: low enough that every
/// staged cycle with a sensible turbine has a solution there.
const FIRST_CHAMBER_PRESSURE: f64 = 3.0e6;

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

/// Of `s` where a pump reaches its highest discharge pressure.
const BOUND_TOLERANCE: f64 = 1.0e-10;

/// Step in a logarithm for a difference quotient, near the cube root of the
/// machine epsilon of `f64`.
const DIFFERENCE_STEP: f64 = 1.0e-5;

/// How the solution moves with `s`: derivatives of the logarithms.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Slopes<T>
{
  pub(super) unknowns: Vec<T>,
  pub(super) chamber_pressure: T,
}

/// What ends the rise of the chamber pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound
{
  /// More turbine inlet pressure costs its pump more than the gas gives. The
  /// turbine is the one whose pressure ratio grows fastest there.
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
    |z: &[T]| equations.point(z[count].exponential(), &z[..count]),
    |z: &[T]| Some(path_parameter(equations, z) - s))?;
  Ok(PathPoint { s, unknowns: solution.unknowns, state })
}

/// The derivatives along the path at a solution, from the implicit function
/// theorem with central differences.
pub(super) fn slopes<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, chamber_pressure: T, unknowns: &[T])
  -> Result<Slopes<T>, CycleError<T>>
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
      let state = engine.evaluate(
        &equations.point(moved[count].exponential(), &moved[..count]))?;
      let mut values = equations.residuals(&state);
      values.push(path_parameter(equations, &moved));
      Ok(values)
    };
    let (above, below) = (values(step)?, values(-step)?);
    for row in 0..size
    {
      matrix.set(
        row, column, (above[row] - below[row]) / (step + step));
    }
  }
  let mut right_side = vec![T::zero(); size];
  right_side[count] = T::one();
  let mut solution = LuFactorization::factorize(&matrix)
    .map(|factors| factors.solve(&right_side))
    .map_err(|_| CycleError::NotForThisCycle {
      operation: "derivative along the path of solutions" })?;
  let chamber_pressure = solution.pop().unwrap_or(T::zero());
  Ok(Slopes { unknowns: solution, chamber_pressure })
}

/// The first point of the path.
fn enter<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, goal: &Goal<T>)
  -> Result<PathPoint<T>, CycleError<T>>
{
  // a goal in chamber pressure must lie on the path; no pump discharges at
  // twice the chamber pressure when that is low
  let highest = match goal
  {
    Goal::None => T::from_f64(f64::INFINITY),
    Goal::ChamberPressure(goal) => *goal,
    Goal::DischargePressure(goal) => *goal / T::from_f64(2.0),
  };
  let pressure = T::from_f64(FIRST_CHAMBER_PRESSURE).minimum(highest);
  let start = equations.start(pressure)?;
  let (solution, state) = equations.solve_at(pressure, &start)?;
  let mut unknowns = solution.unknowns;
  unknowns.push(pressure.natural_logarithm());
  Ok(PathPoint { s: path_parameter(equations, &unknowns), unknowns, state })
}

/// The next point of the path, predicted along the line through the last two.
/// `share` is that of a full step.
fn advance<T: RealField>(
  equations: &DesignEquations<'_, '_, T>,
  previous: Option<&PathPoint<T>>,
  last: &PathPoint<T>,
  share: T) -> Result<PathPoint<T>, CycleError<T>>
{
  let turbines = T::from_f64(equations.pressure_unknowns().len() as f64);
  let step = (last.s * T::from_f64(PATH_GROWTH))
    .minimum(turbines * T::from_f64(LARGEST_PATH_STEP)) * share;
  let s = last.s + step;
  let start: Vec<T> = match previous
  {
    Some(previous) =>
    {
      let share = step / (last.s - previous.s);
      last.unknowns.iter().zip(&previous.unknowns)
        .map(|(&new, &old)| new + share * (new - old)).collect()
    }
    None =>
    {
      let mut start = last.unknowns.clone();
      for &j in equations.pressure_unknowns()
      {
        start[j] = start[j] + step / turbines;
      }
      start
    }
  };
  solve_on_path(equations, s, &start)
}

/// The path from its entry to the first point behind the maximum, which it
/// ends with, or to the first point that reaches the goal.
fn walk<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, goal: &Goal<T>)
  -> Result<Vec<PathPoint<T>>, CycleError<T>>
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
      return Ok(path);
    }
    let previous = (path.len() > 1).then(|| &path[path.len() - 2]);
    let next = match advance(equations, previous, last, share)
    {
      Ok(next) => next,
      Err(_) if share > T::from_f64(SMALLEST_STEP_SHARE) =>
      {
        share = share / T::from_f64(2.0);
        continue;
      }
      Err(cause) => return Err(CycleError::DataEndBelowLimit {
        chamber_pressure: last.chamber_pressure(), cause: Box::new(cause) }),
    };
    let is_behind = next.chamber_pressure() < last.chamber_pressure();
    path.push(next);
    if is_behind
    {
      return Ok(path);
    }
  }
  Err(CycleError::DataEndBelowLimit {
    chamber_pressure: path[path.len() - 1].chamber_pressure(),
    cause: Box::new(CycleError::NotForThisCycle {
      operation: "path without a maximum" }),
  })
}

/// The turbine whose pressure ratio grows fastest along the path.
fn limiting_drive<T: RealField>(
  equations: &DesignEquations<'_, '_, T>,
  point: &PathPoint<T>,
  slopes: &Slopes<T>) -> Option<Drive>
{
  let mut fastest: Option<(T, Drive)> = None;
  for (&j, turbine) in
    equations.pressure_unknowns().iter().zip(point.state.turbines())
  {
    let growth = slopes.unknowns[j];
    if fastest.is_none_or(|(largest, _)| growth > largest)
    {
      fastest = Some((growth, turbine.drive));
    }
  }
  fastest.map(|(_, drive)| drive)
}

/// The maximum between the last points of a path, with the turbine that gives
/// out there.
fn maximum<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, path: &[PathPoint<T>])
  -> Result<(PathPoint<T>, Drive), CycleError<T>>
{
  let no_maximum =
    CycleError::NotForThisCycle { operation: "path without a maximum" };
  let count = equations.unknown_count();
  let end = &path[path.len() - 1];
  let begin = &path[path.len().saturating_sub(3)];
  let middle = &path[path.len() - 2];
  let slopes_at = |point: &PathPoint<T>| slopes(
    equations, point.chamber_pressure(), &point.unknowns[..count]);
  let mut best = middle.clone();
  let mut failure = None;
  let root = brent_root(
    |s: T|
    {
      let found = solve_on_path(equations, s, &best.unknowns)
        .and_then(|point| Ok((slopes_at(&point)?, point)));
      match found
      {
        Ok((slopes, point)) =>
        {
          best = point;
          slopes.chamber_pressure
        }
        Err(error) =>
        {
          failure = Some(error);
          T::from_f64(f64::NAN)
        }
      }
    },
    begin.s, end.s, T::from_f64(PATH_TOLERANCE), MAXIMUM_ROOT_ITERATIONS);
  let s = root
    .map_err(|_| failure.take().unwrap_or(no_maximum.clone()))?;
  let point = solve_on_path(equations, s, &best.unknowns)?;
  let drive = limiting_drive(equations, &point, &slopes_at(&point)?)
    .ok_or(no_maximum)?;
  Ok((point, drive))
}

/// The balance at `target`, Pa, reached along the path, or `PowerLimit`.
pub(super) fn follow_to<T: RealField>(
  equations: &DesignEquations<'_, '_, T>, target: T)
  -> Result<EngineState<T>, CycleError<T>>
{
  let count = equations.unknown_count();
  let path = match walk(equations, &Goal::ChamberPressure(target))
  {
    // below the target the data ended: that is the reason there is no answer
    Err(CycleError::DataEndBelowLimit { cause, .. }) => return Err(*cause),
    other => other?,
  };
  let last = &path[path.len() - 1];
  let mut nearest = last.clone();
  if last.chamber_pressure() < target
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
    nearest = path[path.len() - 2].clone();
  }
  // Bisect in s between the last point below the target and the one above.
  let mut below = path[path.len().saturating_sub(2)].clone();
  for _ in 0..MAXIMUM_ROOT_ITERATIONS
  {
    let solved = equations.solve_at(target, &nearest.unknowns[..count]);
    if let Ok((solution, state)) = solved
    {
      if slopes(equations, target, &solution.unknowns)?
        .chamber_pressure > T::zero()
      {
        return Ok(state);
      }
    }
    let half = (nearest.s + below.s) / T::from_f64(2.0);
    let point = solve_on_path(equations, half, &below.unknowns)?;
    if point.chamber_pressure() < target
    {
      below = point.clone();
    }
    nearest = point;
  }
  // The target is the maximum itself, to round-off.
  let ends = slopes(
    equations, nearest.chamber_pressure(), &nearest.unknowns[..count])?;
  let drive = limiting_drive(equations, &nearest, &ends).ok_or(
    CycleError::NotForThisCycle { operation: "path without a maximum" })?;
  Err(CycleError::PowerLimit {
    chamber_pressure: target,
    highest: nearest.chamber_pressure(),
    drive,
  })
}

/// The highest chamber pressure of a closed cycle at its turbine temperatures,
/// with pumps that reach at most `highest_discharge_pressure`, Pa, if given.
///
/// `NotForThisCycle` for a pressure-fed engine and a gas generator: there the
/// gas is not lifted by its own pumps to a pressure above the chamber, and a
/// higher chamber pressure only costs more propellant. `DataEndBelowLimit` if
/// the propellant data end first.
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
  let path = walk(&equations, &goal)?;
  let limit = |path: &[PathPoint<T>]| maximum(&equations, path)
    .map(|(summit, drive)| ChamberPressureLimit {
      chamber_pressure: summit.chamber_pressure(),
      state: summit.state,
      bound: Bound::TurbinePower(drive),
    });
  let Some(allowed) = highest_discharge_pressure else
  {
    return limit(&path);
  };
  let last = &path[path.len() - 1];
  if last.discharge_pressure() < allowed || path.len() < 2
  {
    return limit(&path);
  }
  // The discharge pressure rises along the whole path. If the maximum comes
  // first, it is the limit.
  let before = &path[path.len() - 2];
  let mut nearest = before.clone();
  let mut failure = None;
  let root = brent_root(
    |s: T| match solve_on_path(&equations, s, &nearest.unknowns)
    {
      Ok(point) =>
      {
        let excess = point.discharge_pressure() / allowed - T::one();
        nearest = point;
        excess
      }
      Err(error) =>
      {
        failure = Some(error);
        T::from_f64(f64::NAN)
      }
    },
    before.s, last.s, T::from_f64(BOUND_TOLERANCE), MAXIMUM_ROOT_ITERATIONS);
  let s = root.map_err(|_| failure.take().unwrap_or(
    CycleError::NotForThisCycle { operation: "highest discharge pressure" }))?;
  let point = solve_on_path(&equations, s, &nearest.unknowns)?;
  let count = equations.unknown_count();
  let is_rising = slopes(
    &equations, point.chamber_pressure(), &point.unknowns[..count])?
    .chamber_pressure >= T::zero();
  if !is_rising
  {
    let mut beyond = path.clone();
    let end = beyond.len() - 1;
    beyond[end] = point;
    return limit(&beyond);
  }
  Ok(ChamberPressureLimit {
    chamber_pressure: point.chamber_pressure(),
    state: point.state,
    bound: Bound::PumpDischarge,
  })
}
