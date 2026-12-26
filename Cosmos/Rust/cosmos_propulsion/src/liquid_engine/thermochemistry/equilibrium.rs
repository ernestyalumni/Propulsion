//! Chemical equilibrium at an assigned pressure and temperature, enthalpy or
//! entropy.
//!
//! The composition of least Gibbs energy is found through its dual, a concave
//! maximization in the element potentials `pi_i = lambda_i / (R T)` (derivation
//! note, section 4). Mole fractions follow from the potentials,
//!
//! ```text
//! ln x_j = sum_i a_ij pi_i - mu_j(T)/(R T) - ln(p / p0),
//! ```
//!
//! so the only conditions left to meet are the element balances and, when the
//! enthalpy or entropy is assigned, one energy balance: at most five equations
//! for any number of species. Newton's method for them is the reduced iteration
//! of Gordon and McBride, NASA RP-1311, Eqs. 2.24-2.28, with one difference.
//! After each step the potentials are shifted along the atomic masses until
//! the mole fractions add to one. That makes every iterate a point of the
//! dual problem, whose value may only rise, and gives the step control a
//! function to test.
//!
//! The concave variable is `1/T` when the enthalpy is assigned, and `T` with
//! the potentials `T pi_i` when the entropy is; the steps are taken in those.
//!
//! Graphite enters as the bound `pi_C <= mu_gr/(R T)`. If the gas alone breaks
//! it, graphite is present, the bound holds with equality, and carbon leaves
//! the list of unknowns. No trial and error over phases is needed.
//! C++ twin: `Thermochemistry/Equilibrium.h`.

use cosmos_numerical::field::RealField;

use super::gas_state::{AssignedState, Composition, GasState};
use super::nasa_polynomial::{StandardState, TemperatureBasis};
use super::species::{
  ThermodynamicTable, CARBON, ELEMENT_COUNT, HYDROGEN, OXYGEN, SPECIES_COUNT,
  STANDARD_PRESSURE, UNIVERSAL_GAS_CONSTANT};
use super::SolutionStatus;

/// Whether solid carbon may form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CarbonPhase
{
  /// Gas only. `GasState::graphite_activity` tells whether soot was left out.
  GasOnly,
  /// Graphite forms where it lowers the Gibbs energy.
  GraphiteAllowed,
}

/// Newton iterations before a solve is given up. The longest of 570 000 solves
/// took 72, the one without graphite before it included.
pub const MAXIMUM_ITERATIONS: usize = 200;

/// Largest sum of the relative residuals of the element balances and of the
/// energy balance against the heat capacity, in machine epsilons: 9e-13 in
/// `f64`. At 300 K the potentials are of order 200, so round-off alone leaves
/// some 1e-14. A sum, unlike a maximum, cannot lose a NaN.
pub const RESIDUAL_TOLERANCE_IN_EPSILONS: f64 = 4096.0;

/// A mole fraction may always grow to this in one step (RP-1311 Eq. 3.2 uses
/// 1e-4 too). Below it a species hardly moves the balances.
pub const TRACE_MOLE_FRACTION: f64 = 1.0e-4;

/// Largest relative change of temperature in one step (RP-1311 Eq. 3.1).
pub const MAXIMUM_TEMPERATURE_STEP: f64 = 0.4;

/// Temperature of a start without a neighbour, K (RP-1311 section 3.1).
pub const COLD_START_TEMPERATURE: f64 = 3800.0;

const MAXIMUM_STEP_HALVINGS: usize = 40;
const MAXIMUM_SHIFTS: usize = 40;
/// Tolerance on `ln sum x_j`, in machine epsilons.
const SHIFT_TOLERANCE_IN_EPSILONS: f64 = 512.0;
/// A fall of the dual value smaller than this, relative to the size of its
/// terms, is round-off. In machine epsilons.
const VALUE_TOLERANCE_IN_EPSILONS: f64 = 512.0;
/// Smallest pivot relative to its diagonal entry, in machine epsilons.
const PIVOT_FLOOR_IN_EPSILONS: f64 = 8.0;
/// Smallest mole fraction a start passes on, and the weight of a species that
/// has less than this weight in it.
const START_FRACTION_FLOOR: f64 = 1.0e-25;
const START_WEIGHT_FLOOR: f64 = 1.0e-6;
/// How far a kilogram may be from one kilogram.
const MASS_TOLERANCE: f64 = 1.0e-6;

const UNKNOWN_COUNT: usize = ELEMENT_COUNT + 1;
/// Row of the energy balance; its unknown is the relative change of
/// temperature.
const THERMAL: usize = ELEMENT_COUNT;

type Vector<T> = [T; UNKNOWN_COUNT];
type Matrix<T> = [[T; UNKNOWN_COUNT]; UNKNOWN_COUNT];

/// Where an iteration begins: any temperature and any composition, even NaN.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartingPoint<T: RealField>
{
  /// K. Not used when the temperature is assigned.
  pub temperature: T,
  /// In the order of `Species`; zeros are allowed.
  pub mole_fractions: [T; SPECIES_COUNT],
}

impl<T: RealField> StartingPoint<T>
{
  /// Equal amounts of every species at 3800 K.
  pub fn cold() -> Self
  {
    Self
    {
      temperature: T::from_f64(COLD_START_TEMPERATURE),
      mole_fractions: [T::one() / T::from_f64(SPECIES_COUNT as f64);
        SPECIES_COUNT],
    }
  }

  /// The composition of a neighbouring state, at a guessed temperature.
  pub fn near(state: &GasState<T>, temperature: T) -> Self
  {
    Self { temperature, mole_fractions: state.composition.mole_fractions }
  }
}

/// The equilibrium of `element_amounts` (atoms of C, H, O, N in mol per kg of
/// mixture) at `pressure` (Pa) and one more assigned variable.
///
/// The result satisfies the element balances and the assigned variable to
/// [`RESIDUAL_TOLERANCE_IN_EPSILONS`], or its status says why there is none.
/// Because the Gibbs energy is convex, those conditions are sufficient: a
/// converged state is the global minimum over the included species.
pub fn equilibrium<T: RealField>(
  table: &ThermodynamicTable<T>,
  element_amounts: &[T; ELEMENT_COUNT],
  assigned: AssignedState<T>,
  pressure: T,
  carbon_phase: CarbonPhase,
  start: &StartingPoint<T>) -> GasState<T>
{
  if let Some(status) =
    invalid_status(table, element_amounts, assigned, pressure)
  {
    return GasState::failed(status, 0);
  }
  let gas_only =
    GasProblem::new(table, element_amounts, assigned, pressure, false);
  let solution = gas_only.solve(start);
  let has_failed = solution.status == SolutionStatus::NotConverged;
  if carbon_phase == CarbonPhase::GraphiteAllowed
    && element_amounts[CARBON] > T::zero()
    && (has_failed || gas_only.is_supersaturated_with_carbon(&solution.iterate))
  {
    // The bound on the potential of carbon is broken, or no gas can hold that
    // much carbon. Either way the optimum meets the bound with equality:
    // graphite is present.
    let with_graphite =
      GasProblem::new(table, element_amounts, assigned, pressure, true);
    let mut second = with_graphite.solve(
      &if has_failed { *start } else { solution.iterate.as_start() });
    second.iteration_count += solution.iteration_count;
    return with_graphite.gas_state(&second);
  }
  gas_only.gas_state(&solution)
}

fn invalid_status<T: RealField>(
  table: &ThermodynamicTable<T>,
  element_amounts: &[T; ELEMENT_COUNT],
  assigned: AssignedState<T>,
  pressure: T) -> Option<SolutionStatus>
{
  let invalid = Some(SolutionStatus::InvalidInput);
  if !(pressure > T::zero()) || !pressure.is_finite()
  {
    return invalid;
  }
  let mut mass = T::zero();
  for i in 0..ELEMENT_COUNT
  {
    let amount = element_amounts[i];
    if !(amount >= T::zero()) || !amount.is_finite()
    {
      return invalid;
    }
    mass = mass + amount * table.atomic_mass(i);
  }
  if !((mass - T::one()).absolute_value() <= T::from_f64(MASS_TOLERANCE))
  {
    return invalid;
  }
  let is_present = species_presence(table, element_amounts);
  for i in 0..ELEMENT_COUNT
  {
    let is_held = (0..SPECIES_COUNT)
      .any(|j| is_present[j] && table.atoms(j)[i] > T::zero());
    if element_amounts[i] > T::zero() && !is_held
    {
      return invalid;
    }
  }
  let value = match assigned
  {
    AssignedState::Temperature(value) => value,
    AssignedState::SpecificEnthalpy(value) => value,
    AssignedState::SpecificEntropy(value) => value,
  };
  if !value.is_finite()
  {
    return invalid;
  }
  if let AssignedState::Temperature(temperature) = assigned
  {
    if temperature < table.minimum_temperature()
    {
      return Some(SolutionStatus::TemperatureBelowRange);
    }
    if temperature > table.maximum_temperature()
    {
      return Some(SolutionStatus::TemperatureAboveRange);
    }
  }
  None
}

/// The included species all of whose elements are there.
fn species_presence<T: RealField>(
  table: &ThermodynamicTable<T>,
  element_amounts: &[T; ELEMENT_COUNT]) -> [bool; SPECIES_COUNT]
{
  core::array::from_fn(|j| {
    table.is_included(j)
      && (0..ELEMENT_COUNT).all(|i| {
        element_amounts[i] > T::zero() || !(table.atoms(j)[i] > T::zero())
      })
  })
}

/// A point of the dual problem: potentials whose mole fractions add to one.
#[derive(Clone, Copy)]
struct Iterate<T: RealField>
{
  temperature: T,
  potentials: [T; ELEMENT_COUNT],
  mole_fractions: [T; SPECIES_COUNT],
  logarithms: [T; SPECIES_COUNT],
  gas_amount: T,
  /// Of each gas, measured against graphite if graphite is present.
  standard_states: [StandardState<T>; SPECIES_COUNT],
  /// Zero if graphite is absent.
  graphite: StandardState<T>,
}

impl<T: RealField> Iterate<T>
{
  fn as_start(&self) -> StartingPoint<T>
  {
    StartingPoint
    {
      temperature: self.temperature, mole_fractions: self.mole_fractions }
  }
}

struct Solution<T: RealField>
{
  status: SolutionStatus,
  iteration_count: usize,
  iterate: Iterate<T>,
}

/// Second moments of the deviations of every species from the mean.
struct Moments<T: RealField>
{
  matrix: Matrix<T>,
  /// Atoms of each unknown element in the gas, mol per kg of mixture.
  gas_elements: [T; ELEMENT_COUNT],
  /// Sum of `n_j` times the response of species `j`.
  mean_response: T,
}

/// The maximization for one kilogram, with graphite present or absent.
struct GasProblem<'a, T: RealField>
{
  table: &'a ThermodynamicTable<T>,
  element_amounts: [T; ELEMENT_COUNT],
  /// Elements whose potential is unknown.
  is_unknown: [bool; ELEMENT_COUNT],
  is_present: [bool; SPECIES_COUNT],
  /// Mass of the unknown elements in a mole of each species, kg/mol.
  weights: [T; SPECIES_COUNT],
  /// Mass of the unknown elements in a kilogram of mixture.
  total_weight: T,
  /// Pa, and the logarithm of its ratio to the standard pressure.
  pressure: T,
  logarithm_of_pressure: T,
  assigned: AssignedState<T>,
  graphite_is_present: bool,
}

impl<'a, T: RealField> GasProblem<'a, T>
{
  fn new(
    table: &'a ThermodynamicTable<T>,
    element_amounts: &[T; ELEMENT_COUNT],
    assigned: AssignedState<T>,
    pressure: T,
    graphite_is_present: bool) -> Self
  {
    let zero = T::zero();
    let mut is_unknown = element_amounts.map(|amount| amount > zero);
    let is_present = species_presence(table, element_amounts);
    if graphite_is_present
    {
      is_unknown[CARBON] = false;
    }
    let mut weights = [zero; SPECIES_COUNT];
    let mut total_weight = zero;
    for i in 0..ELEMENT_COUNT
    {
      if is_unknown[i]
      {
        let mass = table.atomic_mass(i);
        total_weight = total_weight + element_amounts[i] * mass;
        for j in 0..SPECIES_COUNT
        {
          weights[j] = weights[j] + table.atoms(j)[i] * mass;
        }
      }
    }
    Self
    {
      table,
      element_amounts: *element_amounts,
      is_unknown,
      is_present,
      weights,
      total_weight,
      pressure,
      logarithm_of_pressure:
        (pressure / T::from_f64(STANDARD_PRESSURE)).natural_logarithm(),
      assigned,
      graphite_is_present,
    }
  }

  fn solve(&self, start: &StartingPoint<T>) -> Solution<T>
  {
    let epsilon = T::machine_epsilon();
    let tolerance = T::from_f64(RESIDUAL_TOLERANCE_IN_EPSILONS) * epsilon;
    let value_tolerance = T::from_f64(VALUE_TOLERANCE_IN_EPSILONS) * epsilon;
    let mut iterate = self.first_iterate(start);
    let (mut value, mut scale) = self.dual_value(&iterate);
    for iteration_count in 0..MAXIMUM_ITERATIONS
    {
      let responses = self.responses(&iterate);
      let mut moments = self.moments(&iterate, &responses);
      let mut right_side = [T::zero(); UNKNOWN_COUNT];
      let mut residual = T::zero();
      for i in 0..ELEMENT_COUNT
      {
        if self.is_unknown[i]
        {
          right_side[i] = self.element_amounts[i] - moments.gas_elements[i];
          residual = residual
            + right_side[i].absolute_value() / self.element_amounts[i];
        }
      }
      let heat_capacity = self.frozen_heat_capacity(&iterate);
      let excess = self.thermal_excess(&iterate, moments.mean_response);
      let mut status = SolutionStatus::Converged;
      if let AssignedState::Temperature(_) = self.assigned
      {
        fix_temperature(&mut moments.matrix);
      }
      else if excess > T::zero()
        && iterate.temperature >= self.table.maximum_temperature()
      {
        fix_temperature(&mut moments.matrix);
        status = SolutionStatus::TemperatureAboveRange;
      }
      else if excess < T::zero()
        && iterate.temperature <= self.table.minimum_temperature()
      {
        fix_temperature(&mut moments.matrix);
        status = SolutionStatus::TemperatureBelowRange;
      }
      else
      {
        moments.matrix[THERMAL][THERMAL] =
          moments.matrix[THERMAL][THERMAL] + heat_capacity;
        right_side[THERMAL] = excess;
        residual = residual + excess.absolute_value() / heat_capacity;
      }
      if residual <= tolerance
      {
        return Solution { status, iteration_count, iterate };
      }

      let direction = solve_positive_definite(&moments.matrix, &right_side);
      let changes = self.logarithmic_changes(&moments, &responses, &direction);
      let mut step = first_step_length(&iterate, &changes, direction[THERMAL]);
      let mut is_accepted = false;
      for _ in 0..MAXIMUM_STEP_HALVINGS
      {
        let trial = self.advanced(&iterate, &direction, step);
        let (trial_value, trial_scale) = self.dual_value(&trial);
        if trial_value >= value - value_tolerance * scale
        {
          iterate = trial;
          value = trial_value;
          scale = trial_scale;
          is_accepted = true;
          break;
        }
        step = step / T::from_f64(2.0);
      }
      if !is_accepted
      {
        return Solution
        {
          status: SolutionStatus::NotConverged, iteration_count, iterate };
      }
    }
    Solution
    {
      status: SolutionStatus::NotConverged,
      iteration_count: MAXIMUM_ITERATIONS,
      iterate,
    }
  }

  /// Potentials that fit the starting composition best, with the composition
  /// as weight, at the assigned or starting temperature.
  fn first_iterate(&self, start: &StartingPoint<T>) -> Iterate<T>
  {
    let temperature = match self.assigned
    {
      AssignedState::Temperature(temperature) => temperature,
      _ => self.within_range(start.temperature),
    };
    let (standard_states, graphite) = self.standard_states(temperature);
    let floor = T::from_f64(START_FRACTION_FLOOR);
    let mut matrix = [[T::zero(); UNKNOWN_COUNT]; UNKNOWN_COUNT];
    let mut right_side = [T::zero(); UNKNOWN_COUNT];
    for j in 0..SPECIES_COUNT
    {
      if !self.is_present[j] { continue; }
      let atoms = self.table.atoms(j);
      // In this order a NaN becomes the floor.
      let fraction = floor.maximum(start.mole_fractions[j]);
      let weight = fraction.maximum(T::from_f64(START_WEIGHT_FLOOR));
      let potential = standard_states[j].chemical_potential()
        + self.logarithm_of_pressure + fraction.natural_logarithm();
      for i in 0..ELEMENT_COUNT
      {
        right_side[i] = right_side[i] + weight * atoms[i] * potential;
        for k in 0..ELEMENT_COUNT
        {
          matrix[i][k] = matrix[i][k] + weight * atoms[i] * atoms[k];
        }
      }
    }
    for i in 0..ELEMENT_COUNT
    {
      if !self.is_unknown[i]
      {
        fix_unknown(&mut matrix, i);
        right_side[i] = T::zero();
      }
    }
    fix_unknown(&mut matrix, THERMAL);
    let solution = solve_positive_definite(&matrix, &right_side);
    let potentials = core::array::from_fn(|i| solution[i]);
    self.normalized(temperature, &potentials, standard_states, graphite)
  }

  /// A NaN becomes the lower end.
  fn within_range(&self, temperature: T) -> T
  {
    self.table.minimum_temperature().maximum(temperature)
      .minimum(self.table.maximum_temperature())
  }

  fn standard_states(&self, temperature: T)
    -> ([StandardState<T>; SPECIES_COUNT], StandardState<T>)
  {
    let basis = TemperatureBasis::new(temperature);
    let graphite = if self.graphite_is_present
    {
      self.table.graphite(&basis)
    }
    else
    {
      StandardState::zero()
    };
    let mut states = [StandardState::zero(); SPECIES_COUNT];
    for j in 0..SPECIES_COUNT
    {
      if self.is_present[j]
      {
        states[j] = self.table.standard_state(j, &basis)
          .relative_to(&graphite, self.table.atoms(j)[CARBON]);
      }
    }
    (states, graphite)
  }

  /// Shifts the potentials by `t` times the atomic masses until the mole
  /// fractions add to one.
  ///
  /// `ln S(t)` with `S(t) = sum_j exp(z_j + t w_j)` is convex and rising with
  /// slope `<w>`, so Newton's method converges from any start.
  fn normalized(
    &self,
    temperature: T,
    potentials: &[T; ELEMENT_COUNT],
    standard_states: [StandardState<T>; SPECIES_COUNT],
    graphite: StandardState<T>) -> Iterate<T>
  {
    let zero = T::zero();
    let mut exponents = [zero; SPECIES_COUNT];
    for j in 0..SPECIES_COUNT
    {
      if self.is_present[j]
      {
        exponents[j] = self.atom_sum(j, potentials)
          - standard_states[j].chemical_potential()
          - self.logarithm_of_pressure;
      }
    }
    let tolerance =
      T::from_f64(SHIFT_TOLERANCE_IN_EPSILONS) * T::machine_epsilon();
    let mut shift = zero;
    let mut mole_fractions = [zero; SPECIES_COUNT];
    let mut logarithms = [zero; SPECIES_COUNT];
    let mut mean_weight = zero;
    let mut is_last = false;
    for _ in 0..MAXIMUM_SHIFTS
    {
      let mut largest = zero;
      let mut is_first = true;
      for j in 0..SPECIES_COUNT
      {
        if self.is_present[j]
        {
          logarithms[j] = exponents[j] + shift * self.weights[j];
          if is_first || logarithms[j] > largest
          {
            largest = logarithms[j];
            is_first = false;
          }
        }
      }
      let mut sum = zero;
      let mut moment = zero;
      for j in 0..SPECIES_COUNT
      {
        if self.is_present[j]
        {
          mole_fractions[j] = (logarithms[j] - largest).exponential();
          sum = sum + mole_fractions[j];
          moment = moment + mole_fractions[j] * self.weights[j];
        }
      }
      mean_weight = moment / sum;
      let logarithm_of_sum = largest + sum.natural_logarithm();
      for j in 0..SPECIES_COUNT
      {
        mole_fractions[j] = mole_fractions[j] / sum;
      }
      if is_last
      {
        break;
      }
      // One step more than the test asks for. What is left of `ln S` changes
      // `ln x_j` by `w_j / <w>`, 14 for a trace of N2 in hydrogen, and could
      // keep the element balances from closing.
      is_last = logarithm_of_sum.absolute_value() <= tolerance;
      shift = shift - logarithm_of_sum / mean_weight;
    }
    Iterate
    {
      temperature,
      potentials: core::array::from_fn(|i| {
        if self.is_unknown[i]
        {
          potentials[i] + shift * self.table.atomic_mass(i)
        }
        else
        {
          zero
        }
      }),
      mole_fractions,
      logarithms,
      gas_amount: self.total_weight / mean_weight,
      standard_states,
      graphite,
    }
  }

  /// `sum_i a_ij v_i`.
  fn atom_sum(&self, j: usize, vector: &[T; ELEMENT_COUNT]) -> T
  {
    let atoms = self.table.atoms(j);
    atoms[0] * vector[0] + atoms[1] * vector[1] + atoms[2] * vector[2]
      + atoms[3] * vector[3]
  }

  /// The dual value and the size of its terms. The solution maximizes it.
  fn dual_value(&self, iterate: &Iterate<T>) -> (T, T)
  {
    let mut value = T::zero();
    let mut scale = T::zero();
    for i in 0..ELEMENT_COUNT
    {
      if self.is_unknown[i]
      {
        let term = self.element_amounts[i] * iterate.potentials[i];
        value = value + term;
        scale = scale + term.absolute_value();
      }
    }
    let solid =
      self.graphite_carbon() * iterate.graphite.chemical_potential();
    value = value + solid;
    scale = scale + solid.absolute_value();
    let gas_constant = T::from_f64(UNIVERSAL_GAS_CONSTANT);
    match self.assigned
    {
      AssignedState::Temperature(_) => (value, scale),
      AssignedState::SpecificEnthalpy(enthalpy) =>
      {
        let term = enthalpy / (gas_constant * iterate.temperature);
        (value - term, scale + term.absolute_value())
      },
      AssignedState::SpecificEntropy(entropy) =>
      {
        let term = entropy / gas_constant;
        (
          iterate.temperature * (value + term),
          iterate.temperature * (scale + term.absolute_value()),
        )
      },
    }
  }

  /// All carbon of the mixture if graphite is present, else none, mol/kg.
  fn graphite_carbon(&self) -> T
  {
    if self.graphite_is_present
    {
      return self.element_amounts[CARBON];
    }
    T::zero()
  }

  /// What a relative rise of temperature adds to `ln x_j` at fixed unknowns:
  /// the enthalpy over `R T`, or the entropy over `R` when that is assigned.
  fn responses(&self, iterate: &Iterate<T>) -> [T; SPECIES_COUNT]
  {
    let entropy_is_assigned =
      matches!(self.assigned, AssignedState::SpecificEntropy(_));
    core::array::from_fn(|j| {
      let enthalpy = iterate.standard_states[j].enthalpy;
      if entropy_is_assigned
      {
        return enthalpy - self.atom_sum(j, &iterate.potentials);
      }
      enthalpy
    })
  }

  /// `sum_j n_j d_j d_j^T` for the deviations `d_ij = a_ij - w_j g_i / B` and
  /// `q_j - w_j <q>`, with `g g^T / n` added to the element block.
  ///
  /// The deviations are orthogonal to the atomic masses, so the first matrix
  /// is singular in that direction; the added term fixes it and leaves the
  /// solution alone (derivation note, section 4.4).
  fn moments(&self, iterate: &Iterate<T>, responses: &[T; SPECIES_COUNT])
    -> Moments<T>
  {
    let zero = T::zero();
    let mut gas_elements = [zero; ELEMENT_COUNT];
    let mut mean_response = zero;
    for j in 0..SPECIES_COUNT
    {
      if !self.is_present[j] { continue; }
      let amount = iterate.gas_amount * iterate.mole_fractions[j];
      let atoms = self.table.atoms(j);
      for i in 0..ELEMENT_COUNT
      {
        if self.is_unknown[i]
        {
          gas_elements[i] = gas_elements[i] + amount * atoms[i];
        }
      }
      mean_response = mean_response + amount * responses[j];
    }
    let mut matrix = [[zero; UNKNOWN_COUNT]; UNKNOWN_COUNT];
    for j in 0..SPECIES_COUNT
    {
      if !self.is_present[j] { continue; }
      let amount = iterate.gas_amount * iterate.mole_fractions[j];
      let atoms = self.table.atoms(j);
      let share = self.weights[j] / self.total_weight;
      let deviations: Vector<T> = core::array::from_fn(|i| {
        if i == THERMAL
        {
          responses[j] - share * mean_response
        }
        else if self.is_unknown[i]
        {
          atoms[i] - share * gas_elements[i]
        }
        else
        {
          zero
        }
      });
      for i in 0..UNKNOWN_COUNT
      {
        for k in 0..=i
        {
          matrix[i][k] =
            matrix[i][k] + amount * deviations[i] * deviations[k];
        }
      }
    }
    // Keeps a pivot positive when every species of an element has underflowed.
    let smallest = T::machine_epsilon() * T::machine_epsilon();
    for i in 0..ELEMENT_COUNT
    {
      if self.is_unknown[i]
      {
        for k in 0..=i
        {
          matrix[i][k] = matrix[i][k]
            + gas_elements[i] * gas_elements[k] / iterate.gas_amount;
        }
        matrix[i][i] = matrix[i][i] + smallest * self.element_amounts[i];
      }
    }
    for i in 0..UNKNOWN_COUNT
    {
      for k in 0..i
      {
        matrix[k][i] = matrix[i][k];
      }
    }
    for i in 0..ELEMENT_COUNT
    {
      if !self.is_unknown[i]
      {
        fix_unknown(&mut matrix, i);
      }
    }
    Moments { matrix, gas_elements, mean_response }
  }

  /// First-order change of `ln x_j` for changes `direction` of the unknowns.
  fn logarithmic_changes(
    &self,
    moments: &Moments<T>,
    responses: &[T; SPECIES_COUNT],
    direction: &Vector<T>) -> [T; SPECIES_COUNT]
  {
    let elements: [T; ELEMENT_COUNT] = core::array::from_fn(|i| direction[i]);
    let mut mean = moments.mean_response * direction[THERMAL];
    for i in 0..ELEMENT_COUNT
    {
      mean = mean + moments.gas_elements[i] * elements[i];
    }
    core::array::from_fn(|j| {
      if !self.is_present[j]
      {
        return T::zero();
      }
      self.atom_sum(j, &elements) + responses[j] * direction[THERMAL]
        - self.weights[j] * mean / self.total_weight
    })
  }

  /// Heat capacity at fixed composition over `R`, mol/kg.
  fn frozen_heat_capacity(&self, iterate: &Iterate<T>) -> T
  {
    let mut sum = T::zero();
    for j in 0..SPECIES_COUNT
    {
      sum = sum + iterate.mole_fractions[j]
        * iterate.standard_states[j].heat_capacity;
    }
    iterate.gas_amount * sum
      + self.graphite_carbon() * iterate.graphite.heat_capacity
  }

  /// Assigned minus present enthalpy over `R T`, or entropy over `R`, mol/kg.
  fn thermal_excess(&self, iterate: &Iterate<T>, mean_response: T) -> T
  {
    let gas_constant = T::from_f64(UNIVERSAL_GAS_CONSTANT);
    let carbon = self.graphite_carbon();
    match self.assigned
    {
      AssignedState::Temperature(_) => T::zero(),
      AssignedState::SpecificEnthalpy(enthalpy) =>
        enthalpy / (gas_constant * iterate.temperature)
          - mean_response - carbon * iterate.graphite.enthalpy,
      AssignedState::SpecificEntropy(entropy) =>
        entropy / gas_constant
          - mean_response - carbon * iterate.graphite.entropy,
    }
  }

  /// The point a `step` along `direction`, in the variables in which the
  /// problem is concave: `(pi, 1/T)` or `(T pi, T)`.
  fn advanced(
    &self,
    iterate: &Iterate<T>,
    direction: &Vector<T>,
    step: T) -> Iterate<T>
  {
    let one = T::one();
    let change = step * direction[THERMAL];
    let mut factor = one;
    let temperature = match self.assigned
    {
      AssignedState::Temperature(_) => iterate.temperature,
      AssignedState::SpecificEnthalpy(_) =>
        self.within_range(iterate.temperature / (one - change)),
      AssignedState::SpecificEntropy(_) =>
      {
        let next = self.within_range(iterate.temperature * (one + change));
        factor = iterate.temperature / next;
        next
      },
    };
    let potentials = core::array::from_fn(
      |i| (iterate.potentials[i] + step * direction[i]) * factor);
    let (standard_states, graphite) = if temperature == iterate.temperature
    {
      (iterate.standard_states, iterate.graphite)
    }
    else
    {
      self.standard_states(temperature)
    };
    self.normalized(temperature, &potentials, standard_states, graphite)
  }

  /// Whether graphite would lower the Gibbs energy of a gas without it.
  fn is_supersaturated_with_carbon(&self, iterate: &Iterate<T>) -> bool
  {
    if !self.is_unknown[CARBON]
    {
      return false;
    }
    let graphite = self.table.graphite(
      &TemperatureBasis::new(iterate.temperature)).chemical_potential();
    let round_off =
      T::from_f64(VALUE_TOLERANCE_IN_EPSILONS) * T::machine_epsilon();
    iterate.potentials[CARBON]
      > graphite + round_off * (T::one() + graphite.absolute_value())
  }

  /// Properties at the solution (derivation note, section 5).
  fn gas_state(&self, solution: &Solution<T>) -> GasState<T>
  {
    if solution.status != SolutionStatus::Converged
    {
      return GasState::failed(solution.status, solution.iteration_count);
    }
    let zero = T::zero();
    let one = T::one();
    let iterate = &solution.iterate;
    let gas_constant = T::from_f64(UNIVERSAL_GAS_CONSTANT);
    let (temperature, moles) = (iterate.temperature, iterate.gas_amount);
    let carbon = self.graphite_carbon();

    // Response of every ln x_j to ln T at fixed p, and to ln p at fixed T.
    let enthalpies: [T; SPECIES_COUNT] =
      core::array::from_fn(|j| iterate.standard_states[j].enthalpy);
    let to_temperature = self.equilibrium_response(iterate, &enthalpies);
    let to_pressure =
      self.equilibrium_response(iterate, &[-one; SPECIES_COUNT]);
    let mut heat_capacity = zero;
    let mut mixed = zero;
    let mut pressure_moment = zero;
    let mut enthalpy = zero;
    let mut entropy = zero;
    let mut molar_mass = zero;
    let mut gas_carbon = zero;
    for j in 0..SPECIES_COUNT
    {
      if !self.is_present[j] { continue; }
      let fraction = iterate.mole_fractions[j];
      let state = &iterate.standard_states[j];
      heat_capacity =
        heat_capacity + fraction * to_temperature[j] * to_temperature[j];
      mixed = mixed + fraction * to_temperature[j] * to_pressure[j];
      pressure_moment =
        pressure_moment + fraction * to_pressure[j] * to_pressure[j];
      enthalpy = enthalpy + fraction * state.enthalpy;
      entropy = entropy + fraction
        * (state.entropy - iterate.logarithms[j] - self.logarithm_of_pressure);
      molar_mass = molar_mass + fraction * self.table.molar_mass(j);
      gas_carbon = gas_carbon + fraction * self.table.atoms(j)[CARBON];
    }
    let frozen_heat_capacity =
      gas_constant * self.frozen_heat_capacity(iterate);
    let heat_capacity =
      frozen_heat_capacity + gas_constant * moles * heat_capacity;
    let thermal_expansion = one - mixed;
    let compressibility = one + pressure_moment;
    let isentropic_exponent = one
      / (compressibility - moles * gas_constant * thermal_expansion
        * thermal_expansion / heat_capacity);
    let pressure_over_density = moles * gas_constant * temperature;

    let basis = TemperatureBasis::new(temperature);
    let graphite_potential = self.table.graphite(&basis).chemical_potential();
    let mut potentials = iterate.potentials;
    let mut graphite_amount = zero;
    let mut graphite_activity = zero;
    if self.graphite_is_present
    {
      potentials[CARBON] = graphite_potential;
      graphite_amount = carbon - moles * gas_carbon;
      if graphite_amount < zero
      {
        // Convexity rules this out past round-off, unless graphite was only a
        // way out of a gas-only solve that failed.
        let round_off =
          T::from_f64(RESIDUAL_TOLERANCE_IN_EPSILONS) * T::machine_epsilon();
        if graphite_amount < -round_off * carbon
        {
          return GasState::failed(
            SolutionStatus::NotConverged, solution.iteration_count);
        }
        graphite_amount = zero;
      }
      graphite_activity = one;
    }
    else if self.is_unknown[CARBON]
    {
      graphite_activity =
        (potentials[CARBON] - graphite_potential).exponential();
    }
    let mut liquid_water_activity = zero;
    if self.is_unknown[HYDROGEN] && self.is_unknown[OXYGEN]
    {
      if let Some(liquid) = self.table.liquid_water_potential(&basis)
      {
        liquid_water_activity = (T::from_f64(2.0) * potentials[HYDROGEN]
          + potentials[OXYGEN] - liquid).exponential();
      }
    }
    GasState
    {
      status: SolutionStatus::Converged,
      iteration_count: solution.iteration_count,
      temperature,
      pressure: self.pressure,
      composition: Composition
      {
        mole_fractions: iterate.mole_fractions,
        gas_amount: moles,
        graphite_amount,
      },
      element_amounts: self.element_amounts,
      element_potentials: potentials,
      molar_mass,
      density: self.pressure / pressure_over_density,
      specific_enthalpy: gas_constant * temperature
        * (moles * enthalpy + carbon * iterate.graphite.enthalpy),
      specific_entropy: gas_constant
        * (moles * entropy + carbon * iterate.graphite.entropy),
      frozen_heat_capacity,
      heat_capacity,
      thermal_expansion,
      compressibility,
      isentropic_exponent,
      speed_of_sound: (isentropic_exponent * pressure_over_density)
        .square_root(),
      graphite_activity,
      liquid_water_activity,
    }
  }

  /// Change of every `ln x_j` when a variable that adds `responses` to them at
  /// fixed potentials rises by one, and the elements stay balanced.
  fn equilibrium_response(
    &self,
    iterate: &Iterate<T>,
    responses: &[T; SPECIES_COUNT]) -> [T; SPECIES_COUNT]
  {
    let mut moments = self.moments(iterate, responses);
    let mut right_side = [T::zero(); UNKNOWN_COUNT];
    for i in 0..ELEMENT_COUNT
    {
      right_side[i] = -moments.matrix[i][THERMAL];
    }
    fix_temperature(&mut moments.matrix);
    let mut direction = solve_positive_definite(&moments.matrix, &right_side);
    direction[THERMAL] = T::one();
    self.logarithmic_changes(&moments, responses, &direction)
  }
}

/// Replaces an equation by "the change of this unknown is its right side".
fn fix_unknown<T: RealField>(matrix: &mut Matrix<T>, unknown: usize)
{
  for k in 0..UNKNOWN_COUNT
  {
    matrix[unknown][k] = T::zero();
    matrix[k][unknown] = T::zero();
  }
  matrix[unknown][unknown] = T::one();
}

fn fix_temperature<T: RealField>(matrix: &mut Matrix<T>)
{
  fix_unknown(matrix, THERMAL);
}

/// The fraction of a Newton step to try first.
///
/// The linear equations ask species `j` to grow by the factor `1 + d_j`, with
/// `d_j` the change of `ln x_j`; the exponential reaches that factor already at
/// `ln(1 + d_j)`. So a growth is cut to that, unless the species stays below
/// the trace level. A falling species needs no limit.
fn first_step_length<T: RealField>(
  iterate: &Iterate<T>,
  changes: &[T; SPECIES_COUNT],
  temperature_change: T) -> T
{
  let mut step = T::one();
  let trace = T::from_f64(TRACE_MOLE_FRACTION).natural_logarithm();
  for j in 0..SPECIES_COUNT
  {
    if changes[j] > T::zero()
    {
      let allowed = logarithm_of_one_plus(changes[j])
        .maximum(trace - iterate.logarithms[j]);
      if step * changes[j] > allowed
      {
        step = allowed / changes[j];
      }
    }
  }
  let largest = T::from_f64(MAXIMUM_TEMPERATURE_STEP);
  if step * temperature_change.absolute_value() > largest
  {
    step = largest / temperature_change.absolute_value();
  }
  step
}

/// `ln(1 + d)` for `d > 0`, right to the last digits also where `1 + d` rounds:
/// the error of the sum cancels in `ln(y) / (y - 1)`. Without that a change
/// below round-off would allow a step of zero.
fn logarithm_of_one_plus<T: RealField>(change: T) -> T
{
  let sum = T::one() + change;
  if sum == T::one()
  {
    return change;
  }
  change * sum.natural_logarithm() / (sum - T::one())
}

/// Solves a symmetric positive definite system by `L D L^T`.
///
/// No pivot falls below a few machine epsilons of its diagonal entry. When the
/// major species do not span the elements, as in pure steam, a pivot is zero
/// to round-off; the floor keeps the direction one of ascent.
fn solve_positive_definite<T: RealField>(
  matrix: &Matrix<T>,
  right_side: &Vector<T>) -> Vector<T>
{
  let floor = T::from_f64(PIVOT_FLOOR_IN_EPSILONS) * T::machine_epsilon();
  let mut lower = [[T::zero(); UNKNOWN_COUNT]; UNKNOWN_COUNT];
  let mut pivots = [T::zero(); UNKNOWN_COUNT];
  let mut solution = *right_side;
  for k in 0..UNKNOWN_COUNT
  {
    let mut pivot = matrix[k][k];
    for m in 0..k
    {
      pivot = pivot - lower[k][m] * lower[k][m] * pivots[m];
    }
    pivots[k] = pivot.maximum(floor * matrix[k][k]);
    for i in (k + 1)..UNKNOWN_COUNT
    {
      let mut entry = matrix[i][k];
      for m in 0..k
      {
        entry = entry - lower[i][m] * lower[k][m] * pivots[m];
      }
      lower[i][k] = entry / pivots[k];
    }
  }
  for i in 0..UNKNOWN_COUNT
  {
    for m in 0..i
    {
      solution[i] = solution[i] - lower[i][m] * solution[m];
    }
  }
  for i in (0..UNKNOWN_COUNT).rev()
  {
    solution[i] = solution[i] / pivots[i];
    for m in (i + 1)..UNKNOWN_COUNT
    {
      solution[i] = solution[i] - lower[m][i] * solution[m];
    }
  }
  solution
}

#[cfg(test)]
mod tests
{
  use super::*;
  use super::super::gas_state::element_amounts_of;
  use super::super::species::{Species, ATOMIC_MASSES, NITROGEN};

  type Amounts = [f64; ELEMENT_COUNT];

  const METHANE: [f64; 2] = [1.0, 4.0];
  const HYDROGEN_GAS: [f64; 2] = [0.0, 2.0];
  const KEROSENE: [f64; 2] = [1.0, 1.95];
  const FUELS: [[f64; 2]; 3] = [METHANE, HYDROGEN_GAS, KEROSENE];

  /// A kilogram of `fuel` = [C, H] with oxygen and a mass fraction of nitrogen.
  fn mixture(fuel: [f64; 2], mixture_ratio: f64, nitrogen: f64) -> Amounts
  {
    let fuel_mass = (1.0 - nitrogen) / (1.0 + mixture_ratio);
    let formula_mass =
      fuel[0] * ATOMIC_MASSES[CARBON] + fuel[1] * ATOMIC_MASSES[HYDROGEN];
    [
      fuel_mass * fuel[0] / formula_mass,
      fuel_mass * fuel[1] / formula_mass,
      mixture_ratio * fuel_mass / ATOMIC_MASSES[OXYGEN],
      nitrogen / ATOMIC_MASSES[NITROGEN],
    ]
  }

  fn cold_solve(
    table: &ThermodynamicTable<f64>,
    amounts: &Amounts,
    assigned: AssignedState<f64>,
    pressure: f64,
    phase: CarbonPhase) -> GasState<f64>
  {
    equilibrium(
      table, amounts, assigned, pressure, phase, &StartingPoint::cold())
  }

  fn at(
    amounts: &Amounts,
    temperature: f64,
    pressure: f64,
    phase: CarbonPhase) -> GasState<f64>
  {
    let table = ThermodynamicTable::new();
    let state = cold_solve(&table, amounts,
      AssignedState::Temperature(temperature), pressure, phase);
    assert!(state.is_converged(), "{temperature} {pressure} {state:?}");
    state
  }

  /// The conditions for the least Gibbs energy, checked from the result alone:
  /// atoms balance, the mole fractions add to one, and every chemical
  /// potential, trace species included, is the sum of its element potentials.
  fn assert_is_equilibrium(
    table: &ThermodynamicTable<f64>,
    amounts: &Amounts,
    state: &GasState<f64>)
  {
    let found = element_amounts_of(table, &state.composition);
    for i in 0..ELEMENT_COUNT
    {
      assert!((found[i] - amounts[i]).abs() <= 2.0e-12 * amounts[i]);
    }
    let sum: f64 = state.composition.mole_fractions.iter().sum();
    assert!((sum - 1.0).abs() < 1.0e-14);
    assert!(state.composition.graphite_amount >= 0.0);
    let basis = TemperatureBasis::new(state.temperature);
    let logarithm = (state.pressure / STANDARD_PRESSURE).ln();
    for j in 0..SPECIES_COUNT
    {
      let fraction = state.composition.mole_fractions[j];
      if fraction < 1.0e-290 { continue; }
      let potential = table.standard_state(j, &basis).chemical_potential()
        + fraction.ln() + logarithm;
      let combination: f64 = (0..ELEMENT_COUNT)
        .map(|i| table.atoms(j)[i] * state.element_potentials[i]).sum();
      assert!((potential - combination).abs()
        < 1.0e-12 * (1.0 + potential.abs()), "species {j}");
    }
    let graphite = table.graphite(&basis).chemical_potential();
    if state.composition.graphite_amount > 0.0
    {
      assert!((state.element_potentials[CARBON] - graphite).abs() < 1.0e-12);
    }
  }

  #[test]
  fn converges_from_a_cold_start_over_the_whole_domain()
  {
    // O/F 0.1-100, 0.01-1000 bar, 300-6000 K, the ends of every polynomial
    // interval, exact stoichiometry and a trace of nitrogen included.
    let table = ThermodynamicTable::<f64>::new();
    let ratios = [0.1, 0.3, 1.0, 2.4, 3.6, 3.9892634920080843,
      7.936682739051928, 12.0, 100.0];
    let temperatures = [300.0, 420.0, 600.0, 1000.0, 1001.0, 2000.0, 3500.0,
      6000.0];
    let mut largest_count = 0;
    for (fuel, nitrogen) in FUELS.into_iter().zip([0.05, 0.0, 1.0e-9])
    {
      for ratio in ratios
      {
        let amounts = mixture(fuel, ratio, nitrogen);
        for pressure in [1.0e3, 1.0e5, 1.0e8]
        {
          for temperature in temperatures
          {
            for phase in [CarbonPhase::GasOnly, CarbonPhase::GraphiteAllowed]
            {
              let state = cold_solve(&table, &amounts,
                AssignedState::Temperature(temperature), pressure, phase);
              assert!(state.is_converged());
              assert_eq!(state.pressure, pressure);
              assert_is_equilibrium(&table, &amounts, &state);
              largest_count = largest_count.max(state.iteration_count);
              for assigned in [
                AssignedState::SpecificEnthalpy(state.specific_enthalpy),
                AssignedState::SpecificEntropy(state.specific_entropy)]
              {
                let again =
                  cold_solve(&table, &amounts, assigned, pressure, phase);
                // The last digit decides whether an end of the range is in it.
                if temperature == 300.0 || temperature == 6000.0
                {
                  assert_ne!(again.status, SolutionStatus::NotConverged);
                  continue;
                }
                assert!(again.is_converged());
                assert!((again.temperature / temperature - 1.0).abs()
                  < 1.0e-10);
                largest_count = largest_count.max(again.iteration_count);
              }
            }
          }
        }
      }
    }
    // The finer scan of the derivation note (570 000 solves) needed 72.
    assert!(largest_count < 80, "{largest_count}");
  }

  /// Gibbs energy over R T of amounts in mol/kg, straight from the definition.
  fn gibbs_energy(
    table: &ThermodynamicTable<f64>,
    amounts: &[f64; SPECIES_COUNT],
    temperature: f64,
    pressure: f64) -> f64
  {
    let basis = TemperatureBasis::new(temperature);
    let total: f64 = amounts.iter().sum();
    (0..SPECIES_COUNT).filter(|&j| amounts[j] > 0.0).map(|j| {
      amounts[j] * (table.standard_state(j, &basis).chemical_potential()
        + (amounts[j] / total * pressure / STANDARD_PRESSURE).ln())
    }).sum()
  }

  #[test]
  fn no_reaction_lowers_the_gibbs_energy()
  {
    // Every species forms from CO, H2O, H2 and N2 by one balanced reaction.
    // Together these span all feasible changes of composition.
    let table = ThermodynamicTable::<f64>::new();
    let mut tested = 0;
    for (amounts, temperature, pressure) in [
      (mixture(METHANE, 3.6, 0.02), 3760.0, 3.0e7),
      (mixture(METHANE, 0.3, 0.02), 900.0, 1.0e7),
      (mixture(HYDROGEN_GAS, 6.0, 0.05), 3500.0, 2.0e7),
      (mixture(KEROSENE, 2.4, 0.01), 5000.0, 1.0e5)]
    {
      let state = at(&amounts, temperature, pressure, CarbonPhase::GasOnly);
      let moles = state.composition.mole_fractions
        .map(|x| x * state.composition.gas_amount);
      let least = gibbs_energy(&table, &moles, temperature, pressure);
      for j in 0..SPECIES_COUNT
      {
        let atoms = table.atoms(j);
        let mut change = [0.0; SPECIES_COUNT];
        change[j] += 1.0;
        change[Species::CarbonMonoxide.index()] -= atoms[CARBON];
        change[Species::Water.index()] -= atoms[OXYGEN] - atoms[CARBON];
        change[Species::Hydrogen.index()] -=
          atoms[HYDROGEN] / 2.0 - atoms[OXYGEN] + atoms[CARBON];
        change[Species::Nitrogen.index()] -= atoms[NITROGEN] / 2.0;
        let extent = (0..SPECIES_COUNT).filter(|&k| change[k] != 0.0)
          .map(|k| moles[k] / f64::abs(change[k]))
          .fold(f64::INFINITY, f64::min);
        if !extent.is_finite() || extent < 1.0e-5 * state.composition.gas_amount
        {
          continue;
        }
        for direction in [-0.03, -0.01, 0.01, 0.03]
        {
          let moved = core::array::from_fn(
            |k| moles[k] + direction * extent * change[k]);
          let energy = gibbs_energy(&table, &moved, temperature, pressure);
          assert!(energy > least, "species {j} at {direction}");
          tested += 1;
        }
      }
    }
    assert!(tested > 100, "{tested}");
  }

  #[test]
  fn reaction_derivatives_agree_with_finite_differences()
  {
    let table = ThermodynamicTable::<f64>::new();
    let both = [CarbonPhase::GasOnly, CarbonPhase::GraphiteAllowed];
    let mut with_graphite = 0;
    for (amounts, temperature, pressure) in [
      (mixture(METHANE, 3.6, 0.0), 3760.0, 3.0e7),
      (mixture(METHANE, 0.3, 0.02), 1150.0, 3.0e7),
      (mixture(HYDROGEN_GAS, 6.0, 0.0), 3300.0, 1.0e6),
      (mixture(HYDROGEN_GAS, 7.936682739051928, 0.0), 1800.0, 1.0e5),
      (mixture(KEROSENE, 0.9, 0.0), 1500.0, 1.0e7),
      (mixture(KEROSENE, 40.0, 0.05), 700.0, 1.0e4),
      (mixture(METHANE, 2.0, 0.0), 5800.0, 1.0e3)]
    {
      for phase in both
      {
        let solve = |assigned, p: f64| {
          let state = cold_solve(&table, &amounts, assigned, p, phase);
          assert!(state.is_converged());
          state
        };
        let here = solve(AssignedState::Temperature(temperature), pressure);
        with_graphite += (here.composition.graphite_amount > 0.0) as usize;
        let step: f64 = 1.0e-4;
        let volume = |state: &GasState<f64>| -state.density.ln();
        let hot =
          solve(AssignedState::Temperature(temperature * step.exp()), pressure);
        let cold = solve(
          AssignedState::Temperature(temperature * (-step).exp()), pressure);
        let slope = (hot.specific_enthalpy - cold.specific_enthalpy)
          / (hot.temperature - cold.temperature);
        assert!((slope / here.heat_capacity - 1.0).abs() < 1.0e-6);
        let slope = (volume(&hot) - volume(&cold)) / (2.0 * step);
        assert!((slope - here.thermal_expansion).abs() < 1.0e-6);

        let assigned = AssignedState::Temperature(temperature);
        let (high, low) = (solve(assigned, pressure * step.exp()),
          solve(assigned, pressure * (-step).exp()));
        let slope = -(volume(&high) - volume(&low)) / (2.0 * step);
        assert!((slope - here.compressibility).abs() < 1.0e-6);

        let assigned = AssignedState::SpecificEntropy(here.specific_entropy);
        let (high, low) = (solve(assigned, pressure * step.exp()),
          solve(assigned, pressure * (-step).exp()));
        let slope = 2.0 * step / (high.density / low.density).ln();
        assert!((slope / here.isentropic_exponent - 1.0).abs() < 1.0e-6);
        let slope = (high.temperature / low.temperature).ln() / (2.0 * step);
        assert!((slope - here.isentropic_temperature_exponent()).abs()
          < 1.0e-6);
        // dh = T ds + v dp, so v = (dh/dp)_s.
        let slope = (high.specific_enthalpy - low.specific_enthalpy)
          / (high.pressure - low.pressure);
        assert!((slope * here.density - 1.0).abs() < 1.0e-6);

        assert!(here.heat_capacity >= here.frozen_heat_capacity);
        assert!(here.compressibility >= 1.0);
        assert!(here.isentropic_exponent <= here.frozen_heat_capacity_ratio());
      }
    }
    assert_eq!(with_graphite, 2);
  }

  #[test]
  fn dissociating_hydrogen_follows_its_closed_form()
  {
    // H2 = 2 H with degree of dissociation y: K = 4 y^2/(1 - y^2) p/p0, so
    // y = (K/(K + 4 p/p0))^(1/2), dy/dln T = y (1 - y^2) dH/(2 R T) and
    // dy/dln p = -y (1 - y^2)/2. All derivatives of the mixture follow.
    let table = ThermodynamicTable::<f64>::with_species(
      &[Species::Hydrogen, Species::HydrogenAtom]).unwrap();
    let mass = table.molar_mass(Species::Hydrogen.index());
    for temperature in [250.0, 1500.0, 3000.0, 3800.0, 5900.0]
    {
      for pressure in [1.0e3, 1.0e6, 1.0e8]
      {
        let basis = TemperatureBasis::new(temperature);
        let molecule = table.standard_state(0, &basis);
        let atom = table.standard_state(1, &basis);
        let constant = (molecule.chemical_potential()
          - 2.0 * atom.chemical_potential()).exp();
        let y = (constant / (constant + 4.0 * pressure / 1.0e5)).sqrt();
        let state = cold_solve(&table, &[0.0, 2.0 / mass, 0.0, 0.0],
          AssignedState::Temperature(temperature), pressure,
          CarbonPhase::GasOnly);
        let close = |found: f64, expected: f64| assert!(
          (found - expected).abs() <= 1.0e-11 * expected.abs(),
          "{temperature} {pressure}: {found} {expected}");
        close(state.composition.mole_fractions[1], 2.0 * y / (1.0 + y));
        close(state.composition.gas_amount, (1.0 + y) / mass);
        let heat = 2.0 * atom.enthalpy - molecule.enthalpy;
        close(state.thermal_expansion, 1.0 + y * (1.0 - y) * heat / 2.0);
        close(state.compressibility, 1.0 + y * (1.0 - y) / 2.0);
        let frozen = (1.0 - y) * molecule.heat_capacity
          + 2.0 * y * atom.heat_capacity;
        close(state.heat_capacity, UNIVERSAL_GAS_CONSTANT / mass
          * (frozen + heat * heat * y * (1.0 - y * y) / 2.0));
      }
    }
  }

  #[test]
  fn inert_and_pure_gases_are_the_trivial_limits()
  {
    let nitrogen =
      ThermodynamicTable::<f64>::with_species(&[Species::Nitrogen]).unwrap();
    let steam =
      ThermodynamicTable::<f64>::with_species(&[Species::Water]).unwrap();
    for (table, species) in
      [(nitrogen, Species::Nitrogen), (steam, Species::Water)]
    {
      let mass = table.molar_mass(species.index());
      let amounts = table.atoms(species.index()).map(|a| a / mass);
      let state = cold_solve(&table, &amounts,
        AssignedState::Temperature(1700.0), 4.0e6,
        CarbonPhase::GraphiteAllowed);
      let pure =
        table.standard_state(species.index(), &TemperatureBasis::new(1700.0));
      let gas_constant = UNIVERSAL_GAS_CONSTANT / mass;
      let close = |found: f64, expected: f64|
        assert!((found / expected - 1.0).abs() < 1.0e-13);
      close(state.molar_mass, mass);
      close(state.density, 4.0e6 / (gas_constant * 1700.0));
      close(state.specific_enthalpy, gas_constant * 1700.0 * pure.enthalpy);
      close(state.specific_entropy,
        gas_constant * (pure.entropy - 40.0_f64.ln()));
      close(state.heat_capacity, gas_constant * pure.heat_capacity);
      close(state.isentropic_exponent,
        pure.heat_capacity / (pure.heat_capacity - 1.0));
      close(state.thermal_expansion, 1.0);
      close(state.compressibility, 1.0);
    }
  }

  #[test]
  fn graphite_forms_where_the_gas_is_supersaturated()
  {
    let table = ThermodynamicTable::<f64>::new();
    let mut counts = [0; 2];
    for ratio in [0.2, 0.5, 0.8, 1.0, 1.1, 1.3, 2.0, 3.6]
    {
      for temperature in [600.0, 900.0, 1200.0, 2000.0, 3000.0]
      {
        for fuel in [METHANE, KEROSENE]
        {
          let amounts = mixture(fuel, ratio, 0.0);
          let gas = at(&amounts, temperature, 1.0e6, CarbonPhase::GasOnly);
          let both =
            at(&amounts, temperature, 1.0e6, CarbonPhase::GraphiteAllowed);
          if gas.graphite_activity <= 1.0
          {
            assert_eq!(gas, both);
            counts[0] += 1;
            continue;
          }
          counts[1] += 1;
          assert!(both.composition.graphite_amount > 0.0);
          assert_eq!(both.graphite_activity, 1.0);
          // G = H - T S falls when the solid may form.
          let gibbs = |state: &GasState<f64>| state.specific_enthalpy
            - state.temperature * state.specific_entropy;
          assert!(gibbs(&both) < gibbs(&gas));
          assert_is_equilibrium(&table, &amounts, &both);
        }
      }
    }
    assert!(counts[0] > 20 && counts[1] > 20, "{counts:?}");
  }

  #[test]
  fn graphite_heat_capacity_is_below_that_of_its_atoms_in_any_gas()
  {
    // With graphite present the dual is concave in the temperature because
    // cp_j > a_Cj cp(graphite) for every gas (derivation note, section 4.6).
    let table = ThermodynamicTable::<f64>::new();
    for k in 0..=570
    {
      let basis = TemperatureBasis::new(300.0 + 10.0 * k as f64);
      let graphite = table.graphite(&basis).heat_capacity;
      for j in 0..SPECIES_COUNT
      {
        let gas = table.standard_state(j, &basis).heat_capacity;
        assert!(gas > table.atoms(j)[CARBON] * graphite);
      }
    }
  }

  #[test]
  fn carbon_no_gas_can_hold_needs_graphite()
  {
    // CO holds one carbon per oxygen; without hydrogen nothing holds more.
    let table = ThermodynamicTable::<f64>::new();
    let carbon = 1.0 / (ATOMIC_MASSES[CARBON] + 0.5 * ATOMIC_MASSES[OXYGEN]);
    let amounts = [carbon, 0.0, 0.5 * carbon, 0.0];
    let assigned = AssignedState::Temperature(1500.0);
    let gas =
      cold_solve(&table, &amounts, assigned, 1.0e6, CarbonPhase::GasOnly);
    assert_eq!(gas.status, SolutionStatus::NotConverged);
    let both = cold_solve(
      &table, &amounts, assigned, 1.0e6, CarbonPhase::GraphiteAllowed);
    assert!(both.is_converged());
    assert_is_equilibrium(&table, &amounts, &both);
    assert!(both.composition.graphite_amount > 0.49 * carbon);
  }

  #[test]
  fn a_vanishing_element_leaves_the_others_alone()
  {
    let without = at(&mixture(METHANE, 3.4, 0.0), 3500.0, 1.0e7,
      CarbonPhase::GasOnly);
    // The effect is proportional to the trace: it takes oxygen for NO.
    for nitrogen in [1.0e-6, 1.0e-9, 1.0e-12]
    {
      let with = at(&mixture(METHANE, 3.4, nitrogen), 3500.0, 1.0e7,
        CarbonPhase::GasOnly);
      for j in 0..Species::Nitrogen.index()
      {
        let (a, b) = (with.composition.mole_fractions[j],
          without.composition.mole_fractions[j]);
        assert!((a / b - 1.0).abs() < 40.0 * nitrogen);
      }
    }
  }

  #[test]
  fn a_warm_start_finds_the_same_state_sooner()
  {
    let table = ThermodynamicTable::<f64>::new();
    let amounts = mixture(METHANE, 3.6, 0.0);
    let start = at(&amounts, 3700.0, 3.0e7, CarbonPhase::GasOnly);
    let assigned = AssignedState::SpecificEntropy(start.specific_entropy);
    for (pressure, limit) in [(2.8e7, 3), (1.5e7, 4), (1.0e5, 6)]
    {
      let guess = start.temperature * f64::powf(pressure / start.pressure,
        start.isentropic_temperature_exponent());
      let warm = equilibrium(&table, &amounts, assigned, pressure,
        CarbonPhase::GasOnly, &StartingPoint::near(&start, guess));
      let cold =
        cold_solve(&table, &amounts, assigned, pressure, CarbonPhase::GasOnly);
      assert!((warm.temperature / cold.temperature - 1.0).abs() < 1.0e-12);
      assert!(warm.iteration_count <= limit, "{}", warm.iteration_count);
      assert!(2 * warm.iteration_count < cold.iteration_count);
    }
  }

  #[test]
  fn a_guess_that_is_no_number_does_no_harm()
  {
    let table = ThermodynamicTable::<f64>::new();
    let amounts = mixture(METHANE, 3.6, 0.0);
    let assigned = AssignedState::SpecificEnthalpy(-1.5e6);
    let cold =
      cold_solve(&table, &amounts, assigned, 1.0e7, CarbonPhase::GasOnly);
    let failed = GasState::failed(SolutionStatus::NotConverged, 0);
    for temperature in [f64::NAN, 3000.0]
    {
      let state = equilibrium(&table, &amounts, assigned, 1.0e7,
        CarbonPhase::GasOnly, &StartingPoint::near(&failed, temperature));
      assert!((state.temperature / cold.temperature - 1.0).abs() < 1.0e-12);
    }
  }

  #[test]
  fn what_is_left_of_the_sum_does_not_stall_the_balances()
  {
    // Heavy traces in hydrogen and a little gas over much graphite. Each of
    // these ended as `NotConverged`, some in Rust and some in the C++ twin,
    // when the shift stopped as soon as ln S was below its tolerance: a
    // remainder of 1e-13 moves a trace by up to 14 times as much.
    let table = ThermodynamicTable::<f64>::new();
    for (amounts, pressure, temperature) in [
      ([82.56105295128849, 8.312491271753391, 0.0003418165253231103,
        4.4215678367527046e-10], 147471.44014354618, 5481.1177664202305),
      ([82.71347374321432, 6.501625627222149, 2.625804559970923e-9,
        2.308585346210393e-6], 1.2906096163600267, 3871.9005313367516),
      ([83.25909319709457, 1.440594229482013e-9, 0.0, 6.66552745320958e-7],
        2288.953445564972, 310.04835660952637),
      ([83.25883712116782, 1.1561872668089389e-7, 0.00019281100451740008,
        8.472489563093204e-10], 51.96709578843276, 308.405610189124),
      ([1.6011460793504579, 803.19510404120081, 1.7467720321941216,
        10.227201065602248], 249296.13625747786, 3079.972234253939),
      ([24.826676545045757, 547.03987584860533, 7.9157327761718701,
        1.6980365523993068], 9171.0863508024613, 2639.0970719638226),
      ([0.00012124233978239184, 992.10129238972331, 2.1827523179915453e-05,
        0.0014006094267411473], 1624.611191772552, 4384.146686592249)]
    {
      for phase in [CarbonPhase::GasOnly, CarbonPhase::GraphiteAllowed]
      {
        // No gas holds more carbon than hydrogen and oxygen atoms.
        if phase == CarbonPhase::GasOnly
          && amounts[CARBON] > amounts[HYDROGEN] + amounts[OXYGEN]
        {
          continue;
        }
        let state = cold_solve(&table, &amounts,
          AssignedState::Temperature(temperature), pressure, phase);
        assert!(state.is_converged());
        for assigned in [
          AssignedState::SpecificEnthalpy(state.specific_enthalpy),
          AssignedState::SpecificEntropy(state.specific_entropy)]
        {
          let again = cold_solve(&table, &amounts, assigned, pressure, phase);
          assert!(again.is_converged(), "{temperature} {assigned:?}");
          assert!((again.temperature / temperature - 1.0).abs() < 1.0e-11);
        }
      }
    }
  }

  /// How many of the rows, atoms of C, H, O and N, are independent.
  fn rank(rows: &[[f64; ELEMENT_COUNT]]) -> usize
  {
    let mut rows = rows.to_vec();
    let mut rank = 0;
    for column in 0..ELEMENT_COUNT
    {
      let Some(pivot) =
        (rank..rows.len()).find(|&k| rows[k][column].abs() > 1.0e-9)
      else { continue; };
      rows.swap(rank, pivot);
      let leading = rows[rank];
      for row in rows.iter_mut().skip(rank + 1)
      {
        let factor = row[column] / leading[column];
        for (entry, above) in row.iter_mut().zip(leading)
        {
          *entry -= factor * above;
        }
      }
      rank += 1;
    }
    rank
  }

  #[test]
  fn tables_of_a_few_gases_converge_too()
  {
    // One to seven gases, any at all, in amounts over six decades. If they span
    // their elements the potentials are determined and the solve converges. It
    // may give less only where they do not (section 4.8), and then says so.
    let mut state = 20_261_225_u64;
    let mut random = || {
      state = state.wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
      (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    use Species::*;
    let all: [Species; SPECIES_COUNT] = [
      Hydrogen, HydrogenAtom, Oxygen, OxygenAtom, Ozone, Hydroxyl, Water,
      Hydroperoxyl, HydrogenPeroxide, CarbonMonoxide, CarbonDioxide, Methane,
      Methyl, Acetylene, Ethylene, Ethane, Formyl, Formaldehyde, Carboxyl,
      FormicAcid, Nitrogen, NitrogenAtom, NitricOxide, NitrogenDioxide, Ammonia,
      HydrogenCyanide];
    let mut counts = [0, 0];
    for _ in 0..4000
    {
      let count = 1 + (7.0 * random()) as usize;
      let mut gases = Vec::new();
      while gases.len() < count
      {
        let gas = all[(SPECIES_COUNT as f64 * random()) as usize];
        if !gases.contains(&gas) { gases.push(gas); }
      }
      let table = ThermodynamicTable::<f64>::with_species(&gases).unwrap();
      let mut amounts = [0.0; ELEMENT_COUNT];
      let mut rows = Vec::new();
      for gas in &gases
      {
        let atoms = table.atoms(gas.index());
        let moles = 10.0_f64.powf(-6.0 * random());
        for i in 0..ELEMENT_COUNT { amounts[i] += moles * atoms[i]; }
        rows.push(*atoms);
      }
      let mass: f64 =
        amounts.iter().zip(ATOMIC_MASSES).map(|(b, m)| b * m).sum();
      let amounts = amounts.map(|b| b / mass);
      let (temperature, pressure) =
        (301.0 + 5698.0 * random(), 10.0_f64.powf(2.0 + 7.0 * random()));
      let found = cold_solve(&table, &amounts,
        AssignedState::Temperature(temperature), pressure,
        CarbonPhase::GasOnly);
      let present = amounts.iter().filter(|&&b| b > 0.0).count();
      if rank(&rows) == present
      {
        counts[0] += 1;
        assert!(found.is_converged(), "{gases:?} {temperature} {pressure}");
      }
      if !found.is_converged()
      {
        assert_eq!(found.status, SolutionStatus::NotConverged);
        continue;
      }
      counts[1] += 1;
      let held = element_amounts_of(&table, &found.composition);
      for i in 0..ELEMENT_COUNT
      {
        assert!((held[i] - amounts[i]).abs() <= 2.0e-12 * amounts[i]);
      }
    }
    assert!(counts[0] > 2500 && counts[1] > 3950, "{counts:?}");
  }

  #[test]
  fn less_than_no_graphite_is_no_answer()
  {
    // Graphite is tried where a gas-only solve failed. Should the gas hold all
    // of its carbon after all, the balance leaves a negative amount.
    let table = ThermodynamicTable::<f64>::new();
    let amounts = mixture(METHANE, 3.6, 0.0);
    let problem = GasProblem::new(&table, &amounts,
      AssignedState::Temperature(3000.0), 1.0e7, true);
    let solution = problem.solve(&StartingPoint::cold());
    assert_eq!(solution.status, SolutionStatus::Converged);
    let state = problem.gas_state(&solution);
    assert_eq!(state.status, SolutionStatus::NotConverged);
    assert!(state.temperature.is_nan());
  }

  #[test]
  fn the_activity_of_water_is_its_pressure_over_the_vapour_pressure()
  {
    let table = ThermodynamicTable::<f64>::new();
    let amounts = mixture(HYDROGEN_GAS, 6.0, 0.0);
    for (temperature, pressure) in [(320.0, 1.0e4), (373.15, 1.0e5),
      (374.0, 1.0e5), (550.0, 5.0e6)]
    {
      let state = at(&amounts, temperature, pressure, CarbonPhase::GasOnly);
      let basis = TemperatureBasis::new(temperature);
      let steam = Species::Water.index();
      let vapour_pressure = STANDARD_PRESSURE
        * (table.liquid_water_potential(&basis).unwrap()
          - table.standard_state(steam, &basis).chemical_potential()).exp();
      let partial = state.composition.mole_fractions[steam] * pressure;
      assert!((state.liquid_water_activity * vapour_pressure / partial - 1.0)
        .abs() < 1.0e-10);
    }
    // Above the data of the liquid nothing condenses.
    let hot = at(&amounts, 601.0, 1.0e7, CarbonPhase::GasOnly);
    assert_eq!(hot.liquid_water_activity, 0.0);
  }

  #[test]
  fn single_precision_finds_the_same_state()
  {
    let (narrow, wide) = (
      ThermodynamicTable::<f32>::new(), ThermodynamicTable::<f64>::new());
    for (fuel, ratio, enthalpy, pressure) in [
      (METHANE, 3.6, -1.5266e6, 3.0e7), (HYDROGEN_GAS, 6.0, -9.863e5, 2.0e7),
      (METHANE, 0.3, -4.37e6, 5.0e7)]
    {
      let amounts = mixture(fuel, ratio, 0.0);
      let expected = cold_solve(&wide, &amounts,
        AssignedState::SpecificEnthalpy(enthalpy), pressure,
        CarbonPhase::GasOnly);
      let found = equilibrium(&narrow, &amounts.map(|b| b as f32),
        AssignedState::SpecificEnthalpy(enthalpy as f32), pressure as f32,
        CarbonPhase::GasOnly, &StartingPoint::cold());
      assert!(found.is_converged());
      let close = |a: f32, b: f64|
        assert!((a as f64 / b - 1.0).abs() < 2.0e-4, "{a} {b}");
      close(found.temperature, expected.temperature);
      close(found.density, expected.density);
      close(found.specific_entropy, expected.specific_entropy);
      close(found.speed_of_sound, expected.speed_of_sound);
    }
  }

  #[test]
  fn what_has_no_answer_gets_a_status_and_nan()
  {
    let table = ThermodynamicTable::<f64>::new();
    let good = mixture(METHANE, 3.6, 0.0);
    let hot = AssignedState::Temperature(3000.0);
    let status = |amounts: &Amounts, assigned, pressure| {
      let state =
        cold_solve(&table, amounts, assigned, pressure, CarbonPhase::GasOnly);
      assert!(state.temperature.is_nan() && state.density.is_nan());
      assert!(state.composition.mole_fractions.iter().all(|x| x.is_nan()));
      state.status
    };
    for pressure in [0.0, -1.0e5, f64::NAN, f64::INFINITY]
    {
      assert_eq!(status(&good, hot, pressure), SolutionStatus::InvalidInput);
    }
    // Amounts in mol/g or in kmol/kg, a negative one, and none at all.
    for amounts in [good.map(|b| b * 1.0e-3), good.map(|b| b * 1.0e3),
      [good[0], good[1], -good[2], 0.0], [f64::NAN; 4], [0.0; 4]]
    {
      assert_eq!(status(&amounts, hot, 1.0e6), SolutionStatus::InvalidInput);
    }
    assert_eq!(status(&good, AssignedState::Temperature(f64::NAN), 1.0e6),
      SolutionStatus::InvalidInput);
    for (assigned, expected) in [
      (AssignedState::Temperature(299.0),
        SolutionStatus::TemperatureBelowRange),
      (AssignedState::Temperature(6001.0),
        SolutionStatus::TemperatureAboveRange),
      (AssignedState::SpecificEnthalpy(-1.2e7),
        SolutionStatus::TemperatureBelowRange),
      (AssignedState::SpecificEnthalpy(1.0e8),
        SolutionStatus::TemperatureAboveRange),
      (AssignedState::SpecificEntropy(1.0e3),
        SolutionStatus::TemperatureBelowRange),
      (AssignedState::SpecificEntropy(1.0e5),
        SolutionStatus::TemperatureAboveRange)]
    {
      assert_eq!(status(&good, assigned, 1.0e6), expected);
    }
    // Carbon in a table that has no species for it.
    let small = ThermodynamicTable::<f64>::with_species(
      &[Species::Water, Species::Hydrogen]).unwrap();
    assert_eq!(cold_solve(&small, &good, hot, 1.0e6, CarbonPhase::GasOnly)
      .status, SolutionStatus::InvalidInput);
  }
}
