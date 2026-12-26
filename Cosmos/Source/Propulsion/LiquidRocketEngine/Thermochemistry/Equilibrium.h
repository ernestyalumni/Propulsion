//------------------------------------------------------------------------------
/// \file Equilibrium.h
/// \brief Chemical equilibrium of a C-H-O-N gas, with or without graphite, at
///   an assigned pressure and temperature, enthalpy or entropy.
///
/// Derivation: documents/derivations/ChemicalEquilibrium.md, sections 4 and 5;
/// an equation number in parentheses is one of that note. The minimum of the
/// Gibbs energy over the moles of 26 gases is found as the maximum of its dual
/// over at most five unknowns: a potential for each element, and temperature.
/// Newton's direction is that of Gordon and McBride, NASA RP-1311, Eqs.
/// 2.24-2.28 (p. 7).
/// Rust twin: cosmos_propulsion::liquid_engine::thermochemistry::equilibrium.
///
/// Every function here runs inside a CUDA kernel: no allocation, no exception,
/// and the end of every loop is bounded.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_EQUILIBRIUM_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_EQUILIBRIUM_H

#include "Propulsion/LiquidRocketEngine/Thermochemistry/GasState.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/NasaPolynomial.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/SolutionStatus.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Species.h"
#include "Utilities/HostDevice.h"
#include "Utilities/MachineEpsilon.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Thermochemistry
{

enum class CarbonPhase
{
  /// No solid. The activity of graphite says whether one is missing.
  GasOnly,
  /// Graphite forms where that lowers the Gibbs energy.
  GraphiteAllowed
};

/// Where the iteration begins. It changes the speed and not the answer.
template <std::floating_point Field = double>
struct StartingPoint
{
  Field temperature; ///< K, a guess; unused where the temperature is assigned
  Field mole_fractions[SPECIES_COUNT];

  /// Equal mole fractions at 3800 K (RP-1311 p. 13).
  COSMOS_HOST_DEVICE static StartingPoint cold()
  {
    StartingPoint start {};
    start.temperature = static_cast<Field>(3800);
    for (int j {0}; j < SPECIES_COUNT; ++j)
    {
      start.mole_fractions[j] =
        static_cast<Field>(1) / static_cast<Field>(SPECIES_COUNT);
    }
    return start;
  }

  /// The composition of a neighbouring state, and a guess of the temperature.
  COSMOS_HOST_DEVICE static StartingPoint near(
    const GasState<Field>& state,
    const Field temperature)
  {
    StartingPoint start {};
    start.temperature = temperature;
    for (int j {0}; j < SPECIES_COUNT; ++j)
    {
      start.mole_fractions[j] = state.composition.mole_fractions[j];
    }
    return start;
  }
};

namespace Detail
{

/// The element potentials and temperature.
inline constexpr int UNKNOWN_COUNT {ELEMENT_COUNT + 1};
inline constexpr int THERMAL {ELEMENT_COUNT};

/// H (u, theta) = right side, H symmetric.
template <std::floating_point Field>
struct NewtonSystem
{
  Field matrix[UNKNOWN_COUNT][UNKNOWN_COUNT];
  Field right_side[UNKNOWN_COUNT];

  /// Row k reads x_k = 0.
  COSMOS_HOST_DEVICE void strike(const int k)
  {
    for (int l {0}; l < UNKNOWN_COUNT; ++l)
    {
      matrix[k][l] = static_cast<Field>(0);
      matrix[l][k] = static_cast<Field>(0);
    }
    matrix[k][k] = static_cast<Field>(1);
    right_side[k] = static_cast<Field>(0);
  }

  /// L D L^T, in which no pivot falls below 8 eps of its diagonal entry
  /// (section 4.7). The solution replaces the right side.
  COSMOS_HOST_DEVICE void solve()
  {
    const Field floor {
      static_cast<Field>(8) * Utilities::MACHINE_EPSILON<Field>};
    Field lower[UNKNOWN_COUNT][UNKNOWN_COUNT] {};
    Field pivots[UNKNOWN_COUNT] {};
    for (int k {0}; k < UNKNOWN_COUNT; ++k)
    {
      Field pivot {matrix[k][k]};
      for (int m {0}; m < k; ++m)
      {
        pivot -= lower[k][m] * lower[k][m] * pivots[m];
      }
      const Field least {floor * matrix[k][k]};
      pivots[k] = pivot > least ? pivot : least;
      for (int l {k + 1}; l < UNKNOWN_COUNT; ++l)
      {
        Field entry {matrix[l][k]};
        for (int m {0}; m < k; ++m)
        {
          entry -= lower[l][m] * lower[k][m] * pivots[m];
        }
        lower[l][k] = entry / pivots[k];
      }
    }
    for (int k {0}; k < UNKNOWN_COUNT; ++k)
    {
      for (int m {0}; m < k; ++m)
      {
        right_side[k] -= lower[k][m] * right_side[m];
      }
    }
    for (int k {UNKNOWN_COUNT - 1}; k >= 0; --k)
    {
      right_side[k] /= pivots[k];
      for (int l {k + 1}; l < UNKNOWN_COUNT; ++l)
      {
        right_side[k] -= lower[l][k] * right_side[l];
      }
    }
  }
};

/// What the solver holds fixed. An unknown element is one that is present and
/// is not carbon beside graphite.
template <std::floating_point Field>
struct EquilibriumProblem
{
  const ThermodynamicTable<Field>* table;
  Field element_amounts[ELEMENT_COUNT]; ///< b_i, mol/kg
  AssignedState<Field> assigned;
  Field pressure; ///< Pa
  Field log_pressure_ratio; ///< ln P
  bool with_graphite;
  bool unknown[ELEMENT_COUNT];
  bool active[SPECIES_COUNT]; ///< gases made of the present elements only
  Field unknown_masses[SPECIES_COUNT]; ///< w_j, kg/mol
  Field unknown_mass; ///< B, kg/kg
};

/// A point of the dual problem on the surface S = 1.
template <std::floating_point Field>
struct EquilibriumIterate
{
  Field temperature; ///< K
  Field potentials[ELEMENT_COUNT]; ///< pi_i of the unknown elements
  /// Of each gas, measured against graphite where there is some, Eq. (4.21).
  StandardState<Field> standard_states[SPECIES_COUNT];
  StandardState<Field> graphite;
  Field mole_fractions[SPECIES_COUNT];
  Field log_mole_fractions[SPECIES_COUNT];
  Field dual_value;
  Field dual_scale; ///< the sum of the absolute values of its terms
};

template <std::floating_point Field>
COSMOS_HOST_DEVICE void set_standard_states(
  const EquilibriumProblem<Field>& problem,
  EquilibriumIterate<Field>& iterate)
{
  const TemperatureBasis<Field> basis {
    TemperatureBasis<Field>::at(iterate.temperature)};
  iterate.graphite = problem.table->graphite(basis);
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    if (!problem.active[j])
    {
      continue;
    }
    iterate.standard_states[j] = problem.table->standard_state(j, basis);
    if (problem.with_graphite)
    {
      iterate.standard_states[j] = iterate.standard_states[j].relative_to(
        iterate.graphite,
        problem.table->atoms(j)[CARBON]);
    }
  }
}

/// Raises every potential by t m_i until the mole fractions add to one, and
/// sets them and the dual value. The standard states must be those of the
/// temperature.
template <std::floating_point Field>
COSMOS_HOST_DEVICE void restore_sum(
  const EquilibriumProblem<Field>& problem,
  EquilibriumIterate<Field>& iterate)
{
  constexpr int maximum_iterations {40};
  const Field zero {static_cast<Field>(0)};
  const Field tolerance {
    static_cast<Field>(512) * Utilities::MACHINE_EPSILON<Field>};
  Field exponents[SPECIES_COUNT] {};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    if (!problem.active[j])
    {
      continue;
    }
    const Field* const atoms {problem.table->atoms(j)};
    Field exponent {zero};
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      if (problem.unknown[i])
      {
        exponent += atoms[i] * iterate.potentials[i];
      }
    }
    exponents[j] = exponent -
      iterate.standard_states[j].chemical_potential() -
      problem.log_pressure_ratio;
  }

  // ln S(t) is convex and rises, so Newton's method converges from any start.
  Field shift {zero};
  Field log_sum {zero};
  bool is_last {false};
  for (int iteration {0}; iteration < maximum_iterations; ++iteration)
  {
    Field largest {zero};
    bool found {false};
    for (int j {0}; j < SPECIES_COUNT; ++j)
    {
      if (problem.active[j])
      {
        const Field exponent {exponents[j] + shift * problem.unknown_masses[j]};
        largest = found && largest > exponent ? largest : exponent;
        found = true;
      }
    }
    Field sum {zero};
    Field slope {zero};
    for (int j {0}; j < SPECIES_COUNT; ++j)
    {
      if (problem.active[j])
      {
        const Field term {std::exp(
          exponents[j] + shift * problem.unknown_masses[j] - largest)};
        sum += term;
        slope += term * problem.unknown_masses[j];
      }
    }
    log_sum = largest + std::log(sum);
    if (is_last)
    {
      break;
    }
    // One step more than the test asks for. What is left of ln S changes ln x_j
    // by w_j over the mean of w, 14 for a trace of N2 in hydrogen, and could
    // keep the element balances from closing.
    is_last = std::fabs(log_sum) <= tolerance;
    shift -= log_sum * sum / slope;
  }

  const Field gas_constant {static_cast<Field>(UNIVERSAL_GAS_CONSTANT)};
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    if (problem.unknown[i])
    {
      iterate.potentials[i] += shift * problem.table->atomic_mass(i);
    }
  }
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    if (problem.active[j])
    {
      iterate.log_mole_fractions[j] =
        exponents[j] + shift * problem.unknown_masses[j] - log_sum;
      iterate.mole_fractions[j] = std::exp(iterate.log_mole_fractions[j]);
    }
    else
    {
      iterate.log_mole_fractions[j] = zero;
      iterate.mole_fractions[j] = zero;
    }
  }

  // The dual value of (4.8), (4.9) or (4.11), and what round-off it may hold.
  Field value {zero};
  Field scale {zero};
  const auto add = [&value, &scale](const Field term)
  {
    value += term;
    scale += std::fabs(term);
  };
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    if (problem.unknown[i])
    {
      add(problem.element_amounts[i] * iterate.potentials[i]);
    }
  }
  if (problem.with_graphite)
  {
    add(problem.element_amounts[CARBON] *
      iterate.graphite.chemical_potential());
  }
  if (problem.assigned.quantity == AssignedQuantity::SpecificEnthalpy)
  {
    add(-problem.assigned.value / (gas_constant * iterate.temperature));
  }
  if (problem.assigned.quantity == AssignedQuantity::SpecificEntropy)
  {
    add(problem.assigned.value / gas_constant);
    value *= iterate.temperature;
    scale *= iterate.temperature;
  }
  iterate.dual_value = value;
  iterate.dual_scale = scale;
}

/// Weighted least squares on (4.4), Eq. (4.23), and the shift.
template <std::floating_point Field>
COSMOS_HOST_DEVICE EquilibriumIterate<Field> first_iterate(
  const EquilibriumProblem<Field>& problem,
  const StartingPoint<Field>& start)
{
  const Field least_weight {static_cast<Field>(1.0e-6)};
  const Field least_mole_fraction {static_cast<Field>(1.0e-25)};
  EquilibriumIterate<Field> iterate {};
  Field temperature {
    problem.assigned.quantity == AssignedQuantity::Temperature ?
      problem.assigned.value : start.temperature};
  // Written so that a NaN becomes the lower end.
  temperature = temperature > problem.table->minimum_temperature() ?
    temperature : problem.table->minimum_temperature();
  temperature = temperature < problem.table->maximum_temperature() ?
    temperature : problem.table->maximum_temperature();
  iterate.temperature = temperature;
  set_standard_states(problem, iterate);

  NewtonSystem<Field> system {};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    if (!problem.active[j])
    {
      continue;
    }
    const Field given {start.mole_fractions[j]};
    const Field weight {given > least_weight ? given : least_weight};
    const Field x {given > least_mole_fraction ? given : least_mole_fraction};
    const Field target {
      iterate.standard_states[j].chemical_potential() +
      problem.log_pressure_ratio + std::log(x)};
    const Field* const atoms {problem.table->atoms(j)};
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      if (!problem.unknown[i])
      {
        continue;
      }
      system.right_side[i] += weight * atoms[i] * target;
      for (int k {0}; k < ELEMENT_COUNT; ++k)
      {
        if (problem.unknown[k])
        {
          system.matrix[i][k] += weight * atoms[i] * atoms[k];
        }
      }
    }
  }
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    if (!problem.unknown[i])
    {
      system.strike(i);
    }
  }
  system.strike(THERMAL);
  system.solve();
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    iterate.potentials[i] = system.right_side[i];
  }
  restore_sum(problem, iterate);
  return iterate;
}

/// The gas that weighs as much as the mixture, Eq. (4.13), and the columns of
/// d in (4.14) for one choice of q.
template <std::floating_point Field>
struct GasMoles
{
  Field amount; ///< n, mol/kg
  Field elements[ELEMENT_COUNT]; ///< c_i, mol/kg
};

template <std::floating_point Field>
COSMOS_HOST_DEVICE GasMoles<Field> gas_moles(
  const EquilibriumProblem<Field>& problem,
  const EquilibriumIterate<Field>& iterate)
{
  GasMoles<Field> gas {};
  Field mass {static_cast<Field>(0)};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    mass += iterate.mole_fractions[j] * problem.unknown_masses[j];
  }
  gas.amount = problem.unknown_mass / mass;
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    Field sum {static_cast<Field>(0)};
    for (int j {0}; j < SPECIES_COUNT; ++j)
    {
      sum += problem.table->atoms(j)[i] * iterate.mole_fractions[j];
    }
    gas.elements[i] = gas.amount * sum;
  }
  return gas;
}

/// d_kj of (4.14): how ln x_j answers a potential, at S = 1.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field element_response(
  const EquilibriumProblem<Field>& problem,
  const GasMoles<Field>& gas,
  const int i,
  const int j)
{
  return problem.table->atoms(j)[i] -
    problem.unknown_masses[j] * gas.elements[i] / problem.unknown_mass;
}

/// The matrix of (4.16) with (4.17), for thermal columns q_j. The thermal
/// diagonal lacks the heat capacity.
template <std::floating_point Field>
COSMOS_HOST_DEVICE NewtonSystem<Field> curvature(
  const EquilibriumProblem<Field>& problem,
  const EquilibriumIterate<Field>& iterate,
  const GasMoles<Field>& gas,
  const Field (&thermal_response)[SPECIES_COUNT])
{
  const Field eps {Utilities::MACHINE_EPSILON<Field>};
  NewtonSystem<Field> system {};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    if (!problem.active[j])
    {
      continue;
    }
    Field response[UNKNOWN_COUNT] {};
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      if (problem.unknown[i])
      {
        response[i] = element_response(problem, gas, i, j);
      }
    }
    response[THERMAL] = thermal_response[j];
    const Field moles {gas.amount * iterate.mole_fractions[j]};
    for (int k {0}; k < UNKNOWN_COUNT; ++k)
    {
      for (int l {0}; l < UNKNOWN_COUNT; ++l)
      {
        system.matrix[k][l] += moles * response[k] * response[l];
      }
    }
  }
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    if (!problem.unknown[i])
    {
      system.strike(i);
      continue;
    }
    for (int k {0}; k < ELEMENT_COUNT; ++k)
    {
      if (problem.unknown[k])
      {
        system.matrix[i][k] +=
          gas.elements[i] * gas.elements[k] / gas.amount;
      }
    }
    system.matrix[i][i] += eps * eps * problem.element_amounts[i];
  }
  return system;
}

/// q_j less its mean over the mass, the thermal row of (4.14). `total` is Q.
template <std::floating_point Field>
COSMOS_HOST_DEVICE void center_response(
  const EquilibriumProblem<Field>& problem,
  const EquilibriumIterate<Field>& iterate,
  const GasMoles<Field>& gas,
  Field (&response)[SPECIES_COUNT],
  Field& total)
{
  Field sum {static_cast<Field>(0)};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    sum += iterate.mole_fractions[j] * response[j];
  }
  total = gas.amount * sum;
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    response[j] -= problem.unknown_masses[j] * total / problem.unknown_mass;
  }
}

/// The largest fraction of the step that lets no species grow beyond (4.18)
/// and no temperature change by more than 0.4 in its logarithm.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field step_fraction(
  const EquilibriumProblem<Field>& problem,
  const EquilibriumIterate<Field>& iterate,
  const Field (&changes)[SPECIES_COUNT],
  const Field theta)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  // ln 10^-4.
  const Field log_trace {static_cast<Field>(-9.210340371976182)};
  const Field largest_temperature_step {static_cast<Field>(0.4)};
  Field fraction {one};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    const Field d {changes[j]};
    if (!problem.active[j] || !(d > zero))
    {
      continue;
    }
    // ln(1 + d), good to round-off for small d as well.
    const Field y {one + d};
    const Field growth {y == one ? d : d * std::log(y) / (y - one)};
    const Field to_trace {log_trace - iterate.log_mole_fractions[j]};
    const Field allowed {(growth > to_trace ? growth : to_trace) / d};
    fraction = allowed < fraction ? allowed : fraction;
  }
  const Field size {std::fabs(theta)};
  if (size * fraction > largest_temperature_step)
  {
    fraction = largest_temperature_step / size;
  }
  return fraction;
}

/// Eq. (4.19) and the shift.
template <std::floating_point Field>
COSMOS_HOST_DEVICE EquilibriumIterate<Field> advanced(
  const EquilibriumProblem<Field>& problem,
  const EquilibriumIterate<Field>& from,
  const Field (&step)[UNKNOWN_COUNT],
  const Field fraction)
{
  const Field one {static_cast<Field>(1)};
  EquilibriumIterate<Field> next {from};
  const Field change {fraction * step[THERMAL]};
  Field ratio {one};
  if (problem.assigned.quantity == AssignedQuantity::SpecificEnthalpy)
  {
    next.temperature = from.temperature / (one - change);
  }
  if (problem.assigned.quantity == AssignedQuantity::SpecificEntropy)
  {
    next.temperature = from.temperature * (one + change);
  }
  const Field lowest {problem.table->minimum_temperature()};
  const Field highest {problem.table->maximum_temperature()};
  next.temperature = next.temperature < lowest ? lowest : next.temperature;
  next.temperature = next.temperature > highest ? highest : next.temperature;
  if (problem.assigned.quantity == AssignedQuantity::SpecificEntropy)
  {
    ratio = from.temperature / next.temperature;
  }
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    if (problem.unknown[i])
    {
      next.potentials[i] =
        (from.potentials[i] + fraction * step[i]) * ratio;
    }
  }
  if (next.temperature != from.temperature)
  {
    set_standard_states(problem, next);
  }
  restore_sum(problem, next);
  return next;
}

template <std::floating_point Field>
struct EquilibriumSolution
{
  SolutionStatus status;
  int iteration_count;
  EquilibriumIterate<Field> iterate;
};

/// The algorithm of section 4.7.
template <std::floating_point Field>
COSMOS_HOST_DEVICE EquilibriumSolution<Field> solve_equilibrium(
  const EquilibriumProblem<Field>& problem,
  const StartingPoint<Field>& start)
{
  constexpr int maximum_iterations {200};
  constexpr int maximum_halvings {40};
  const Field zero {static_cast<Field>(0)};
  const Field half {static_cast<Field>(0.5)};
  const Field gas_constant {static_cast<Field>(UNIVERSAL_GAS_CONSTANT)};
  const Field eps {Utilities::MACHINE_EPSILON<Field>};
  const Field residual_tolerance {static_cast<Field>(4096) * eps};
  const Field dual_tolerance {static_cast<Field>(512) * eps};
  const AssignedQuantity quantity {problem.assigned.quantity};

  EquilibriumSolution<Field> solution {
    SolutionStatus::NotConverged, 0, first_iterate(problem, start)};
  EquilibriumIterate<Field>& current {solution.iterate};
  for (int iteration {0}; iteration < maximum_iterations; ++iteration)
  {
    solution.iteration_count = iteration;
    const GasMoles<Field> gas {gas_moles(problem, current)};
    Field response[SPECIES_COUNT] {};
    Field heat_capacity {zero};
    for (int j {0}; j < SPECIES_COUNT; ++j)
    {
      if (problem.active[j])
      {
        const StandardState<Field>& state {current.standard_states[j]};
        // q_j of (4.12), and cp_f/R per mole of gas.
        response[j] = quantity == AssignedQuantity::SpecificEntropy ?
          state.entropy - current.log_mole_fractions[j] -
            problem.log_pressure_ratio :
          state.enthalpy;
        heat_capacity += current.mole_fractions[j] * state.heat_capacity;
      }
    }
    heat_capacity *= gas.amount;
    Field total {zero};
    center_response(problem, current, gas, response, total);
    NewtonSystem<Field> system {curvature(problem, current, gas, response)};

    // The slope of the dual, Eq. (4.15).
    Field residual {zero};
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      if (problem.unknown[i])
      {
        system.right_side[i] = problem.element_amounts[i] - gas.elements[i];
        residual += std::fabs(system.right_side[i]) /
          problem.element_amounts[i];
      }
    }
    if (problem.with_graphite)
    {
      const Field carbon {problem.element_amounts[CARBON]};
      heat_capacity += carbon * current.graphite.heat_capacity;
      total += carbon * (quantity == AssignedQuantity::SpecificEntropy ?
        current.graphite.entropy : current.graphite.enthalpy);
    }
    SolutionStatus status {SolutionStatus::Converged};
    if (quantity == AssignedQuantity::Temperature)
    {
      system.strike(THERMAL);
    }
    else
    {
      const Field excess {
        quantity == AssignedQuantity::SpecificEnthalpy ?
          problem.assigned.value / (gas_constant * current.temperature) -
            total :
          problem.assigned.value / gas_constant - total};
      if (excess > zero &&
        current.temperature >= problem.table->maximum_temperature())
      {
        status = SolutionStatus::TemperatureAboveRange;
        system.strike(THERMAL);
      }
      else if (excess < zero &&
        current.temperature <= problem.table->minimum_temperature())
      {
        status = SolutionStatus::TemperatureBelowRange;
        system.strike(THERMAL);
      }
      else
      {
        system.matrix[THERMAL][THERMAL] += heat_capacity;
        system.right_side[THERMAL] = excess;
        residual += std::fabs(excess) / heat_capacity;
      }
    }
    if (residual <= residual_tolerance)
    {
      solution.status = status;
      return solution;
    }

    system.solve();
    Field changes[SPECIES_COUNT] {};
    for (int j {0}; j < SPECIES_COUNT; ++j)
    {
      if (problem.active[j])
      {
        changes[j] = response[j] * system.right_side[THERMAL];
        for (int i {0}; i < ELEMENT_COUNT; ++i)
        {
          if (problem.unknown[i])
          {
            changes[j] += element_response(problem, gas, i, j) *
              system.right_side[i];
          }
        }
      }
    }
    Field fraction {step_fraction(
      problem, current, changes, system.right_side[THERMAL])};
    const Field least {
      current.dual_value - dual_tolerance * current.dual_scale};
    bool accepted {false};
    for (int halving {0}; halving < maximum_halvings; ++halving)
    {
      const EquilibriumIterate<Field> next {advanced(
        problem, current, system.right_side, fraction)};
      if (next.dual_value >= least)
      {
        current = next;
        accepted = true;
        break;
      }
      fraction *= half;
    }
    if (!accepted)
    {
      return solution;
    }
  }
  solution.iteration_count = maximum_iterations;
  return solution;
}

/// False if an element that is there is in none of the gases.
template <std::floating_point Field>
COSMOS_HOST_DEVICE bool make_equilibrium_problem(
  const ThermodynamicTable<Field>& table,
  const Field (&element_amounts)[ELEMENT_COUNT],
  const AssignedState<Field>& assigned,
  const Field pressure,
  const bool with_graphite,
  EquilibriumProblem<Field>& problem)
{
  const Field zero {static_cast<Field>(0)};
  problem.table = &table;
  problem.assigned = assigned;
  problem.pressure = pressure;
  problem.log_pressure_ratio =
    std::log(pressure / static_cast<Field>(STANDARD_PRESSURE));
  problem.with_graphite = with_graphite;
  problem.unknown_mass = zero;
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    problem.element_amounts[i] = element_amounts[i];
    problem.unknown[i] =
      element_amounts[i] > zero && !(with_graphite && i == CARBON);
    if (problem.unknown[i])
    {
      problem.unknown_mass += table.atomic_mass(i) * element_amounts[i];
    }
  }
  bool held[ELEMENT_COUNT] {};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    problem.active[j] = table.is_included(j);
    problem.unknown_masses[j] = zero;
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      const Field atoms {table.atoms(j)[i]};
      if (atoms > zero && !(element_amounts[i] > zero))
      {
        problem.active[j] = false;
      }
      if (problem.unknown[i])
      {
        problem.unknown_masses[j] += table.atomic_mass(i) * atoms;
      }
    }
    if (!problem.active[j])
    {
      problem.unknown_masses[j] = zero;
      continue;
    }
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      held[i] = held[i] || table.atoms(j)[i] > zero;
    }
  }
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    if (element_amounts[i] > zero && !held[i])
    {
      return false;
    }
  }
  return true;
}

/// Section 5: the properties of the state the solver ended at, with the
/// derivatives of a mixture that reacts.
template <std::floating_point Field>
COSMOS_HOST_DEVICE GasState<Field> equilibrium_state(
  const EquilibriumProblem<Field>& problem,
  const EquilibriumIterate<Field>& iterate,
  const Composition<Field>& composition,
  const int iteration_count)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  GasState<Field> state {frozen_state_at(
    *problem.table,
    composition,
    iterate.temperature,
    problem.pressure,
    iteration_count)};

  // xi_j and eta_j of (5.2): solve H u = -H_theta for each, use (4.14).
  const GasMoles<Field> gas {gas_moles(problem, iterate)};
  Field responses[2][SPECIES_COUNT] {};
  for (int variable {0}; variable < 2; ++variable)
  {
    for (int j {0}; j < SPECIES_COUNT; ++j)
    {
      if (problem.active[j])
      {
        responses[variable][j] = variable == 0 ?
          iterate.standard_states[j].enthalpy : -one;
      }
    }
    Field total {zero};
    center_response(problem, iterate, gas, responses[variable], total);
    NewtonSystem<Field> system {
      curvature(problem, iterate, gas, responses[variable])};
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      system.right_side[i] =
        problem.unknown[i] ? -system.matrix[i][THERMAL] : zero;
    }
    system.strike(THERMAL);
    system.solve();
    for (int j {0}; j < SPECIES_COUNT; ++j)
    {
      if (problem.active[j])
      {
        for (int i {0}; i < ELEMENT_COUNT; ++i)
        {
          if (problem.unknown[i])
          {
            responses[variable][j] +=
              element_response(problem, gas, i, j) * system.right_side[i];
          }
        }
      }
    }
  }
  Field temperature_square {zero};
  Field cross {zero};
  Field pressure_square {zero};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    const Field x {iterate.mole_fractions[j]};
    temperature_square += x * responses[0][j] * responses[0][j];
    cross += x * responses[0][j] * responses[1][j];
    pressure_square += x * responses[1][j] * responses[1][j];
  }
  // Eqs. (5.4) and (5.5).
  state.heat_capacity = state.frozen_heat_capacity +
    state.specific_gas_constant() * temperature_square;
  state.thermal_expansion = one - cross;
  state.compressibility = one + pressure_square;
  state.set_acoustics();

  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    state.element_amounts[i] = problem.element_amounts[i];
    state.element_potentials[i] =
      problem.unknown[i] ? iterate.potentials[i] : zero;
  }
  const Field graphite_potential {iterate.graphite.chemical_potential()};
  if (problem.with_graphite)
  {
    state.element_potentials[CARBON] = graphite_potential;
    state.graphite_activity = one;
  }
  else if (problem.unknown[CARBON])
  {
    state.graphite_activity =
      std::exp(iterate.potentials[CARBON] - graphite_potential);
  }
  const Field liquid_potential {problem.table->liquid_water_potential(
    TemperatureBasis<Field>::at(iterate.temperature))};
  if (problem.unknown[HYDROGEN] && problem.unknown[OXYGEN] &&
    liquid_potential == liquid_potential)
  {
    state.liquid_water_activity = std::exp(
      static_cast<Field>(2) * iterate.potentials[HYDROGEN] +
      iterate.potentials[OXYGEN] - liquid_potential);
  }
  return state;
}

} // namespace Detail

/// The equilibrium of a kilogram of mixture made of these atoms, in mol/kg of
/// C, H, O and N, at `pressure` in Pa. Every status but Converged comes with
/// NaN in all numbers.
template <std::floating_point Field>
COSMOS_HOST_DEVICE GasState<Field> equilibrium(
  const ThermodynamicTable<Field>& table,
  const Field (&element_amounts)[ELEMENT_COUNT],
  const AssignedState<Field>& assigned,
  const Field pressure,
  const CarbonPhase carbon_phase,
  const StartingPoint<Field>& start)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Field eps {Utilities::MACHINE_EPSILON<Field>};
  const auto failed = [](const SolutionStatus status, const int iterations)
  {
    return GasState<Field>::failed(status, iterations);
  };
  if (!(pressure > zero) || !std::isfinite(pressure))
  {
    return failed(SolutionStatus::InvalidInput, 0);
  }
  Field mass {zero};
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    if (!(element_amounts[i] >= zero) || !std::isfinite(element_amounts[i]))
    {
      return failed(SolutionStatus::InvalidInput, 0);
    }
    mass += table.atomic_mass(i) * element_amounts[i];
  }
  if (!(std::fabs(mass - one) <= static_cast<Field>(1.0e-6)))
  {
    return failed(SolutionStatus::InvalidInput, 0);
  }
  Detail::EquilibriumProblem<Field> problem {};
  if (!Detail::make_equilibrium_problem(
    table, element_amounts, assigned, pressure, false, problem) ||
    !std::isfinite(assigned.value))
  {
    return failed(SolutionStatus::InvalidInput, 0);
  }
  if (assigned.quantity == AssignedQuantity::Temperature)
  {
    if (assigned.value < table.minimum_temperature())
    {
      return failed(SolutionStatus::TemperatureBelowRange, 0);
    }
    if (assigned.value > table.maximum_temperature())
    {
      return failed(SolutionStatus::TemperatureAboveRange, 0);
    }
  }

  Detail::EquilibriumSolution<Field> solution {
    Detail::solve_equilibrium(problem, start)};
  int iteration_count {solution.iteration_count};
  Composition<Field> composition {};
  if (carbon_phase == CarbonPhase::GraphiteAllowed &&
    element_amounts[CARBON] > zero)
  {
    const bool gas_failed {solution.status == SolutionStatus::NotConverged};
    const Field graphite_potential {
      solution.iterate.graphite.chemical_potential()};
    const Field slack {static_cast<Field>(512) * eps *
      (one + std::fabs(graphite_potential))};
    if (gas_failed || solution.iterate.potentials[CARBON] >
      graphite_potential + slack)
    {
      Detail::make_equilibrium_problem(
        table, element_amounts, assigned, pressure, true, problem);
      StartingPoint<Field> second_start {start};
      if (!gas_failed)
      {
        second_start.temperature = solution.iterate.temperature;
        for (int j {0}; j < SPECIES_COUNT; ++j)
        {
          second_start.mole_fractions[j] = solution.iterate.mole_fractions[j];
        }
      }
      solution = Detail::solve_equilibrium(problem, second_start);
      iteration_count += solution.iteration_count;
      const Detail::GasMoles<Field> gas {
        Detail::gas_moles(problem, solution.iterate)};
      // Eq. (4.22).
      const Field graphite_amount {
        element_amounts[CARBON] - gas.elements[CARBON]};
      if (solution.status == SolutionStatus::Converged &&
        !(graphite_amount >=
          -static_cast<Field>(4096) * eps * element_amounts[CARBON]))
      {
        solution.status = SolutionStatus::NotConverged;
      }
      composition.graphite_amount =
        graphite_amount > zero ? graphite_amount : zero;
    }
  }
  if (solution.status != SolutionStatus::Converged)
  {
    return failed(solution.status, iteration_count);
  }
  composition.gas_amount =
    Detail::gas_moles(problem, solution.iterate).amount;
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    composition.mole_fractions[j] = solution.iterate.mole_fractions[j];
  }
  return Detail::equilibrium_state(
    problem, solution.iterate, composition, iteration_count);
}

// A kernel passes it by value.
static_assert(std::is_trivially_copyable_v<StartingPoint<double>>);
static_assert(std::is_trivially_copyable_v<StartingPoint<float>>);

} // namespace Thermochemistry
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_EQUILIBRIUM_H
