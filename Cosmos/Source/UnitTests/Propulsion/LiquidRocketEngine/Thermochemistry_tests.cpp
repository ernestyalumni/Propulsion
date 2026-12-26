//------------------------------------------------------------------------------
/// \file Thermochemistry_tests.cpp
/// \brief Chemical equilibrium and rocket performance against the
///   thermodynamics they stand for.
///
/// Derivation: documents/derivations/ChemicalEquilibrium.md; an equation number
/// in parentheses is one of that note. The questions here are not those of the
/// Rust twin: atoms are compared with statistical mechanics, small tables with
/// the one reaction they allow, the full table with random reactions, the Euler
/// and Maxwell relations, and the nozzle with an integral along its isentrope.
//------------------------------------------------------------------------------
#include "Numerical/ODE/StateVector.h"
#include "Propulsion/LiquidRocketEngine/FlightEngine.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/PerformanceMap.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Preburner.h"
#include "Utilities/Batch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace Propulsion::LiquidRocketEngine::Thermochemistry;

namespace GoogleUnitTests
{
namespace LiquidRocketEngineThermochemistry
{

// A CUDA kernel receives these by memcpy.
static_assert(std::is_standard_layout_v<ThermodynamicTable<double>>);
static_assert(std::is_trivially_copyable_v<ThermodynamicTable<double>>);
static_assert(std::is_trivially_copyable_v<GasState<double>>);
static_assert(std::is_trivially_copyable_v<PerformanceMapWork<double>>);

using Table = ThermodynamicTable<double>;
using State = GasState<double>;
using Assigned = AssignedState<double>;
using Stream = PropellantStream<double>;
using Exit = NozzleExit<double>;
using Reals = std::array<double, SPECIES_COUNT>;

constexpr double gas_constant {UNIVERSAL_GAS_CONSTANT};
constexpr double nan_value {std::numeric_limits<double>::quiet_NaN()};
constexpr double infinity {std::numeric_limits<double>::infinity()};

#define EXPECT_RELATIVE(computed, expected, tolerance) \
  EXPECT_NEAR(computed, expected, (tolerance) * std::abs(expected))

const Table& table()
{
  static const Table all {Table::with_all_species()};
  return all;
}

Table table_of(const std::vector<Species>& list)
{
  return Table::with_species(list);
}

struct Mixture
{
  double amounts[ELEMENT_COUNT]; ///< mol of atoms in a kilogram
};

/// A kilogram with the atoms C : H : O : N in this proportion.
Mixture kilogram(
  const double carbon,
  const double hydrogen,
  const double oxygen,
  const double nitrogen)
{
  Mixture mixture {{carbon, hydrogen, oxygen, nitrogen}};
  double mass {0.0};
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    mass += mixture.amounts[i] * ATOMIC_MASSES[i];
  }
  for (double& amount : mixture.amounts)
  {
    amount /= mass;
  }
  return mixture;
}

State solve(
  const Table& gases,
  const Mixture& mixture,
  const Assigned& assigned,
  const double pressure,
  const CarbonPhase phase = CarbonPhase::GasOnly)
{
  return equilibrium(gases, mixture.amounts, assigned, pressure, phase,
    StartingPoint<double>::cold());
}

State at(
  const Mixture& mixture,
  const double temperature,
  const double pressure,
  const CarbonPhase phase = CarbonPhase::GasOnly)
{
  return solve(
    table(), mixture, Assigned::temperature(temperature), pressure, phase);
}

double fraction(const State& state, const Species species)
{
  return state.composition.mole_fractions[index(species)];
}

StandardState<double> standard(const Species species, const double temperature)
{
  return table().standard_state(
    index(species), TemperatureBasis<double>::at(temperature));
}

StandardState<double> graphite(const double temperature)
{
  return table().graphite(TemperatureBasis<double>::at(temperature));
}

/// mu_j / (R T) of a gas in the mixture, from its definition (4.2).
double potential(const State& state, const int j)
{
  return table().standard_state(
      j, TemperatureBasis<double>::at(state.temperature)).chemical_potential() +
    std::log(state.composition.mole_fractions[j] * state.pressure /
      STANDARD_PRESSURE);
}

double bisect(
  const std::function<double(double)>& increasing,
  double low,
  double high)
{
  for (int k {0}; k < 200; ++k)
  {
    const double middle {0.5 * (low + high)};
    (increasing(middle) < 0.0 ? low : high) = middle;
  }
  return 0.5 * (low + high);
}

/// LOX and methane at a main chamber's mixture ratio, a preburner's, a mixture
/// with nitrogen, hydrogen, kerosene. None at a phase boundary.
const std::vector<Mixture> mixtures {
  kilogram(1.0, 4.0, 3.61, 0.0),
  kilogram(1.0, 4.0, 0.30, 0.0),
  kilogram(1.0, 4.0, 4.50, 0.70),
  kilogram(0.0, 2.0, 0.76, 0.02),
  kilogram(1.0, 1.95, 2.10, 0.0)};

//------------------------------------------------------------------------------
// Data of the species
//------------------------------------------------------------------------------

/// Levels of the electrons of a neutral atom: weight and energy in 1/cm.
/// H: the next level lies at 82259 1/cm and does not matter at 6000 K.
/// N and O: NIST, Handbook of Basic Atomic Spectroscopic Data, "Energy Levels
/// of Neutral Nitrogen / Oxygen", physics.nist.gov/PhysRefData/Handbook,
/// accessed 2026-12-25.
struct Atom
{
  Species species;
  std::vector<std::array<double, 2>> levels;
};

const std::vector<Atom> atoms {
  {Species::HydrogenAtom, {{2.0, 0.0}}},
  {Species::NitrogenAtom, {{4.0, 0.0}, {6.0, 19224.464}, {4.0, 19233.177},
    {2.0, 28838.920}, {4.0, 28839.306}}},
  {Species::OxygenAtom, {{5.0, 0.0}, {3.0, 158.265}, {1.0, 226.977},
    {5.0, 15867.862}, {1.0, 33792.583}}}};

TEST(Thermochemistry, AtomsFollowStatisticalMechanics)
{
  // Translation in a box (Sackur and Tetrode) and the partition function of the
  // electrons give everything but the heat of formation.
  constexpr double boltzmann {1.380649e-23};
  constexpr double planck {6.62607015e-34};
  constexpr double avogadro {6.02214076e23};
  constexpr double light {2.99792458e10}; // cm/s
  struct Exact
  {
    double heat_capacity, energy, entropy; // cp/R, (h - h0)/RT, s/R
  };
  const auto exact = [&](const Atom& atom, const double temperature)
  {
    double sum {0.0};
    double first {0.0};
    double second {0.0};
    for (const auto& [weight, level] : atom.levels)
    {
      const double x {planck * light * level / (boltzmann * temperature)};
      sum += weight * std::exp(-x);
      first += weight * x * std::exp(-x);
      second += weight * x * x * std::exp(-x);
    }
    const double mean {first / sum};
    const double mass {
      table().molar_mass(index(atom.species)) / avogadro};
    const double volume {boltzmann * temperature / STANDARD_PRESSURE};
    const double states {volume * std::pow(2.0 * std::numbers::pi * mass *
      boltzmann * temperature / (planck * planck), 1.5)};
    return Exact {2.5 + second / sum - mean * mean, 2.5 + mean,
      2.5 + mean + std::log(states * sum)};
  };
  for (const Atom& atom : atoms)
  {
    const double from {298.15};
    const double base {from * (standard(atom.species, from).enthalpy -
      exact(atom, from).energy)};
    for (const double temperature : {300.0, 700.0, 1000.0, 1001.0, 2500.0,
      4000.0, 5900.0})
    {
      const StandardState<double> found {standard(atom.species, temperature)};
      const Exact expected {exact(atom, temperature)};
      EXPECT_RELATIVE(found.heat_capacity, expected.heat_capacity, 4.0e-4);
      EXPECT_NEAR(found.enthalpy - base / temperature, expected.energy, 1.0e-4);
      EXPECT_NEAR(found.entropy, expected.entropy, 1.0e-4);
    }
  }
}

TEST(Thermochemistry, HeatsOfFormationAndEntropiesAreThoseOfCodata)
{
  // CODATA Key Values for Thermodynamics, 298.15 K and 1 bar, with their
  // uncertainties, kJ/mol and J/(mol K).
  // https://www.codata.info/resources/databases/key1.html, accessed 2026-12-25.
  struct Key
  {
    Species species;
    double enthalpy, enthalpy_error, entropy, entropy_error;
  };
  const double temperature {298.15};
  for (const Key& key : std::vector<Key> {
    {Species::OxygenAtom, 249.18, 0.10, 161.059, 0.003},
    {Species::Oxygen, 0.0, 0.0, 205.152, 0.005},
    {Species::HydrogenAtom, 217.998, 0.006, 114.717, 0.002},
    {Species::Hydrogen, 0.0, 0.0, 130.680, 0.003},
    {Species::Water, -241.826, 0.040, 188.835, 0.010},
    {Species::NitrogenAtom, 472.68, 0.40, 153.301, 0.003},
    {Species::Nitrogen, 0.0, 0.0, 191.609, 0.004},
    {Species::CarbonMonoxide, -110.53, 0.17, 197.660, 0.004},
    {Species::CarbonDioxide, -393.51, 0.13, 213.785, 0.010}})
  {
    const StandardState<double> state {standard(key.species, temperature)};
    EXPECT_NEAR(1.0e-3 * state.enthalpy * gas_constant * temperature,
      key.enthalpy, key.enthalpy_error + 0.001);
    EXPECT_NEAR(
      state.entropy * gas_constant, key.entropy, key.entropy_error + 0.02);
  }
  EXPECT_NEAR(graphite(temperature).entropy * gas_constant, 5.74, 0.10);
  // The vapour pressure of water at 298.15 K follows from the Gibbs energies of
  // steam (-241.826, 188.835) and water (-285.830, 69.95): 3.15 kPa.
  const double vapour {STANDARD_PRESSURE * std::exp(
    table().liquid_water_potential(TemperatureBasis<double>::at(temperature)) -
    standard(Species::Water, temperature).chemical_potential())};
  EXPECT_RELATIVE(vapour, STANDARD_PRESSURE * std::exp(
    (-285830.0 + 241826.0) / (gas_constant * temperature) +
    (188.835 - 69.95) / gas_constant), 5.0e-3);
}

TEST(Thermochemistry, NasasOwnFitsMeetToTheirLastDigits)
{
  // NASA made neighbouring fits agree (TP-2002-211556 p. 3), so the printed
  // coefficients check one another: a wrong digit in any of them opens a gap.
  // Section 2.2 of the note has the largest: in cp/R, in h/RT and in s/R.
  const auto expect_meeting = [](
    const double (&lower)[COEFFICIENT_COUNT],
    const double (&upper)[COEFFICIENT_COUNT],
    const double temperature,
    const double size)
  {
    const TemperatureBasis<double> basis {
      TemperatureBasis<double>::at(temperature)};
    const StandardState<double> below {
      NasaPolynomial<double>::from_double(lower).standard_state(basis)};
    const StandardState<double> above {
      NasaPolynomial<double>::from_double(upper).standard_state(basis)};
    EXPECT_NEAR(above.heat_capacity, below.heat_capacity, 5.0e-8 * size);
    EXPECT_NEAR(above.enthalpy, below.enthalpy, 1.6e-7 * size);
    EXPECT_NEAR(above.entropy, below.entropy, 4.0e-8 * size);
  };
  for (const SpeciesRecord& record : SPECIES_RECORDS)
  {
    expect_meeting(record.low, record.high, 1000.0, 1.0);
  }
  expect_meeting(
    GRAPHITE_COEFFICIENTS[0], GRAPHITE_COEFFICIENTS[1], 600.0, 1.0);
  expect_meeting(
    GRAPHITE_COEFFICIENTS[1], GRAPHITE_COEFFICIENTS[2], 2000.0, 1.0);
  // The terms of liquid water are a thousand times larger than their sum, and
  // its gap in h/RT is 5.2e-5.
  expect_meeting(LIQUID_WATER_COEFFICIENTS[0], LIQUID_WATER_COEFFICIENTS[1],
    373.15, 350.0);
}

TEST(Thermochemistry, CurvesHaveNoStepWhereTheirPiecesMeet)
{
  // A step in h or s would be a latent heat or a false kink in a nozzle.
  const auto expect_joined = [](const auto& curve, const double temperature)
  {
    const double near {temperature * (1.0 + 1.0e-12)};
    const StandardState<double> below {
      curve(TemperatureBasis<double>::at(temperature))};
    const StandardState<double> above {
      curve(TemperatureBasis<double>::at(near))};
    EXPECT_NEAR(above.enthalpy, below.enthalpy, 1.0e-10);
    EXPECT_NEAR(above.entropy, below.entropy, 1.0e-10);
  };
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    expect_joined([j](const auto& basis)
      {
        return table().standard_state(j, basis);
      }, 1000.0);
  }
  for (const double temperature : {600.0, 2000.0})
  {
    expect_joined([](const auto& basis)
      {
        return table().graphite(basis);
      }, temperature);
  }
  const double boiling {373.15};
  EXPECT_NEAR(
    table().liquid_water_potential(TemperatureBasis<double>::at(boiling)),
    table().liquid_water_potential(
      TemperatureBasis<double>::at(boiling * (1.0 + 1.0e-12))), 1.0e-9);
  EXPECT_TRUE(std::isnan(
    table().liquid_water_potential(TemperatureBasis<double>::at(601.0))));
}

TEST(Thermochemistry, TheTableRefusesAnEmptyList)
{
  EXPECT_THROW(table_of({}), std::invalid_argument);
  const Table few {table_of({Species::Water, Species::Hydrogen})};
  EXPECT_TRUE(few.is_included(index(Species::Water)));
  EXPECT_FALSE(few.is_included(index(Species::Oxygen)));
}

//------------------------------------------------------------------------------
// Tables so small that one reaction decides
//------------------------------------------------------------------------------

TEST(Thermochemistry, OneReactionBetweenThreeGasesIsFoundByBisection)
{
  // 2 X + O2 = 2 XO with X = H2 or CO. The extent is the root of the law of
  // mass action; no element potential takes part.
  struct Oxidation
  {
    Species fuel, product;
    std::array<double, 3> per_fuel; // C, H, O
  };
  for (const Oxidation& reaction : std::vector<Oxidation> {
    {Species::Hydrogen, Species::Water, {0.0, 2.0, 0.0}},
    {Species::CarbonMonoxide, Species::CarbonDioxide, {1.0, 0.0, 1.0}}})
  {
    const Table gases {
      table_of({reaction.fuel, Species::Oxygen, reaction.product})};
    for (const double oxygen : {0.2, 0.5, 1.7}) // mol O2 for a mol of fuel
    {
      for (const double temperature : {1500.0, 2800.0, 4500.0})
      {
        for (const double pressure : {1.0e4, 3.0e7})
        {
          const double logarithm {
            standard(reaction.fuel, temperature).chemical_potential() +
            0.5 * standard(Species::Oxygen, temperature).chemical_potential() -
            standard(reaction.product, temperature).chemical_potential() +
            0.5 * std::log(pressure / STANDARD_PRESSURE)};
          // Amounts for one mol of fuel; z is the logarithm of what is left of
          // the scarce reactant, so that a small remainder keeps its digits.
          const double most {std::min(1.0, 2.0 * oxygen)};
          const auto amounts = [&](const double z)
          {
            const double left {most * std::exp(z)};
            const double extent {most - left};
            return std::array<double, 3> {
              most < 1.0 ? 1.0 - extent : left,
              most < 1.0 ? 0.5 * left : oxygen - 0.5 * extent,
              extent};
          };
          const double z {bisect([&](const double value)
            {
              const std::array<double, 3> n {amounts(value)};
              return std::log(n[0] / n[2]) +
                0.5 * std::log(n[1] / (n[0] + n[1] + n[2])) + logarithm;
            }, -60.0, -1.0e-13)};
          const std::array<double, 3> n {amounts(z)};
          const double total {n[0] + n[1] + n[2]};
          const Mixture mixture {kilogram(reaction.per_fuel[0],
            reaction.per_fuel[1], reaction.per_fuel[2] + 2.0 * oxygen, 0.0)};
          const State state {solve(gases, mixture,
            Assigned::temperature(temperature), pressure)};
          ASSERT_TRUE(state.is_converged());
          EXPECT_RELATIVE(fraction(state, reaction.fuel), n[0] / total, 1e-9);
          EXPECT_RELATIVE(fraction(state, Species::Oxygen), n[1] / total, 1e-9);
          EXPECT_RELATIVE(
            fraction(state, reaction.product), n[2] / total, 1e-9);
        }
      }
    }
  }
}

TEST(Thermochemistry, WaterGasShiftHasAClosedForm)
{
  // CO + H2O = CO2 + H2 from equal amounts of CO and H2O: the reacted share is
  // sqrt(K) / (1 + sqrt(K)) at any pressure. The number of moles is fixed, so
  // alpha = kappa = 1, but the heat of reaction still adds to cp:
  // (dh/RT)^2 / sum(1/n_j), from d(ln K)/dT = dh/(R T^2).
  const Table gases {table_of({Species::CarbonMonoxide, Species::Water,
    Species::CarbonDioxide, Species::Hydrogen})};
  const Mixture mixture {kilogram(1.0, 2.0, 2.0, 0.0)};
  for (const double temperature : {700.0, 1100.0, 3000.0})
  {
    const StandardState<double> co {
      standard(Species::CarbonMonoxide, temperature)};
    const StandardState<double> steam {standard(Species::Water, temperature)};
    const StandardState<double> dioxide {
      standard(Species::CarbonDioxide, temperature)};
    const StandardState<double> hydrogen {
      standard(Species::Hydrogen, temperature)};
    const double root {std::exp(0.5 * (co.chemical_potential() +
      steam.chemical_potential() - dioxide.chemical_potential() -
      hydrogen.chemical_potential()))};
    const double share {root / (1.0 + root)};
    const double heat {
      dioxide.enthalpy + hydrogen.enthalpy - co.enthalpy - steam.enthalpy};
    const double products {0.5 * share};
    const double reactants {0.5 - products};
    const double frozen {reactants * (co.heat_capacity + steam.heat_capacity) +
      products * (dioxide.heat_capacity + hydrogen.heat_capacity)};
    const double reacting {
      frozen + heat * heat / (2.0 / products + 2.0 / reactants)};
    for (const double pressure : {1.0e3, 1.0e7})
    {
      const State state {solve(gases, mixture,
        Assigned::temperature(temperature), pressure)};
      ASSERT_TRUE(state.is_converged());
      EXPECT_NEAR(fraction(state, Species::Hydrogen), products, 1.0e-11);
      EXPECT_NEAR(fraction(state, Species::Water), reactants, 1.0e-11);
      EXPECT_NEAR(state.thermal_expansion, 1.0, 1.0e-11);
      EXPECT_NEAR(state.compressibility, 1.0, 1.0e-11);
      const double specific {gas_constant / state.molar_mass};
      EXPECT_RELATIVE(state.heat_capacity, reacting * specific, 1.0e-10);
      EXPECT_RELATIVE(state.speed_of_sound, std::sqrt(
        reacting / (reacting - 1.0) * specific * temperature), 1.0e-10);
    }
  }
}

TEST(Thermochemistry, SootBuffersTheCarbonOxides)
{
  // 2 CO = CO2 + C. Beside graphite the gas is a function of T and p alone, and
  // the balance of the atoms says how much graphite there is.
  const Table gases {
    table_of({Species::CarbonMonoxide, Species::CarbonDioxide})};
  const double temperature {1100.0};
  const double pressure {2.0e5};
  const double constant {std::exp(
    2.0 * standard(Species::CarbonMonoxide, temperature).chemical_potential() -
    standard(Species::CarbonDioxide, temperature).chemical_potential() -
    graphite(temperature).chemical_potential()) * pressure /
    STANDARD_PRESSURE};
  // x_CO2 / x_CO^2 = K, x_CO + x_CO2 = 1.
  const double monoxide {2.0 / (1.0 + std::sqrt(1.0 + 4.0 * constant))};
  const double oxygen_per_gas {2.0 - monoxide};
  for (const double oxygen : {0.3, 0.9, 1.0})
  {
    // One mol of C, `oxygen` mol of O.
    const double gas {oxygen / oxygen_per_gas};
    const Mixture mixture {kilogram(1.0, 0.0, oxygen, 0.0)};
    const State state {solve(gases, mixture, Assigned::temperature(temperature),
      pressure, CarbonPhase::GraphiteAllowed)};
    ASSERT_TRUE(state.is_converged());
    EXPECT_RELATIVE(fraction(state, Species::CarbonMonoxide), monoxide, 1e-11);
    EXPECT_RELATIVE(state.composition.graphite_amount,
      mixture.amounts[CARBON] * (1.0 - gas), 1.0e-10);
    EXPECT_NEAR(state.graphite_activity, 1.0, 1.0e-11);
  }
  // More oxygen than the buffer holds: no graphite, whether allowed or not.
  const State clean {solve(gases, kilogram(1.0, 0.0, 1.01 * oxygen_per_gas,
    0.0), Assigned::temperature(temperature), pressure,
    CarbonPhase::GraphiteAllowed)};
  ASSERT_TRUE(clean.is_converged());
  EXPECT_EQ(clean.composition.graphite_amount, 0.0);
  EXPECT_LT(clean.graphite_activity, 1.0);
}

TEST(Thermochemistry, GraphiteCannotMakeUpForMissingCarbon)
{
  // Two atoms of oxygen for one of carbon and no gas but CO: neither the gas
  // alone nor soot, of which there would have to be less than nothing, has
  // these atoms. A state would be a wrong answer.
  for (const CarbonPhase phase :
    {CarbonPhase::GasOnly, CarbonPhase::GraphiteAllowed})
  {
    EXPECT_EQ(solve(table_of({Species::CarbonMonoxide}),
      kilogram(1.0, 0.0, 2.0, 0.0), Assigned::temperature(1500.0), 1.0e5, phase)
      .status, SolutionStatus::NotConverged);
  }
}

TEST(Thermochemistry, TablesOfAFewGasesSolveWhereTheySpanTheirElements)
{
  // Three gases with atoms that are independent leave no freedom at all: the
  // balances alone give the moles, by elimination, whatever T and p.
  const Table gases {
    table_of({Species::Methane, Species::Water, Species::Ammonia})};
  // One mol of CH4, two of H2O, half a mol of NH3.
  const Mixture mixture {kilogram(1.0, 4.0 + 4.0 + 1.5, 2.0, 0.5)};
  for (const double temperature : {300.0, 1000.0, 6000.0})
  {
    for (const double pressure : {1.0, 1.0e5, 1.0e10})
    {
      const State state {solve(
        gases, mixture, Assigned::temperature(temperature), pressure)};
      ASSERT_TRUE(state.is_converged());
      EXPECT_RELATIVE(fraction(state, Species::Methane), 1.0 / 3.5, 1.0e-12);
      EXPECT_RELATIVE(fraction(state, Species::Water), 2.0 / 3.5, 1.0e-12);
      EXPECT_RELATIVE(fraction(state, Species::Ammonia), 0.5 / 3.5, 1.0e-12);
      EXPECT_RELATIVE(state.heat_capacity, state.frozen_heat_capacity, 1e-12);
    }
  }
}

//------------------------------------------------------------------------------
// The full table
//------------------------------------------------------------------------------

double determinant(std::array<std::array<double, 4>, 4> a)
{
  double result {1.0};
  for (int k {0}; k < 4; ++k)
  {
    int pivot {k};
    for (int i {k + 1}; i < 4; ++i)
    {
      pivot = std::abs(a[i][k]) > std::abs(a[pivot][k]) ? i : pivot;
    }
    if (a[pivot][k] == 0.0)
    {
      return 0.0;
    }
    if (pivot != k)
    {
      std::swap(a[pivot], a[k]);
      result = -result;
    }
    result *= a[k][k];
    for (int i {k + 1}; i < 4; ++i)
    {
      const double factor {a[i][k] / a[k][k]};
      for (int j {k}; j < 4; ++j)
      {
        a[i][j] -= factor * a[k][j];
      }
    }
  }
  return result;
}

TEST(Thermochemistry, NoReactionBetweenAnyFiveGasesLowersTheGibbsEnergy)
{
  // Five gases of four elements have one reaction, whose coefficients are the
  // minors of their atoms (Cramer). At the minimum of G its affinity is zero,
  // and an extent t raises G / RT by t^2/2 (sum nu^2/n - (sum nu)^2 / sum n).
  std::mt19937 random {20261225};
  std::uniform_int_distribution<int> any {0, SPECIES_COUNT - 1};
  const State state {at(mixtures[2], 3400.0, 2.0e6)};
  ASSERT_TRUE(state.is_converged());
  Reals moles {};
  double total {0.0};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    moles[j] =
      state.composition.mole_fractions[j] * state.composition.gas_amount;
    total += moles[j];
  }
  int tried {0};
  while (tried < 300)
  {
    std::array<int, 5> chosen {};
    for (int& j : chosen)
    {
      j = any(random);
    }
    std::array<double, 5> nu {};
    double size {0.0};
    for (int left_out {0}; left_out < 5; ++left_out)
    {
      std::array<std::array<double, 4>, 4> minor {};
      for (int column {0}; column < 4; ++column)
      {
        const int j {chosen[column + (column >= left_out)]};
        for (int i {0}; i < 4; ++i)
        {
          minor[i][column] = table().atoms(j)[i];
        }
      }
      nu[left_out] = (left_out % 2 == 0 ? 1.0 : -1.0) * determinant(minor);
      size = std::max(size, std::abs(nu[left_out]));
    }
    if (size < 0.5)
    {
      continue;
    }
    ++tried;
    // The same gas may have been drawn twice.
    Reals change {};
    for (int k {0}; k < 5; ++k)
    {
      change[chosen[k]] += nu[k] / size;
    }
    double affinity {0.0};
    double scale {0.0};
    double extent {infinity};
    double curvature {0.0};
    double growth {0.0};
    for (int j {0}; j < SPECIES_COUNT; ++j)
    {
      if (std::abs(change[j]) > 1.0e-12)
      {
        affinity += change[j] * potential(state, j);
        scale += std::abs(change[j] * potential(state, j));
        extent = std::min(extent, 0.01 * moles[j] / std::abs(change[j]));
        curvature += change[j] * change[j] / moles[j];
        growth += change[j];
      }
      else
      {
        change[j] = 0.0;
      }
    }
    EXPECT_NEAR(affinity, 0.0, 1.0e-12 * (1.0 + scale));
    curvature -= growth * growth / total;
    if (!(curvature > 0.0))
    {
      continue; // The same gases on both sides: no change at all.
    }
    for (const double t : {extent, -extent})
    {
      // G - G_0 = sum (n + t nu) ln(x'/x), which has no large terms.
      double rise {0.0};
      const double sum {std::log1p(t * growth / total)};
      for (int j {0}; j < SPECIES_COUNT; ++j)
      {
        rise += (moles[j] + t * change[j]) *
          (std::log1p(t * change[j] / moles[j]) - sum);
      }
      EXPECT_GT(rise, 0.0);
      EXPECT_RELATIVE(rise, 0.5 * t * t * curvature, 0.02);
    }
  }
}

TEST(Thermochemistry, TheGibbsEnergyIsThatOfTheAtoms)
{
  // G is homogeneous in the amounts, so G / RT = sum b_i pi_i (Euler). It joins
  // h, s and the potentials, which the solver forms separately, and holds for
  // each way to assign the state, with graphite and without.
  for (const Mixture& mixture : mixtures)
  {
    for (const CarbonPhase phase :
      {CarbonPhase::GasOnly, CarbonPhase::GraphiteAllowed})
    {
      for (const double temperature : {650.0, 1400.0, 3700.0})
      {
        const State first {at(mixture, temperature, 5.0e6, phase)};
        ASSERT_TRUE(first.is_converged());
        for (const Assigned& assigned : {Assigned::temperature(temperature),
          Assigned::specific_enthalpy(first.specific_enthalpy),
          Assigned::specific_entropy(first.specific_entropy)})
        {
          const State state {
            solve(table(), mixture, assigned, 5.0e6, phase)};
          ASSERT_TRUE(state.is_converged());
          EXPECT_RELATIVE(state.temperature, temperature, 1.0e-11);
          double gibbs {0.0};
          for (int i {0}; i < ELEMENT_COUNT; ++i)
          {
            gibbs += mixture.amounts[i] > 0.0 ?
              mixture.amounts[i] * state.element_potentials[i] : 0.0;
          }
          EXPECT_RELATIVE((state.specific_enthalpy / state.temperature -
            state.specific_entropy) / gas_constant, gibbs, 1.0e-12);
        }
      }
    }
  }
}

TEST(Thermochemistry, DerivativesObeyTheirDefinitionsAndMaxwell)
{
  int with_graphite {0};
  for (const Mixture& mixture : mixtures)
  {
    for (const auto& [temperature, pressure] :
      std::vector<std::array<double, 2>> {
        {850.0, 3.0e6}, {2200.0, 2.0e4}, {3600.0, 2.0e7}, {4800.0, 1.0e5}})
    {
      const CarbonPhase phase {CarbonPhase::GraphiteAllowed};
      const State here {at(mixture, temperature, pressure, phase)};
      ASSERT_TRUE(here.is_converged());
      with_graphite += here.composition.graphite_amount > 0.0;
      constexpr double step {1.0e-4};
      const State hot {at(mixture, temperature * (1 + step), pressure, phase)};
      const State cold {at(mixture, temperature * (1 - step), pressure, phase)};
      const State high {at(mixture, temperature, pressure * (1 + step), phase)};
      const State low {at(mixture, temperature, pressure * (1 - step), phase)};
      const double width {2.0 * step * temperature};
      const double tolerance {2.0e-6};
      EXPECT_RELATIVE((hot.specific_enthalpy - cold.specific_enthalpy) / width,
        here.heat_capacity, tolerance);
      // (ds/dT)_p = cp/T.
      EXPECT_RELATIVE((hot.specific_entropy - cold.specific_entropy) / width,
        here.heat_capacity / temperature, tolerance);
      EXPECT_RELATIVE(std::log(cold.density / hot.density) / (2.0 * step),
        here.thermal_expansion, tolerance);
      EXPECT_RELATIVE(std::log(high.density / low.density) / (2.0 * step),
        here.compressibility, tolerance);
      // Maxwell: (ds/dp)_T = -(dv/dT)_p = -alpha / (rho T).
      EXPECT_RELATIVE((high.specific_entropy - low.specific_entropy) /
        (2.0 * step * pressure),
        -here.thermal_expansion / (here.density * temperature), tolerance);
      // (dh/dp)_T = v - T (dv/dT)_p.
      EXPECT_NEAR((high.specific_enthalpy - low.specific_enthalpy) /
        (2.0 * step * pressure) * here.density, 1.0 - here.thermal_expansion,
        tolerance * (1.0 + here.thermal_expansion));
      // Sound: a^2 = (dp/d rho)_s, between two solves at the same entropy.
      const Assigned entropy {
        Assigned::specific_entropy(here.specific_entropy)};
      const State denser {solve(
        table(), mixture, entropy, pressure * (1 + step), phase)};
      const State thinner {solve(
        table(), mixture, entropy, pressure * (1 - step), phase)};
      EXPECT_RELATIVE(2.0 * step * pressure /
        (denser.density - thinner.density),
        here.speed_of_sound * here.speed_of_sound, tolerance);
      EXPECT_RELATIVE(std::log(denser.temperature / thinner.temperature) /
        (2.0 * step), here.isentropic_temperature_exponent(), tolerance);
      EXPECT_GT(here.heat_capacity, here.frozen_heat_capacity);
      EXPECT_GE(here.compressibility, 1.0 - 1.0e-12);
    }
  }
  EXPECT_GE(with_graphite, 1);
}

TEST(Thermochemistry, RandomMixturesConvergeAndConserveTheirAtoms)
{
  // Four decades in the ratios of the elements, 10^3 to 10^8 Pa.
  std::mt19937 random {15};
  std::uniform_real_distribution<double> unit {0.0, 1.0};
  int solved {0};
  for (int k {0}; k < 1500; ++k)
  {
    const Mixture mixture {kilogram(std::pow(10.0, -4.0 * unit(random)),
      std::pow(10.0, -4.0 * unit(random)), std::pow(10.0, -4.0 * unit(random)),
      std::pow(10.0, -4.0 * unit(random)))};
    const double temperature {300.0 * std::pow(19.9, unit(random))};
    const double pressure {std::pow(10.0, 3.0 + 5.0 * unit(random))};
    const State state {
      at(mixture, temperature, pressure, CarbonPhase::GraphiteAllowed)};
    ASSERT_TRUE(state.is_converged()) << k;
    const ElementAmounts<double> found {
      element_amounts_of(table(), state.composition)};
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      EXPECT_RELATIVE(found.amounts[i], mixture.amounts[i], 1.0e-11);
    }
    for (const Assigned& assigned : {
      Assigned::specific_enthalpy(state.specific_enthalpy),
      Assigned::specific_entropy(state.specific_entropy)})
    {
      const State again {solve(table(), mixture, assigned, pressure,
        CarbonPhase::GraphiteAllowed)};
      ASSERT_TRUE(again.is_converged()) << k;
      EXPECT_RELATIVE(again.temperature, temperature, 1.0e-11);
      ++solved;
    }
  }
  EXPECT_EQ(solved, 3000);
}

TEST(Thermochemistry, HeavyTracesInALightGasDoNotStallTheSolver)
{
  // These went round in circles just above the tolerance until the shift that
  // restores the sum of the mole fractions took one step more (note 4.7).
  struct Case
  {
    Mixture mixture;
    double entropy, pressure, temperature;
  };
  for (const Case& stalled : std::vector<Case> {
    {{{1.6011460793504579, 803.19510404120081, 1.7467720321941216,
      10.227201065602248}}, 85183.9784205045, 249296.13625747786,
      3079.972234253939},
    {{{24.826676545045757, 547.03987584860533, 7.9157327761718701,
      1.6980365523993068}}, 67923.152636911676, 9171.0863508024613,
      2639.0970719638226},
    {{{0.00012124233978239184, 992.10129238972331, 2.1827523179915453e-05,
      0.0014006094267411473}}, 203050.02150392634, 1624.611191772552,
      4384.146686592249}})
  {
    const State state {solve(table(), stalled.mixture,
      Assigned::specific_entropy(stalled.entropy), stalled.pressure)};
    ASSERT_TRUE(state.is_converged());
    EXPECT_RELATIVE(state.temperature, stalled.temperature, 1.0e-11);
    EXPECT_LT(state.iteration_count, 30);
  }
}

TEST(Thermochemistry, StatesThatCannotBeHaveAStatusAndNoNumbers)
{
  const Mixture good {mixtures[0]};
  const auto expect = [](const State& state, const SolutionStatus status)
  {
    EXPECT_EQ(state.status, status);
    EXPECT_TRUE(std::isnan(state.temperature));
    EXPECT_TRUE(std::isnan(state.density));
    EXPECT_TRUE(std::isnan(state.composition.mole_fractions[0]));
    EXPECT_TRUE(std::isnan(state.speed_of_sound));
  };
  for (const double pressure : {0.0, -1.0, nan_value, infinity})
  {
    expect(at(good, 2000.0, pressure), SolutionStatus::InvalidInput);
  }
  for (const Mixture& mixture : {
    Mixture {{1.0, 4.0, 3.0, 0.0}}, // not a kilogram
    Mixture {{nan_value, 0.0, 0.0, 0.0}},
    Mixture {{0.0, 0.0, 0.0, 0.0}},
    Mixture {{0.0, 1100.0, -6.8, 0.0}}})
  {
    expect(at(mixture, 2000.0, 1.0e6), SolutionStatus::InvalidInput);
  }
  for (const Assigned& assigned : {Assigned::temperature(nan_value),
    Assigned::specific_enthalpy(nan_value),
    Assigned::specific_entropy(infinity)})
  {
    expect(solve(table(), good, assigned, 1.0e6), SolutionStatus::InvalidInput);
  }
  for (const Assigned& assigned : {Assigned::temperature(299.0),
    Assigned::specific_enthalpy(-2.0e7), Assigned::specific_entropy(10.0)})
  {
    expect(solve(table(), good, assigned, 1.0e6),
      SolutionStatus::TemperatureBelowRange);
  }
  for (const Assigned& assigned : {Assigned::temperature(6000.1),
    Assigned::specific_enthalpy(2.0e8), Assigned::specific_entropy(1.0e5)})
  {
    expect(solve(table(), good, assigned, 1.0e6),
      SolutionStatus::TemperatureAboveRange);
  }
  // Oxygen in a table that has only hydrogen.
  expect(solve(table_of({Species::Hydrogen, Species::HydrogenAtom}),
    mixtures[3], Assigned::temperature(1000.0), 1.0e6),
    SolutionStatus::InvalidInput);
  // Carbon that no gas can hold: its dual value has no maximum (note 4.6).
  expect(at(kilogram(3.0, 1.0, 1.0, 0.0), 1000.0, 1.0e6),
    SolutionStatus::NotConverged);
}

TEST(Thermochemistry, AStartOnlyChangesTheSpeed)
{
  const Mixture mixture {mixtures[0]};
  const Assigned enthalpy {Assigned::specific_enthalpy(-1.5e6)};
  const State cold {solve(table(), mixture, enthalpy, 1.0e7)};
  ASSERT_TRUE(cold.is_converged());
  const State nothing {State::failed(SolutionStatus::NotConverged, 0)};
  for (const StartingPoint<double>& start : {
    StartingPoint<double>::near(cold, cold.temperature),
    StartingPoint<double>::near(at(mixtures[1], 700.0, 1.0e5), 300.0),
    StartingPoint<double>::near(nothing, nan_value),
    StartingPoint<double>::near(cold, -infinity)})
  {
    const State state {equilibrium(table(), mixture.amounts, enthalpy, 1.0e7,
      CarbonPhase::GasOnly, start)};
    ASSERT_TRUE(state.is_converged());
    EXPECT_RELATIVE(state.temperature, cold.temperature, 1.0e-12);
  }
}

//------------------------------------------------------------------------------
// Frozen gas
//------------------------------------------------------------------------------

TEST(Thermochemistry, AFrozenGasIsTheSumOfItsParts)
{
  // Entropy of a mixture of ideal gases: each at its own partial pressure.
  const State burnt {at(mixtures[0], 3600.0, 2.0e7)};
  const double temperature {1234.0};
  const double pressure {4.0e5};
  double enthalpy {0.0};
  double entropy {0.0};
  double heat_capacity {0.0};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    const double x {burnt.composition.mole_fractions[j]};
    if (x > 0.0)
    {
      const StandardState<double> gas {
        standard(static_cast<Species>(j), temperature)};
      enthalpy += x * gas.enthalpy;
      heat_capacity += x * gas.heat_capacity;
      entropy += x * (gas.entropy - std::log(x * pressure / STANDARD_PRESSURE));
    }
  }
  const double specific {gas_constant / burnt.molar_mass};
  for (const Assigned& assigned : {Assigned::temperature(temperature),
    Assigned::specific_enthalpy(enthalpy * specific * temperature),
    Assigned::specific_entropy(entropy * specific)})
  {
    const State state {
      frozen_state(table(), burnt.composition, assigned, pressure, 5000.0)};
    ASSERT_TRUE(state.is_converged());
    EXPECT_RELATIVE(state.temperature, temperature, 1.0e-12);
    EXPECT_RELATIVE(state.specific_enthalpy, enthalpy * specific * temperature,
      1.0e-11);
    EXPECT_RELATIVE(state.specific_entropy, entropy * specific, 1.0e-12);
    EXPECT_RELATIVE(state.speed_of_sound, std::sqrt(heat_capacity /
      (heat_capacity - 1.0) * specific * temperature), 1.0e-12);
    EXPECT_RELATIVE(state.density, pressure / (specific * temperature), 1e-12);
    EXPECT_RELATIVE(state.heat_capacity, state.frozen_heat_capacity, 1.0e-15);
  }
}

TEST(Thermochemistry, AnEquilibriumFrozenInPlaceIsTheSameState)
{
  // With soot too: it brings its enthalpy, entropy and heat capacity along.
  int with_soot {0};
  for (const Mixture& mixture : mixtures)
  {
    const State state {
      at(mixture, 880.0, 5.0e6, CarbonPhase::GraphiteAllowed)};
    ASSERT_TRUE(state.is_converged());
    with_soot += state.composition.graphite_amount > 1.0;
    for (const Assigned& assigned : {Assigned::temperature(880.0),
      Assigned::specific_enthalpy(state.specific_enthalpy),
      Assigned::specific_entropy(state.specific_entropy)})
    {
      const State frozen {frozen_state(
        table(), state.composition, assigned, 5.0e6, 2000.0)};
      ASSERT_TRUE(frozen.is_converged());
      EXPECT_RELATIVE(frozen.temperature, 880.0, 1.0e-12);
      EXPECT_RELATIVE(frozen.specific_enthalpy, state.specific_enthalpy, 1e-11);
      EXPECT_RELATIVE(frozen.specific_entropy, state.specific_entropy, 1.0e-12);
      EXPECT_RELATIVE(frozen.heat_capacity, state.frozen_heat_capacity, 1e-12);
      EXPECT_RELATIVE(frozen.density, state.density, 1.0e-12);
    }
  }
  EXPECT_GE(with_soot, 1);
}

TEST(Thermochemistry, SootAppearsWhereTheActivityOfCarbonPassesOne)
{
  // The amount of graphite is continuous there, so a little too much carbon
  // makes a little soot, and a little less makes none.
  const double temperature {1000.0};
  const double pressure {1.0e7};
  const auto of_oxygen = [](const double oxygen)
  {
    return kilogram(1.0, 4.0, oxygen, 0.0);
  };
  const double edge {bisect([&](const double oxygen)
    {
      return 1.0 -
        at(of_oxygen(oxygen), temperature, pressure).graphite_activity;
    }, 0.01, 3.0)};
  double previous {0.0};
  for (const double excess : {1.0e-6, 1.0e-4, 1.0e-3})
  {
    const State sooty {at(of_oxygen(edge * (1.0 - excess)), temperature,
      pressure, CarbonPhase::GraphiteAllowed)};
    const State clean {at(of_oxygen(edge * (1.0 + excess)), temperature,
      pressure, CarbonPhase::GraphiteAllowed)};
    ASSERT_TRUE(sooty.is_converged() && clean.is_converged());
    EXPECT_EQ(sooty.graphite_activity, 1.0);
    EXPECT_GT(sooty.composition.graphite_amount, 50.0 * previous);
    EXPECT_LT(sooty.composition.graphite_amount, 40.0 * excess);
    EXPECT_EQ(clean.composition.graphite_amount, 0.0);
    EXPECT_LT(clean.graphite_activity, 1.0);
    previous = 0.1 * sooty.composition.graphite_amount;
  }
}

TEST(Thermochemistry, SteamAtItsVapourPressureIsInEquilibriumWithWater)
{
  // Water boils at 373.12 K under 1 atm and at 453.03 K under 10 bar, where
  // real steam is in equilibrium with it. An ideal gas at that pressure has the
  // activity 1/phi, phi being the fugacity coefficient of the steam: 0.98501
  // and 0.93674 (CoolProp 8.1.0, HEOS::Water, gas phase at those T and p). The
  // rest is the pressure on the liquid, v (p - p0) / (R T) = 0.004 at 10 bar.
  const Mixture steam {kilogram(0.0, 2.0, 1.0, 0.0)};
  EXPECT_NEAR(
    0.98501 * at(steam, 373.12, 101325.0).liquid_water_activity, 1.0, 0.002);
  EXPECT_NEAR(
    0.93674 * at(steam, 453.03, 1.0e6).liquid_water_activity, 1.0, 0.01);
  // Half the pressure, half the activity.
  EXPECT_RELATIVE(at(steam, 373.12, 0.5 * 101325.0).liquid_water_activity,
    0.5 * at(steam, 373.12, 101325.0).liquid_water_activity, 1.0e-9);
}

TEST(Thermochemistry, AFrozenGasMustWeighAKilogram)
{
  const State burnt {at(mixtures[0], 3600.0, 2.0e7)};
  std::vector<Composition<double>> wrong(6, burnt.composition);
  wrong[0].gas_amount *= 1.001;
  wrong[1].mole_fractions[index(Species::Water)] = nan_value;
  wrong[2].graphite_amount = -1.0e-9;
  wrong[3].mole_fractions[index(Species::Water)] *= -1.0;
  wrong[4] = Composition<double> {};
  // Fractions that add to 1.1 of a gas that weighs a kilogram all the same.
  for (double& x : wrong[5].mole_fractions)
  {
    x *= 1.1;
  }
  wrong[5].gas_amount /= 1.1;
  for (const Composition<double>& composition : wrong)
  {
    for (const Assigned& assigned : {Assigned::temperature(1000.0),
      Assigned::specific_enthalpy(-5.0e6), Assigned::specific_entropy(1.0e4)})
    {
      EXPECT_EQ(frozen_state(table(), composition, assigned, 1.0e6, 1.0e3)
        .status, SolutionStatus::InvalidInput);
    }
  }
}

//------------------------------------------------------------------------------
// Propellants
//------------------------------------------------------------------------------

TEST(Thermochemistry, StreamsCarryMassAtomsAndHeat)
{
  // One mol of O2 and one of CH4 is O/F = 31.9988 / 16.04246.
  const double oxygen_mass {2.0 * 15.9994e-3};
  const double methane_mass {(12.0107 + 4.0 * 1.00794) * 1.0e-3};
  const Stream mixture {Stream::mixed(Stream::liquid_oxygen(),
    Stream::liquid_methane(), oxygen_mass / methane_mass)};
  const double mass {oxygen_mass + methane_mass};
  EXPECT_RELATIVE(mixture.element_amounts[CARBON], 1.0 / mass, 1.0e-14);
  EXPECT_RELATIVE(mixture.element_amounts[HYDROGEN], 4.0 / mass, 1.0e-14);
  EXPECT_RELATIVE(mixture.element_amounts[OXYGEN], 2.0 / mass, 1.0e-14);
  EXPECT_EQ(mixture.element_amounts[NITROGEN], 0.0);
  // NASA thermo.inp: O2(L) at 90.17 K -12.979, CH4(L) at 111.643 K -89.233.
  EXPECT_RELATIVE(
    mixture.specific_enthalpy, (-12979.0 - 89233.0) / mass, 1.0e-14);
  // H2(L) at 20.27 K -9.012, and RP-1 at 298.15 K -24.717700 for CH1.95.
  EXPECT_RELATIVE(Stream::liquid_hydrogen().specific_enthalpy,
    -9012.0 / (2.0 * 1.00794e-3), 1.0e-14);
  EXPECT_RELATIVE(Stream::rp_1().specific_enthalpy,
    -24717.7 / ((12.0107 + 1.95 * 1.00794) * 1.0e-3), 1.0e-14);
  // What a pump puts in, a turbine takes out again.
  const Stream pumped {mixture.with_added_enthalpy(2.0e5)};
  EXPECT_RELATIVE(
    pumped.specific_enthalpy, mixture.specific_enthalpy + 2.0e5, 1.0e-14);
  EXPECT_RELATIVE(pumped.with_added_enthalpy(-2.0e5).specific_enthalpy,
    mixture.specific_enthalpy, 1.0e-14);
  for (const double ratio : {0.0, -1.0, nan_value, infinity})
  {
    EXPECT_THROW(Stream::mixed(Stream::liquid_oxygen(),
      Stream::liquid_methane(), ratio), std::invalid_argument);
  }
  EXPECT_THROW(
    Stream::from_formula({0.0, 0.0, 0.0, 0.0}, 0.0), std::invalid_argument);
  EXPECT_THROW(
    Stream::from_formula({1.0, -4.0, 0.0, 0.0}, 0.0), std::invalid_argument);
  EXPECT_THROW(
    Stream::from_formula({1.0, 4.0, 0.0, 0.0}, infinity),
    std::invalid_argument);
  EXPECT_FALSE(Stream::gas(table(), Species::Methane, 299.0).has_value());
  EXPECT_FALSE(Stream::gas(table_of({Species::Methane, Species::Oxygen}),
    Species::Water, 500.0).has_value());
}

TEST(Thermochemistry, StagedCombustionEndsWhereDirectCombustionDoes)
{
  // A preburner takes a tenth of the oxygen. Its gas, whatever its composition,
  // brings all of its atoms and its enthalpy to the main chamber.
  const Stream oxygen {Stream::liquid_oxygen()};
  const Stream methane {Stream::liquid_methane()};
  const Stream direct {Stream::mixed(oxygen, methane, 3.6)};
  const Stream rich {Stream::mixed(oxygen, methane, 0.36)};
  const State chamber {equilibrium(table(), direct.element_amounts,
    Assigned::specific_enthalpy(direct.specific_enthalpy), 3.0e7,
    CarbonPhase::GasOnly, StartingPoint<double>::cold())};
  const State burnt[] {
    equilibrium(table(), rich.element_amounts,
      Assigned::specific_enthalpy(rich.specific_enthalpy), 5.0e7,
      CarbonPhase::GraphiteAllowed, StartingPoint<double>::cold()),
    complete_combustion(table(), rich, Species::Methane, 5.0e7),
    diluted_core(table(), oxygen, methane, Species::Methane, 0.36,
      METHANE_CORE_MIXTURE_RATIO, 5.0e7)};
  for (const State& preburner : burnt)
  {
    ASSERT_TRUE(preburner.is_converged());
    // A kilogram of methane made 1.36 kg of gas and meets 3.24 kg of oxygen.
    const Stream staged {
      Stream::mixed(oxygen, Stream::from_state(preburner), 3.24 / 1.36)};
    const State main {equilibrium(table(), staged.element_amounts,
      Assigned::specific_enthalpy(staged.specific_enthalpy), 3.0e7,
      CarbonPhase::GasOnly, StartingPoint<double>::cold())};
    ASSERT_TRUE(main.is_converged());
    EXPECT_RELATIVE(main.temperature, chamber.temperature, 1.0e-11);
    EXPECT_RELATIVE(main.density, chamber.density, 1.0e-11);
  }
}

//------------------------------------------------------------------------------
// The nozzle
//------------------------------------------------------------------------------

TEST(Thermochemistry, AMonatomicGasHasExactAreaRatios)
{
  // gamma = 5/3 makes the area relation rational: eps = ((3 + M^2) / 4)^2 / M.
  // M = 3, 5, 7 need eps = 3, 49/5, 169/7. NASA's fit for H keeps cp = 5/2 R
  // to a few 1e-7 above 1000 K, and that sets the tolerance.
  const Table atom {table_of({Species::HydrogenAtom})};
  const double chamber_temperature {5700.0};
  const double specific {
    gas_constant / atom.molar_mass(index(Species::HydrogenAtom))};
  Stream gas {};
  gas.element_amounts[HYDROGEN] =
    1.0 / atom.molar_mass(index(Species::HydrogenAtom));
  gas.specific_enthalpy = specific * chamber_temperature *
    standard(Species::HydrogenAtom, chamber_temperature).enthalpy;
  for (const double mach : {3.0, 5.0, 7.0})
  {
    const double area {std::pow(0.25 * (3.0 + mach * mach), 2) / mach};
    const double cooling {1.0 + mach * mach / 3.0};
    for (const ExpansionChemistry chemistry : {ExpansionChemistry::Shifting,
      ExpansionChemistry::FrozenFromChamber,
      ExpansionChemistry::FrozenFromThroat})
    {
      const RocketPerformance<double> flow {rocket_performance(atom, gas, 1.0e6,
        Exit::area_ratio(area), chemistry, CarbonPhase::GasOnly)};
      ASSERT_EQ(flow.status, SolutionStatus::Converged);
      EXPECT_RELATIVE(flow.exit.mach, mach, 2.0e-7);
      EXPECT_RELATIVE(
        flow.exit.state.temperature, chamber_temperature / cooling, 2.0e-7);
      EXPECT_RELATIVE(
        flow.exit.state.pressure, 1.0e6 * std::pow(cooling, -2.5), 2.0e-7);
      EXPECT_RELATIVE(
        flow.throat.state.temperature, 0.75 * chamber_temperature, 2.0e-7);
      // c* = sqrt(R T_c / gamma) (4/3)^2.
      EXPECT_RELATIVE(flow.characteristic_velocity,
        std::sqrt(0.6 * specific * chamber_temperature) * 16.0 / 9.0, 2.0e-7);
      // C_F = eps p_e / p_c (1 + gamma M^2).
      EXPECT_RELATIVE(flow.vacuum_thrust_coefficient(), area *
        std::pow(cooling, -2.5) * (1.0 + 5.0 / 3.0 * mach * mach), 2.0e-7);
    }
  }
}

/// What changes along an isentrope; the enthalpy counts from the chamber.
struct Isentrope
{
  double logarithm_of_temperature;
  double enthalpy; ///< J/kg

  Isentrope add_scaled(const double factor, const Isentrope& other) const
  {
    return Isentrope {
      logarithm_of_temperature + factor * other.logarithm_of_temperature,
      enthalpy + factor * other.enthalpy};
  }
};

TEST(Thermochemistry, ShiftingFlowIsAnIntegralAlongTheIsentrope)
{
  // d ln T / d ln p = p alpha / (rho T cp) and dh = dp / rho, by the classical
  // Runge-Kutta method from the chamber. It calls the solver at given T and p
  // only and knows nothing of the entropy or of the throat search.
  struct Case
  {
    Stream fuel;
    double mixture_ratio, pressure, area_ratio;
  };
  for (const Case& engine : std::vector<Case> {
    {Stream::liquid_methane(), 3.6, 3.0e7, 40.0},
    {Stream::liquid_hydrogen(), 6.0, 2.0e7, 69.0},
    {Stream::rp_1(), 2.4, 1.0e7, 12.0}})
  {
    const Stream mixture {Stream::mixed(
      Stream::liquid_oxygen(), engine.fuel, engine.mixture_ratio)};
    const RocketPerformance<double> flow {rocket_performance(table(), mixture,
      engine.pressure, Exit::area_ratio(engine.area_ratio),
      ExpansionChemistry::Shifting, CarbonPhase::GasOnly)};
    ASSERT_EQ(flow.status, SolutionStatus::Converged);
    Mixture atoms_of {};
    std::copy_n(mixture.element_amounts, ELEMENT_COUNT, atoms_of.amounts);
    const auto slope = [&](const double logarithm, const Isentrope& y)
    {
      const double pressure {std::exp(logarithm)};
      const State state {
        at(atoms_of, std::exp(y.logarithm_of_temperature), pressure)};
      return Isentrope {pressure * state.thermal_expansion /
        (state.density * state.temperature * state.heat_capacity),
        pressure / state.density};
    };
    Isentrope y {std::log(flow.chamber.temperature), 0.0};
    double logarithm {std::log(engine.pressure)};
    // The throat, then the exit.
    for (const NozzleStation<double>& station : {flow.throat, flow.exit})
    {
      const int steps {150};
      const double step {
        (std::log(station.state.pressure) - logarithm) / steps};
      for (int k {0}; k < steps; ++k)
      {
        y = Numerical::ODE::runge_kutta_4_step_state(slope, logarithm, y, step);
        logarithm += step;
      }
      EXPECT_RELATIVE(std::exp(y.logarithm_of_temperature),
        station.state.temperature, 1.0e-8);
      EXPECT_RELATIVE(
        std::sqrt(-2.0 * y.enthalpy), station.velocity, 1.0e-8);
    }
    // The throat is where the flux is largest: dA/A = (M^2 - 1) du/u.
    EXPECT_NEAR(flow.throat.mach, 1.0, 1.0e-8);
    const auto flux = [&](const double pressure)
    {
      const State state {solve(table(), atoms_of, Assigned::specific_entropy(
        flow.chamber.specific_entropy), pressure)};
      return state.density * std::sqrt(2.0 *
        (flow.chamber.specific_enthalpy - state.specific_enthalpy));
    };
    const double throat {flow.throat.state.pressure};
    const double top {flux(throat)};
    const double left {flux(0.99 * throat)};
    const double right {flux(1.01 * throat)};
    EXPECT_GT(top, left);
    EXPECT_GT(top, right);
    EXPECT_NEAR((right - left) / (2.0 * top - left - right), 0.0, 0.05);
    EXPECT_RELATIVE(engine.pressure / top, flow.characteristic_velocity, 1e-11);
    EXPECT_RELATIVE(top / (flow.exit.state.density * flow.exit.velocity),
      engine.area_ratio, 1.0e-10);
  }
}

TEST(Thermochemistry, FreezingKeepsTheCompositionOfItsStation)
{
  const Stream mixture {Stream::mixed(
    Stream::liquid_oxygen(), Stream::liquid_methane(), 3.4)};
  const auto expand = [&](const ExpansionChemistry chemistry, const Exit& exit)
  {
    return rocket_performance(
      table(), mixture, 1.0e7, exit, chemistry, CarbonPhase::GasOnly);
  };
  const Exit wide {Exit::area_ratio(40.0)};
  const RocketPerformance<double> shifting {
    expand(ExpansionChemistry::Shifting, wide)};
  const RocketPerformance<double> throat {
    expand(ExpansionChemistry::FrozenFromThroat, wide)};
  const RocketPerformance<double> chamber {
    expand(ExpansionChemistry::FrozenFromChamber, wide)};
  EXPECT_EQ(shifting.characteristic_velocity, throat.characteristic_velocity);
  EXPECT_LT(
    chamber.characteristic_velocity, throat.characteristic_velocity);
  EXPECT_LT(throat.vacuum_exhaust_velocity, shifting.vacuum_exhaust_velocity);
  EXPECT_LT(chamber.vacuum_exhaust_velocity, throat.vacuum_exhaust_velocity);
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    EXPECT_EQ(chamber.exit.state.composition.mole_fractions[j],
      chamber.chamber.composition.mole_fractions[j]);
    EXPECT_EQ(throat.exit.state.composition.mole_fractions[j],
      throat.throat.state.composition.mole_fractions[j]);
  }
  for (const RocketPerformance<double>& flow : {shifting, throat, chamber})
  {
    // Energy and entropy, and the thrust at sea level from its definition.
    EXPECT_NEAR(flow.exit.state.specific_enthalpy +
      0.5 * flow.exit.velocity * flow.exit.velocity,
      flow.chamber.specific_enthalpy, 1.0e-3);
    EXPECT_RELATIVE(flow.exit.state.specific_entropy,
      flow.chamber.specific_entropy, 1.0e-12);
    const double ambient {101325.0};
    const double flux {flow.exit.state.density * flow.exit.velocity};
    const double effective {flow.exit.velocity +
      (flow.exit.state.pressure - ambient) / flux};
    EXPECT_RELATIVE(
      flow.effective_exhaust_velocity(ambient), effective, 1.0e-12);
    EXPECT_RELATIVE(
      flow.specific_impulse(ambient), effective / 9.80665, 1.0e-12);
    EXPECT_RELATIVE(flow.thrust_coefficient(ambient),
      effective / flow.characteristic_velocity, 1.0e-12);
  }
  // The pressure an area ratio gives leads back to it.
  const RocketPerformance<double> again {expand(ExpansionChemistry::Shifting,
    Exit::pressure(shifting.exit.state.pressure))};
  EXPECT_RELATIVE(again.exit.area_ratio, 40.0, 1.0e-10);
  // Area ratio one is the throat itself.
  const RocketPerformance<double> cut {
    expand(ExpansionChemistry::Shifting, Exit::area_ratio(1.0))};
  EXPECT_EQ(cut.exit.state.pressure, cut.throat.state.pressure);
  const auto status = [&](const Exit& exit)
  {
    const RocketPerformance<double> flow {
      expand(ExpansionChemistry::Shifting, exit)};
    EXPECT_TRUE(std::isnan(flow.characteristic_velocity));
    EXPECT_TRUE(std::isnan(flow.vacuum_specific_impulse()));
    return flow.status;
  };
  EXPECT_EQ(status(Exit::area_ratio(0.99)), SolutionStatus::InvalidInput);
  EXPECT_EQ(status(Exit::area_ratio(nan_value)), SolutionStatus::InvalidInput);
  EXPECT_EQ(status(Exit::pressure(0.0)), SolutionStatus::InvalidInput);
  EXPECT_EQ(status(Exit::pressure(9.0e6)), SolutionStatus::NotChoked);
  EXPECT_EQ(
    status(Exit::pressure(1.0e-3)), SolutionStatus::TemperatureBelowRange);
}

TEST(Thermochemistry, ANozzleReachesTheAreaAskedForOrSaysItIsTooCold)
{
  // The data end at 300 K, and past the area ratio that reaches it a search
  // closes on the end of the data. A state it saw last is not the answer.
  int reached {0};
  int too_cold {0};
  for (const double ratio : {0.3, 1.0, 60.0})
  {
    const Stream mixture {Stream::mixed(
      Stream::liquid_oxygen(), Stream::liquid_methane(), ratio)};
    for (int k {0}; k < 40; ++k)
    {
      const double area {3.0 * std::pow(1.17, k)};
      const RocketPerformance<double> flow {rocket_performance(table(), mixture,
        1.0e7, Exit::area_ratio(area), k % 2 == 0 ?
          ExpansionChemistry::Shifting : ExpansionChemistry::FrozenFromChamber,
        CarbonPhase::GasOnly)};
      if (flow.status == SolutionStatus::Converged)
      {
        ++reached;
        EXPECT_RELATIVE(flow.exit.area_ratio, area, 1.0e-10);
      }
      else
      {
        ++too_cold;
        EXPECT_EQ(flow.status, SolutionStatus::TemperatureBelowRange);
      }
    }
  }
  EXPECT_GT(reached, 20);
  EXPECT_GT(too_cold, 20);
}

TEST(Thermochemistry, AgreesWithNasaCea)
{
  // NASA's `cea` 3.3.4 (PyPI), RocketSolver, infinite-area combustor, liquids
  // at their boiling points: O/F, bar, area ratio; T_c in K, c* and vacuum
  // impulse in m/s, exit pressure in bar. Its gas constant, 8.314510, is 5.7e-6
  // larger; its search for the area ends at 4e-5.
  struct Row
  {
    Stream fuel;
    double ratio, bar, area_ratio, temperature, velocity, impulse, pressure;
  };
  for (const Row& row : std::vector<Row> {
    {Stream::liquid_methane(), 3.6, 300.0, 40.0, 3762.40688, 1850.950572,
      3638.718367, 0.7827782638},
    {Stream::liquid_methane(), 3.4, 100.0, 40.0, 3598.28548, 1846.892412,
      3620.758445, 0.252005946},
    {Stream::liquid_hydrogen(), 6.0, 206.4, 69.0, 3598.547154, 2322.772058,
      4539.047881, 0.21393825}})
  {
    const RocketPerformance<double> flow {rocket_performance(table(),
      Stream::mixed(Stream::liquid_oxygen(), row.fuel, row.ratio),
      1.0e5 * row.bar, Exit::area_ratio(row.area_ratio),
      ExpansionChemistry::Shifting, CarbonPhase::GasOnly)};
    EXPECT_RELATIVE(flow.chamber.temperature, row.temperature, 1.0e-5);
    EXPECT_RELATIVE(flow.characteristic_velocity, row.velocity, 1.0e-5);
    EXPECT_RELATIVE(flow.vacuum_exhaust_velocity, row.impulse, 1.0e-5);
    EXPECT_RELATIVE(flow.exit.state.pressure, 1.0e5 * row.pressure, 5.0e-5);
  }
}

//------------------------------------------------------------------------------
// One gamma for the flight engine
//------------------------------------------------------------------------------

TEST(Thermochemistry, TheMatchedGammaIsExactWhereArithmeticIs)
{
  // gamma = 3/2 at M = 4: T_c/T = 5, eps = (4)^{5/2} / 4 = 8, p_c/p = 125 and
  // C_F = eps (p/p_c) (1 + gamma M^2) = 8/5. For gamma = 7/5 at M = 2:
  // T_c/T = 9/5 and eps = (3/2)^3 / 2 = 27/16.
  EXPECT_RELATIVE(constant_gamma_pressure_ratio(1.5, 8.0), 1.0 / 125.0, 1e-12);
  EXPECT_RELATIVE(
    constant_gamma_vacuum_thrust_coefficient(1.5, 8.0), 1.6, 1.0e-12);
  EXPECT_RELATIVE(heat_capacity_ratio_for_thrust(1.6, 8.0), 1.5, 1.0e-10);
  EXPECT_RELATIVE(
    heat_capacity_ratio_for_exit_pressure(1.0 / 125.0, 8.0), 1.5, 1.0e-10);
  EXPECT_RELATIVE(heat_capacity_ratio_for_exit_pressure(
    std::pow(1.8, -3.5), 27.0 / 16.0), 1.4, 1.0e-10);
  // Below an area ratio of 2 two values of gamma can give the same thrust, so
  // even the thrust of a known gamma has no answer.
  EXPECT_RELATIVE(heat_capacity_ratio_for_thrust(
    constant_gamma_vacuum_thrust_coefficient(1.2, 2.0), 2.0), 1.2, 1.0e-10);
  EXPECT_TRUE(std::isnan(heat_capacity_ratio_for_thrust(
    constant_gamma_vacuum_thrust_coefficient(1.2, 1.99), 1.99)));
  const auto thrust = [](const double gamma)
  {
    return constant_gamma_vacuum_thrust_coefficient(gamma, 1.8);
  };
  EXPECT_LT(thrust(1.4), thrust(1.1));
  EXPECT_LT(thrust(1.4), thrust(5.0 / 3.0));
  EXPECT_TRUE(std::isnan(heat_capacity_ratio_for_thrust(1.0, 8.0)));
  EXPECT_TRUE(std::isnan(heat_capacity_ratio_for_thrust(3.0, 8.0)));
  EXPECT_TRUE(std::isnan(heat_capacity_ratio_for_thrust(nan_value, 8.0)));
  EXPECT_TRUE(std::isnan(heat_capacity_ratio_for_exit_pressure(0.5, 8.0)));
}

//------------------------------------------------------------------------------
// Preburners
//------------------------------------------------------------------------------

TEST(Thermochemistry, BurningAllTheOxygenIsArithmetic)
{
  // A mol of CH4 with z mol of O2 below z = 2 leaves 1 - z/2 mol of methane,
  // z/2 of CO2 and z of steam; above it, z - 2 of oxygen.
  const Stream oxygen {Stream::liquid_oxygen()};
  const Stream methane {Stream::liquid_methane()};
  const double mass_ratio {31.9988 / 16.04246};
  for (const double z : {0.1, 0.18, 30.0})
  {
    const Stream mixture {Stream::mixed(oxygen, methane, z * mass_ratio)};
    const State state {
      complete_combustion(table(), mixture, Species::Methane, 2.0e7)};
    ASSERT_TRUE(state.is_converged());
    const double burnt {std::min(1.0, 0.5 * z)};
    const double total {1.0 + z};
    EXPECT_NEAR(fraction(state, Species::Methane), (1.0 - burnt) / total,
      1.0e-13);
    EXPECT_RELATIVE(
      fraction(state, Species::CarbonDioxide), burnt / total, 1.0e-12);
    EXPECT_RELATIVE(fraction(state, Species::Water), 2.0 * burnt / total,
      1.0e-12);
    EXPECT_NEAR(fraction(state, Species::Oxygen), (z - 2.0 * burnt) / total,
      1.0e-12);
    EXPECT_RELATIVE(
      state.specific_enthalpy, mixture.specific_enthalpy, 1.0e-11);
    // Equilibrium has the larger entropy at the same atoms, h and p.
    const State free {equilibrium(table(), mixture.element_amounts,
      Assigned::specific_enthalpy(mixture.specific_enthalpy), 2.0e7,
      CarbonPhase::GasOnly, StartingPoint<double>::cold())};
    EXPECT_GT(free.specific_entropy, state.specific_entropy);
  }
}

TEST(Thermochemistry, NitrogenPassesThroughAPreburner)
{
  // A mol of CH4, half a mol of O2 and 1.88 mol of N2.
  const Stream nitrogen {Stream::from_formula({0.0, 0.0, 0.0, 2.0}, 0.0)};
  const Stream air {
    Stream::mixed(Stream::liquid_oxygen(), nitrogen, 31.9988 /
      (3.76 * 28.0134))};
  const Stream mixture {Stream::mixed(air, Stream::liquid_methane(),
    0.5 * (31.9988 + 3.76 * 28.0134) / 16.04246)};
  const State state {
    complete_combustion(table(), mixture, Species::Methane, 1.0e7)};
  ASSERT_TRUE(state.is_converged());
  EXPECT_RELATIVE(fraction(state, Species::Nitrogen), 1.88 / 3.38, 1.0e-12);
  EXPECT_RELATIVE(fraction(state, Species::Methane), 0.75 / 3.38, 1.0e-12);
  EXPECT_RELATIVE(fraction(state, Species::Water), 0.5 / 3.38, 1.0e-12);
}

TEST(Thermochemistry, ACoreKeepsItsCompositionWhenMethaneDilutesIt)
{
  const Stream oxygen {Stream::liquid_oxygen()};
  const Stream methane {Stream::liquid_methane()};
  const double core_ratio {METHANE_CORE_MIXTURE_RATIO};
  const double pressure {3.0e7};
  const Stream inner {Stream::mixed(oxygen, methane, core_ratio)};
  const State core {equilibrium(table(), inner.element_amounts,
    Assigned::specific_enthalpy(inner.specific_enthalpy), pressure,
    CarbonPhase::GasOnly, StartingPoint<double>::cold())};
  for (const double ratio : {0.25, 0.4, 1.0})
  {
    const Stream whole {Stream::mixed(oxygen, methane, ratio)};
    const State state {diluted_core(table(), oxygen, methane, Species::Methane,
      ratio, core_ratio, pressure)};
    ASSERT_TRUE(state.is_converged());
    // The ratios of the products to steam are those of the core.
    for (const Species species : {Species::Hydrogen, Species::CarbonMonoxide,
      Species::CarbonDioxide, Species::Hydroxyl})
    {
      EXPECT_RELATIVE(
        fraction(state, species) / fraction(state, Species::Water),
        fraction(core, species) / fraction(core, Species::Water), 1.0e-9);
    }
    const ElementAmounts<double> found {
      element_amounts_of(table(), state.composition)};
    for (const int i : {CARBON, HYDROGEN, OXYGEN})
    {
      EXPECT_RELATIVE(found.amounts[i], whole.element_amounts[i], 1.0e-11);
    }
    EXPECT_RELATIVE(state.specific_enthalpy, whole.specific_enthalpy, 1.0e-11);
    // Hydrogen that did not burn to steam makes it the coldest description.
    EXPECT_LT(state.temperature, complete_combustion(
      table(), whole, Species::Methane, pressure).temperature);
  }
  // No jump where the last of the fuel joins the core, not in cp either: the
  // gas that leaves is frozen on both sides.
  const auto beside = [&](const double ratio)
  {
    return diluted_core(table(), oxygen, methane, Species::Methane, ratio,
      core_ratio, pressure);
  };
  const State below {beside(core_ratio * (1.0 - 1.0e-9))};
  const State above {beside(core_ratio * (1.0 + 1.0e-9))};
  EXPECT_RELATIVE(above.temperature, core.temperature, 1.0e-8);
  EXPECT_RELATIVE(above.temperature, below.temperature, 1.0e-8);
  EXPECT_RELATIVE(above.heat_capacity, below.heat_capacity, 1.0e-8);
  EXPECT_RELATIVE(above.heat_capacity, core.frozen_heat_capacity, 1.0e-8);
}

TEST(Thermochemistry, TheEstimatedCoreLiesAmongFiniteRateRuns)
{
  // Cantera 3.2.0 with GRI-Mech 3.0: a stoichiometric core in equilibrium at
  // 300 bar, diluted by liquid methane at a constant rate within 0.1 and 1 ms.
  // O/F of the whole, K after the faster and after the slower mixing.
  struct Run
  {
    double ratio, fast, slow;
  };
  for (const Run& run : {Run {0.2, 551.0, 531.0}, Run {0.3, 749.0, 725.0},
    Run {0.4, 910.0, 882.0}, Run {0.5, 1051.0, 1019.0}})
  {
    const State state {diluted_core(table(), Stream::liquid_oxygen(),
      Stream::liquid_methane(), Species::Methane, run.ratio,
      METHANE_CORE_MIXTURE_RATIO, 3.0e7)};
    ASSERT_TRUE(state.is_converged());
    EXPECT_LT(state.temperature, run.fast);
    EXPECT_GT(state.temperature, run.slow);
  }
}

TEST(Thermochemistry, PreburnersRefuseAnotherFuel)
{
  const Stream oxygen {Stream::liquid_oxygen()};
  const Stream mixture {Stream::mixed(oxygen, Stream::rp_1(), 0.3)};
  const SolutionStatus invalid {SolutionStatus::InvalidInput};
  EXPECT_EQ(complete_combustion(
    table(), mixture, Species::Methane, 1.0e7).status, invalid);
  EXPECT_EQ(diluted_core(table(), oxygen, Stream::rp_1(), Species::Methane, 0.3,
    1.9, 1.0e7).status, invalid);
  EXPECT_EQ(diluted_core(table(), oxygen, Stream::liquid_methane(),
    Species::Methane, nan_value, 1.9, 1.0e7).status, invalid);
  // A table without the fuel cannot hold what is left of it.
  const Table few {table_of({Species::Water, Species::CarbonDioxide,
    Species::CarbonMonoxide, Species::Hydrogen, Species::Oxygen})};
  EXPECT_EQ(diluted_core(few, oxygen, Stream::liquid_methane(),
    Species::Methane, 0.3, 1.9, 1.0e7).status, invalid);
  EXPECT_EQ(complete_combustion(few, Stream::mixed(oxygen,
    Stream::liquid_methane(), 0.3), Species::Methane, 1.0e7).status, invalid);
}

//------------------------------------------------------------------------------
// The map
//------------------------------------------------------------------------------

TEST(Thermochemistry, AMapIsTheSameOnEveryNumberOfThreads)
{
  const EngineConcept<double> engine {Stream::liquid_oxygen(),
    Stream::liquid_methane(), Exit::area_ratio(35.0),
    ExpansionChemistry::Shifting, CarbonPhase::GasOnly};
  const std::vector<double> ratios {2.8, 3.2, 3.6, 4.0, -1.0};
  const std::vector<double> pressures {5.0e6, 1.5e7, 3.0e7};
  std::vector<PerformancePoint<double>> map(ratios.size() * pressures.size());
  performance_map(table(), engine, ratios, pressures, map);
  std::vector<PerformancePoint<double>> threaded(map.size());
  Utilities::run_batch_on_threads(PerformanceMapWork<double> {&table(), engine,
    ratios.data(), static_cast<int>(ratios.size()), pressures.data(),
    threaded.data()}, static_cast<int>(map.size()), 4);
  for (std::size_t k {0}; k < map.size(); ++k)
  {
    const PerformancePoint<double>& point {map[k]};
    EXPECT_EQ(point.mixture_ratio, ratios[k % ratios.size()]);
    EXPECT_EQ(point.chamber_pressure, pressures[k / ratios.size()]);
    EXPECT_EQ(threaded[k].status, point.status);
    if (point.mixture_ratio < 0.0)
    {
      EXPECT_EQ(point.status, SolutionStatus::InvalidInput);
      EXPECT_TRUE(std::isnan(point.chamber_temperature));
      EXPECT_TRUE(std::isnan(point.characteristic_velocity));
      EXPECT_TRUE(std::isnan(point.effective_heat_capacity_ratio));
      continue;
    }
    ASSERT_EQ(point.status, SolutionStatus::Converged);
    EXPECT_EQ(threaded[k].vacuum_exhaust_velocity,
      point.vacuum_exhaust_velocity);
    // The constant gamma gives the thrust the expansion gave, and through
    // FlightEngine too: C_F c* is the impulse.
    EXPECT_RELATIVE(constant_gamma_vacuum_thrust_coefficient(
      point.effective_heat_capacity_ratio, point.area_ratio) *
      point.characteristic_velocity, point.vacuum_exhaust_velocity, 1.0e-10);
  }
  EXPECT_THROW(performance_map(table(), engine, ratios, pressures,
    std::span<PerformancePoint<double>> {map}.first(map.size() - 1)),
    std::invalid_argument);
}

TEST(Thermochemistry, SinglePrecisionFollowsDoublePrecision)
{
  const ThermodynamicTable<float> narrow {
    ThermodynamicTable<float>::with_all_species()};
  using Narrow = PropellantStream<float>;
  const RocketPerformance<float> found {rocket_performance(narrow,
    Narrow::mixed(Narrow::liquid_oxygen(), Narrow::liquid_methane(), 3.6F),
    3.0e7F, NozzleExit<float>::area_ratio(40.0F), ExpansionChemistry::Shifting,
    CarbonPhase::GasOnly)};
  const RocketPerformance<double> expected {rocket_performance(table(),
    Stream::mixed(Stream::liquid_oxygen(), Stream::liquid_methane(), 3.6),
    3.0e7, Exit::area_ratio(40.0), ExpansionChemistry::Shifting,
    CarbonPhase::GasOnly)};
  ASSERT_EQ(found.status, SolutionStatus::Converged);
  EXPECT_RELATIVE(found.chamber.temperature, expected.chamber.temperature,
    1.0e-4);
  EXPECT_RELATIVE(found.characteristic_velocity,
    expected.characteristic_velocity, 1.0e-4);
  EXPECT_RELATIVE(found.vacuum_exhaust_velocity,
    expected.vacuum_exhaust_velocity, 1.0e-4);
}

} // namespace LiquidRocketEngineThermochemistry
} // namespace GoogleUnitTests
