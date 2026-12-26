//------------------------------------------------------------------------------
/// \file Species.h
/// \brief The species a C-H-O-N combustion gas is made of, and their
///   thermodynamics from 300 to 6000 K.
///
/// Derivation: documents/derivations/ChemicalEquilibrium.md, section 2. The
/// coefficients are those of data/thermo.inp in NASA's CEA repository
/// (github.com/nasa/cea, commit 7640d8fc, Apache License 2.0), the current copy
/// of the data published as NASA/TP-2002-211556. They were taken from that file
/// for this header, not from the Rust module, so the golden table `species`
/// compares two transcriptions. NASA's source note for each fit is in the Rust
/// file.
/// Rust twin: cosmos_propulsion::liquid_engine::thermochemistry::species.
///
/// The set keeps every gas that passes a mole fraction of 1e-4 in an adiabatic
/// chamber fed with liquid oxygen and methane, hydrogen or RP-1, with up to 2 %
/// of nitrogen. Section 2.4 says where that is too few.
///
/// The host builds a ThermodynamicTable. A kernel takes a pointer to it: 5.2 kB
/// in double precision is too much for a copy per thread.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_SPECIES_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_SPECIES_H

#include "Propulsion/LiquidRocketEngine/Thermochemistry/NasaPolynomial.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/SolutionStatus.h"
#include "Utilities/HostDevice.h"

#include <concepts>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Thermochemistry
{

/// J/(mol K), exact since 2019: the product of the defined Avogadro and
/// Boltzmann constants. NASA fitted with 8.314510, which is 5.7e-6 larger.
inline constexpr double UNIVERSAL_GAS_CONSTANT {8.31446261815324};

/// The gas constant NASA's coefficients were reduced with, J/(mol K)
/// (TP-2002-211556 p. 7).
inline constexpr double NASA_GAS_CONSTANT {8.314510};

/// Standard pressure of the data, Pa (TP-2002-211556 p. 2).
inline constexpr double STANDARD_PRESSURE {1.0e5};

/// Upper end of every fit, K.
inline constexpr double MAXIMUM_TEMPERATURE {6000.0};

/// Where the two intervals of every gas meet, K.
inline constexpr double INTERVAL_BOUNDARY {1000.0};

/// Length of every array over the elements; the next four are places in it.
inline constexpr int ELEMENT_COUNT {4};
inline constexpr int CARBON {0};
inline constexpr int HYDROGEN {1};
inline constexpr int OXYGEN {2};
inline constexpr int NITROGEN {3};

/// C, H, O, N in kg/mol, those of the NASA data (Coplen 1996).
inline constexpr double ATOMIC_MASSES[ELEMENT_COUNT] {
  12.0107e-3, 1.00794e-3, 15.9994e-3, 14.0067e-3};

/// Length of every array over the gases.
inline constexpr int SPECIES_COUNT {26};

/// The gases, in the order of SPECIES_RECORDS. Every one holds hydrogen, oxygen
/// or nitrogen: a gas of carbon alone has no mass left once graphite fixes the
/// potential of carbon (section 4.6).
enum class Species : int
{
  Hydrogen,
  HydrogenAtom,
  Oxygen,
  OxygenAtom,
  Ozone,
  Hydroxyl,
  Water,
  Hydroperoxyl,
  HydrogenPeroxide,
  CarbonMonoxide,
  CarbonDioxide,
  Methane,
  Methyl,
  Acetylene,
  Ethylene,
  Ethane,
  Formyl,
  Formaldehyde,
  Carboxyl,
  FormicAcid,
  Nitrogen,
  NitrogenAtom,
  NitricOxide,
  NitrogenDioxide,
  Ammonia,
  HydrogenCyanide
};

/// The place of a gas in every array over the gases.
COSMOS_HOST_DEVICE constexpr int index(const Species species)
{
  return static_cast<int>(species);
}

/// One gas as thermo.inp gives it.
struct SpeciesRecord
{
  const char* formula; ///< its name in thermo.inp
  double atoms[ELEMENT_COUNT]; ///< C, H, O, N
  double minimum_temperature; ///< K
  double formation_enthalpy; ///< J/mol at 298.15 K, printed; for checks only
  double low[COEFFICIENT_COUNT]; ///< up to 1000 K
  double high[COEFFICIENT_COUNT]; ///< from 1000 to 6000 K
};

inline constexpr SpeciesRecord SPECIES_RECORDS[SPECIES_COUNT] {
  { // Hydrogen
    "H2", {0, 2, 0, 0}, 200.0, 0.0,
    {4.078323210e4, -8.009186040e2, 8.214702010e0, -1.269714457e-2,
     1.753605076e-5, -1.202860270e-8, 3.368093490e-12, 2.682484665e3,
     -3.043788844e1},
    {5.608128010e5, -8.371504740e2, 2.975364532e0, 1.252249124e-3,
     -3.740716190e-7, 5.936625200e-11, -3.606994100e-15, 5.339824410e3,
     -2.202774769e0}},
  { // HydrogenAtom
    "H", {0, 1, 0, 0}, 200.0, 217998.828,
    {0.000000000e0, 0.000000000e0, 2.500000000e0, 0.000000000e0,
     0.000000000e0, 0.000000000e0, 0.000000000e0, 2.547370801e4,
     -4.466828530e-1},
    {6.078774250e1, -1.819354417e-1, 2.500211817e0, -1.226512864e-7,
     3.732876330e-11, -5.687744560e-15, 3.410210197e-19, 2.547486398e4,
     -4.481917770e-1}},
  { // Oxygen
    "O2", {0, 0, 2, 0}, 200.0, 0.0,
    {-3.425563420e4, 4.847000970e2, 1.119010961e0, 4.293889240e-3,
     -6.836300520e-7, -2.023372700e-9, 1.039040018e-12, -3.391454870e3,
     1.849699470e1},
    {-1.037939022e6, 2.344830282e3, 1.819732036e0, 1.267847582e-3,
     -2.188067988e-7, 2.053719572e-11, -8.193467050e-16, -1.689010929e4,
     1.738716506e1}},
  { // OxygenAtom
    "O", {0, 0, 1, 0}, 200.0, 249175.003,
    {-7.953611300e3, 1.607177787e2, 1.966226438e0, 1.013670310e-3,
     -1.110415423e-6, 6.517507500e-10, -1.584779251e-13, 2.840362437e4,
     8.404241820e0},
    {2.619020262e5, -7.298722030e2, 3.317177270e0, -4.281334360e-4,
     1.036104594e-7, -9.438304330e-12, 2.725038297e-16, 3.392428060e4,
     -6.679585350e-1}},
  { // Ozone
    "O3", {0, 0, 3, 0}, 300.0, 141800.0,
    {-1.282314507e4, 5.898216640e2, -2.547496763e0, 2.690121526e-2,
     -3.528258340e-5, 2.312290922e-8, -6.044893270e-12, 1.348368701e4,
     3.852218580e1},
    {-3.869662480e7, 1.023344994e5, -8.961551600e1, 3.706144970e-2,
     -4.137638740e-6, -2.725018591e-10, 5.248188110e-14, -6.517918180e5,
     7.029109520e2}},
  { // Hydroxyl
    "OH", {0, 1, 1, 0}, 200.0, 37278.206,
    {-1.998858990e3, 9.300136160e1, 3.050854229e0, 1.529529288e-3,
     -3.157890998e-6, 3.315446180e-9, -1.138762683e-12, 2.991214235e3,
     4.674110790e0},
    {1.017393379e6, -2.509957276e3, 5.116547860e0, 1.305299930e-4,
     -8.284322260e-8, 2.006475941e-11, -1.556993656e-15, 2.019640206e4,
     -1.101282337e1}},
  { // Water
    "H2O", {0, 2, 1, 0}, 200.0, -241826.0,
    {-3.947960830e4, 5.755731020e2, 9.317826530e-1, 7.222712860e-3,
     -7.342557370e-6, 4.955043490e-9, -1.336933246e-12, -3.303974310e4,
     1.724205775e1},
    {1.034972096e6, -2.412698562e3, 4.646110780e0, 2.291998307e-3,
     -6.836830480e-7, 9.426468930e-11, -4.822380530e-15, -1.384286509e4,
     -7.978148510e0}},
  { // Hydroperoxyl
    "HO2", {0, 1, 2, 0}, 300.0, 12020.0,
    {-7.598882540e4, 1.329383918e3, -4.677388240e0, 2.508308202e-2,
     -3.006551588e-5, 1.895600056e-8, -4.828567390e-12, -5.873350960e3,
     5.193602140e1},
    {-1.810669724e6, 4.963192030e3, -1.039498992e0, 4.560148530e-3,
     -1.061859447e-6, 1.144567878e-10, -4.763064160e-15, -3.200817190e4,
     4.066850920e1}},
  { // HydrogenPeroxide
    "H2O2", {0, 2, 2, 0}, 300.0, -135880.0,
    {-9.279533580e4, 1.564748385e3, -5.976460140e0, 3.270744520e-2,
     -3.932193260e-5, 2.509255235e-8, -6.465045290e-12, -2.494004728e4,
     5.877174180e1},
    {1.489428027e6, -5.170821780e3, 1.128204970e1, -8.042397790e-5,
     -1.818383769e-8, 6.947265590e-12, -4.827831900e-16, 1.418251038e4,
     -4.650855660e1}},
  { // CarbonMonoxide
    "CO", {1, 0, 1, 0}, 200.0, -110535.196,
    {1.489045326e4, -2.922285939e2, 5.724527170e0, -8.176235030e-3,
     1.456903469e-5, -1.087746302e-8, 3.027941827e-12, -1.303131878e4,
     -7.859241350e0},
    {4.619197250e5, -1.944704863e3, 5.916714180e0, -5.664282830e-4,
     1.398814540e-7, -1.787680361e-11, 9.620935570e-16, -2.466261084e3,
     -1.387413108e1}},
  { // CarbonDioxide
    "CO2", {1, 0, 2, 0}, 200.0, -393510.0,
    {4.943650540e4, -6.264116010e2, 5.301725240e0, 2.503813816e-3,
     -2.127308728e-7, -7.689988780e-10, 2.849677801e-13, -4.528198460e4,
     -7.048279440e0},
    {1.176962419e5, -1.788791477e3, 8.291523190e0, -9.223156780e-5,
     4.863676880e-9, -1.891053312e-12, 6.330036590e-16, -3.908350590e4,
     -2.652669281e1}},
  { // Methane
    "CH4", {1, 4, 0, 0}, 200.0, -74600.0,
    {-1.766850998e5, 2.786181020e3, -1.202577850e1, 3.917619290e-2,
     -3.619054430e-5, 2.026853043e-8, -4.976705490e-12, -2.331314360e4,
     8.904322750e1},
    {3.730042760e6, -1.383501485e4, 2.049107091e1, -1.961974759e-3,
     4.727313040e-7, -3.728814690e-11, 1.623737207e-15, 7.532066910e4,
     -1.219124889e2}},
  { // Methyl
    "CH3", {1, 3, 0, 0}, 200.0, 146658.04,
    {-2.876188806e4, 5.093268660e2, 2.002143949e-1, 1.363605829e-2,
     -1.433989346e-5, 1.013556725e-8, -3.027331936e-12, 1.408271825e4,
     2.022772791e1},
    {2.760802663e6, -9.336531170e3, 1.487729606e1, -1.439429774e-3,
     2.444477951e-7, -2.224555778e-11, 8.395065760e-16, 7.481809480e4,
     -7.919682400e1}},
  { // Acetylene
    "C2H2,acetylene", {2, 2, 0, 0}, 300.0, 228200.0,
    {1.598112089e5, -2.216644118e3, 1.265707813e1, -7.979651080e-3,
     8.054992750e-6, -2.433307673e-9, -7.529233180e-14, 3.712619060e4,
     -5.244338900e1},
    {1.713847410e6, -5.929106660e3, 1.236127943e1, 1.314186993e-4,
     -1.362764431e-7, 2.712655786e-11, -1.302066204e-15, 6.266578970e4,
     -5.818960590e1}},
  { // Ethylene
    "C2H4", {2, 4, 0, 0}, 200.0, 52500.0,
    {-1.163605836e5, 2.554851510e3, -1.609746428e1, 6.625779320e-2,
     -7.885081860e-5, 5.125224820e-8, -1.370340031e-11, -6.176191070e3,
     1.093338343e2},
    {3.408763670e6, -1.374847903e4, 2.365898074e1, -2.423804419e-3,
     4.431395660e-7, -4.352683390e-11, 1.775410633e-15, 8.820429380e4,
     -1.371278108e2}},
  { // Ethane
    "C2H6", {2, 6, 0, 0}, 300.0, -83851.544,
    {-1.862044161e5, 3.406191860e3, -1.951705092e1, 7.565835590e-2,
     -8.204173220e-5, 5.061135800e-8, -1.319281992e-11, -2.702932890e4,
     1.298140496e2},
    {5.025782130e6, -2.033022397e4, 3.322552930e1, -3.836703410e-3,
     7.238405860e-7, -7.319182500e-11, 3.065468699e-15, 1.115963950e5,
     -2.039410584e2}},
  { // Formyl
    "HCO", {1, 1, 1, 0}, 300.0, 42397.85,
    {-1.189851887e4, 2.151536111e2, 2.730224028e0, 1.806516108e-3,
     4.984300570e-6, -5.814567920e-9, 1.869689894e-12, 2.905755640e3,
     1.136772540e1},
    {6.949606120e5, -3.656223380e3, 9.604731170e0, -1.117129278e-3,
     2.875328019e-7, -3.626247740e-11, 1.808329595e-15, 2.543704440e4,
     -3.582473720e1}},
  { // Formaldehyde
    "HCHO,formaldehy", {1, 2, 1, 0}, 300.0, -108580.0,
    {-1.173916343e5, 1.873628846e3, -6.890288570e0, 2.641561665e-2,
     -2.186389299e-5, 1.005693006e-8, -2.023476949e-12, -2.307351768e4,
     6.420420550e1},
    {1.700825405e6, -7.620853840e3, 1.472447547e1, -1.649111754e-3,
     3.292144720e-7, -3.495049770e-11, 1.526135000e-15, 3.146812947e4,
     -7.386478500e1}},
  { // Carboxyl
    "COOH", {1, 1, 2, 0}, 300.0, -213000.0,
    {-1.128380671e4, 3.775179430e2, -5.992550410e-1, 2.181894272e-2,
     -2.425918417e-5, 1.451245206e-8, -3.596233380e-12, -2.841042565e4,
     2.934561769e1},
    {9.293188730e5, -4.483030570e3, 1.242199567e1, -7.463139640e-4,
     1.332996131e-7, -1.282710550e-11, 5.137997900e-16, -8.518232680e2,
     -5.068065510e1}},
  { // FormicAcid
    "HCOOH", {1, 2, 2, 0}, 300.0, -378570.0,
    {-2.906279097e4, 7.658378880e2, -3.328414130e0, 2.817542991e-2,
     -2.370050804e-5, 1.166063663e-8, -2.791373170e-12, -5.006443470e4,
     4.387094230e1},
    {4.872336450e5, -7.632238080e3, 2.132788153e1, -4.402546540e-3,
     1.102001695e-6, -1.364343517e-10, 6.648429750e-15, -5.781431910e3,
     -1.111790688e2}},
  { // Nitrogen
    "N2", {0, 0, 0, 2}, 200.0, 0.0,
    {2.210371497e4, -3.818461820e2, 6.082738360e0, -8.530914410e-3,
     1.384646189e-5, -9.625793620e-9, 2.519705809e-12, 7.108460860e2,
     -1.076003744e1},
    {5.877124060e5, -2.239249073e3, 6.066949220e0, -6.139685500e-4,
     1.491806679e-7, -1.923105485e-11, 1.061954386e-15, 1.283210415e4,
     -1.586640027e1}},
  { // NitrogenAtom
    "N", {0, 0, 0, 1}, 200.0, 472680.0,
    {0.000000000e0, 0.000000000e0, 2.500000000e0, 0.000000000e0,
     0.000000000e0, 0.000000000e0, 0.000000000e0, 5.610463780e4, 4.193905036e0},
    {8.876501380e4, -1.071231500e2, 2.362188287e0, 2.916720081e-4,
     -1.729515100e-7, 4.012657880e-11, -2.677227571e-15, 5.697351330e4,
     4.865231506e0}},
  { // NitricOxide
    "NO", {0, 0, 1, 1}, 200.0, 91271.31,
    {-1.143916503e4, 1.536467592e2, 3.431468730e0, -2.668592368e-3,
     8.481399120e-6, -7.685111050e-9, 2.386797655e-12, 9.098214410e3,
     6.728725490e0},
    {2.239018716e5, -1.289651623e3, 5.433936030e0, -3.656034900e-4,
     9.880966450e-8, -1.416076856e-11, 9.380184620e-16, 1.750317656e4,
     -8.501669090e0}},
  { // NitrogenDioxide
    "NO2", {0, 0, 2, 1}, 300.0, 34193.019,
    {-5.642038780e4, 9.633085720e2, -2.434510974e0, 1.927760886e-2,
     -1.874559328e-5, 9.145497730e-9, -1.777647635e-12, -1.547925037e3,
     4.067851210e1},
    {7.213001570e5, -3.832615200e3, 1.113963285e1, -2.238062246e-3,
     6.547723430e-7, -7.611335900e-11, 3.328361050e-15, 2.502497403e4,
     -4.305130040e1}},
  { // Ammonia
    "NH3", {0, 3, 0, 1}, 200.0, -45940.0,
    {-7.681226150e4, 1.270951578e3, -3.893229130e0, 2.145988418e-2,
     -2.183766703e-5, 1.317385706e-8, -3.332322060e-12, -1.264886413e4,
     4.366014588e1},
    {2.452389535e6, -8.040894240e3, 1.271346201e1, -3.980186580e-4,
     3.552502750e-8, 2.530923570e-12, -3.322700530e-16, 4.386191960e4,
     -6.462330602e1}},
  { // HydrogenCyanide
    "HCN", {1, 1, 0, 1}, 300.0, 133082.46,
    {9.098286930e4, -1.238657512e3, 8.721307870e0, -6.528242940e-3,
     8.872700830e-6, -4.808886670e-9, 9.317898500e-13, 2.098915450e4,
     -2.746678076e1},
    {1.236889278e6, -4.446732410e3, 9.738874850e0, -5.855182640e-4,
     1.072791440e-7, -1.013313244e-11, 3.348247980e-16, 4.221513770e4,
     -4.005774072e1}}
};

inline constexpr int GRAPHITE_INTERVAL_COUNT {3};

/// Upper end of each interval of graphite, K. The first begins at 300 K.
inline constexpr double GRAPHITE_BOUNDARIES[GRAPHITE_INTERVAL_COUNT] {
  600.0, 2000.0, 6000.0};

/// C(gr) of thermo.inp.
inline constexpr double
  GRAPHITE_COEFFICIENTS[GRAPHITE_INTERVAL_COUNT][COEFFICIENT_COUNT] {
  // 300.0 to 600.0 K
  {1.132856760e5, -1.980421677e3, 1.365384188e1, -4.636096440e-2,
   1.021333011e-4, -1.082893179e-7, 4.472258860e-11, 8.943859760e3,
   -7.295824740e1},
  // 600.0 to 2000.0 K
  {3.356004410e5, -2.596528368e3, 6.948841910e0, -3.484836090e-3,
   1.844192445e-6, -5.055205960e-10, 5.750639010e-14, 1.398412456e4,
   -4.477183040e1},
  // 2000.0 to 6000.0 K
  {2.023105106e5, -1.138235908e3, 3.700279500e0, -1.833807727e-4,
   6.343683250e-8, -7.068589480e-12, 3.335435980e-16, 5.848134850e3,
   -2.350925275e1}
};

inline constexpr int LIQUID_WATER_INTERVAL_COUNT {2};

/// Upper end of each interval of liquid water, K. The first begins at 273.15 K.
inline constexpr double LIQUID_WATER_BOUNDARIES[LIQUID_WATER_INTERVAL_COUNT] {
  373.15, 600.0};

/// H2O(L) of thermo.inp.
inline constexpr double
  LIQUID_WATER_COEFFICIENTS[LIQUID_WATER_INTERVAL_COUNT][COEFFICIENT_COUNT] {
  // 273.15 to 373.15 K
  {1.326371304e9, -2.448295388e7, 1.879428776e5, -7.678995050e2,
   1.761556813e0, -2.151167128e-3, 1.092570813e-6, 1.101760476e8,
   -9.779700970e5},
  // 373.15 to 600.0 K
  {1.263631001e9, -1.680380249e7, 9.278234790e4, -2.722373950e2,
   4.479243760e-1, -3.919397430e-4, 1.425743266e-7, 8.113176880e7,
   -5.134418080e5}
};

/// The data a solver reads: constants, atoms and polynomials, with the gaps
/// between neighbouring fits closed (section 2.2). Build it with with_species
/// or with_all_species, on the host.
template <std::floating_point Field = double>
struct ThermodynamicTable
{
  Field atomic_masses[ELEMENT_COUNT]; ///< kg/mol
  Field molar_masses[SPECIES_COUNT]; ///< kg/mol
  Field atom_counts[SPECIES_COUNT][ELEMENT_COUNT];
  NasaPolynomial<Field> low_polynomials[SPECIES_COUNT];
  NasaPolynomial<Field> high_polynomials[SPECIES_COUNT];
  NasaPolynomial<Field> graphite_polynomials[GRAPHITE_INTERVAL_COUNT];
  NasaPolynomial<Field> liquid_water_polynomials[LIQUID_WATER_INTERVAL_COUNT];
  Field lowest_temperature; ///< K, where the last of the included gases begins
  Field highest_temperature; ///< K
  bool included[SPECIES_COUNT];

  static ThermodynamicTable with_all_species()
  {
    Species all[SPECIES_COUNT] {};
    for (int j {0}; j < SPECIES_COUNT; ++j)
    {
      all[j] = static_cast<Species>(j);
    }
    return with_species(all);
  }

  /// A table in which only these gases may form. Throws std::invalid_argument
  /// when there are none.
  static ThermodynamicTable with_species(const std::span<const Species> list)
  {
    if (list.empty())
    {
      throw std::invalid_argument("a table needs at least one species");
    }
    ThermodynamicTable table {};
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      table.atomic_masses[i] = static_cast<Field>(ATOMIC_MASSES[i]);
    }
    for (int j {0}; j < SPECIES_COUNT; ++j)
    {
      const SpeciesRecord& record {SPECIES_RECORDS[j]};
      double molar_mass {0.0};
      for (int i {0}; i < ELEMENT_COUNT; ++i)
      {
        molar_mass += record.atoms[i] * ATOMIC_MASSES[i];
        table.atom_counts[j][i] = static_cast<Field>(record.atoms[i]);
      }
      table.molar_masses[j] = static_cast<Field>(molar_mass);
      table.low_polynomials[j] =
        NasaPolynomial<Field>::from_double(record.low);
      table.high_polynomials[j] =
        NasaPolynomial<Field>::from_double(record.high).continued_from(
          table.low_polynomials[j],
          static_cast<Field>(INTERVAL_BOUNDARY));
    }
    for (int k {0}; k < GRAPHITE_INTERVAL_COUNT; ++k)
    {
      table.graphite_polynomials[k] =
        NasaPolynomial<Field>::from_double(GRAPHITE_COEFFICIENTS[k]);
      if (k > 0)
      {
        table.graphite_polynomials[k] =
          table.graphite_polynomials[k].continued_from(
            table.graphite_polynomials[k - 1],
            static_cast<Field>(GRAPHITE_BOUNDARIES[k - 1]));
      }
    }
    for (int k {0}; k < LIQUID_WATER_INTERVAL_COUNT; ++k)
    {
      table.liquid_water_polynomials[k] =
        NasaPolynomial<Field>::from_double(LIQUID_WATER_COEFFICIENTS[k]);
      if (k > 0)
      {
        table.liquid_water_polynomials[k] =
          table.liquid_water_polynomials[k].continued_from(
            table.liquid_water_polynomials[k - 1],
            static_cast<Field>(LIQUID_WATER_BOUNDARIES[k - 1]));
      }
    }
    double lowest {0.0};
    for (const Species species : list)
    {
      const int j {index(species)};
      table.included[j] = true;
      if (SPECIES_RECORDS[j].minimum_temperature > lowest)
      {
        lowest = SPECIES_RECORDS[j].minimum_temperature;
      }
    }
    table.lowest_temperature = static_cast<Field>(lowest);
    table.highest_temperature = static_cast<Field>(MAXIMUM_TEMPERATURE);
    return table;
  }

  COSMOS_HOST_DEVICE Field minimum_temperature() const
  {
    return lowest_temperature;
  }

  COSMOS_HOST_DEVICE Field maximum_temperature() const
  {
    return highest_temperature;
  }

  /// kg/mol.
  COSMOS_HOST_DEVICE Field molar_mass(const int j) const
  {
    return molar_masses[j];
  }

  /// kg/mol.
  COSMOS_HOST_DEVICE Field atomic_mass(const int i) const
  {
    return atomic_masses[i];
  }

  /// Atoms of C, H, O and N in a molecule.
  COSMOS_HOST_DEVICE const Field* atoms(const int j) const
  {
    return atom_counts[j];
  }

  COSMOS_HOST_DEVICE bool is_included(const int j) const
  {
    return included[j];
  }

  /// Gas j. At the boundary itself the lower interval holds.
  COSMOS_HOST_DEVICE StandardState<Field> standard_state(
    const int j,
    const TemperatureBasis<Field>& basis) const
  {
    return basis.temperature > static_cast<Field>(INTERVAL_BOUNDARY) ?
      high_polynomials[j].standard_state(basis) :
      low_polynomials[j].standard_state(basis);
  }

  COSMOS_HOST_DEVICE StandardState<Field> graphite(
    const TemperatureBasis<Field>& basis) const
  {
    int k {0};
    // The array of boundaries is host data to nvcc; its values are not.
    if (basis.temperature > static_cast<Field>(600))
    {
      k = basis.temperature > static_cast<Field>(2000) ? 2 : 1;
    }
    return graphite_polynomials[k].standard_state(basis);
  }

  /// mu/(R T) of liquid water; NaN above 600 K, where its data end.
  COSMOS_HOST_DEVICE Field liquid_water_potential(
    const TemperatureBasis<Field>& basis) const
  {
    if (basis.temperature > static_cast<Field>(600))
    {
      return NOT_A_NUMBER<Field>;
    }
    const int k {basis.temperature > static_cast<Field>(373.15) ? 1 : 0};
    return liquid_water_polynomials[k].standard_state(basis)
      .chemical_potential();
  }
};

// The literals in graphite and liquid_water_potential.
static_assert(GRAPHITE_BOUNDARIES[0] == 600.0);
static_assert(GRAPHITE_BOUNDARIES[1] == 2000.0);
static_assert(LIQUID_WATER_BOUNDARIES[0] == 373.15);
static_assert(LIQUID_WATER_BOUNDARIES[1] == 600.0);

// A kernel reads it.
static_assert(std::is_trivially_copyable_v<ThermodynamicTable<double>>);
static_assert(std::is_trivially_copyable_v<ThermodynamicTable<float>>);

} // namespace Thermochemistry
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_SPECIES_H
