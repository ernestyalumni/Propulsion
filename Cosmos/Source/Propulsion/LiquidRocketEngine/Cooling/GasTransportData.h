//------------------------------------------------------------------------------
/// \file GasTransportData.h
/// \brief Viscosity and thermal conductivity of the pure gases a flame is made
///   of.
///
/// The coefficients are those of data/trans.inp in NASA's CEA repository
/// (github.com/nasa/cea, commit 7640d8fc, Apache License 2.0), the two
/// intervals below 5000 K. The comment on each record is NASA's own source note
/// for it. The file has nothing for O3, HO2, H2O2, CH3, HCO, HCHO, COOH and
/// HCOOH.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, section 2.
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::gas_transport_data.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_GAS_TRANSPORT_DATA_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_GAS_TRANSPORT_DATA_H

#include "Propulsion/LiquidRocketEngine/Thermochemistry/Species.h"

#include <optional>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cooling
{

/// ln x = A ln T + B / T + C / T^2 + D with T in K, Eq. (2.1).
struct PropertyFit
{
  double boundary; ///< where the two intervals meet, K
  /// A, B, C, D below the boundary. H, O, OH and N have one interval, from
  /// 1000 K, and repeat it here.
  double low[4];
  double high[4]; ///< A, B, C, D from the boundary to 5000 K
};

/// Both properties of one gas.
struct TransportFit
{
  PropertyFit viscosity; ///< of the viscosity in micropoise, 1e-7 Pa s
  /// Of the conductivity in microwatt/(cm K), 1e-4 W/(m K).
  PropertyFit conductivity;
};

/// In the order of Species; empty where NASA lists no data.
inline constexpr std::optional<TransportFit>
TRANSPORT_FITS[Thermochemistry::SPECIES_COUNT] {
  // H2. ASSAEL ET AL (1986) SVEHLA (1994)
  TransportFit {
    { // viscosity
      1000.0,
      {0.74553182, 43.555109, -3257.934, 0.13556243},
      {0.96730605, 679.31897, -210251.79, -1.8251697}},
    { // conductivity
      1000.0,
      {1.0059461, 279.51262, -29792.018, 1.1996252},
      {1.058245, 248.75372, 11736.907, 0.82758695}}},
  // H. VANDERSLICE ET AL (1962)
  TransportFit {
    { // viscosity
      1000.0,
      {0.74226149, -401.32865, 185541.65, 0.046741844},
      {0.74226149, -401.32865, 185541.65, 0.046741844}},
    { // conductivity
      1000.0,
      {0.74166119, -404.87203, 187756.42, 3.4843121},
      {0.74166119, -404.87203, 187756.42, 3.4843121}}},
  // O2. BOUSHEHRI ET AL (1987) SVEHLA (1994)
  TransportFit {
    { // viscosity
      1000.0,
      {0.6091618, -52.244847, -599.74009, 2.0410801},
      {0.72216486, 175.50839, -57974.816, 1.0901044}},
    { // conductivity
      1000.0,
      {0.77229167, 6.846321, -5893.3377, 1.2210365},
      {0.90917351, 291.24182, -79650.171, 0.064851631}}},
  // O. LEVIN ET AL (1990)
  TransportFit {
    { // viscosity
      1000.0,
      {0.77269241, 83.842977, -58502.098, 0.85100827},
      {0.77269241, 83.842977, -58502.098, 0.85100827}},
    { // conductivity
      1000.0,
      {0.77271664, 83.9891, -58580.966, 1.51799},
      {0.77271664, 83.9891, -58580.966, 1.51799}}},
  // O3: no data.
  std::nullopt,
  // OH. SVEHLA (1994)
  TransportFit {
    { // viscosity
      1000.0,
      {0.59711536, -461.00678, 37606.286, 2.4041761},
      {0.59711536, -461.00678, 37606.286, 2.4041761}},
    { // conductivity
      1000.0,
      {0.68627561, -740.33274, 27559.033, 2.8308741},
      {0.68627561, -740.33274, 27559.033, 2.8308741}}},
  // H2O. SENGERS & WATSON (1986) SVEHLA (1994)
  TransportFit {
    { // viscosity
      1073.2,
      {0.50019557, -697.12796, 88163.892, 3.0836508},
      {0.58988538, -537.69814, 54263.513, 2.3386375}},
    { // conductivity
      1073.2,
      {1.0966389, -555.13429, 106234.08, -0.2466455},
      {0.39367933, -2252.4226, 612174.58, 5.8011317}}},
  // HO2: no data.
  std::nullopt,
  // H2O2: no data.
  std::nullopt,
  // CO. SVEHLA (1994)
  TransportFit {
    { // viscosity
      1000.0,
      {0.62526577, -31.779652, -1640.7983, 1.7454992},
      {0.87395209, 561.52222, -173948.09, -0.39335958}},
    { // conductivity
      1000.0,
      {0.85439436, 105.73224, -12347.848, 0.47793128},
      {0.88407146, 133.57293, -11429.64, 0.24417019}}},
  // CO2. BOUSHEHRI ET AL (1987) SVEHLA (1994)
  TransportFit {
    { // viscosity
      1000.0,
      {0.51137258, -229.51321, 13710.678, 2.7075538},
      {0.63978285, -42.637076, -15522.605, 1.6628843}},
    { // conductivity
      1000.0,
      {0.48056568, -507.8672, 35088.811, 3.6747794},
      {0.69857277, -118.30477, -50688.859, 1.8650551}}},
  // CH4. BOUSHEHRI ET AL (1987) SVEHLA (1994)
  TransportFit {
    { // viscosity
      1000.0,
      {0.57643622, -93.704079, 869.92395, 1.7333347},
      {0.66400044, 10.860843, -7630.7841, 1.0323984}},
    { // conductivity
      1000.0,
      {1.0238177, -310.92375, 32944.309, 0.67787437},
      {0.77485028, -400.89627, -46551.082, 2.5671481}}},
  // CH3: no data.
  std::nullopt,
  // C2H2. SVEHLA (1962,1994)
  TransportFit {
    { // viscosity
      1000.0,
      {0.56299896, -153.04865, 4601.9734, 1.8854528},
      {0.64038318, -7.2360229, -29612.277, 1.2393032}},
    { // conductivity
      1000.0,
      {0.84030505, -100.5161, -26171.483, 1.1926036},
      {0.62672572, -581.47342, 107517.24, 3.015226}}},
  // C2H4. BOUSHEHRI ET AL (1987) SVEHLA (1994)
  TransportFit {
    { // viscosity
      1000.0,
      {0.59136053, -140.88938, 3001.28, 1.7018932},
      {0.66000894, 39.114999, -52676.489, 1.1033601}},
    { // conductivity
      1000.0,
      {0.2473665, -1058.9987, 89911.568, 6.4456092},
      {0.51616035, -924.86351, 157238.87, 4.3873845}}},
  // C2H6. BOUSHEHRI ET AL (1987) SVEHLA (1994)
  TransportFit {
    { // viscosity
      1000.0,
      {0.59089348, -139.94405, 2986.8374, 1.5988866},
      {0.66061323, 41.06222, -52656.212, 0.9919164}},
    { // conductivity
      1000.0,
      {0.7086749, -630.16563, 50951.026, 2.9508724},
      {0.57947247, -649.90228, -3780.6714, 3.9178395}}},
  // HCO: no data.
  std::nullopt,
  // HCHO: no data.
  std::nullopt,
  // COOH: no data.
  std::nullopt,
  // HCOOH: no data.
  std::nullopt,
  // N2. BOUSHEHRI ET AL (1987) SVEHLA (1994)
  TransportFit {
    { // viscosity
      1000.0,
      {0.62526577, -31.779652, -1640.7983, 1.7454992},
      {0.87395209, 561.52222, -173948.09, -0.39335958}},
    { // conductivity
      1000.0,
      {0.85439436, 105.73224, -12347.848, 0.47793128},
      {0.88407146, 133.57293, -11429.64, 0.24417019}}},
  // N. LEVIN ET AL (1990)
  TransportFit {
    { // viscosity
      1000.0,
      {0.83724737, 439.9715, -174507.53, 0.10365689},
      {0.83724737, 439.9715, -174507.53, 0.10365689}},
    { // conductivity
      1000.0,
      {0.83771661, 442.4327, -175784.46, 0.89942915},
      {0.83771661, 442.4327, -175784.46, 0.89942915}}},
  // NO. BOUSHEHRI ET AL (1987) SVEHLA (1994)
  TransportFit {
    { // viscosity
      1000.0,
      {0.60262029, -62.017783, -139.54524, 2.0268332},
      {0.7800905, 304.86891, -94847.722, 0.52873381}},
    { // conductivity
      1000.0,
      {0.95028758, 76.667058, -9989.4764, -0.0062776717},
      {0.86215238, 445.68223, -238564.66, 0.46209876}}},
  // NO2. SVEHLA (1966)
  TransportFit {
    { // viscosity
      1000.0,
      {0.573791, -126.36034, 2156.6823, 2.2287492},
      {0.64239645, 0.60012144, -27020.876, 1.6570566}},
    { // conductivity
      1000.0,
      {0.48574998, -507.0211, 46605.82, 3.6444556},
      {0.97660465, 727.60751, -325279.89, -0.60899123}}},
  // NH3. ZELEZNIK & SVEHLA (1970) SVEHLA (1994)
  TransportFit {
    { // viscosity
      1000.0,
      {0.56652403, -367.18083, 31663.844, 2.2647443},
      {0.59761003, -280.27339, 3753.2457, 1.9910129}},
    { // conductivity
      1000.0,
      {1.7498387, 291.95254, -33033.738, -5.0944985},
      {0.64477673, -912.94723, 16890.182, 3.6939751}}},
  // HCN. ZELEZNIK & SVEHLA (1970) SVEHLA (1994)
  TransportFit {
    { // viscosity
      1000.0,
      {0.94863717, -148.9149, 15258.721, -0.72592817},
      {0.57370725, -852.39973, 179536.41, 2.4032031}},
    { // conductivity
      1000.0,
      {1.1749061, -191.00307, 15714.065, -1.3488014},
      {0.50543688, -1389.1056, 280031.44, 4.209513}}}};

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_GAS_TRANSPORT_DATA_H
