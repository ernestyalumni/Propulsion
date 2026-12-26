//! The species a C-H-O-N combustion gas is made of, and their thermodynamics.
//!
//! The coefficients are those of `data/thermo.inp` in NASA's CEA repository
//! (github.com/nasa/cea, commit 7640d8fc, Apache License 2.0), the current
//! copy of the data published as NASA/TP-2002-211556. The comment on each
//! record is NASA's own source note for it.
//!
//! The set keeps every gas that passes a mole fraction of 1e-4 in an adiabatic
//! chamber fed with liquid oxygen and methane, hydrogen or RP-1 (with 2 %
//! nitrogen), at any mixture ratio from 0.1 to 100 and 0.01 to 1000 bar.
//! `documents/derivations/ChemicalEquilibrium.md` section 2.4 has the scan and
//! says where the set is too small: hotter than those propellants can get.
//! C++ twin: `Thermochemistry/Species.h`.

use cosmos_numerical::field::RealField;

use super::nasa_polynomial::{
  NasaPolynomial, StandardState, TemperatureBasis, COEFFICIENT_COUNT};
use super::ThermochemistryError;

/// CODATA 2018 molar gas constant, J/(mol K): the exact product of the defined
/// Avogadro and Boltzmann constants. NASA fitted with 8.314510, which is
/// 5.7e-6 larger.
pub const UNIVERSAL_GAS_CONSTANT: f64 = 8.31446261815324;

/// The gas constant NASA's coefficients were reduced with, J/(mol K).
pub const NASA_GAS_CONSTANT: f64 = 8.314510;

/// Standard pressure of the gas data, Pa (TP-2002-211556 p. 2).
pub const STANDARD_PRESSURE: f64 = 1.0e5;

/// Upper end of every fit, K.
pub const MAXIMUM_TEMPERATURE: f64 = 6000.0;

/// Where the two intervals of every gas meet, K.
pub const INTERVAL_BOUNDARY: f64 = 1000.0;

/// Length of every array over the elements; the next four are places in it.
pub const ELEMENT_COUNT: usize = 4;
/// Place of carbon.
pub const CARBON: usize = 0;
/// Place of hydrogen.
pub const HYDROGEN: usize = 1;
/// Place of oxygen.
pub const OXYGEN: usize = 2;
/// Place of nitrogen.
pub const NITROGEN: usize = 3;

/// Atomic masses of C, H, O, N in kg/mol, those of the NASA data (Coplen 1996).
pub const ATOMIC_MASSES: [f64; ELEMENT_COUNT] =
  [12.0107e-3, 1.00794e-3, 15.9994e-3, 14.0067e-3];

/// Length of every array over the gases.
pub const SPECIES_COUNT: usize = 26;

/// The gases, in the order of [`SPECIES_RECORDS`]. Every one holds hydrogen,
/// oxygen or nitrogen: a gas of carbon alone has no mass left once graphite
/// fixes the potential of carbon (derivation note, section 4.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Species
{
  /// H2.
  Hydrogen,
  /// H.
  HydrogenAtom,
  /// O2.
  Oxygen,
  /// O.
  OxygenAtom,
  /// O3.
  Ozone,
  /// OH.
  Hydroxyl,
  /// H2O, steam.
  Water,
  /// HO2.
  Hydroperoxyl,
  /// H2O2.
  HydrogenPeroxide,
  /// CO.
  CarbonMonoxide,
  /// CO2.
  CarbonDioxide,
  /// CH4.
  Methane,
  /// CH3.
  Methyl,
  /// C2H2.
  Acetylene,
  /// C2H4.
  Ethylene,
  /// C2H6.
  Ethane,
  /// HCO.
  Formyl,
  /// HCHO.
  Formaldehyde,
  /// COOH.
  Carboxyl,
  /// HCOOH.
  FormicAcid,
  /// N2.
  Nitrogen,
  /// N.
  NitrogenAtom,
  /// NO.
  NitricOxide,
  /// NO2.
  NitrogenDioxide,
  /// NH3.
  Ammonia,
  /// HCN.
  HydrogenCyanide,
}

impl Species
{
  /// Position of the species in every per-species array of this module.
  pub const fn index(self) -> usize
  {
    self as usize
  }
}

/// One gas as NASA lists it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpeciesRecord
{
  /// Without the names some entries of `thermo.inp` add after a comma.
  pub formula: &'static str,
  /// Atoms of C, H, O, N in a molecule.
  pub atoms: [f64; ELEMENT_COUNT],
  /// Lower end of the fit, K.
  pub minimum_temperature: f64,
  /// Heat of formation at 298.15 K, J/mol.
  pub formation_enthalpy: f64,
  /// From `minimum_temperature` to 1000 K.
  pub low: [f64; COEFFICIENT_COUNT],
  /// From 1000 K to 6000 K.
  pub high: [f64; COEFFICIENT_COUNT],
}

/// The gases of the set, from NASA's `thermo.inp`.
pub const SPECIES_RECORDS: [SpeciesRecord; SPECIES_COUNT] = [
  // Ref-Elm. Gurvich,1978 pt1 p103 pt2 p31. (tpis78)
  SpeciesRecord
  {
    formula: "H2",
    atoms: [0.0, 2.0, 0.0, 0.0],
    minimum_temperature: 200.0,
    formation_enthalpy: 0.0,
    low: [
      4.07832321e4, -8.00918604e2, 8.21470201, -1.269714457e-2,
      1.753605076e-5, -1.20286027e-8, 3.36809349e-12, 2.682484665e3,
      -3.043788844e1],
    high: [
      5.60812801e5, -8.37150474e2, 2.975364532, 1.252249124e-3,
      -3.74071619e-7, 5.9366252e-11, -3.6069941e-15, 5.33982441e3,
      -2.202774769],
  },
  // D0(H2):Herzberg,1970. Moore,1972. Gordon,1999. (g 6/97)
  SpeciesRecord
  {
    formula: "H",
    atoms: [0.0, 1.0, 0.0, 0.0],
    minimum_temperature: 200.0,
    formation_enthalpy: 217998.828,
    low: [
      0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0, 2.547370801e4, -4.46682853e-1],
    high: [
      6.07877425e1, -1.819354417e-1, 2.500211817, -1.226512864e-7,
      3.73287633e-11, -5.68774456e-15, 3.410210197e-19, 2.547486398e4,
      -4.48191777e-1],
  },
  // Ref-Elm. Gurvich,1989 pt1 p94 pt2 p9. (tpis89)
  SpeciesRecord
  {
    formula: "O2",
    atoms: [0.0, 0.0, 2.0, 0.0],
    minimum_temperature: 200.0,
    formation_enthalpy: 0.0,
    low: [
      -3.42556342e4, 4.84700097e2, 1.119010961, 4.29388924e-3,
      -6.83630052e-7, -2.0233727e-9, 1.039040018e-12, -3.39145487e3,
      1.84969947e1],
    high: [
      -1.037939022e6, 2.344830282e3, 1.819732036, 1.267847582e-3,
      -2.188067988e-7, 2.053719572e-11, -8.19346705e-16, -1.689010929e4,
      1.738716506e1],
  },
  // D0(O2):Brix,1954. Moore,1976. Gordon,1999. (g 5/97)
  SpeciesRecord
  {
    formula: "O",
    atoms: [0.0, 0.0, 1.0, 0.0],
    minimum_temperature: 200.0,
    formation_enthalpy: 249175.003,
    low: [
      -7.9536113e3, 1.607177787e2, 1.966226438, 1.01367031e-3,
      -1.110415423e-6, 6.5175075e-10, -1.584779251e-13, 2.840362437e4,
      8.40424182],
    high: [
      2.619020262e5, -7.29872203e2, 3.31717727, -4.28133436e-4,
      1.036104594e-7, -9.43830433e-12, 2.725038297e-16, 3.39242806e4,
      -6.67958535e-1],
  },
  // Gurvich,1989 pt1 p101 pt2 p15. (g 8/01)
  SpeciesRecord
  {
    formula: "O3",
    atoms: [0.0, 0.0, 3.0, 0.0],
    minimum_temperature: 300.0,
    formation_enthalpy: 141800.0,
    low: [
      -1.282314507e4, 5.89821664e2, -2.547496763, 2.690121526e-2,
      -3.52825834e-5, 2.312290922e-8, -6.04489327e-12, 1.348368701e4,
      3.85221858e1],
    high: [
      -3.86966248e7, 1.023344994e5, -8.9615516e1, 3.70614497e-2,
      -4.13763874e-6, -2.725018591e-10, 5.24818811e-14, -6.51791818e5,
      7.02910952e2],
  },
  // D0(H-OH): Ruscic,2002. Gurvich,1978 pt1 p110 pt2 p37. (g 4/02)
  SpeciesRecord
  {
    formula: "OH",
    atoms: [0.0, 1.0, 1.0, 0.0],
    minimum_temperature: 200.0,
    formation_enthalpy: 37278.206,
    low: [
      -1.99885899e3, 9.30013616e1, 3.050854229, 1.529529288e-3,
      -3.157890998e-6, 3.31544618e-9, -1.138762683e-12, 2.991214235e3,
      4.67411079],
    high: [
      1.017393379e6, -2.509957276e3, 5.11654786, 1.30529993e-4,
      -8.28432226e-8, 2.006475941e-11, -1.556993656e-15, 2.019640206e4,
      -1.101282337e1],
  },
  // Hf:Cox,1989. Woolley,1987. TRC(10/88) tuv25. (g 8/89)
  SpeciesRecord
  {
    formula: "H2O",
    atoms: [0.0, 2.0, 1.0, 0.0],
    minimum_temperature: 200.0,
    formation_enthalpy: -241826.0,
    low: [
      -3.94796083e4, 5.75573102e2, 9.31782653e-1, 7.22271286e-3,
      -7.34255737e-6, 4.95504349e-9, -1.336933246e-12, -3.30397431e4,
      1.724205775e1],
    high: [
      1.034972096e6, -2.412698562e3, 4.64611078, 2.291998307e-3,
      -6.83683048e-7, 9.42646893e-11, -4.82238053e-15, -1.384286509e4,
      -7.97814851],
  },
  // Hf:Hills,1984 & NASA data. Jacox,1998 p153. (g 4/02)
  SpeciesRecord
  {
    formula: "HO2",
    atoms: [0.0, 1.0, 2.0, 0.0],
    minimum_temperature: 300.0,
    formation_enthalpy: 12020.0,
    low: [
      -7.59888254e4, 1.329383918e3, -4.67738824, 2.508308202e-2,
      -3.006551588e-5, 1.895600056e-8, -4.82856739e-12, -5.87335096e3,
      5.19360214e1],
    high: [
      -1.810669724e6, 4.96319203e3, -1.039498992, 4.56014853e-3,
      -1.061859447e-6, 1.144567878e-10, -4.76306416e-15, -3.20081719e4,
      4.06685092e1],
  },
  // Hf:Gurvich,1989 pt1 p127. Gurvich,1978 pt1 p121. (g 6/99)
  SpeciesRecord
  {
    formula: "H2O2",
    atoms: [0.0, 2.0, 2.0, 0.0],
    minimum_temperature: 300.0,
    formation_enthalpy: -135880.0,
    low: [
      -9.27953358e4, 1.564748385e3, -5.97646014, 3.27074452e-2,
      -3.93219326e-5, 2.509255235e-8, -6.46504529e-12, -2.494004728e4,
      5.87717418e1],
    high: [
      1.489428027e6, -5.17082178e3, 1.12820497e1, -8.04239779e-5,
      -1.818383769e-8, 6.94726559e-12, -4.8278319e-16, 1.418251038e4,
      -4.65085566e1],
  },
  // Gurvich,1979 pt1 p25 pt2 p29. (tpis79)
  SpeciesRecord
  {
    formula: "CO",
    atoms: [1.0, 0.0, 1.0, 0.0],
    minimum_temperature: 200.0,
    formation_enthalpy: -110535.196,
    low: [
      1.489045326e4, -2.922285939e2, 5.72452717, -8.17623503e-3,
      1.456903469e-5, -1.087746302e-8, 3.027941827e-12, -1.303131878e4,
      -7.85924135],
    high: [
      4.61919725e5, -1.944704863e3, 5.91671418, -5.66428283e-4,
      1.39881454e-7, -1.787680361e-11, 9.62093557e-16, -2.466261084e3,
      -1.387413108e1],
  },
  // Gurvich,1991 pt1 p27 pt2 p24. (g 9/99)
  SpeciesRecord
  {
    formula: "CO2",
    atoms: [1.0, 0.0, 2.0, 0.0],
    minimum_temperature: 200.0,
    formation_enthalpy: -393510.0,
    low: [
      4.94365054e4, -6.26411601e2, 5.30172524, 2.503813816e-3,
      -2.127308728e-7, -7.68998878e-10, 2.849677801e-13, -4.52819846e4,
      -7.04827944],
    high: [
      1.176962419e5, -1.788791477e3, 8.29152319, -9.22315678e-5,
      4.86367688e-9, -1.891053312e-12, 6.33003659e-16, -3.90835059e4,
      -2.652669281e1],
  },
  // Gurvich,1991 pt1 p44 pt2 p36. (g 8/99)
  SpeciesRecord
  {
    formula: "CH4",
    atoms: [1.0, 4.0, 0.0, 0.0],
    minimum_temperature: 200.0,
    formation_enthalpy: -74600.0,
    low: [
      -1.766850998e5, 2.78618102e3, -1.20257785e1, 3.91761929e-2,
      -3.61905443e-5, 2.026853043e-8, -4.97670549e-12, -2.33131436e4,
      8.90432275e1],
    high: [
      3.73004276e6, -1.383501485e4, 2.049107091e1, -1.961974759e-3,
      4.72731304e-7, -3.72881469e-11, 1.623737207e-15, 7.53206691e4,
      -1.219124889e2],
  },
  // D0(H3C-H): Ruscic,1999. Jacox,1998. (g 4/02)
  SpeciesRecord
  {
    formula: "CH3",
    atoms: [1.0, 3.0, 0.0, 0.0],
    minimum_temperature: 200.0,
    formation_enthalpy: 146658.04,
    low: [
      -2.876188806e4, 5.09326866e2, 2.002143949e-1, 1.363605829e-2,
      -1.433989346e-5, 1.013556725e-8, -3.027331936e-12, 1.408271825e4,
      2.022772791e1],
    high: [
      2.760802663e6, -9.33653117e3, 1.487729606e1, -1.439429774e-3,
      2.444477951e-7, -2.224555778e-11, 8.39506576e-16, 7.48180948e4,
      -7.9196824e1],
  },
  // Hf:TRC(10/93) w-3040. Gurvich,1991 pt1 p47 pt2 p39. (g 1/91)
  SpeciesRecord
  {
    formula: "C2H2",
    atoms: [2.0, 2.0, 0.0, 0.0],
    minimum_temperature: 300.0,
    formation_enthalpy: 228200.0,
    low: [
      1.598112089e5, -2.216644118e3, 1.265707813e1, -7.97965108e-3,
      8.05499275e-6, -2.433307673e-9, -7.52923318e-14, 3.71261906e4,
      -5.2443389e1],
    high: [
      1.71384741e6, -5.92910666e3, 1.236127943e1, 1.314186993e-4,
      -1.362764431e-7, 2.712655786e-11, -1.302066204e-15, 6.26657897e4,
      -5.81896059e1],
  },
  // TRC(4/88) w2600. Chao,1975. Knippers,1985. (g 1/00)
  SpeciesRecord
  {
    formula: "C2H4",
    atoms: [2.0, 4.0, 0.0, 0.0],
    minimum_temperature: 200.0,
    formation_enthalpy: 52500.0,
    low: [
      -1.163605836e5, 2.55485151e3, -1.609746428e1, 6.62577932e-2,
      -7.88508186e-5, 5.12522482e-8, -1.370340031e-11, -6.17619107e3,
      1.093338343e2],
    high: [
      3.40876367e6, -1.374847903e4, 2.365898074e1, -2.423804419e-3,
      4.43139566e-7, -4.35268339e-11, 1.775410633e-15, 8.82042938e4,
      -1.371278108e2],
  },
  // Ethane. Pamidimukkala,1982. (g 7/00)
  SpeciesRecord
  {
    formula: "C2H6",
    atoms: [2.0, 6.0, 0.0, 0.0],
    minimum_temperature: 300.0,
    formation_enthalpy: -83851.544,
    low: [
      -1.862044161e5, 3.40619186e3, -1.951705092e1, 7.56583559e-2,
      -8.20417322e-5, 5.0611358e-8, -1.319281992e-11, -2.70293289e4,
      1.298140496e2],
    high: [
      5.02578213e6, -2.033022397e4, 3.32255293e1, -3.83670341e-3,
      7.23840586e-7, -7.3191825e-11, 3.065468699e-15, 1.11596395e5,
      -2.039410584e2],
  },
  // Hf:Terentis,1996. Jacox,1998 p146. (g 1/01)
  SpeciesRecord
  {
    formula: "HCO",
    atoms: [1.0, 1.0, 1.0, 0.0],
    minimum_temperature: 300.0,
    formation_enthalpy: 42397.85,
    low: [
      -1.189851887e4, 2.151536111e2, 2.730224028, 1.806516108e-3,
      4.98430057e-6, -5.81456792e-9, 1.869689894e-12, 2.90575564e3,
      1.13677254e1],
    high: [
      6.94960612e5, -3.65622338e3, 9.60473117, -1.117129278e-3,
      2.875328019e-7, -3.62624774e-11, 1.808329595e-15, 2.54370444e4,
      -3.58247372e1],
  },
  // Hf:TRC(6/78) w-5300. Gurvich,1991 pt1 p62 pt2 p47. (g 5/01)
  SpeciesRecord
  {
    formula: "HCHO",
    atoms: [1.0, 2.0, 1.0, 0.0],
    minimum_temperature: 300.0,
    formation_enthalpy: -108580.0,
    low: [
      -1.173916343e5, 1.873628846e3, -6.89028857, 2.641561665e-2,
      -2.186389299e-5, 1.005693006e-8, -2.023476949e-12, -2.307351768e4,
      6.42042055e1],
    high: [
      1.700825405e6, -7.62085384e3, 1.472447547e1, -1.649111754e-3,
      3.29214472e-7, -3.49504977e-11, 1.526135e-15, 3.146812947e4,
      -7.3864785e1],
  },
  // Gurvich,1991 pt1 p60 pt2 p46. (tpis91)
  SpeciesRecord
  {
    formula: "COOH",
    atoms: [1.0, 1.0, 2.0, 0.0],
    minimum_temperature: 300.0,
    formation_enthalpy: -213000.0,
    low: [
      -1.128380671e4, 3.77517943e2, -5.99255041e-1, 2.181894272e-2,
      -2.425918417e-5, 1.451245206e-8, -3.59623338e-12, -2.841042565e4,
      2.934561769e1],
    high: [
      9.29318873e5, -4.48303057e3, 1.242199567e1, -7.46313964e-4,
      1.332996131e-7, -1.28271055e-11, 5.1379979e-16, -8.51823268e2,
      -5.06806551e1],
  },
  // Formic acid. Chao,1978. (g 6/01)
  SpeciesRecord
  {
    formula: "HCOOH",
    atoms: [1.0, 2.0, 2.0, 0.0],
    minimum_temperature: 300.0,
    formation_enthalpy: -378570.0,
    low: [
      -2.906279097e4, 7.65837888e2, -3.32841413, 2.817542991e-2,
      -2.370050804e-5, 1.166063663e-8, -2.79137317e-12, -5.00644347e4,
      4.38709423e1],
    high: [
      4.87233645e5, -7.63223808e3, 2.132788153e1, -4.40254654e-3,
      1.102001695e-6, -1.364343517e-10, 6.64842975e-15, -5.78143191e3,
      -1.111790688e2],
  },
  // Ref-Elm. Gurvich,1978 pt1 p280 pt2 p207. (tpis78)
  SpeciesRecord
  {
    formula: "N2",
    atoms: [0.0, 0.0, 0.0, 2.0],
    minimum_temperature: 200.0,
    formation_enthalpy: 0.0,
    low: [
      2.210371497e4, -3.81846182e2, 6.08273836, -8.53091441e-3,
      1.384646189e-5, -9.62579362e-9, 2.519705809e-12, 7.10846086e2,
      -1.076003744e1],
    high: [
      5.87712406e5, -2.239249073e3, 6.06694922, -6.1396855e-4,
      1.491806679e-7, -1.923105485e-11, 1.061954386e-15, 1.283210415e4,
      -1.586640027e1],
  },
  // Hf:Cox,1989. Moore,1975. Gordon,1999. (g 5/97)
  SpeciesRecord
  {
    formula: "N",
    atoms: [0.0, 0.0, 0.0, 1.0],
    minimum_temperature: 200.0,
    formation_enthalpy: 472680.0,
    low: [
      0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 0.0, 5.61046378e4, 4.193905036],
    high: [
      8.87650138e4, -1.0712315e2, 2.362188287, 2.916720081e-4, -1.7295151e-7,
      4.01265788e-11, -2.677227571e-15, 5.69735133e4, 4.865231506],
  },
  // Gurvich,1978,1989 pt1 p326 pt2 p203. (tpis89)
  SpeciesRecord
  {
    formula: "NO",
    atoms: [0.0, 0.0, 1.0, 1.0],
    minimum_temperature: 200.0,
    formation_enthalpy: 91271.31,
    low: [
      -1.143916503e4, 1.536467592e2, 3.43146873, -2.668592368e-3,
      8.48139912e-6, -7.68511105e-9, 2.386797655e-12, 9.09821441e3,
      6.72872549],
    high: [
      2.239018716e5, -1.289651623e3, 5.43393603, -3.6560349e-4,
      9.88096645e-8, -1.416076856e-11, 9.38018462e-16, 1.750317656e4,
      -8.50166909],
  },
  // Gurvich,1989 pt1 p332 pt2 p207. (g 4/99)
  SpeciesRecord
  {
    formula: "NO2",
    atoms: [0.0, 0.0, 2.0, 1.0],
    minimum_temperature: 300.0,
    formation_enthalpy: 34193.019,
    low: [
      -5.64203878e4, 9.63308572e2, -2.434510974, 1.927760886e-2,
      -1.874559328e-5, 9.14549773e-9, -1.777647635e-12, -1.547925037e3,
      4.06785121e1],
    high: [
      7.21300157e5, -3.8326152e3, 1.113963285e1, -2.238062246e-3,
      6.54772343e-7, -7.6113359e-11, 3.32836105e-15, 2.502497403e4,
      -4.30513004e1],
  },
  // Gurvich,1989 pt1 p354 pt2 p219. Haar,1968. (tpis89)
  SpeciesRecord
  {
    formula: "NH3",
    atoms: [0.0, 3.0, 0.0, 1.0],
    minimum_temperature: 200.0,
    formation_enthalpy: -45940.0,
    low: [
      -7.68122615e4, 1.270951578e3, -3.89322913, 2.145988418e-2,
      -2.183766703e-5, 1.317385706e-8, -3.33232206e-12, -1.264886413e4,
      4.366014588e1],
    high: [
      2.452389535e6, -8.04089424e3, 1.271346201e1, -3.98018658e-4,
      3.55250275e-8, 2.53092357e-12, -3.32270053e-16, 4.38619196e4,
      -6.462330602e1],
  },
  // Hf: East,1993. Gurvich,1991 pt1 p226. (g 6/01)
  SpeciesRecord
  {
    formula: "HCN",
    atoms: [1.0, 1.0, 0.0, 1.0],
    minimum_temperature: 300.0,
    formation_enthalpy: 133082.46,
    low: [
      9.09828693e4, -1.238657512e3, 8.72130787, -6.52824294e-3,
      8.87270083e-6, -4.80888667e-9, 9.3178985e-13, 2.09891545e4,
      -2.746678076e1],
    high: [
      1.236889278e6, -4.44673241e3, 9.73887485, -5.85518264e-4,
      1.07279144e-7, -1.013313244e-11, 3.34824798e-16, 4.22151377e4,
      -4.005774072e1],
  },
];

/// Temperature intervals of the graphite data.
pub const GRAPHITE_INTERVAL_COUNT: usize = 3;
/// Upper ends of the graphite intervals, K; the first starts at 300 K.
pub const GRAPHITE_BOUNDARIES: [f64; GRAPHITE_INTERVAL_COUNT] =
  [600.0, 2000.0, 6000.0];

/// Graphite, C(gr). Ref-Elm. TRC(4/83) vc,uc,tc1000-1002. (n 4/83)
pub const GRAPHITE_COEFFICIENTS:
  [[f64; COEFFICIENT_COUNT]; GRAPHITE_INTERVAL_COUNT] = [
  [
    1.13285676e5, -1.980421677e3, 1.365384188e1, -4.63609644e-2,
    1.021333011e-4, -1.082893179e-7, 4.47225886e-11, 8.94385976e3,
    -7.29582474e1],
  [
    3.35600441e5, -2.596528368e3, 6.94884191, -3.48483609e-3, 1.844192445e-6,
    -5.05520596e-10, 5.75063901e-14, 1.398412456e4, -4.47718304e1],
  [
    2.023105106e5, -1.138235908e3, 3.7002795, -1.833807727e-4, 6.34368325e-8,
    -7.06858948e-12, 3.33543598e-16, 5.84813485e3, -2.350925275e1],
];

/// Temperature intervals of the data of liquid water.
pub const LIQUID_WATER_INTERVAL_COUNT: usize = 2;
/// Upper ends of the liquid-water intervals, K; the first starts at 273.15 K.
pub const LIQUID_WATER_BOUNDARIES: [f64; LIQUID_WATER_INTERVAL_COUNT] =
  [373.15, 600.0];

/// Water, H2O(L). Cox,1989. Haar,1984. Keenan,1984. Stimson,1969. (g 8/01)
pub const LIQUID_WATER_COEFFICIENTS:
  [[f64; COEFFICIENT_COUNT]; LIQUID_WATER_INTERVAL_COUNT] = [
  [
    1.326371304e9, -2.448295388e7, 1.879428776e5, -7.67899505e2, 1.761556813,
    -2.151167128e-3, 1.092570813e-6, 1.101760476e8, -9.77970097e5],
  [
    1.263631001e9, -1.680380249e7, 9.27823479e4, -2.72237395e2,
    4.47924376e-1, -3.91939743e-4, 1.425743266e-7, 8.11317688e7,
    -5.13441808e5],
];

/// The data of one gas in the working precision.
#[derive(Clone, Copy, Debug, PartialEq)]
struct SpeciesThermodynamics<T: RealField>
{
  atoms: [T; ELEMENT_COUNT],
  molar_mass: T,
  low: NasaPolynomial<T>,
  high: NasaPolynomial<T>,
}

/// Everything a solver needs to know about the species, ready to copy to a
/// device: fixed arrays, no pointers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThermodynamicTable<T: RealField>
{
  species: [SpeciesThermodynamics<T>; SPECIES_COUNT],
  is_included: [bool; SPECIES_COUNT],
  atomic_masses: [T; ELEMENT_COUNT],
  graphite: [NasaPolynomial<T>; GRAPHITE_INTERVAL_COUNT],
  liquid_water: [NasaPolynomial<T>; LIQUID_WATER_INTERVAL_COUNT],
  minimum_temperature: T,
  maximum_temperature: T,
}

impl<T: RealField> Default for ThermodynamicTable<T>
{
  fn default() -> Self
  {
    Self::new()
  }
}

impl<T: RealField> ThermodynamicTable<T>
{
  /// All species of [`SPECIES_RECORDS`], valid from 300 K to 6000 K.
  pub fn new() -> Self
  {
    Self::from_inclusion([true; SPECIES_COUNT])
  }

  /// Only the named species may form. The temperature range starts where the
  /// last of their fits does (200 K or 300 K).
  pub fn with_species(
    species: &[Species]) -> Result<Self, ThermochemistryError>
  {
    if species.is_empty()
    {
      return Err(ThermochemistryError::NoSpecies);
    }
    let mut is_included = [false; SPECIES_COUNT];
    for member in species
    {
      is_included[member.index()] = true;
    }
    Ok(Self::from_inclusion(is_included))
  }

  fn from_inclusion(is_included: [bool; SPECIES_COUNT]) -> Self
  {
    let mut minimum = 0.0;
    for (record, included) in SPECIES_RECORDS.iter().zip(is_included)
    {
      if included && record.minimum_temperature > minimum
      {
        minimum = record.minimum_temperature;
      }
    }
    let boundary = T::from_f64(INTERVAL_BOUNDARY);
    let species = core::array::from_fn(|j| {
      let record = &SPECIES_RECORDS[j];
      let low = NasaPolynomial::from_f64(&record.low);
      let mut molar_mass = 0.0;
      for i in 0..ELEMENT_COUNT
      {
        molar_mass += record.atoms[i] * ATOMIC_MASSES[i];
      }
      SpeciesThermodynamics
      {
        atoms: core::array::from_fn(|i| T::from_f64(record.atoms[i])),
        molar_mass: T::from_f64(molar_mass),
        low,
        high: NasaPolynomial::from_f64(&record.high)
          .continued_from(&low, boundary),
      }
    });
    let mut graphite: [NasaPolynomial<T>; GRAPHITE_INTERVAL_COUNT] =
      core::array::from_fn(
        |k| NasaPolynomial::from_f64(&GRAPHITE_COEFFICIENTS[k]));
    for k in 1..GRAPHITE_INTERVAL_COUNT
    {
      graphite[k] = graphite[k].continued_from(
        &graphite[k - 1], T::from_f64(GRAPHITE_BOUNDARIES[k - 1]));
    }
    let mut liquid_water: [NasaPolynomial<T>; LIQUID_WATER_INTERVAL_COUNT] =
      core::array::from_fn(
        |k| NasaPolynomial::from_f64(&LIQUID_WATER_COEFFICIENTS[k]));
    for k in 1..LIQUID_WATER_INTERVAL_COUNT
    {
      liquid_water[k] = liquid_water[k].continued_from(
        &liquid_water[k - 1], T::from_f64(LIQUID_WATER_BOUNDARIES[k - 1]));
    }
    Self
    {
      species,
      is_included,
      atomic_masses: core::array::from_fn(|i| T::from_f64(ATOMIC_MASSES[i])),
      graphite,
      liquid_water,
      minimum_temperature: T::from_f64(minimum),
      maximum_temperature: T::from_f64(MAXIMUM_TEMPERATURE),
    }
  }

  /// Lowest temperature every included fit covers, K.
  pub fn minimum_temperature(&self) -> T { self.minimum_temperature }
  /// Highest temperature of the fits, K.
  pub fn maximum_temperature(&self) -> T { self.maximum_temperature }
  /// Molar mass of species `j`, kg/mol.
  pub fn molar_mass(&self, j: usize) -> T { self.species[j].molar_mass }
  /// Atoms of C, H, O, N in a molecule of species `j`.
  pub fn atoms(&self, j: usize) -> &[T; ELEMENT_COUNT]
  {
    &self.species[j].atoms
  }
  /// Whether species `j` may form.
  pub fn is_included(&self, j: usize) -> bool { self.is_included[j] }
  /// Atomic mass of element `i`, kg/mol.
  pub fn atomic_mass(&self, i: usize) -> T { self.atomic_masses[i] }

  /// Standard state of gas `j` at the temperature of `basis`.
  pub fn standard_state(
    &self,
    j: usize,
    basis: &TemperatureBasis<T>) -> StandardState<T>
  {
    if basis.temperature > T::from_f64(INTERVAL_BOUNDARY)
    {
      return self.species[j].high.standard_state(basis);
    }
    self.species[j].low.standard_state(basis)
  }

  /// Standard state of graphite at the temperature of `basis`.
  pub fn graphite(&self, basis: &TemperatureBasis<T>) -> StandardState<T>
  {
    let mut interval = 0;
    while interval + 1 < GRAPHITE_INTERVAL_COUNT
      && basis.temperature > T::from_f64(GRAPHITE_BOUNDARIES[interval])
    {
      interval += 1;
    }
    self.graphite[interval].standard_state(basis)
  }

  /// `mu / (R T)` of liquid water, or `None` above 600 K where NASA's fit
  /// ends. It serves only to say that a gas is supersaturated.
  pub fn liquid_water_potential(&self, basis: &TemperatureBasis<T>) -> Option<T>
  {
    for k in 0..LIQUID_WATER_INTERVAL_COUNT
    {
      if basis.temperature <= T::from_f64(LIQUID_WATER_BOUNDARIES[k])
      {
        return Some(
          self.liquid_water[k].standard_state(basis).chemical_potential());
      }
    }
    None
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn state(polynomial: &[f64; COEFFICIENT_COUNT], temperature: f64)
    -> StandardState<f64>
  {
    NasaPolynomial::from_f64(polynomial)
      .standard_state(&TemperatureBasis::new(temperature))
  }

  #[test]
  fn printed_heats_of_formation_come_back_from_the_coefficients()
  {
    // Every b1 enters H(298.15 K), so one wrong digit in a low interval shows.
    for record in SPECIES_RECORDS
    {
      let enthalpy = state(&record.low, 298.15).enthalpy
        * NASA_GAS_CONSTANT * 298.15;
      assert!(
        (enthalpy - record.formation_enthalpy).abs() < 2.0e-3,
        "{}: {enthalpy}", record.formula);
    }
    let graphite = state(&GRAPHITE_COEFFICIENTS[0], 298.15).enthalpy;
    assert!(graphite.abs() < 1.0e-6);
  }

  #[test]
  fn printed_intervals_meet_to_their_last_digits()
  {
    // All 18 coefficients of a species enter this comparison.
    let gap = |low: &[f64; 9], high: &[f64; 9], temperature: f64| {
      let (below, above) = (state(low, temperature), state(high, temperature));
      (below.heat_capacity - above.heat_capacity).abs()
        .max((below.enthalpy - above.enthalpy).abs())
        .max((below.entropy - above.entropy).abs())
    };
    for record in SPECIES_RECORDS
    {
      assert!(gap(&record.low, &record.high, 1000.0) < 2.0e-7,
        "{}", record.formula);
    }
    for k in 0..2
    {
      assert!(gap(&GRAPHITE_COEFFICIENTS[k], &GRAPHITE_COEFFICIENTS[k + 1],
        GRAPHITE_BOUNDARIES[k]) < 1.0e-7);
    }
  }

  #[test]
  fn table_is_continuous_at_every_boundary()
  {
    let table = ThermodynamicTable::<f64>::new();
    let above = |t: f64| t * (1.0 + 4.0 * f64::EPSILON);
    let (low, high) = (
      TemperatureBasis::new(1000.0), TemperatureBasis::new(above(1000.0)));
    for j in 0..SPECIES_COUNT
    {
      let (a, b) =
        (table.standard_state(j, &low), table.standard_state(j, &high));
      assert!((a.enthalpy - b.enthalpy).abs() < 1.0e-12);
      assert!((a.entropy - b.entropy).abs() < 1.0e-12);
    }
    for boundary in [600.0, 2000.0]
    {
      let a = table.graphite(&TemperatureBasis::new(boundary));
      let b = table.graphite(&TemperatureBasis::new(above(boundary)));
      assert!((a.enthalpy - b.enthalpy).abs() < 1.0e-12);
      assert!((a.entropy - b.entropy).abs() < 1.0e-12);
    }
    // The fit of liquid water cancels a thousandfold, so its round-off is large.
    let boiling = 373.15;
    let a = table.liquid_water_potential(&TemperatureBasis::new(boiling));
    let b =
      table.liquid_water_potential(&TemperatureBasis::new(above(boiling)));
    assert!((a.unwrap() - b.unwrap()).abs() < 1.0e-9);
  }

  #[test]
  fn enthalpy_and_entropy_are_integrals_of_the_heat_capacity()
  {
    // dH/dT = Cp and dS/dT = Cp/T, by central differences, for every species.
    let table = ThermodynamicTable::<f64>::new();
    for temperature in [350.0, 900.0, 1500.0, 3600.0, 5500.0]
    {
      let step = 1.0e-4 * temperature;
      for j in 0..SPECIES_COUNT
      {
        let at = |t: f64| table.standard_state(j, &TemperatureBasis::new(t));
        let (below, here, above) =
          (at(temperature - step), at(temperature), at(temperature + step));
        let slope = ((temperature + step) * above.enthalpy
          - (temperature - step) * below.enthalpy) / (2.0 * step);
        assert!((slope / here.heat_capacity - 1.0).abs() < 1.0e-7);
        let slope = temperature * (above.entropy - below.entropy)
          / (2.0 * step);
        assert!((slope / here.heat_capacity - 1.0).abs() < 1.0e-7);
      }
    }
  }

  #[test]
  fn molar_masses_follow_from_the_atoms()
  {
    let table = ThermodynamicTable::<f64>::new();
    let mass = |species: Species| table.molar_mass(species.index());
    assert!((mass(Species::Water) - 18.01528e-3).abs() < 1.0e-12);
    assert!((mass(Species::Methane) - 16.04246e-3).abs() < 1.0e-12);
    assert!((mass(Species::CarbonDioxide) - 44.0095e-3).abs() < 1.0e-12);
    assert!((mass(Species::HydrogenCyanide) - 27.02534e-3).abs() < 1.0e-12);
  }

  #[test]
  fn water_boils_at_one_atmosphere_near_373_kelvin()
  {
    // Two independent fits, liquid and gas, give the vapour pressure
    // p = p0 exp(mu_l - mu_g). An ideal vapour reaches 1 atm within 1 %.
    let table = ThermodynamicTable::<f64>::new();
    let basis = TemperatureBasis::new(373.124);
    let gas = table.standard_state(Species::Water.index(), &basis);
    let liquid = table.liquid_water_potential(&basis).unwrap();
    let pressure =
      STANDARD_PRESSURE * (liquid - gas.chemical_potential()).exp();
    assert!((pressure / 101325.0 - 1.0).abs() < 0.02, "{pressure}");
    assert!(table.liquid_water_potential(&TemperatureBasis::new(601.0))
      .is_none());
  }

  #[test]
  fn temperature_range_follows_the_included_species()
  {
    let table = ThermodynamicTable::<f64>::new();
    assert_eq!(table.minimum_temperature(), 300.0);
    assert_eq!(table.maximum_temperature(), 6000.0);
    let inert = ThermodynamicTable::<f64>::with_species(&[Species::Nitrogen]);
    assert_eq!(inert.unwrap().minimum_temperature(), 200.0);
    assert_eq!(ThermodynamicTable::<f64>::with_species(&[]),
      Err(ThermochemistryError::NoSpecies));
  }
}
