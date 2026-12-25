//! Numbers from outside: NASA's two equilibrium codes, Cantera, and the tables
//! of the books. Each test names the tool, its version and its input.

use super::effective_gamma::{
  constant_gamma_pressure_ratio, constant_gamma_vacuum_thrust_coefficient,
  heat_capacity_ratio_for_thrust};
use super::equilibrium::{equilibrium, CarbonPhase, StartingPoint};
use super::gas_state::{AssignedState, GasState};
use super::nasa_polynomial::TemperatureBasis;
use super::reactants::PropellantStream;
use super::rocket_performance::{
  rocket_performance, ExpansionChemistry, NozzleExit, RocketPerformance};
use super::species::{
  Species, ThermodynamicTable, ATOMIC_MASSES, CARBON, HYDROGEN, NITROGEN,
  OXYGEN, UNIVERSAL_GAS_CONSTANT};

type Stream = PropellantStream<f64>;

const POUND_PER_SQUARE_INCH: f64 = 6894.757293168;

fn assert_close(found: f64, expected: f64, tolerance: f64)
{
  assert!((found - expected).abs() <= tolerance * expected.abs(),
    "found {found}, expected {expected}, relative difference {:.2e}",
    found / expected - 1.0);
}

fn perform(
  fuel: Stream,
  mixture_ratio: f64,
  chamber_pressure: f64,
  nozzle_exit: NozzleExit<f64>,
  chemistry: ExpansionChemistry) -> RocketPerformance<f64>
{
  let propellants =
    Stream::mixed(&Stream::liquid_oxygen(), &fuel, mixture_ratio).unwrap();
  let found = rocket_performance(&ThermodynamicTable::new(), &propellants,
    chamber_pressure, nozzle_exit, chemistry, CarbonPhase::GasOnly);
  assert_eq!(found.status, super::SolutionStatus::Converged);
  found
}

/// NASA's codes use R = 8.314510 J/(mol K), 5.7e-6 above the CODATA 2018 value
/// of this module. Nothing else differs, so results agree to about that.
const GAS_CONSTANT_DIFFERENCE: f64 = 1.0e-5;

#[test]
fn agrees_with_nasa_cea2_example_8()
{
  // CEA2 of May 21, 2004, example 8 of RP-1311 part II: H2(L) and O2(L) at
  // O/F 5.55157, 53.3172 bar, infinite-area combustor. Reference output in
  // github.com/nasa/cea.
  let solve = |nozzle_exit| perform(Stream::liquid_hydrogen(), 5.55157,
    53.3172e5, nozzle_exit, ExpansionChemistry::Shifting);
  let close = |a, b| assert_close(a, b, GAS_CONSTANT_DIFFERENCE);
  let found = solve(NozzleExit::AreaRatio(25.0));
  let state_agrees = |state: &GasState<f64>, expected: [f64; 10]| {
    close(state.temperature, expected[0]);
    close(state.density, expected[1]);
    close(state.specific_enthalpy, 1.0e3 * expected[2]);
    close(state.specific_entropy, 1.0e3 * expected[3]);
    close(state.molar_mass, 1.0e-3 * expected[4]);
    close(state.compressibility, -expected[5]);
    close(state.thermal_expansion, expected[6]);
    close(state.heat_capacity, 1.0e3 * expected[7]);
    close(state.isentropic_exponent, expected[8]);
    close(state.speed_of_sound, expected[9]);
  };
  state_agrees(&found.chamber, [3383.84462594510, 2.40967731792388,
    -1026.05493530542, 18.6585677378768, 12.7156518704015, -1.02010404727908,
    1.36578843385499, 8.32530666015866, 1.14469528826310, 1591.47261415731]);
  state_agrees(&found.throat.state, [3185.67317308071, 1.48642660179137,
    -2208.64887420689, 18.6585677378769, 12.8432125855595, -1.01475465800604,
    1.28443777198008, 7.47961103025544, 1.14684079900260, 1537.91973815121]);
  close(found.characteristic_velocity, 2332.33560769645);
  close(found.throat.state.pressure, 30.6554486218577e5);
  let fractions = &found.chamber.composition.mole_fractions;
  for (species, expected) in [(Species::HydrogenAtom, 0.03349789),
    (Species::Hydroperoxyl, 1.493691e-5), (Species::Hydrogen, 0.29479442),
    (Species::Water, 0.63455620), (Species::HydrogenPeroxide, 5.614535e-6),
    (Species::OxygenAtom, 0.002067781), (Species::Hydroxyl, 0.03334139),
    (Species::Oxygen, 0.001721770)]
  {
    // A trace responds to T with its heat of formation over R T, up to 10.
    assert_close(fractions[species.index()], expected, 3.0e-5);
  }

  let exits = [
    // Pressure ratio, T, A/A_t, vacuum impulse in m/s.
    (10.0, 2567.34018044419, 2.35027559730687, 3515.54944433854),
    (100.0, 1759.89282007354, 12.2377107125188, 4167.55104037905),
    (1000.0, 1115.86725368156, 68.7533022578334, 4541.16705755250)];
  for (ratio, temperature, area_ratio, impulse) in exits
  {
    let found = solve(NozzleExit::Pressure(53.3172e5 / ratio));
    close(found.exit.state.temperature, temperature);
    close(found.exit.area_ratio, area_ratio);
    close(found.vacuum_exhaust_velocity, impulse);
  }
  for (area_ratio, ratio, temperature, vacuum, matched) in [
    (25.0, 260.194731, 1468.156213, 4348.513823, 4124.414843),
    (50.0, 654.484597, 1219.613741, 4487.302147, 4309.121604)]
  {
    let found = solve(NozzleExit::AreaRatio(area_ratio));
    // CEA2 ends its search for an area ratio at 4e-5 in ln(p_c/p).
    assert_close(53.3172e5 / found.exit.state.pressure, ratio, 5.0e-5);
    close(found.exit.state.temperature, temperature);
    close(found.vacuum_exhaust_velocity, vacuum);
    // CEA2 calls the velocity at p_e = p_a the specific impulse.
    close(found.exit.velocity, matched);
  }
}

#[test]
fn agrees_with_nasa_cea_3_for_methane_hydrogen_and_kerosene()
{
  // NASA's `cea` 3.3.4 (PyPI), RocketSolver with trace = 1e-14, the same
  // liquids. Columns: O/F, p_c in bar, area ratio; T_c, 1000 M_c, c*, then
  // exit pressure in bar, T_e and vacuum impulse in m/s.
  let shifting = ExpansionChemistry::Shifting;
  let frozen = ExpansionChemistry::FrozenFromChamber;
  let (methane, hydrogen, kerosene) = (Stream::liquid_methane(),
    Stream::liquid_hydrogen(), Stream::rp_1());
  let close = |a, b| assert_close(a, b, GAS_CONSTANT_DIFFERENCE);
  for (fuel, ratio, bar, chemistry, temperature, mass, velocity) in [
    (methane, 3.6, 300.0, shifting, 3762.40688, 22.62892983, 1850.950572),
    (methane, 3.6, 300.0, frozen, 3762.40688, 22.62892983, 1817.876635),
    (methane, 3.4, 100.0, shifting, 3598.28548, 21.770089256, 1846.892412),
    (methane, 3.4, 100.0, frozen, 3598.28548, 21.770089256, 1809.225929),
    (hydrogen, 6.0, 206.4, shifting, 3598.547154, 13.614128807, 2322.772058),
    (hydrogen, 6.0, 206.4, frozen, 3598.547154, 13.614128807, 2290.339911),
    (kerosene, 2.36, 97.0, shifting, 3642.677036, 22.659298181, 1811.635061),
    (kerosene, 2.36, 97.0, frozen, 3642.677036, 22.659298181, 1774.459936)]
  {
    let found = perform(fuel, ratio, bar * 1.0e5, NozzleExit::AreaRatio(2.0),
      chemistry);
    close(found.chamber.temperature, temperature);
    close(found.chamber.molar_mass, 1.0e-3 * mass);
    close(found.characteristic_velocity, velocity);
  }
  for (fuel, ratio, bar, chemistry, area_ratio, pressure, temperature, impulse)
    in [
    (methane, 3.6, 300.0, shifting, 40.0, 0.7827782638, 1968.458385,
      3638.718367),
    (methane, 3.6, 300.0, shifting, 150.0, 0.147659584, 1502.978279,
      3854.221585),
    (methane, 3.6, 300.0, frozen, 40.0, 0.590497452, 1274.920652, 3415.989229),
    (methane, 3.4, 100.0, shifting, 40.0, 0.252005946, 1809.164432,
      3620.758445),
    (hydrogen, 6.0, 206.4, shifting, 69.0, 0.21393825, 1232.912564,
      4539.047881)]
  {
    let found = perform(fuel, ratio, bar * 1.0e5,
      NozzleExit::AreaRatio(area_ratio), chemistry);
    // The velocity hardly depends on where the search for the area ends.
    assert_close(found.exit.state.pressure, 1.0e5 * pressure, 5.0e-5);
    close(found.exit.state.temperature, temperature);
    close(found.vacuum_exhaust_velocity, impulse);
  }
  for (chemistry, area_ratio, impulse) in [(frozen, 150.0, 3570.820785),
    (shifting, 40.0, 3638.718367)]
  {
    close(perform(methane, 3.6, 3.0e7, NozzleExit::AreaRatio(area_ratio),
      chemistry).vacuum_exhaust_velocity, impulse);
  }
  for (chemistry, area_ratio, impulse) in [(shifting, 16.0, 3300.874380),
    (shifting, 165.0, 3648.200756), (frozen, 16.0, 3151.370392)]
  {
    close(perform(kerosene, 2.36, 9.7e6, NozzleExit::AreaRatio(area_ratio),
      chemistry).vacuum_exhaust_velocity, impulse);
  }
  close(perform(hydrogen, 6.0, 2.064e7, NozzleExit::AreaRatio(69.0), frozen)
    .vacuum_exhaust_velocity, 4368.640527);
}

const FUELS: [[f64; 2]; 3] = [[1.0, 4.0], [0.0, 2.0], [1.0, 1.95]];

/// A kilogram with C and H from fuel number `fuel`, oxygen and nitrogen.
fn elements(fuel: usize, mixture_ratio: f64, nitrogen: f64) -> [f64; 4]
{
  let [c, h] = FUELS[fuel];
  let mass = c * ATOMIC_MASSES[CARBON] + h * ATOMIC_MASSES[HYDROGEN];
  let fuel_mass = (1.0 - nitrogen) / (1.0 + mixture_ratio);
  [
    fuel_mass * c / mass, fuel_mass * h / mass,
    mixture_ratio * fuel_mass / ATOMIC_MASSES[OXYGEN],
    nitrogen / ATOMIC_MASSES[NITROGEN],
  ]
}

fn state_at(
  amounts: &[f64; 4],
  temperature: f64,
  pressure: f64,
  phase: CarbonPhase) -> GasState<f64>
{
  let state = equilibrium(&ThermodynamicTable::new(), amounts,
    AssignedState::Temperature(temperature), pressure, phase,
    &StartingPoint::cold());
  assert!(state.is_converged());
  state
}

/// Ten printed digits leave the two intervals of a species up to 2e-7 apart in
/// H/(R T); this module closes the gap and Cantera does not.
const INTERVAL_GAP: f64 = 3.0e-7;

#[test]
fn agrees_with_cantera_over_a_grid_of_states()
{
  // Cantera 3.2.0, ideal gas of the same 26 species with NASA9 polynomials
  // read from the same thermo.inp; equilibrate("TP",
  // solver="element_potential", rtol=1e-11). Columns: fuel (methane, hydrogen,
  // CH1.95), O/F, mass fraction of nitrogen, p, T; 1000 M, h, s and the mole
  // fractions of H2O, H2, O2, CO, OH, CH4.
  let rows: [(usize, f64, f64, f64, f64, f64, f64, f64, [f64; 6]); 26] = [
    (0, 0.3, 0.0, 3e7, 900.0, 17.6037488785, -4630165.4585, 11176.62234430,
      [1.101314535e-01, 4.661369714e-02, 1.898093130e-25, 1.212504010e-02,
        4.254355704e-15, 7.644639153e-01]),
    (0, 0.3, 0.02, 1e5, 700.0, 17.1756606663, -5013837.2088, 13217.29157782,
      [7.408762040e-02, 1.065568151e-01, 3.330101139e-32, 1.198481552e-02,
        6.588462332e-19, 7.167151626e-01]),
    (0, 1.0, 0.0, 1e6, 1400.0, 10.9700934989, -573005.7951, 17217.86666751,
      [1.118602924e-02, 6.469104348e-01, 6.086195712e-18, 3.264427833e-01,
        5.075747991e-10, 1.285300469e-02]),
    (0, 2.0, 0.05, 1e7, 2600.0, 16.3708380576, -1755275.4611, 13471.27430898,
      [2.884613429e-01, 3.563828980e-01, 5.866509972e-07, 2.871767109e-01,
        4.715502707e-04, 1.154662820e-06]),
    (0, 3.4, 0.0, 1e7, 3600.0, 21.7633829687, -1566022.5818, 12043.24550099,
      [4.926234980e-01, 8.017484486e-02, 2.193718969e-02, 1.782467787e-01,
        6.657590946e-02, 3.675423161e-10]),
    (0, 3.6, 0.0, 3e7, 3760.0, 22.6375736059, -1541245.1877, 11440.14324472,
      [5.114986251e-01, 5.994510673e-02, 2.888418759e-02, 1.542300431e-01,
        6.918523638e-02, 8.871613206e-10]),
    (0, 3.6, 0.02, 1e3, 2800.0, 15.1038852260, 7492467.3629, 18764.93728347,
      [1.211750236e-01, 1.016325917e-01, 6.724410321e-02, 1.712547705e-01,
        9.541946128e-02, 1.914668659e-16]),
    (0, 3.9892634920080843, 0.0, 1e5, 1500.0, 26.6762765574, -8980599.1879,
      10114.32311933, [6.664403981e-01, 1.141365730e-04, 1.216729867e-04,
        1.476604811e-04, 3.699215901e-05, 1.473290353e-21]),
    (0, 6.0, 0.0, 1e8, 3300.0, 27.4317942325, -2259455.7072, 9241.94725990,
      [4.637860608e-01, 3.345962584e-03, 2.414548425e-01, 1.326904139e-02,
        4.082490966e-02, 3.762051659e-13]),
    (0, 40.0, 0.05, 3e6, 900.0, 31.0620733131, -628690.5287, 6971.87870352,
      [8.972824879e-02, 5.813774059e-14, 8.099607240e-01, 1.265063047e-14,
        9.814751751e-09, 1.899336675e-50]),
    (0, 100.0, 0.0, 1e5, 400.0, 31.6867539465, -444728.9366, 6806.45863752,
      [3.911248488e-02, 2.333943757e-31, 9.413312727e-01, 7.571535039e-35,
        4.271430756e-20, 9.548979071e-110]),
    (1, 0.1, 0.0, 1e5, 350.0, 2.2174680000, -695077.8962, 61615.55647492,
      [1.259972249e-02, 9.874002775e-01, 4.856063791e-72, 0.0,
        4.018083450e-41, 0.0]),
    (1, 1.0, 0.0, 5e7, 950.0, 4.0317600000, -2652313.3166, 30869.88967618,
      [1.259972249e-01, 8.740027751e-01, 1.375638820e-26, 0.0,
        6.417510893e-15, 0.0]),
    (1, 5.55157, 0.0, 5.33172e6, 3380.0, 12.7209142690, -1057977.6318,
      18649.02046747, [6.352816468e-01, 2.947952483e-01, 1.690884430e-03, 0.0,
        3.299691846e-02, 0.0]),
    (1, 6.0, 0.0, 2.064e7, 3600.0, 13.6123163442, -975664.7988, 17171.86366290,
      [6.860511149e-01, 2.474335729e-01, 2.164277791e-03, 0.0, 3.673612660e-02,
        0.0]),
    (1, 6.0, 0.0, 1e3, 1500.0, 14.1104817298, -9743739.2958, 19563.15603313,
      [7.559379271e-01, 2.439659462e-01, 3.426376212e-09, 0.0, 9.075745496e-06,
        0.0]),
    (1, 7.936682739051928, 0.0, 1e5, 3000.0, 15.3552101300, -1350212.9440,
      17799.46993480, [6.390577930e-01, 1.347090383e-01, 4.506178468e-02, 0.0,
        9.906824539e-02, 0.0]),
    (1, 7.936682739051928, 0.0, 1e8, 4500.0, 15.4191599752, 3525005.4428,
      15381.58887349, [6.275908036e-01, 1.390540431e-01, 3.449922520e-02, 0.0,
        1.361023306e-01, 0.0]),
    (1, 20.0, 0.05, 1e6, 2200.0, 24.1624723980, -2217917.1697, 10695.99844879,
      [5.375935275e-01, 3.032872639e-04, 4.077534400e-01, 0.0, 8.580079215e-03,
        0.0]),
    (1, 100.0, 0.0, 1e4, 310.0, 29.9423580379, -1175837.5621, 7565.71090366,
      [1.470618244e-01, 1.890641893e-39, 8.529381756e-01, 0.0, 1.409866610e-25,
        0.0]),
    (1, 4.0, 0.0, 1e3, 5900.0, 4.0255111534, 84767169.6563, 56834.91981373,
      [4.803574665e-10, 2.794189258e-05, 1.246614034e-06, 0.0, 1.399200715e-05,
        0.0]),
    (2, 1.5, 0.0, 1e6, 2000.0, 17.6885510101, -2078526.2614, 12726.26878913,
      [1.229035230e-01, 3.705227930e-01, 9.134124206e-10, 4.720632661e-01,
        1.173029605e-05, 9.966142659e-07]),
    (2, 2.36, 0.0, 9.7e6, 3640.0, 22.6668946250, -824642.3191, 11361.94000569,
      [3.261231462e-01, 1.096944482e-01, 6.371635562e-03, 3.573052929e-01,
        4.247487102e-02, 2.505374542e-09]),
    (2, 2.8, 0.05, 2.6e7, 3800.0, 25.0477273591, -919857.1768, 10459.74727059,
      [3.445603536e-01, 5.534810279e-02, 2.102379272e-02, 2.608692909e-01,
        5.733867374e-02, 1.239107933e-09]),
    (2, 50.0, 0.0, 5e7, 700.0, 31.9260944383, -481636.2548, 5735.18574453,
      [4.367085099e-02, 5.368876746e-19, 9.115385326e-01, 5.856165840e-20,
        7.737380822e-12, 1.899893311e-64]),
    (2, 2.56, 0.0, 1e4, 5000.0, 11.9018280263, 22148491.1121, 20500.42157508,
      [8.569151539e-07, 5.207957523e-04, 1.772680597e-04, 2.391665830e-01,
        6.477611196e-04, 1.619758721e-17]),
  ];
  for (fuel, ratio, nitrogen, pressure, temperature, mass, enthalpy, entropy,
    fractions) in rows
  {
    let state = state_at(&elements(fuel, ratio, nitrogen), temperature,
      pressure, CarbonPhase::GasOnly);
    assert_close(state.molar_mass, 1.0e-3 * mass, INTERVAL_GAP);
    // Enthalpies pass through zero; compare on the scale of R T / M.
    let thermal = UNIVERSAL_GAS_CONSTANT * temperature / state.molar_mass;
    assert!((state.specific_enthalpy - enthalpy).abs()
      < INTERVAL_GAP * thermal.max(enthalpy.abs()));
    assert_close(state.specific_entropy, entropy, INTERVAL_GAP);
    for (species, expected) in [Species::Water, Species::Hydrogen,
      Species::Oxygen, Species::CarbonMonoxide, Species::Hydroxyl,
      Species::Methane].into_iter().zip(fractions)
    {
      // A trace many powers of ten down carries the error of its potential.
      let tolerance = 1.0e-6 + 1.0e-8 * expected.max(1.0e-300).ln().abs();
      assert_close(state.composition.mole_fractions[species.index()], expected,
        tolerance);
    }
  }
}

#[test]
fn agrees_with_cantera_where_graphite_forms()
{
  // Cantera 3.2.0 Mixture of the same gas and C(gr) of the same file,
  // equilibrate("TP", solver="vcs", rtol=1e-11). The solid gets no volume, as
  // here: with the 5.3 cm^3/mol of graphite 300 bar would raise its potential
  // by 0.02 R T at 900 K and the first row would hold 1.3 % less of it.
  // Columns: fuel, O/F, nitrogen, p, T; 1000 M of the gas, graphite in mol/kg,
  // h, s, and the mole fractions of H2O, H2, CO, CH4.
  let rows: [(usize, f64, f64, f64, f64, f64, f64, f64, f64, [f64; 4]); 6] = [
    (0, 0.3, 0.0, 3e7, 900.0, 15.8329783738, 7.187083353, -4607816.4434,
      11241.84997030,
      [2.08761156e-01, 8.52366216e-02, 3.36030542e-03, 6.83364272e-01]),
    (0, 0.3, 0.0, 1e7, 1000.0, 13.7652587429, 10.694657695, -3695601.8559,
      12745.70427270,
      [1.72203251e-01, 2.39617778e-01, 1.81646780e-02, 5.51067861e-01]),
    (0, 0.8, 0.02, 1e6, 1100.0, 11.7167277258, 7.938966492, -2816983.4252,
      15180.24900323,
      [9.58651025e-02, 5.58108941e-01, 1.91779198e-01, 1.12451659e-01]),
    (2, 0.4, 0.0, 1e7, 1200.0, 13.6241635585, 30.355521661, -1965342.7465,
      9898.06555068,
      [1.53643189e-01, 4.01551407e-01, 1.47250373e-01, 2.56404035e-01]),
    (2, 0.3, 0.0, 1e6, 2500.0, 7.7195973594, 39.392587279, 5461975.4667,
      15357.21320531,
      [3.97255682e-05, 7.72156285e-01, 2.11287012e-01, 9.26387767e-04]),
    (0, 0.2, 0.0, 1e5, 500.0, 16.2181194401, 5.385871905, -5492857.6700,
      12219.26624263,
      [1.74745977e-01, 1.79211324e-02, 2.20289367e-06, 8.04388588e-01]),
  ];
  for (fuel, ratio, nitrogen, pressure, temperature, mass, graphite, enthalpy,
    entropy, fractions) in rows
  {
    let state = state_at(&elements(fuel, ratio, nitrogen), temperature,
      pressure, CarbonPhase::GraphiteAllowed);
    assert_close(state.molar_mass, 1.0e-3 * mass, INTERVAL_GAP);
    assert_close(state.composition.graphite_amount, graphite, INTERVAL_GAP);
    assert_close(state.specific_enthalpy, enthalpy, INTERVAL_GAP);
    assert_close(state.specific_entropy, entropy, INTERVAL_GAP);
    for (species, expected) in [Species::Water, Species::Hydrogen,
      Species::CarbonMonoxide, Species::Methane].into_iter().zip(fractions)
    {
      assert_close(state.composition.mole_fractions[species.index()], expected,
        1.0e-6);
    }
  }
}

#[test]
fn humble_s_equilibrium_constants_differ_by_old_heats_of_formation()
{
  // Humble Table 4.3 (p. 164), from NBS Circular 500 of 1952: K_p in
  // atmospheres of H2 + O2/2 = H2O, (H2 + O2)/2 = OH, H2/2 = H, O2/2 = O.
  // The constants of OH and O differ from NASA's by the factor of a heat of
  // formation 4.82 kJ/mol higher and 1.65 kJ/mol lower; with that removed
  // they agree to 1 %. H needs no change. Steam is off by up to 11 %.
  let table = ThermodynamicTable::<f64>::new();
  let atmosphere = 1.01325_f64;
  for (temperature, steam, hydroxyl, hydrogen, oxygen) in [
    (2000.0, 3.3931e3, 4.7664e-1, 1.6233e-3, 7.3350e-4),
    (2500.0, 1.6127e2, 7.6648e-1, 2.5090e-2, 1.5574e-2),
    (3000.0, 2.0999e1, 1.0478, 1.5762e-1, 1.2010e-1),
    (3500.0, 4.9295, 1.3046, 5.8993e-1, 5.1807e-1),
    (4000.0, 1.6623, 1.5315, 1.5933, 1.5528),
    (5000.0, 3.5465e-1, 1.9067, 6.4506, 7.2395)]
  {
    let basis = TemperatureBasis::new(temperature);
    let potential = |species: Species|
      table.standard_state(species.index(), &basis).chemical_potential();
    let h2 = potential(Species::Hydrogen);
    let o2 = potential(Species::Oxygen);
    let shift = |heat: f64|
      (-heat / (UNIVERSAL_GAS_CONSTANT * temperature)).exp();
    let found = (h2 + o2 / 2.0 - potential(Species::Water)).exp()
      * atmosphere.sqrt();
    assert_close(found, steam, 0.11);
    let found = ((h2 + o2) / 2.0 - potential(Species::Hydroxyl)).exp();
    assert_close(found * shift(4820.0), hydroxyl, 0.01);
    let found = (h2 / 2.0 - potential(Species::HydrogenAtom)).exp()
      / atmosphere.sqrt();
    assert_close(found, hydrogen, 0.01);
    let found = (o2 / 2.0 - potential(Species::OxygenAtom)).exp()
      / atmosphere.sqrt();
    assert_close(found * shift(-1650.0), oxygen, 0.01);
  }
}

#[test]
fn agrees_with_sutton_table_5_5_once_its_methane_rows_are_exchanged()
{
  // Sutton 9e Table 5-5: 1000 psia to 14.7 psia, ideal gas, c* in m/s and
  // I_s in s. The table prints O/F 3.20 beside the frozen and 3.00 beside the
  // shifting values of methane. For every other propellant frozen flow has its
  // optimum at the lower O/F, and the printed M = 20.3 and T = 3526 K belong
  // to 3.00 and 3.20. So the two ratios are exchanged here.
  let shifting = ExpansionChemistry::Shifting;
  let frozen = ExpansionChemistry::FrozenFromChamber;
  let ambient = 14.7 * POUND_PER_SQUARE_INCH;
  for (fuel, chemistry, ratio, velocity, impulse) in [
    (Stream::liquid_methane(), frozen, 3.00, 1835.0, 296.0),
    (Stream::liquid_methane(), shifting, 3.20, 1853.0, 311.0),
    (Stream::liquid_hydrogen(), frozen, 3.40, 2428.0, 386.0),
    (Stream::liquid_hydrogen(), shifting, 4.02, 2432.0, 389.5),
    (Stream::rp_1(), frozen, 2.24, 1774.0, 285.4),
    (Stream::rp_1(), shifting, 2.56, 1800.0, 300.0)]
  {
    let found = perform(fuel, ratio, 1000.0 * POUND_PER_SQUARE_INCH,
      NozzleExit::Pressure(ambient), chemistry);
    assert_close(found.characteristic_velocity, velocity, 0.007);
    assert_close(found.specific_impulse(ambient), impulse, 0.007);
  }
}

#[test]
fn closed_cycle_engines_deliver_a_little_less_than_shifting_flow()
{
  // Sutton 9e Table 11-2: vacuum impulse, chamber pressure, O/F, area ratio of
  // the two staged-combustion engines and the expander engine RL 10A-3. All
  // propellant passes their throats, so the ideal nozzle bounds them. The
  // Shuttle engine beats frozen flow: its exhaust does recombine.
  let hydrogen = Stream::liquid_hydrogen();
  for (delivered, bar, ratio, area_ratio) in [(452.5, 196.0, 6.0, 68.8),
    (445.6, 122.0, 6.0, 52.0), (444.4, 32.75, 5.0, 61.0)]
  {
    let ideal = |chemistry| perform(hydrogen, ratio, bar * 1.0e5,
      NozzleExit::AreaRatio(area_ratio), chemistry).vacuum_specific_impulse();
    let efficiency = delivered / ideal(ExpansionChemistry::Shifting);
    assert!(efficiency > 0.95 && efficiency < 0.985, "{efficiency}");
    assert!(delivered > 0.999 * ideal(ExpansionChemistry::FrozenFromChamber));
  }
}

#[test]
fn hydrogen_rich_gas_is_near_sutton_table_5_10()
{
  // Sutton 9e Table 5-10: LOX/LH2 gas generators at 1000 psia reach 900, 1050
  // and 1200 K at O/F 0.919, 1.065 and 1.208, with k = 1.370, 1.357, 1.338.
  // The first agrees to 0.3 %. The table then climbs 13 % faster than the
  // enthalpy balance, so its last temperature lies 3 % above this one.
  for (ratio, temperature, exponent) in
    [(0.919, 900.0, 1.370), (1.065, 1050.0, 1.357), (1.208, 1200.0, 1.338)]
  {
    let chamber = perform(Stream::liquid_hydrogen(), ratio,
      1000.0 * POUND_PER_SQUARE_INCH, NozzleExit::AreaRatio(2.0),
      ExpansionChemistry::Shifting).chamber;
    assert_close(chamber.temperature, temperature, 0.031);
    assert_close(chamber.isentropic_exponent, exponent, 0.004);
  }
}

#[test]
fn the_effective_gamma_reproduces_the_thrust_and_misses_the_exit_pressure()
{
  // Both halves of the claim in the note's section 7, with its numbers.
  for (fuel, ratio, pressure, area_ratio, gamma, excess) in [
    (Stream::liquid_methane(), 3.6, 3.0e7, 40.0, 1.1308, 0.051),
    (Stream::liquid_methane(), 3.6, 3.0e7, 150.0, 1.1366, 0.11),
    (Stream::liquid_hydrogen(), 6.0, 2.064e7, 69.0, 1.1786, 0.11),
    (Stream::rp_1(), 2.36, 9.7e6, 16.0, 1.1684, 0.05)]
  {
    let real = perform(fuel, ratio, pressure, NozzleExit::AreaRatio(area_ratio),
      ExpansionChemistry::Shifting);
    let found = heat_capacity_ratio_for_thrust(
      real.vacuum_thrust_coefficient(), area_ratio);
    assert!((found - gamma).abs() < 1.0e-4, "{found}");
    assert_close(constant_gamma_vacuum_thrust_coefficient(found, area_ratio),
      real.vacuum_thrust_coefficient(), 1.0e-12);
    let ratio = constant_gamma_pressure_ratio(found, area_ratio) * pressure
      / real.exit.state.pressure;
    assert!((ratio - 1.0 - excess).abs() < 0.006, "{ratio}");
  }
}
