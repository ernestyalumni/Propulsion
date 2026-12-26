//! Comparison with numbers that this module does not contain: CoolProp, NASA's
//! CEA, and the errors that section 13 of the note states for the cubic.

use super::helmholtz_fluid::HelmholtzFluid;
use super::residual_helmholtz::ResidualHelmholtz;
use super::substances::*;
use super::{Phase, Propellant, PropellantError};

/// K, Pa, kg/m^3, J/kg, J/(kg K) three times, m/s, Pa s, W/(m K): temperature,
/// pressure, density, enthalpy, entropy, c_v, c_p, speed of sound, viscosity,
/// conductivity.
type Row = (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64);

/// K, Pa, kg/m^3 twice, J/kg: temperature, pressure, density of the liquid and
/// of the vapor, latent heat.
type SaturationRow = (f64, f64, f64, f64, f64);

// CoolProp 8.1.0, AbstractState("HEOS", name) with PT_INPUTS, or QT_INPUTS for
// the saturation line. Enthalpy and entropy are less those of the ideal gas at
// 298.15 K and 101 325 Pa. The rows are tank, pump discharge, coolant and
// ullage states.

/// HEOS::Oxygen
const OXYGEN: [Row; 8] = [
  (66.7, 6.0e5, 1.25280752517e3, -4.43856047259e5, -3.97502223244e3,
    1.03605311256e3, 1.67652575555e3, 1.09206600784e3, 4.27604574648e-4,
    1.84685068657e-1),
  (90.0, 3.0e5, 1.14255022467e3, -4.04841307894e5, -3.470276741e3,
    9.29983417057e2, 1.6978249217e3, 9.0686780413e2, 1.96042254887e-4,
    1.51198720708e-1),
  (87.8, 8.0e7, 1.26869869569e3, -3.61270013996e5, -3.71963481135e3,
    1.04513429447e3, 1.56134347018e3, 1.18428883366e3, 3.71619724875e-4,
    1.98218278938e-1),
  (130.0, 3.0e7, 1.03417530871e3, -3.23896561212e5, -2.97578962246e3,
    8.65536832086e2, 1.6163812321e3, 7.95414615529e2, 1.20011389675e-4,
    1.25886123634e-1),
  (160.0, 6.0e6, 3.89102138454e2, -2.21985778674e5, -2.11458012397e3,
    1.04229399366e3, 1.29939493165e4, 1.84178144551e2, 2.26583445641e-5,
    4.63589677104e-2),
  (150.0, 5.0e5, 1.33222163502e1, -1.39382015214e5, -1.05997164392e3,
    6.62635358988e2, 9.63326504892e2, 2.29095019318e2, 1.14688795419e-5,
    1.41672000101e-2),
  (400.0, 5.0e5, 4.81111844993, 9.38836707174e4, -1.43769182465e2,
    6.81647449603e2, 9.44781192248e2, 3.7952149542e2, 2.5913073646e-5,
    3.41632676248e-2),
  (300.0, 2.0e7, 2.70330492596e2, -4.12740645098e4, -1.48707446224e3,
    6.97666011304e2, 1.23205537355e3, 3.69142028773e2, 2.71249114364e-5,
    3.80671591429e-2),
];

const OXYGEN_SATURATION: [SaturationRow; 3] = [
  (54.361, 1.46277647019e2, 1.30607680645e3, 1.03581129991e-2, 2.42721882941e5),
  (104.0, 3.50618199809e5, 1.06931709134e3, 1.40773089391e1, 1.97755922657e5),
  (150.0, 4.21860545509e6, 6.75482113182e2, 2.14936229785e2, 7.9232552622e4),
];

/// HEOS::Methane
const METHANE: [Row; 11] = [
  (95.0, 6.0e5, 4.46112680534e2, -9.67286071263e5, -7.2342273896e3,
    2.14268985212e3, 3.38060939426e3, 1.50332244951e3, 1.79674847923e-4,
    2.06516996523e-1),
  (111.0, 3.0e5, 4.23517597008e2, -9.12972931322e5, -6.69933746563e3,
    2.06008066291e3, 3.47393002206e3, 1.34670015974e3, 1.18782393851e-4,
    1.84934538026e-1),
  (125.8, 8.0e7, 4.58030619404e2, -7.3749498118e5, -6.73993069784e3,
    2.16504194063e3, 3.15106567136e3, 1.75426692961e3, 1.81085608913e-4,
    2.38317889668e-1),
  (180.0, 6.0e7, 3.96355769637e2, -5.984242003e5, -5.51346140756e3,
    1.96849757321e3, 3.15874323523e3, 1.37278173087e3, 7.85366509962e-5,
    1.69873406861e-1),
  (200.0, 6.0e6, 1.63846905675e2, -4.63967193627e5, -3.99741430649e3,
    2.20759161016e3, 1.9192220029e4, 2.93159987226e2, 1.60251585613e-5,
    6.63120395789e-2),
  (250.0, 3.5e7, 2.85298763884e2, -3.92470754976e5, -4.21505128166e3,
    1.84628907541e3, 3.4661619214e3, 8.32739957722e2, 3.45777728742e-5,
    9.73809193544e-2),
  (300.0, 5.0e6, 3.49717136326e1, -4.55068831943e4, -2.12940985771e3,
    1.76163527477e3, 2.5702629097e3, 4.39254742383e2, 1.20543216161e-5,
    3.83212608146e-2),
  (600.0, 4.0e7, 1.12590640806e2, 7.72703997665e5, -1.37484011272e3,
    2.79679340722e3, 3.55852291576e3, 7.41599168879e2, 2.37201148189e-5,
    1.05120368466e-1),
  (900.0, 3.0e7, 5.84985971857e1, 1.95907644009e6, 3.84945197204e2,
    3.75444776138e3, 4.35813232913e3, 8.12548837467e2, 2.71564344474e-5,
    1.62512668631e-1),
  (200.0, 5.0e5, 4.9837297448, -2.2022152322e5, -1.7142060871e3,
    1.59060635839e3, 2.17978705835e3, 3.64666959786e2, 7.73924916414e-6,
    2.22421884835e-2),
  (400.0, 5.0e5, 2.41742636715, 2.38399383344e5, -1.39355915628e2,
    2.01503004812e3, 2.54514244006e3, 5.10542313237e2, 1.42120569222e-5,
    5.01947613939e-2),
];

const METHANE_SATURATION: [SaturationRow; 3] = [
  (90.6941, 1.16960641151e4, 4.51475110636e2, 2.50744019765e-1,
    5.44262810893e5),
  (141.0, 6.74981779663e5, 3.75059275673e2, 1.06680077562e1, 4.42166908743e5),
  (184.8, 3.83720565884e6, 2.52559271056e2, 7.94638298664e1, 1.94639469548e5),
];

/// HEOS::ParaHydrogen
const PARAHYDROGEN: [Row; 7] = [
  (20.3, 3.0e5, 7.10673194418e1, -4.42573290768e6, -5.67338375957e4,
    5.66285184841e3, 9.6474803655e3, 1.12104556202e3, 1.36777384489e-5,
    1.01118175122e-1),
  (69.0, 8.0e7, 8.66838442716e1, -3.19233494753e6, -5.09375358336e4,
    8.23663330354e3, 1.16468508845e4, 2.19303917182e3, 1.91636441809e-5,
    4.97837811074e-1),
  (40.0, 3.0e7, 7.9572212782e1, -3.94976692436e6, -5.38754446809e4,
    6.87720328343e3, 1.03031969139e4, 1.70098070468e3, 1.62768659173e-5,
    2.08315998683e-1),
  (35.0, 1.5e6, 2.05040483824e1, -4.02195798172e6, -4.40641025059e4,
    7.73360370005e3, 5.56624663204e4, 4.14751893229e2, 2.483678848e-6,
    5.39701771702e-2),
  (100.0, 5.0e5, 1.21365493498, -3.08593089467e6, -2.35793165247e4,
    9.29072189597e3, 1.35582164706e4, 7.74996093876e2, 4.14250512103e-6,
    8.12415353771e-2),
  (300.0, 2.0e7, 1.43996152901e1, 1.29454664396e5, -2.18600828168e4,
    1.08761968855e4, 1.52485307926e4, 1.48229290701e3, 9.28225637664e-6,
    2.0842448659e-1),
  (800.0, 2.0e7, 5.77651938091, 7.49235606371e6, -7.38587539338e3,
    1.06293910551e4, 1.47318854401e4, 2.24341002874e3, 1.77139933747e-5,
    3.86277548574e-1),
];

const PARAHYDROGEN_SATURATION: [SaturationRow; 3] = [
  (13.8033, 7.04108675125e3, 7.69770771253e1, 1.25549825236e-1,
    4.50052652252e5),
  (23.0, 2.0983224054e5, 6.74245503491e1, 2.61138575342, 4.27606266278e5),
  (31.9, 1.1037462842e6, 4.64872848533e1, 1.69828137713e1, 1.95839247178e5),
];

fn relative(found: f64, expected: f64) -> f64
{
  found / expected - 1.0
}

/// `caloric` is the tolerance of enthalpy, entropy, heat capacities and speed
/// of sound, `conductive` that of the thermal conductivity.
fn check_reference<R: ResidualHelmholtz<f64>>(
  fluid: &HelmholtzFluid<f64, R>, rows: &[Row],
  saturation_rows: &[SaturationRow], caloric: f64, conductive: f64)
{
  for &(temperature, pressure, density, enthalpy, entropy, isochoric,
    isobaric, sound, viscosity, conductivity) in rows
  {
    let what = format!("{temperature} K {pressure} Pa");
    let state = fluid.state(temperature, pressure).unwrap();
    assert!(relative(state.density, density).abs() < 1.0e-10, "{what}");
    assert!((state.specific_enthalpy - enthalpy).abs()
      < caloric * isobaric * temperature, "{what}");
    assert!((state.specific_entropy - entropy).abs()
      < caloric * isobaric, "{what}");
    assert!(relative(state.isochoric_heat_capacity, isochoric).abs()
      < caloric, "{what}");
    assert!(relative(state.isobaric_heat_capacity, isobaric).abs()
      < caloric, "{what}");
    assert!(relative(state.speed_of_sound, sound).abs() < caloric, "{what}");
    let transport = fluid.transport_properties(&state);
    // CoolProp rounds the critical temperature in methane's viscosity to
    // 190.56 K, which is 2e-5 in the liquid
    assert!(relative(transport.dynamic_viscosity, viscosity).abs() < 3.0e-5,
      "{what} {}", transport.dynamic_viscosity);
    assert!(relative(transport.thermal_conductivity, conductivity).abs()
      < conductive, "{what} {}", transport.thermal_conductivity);
  }
  for &(temperature, pressure, liquid, vapor, latent_heat) in saturation_rows
  {
    let found = fluid.saturation_at_temperature(temperature).unwrap();
    assert!(relative(found.pressure, pressure).abs() < 1.0e-9);
    assert!(relative(found.liquid.density, liquid).abs() < 1.0e-9);
    assert!(relative(found.vapor.density, vapor).abs() < 1.0e-9);
    assert!(relative(found.latent_heat(), latent_heat).abs() < 1.0e-9);
  }
}

#[test]
fn reference_fluids_agree_with_coolprop()
{
  // CoolProp writes the ideal gas of oxygen in other terms than the paper does
  check_reference(
    &oxygen().unwrap(), &OXYGEN, &OXYGEN_SATURATION, 5.0e-6, 1.0e-4);
  // In the critical enhancement of methane CoolProp has the viscosity of
  // Friend et al. 1989, and this module that of 2025.
  check_reference(
    &methane().unwrap(), &METHANE, &METHANE_SATURATION, 1.0e-10, 6.0e-3);
  check_reference(
    &parahydrogen().unwrap(), &PARAHYDROGEN, &PARAHYDROGEN_SATURATION,
    1.0e-10, 1.0e-4);
}

/// The ranges of section 13 in percent: density, c_p, speed of sound.
fn check_cubic<R: ResidualHelmholtz<f64>>(
  fluid: &HelmholtzFluid<f64, R>, rows: &[Row], ranges: &[[(f64, f64); 3]])
{
  assert_eq!(rows.len(), ranges.len());
  for (row, ranges) in rows.iter().zip(ranges)
  {
    let state = fluid.state(row.0, row.1).unwrap();
    let errors = [
      relative(state.density, row.2),
      relative(state.isobaric_heat_capacity, row.6),
      relative(state.speed_of_sound, row.7),
    ];
    for (error, &(lowest, highest)) in errors.iter().zip(ranges)
    {
      let percent = 100.0 * error;
      assert!(percent > lowest - 0.05 && percent < highest + 0.05,
        "{} K {} Pa: {percent}", row.0, row.1);
    }
  }
}

#[test]
fn the_cubic_is_as_wrong_as_the_note_says()
{
  let tank = [(-2.5, 0.2), (-7.9, 4.4), (-12.8, 33.5)];
  let pump = [(-4.4, 0.9), (-10.6, 7.2), (-11.6, 49.2)];
  let ullage = [(-0.2, 0.7), (-11.8, 0.2), (-0.4, 0.2)];
  let near_critical = [(-13.7, 2.7), (-48.5, 16.1), (-8.4, 42.5)];
  let warm = [(-3.8, 1.7), (-7.0, 1.0), (-6.9, 4.5)];
  check_cubic(&cubic_oxygen().unwrap(), &OXYGEN, &[
    tank, tank, pump, pump, near_critical, ullage, ullage, warm]);

  let tank = [(-1.4, 0.0), (-1.3, 6.3), (-11.9, 11.2)];
  let pump = [(-2.7, 0.5), (-4.4, 6.1), (-10.8, 29.6)];
  let near_critical = [(-13.0, 2.6), (-39.1, 19.1), (-10.6, 31.6)];
  let warm = [(-4.9, 0.9), (-5.9, 4.0), (-9.9, 6.7)];
  let hot = [(-2.3, 1.0), (-2.9, 0.8), (-4.9, 2.0)];
  let ullage = [(-0.4, 0.7), (-12.0, 0.2), (-0.5, 0.1)];
  check_cubic(&cubic_methane().unwrap(), &METHANE, &[
    tank, tank, pump, pump, near_critical, warm, hot, hot, hot, ullage,
    ullage]);

  let tank = [(-8.9, 2.6), (28.3, 81.1), (0.9, 71.4)];
  let pump = [(-16.8, -0.5), (-8.2, 70.1), (3.7, 116.8)];
  let channel = [(-9.6, 2.2), (-11.8, 14.3), (-0.5, 38.9)];
  let near_critical = [(-12.6, 3.9), (-57.1, 15.0), (-1.4, 21.1)];
  let ullage = [(-0.8, 2.5), (-28.6, 0.1), (-1.5, 2.5)];
  check_cubic(&cubic_parahydrogen().unwrap(), &PARAHYDROGEN, &[
    tank, pump, channel, near_critical, ullage, channel, channel]);
}

/// NASA CEA, `thermo.inp` of 2025, assigns enthalpies to the liquids at their
/// boiling points, J/mol. The heat of formation is that of the ideal gas at
/// 298.15 K; for parahydrogen it is what rotational levels J(J + 1) 85.4 K
/// give for the difference to the element, normal hydrogen.
#[test]
fn enthalpies_agree_with_those_of_nasa_cea()
{
  let check = |found: f64, assigned: f64| assert!(
    (found - assigned).abs() < 35.0, "{found} instead of {assigned}");
  // the boiling liquid at one standard atmosphere
  let enthalpy = |fluid: &ReferenceFluid<f64>| fluid
    .saturation_at_pressure(101_325.0).unwrap().liquid.specific_enthalpy
    * fluid.molar_mass();
  check(enthalpy(&oxygen().unwrap()), -12_979.0);
  check(-74_600.0 + enthalpy(&methane().unwrap()), -89_233.0);
  check(-55.0 + enthalpy(&parahydrogen().unwrap()), -9_012.0);
}

/// Sutton Table 7-1 and Humble Table B.1: boiling point in K and density there
/// in kg/m^3.
#[test]
fn boiling_points_and_densities_agree_with_the_books()
{
  for (fluid, boiling, density) in [
    (oxygen::<f64>().unwrap(), 90.2, 1140.0),
    (methane().unwrap(), 111.6, 424.0),
    (parahydrogen().unwrap(), 20.3, 71.0),
  ]
  {
    let saturation = fluid.saturation_at_pressure(101_325.0).unwrap();
    assert!((saturation.temperature - boiling).abs() < 0.1);
    assert!(relative(saturation.liquid.density, density).abs() < 5.0e-3);
  }
}

/// The constants that the cubic takes from the reference equation.
#[test]
fn the_cubic_constants_follow_from_the_reference_equations()
{
  fn check(reference: ReferenceFluid<f64>, cubic: CubicFluid<f64>)
  {
    let residual = reference.residual();
    let seven_tenths = reference
      .vapor_pressure(0.7 * residual.critical_temperature()).unwrap();
    let acentric =
      -(seven_tenths / residual.critical_pressure()).log10() - 1.0;
    assert!((acentric - cubic.residual().acentric_factor()).abs() < 1.0e-8);
    // the density that the translation was made for
    let boiling = reference.saturation_at_pressure(101_325.0).unwrap();
    let pressure = 101_325.0 * (1.0 + 1.0e-9);
    let temperature = boiling.temperature;
    let roots =
      cubic.residual().compressibility_roots(temperature, pressure);
    let density = pressure * cubic.molar_mass()
      / (roots[0] * cubic.residual().gas_constant() * temperature);
    assert!(relative(density, boiling.liquid.density).abs() < 1.0e-7);
  }
  check(oxygen().unwrap(), cubic_oxygen().unwrap());
  check(methane().unwrap(), cubic_methane().unwrap());
  check(parahydrogen().unwrap(), cubic_parahydrogen().unwrap());
}

#[test]
fn liquids_freeze_under_pressure()
{
  // CoolProp 8.1.0, melting_line(iP, iT, T): K, Pa. For methane it has a
  // newer equation than the one of Setzmann and Wagner that is used here.
  for (fluid, temperature, pressure, tolerance) in [
    (oxygen::<f64>().unwrap(), 55.361, 8.775_074_169_88e6, 1.0e-9),
    (methane().unwrap(), 91.6941, 3.920_902_300_24e6, 5.0e-3),
    (methane().unwrap(), 105.6941, 6.174_359_145_48e7, 7.0e-3),
    (parahydrogen().unwrap(), 14.8033, 3.127_367_175_4e6, 1.0e-9),
    (parahydrogen().unwrap(), 23.8033, 4.028_532_866_43e7, 1.0e-9),
  ]
  {
    let melting = fluid.melting_pressure(temperature);
    assert!(relative(melting, pressure).abs() < tolerance,
      "{temperature} {melting}");
    let below = fluid.state(temperature, 0.999 * melting).unwrap();
    assert_eq!(below.phase, Phase::Liquid);
    assert_eq!(
      fluid.state(temperature, 1.001 * melting),
      Err(PropellantError::Solid {
        temperature,
        pressure: 1.001 * melting,
        melting_pressure: melting,
      }));
  }
  // Watson, Eq. 24 of Stewart et al. 1991 with T in the last term restored: an
  // independent melting line of oxygen, 58 K
  let distance: f64 = 58.0 / 54.361 - 1.0;
  let sum: f64 = [-32.463_539, 142.780_11, -147.023_41, 52.001_290].iter()
    .zip(1..).map(|(factor, step)| factor
      * distance.powf(step as f64 / 16.0)).sum();
  let melting = oxygen::<f64>().unwrap().melting_pressure(58.0);
  assert!((melting - 146.0 * sum.exp()).abs() < 1.0e4, "{melting}");
}

#[test]
fn states_outside_the_range_are_refused()
{
  let fluid = oxygen::<f64>().unwrap();
  let bad = f64::NAN;
  for (temperature, pressure) in [
    (54.0, 1.0e5), (1000.1, 1.0e5), (bad, 1.0e5), (-90.0, 1.0e5),
    (f64::INFINITY, 1.0e5)]
  {
    assert!(matches!(
      fluid.state(temperature, pressure),
      Err(PropellantError::TemperatureOutOfRange { .. })));
  }
  for pressure in [0.0, -1.0e5, bad]
  {
    let refused = |result: Result<(), PropellantError<f64>>| assert!(
      matches!(result, Err(PropellantError::InvalidArgument { .. })));
    refused(fluid.state(90.0, pressure).map(|_| ()));
    refused(fluid.state_at_enthalpy(0.0, pressure).map(|_| ()));
    refused(fluid.state_at_entropy(0.0, pressure).map(|_| ()));
    refused(fluid.isentropic_enthalpy(0.0, pressure).map(|_| ()));
    refused(fluid.saturation_at_pressure(pressure).map(|_| ()));
  }
  assert_eq!(
    fluid.state(300.0, 8.1e7),
    Err(PropellantError::PressureOutOfRange {
      pressure: 8.1e7, highest: 8.0e7 }));
  for target in [1.0e9, -1.0e9, bad]
  {
    assert!(matches!(
      fluid.state_at_enthalpy(target, 1.0e6),
      Err(PropellantError::OutOfReach { .. })));
  }
  for temperature in [54.0, 154.58, 200.0, bad]
  {
    assert!(fluid.vapor_pressure(temperature).is_err());
    assert!(fluid.saturation_at_temperature(temperature).is_err());
  }
  // below the triple point and above the critical one
  assert!(fluid.saturation_at_pressure(100.0).is_err());
  assert!(fluid.saturation_at_pressure(5.1e6).is_err());
}

/// The states right below the critical point that belong to no phase, and
/// their neighbors that do.
#[test]
fn only_states_at_the_critical_point_are_left_open()
{
  let fluid = methane::<f64>().unwrap();
  let (critical, pressure) = (190.564, 4.5992e6);
  let between = critical * (1.0 - 2.0e-5);
  let open = pressure * (1.0 - 1.0e-4);
  assert!(matches!(
    fluid.state(between, open),
    Err(PropellantError::NearCriticalPoint { .. })));
  assert_eq!(fluid.state(between, 1.0e5).unwrap().phase, Phase::Vapor);
  assert_eq!(fluid.state(between, 4.7e6).unwrap().phase, Phase::Liquid);
  assert_eq!(
    fluid.state(critical, open).unwrap().phase, Phase::Supercritical);
  // The boiling point at this pressure is not known, but a colder liquid and
  // a warmer gas are found all the same.
  assert!(matches!(
    fluid.saturation_at_pressure(open),
    Err(PropellantError::NearCriticalPoint { .. })));
  for temperature in [150.0, 190.0, 191.0, 400.0]
  {
    let state = fluid.state(temperature, open).unwrap();
    let found = fluid
      .state_at_enthalpy(state.specific_enthalpy, open).unwrap()
      .single_phase().unwrap();
    assert!((found.temperature - temperature).abs() < 1.0e-7);
    assert_eq!(found.phase, state.phase);
  }
  let liquid = fluid.state(190.5, open).unwrap().specific_enthalpy;
  let gas = fluid.state(190.6, open).unwrap().specific_enthalpy;
  assert!(matches!(
    fluid.state_at_enthalpy(0.5 * (liquid + gas), open),
    Err(PropellantError::NearCriticalPoint { .. })));
}

/// The fitted equation of oxygen has its own critical point, a little above the
/// published one. On an isobar between the two the enthalpy still jumps, and no
/// state has a value inside the jump.
#[test]
fn an_enthalpy_inside_a_jump_is_refused()
{
  let fluid = oxygen::<f64>().unwrap();
  let pressure = 5.0430e6 * (1.0 + 1.0e-6);
  let below = fluid.state(154.58, pressure).unwrap();
  let above = fluid.state(154.583, pressure).unwrap();
  let unit = 259.84 * 154.58;
  assert!(above.specific_enthalpy - below.specific_enthalpy > 0.15 * unit);
  let mut refused = 0;
  for step in 1..40
  {
    let share = step as f64 / 40.0;
    let between = |low: f64, high: f64| low + share * (high - low);
    let enthalpy = between(below.specific_enthalpy, above.specific_enthalpy);
    let entropy = between(below.specific_entropy, above.specific_entropy);
    match fluid.state_at_enthalpy(enthalpy, pressure)
    {
      Ok(found) => assert!((found.specific_enthalpy() - enthalpy).abs()
        < 1.0e-4 * unit),
      Err(PropellantError::NearCriticalPoint { .. }) => refused += 1,
      Err(error) => panic!("{error:?}"),
    }
    match fluid.state_at_entropy(entropy, pressure)
    {
      Ok(found) => assert!((found.specific_entropy() - entropy).abs()
        < 1.0e-4 * 259.84),
      Err(PropellantError::NearCriticalPoint { .. }) => refused += 1,
      Err(error) => panic!("{error:?}"),
    }
  }
  assert!(refused > 40, "{refused}");
}

/// Next to the critical point c_p is up to 1e5 R, so that rounding shows in the
/// enthalpy of a temperature. A state that exists is found all the same.
#[test]
fn an_enthalpy_next_to_the_critical_point_is_found()
{
  fn check<R: ResidualHelmholtz<f64>>(
    fluid: &HelmholtzFluid<f64, R>, pressure_ratio: f64)
  {
    let critical = fluid.residual().critical_temperature();
    let pressure = pressure_ratio * fluid.residual().critical_pressure();
    for distance in [-1.0e-3, -1.0e-5, -1.0e-6, 0.0, 1.0e-6, 1.0e-5, 1.0e-3]
    {
      let state = fluid.state(critical * (1.0 + distance), pressure).unwrap();
      for found in [
        fluid.state_at_enthalpy(state.specific_enthalpy, pressure).unwrap(),
        fluid.state_at_entropy(state.specific_entropy, pressure).unwrap(),
      ]
      {
        assert!((found.temperature() / state.temperature - 1.0).abs()
          < 1.0e-10);
        assert!(relative(found.density(), state.density).abs() < 1.0e-4);
      }
    }
  }
  // above the window in which the equation of oxygen still jumps
  check(&oxygen().unwrap(), 1.001);
  check(&methane().unwrap(), 1.0 + 1.0e-7);
  check(&parahydrogen().unwrap(), 1.0 + 1.0e-7);
  check(&cubic_oxygen().unwrap(), 1.0 + 1.0e-7);
  check(&cubic_methane().unwrap(), 1.0 + 1.0e-7);
  check(&cubic_parahydrogen().unwrap(), 1.0 + 1.0e-7);
}

#[test]
fn single_precision_keeps_five_digits()
{
  fn check<R, S>(
    single: HelmholtzFluid<f32, S>, double: HelmholtzFluid<f64, R>)
  where
    R: ResidualHelmholtz<f64>,
    S: ResidualHelmholtz<f32>,
  {
    let critical = double.residual().critical_temperature();
    for (temperature, pressure) in [
      (300.0, 5.0e6), (600.0, 4.0e7), (200.0, 5.0e5),
      (0.6 * critical, 1.0e6), (0.95 * critical, 4.0e7)]
    {
      let found = single.state(temperature as f32, pressure as f32).unwrap();
      let expected = double.state(temperature, pressure).unwrap();
      assert!(relative(found.density as f64, expected.density).abs() < 1.0e-5);
      assert!(relative(
        found.isobaric_heat_capacity as f64,
        expected.isobaric_heat_capacity).abs() < 1.0e-4);
    }
    // Every cold liquid: its root of the cubic is so small that rounding in
    // single precision is a large part of it.
    let lowest = double.limits().lowest_temperature;
    for step in 0..400
    {
      let temperature =
        lowest + (0.95 * critical - lowest) * (0.02 + step as f64 / 408.2);
      let pressure = 1.0e6 + 1.0e4 * (step % 7) as f64;
      if let Ok(expected) = double.state(temperature, pressure)
      {
        let found = single.state(temperature as f32, pressure as f32).unwrap();
        assert!(relative(found.density as f64, expected.density).abs()
          < 2.0e-5, "{temperature} K {} {}", found.density, expected.density);
      }
    }
    // the boiling point carries fewer digits
    let found = single.saturation_at_pressure(3.0e5).unwrap();
    let expected = double.saturation_at_pressure(3.0e5).unwrap();
    assert!(relative(found.temperature as f64, expected.temperature).abs()
      < 1.0e-4);
  }
  check(oxygen().unwrap(), oxygen().unwrap());
  check(methane().unwrap(), methane().unwrap());
  check(parahydrogen().unwrap(), parahydrogen().unwrap());
  check(cubic_oxygen().unwrap(), cubic_oxygen().unwrap());
  check(cubic_methane().unwrap(), cubic_methane().unwrap());
  check(cubic_parahydrogen().unwrap(), cubic_parahydrogen().unwrap());
}
