//! A sized thrust chamber from its requirements: throat, chamber, injector
//! holes, pressures from the manifolds to the nozzle, stay time and shell
//! thickness (note, §11).
//!
//! Every step is in closed form except the Mach number at the nozzle entrance.
//! The face pressure balances the momentum the jets bring in, which a gas-gas
//! injector cannot neglect.
//! C++ twin: `Propulsion/LiquidRocketEngine/ThrustChamber/ChamberDesign.h`.

use cosmos_numerical::field::RealField;

use super::chamber_geometry::{
  stay_time, throat_area_for_thrust, ChamberGeometry,
};
use super::finite_contraction::{
  injector_face_pressure, nozzle_entrance_state, NozzleEntranceState,
};
use super::orifice::{InjectedFluid, OrificeGroup, OrificePattern};
use super::wall_stress::shell_thickness;
use super::{above_one, inclination_from_axis, positive, ThrustChamberError};

/// What one propellant asks of the injector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InjectorRequirement<T: RealField>
{
  /// State in the manifold.
  pub fluid: InjectedFluid<T>,
  /// (p_manifold - p_face) / p_face. Practice is 0.05 to 0.3 (note, §5.3).
  pub stiffness_ratio: T,
  /// The holes to drill.
  pub pattern: OrificePattern<T>,
  /// Angle of the jets from the chamber axis, [0, pi/2) rad.
  pub jet_inclination: T,
}

/// Everything the design needs. Nothing has a default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrustChamberRequirements<T: RealField>
{
  /// N.
  pub thrust: T,
  /// Stagnation pressure at the nozzle entrance, Pa.
  pub chamber_pressure: T,
  /// F / (p_c A_t) at the ambient pressure of `thrust`.
  pub thrust_coefficient: T,
  /// Delivered c*, m/s.
  pub characteristic_velocity: T,
  /// Of the burnt gas, constant from the chamber to the throat.
  pub heat_capacity_ratio: T,
  /// Mass flow of the oxidizer injector over that of the fuel injector. In a
  /// full-flow engine these are the two turbine exhausts, and the ratio is not
  /// the engine's oxidizer-to-fuel ratio.
  pub mixture_ratio: T,
  /// L* = V_c / A_t, m.
  pub characteristic_length: T,
  /// A_c / A_t.
  pub contraction_ratio: T,
  /// Of the cone before the throat, rad.
  pub convergent_half_angle: T,
  /// For the shell, factors of safety included, Pa.
  pub allowable_hoop_stress: T,
  /// The oxidizer, or the oxidizer-rich stream.
  pub oxidizer: InjectorRequirement<T>,
  /// The fuel, or the fuel-rich stream.
  pub fuel: InjectorRequirement<T>,
}

/// One propellant's side of the injector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InjectorSide<T: RealField>
{
  /// kg/s.
  pub mass_flow: T,
  /// Pa.
  pub manifold_pressure: T,
  /// Manifold minus face, Pa.
  pub pressure_drop: T,
  /// m/s.
  pub jet_velocity: T,
  /// The holes, whose areas add up to what `mass_flow` needs.
  pub orifices: OrificeGroup<T>,
}

/// The sized chamber.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrustChamberDesign<T: RealField>
{
  /// Of both propellants, kg/s.
  pub mass_flow: T,
  /// Throat, cylinder and cone.
  pub geometry: ChamberGeometry<T>,
  /// The burnt gas where the cylinder ends.
  pub nozzle_entrance: NozzleEntranceState<T>,
  /// Static pressure at the injector face, Pa.
  pub injector_face_pressure: T,
  /// Burnt gas in the chamber over the flow through it, s.
  pub stay_time: T,
  /// Of a shell that carries the impulse at the nozzle entrance, the upper
  /// bound of the static pressure in the chamber, against no pressure outside,
  /// m.
  pub shell_thickness: T,
  /// The oxidizer's part of the injector.
  pub oxidizer: InjectorSide<T>,
  /// The fuel's part of the injector.
  pub fuel: InjectorSide<T>,
}

/// Size a thrust chamber. All flow enters through the injector face.
pub fn design_thrust_chamber<T: RealField>(
  requirements: &ThrustChamberRequirements<T>)
  -> Result<ThrustChamberDesign<T>, ThrustChamberError>
{
  let one = T::one();
  let chamber_pressure = requirements.chamber_pressure;
  let characteristic_velocity = positive(
    requirements.characteristic_velocity,
    ThrustChamberError::NonPositiveCharacteristicVelocity)?;
  let heat_capacity_ratio = above_one(requirements.heat_capacity_ratio)?;
  let mixture_ratio = positive(
    requirements.mixture_ratio, ThrustChamberError::NonPositiveMixtureRatio)?;
  let allowable_stress = positive(
    requirements.allowable_hoop_stress,
    ThrustChamberError::NonPositiveAllowableStress)?;
  validate_injector(&requirements.oxidizer)?;
  validate_injector(&requirements.fuel)?;

  let throat_area = throat_area_for_thrust(
    requirements.thrust, requirements.thrust_coefficient, chamber_pressure)?;
  let mass_flow = chamber_pressure * throat_area / characteristic_velocity;
  let fuel_flow = mass_flow / (one + mixture_ratio);
  let oxidizer_flow = fuel_flow * mixture_ratio;

  let geometry = ChamberGeometry::from_characteristic_length(
    throat_area,
    requirements.contraction_ratio,
    requirements.convergent_half_angle,
    requirements.characteristic_length,
  )?;
  let nozzle_entrance = nozzle_entrance_state(
    chamber_pressure,
    characteristic_velocity,
    heat_capacity_ratio,
    requirements.contraction_ratio,
  );

  // Momentum of the jets at the reference face pressure p_c. A gas jet keeps
  // its speed at any other face pressure; a liquid jet's goes with the root.
  let face_area = geometry.chamber_area();
  let mut gas_momentum_flux = T::zero();
  let mut liquid_momentum_coefficient = T::zero();
  for (injector, flow) in
    [(&requirements.oxidizer, oxidizer_flow), (&requirements.fuel, fuel_flow)]
  {
    let momentum_flux = flow
      * jet_velocity_at(injector, chamber_pressure)?
      * injector.jet_inclination.cosine() / face_area;
    match injector.fluid
    {
      InjectedFluid::Gas(_) =>
        gas_momentum_flux = gas_momentum_flux + momentum_flux,
      InjectedFluid::Liquid(_) =>
        liquid_momentum_coefficient = liquid_momentum_coefficient
          + momentum_flux / chamber_pressure.square_root(),
    }
  }
  let face_pressure = injector_face_pressure(
    nozzle_entrance.impulse, gas_momentum_flux, liquid_momentum_coefficient)?;

  let oxidizer =
    size_injector(&requirements.oxidizer, oxidizer_flow, face_pressure)?;
  let fuel = size_injector(&requirements.fuel, fuel_flow, face_pressure)?;
  if !(oxidizer.orifices.total_area() + fuel.orifices.total_area() < face_area)
  {
    return Err(ThrustChamberError::OrificesLargerThanFace);
  }

  Ok(ThrustChamberDesign
  {
    mass_flow,
    geometry,
    nozzle_entrance,
    injector_face_pressure: face_pressure,
    stay_time: stay_time(
      requirements.characteristic_length,
      characteristic_velocity,
      heat_capacity_ratio,
    ),
    shell_thickness: shell_thickness(
      nozzle_entrance.impulse, geometry.chamber_radius(), allowable_stress),
    oxidizer,
    fuel,
  })
}

fn validate_injector<T: RealField>(
  injector: &InjectorRequirement<T>) -> Result<(), ThrustChamberError>
{
  positive(
    injector.stiffness_ratio, ThrustChamberError::NonPositiveStiffnessRatio)?;
  inclination_from_axis(injector.jet_inclination)?;
  Ok(())
}

/// Speed of the jets, m/s, for a face pressure in Pa and the stiffness ratio.
fn jet_velocity_at<T: RealField>(
  injector: &InjectorRequirement<T>,
  face_pressure: T) -> Result<T, ThrustChamberError>
{
  injector.fluid.jet_velocity(
    injector.pattern.discharge_coefficient(),
    face_pressure * (T::one() + injector.stiffness_ratio),
    face_pressure,
  )
}

fn size_injector<T: RealField>(
  injector: &InjectorRequirement<T>,
  mass_flow: T,
  face_pressure: T) -> Result<InjectorSide<T>, ThrustChamberError>
{
  let manifold_pressure = face_pressure * (T::one() + injector.stiffness_ratio);
  let mass_flux = injector.fluid.mass_flux(
    injector.pattern.discharge_coefficient(), manifold_pressure, face_pressure);
  Ok(InjectorSide
  {
    mass_flow,
    manifold_pressure,
    pressure_drop: face_pressure * injector.stiffness_ratio,
    jet_velocity: jet_velocity_at(injector, face_pressure)?,
    orifices: OrificeGroup::for_area(mass_flow / mass_flux, &injector.pattern)?,
  })
}

#[cfg(test)]
mod tests
{
  use super::super::orifice::IncompressibleLiquid;
  use super::super::test_support::assert_close;
  use super::super::wall_stress::mean_hoop_stress;
  use super::*;
  use crate::solid_rocket_motor::combustion_products::{
    CombustionProducts, UNIVERSAL_GAS_CONSTANT_SI,
  };
  use crate::solid_rocket_motor::compressible_flow::{
    forward_restriction_mass_flow,
  };

  fn liquid<T: RealField>(density: f64) -> InjectedFluid<T>
  {
    let density = T::from_f64(density);
    InjectedFluid::Liquid(IncompressibleLiquid::new(density).unwrap())
  }

  fn gas<T: RealField>(
    temperature: f64,
    molar_mass: f64,
    gamma: f64) -> InjectedFluid<T>
  {
    let products = CombustionProducts::with_si_gas_constant(
      T::from_f64(temperature), T::from_f64(molar_mass), T::from_f64(gamma));
    InjectedFluid::Gas(products.unwrap())
  }

  fn injector<T: RealField>(
    fluid: InjectedFluid<T>,
    stiffness: f64,
    coefficient: f64,
    diameter: f64,
    holes: usize,
    degrees: f64) -> InjectorRequirement<T>
  {
    InjectorRequirement
    {
      fluid,
      stiffness_ratio: T::from_f64(stiffness),
      pattern: OrificePattern::new(
        T::from_f64(coefficient), T::from_f64(diameter), holes).unwrap(),
      jet_inclination: T::from_f64(degrees.to_radians()),
    }
  }

  /// Case A of the note: 50 kN, liquid oxygen and kerosene, the thrust,
  /// pressure and flow of Sutton's sample design.
  fn liquid_liquid<T: RealField>() -> ThrustChamberRequirements<T>
  {
    ThrustChamberRequirements
    {
      thrust: T::from_f64(50_000.0),
      chamber_pressure: T::from_f64(4.826e6),
      thrust_coefficient: T::from_f64(1.90),
      characteristic_velocity: T::from_f64(50_000.0 / (1.90 * 15.446)),
      heat_capacity_ratio: T::from_f64(1.24),
      mixture_ratio: T::from_f64(2.30),
      characteristic_length: T::from_f64(1.1),
      contraction_ratio: T::from_f64(4.0),
      convergent_half_angle: T::from_f64(35.88_f64.to_radians()),
      allowable_hoop_stress: T::from_f64(200.0e6),
      oxidizer: injector(liquid(1140.0), 0.2, 0.8, 2.0e-3, 2, 25.0),
      fuel: injector(liquid(810.0), 0.2, 0.8, 1.5e-3, 2, 25.0),
    }
  }

  /// Case B: two gas streams at 30 MPa, 2 MN. Round numbers of the size of a
  /// full-flow engine, not the data of one.
  fn gas_gas<T: RealField>() -> ThrustChamberRequirements<T>
  {
    ThrustChamberRequirements
    {
      thrust: T::from_f64(2.0e6),
      chamber_pressure: T::from_f64(3.0e7),
      thrust_coefficient: T::from_f64(1.85),
      characteristic_velocity: T::from_f64(1800.0),
      heat_capacity_ratio: T::from_f64(1.14),
      mixture_ratio: T::from_f64(2.0),
      characteristic_length: T::from_f64(1.0),
      contraction_ratio: T::from_f64(2.5),
      convergent_half_angle: T::from_f64(30.0_f64.to_radians()),
      allowable_hoop_stress: T::from_f64(400.0e6),
      oxidizer: injector(gas(750.0, 0.032, 1.33), 0.15, 0.85, 8.0e-3, 1, 0.0),
      fuel: injector(gas(850.0, 0.018, 1.2), 0.2, 0.85, 8.0e-3, 1, 0.0),
    }
  }

  /// Liquid oxygen with hot fuel-rich gas, as in a staged-combustion engine.
  fn liquid_gas() -> ThrustChamberRequirements<f64>
  {
    ThrustChamberRequirements
    {
      oxidizer: injector(liquid(1141.0), 0.25, 0.75, 4.0e-3, 1, 0.0),
      fuel: injector(gas(850.0, 0.018, 1.2), 0.1, 0.9, 8.0e-3, 1, 10.0),
      ..gas_gas()
    }
  }

  /// Mass, momentum and volume balances, each written out from the result with
  /// functions the design does not call for that purpose.
  fn assert_balanced(
    requirements: &ThrustChamberRequirements<f64>,
    tolerance: f64)
  {
    let design = design_thrust_chamber(requirements).unwrap();
    let throat = design.geometry.throat_area();
    assert_close(
      requirements.thrust_coefficient * requirements.chamber_pressure * throat,
      requirements.thrust, tolerance);

    // The throat, as a choked orifice for a gas of that c* and gamma.
    let products = CombustionProducts::from_characteristic_velocity(
      requirements.characteristic_velocity, 3500.0,
      requirements.heat_capacity_ratio, UNIVERSAL_GAS_CONSTANT_SI).unwrap();
    let throat_flow = forward_restriction_mass_flow(
      &products, throat, requirements.chamber_pressure, 3500.0, 0.0);
    assert_close(throat_flow, design.mass_flow, tolerance);

    // The holes, between the pressures reported.
    let face = design.injector_face_pressure;
    let mut injected_mass = 0.0;
    let mut injected_momentum = 0.0;
    for (injector, side) in
    [
      (&requirements.oxidizer, &design.oxidizer),
      (&requirements.fuel, &design.fuel),
    ]
    {
      let flow =
        side.orifices.mass_flow(&injector.fluid, side.manifold_pressure, face);
      assert_close(flow, side.mass_flow, tolerance);
      assert_close(
        side.pressure_drop, injector.stiffness_ratio * face, tolerance);
      assert_close(
        side.orifices.manifold_pressure(&injector.fluid, side.mass_flow, face),
        side.manifold_pressure, tolerance);
      injected_mass += flow;
      injected_momentum +=
        flow * side.jet_velocity * injector.jet_inclination.cos();
    }
    assert_close(injected_mass, throat_flow, tolerance);
    assert_close(
      design.oxidizer.mass_flow,
      requirements.mixture_ratio * design.fuel.mass_flow, tolerance);

    // Axial momentum over the cylinder.
    let area = design.geometry.chamber_area();
    let end = design.nozzle_entrance;
    assert_close(
      face * area + injected_momentum,
      end.pressure * area + design.mass_flow * end.velocity, tolerance);

    assert_close(
      design.geometry.volume(),
      requirements.characteristic_length * throat, tolerance);
    assert!(face <= end.impulse);
    let radius = design.geometry.chamber_radius();
    assert_close(
      mean_hoop_stress(end.impulse, radius, design.shell_thickness),
      requirements.allowable_hoop_stress, tolerance);
  }

  #[test]
  fn mass_momentum_and_volume_balance()
  {
    assert_balanced(&liquid_liquid(), 1.0e-12);
    assert_balanced(&gas_gas(), 1.0e-12);
    assert_balanced(&liquid_gas(), 1.0e-12);
  }

  /// Legal requirements far from any engine: no contraction, a wide chamber, a
  /// tiny thruster, a very large one, almost all fuel, almost all oxidizer, and
  /// stiffness from soft to nearly choked.
  #[test]
  fn extreme_requirements_still_balance()
  {
    let base = gas_gas::<f64>();
    let with = |change: &dyn Fn(&mut ThrustChamberRequirements<f64>)|
    {
      let mut requirements = base;
      change(&mut requirements);
      requirements
    };
    let bored = |fluid, stiffness, diameter|
      injector(fluid, stiffness, 0.85, diameter, 1, 0.0);
    for requirements in
    [
      with(&|r| r.contraction_ratio = 1.0),
      with(&|r|
      {
        r.contraction_ratio = 60.0;
        r.characteristic_length = 30.0;
      }),
      with(&|r|
      {
        r.thrust = 2.0e9;
        r.characteristic_length = 40.0;
      }),
      with(&|r|
      {
        r.thrust = 1.0;
        r.chamber_pressure = 5.0e5;
        r.oxidizer = bored(gas(300.0, 0.032, 1.4), 0.2, 2.0e-4);
        r.fuel = bored(gas(300.0, 0.002, 1.4), 0.2, 2.0e-4);
      }),
      with(&|r|
      {
        r.mixture_ratio = 1.0e-3;
        r.oxidizer = bored(gas(750.0, 0.032, 1.33), 0.15, 2.0e-3);
      }),
      with(&|r|
      {
        r.mixture_ratio = 1.0e3;
        r.fuel = bored(gas(850.0, 0.018, 1.2), 0.2, 2.0e-3);
      }),
      with(&|r| r.oxidizer.stiffness_ratio = 1.0e-2),
      with(&|r|
      {
        r.contraction_ratio = 6.0;
        r.oxidizer.stiffness_ratio = 0.8;
      }),
    ]
    {
      assert_balanced(&requirements, 1.0e-11);
    }
    // No contraction: the gas is sonic at the end of the cylinder.
    let straight = with(&|r| r.contraction_ratio = 1.0);
    let design = design_thrust_chamber(&straight).unwrap();
    assert_eq!(design.nozzle_entrance.mach, 1.0);
  }

  /// Both cases of the note against generic root finding on the balance laws:
  /// SciPy 1.18.1 (brentq for the Mach number, R T_c, the gas jet and the face
  /// pressure, quad for volume and wall), with the inputs above.
  #[test]
  fn agrees_with_an_independent_solution_of_the_balance_laws()
  {
    // p_f, I, M, p_2, v_2; cone, cylinder, wall, stay time, shell. Then per
    // side: flow, hole area, jet speed, manifold pressure, count, diameter.
    let cases =
    [
      (
        liquid_liquid(),
        [
          4868875.726829, 4891295.985464, 0.14916257543, 4759971.477579,
          185.4465800771,
        ],
        [
          0.0575960448515, 0.24140230717, 0.1542953521789, 0.001499473651123,
          0.002037809349697,
        ],
        [
          10.76539393939, 2.855901163887e-4, 33.06601830772, 5842650.872195,
          90.0, 0.002010043199568,
        ],
        [
          4.680606060606, 1.473076338497e-4, 39.22760721718, 5842650.872195,
          84.0, 0.001494266441542,
        ],
      ),
      (
        gas_gas(),
        [
          29389847.84934, 30987225.4742, 0.2463514104233, 28982085.95049,
          300.7709285568,
        ],
        [
          0.1078038055556, 0.3269645196747, 0.4559998106718, 0.001370801824812,
          0.01311856329898,
        ],
        [
          400.4004004004, 0.01303873197098, 198.5059465942, 33798325.02674,
          259.0, 0.00800613402834,
        ],
        [
          200.2002002002, 0.008128277622942, 321.808038, 35267817.4192,
          162.0, 0.007992760806465,
        ],
      ),
    ];
    let agree = |actual: &[f64], expected: &[f64]|
    {
      assert_eq!(actual.len(), expected.len());
      for (value, reference) in actual.iter().zip(expected)
      {
        assert_close(*value, *reference, 1.0e-10);
      }
    };
    for (requirements, flow, shape, oxidizer, fuel) in cases
    {
      let design = design_thrust_chamber(&requirements).unwrap();
      let end = design.nozzle_entrance;
      agree(
        &[
          design.injector_face_pressure,
          end.impulse,
          end.mach,
          end.pressure,
          end.velocity,
        ],
        &flow,
      );
      agree(
        &[
          design.geometry.convergent_length(),
          design.geometry.cylinder_length(),
          design.geometry.wall_area(),
          design.stay_time,
          design.shell_thickness,
        ],
        &shape,
      );
      for (side, reference) in
        [(design.oxidizer, oxidizer), (design.fuel, fuel)]
      {
        agree(
          &[
            side.mass_flow,
            side.orifices.total_area(),
            side.jet_velocity,
            side.manifold_pressure,
            side.orifices.count() as f64,
            side.orifices.diameter(),
          ],
          &reference,
        );
      }
    }
  }

  /// The equations have no length of their own: the thrust scales the areas and
  /// flows and leaves pressures, speeds and times alone.
  #[test]
  fn thrust_scales_the_areas_only()
  {
    for mut requirements in [liquid_liquid::<f64>(), gas_gas(), liquid_gas()]
    {
      let one = design_thrust_chamber(&requirements).unwrap();
      requirements.thrust *= 9.0;
      let nine = design_thrust_chamber(&requirements).unwrap();
      assert_close(nine.mass_flow, 9.0 * one.mass_flow, 1.0e-14);
      assert_close(
        nine.geometry.throat_area(), 9.0 * one.geometry.throat_area(), 1.0e-14);
      assert_close(
        nine.injector_face_pressure, one.injector_face_pressure, 1.0e-13);
      assert_close(nine.stay_time, one.stay_time, 1.0e-14);
      assert_close(nine.shell_thickness, 3.0 * one.shell_thickness, 1.0e-13);
      for (small, large) in
        [(one.oxidizer, nine.oxidizer), (one.fuel, nine.fuel)]
      {
        assert_close(large.jet_velocity, small.jet_velocity, 1.0e-13);
        assert_close(large.manifold_pressure, small.manifold_pressure, 1.0e-13);
        let few = small.orifices.count() as f64;
        let many = large.orifices.count() as f64;
        // Within the rounding to whole elements (two holes at most).
        assert!((many - 9.0 * few).abs() <= 2.0 * (9.0 + 1.0) / 2.0);
      }
    }
  }

  /// Neglecting the momentum of the jets puts the face pressure 0.5 % too high
  /// for the liquid chamber and 5 % for the gas-gas one.
  #[test]
  fn injected_momentum_lowers_the_face_pressure()
  {
    let excess = |requirements: &ThrustChamberRequirements<f64>|
    {
      let design = design_thrust_chamber(requirements).unwrap();
      design.nozzle_entrance.impulse / design.injector_face_pressure - 1.0
    };
    assert_close(excess(&liquid_liquid()), 0.0046, 2.0e-2);
    assert_close(excess(&gas_gas()), 0.0544, 1.0e-2);
  }

  #[test]
  fn single_precision_gives_the_same_chamber()
  {
    let pairs =
    [
      (
        design_thrust_chamber(&liquid_liquid::<f32>()),
        design_thrust_chamber(&liquid_liquid::<f64>()),
      ),
      (
        design_thrust_chamber(&gas_gas::<f32>()),
        design_thrust_chamber(&gas_gas::<f64>()),
      ),
    ];
    for (single, double) in pairs
    {
      let (single, double) = (single.unwrap(), double.unwrap());
      for (actual, expected) in
      [
        (single.injector_face_pressure, double.injector_face_pressure),
        (single.nozzle_entrance.mach, double.nozzle_entrance.mach),
        (single.geometry.length(), double.geometry.length()),
        (single.shell_thickness, double.shell_thickness),
        (single.oxidizer.jet_velocity, double.oxidizer.jet_velocity),
        (single.fuel.orifices.diameter(), double.fuel.orifices.diameter()),
      ]
      {
        assert_close(actual as f64, expected, 1.0e-4);
      }
      assert_eq!(
        single.oxidizer.orifices.count(), double.oxidizer.orifices.count());
    }
  }

  #[test]
  fn refuses_requirements_no_chamber_can_meet()
  {
    use ThrustChamberError::*;
    type Change = fn(&mut ThrustChamberRequirements<f64>);
    fn holes(coefficient: f64, diameter: f64) -> OrificePattern<f64>
    {
      OrificePattern::new(coefficient, diameter, 1).unwrap()
    }
    let cases: [(Change, ThrustChamberError); 23] =
    [
      (|r| r.thrust = 0.0, NonPositiveThrust),
      (|r| r.thrust = f64::NAN, NonPositiveThrust),
      (|r| r.chamber_pressure = -1.0, NonPositivePressure),
      (|r| r.chamber_pressure = f64::INFINITY, NonPositivePressure),
      (|r| r.thrust_coefficient = 0.0, NonPositiveThrustCoefficient),
      (|r| r.characteristic_velocity = 0.0, NonPositiveCharacteristicVelocity),
      (|r| r.heat_capacity_ratio = 1.0, HeatCapacityRatioNotAboveOne),
      (|r| r.heat_capacity_ratio = f64::NAN, HeatCapacityRatioNotAboveOne),
      (|r| r.mixture_ratio = 0.0, NonPositiveMixtureRatio),
      (|r| r.characteristic_length = 0.0, NonPositiveCharacteristicLength),
      (|r| r.characteristic_length = 0.05, CharacteristicLengthTooShort),
      (|r| r.contraction_ratio = 0.9, ContractionRatioBelowOne),
      (|r| r.convergent_half_angle = 30.0, ConvergentHalfAngleOutOfRange),
      (|r| r.allowable_hoop_stress = 0.0, NonPositiveAllowableStress),
      (|r| r.oxidizer.stiffness_ratio = 0.0, NonPositiveStiffnessRatio),
      (|r| r.fuel.stiffness_ratio = f64::NAN, NonPositiveStiffnessRatio),
      (|r| r.fuel.jet_inclination = 25.0, JetInclinationOutOfRange),
      // 15 percent given as 15.
      (|r| r.oxidizer.stiffness_ratio = 15.0, ChokedOrifice),
      // Holes of 8 m; and holes that take more room than the face has, because
      // the injector is too soft or its discharge coefficient too small.
      (|r| r.fuel.pattern = holes(0.85, 8.0), OrificeCountOutOfRange),
      (|r| r.oxidizer.stiffness_ratio = 1.0e-3, OrificesLargerThanFace),
      (|r| r.fuel.pattern = holes(0.05, 8.0e-3), OrificesLargerThanFace),
      // A pressure in MPa asks for a throat 200 m wide, whose cone alone holds
      // more than L* A_t. So does a nozzle for a thousand times the thrust.
      (|r| r.chamber_pressure = 30.0, CharacteristicLengthTooShort),
      (|r| r.thrust = 2.0e9, CharacteristicLengthTooShort),
    ];
    for (index, (change, error)) in cases.into_iter().enumerate()
    {
      let mut requirements = gas_gas();
      change(&mut requirements);
      let result = design_thrust_chamber(&requirements);
      assert_eq!(result, Err(error), "case {index}");
    }
  }

  /// Hot, light, nearly choked fuel jets in front of a burnt gas of very low
  /// c*: they bring in more momentum than leaves the cylinder.
  #[test]
  fn refuses_jets_that_outweigh_the_chamber_impulse()
  {
    let mut requirements = gas_gas::<f64>();
    requirements.characteristic_velocity = 200.0;
    requirements.contraction_ratio = 1.01;
    let hydrogen = gas(3000.0, 0.002, 1.3);
    requirements.fuel = injector(hydrogen, 0.7, 1.0, 8.0e-3, 1, 0.0);
    requirements.mixture_ratio = 0.01;
    assert_eq!(
      design_thrust_chamber(&requirements),
      Err(ThrustChamberError::InjectionMomentumTooLarge)
    );
  }
}
