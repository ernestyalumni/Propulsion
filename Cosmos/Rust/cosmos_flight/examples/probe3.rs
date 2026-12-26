// Temporary probe: cost of a step and of a period. Not part of the library.
use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::planet::Planet;
use cosmos_dynamics::attitude_control::AttitudeCommand;
use cosmos_dynamics::flexible_body::FlexibleState;
use cosmos_flight::simulation::*;
use cosmos_flight::starship::data::ControlData;
use cosmos_flight::starship::linear_stability::{attitude_controller, highest_angular_frequency};
use cosmos_flight::starship::vehicle::Starship;

fn main()
{
  let data = Starship::<f64>::version_3().unwrap();
  let shaped = data.ship_alone(false).unwrap();
  let vehicle = &shaped.vehicle;
  let mut propellant = vehicle.dry_tanks();
  println!("dry omega {:.1}", highest_angular_frequency(vehicle, &propellant[..4]).unwrap());
  propellant[2] = data.ship_tanks.oxygen_header.propellant_mass;
  propellant[3] = data.ship_tanks.methane_header.propellant_mass;
  println!("entry omega {:.1}", highest_angular_frequency(vehicle, &propellant[..4]).unwrap());
  let planet = Planet::<f64>::earth();
  let environment = FlightEnvironment::calm(planet, us_standard_atmosphere_1976());
  let half = |degrees: f64| 0.5 * degrees.to_radians();
  let attitude = |angle: f64| [0.0, half(angle).cos(), 0.0, half(angle).sin()];
  for (steps, surfaces, periods) in [(2, true, 5000), (4, true, 5000), (2, false, 5000), (4, false, 5000)]
  {
    let motion = FlexibleState::rigid([0.0, 0.0, 6.378e6 + 65.0e3], [6000.0, 0.0, 0.0], attitude(60.0), [0.0; 3]);
    let mut state = VehicleState::new(0.0, motion, propellant);
    let mut neutral = [0.0; SURFACE_CAPACITY];
    neutral[..4].copy_from_slice(&[20.0_f64, 20.0, 60.0, 60.0].map(f64::to_radians));
    state.deflection = neutral;
    let gains = ControlData { natural_frequency: 0.5, damping_ratio: 0.8, low_pass_frequency: 12.0, low_pass_damping: 0.8 };
    let settings = PhaseSettings {
      control_period: 0.02, steps_per_period: steps,
      controller: attitude_controller(&gains, 0.02, [0.2; 3], [0.1; 3]).unwrap(),
      effectors: EffectorSettings { uses_engines: false, uses_surfaces: surfaces, uses_jets: false, neutral_deflection: neutral, compensates_aerodynamic_torque: surfaces },
      feed: FeedSelection::Main, latest_time: 1.0e9 };
    let command = FlightCommand::coast(AttitudeCommand::hold(attitude(60.0)));
    let mut summary = FlightSummary::new();
    let started = std::time::Instant::now();
    let status = fly_phase(vehicle, &environment, &settings, &FlightDispersions::none(), &mut state,
      |_, _, _: &mut ()| command, |_, _, _| false, &mut (), &mut NoRecorder, &mut summary, periods);
    let wall = started.elapsed().as_secs_f64();
    println!("steps {steps} surfaces {surfaces}: {status:?} {:.1} us per period", wall / periods as f64 * 1e6);
  }
}
