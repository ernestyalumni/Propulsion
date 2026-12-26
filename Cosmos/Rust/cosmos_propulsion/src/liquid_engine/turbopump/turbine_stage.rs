//! One turbine stage from its velocity triangles: section 7 of the note.
//!
//! A row of nozzles turns the gas toward the direction of motion. The moving
//! blades keep the velocity along themselves, lose the part across, and turn
//! the gas back. The moment of momentum then gives a torque at every blade
//! speed, finite at rest, and the efficiency follows from the torque.
//! C++ twin: `Turbopump/TurbineStage.h`.

use cosmos_numerical::field::RealField;

use super::{find_sign_change, is_positive, TurbopumpError};

/// Angles, degree of reaction and velocity coefficients of one stage, at one
/// mean radius. Its velocity ratio is blade speed over the spouting velocity
/// of the stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurbineStage<T: RealField>
{
  nozzle_angle: T,
  blade_inlet_angle: T,
  blade_exit_angle: T,
  degree_of_reaction: T,
  nozzle_velocity_coefficient: T,
  blade_velocity_coefficient: T,
  runaway_velocity_ratio: T,
}

/// Where the isentropic enthalpy drop of a stage goes, each part over the
/// drop. The five parts add to one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageEnergy<T>
{
  /// Of the blades on the shaft.
  pub work: T,
  /// Friction in the nozzles.
  pub nozzle_loss: T,
  /// Kinetic energy of the velocity across the blades at their inlet.
  pub incidence_loss: T,
  /// Friction in the blade passages.
  pub blade_loss: T,
  /// Kinetic energy that leaves with the gas.
  pub leaving_energy: T,
}

/// Velocities at the blades. The motion is the first direction, the axis the
/// second, and `along` is the part of the inlet velocity along the blade.
struct BladeFlow<T>
{
  motion: T,
  axis: T,
  along: T,
  exit: T,
}

impl<T: RealField> TurbineStage<T>
{
  /// Angles in rad from the direction of motion: `nozzle_angle` in (0, pi/2),
  /// `blade_inlet_angle` in (0, pi) and `blade_exit_angle` in (0, pi/2), of
  /// the flow leaving the blades against the motion. `degree_of_reaction` in
  /// [0, 1) is the share of the isentropic drop that is left for the blades.
  /// The velocity coefficients, in (0, 1], are actual over ideal exit
  /// velocity of each row.
  ///
  /// Also rejects blades so flat, with an inlet angle near pi and an exit
  /// angle near 0, that the torque of the fast stage falls with speed by less
  /// than the square root of the machine epsilon: its runaway ratio would be
  /// lost in round-off.
  pub fn new(
    nozzle_angle: T,
    blade_inlet_angle: T,
    blade_exit_angle: T,
    degree_of_reaction: T,
    nozzle_velocity_coefficient: T,
    blade_velocity_coefficient: T,
  ) -> Result<Self, TurbopumpError>
  {
    let zero = T::zero();
    let half_turn = T::pi();
    let quarter_turn = half_turn / T::from_f64(2.0);
    let is_acute = |angle: T| angle > zero && angle < quarter_turn;
    if !is_acute(nozzle_angle)
      || !is_acute(blade_exit_angle)
      || !(blade_inlet_angle > zero && blade_inlet_angle < half_turn)
    {
      return Err(TurbopumpError::BladeAngleOutOfRange);
    }
    if !(degree_of_reaction >= zero && degree_of_reaction < T::one())
    {
      return Err(TurbopumpError::ReactionOutOfRange);
    }
    let is_coefficient = |value: T| value > zero && value <= T::one();
    if !is_coefficient(nozzle_velocity_coefficient)
      || !is_coefficient(blade_velocity_coefficient)
    {
      return Err(TurbopumpError::VelocityCoefficientOutOfRange);
    }
    // Beyond the runaway ratio of the gas, blades that face against the motion
    // still catch it, and the torque falls by this much per unit of ratio.
    let caught = (-blade_inlet_angle.cosine()).maximum(zero);
    let decay = T::one()
      - blade_velocity_coefficient * blade_exit_angle.cosine() * caught;
    if !(decay > T::machine_epsilon().square_root())
    {
      return Err(TurbopumpError::BladeAngleOutOfRange);
    }
    let mut stage = Self {
      nozzle_angle,
      blade_inlet_angle,
      blade_exit_angle,
      degree_of_reaction,
      nozzle_velocity_coefficient,
      blade_velocity_coefficient,
      runaway_velocity_ratio: zero,
    };
    let torque = |velocity_ratio: T| stage.torque_coefficient(velocity_ratio);
    let runaway = find_sign_change(torque, T::one())
      .ok_or(TurbopumpError::BladeAngleOutOfRange)?;
    stage.runaway_velocity_ratio = runaway;
    Ok(stage)
  }

  /// An impulse stage, no reaction, whose symmetric blades meet the gas
  /// without incidence at `design_velocity_ratio`. Rejects a design ratio at
  /// which the blades move as fast as the gas.
  pub fn impulse(
    nozzle_angle: T,
    design_velocity_ratio: T,
    nozzle_velocity_coefficient: T,
    blade_velocity_coefficient: T,
  ) -> Result<Self, TurbopumpError>
  {
    let blade_angle = zero_incidence_angle(
      nozzle_angle,
      design_velocity_ratio,
      T::zero(),
      nozzle_velocity_coefficient,
    )?;
    let quarter_turn = T::pi() / T::from_f64(2.0);
    if !(blade_angle < quarter_turn)
    {
      return Err(TurbopumpError::VelocityRatioOutOfRange);
    }
    Self::new(
      nozzle_angle,
      blade_angle,
      blade_angle,
      T::zero(),
      nozzle_velocity_coefficient,
      blade_velocity_coefficient,
    )
  }

  /// A stage of 50 percent reaction whose blades leave the gas at the angle
  /// of the nozzles and meet it without incidence at
  /// `design_velocity_ratio`.
  pub fn half_reaction(
    nozzle_angle: T,
    design_velocity_ratio: T,
    nozzle_velocity_coefficient: T,
    blade_velocity_coefficient: T,
  ) -> Result<Self, TurbopumpError>
  {
    let half = T::from_f64(0.5);
    let blade_inlet_angle = zero_incidence_angle(
      nozzle_angle,
      design_velocity_ratio,
      half,
      nozzle_velocity_coefficient,
    )?;
    Self::new(
      nozzle_angle,
      blade_inlet_angle,
      nozzle_angle,
      half,
      nozzle_velocity_coefficient,
      blade_velocity_coefficient,
    )
  }

  pub fn nozzle_angle(&self) -> T { self.nozzle_angle }
  pub fn blade_inlet_angle(&self) -> T { self.blade_inlet_angle }
  pub fn blade_exit_angle(&self) -> T { self.blade_exit_angle }
  pub fn degree_of_reaction(&self) -> T { self.degree_of_reaction }
  pub fn nozzle_velocity_coefficient(&self) -> T
  {
    self.nozzle_velocity_coefficient
  }
  pub fn blade_velocity_coefficient(&self) -> T
  {
    self.blade_velocity_coefficient
  }

  /// The velocity ratio at which the torque is zero: the free running stage.
  /// The torque falls strictly with speed, so there is one.
  pub fn runaway_velocity_ratio(&self) -> T { self.runaway_velocity_ratio }

  fn blade_flow(&self, spouting_velocity: T, blade_speed: T) -> BladeFlow<T>
  {
    let reaction = self.degree_of_reaction;
    let nozzle_exit = self.nozzle_velocity_coefficient
      * (T::one() - reaction).square_root()
      * spouting_velocity;
    let motion = nozzle_exit * self.nozzle_angle.cosine() - blade_speed;
    let axis = nozzle_exit * self.nozzle_angle.sine();
    let along = (motion * self.blade_inlet_angle.cosine()
      + axis * self.blade_inlet_angle.sine())
    .maximum(T::zero());
    let exit = self.blade_velocity_coefficient
      * (along * along + reaction * spouting_velocity * spouting_velocity)
        .square_root();
    BladeFlow { motion, axis, along, exit }
  }

  /// Change of the tangential velocity of the gas through the blades, m/s,
  /// from the `spouting_velocity` of the stage and the `blade_speed` at the
  /// mean radius, both in m/s. Times the mass flow and the mean radius it is
  /// the torque. Negative beyond the runaway ratio.
  pub fn tangential_velocity_change(
    &self,
    spouting_velocity: T,
    blade_speed: T,
  ) -> T
  {
    let flow = self.blade_flow(spouting_velocity, blade_speed);
    flow.motion + flow.exit * self.blade_exit_angle.cosine()
  }

  /// Torque over mass flow, mean radius and spouting velocity.
  pub fn torque_coefficient(&self, velocity_ratio: T) -> T
  {
    self.tangential_velocity_change(T::one(), velocity_ratio)
  }

  /// Blade work over the isentropic drop. Disk friction, leakage and partial
  /// admission are not in it.
  pub fn diagram_efficiency(&self, velocity_ratio: T) -> T
  {
    T::from_f64(2.0) * velocity_ratio * self.torque_coefficient(velocity_ratio)
  }

  /// Where the isentropic drop goes at a velocity ratio.
  pub fn energy(&self, velocity_ratio: T) -> StageEnergy<T>
  {
    let one = T::one();
    let zero = T::zero();
    let flow = self.blade_flow(one, velocity_ratio);
    let (sine, cosine) =
      (self.blade_exit_angle.sine(), self.blade_exit_angle.cosine());
    let across = flow.motion * self.blade_inlet_angle.sine()
      - flow.axis * self.blade_inlet_angle.cosine();
    let incidence_loss = if flow.along > zero
    {
      across * across
    }
    else
    {
      flow.motion * flow.motion + flow.axis * flow.axis
    };
    let nozzle = self.nozzle_velocity_coefficient;
    let blade = self.blade_velocity_coefficient;
    let reaction = self.degree_of_reaction;
    let tangential = velocity_ratio - flow.exit * cosine;
    let axial = flow.exit * sine;
    StageEnergy {
      work: self.diagram_efficiency(velocity_ratio),
      nozzle_loss: (one - nozzle * nozzle) * (one - reaction),
      incidence_loss,
      blade_loss: (one - blade * blade) * (flow.along * flow.along + reaction),
      leaving_energy: tangential * tangential + axial * axial,
    }
  }

  /// Slope of the torque coefficient with the velocity ratio. Where the gas
  /// misses the blades it is -1.
  fn torque_coefficient_slope(&self, velocity_ratio: T) -> T
  {
    let flow = self.blade_flow(T::one(), velocity_ratio);
    let share = if flow.along > T::zero()
    {
      flow.along
        / (flow.along * flow.along + self.degree_of_reaction).square_root()
    }
    else
    {
      T::zero()
    };
    -T::one()
      - self.blade_velocity_coefficient
        * self.blade_exit_angle.cosine()
        * self.blade_inlet_angle.cosine()
        * share
  }

  /// A velocity ratio at which the diagram efficiency is largest. There is one
  /// for impulse stages with a blade inlet angle up to pi/2 and, by a check on
  /// random stages, for a reaction of 0.2 or more. An impulse stage whose
  /// blade inlet angle is above pi/2 can have two; one of them is returned.
  pub fn best_velocity_ratio(&self) -> T
  {
    let slope = |velocity_ratio: T| {
      self.torque_coefficient(velocity_ratio)
        + velocity_ratio * self.torque_coefficient_slope(velocity_ratio)
    };
    // At the runaway ratio the torque is zero and still falling, so the
    // efficiency falls too and the bracket is closed at once.
    find_sign_change(slope, self.runaway_velocity_ratio)
      .unwrap_or(self.runaway_velocity_ratio)
  }
}

/// Angle, rad, of the gas relative to the blades at `velocity_ratio`.
fn zero_incidence_angle<T: RealField>(
  nozzle_angle: T,
  velocity_ratio: T,
  degree_of_reaction: T,
  nozzle_velocity_coefficient: T,
) -> Result<T, TurbopumpError>
{
  let quarter_turn = T::pi() / T::from_f64(2.0);
  if !(nozzle_angle > T::zero() && nozzle_angle < quarter_turn)
  {
    return Err(TurbopumpError::BladeAngleOutOfRange);
  }
  if !(nozzle_velocity_coefficient > T::zero()
    && nozzle_velocity_coefficient <= T::one())
  {
    return Err(TurbopumpError::VelocityCoefficientOutOfRange);
  }
  if !is_positive(velocity_ratio)
  {
    return Err(TurbopumpError::VelocityRatioOutOfRange);
  }
  let nozzle_exit = nozzle_velocity_coefficient
    * (T::one() - degree_of_reaction).square_root();
  let motion = nozzle_exit * nozzle_angle.cosine() - velocity_ratio;
  let axis = nozzle_exit * nozzle_angle.sine();
  Ok(axis.arctangent_2(motion))
}

#[cfg(test)]
mod tests
{
  use super::*;

  const DEGREE: f64 = core::f64::consts::PI / 180.0;

  fn relative(value: f64, reference: f64) -> f64
  {
    (value / reference - 1.0).abs()
  }

  fn total(energy: StageEnergy<f64>) -> f64
  {
    energy.work
      + energy.nozzle_loss
      + energy.incidence_loss
      + energy.blade_loss
      + energy.leaving_energy
  }

  #[test]
  fn the_drop_is_fully_accounted_for_at_every_speed()
  {
    let mut states = 0;
    for nozzle in [8.0, 20.0, 35.0]
    {
      for inlet in [15.0, 60.0, 90.0, 130.0, 175.0]
      {
        for exit in [10.0, 40.0, 75.0]
        {
          for reaction in [0.0, 0.3, 0.5, 0.9]
          {
            for (nozzle_loss, blade_loss) in
              [(1.0, 1.0), (0.97, 0.85), (0.7, 0.5)]
            {
              let stage = TurbineStage::new(
                nozzle * DEGREE,
                inlet * DEGREE,
                exit * DEGREE,
                reaction,
                nozzle_loss,
                blade_loss,
              )
              .unwrap();
              for ratio in [0.0, 0.1, 0.5, 1.0, 2.5]
              {
                let sum = total(stage.energy(ratio));
                // Beyond runaway the parts are many times the drop.
                let size = 1.0 + ratio * ratio;
                assert!((sum - 1.0).abs() < 1.0e-14 * size, "{sum}");
                states += 1;
              }
            }
          }
        }
      }
    }
    assert_eq!(states, 2700);
  }

  #[test]
  fn best_impulse_design_runs_at_half_the_tangential_nozzle_velocity()
  {
    for angle in [12.0, 20.0, 30.0]
    {
      let nozzle_angle = angle * DEGREE;
      let at_design = |velocity_ratio: f64| {
        TurbineStage::impulse(nozzle_angle, velocity_ratio, 1.0, 1.0)
          .unwrap()
          .diagram_efficiency(velocity_ratio)
      };
      let best = nozzle_angle.cos() / 2.0;
      let top = nozzle_angle.cos().powi(2);
      assert!(relative(at_design(best), top) < 1.0e-14);
      for i in 1..1000
      {
        let ratio = nozzle_angle.cos() * f64::from(i) / 1000.0;
        assert!(at_design(ratio) <= top * (1.0 + 1.0e-14), "{ratio}");
      }
    }
  }

  #[test]
  fn design_efficiency_follows_the_loss_coefficients()
  {
    let (nozzle_angle, nozzle, blade) = (18.0 * DEGREE, 0.96, 0.84);
    let best = nozzle * nozzle_angle.cos() / 2.0;
    let stage =
      TurbineStage::impulse(nozzle_angle, best, nozzle, blade).unwrap();
    let expected = 0.5 * (1.0 + blade) * (nozzle * nozzle_angle.cos()).powi(2);
    assert!(relative(stage.diagram_efficiency(best), expected) < 1.0e-14);
    assert_eq!(stage.energy(best).incidence_loss, 0.0);
  }

  #[test]
  fn impulse_torque_is_a_straight_line_to_runaway()
  {
    let stage =
      TurbineStage::impulse(18.0 * DEGREE, 0.45, 0.97, 0.84).unwrap();
    let runaway = stage.runaway_velocity_ratio();
    let start = stage.torque_coefficient(0.0);
    assert!(stage.torque_coefficient(runaway).abs() < 1.0e-15);
    for share in [0.1, 0.35, 0.5, 0.8, 0.99]
    {
      let torque = stage.torque_coefficient(share * runaway);
      assert!((torque - (1.0 - share) * start).abs() < 1.0e-15);
    }
    assert!(relative(stage.best_velocity_ratio(), runaway / 2.0) < 1.0e-14);
  }

  /// One set of blades peaks above its design point, by a closed form that
  /// the code does not use: section 7 of the note.
  #[test]
  fn one_set_of_impulse_blades_can_beat_its_design_point()
  {
    for angle in [10.0, 20.0, 30.0]
    {
      let nozzle_angle = angle * DEGREE;
      let design = nozzle_angle.cos() / 2.0;
      let stage =
        TurbineStage::impulse(nozzle_angle, design, 1.0, 1.0).unwrap();
      let square = nozzle_angle.tan().powi(2);
      let runaway =
        nozzle_angle.cos() * (1.0 + 3.0 * square) / (1.0 + 2.0 * square);
      assert!(relative(stage.runaway_velocity_ratio(), runaway) < 1.0e-14);
      let top = nozzle_angle.cos().powi(2)
        * (1.0 + 3.0 * square).powi(2)
        / ((1.0 + 2.0 * square) * (1.0 + 4.0 * square));
      let peak = stage.diagram_efficiency(stage.best_velocity_ratio());
      assert!(relative(peak, top) < 1.0e-14);
    }
  }

  #[test]
  fn half_reaction_runs_at_about_root_two_times_the_impulse_ratio()
  {
    for angle in [15.0, 20.0, 25.0]
    {
      let nozzle_angle = angle * DEGREE;
      let design = nozzle_angle.cos() / 2.0_f64.sqrt();
      let stage =
        TurbineStage::half_reaction(nozzle_angle, design, 1.0, 1.0).unwrap();
      assert!((stage.blade_inlet_angle() - 90.0 * DEGREE).abs() < 1.0e-14);
      let expected = nozzle_angle.cos().powi(2)
        * (1.0 + nozzle_angle.sin().powi(2)).sqrt();
      assert!(relative(stage.diagram_efficiency(design), expected) < 1.0e-14);
      let best = stage.best_velocity_ratio();
      assert!(stage.diagram_efficiency(best) > expected);
      let ratio = best / (nozzle_angle.cos() / 2.0);
      assert!(ratio > 1.40 && ratio < 1.50, "{ratio}");
    }
  }

  #[test]
  fn best_ratio_is_a_peak_for_impulse_and_for_reaction()
  {
    let stages = [
      TurbineStage::impulse(20.0 * DEGREE, 0.4, 0.95, 0.85).unwrap(),
      TurbineStage::half_reaction(20.0 * DEGREE, 0.7, 0.97, 0.9).unwrap(),
      TurbineStage::new(
        15.0 * DEGREE,
        110.0 * DEGREE,
        25.0 * DEGREE,
        0.3,
        0.98,
        0.9,
      )
      .unwrap(),
    ];
    for stage in stages
    {
      let best = stage.best_velocity_ratio();
      let peak = stage.diagram_efficiency(best);
      let searched = (0..=100_000)
        .map(|i| {
          let ratio =
            stage.runaway_velocity_ratio() * f64::from(i) / 100_000.0;
          stage.diagram_efficiency(ratio)
        })
        .fold(0.0, f64::max);
      assert!(peak >= searched && relative(peak, searched) < 1.0e-9);
    }
  }

  /// With much reaction and blades that begin nearly along the motion the gas
  /// does not enter them at the best speed. The expansion in the blades does
  /// the work. The torque is then a straight line, `A + B - nu` with the
  /// tangential velocities A out of the nozzles and B out of the blades, and
  /// the best ratio is `(A + B) / 2`.
  #[test]
  fn best_ratio_where_the_gas_misses_the_blades()
  {
    let angle = 20.0 * DEGREE;
    let stage =
      TurbineStage::new(angle, 15.0 * DEGREE, angle, 0.8, 0.96, 0.9).unwrap();
    let from_nozzles = 0.96 * 0.2_f64.sqrt() * angle.cos();
    let from_blades = 0.9 * 0.8_f64.sqrt() * angle.cos();
    let best = (from_nozzles + from_blades) / 2.0;
    assert_eq!(stage.blade_flow(1.0, best).along, 0.0);
    assert!(relative(stage.best_velocity_ratio(), best) < 1.0e-14);
    let runaway = stage.runaway_velocity_ratio();
    assert!(relative(runaway, 2.0 * best) < 1.0e-14);
  }

  #[test]
  fn torque_at_rest_is_finite_and_largest()
  {
    let stage =
      TurbineStage::half_reaction(20.0 * DEGREE, 0.7, 0.97, 0.9).unwrap();
    let start = stage.torque_coefficient(0.0);
    assert!(start.is_finite() && start > 0.0);
    assert_eq!(stage.diagram_efficiency(0.0), 0.0);
    let mut last = start;
    for i in 1..=200
    {
      let torque = stage.torque_coefficient(f64::from(i) * 0.01);
      assert!(torque < last);
      last = torque;
    }
  }

  /// First rotor of the illustrative example of NASA SP-8110 Table VII (p.
  /// 86), ft/s: gas leaves the nozzles at 7075 with cos = 0.971, blades at
  /// 1424, gas leaves them at 4570 with cos = 0.951. The table lists 5700
  /// into the blades, 3250 out of the rotor and 351 + 207 Btu/lb of work.
  #[test]
  fn gas_path_of_a_published_rotor()
  {
    let foot = 0.3048_f64;
    let (nozzle_exit, blade_speed) = (7075.0 * foot, 1424.0 * foot);
    let nozzle_angle = 0.971_f64.acos();
    let ratio = blade_speed / nozzle_exit;
    let into = 7075.0
      * ((0.971 - ratio).powi(2) + nozzle_angle.sin().powi(2)).sqrt();
    assert!(relative(into, 5700.0) < 1.0e-3);
    let meeting = TurbineStage::impulse(nozzle_angle, ratio, 1.0, 1.0).unwrap();
    let stage = TurbineStage::new(
      nozzle_angle,
      meeting.blade_inlet_angle(),
      0.951_f64.acos(),
      0.0,
      1.0,
      4570.0 / into,
    )
    .unwrap();
    let work =
      blade_speed * stage.tangential_velocity_change(nozzle_exit, blade_speed);
    assert!(relative(work / 2326.0, 351.0 + 207.0) < 3.0e-3);
    let energy = stage.energy(ratio);
    let leaving = 7075.0 * energy.leaving_energy.sqrt();
    assert!(relative(leaving, 3250.0) < 3.0e-3);
    assert!(energy.incidence_loss < 1.0e-30);
  }

  /// The manufacturer's efficiency map of the two-stage impulse turbine of the
  /// RL10A-3-3A, NASA TM-107318 Fig. 4.1.17, against the velocity ratio of one
  /// stage. The report had no data to check the map against. The stage here
  /// has velocity coefficients read from SP-8110 Fig. 16 and is scaled at one
  /// point.
  #[test]
  fn efficiency_follows_a_manufacturers_turbine_map()
  {
    let map = |x: f64| {
      x * (3.99912 + x * (-8.26206 + x * (8.41619 - x * 3.90371)))
    };
    let stage = TurbineStage::impulse(
      18.0 * DEGREE,
      0.4581,
      0.94_f64.sqrt(),
      0.70_f64.sqrt(),
    )
    .unwrap();
    let scale = 0.7353 / stage.diagram_efficiency(0.4581);
    assert!(scale < 1.0);
    for i in 0..=60
    {
      let ratio = 0.05 + 0.01 * f64::from(i);
      let predicted = scale * stage.diagram_efficiency(ratio);
      assert!((predicted - map(ratio)).abs() < 0.065, "{ratio}");
    }
  }

  #[test]
  fn rejects_impossible_stages()
  {
    let angle = 20.0 * DEGREE;
    let blade = Err(TurbopumpError::BladeAngleOutOfRange);
    let (quarter_turn, half_turn) =
      (core::f64::consts::FRAC_PI_2, core::f64::consts::PI);
    for bad in [0.0, quarter_turn, 1.6, f64::NAN]
    {
      assert_eq!(TurbineStage::new(bad, 1.0, 0.5, 0.0, 1.0, 1.0), blade);
      assert_eq!(TurbineStage::new(angle, 1.0, bad, 0.0, 1.0, 1.0), blade);
      assert_eq!(TurbineStage::impulse(bad, 0.4, 1.0, 1.0), blade);
    }
    for bad in [0.0, half_turn, 3.2, f64::NAN]
    {
      assert_eq!(TurbineStage::new(angle, bad, 0.5, 0.5, 1.0, 1.0), blade);
    }
    assert_eq!(
      TurbineStage::new(angle, 1.0, 0.5, 1.0, 1.0, 1.0),
      Err(TurbopumpError::ReactionOutOfRange)
    );
    let coefficient = Err(TurbopumpError::VelocityCoefficientOutOfRange);
    assert_eq!(TurbineStage::new(angle, 1.0, 0.5, 0.0, 1.01, 1.0), coefficient);
    assert_eq!(TurbineStage::new(angle, 1.0, 0.5, 0.0, 1.0, 0.0), coefficient);
    for bad in [0.0, 1.005, f64::NAN]
    {
      assert_eq!(TurbineStage::impulse(angle, 0.4, bad, 1.0), coefficient);
    }
    let ratio = Err(TurbopumpError::VelocityRatioOutOfRange);
    assert_eq!(TurbineStage::impulse(angle, 0.0, 1.0, 1.0), ratio);
    // Blades as fast as the gas: an impulse stage gets no torque.
    assert_eq!(TurbineStage::impulse(angle, 0.95, 1.0, 1.0), ratio);
    assert_eq!(TurbineStage::impulse(angle, f64::NAN, 1.0, 1.0), ratio);
    assert!(TurbineStage::half_reaction(angle, 0.95, 1.0, 1.0).is_ok());
  }

  #[test]
  fn nearly_flat_blades_still_run_away_or_are_rejected()
  {
    let flat = core::f64::consts::PI * (1.0 - 1.0e-6);
    let stage = TurbineStage::new(0.2, flat, 1.0e-3, 0.5, 1.0, 1.0).unwrap();
    let runaway = stage.runaway_velocity_ratio();
    assert!(runaway.is_finite());
    let change = stage.torque_coefficient(runaway * (1.0 + 1.0e-6));
    assert!(change < 0.0);
    // Flat to round-off: the torque would only seem to vanish.
    let edge = core::f64::consts::PI * (1.0 - 1.0e-16);
    assert_eq!(
      TurbineStage::new(0.2, edge, 1.0e-9, 0.5, 1.0, 1.0),
      Err(TurbopumpError::BladeAngleOutOfRange)
    );
    // The slope is 5e-11 here, below the root of the machine epsilon.
    assert_eq!(
      TurbineStage::new(0.2, flat, 1.0e-5, 0.5, 1.0, 1.0),
      Err(TurbopumpError::BladeAngleOutOfRange)
    );
    // The same flat blades with friction, or that turn the gas, run away.
    assert!(TurbineStage::new(0.2, edge, 1.0e-9, 0.5, 1.0, 0.9).is_ok());
    assert!(TurbineStage::new(0.2, edge, 0.3, 0.5, 1.0, 1.0).is_ok());
  }

  #[test]
  fn single_precision_stage_agrees_with_double()
  {
    let single =
      TurbineStage::impulse(20.0 * DEGREE as f32, 0.45_f32, 0.97, 0.85)
        .unwrap();
    let double =
      TurbineStage::impulse(20.0 * DEGREE, 0.45, 0.97, 0.85).unwrap();
    let difference = f64::from(single.best_velocity_ratio())
      - double.best_velocity_ratio();
    assert!(difference.abs() < 1.0e-6);
  }
}
