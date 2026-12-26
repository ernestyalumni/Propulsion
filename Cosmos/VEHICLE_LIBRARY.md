# Liquid rocket engines, planetary atmospheres and flexible flight

A library in Rust, C++ and CUDA C++ that takes a liquid-propellant rocket from
propellant properties to a flexible, sloshing, six-degree-of-freedom vehicle
flying through the atmospheres of Earth and Mars. Starship and Super Heavy are
its worked example.

This file is the contract between the modules. It fixes frames, units, shared
types and the rules every module meets. The physics is derived in
`documents/derivations/`, one note per module. What is finished, what is not, and how
good each flight is: `Cosmos/handover/README.md`.

## Layout

| Module | Rust (`Cosmos/Rust/`) | C++ (`Cosmos/Source/`) | Derivation note |
|---|---|---|---|
| numerics | `cosmos_numerical/src/{linear_algebra,root_finding,interpolation,quadrature}` | `Numerical/{LinearAlgebra,RootFinding,Interpolation,Quadrature}` | `NumericalFoundations.md` |
| planet and Earth atmosphere | `cosmos_atmosphere/src/{planet,gas,hydrostatic_layers,planetary_atmosphere,earth}.rs` | `Atmosphere/` | `PlanetaryAtmospheres.md` |
| Mars atmosphere | `cosmos_atmosphere/src/mars.rs` | `Atmosphere/Mars.h` | `MarsAtmosphere.md` |
| wind and flight condition | `cosmos_atmosphere/src/{wind,flight_condition}.rs` | `Atmosphere/{Wind,FlightCondition}.h` | `WindAndFlightCondition.md` |
| propellants | `cosmos_propulsion/src/liquid_engine/propellants` | `Propulsion/LiquidRocketEngine/Propellants` | `CryogenicPropellantProperties.md` |
| thermochemistry | `.../liquid_engine/thermochemistry` | `.../Thermochemistry` | `ChemicalEquilibrium.md` |
| nozzle and flight engine | `.../liquid_engine/{nozzle,flight_engine.rs}` | `.../Nozzle`, `.../FlightEngine.h` | `NozzlePerformance.md` |
| injector and chamber | `.../liquid_engine/thrust_chamber` | `.../ThrustChamber` | `ThrustChamberAndInjector.md` |
| cooling | `.../liquid_engine/cooling` | `.../Cooling` | `RegenerativeCooling.md` |
| turbopump | `.../liquid_engine/turbopump` | `.../Turbopump` | `Turbopumps.md` |
| cycle | `.../liquid_engine/cycle` | `.../Cycle` | `EngineCycles.md` |
| engine transients | `.../liquid_engine/engine_dynamics` | not written yet | `EngineTransients.md` |
| combustion stability | `.../liquid_engine/combustion_stability` | `.../CombustionStability` | `CombustionStability.md` |
| feed system | `.../liquid_engine/feed_system` | `.../FeedSystem` | `PropellantFeedSystem.md` |
| structural modes | `cosmos_dynamics/src/structural_modes` | `Dynamics/StructuralModes` | `FreeFreeBeamModes.md` |
| slosh | `cosmos_dynamics/src/propellant_slosh` | `Dynamics/PropellantSlosh` | `PropellantSlosh.md` |
| flexible six degrees of freedom | `cosmos_dynamics/src/flexible_body` | `Dynamics/FlexibleBody` | `FlexibleBodySixDegreesOfFreedom.md` |
| gimbal and attitude control | `cosmos_dynamics/src/{gimbal,attitude_control}` | `Dynamics/{Gimbal,AttitudeControl}` | `ThrustVectorControl.md` |
| aerodynamics | `cosmos_aerodynamics` | `Aerodynamics/` | `StripAerodynamics.md` |
| Starship configuration | `cosmos_flight/src/starship` | `Flight/Starship` | `StarshipConfiguration.md` |
| guidance: shared types and attitude constructions | `cosmos_flight/src/guidance/*.rs` | `Flight/Guidance/*.h` | `AscentGuidance.md` |
| ascent guidance | `cosmos_flight/src/guidance/ascent` | `Flight/Guidance/Ascent` | `AscentGuidance.md` |
| entry and landing guidance | `cosmos_flight/src/guidance/descent` | `Flight/Guidance/Descent` | `EntryAndLandingGuidance.md` |
| flight simulation | `cosmos_flight/src/simulation` | `Flight/Simulation` | `SixDegreeOfFreedomFlight.md` |
| scenarios | `cosmos_flight/src/scenarios` | not written yet | `{EarthAscent,BoosterReturn,ShipEntry,MarsEntry,MarsAscent}Flight.md` |
| CUDA batch launcher and first kernel | none | `Cosmos/SourceCUDA` | not written yet; see `Cosmos/handover/README.md` |

A name is the same in both languages: Rust `struct FlightEngine` in
`flight_engine.rs` is C++ `struct FlightEngine` in `FlightEngine.h`, and
functions and fields keep one snake_case spelling.

C++ namespaces follow directories (`Atmosphere`,
`Propulsion::LiquidRocketEngine::Nozzle`, `Dynamics::FlexibleBody`, and so on).

## Units, frames and signs

SI throughout: m, kg, s, K, Pa (absolute), rad, mol. Molar mass is kg/mol. A
non-SI number from a book is converted where the data enters, with the original
value and unit in the comment.

- **Inertial frame I.** Origin at the planet's centre, not rotating, Z along
  the spin axis. The planet-fixed frame coincides with it at `t = 0`.
- **Body frame B.** Fixed in the undeformed structure. Origin O on the axis of
  symmetry at the engine gimbal plane. `x` points forward to the nose, `z`
  points to the windward side that carries the heat shield, and `y = z × x`
  completes a right-handed set. A *station* is a value of `x`, so stations grow
  from the engines toward the nose.
- **Altitude** is height above the ellipsoid. An atmosphere is layered on level
  surfaces, and the IAU ellipsoid of Mars is not one: read there, the air is up
  to 18 percent too thin near the poles. Whatever feeds `state_at_altitude`
  takes its altitude from `Planet::mars().with_level_flattening()`.
- **Angle of attack** `alpha = atan2(w, u)` and **sideslip**
  `beta = asin(v / V)` for the velocity `(u, v, w)` of the vehicle relative to
  the air, in body components. Positive `alpha` puts the wind on the heat
  shield.
- **Bank angle** turns the lift about the air-relative velocity, from the
  vertical plane toward the right of an observer looking along the velocity.
- **Attitude** is a unit quaternion in SU(2), scalar first, Hamilton, active,
  body to inertial, `q2 q1` applying `q1` first (story 08). Wie is scalar-last:
  convert through a named adapter, never in passing.
- **Angular velocity** is that of B relative to I, in body components.
- **Chamber pressure** `p_c` is the stagnation pressure at the nozzle entrance,
  absolute. The pressure at the injector face is a result and may lie on either
  side of it: 3 percent above for injection at rest, 2 percent below in a
  gas-gas injector whose jets carry momentum.
- **Mixture ratio** is oxidizer over fuel by mass, of the whole engine. In a
  full-flow engine the two streams that meet at the injector are themselves
  mixtures, so their ratio is a different number with a different name.
- **Gimbal.** Deflections `(pitch, yaw)` turn the thrust direction from `+x` by
  a right-handed rotation about `+y` and then about `+z`:
  `d = (cos p cos y, cos p sin y, -sin p)`.

## Shared types

These cross module boundaries, so their names and fields are fixed. A module may
add to them; it may not rename or repurpose them. `T: RealField` in Rust,
`std::floating_point Field` in C++.

```rust
// cosmos_atmosphere::planet
pub struct Planet<T>
{
  pub gravitational_parameter: T,  // m^3/s^2
  pub equatorial_radius: T,        // m
  pub flattening: T,               // (a - b) / a
  pub second_zonal_harmonic: T,    // J2, unnormalized, positive when oblate
  pub rotation_rate: T,            // rad/s about +Z
  pub standard_gravity: T,         // m/s^2, the g0 of geopotential altitude
}
Planet::earth(); Planet::mars();
pub fn gravitational_acceleration(planet: &Planet<T>, position: &Vector3<T>) -> Vector3<T>; // central + J2
pub struct GeodeticPosition<T> { pub latitude: T, pub longitude: T, pub altitude: T }
pub fn geodetic_position(planet: &Planet<T>, position: &Vector3<T>) -> GeodeticPosition<T>;
pub fn position_from_geodetic(planet: &Planet<T>, geodetic: &GeodeticPosition<T>) -> Vector3<T>;
pub fn east_north_up(geodetic: &GeodeticPosition<T>) -> Matrix3<T>;  // rows are E, N, U
pub fn surface_frame_velocity(planet: &Planet<T>, position: &Vector3<T>) -> Vector3<T>; // Omega x r

// cosmos_atmosphere::planetary_atmosphere
pub struct AtmosphereState<T>
{
  pub temperature: T, pub pressure: T, pub density: T, pub molar_mass: T,
  pub heat_capacity_ratio: T, pub speed_of_sound: T,
  pub dynamic_viscosity: T, pub mean_free_path: T,
}
pub struct PlanetaryAtmosphere<T> { /* fixed-capacity arrays only */ }
impl PlanetaryAtmosphere<T> { pub fn state_at_altitude(&self, altitude: T) -> AtmosphereState<T>; }
earth::us_standard_atmosphere_1976(); mars::reference_atmosphere(/* season, dust */);

// cosmos_atmosphere::flight_condition
pub struct FlightCondition<T>
{
  pub altitude: T,
  pub air_relative_velocity: Vector3<T>, // vehicle minus air, inertial components
  pub airspeed: T, pub dynamic_pressure: T, pub mach: T,
  pub atmosphere: AtmosphereState<T>,
}
pub fn flight_condition(planet, atmosphere, wind_inertial: &Vector3<T>, position, velocity) -> FlightCondition<T>;

// cosmos_propulsion::liquid_engine::flight_engine
pub struct FlightEngine<T>
{
  pub design_chamber_pressure: T, pub throat_area: T, pub exit_area: T,
  pub characteristic_velocity: T,        // delivered, m/s
  pub heat_capacity_ratio: T,            // effective, for the expansion
  pub thrust_coefficient_efficiency: T,
  pub mixture_ratio: T,                  // oxidizer / fuel by mass
  pub minimum_throttle: T, pub maximum_throttle: T, // of design chamber pressure
  pub throttle_time_constant: T,         // s, first-order chamber-pressure lag
}
pub struct EngineOutput<T> { pub thrust: T, pub mass_flow: T, pub exit_pressure: T, pub separated: bool }
pub fn engine_output(engine: &FlightEngine<T>, chamber_pressure: T, ambient_pressure: T) -> EngineOutput<T>;

// cosmos_flight::guidance. A law is a pure function of these; memory it needs
// is a small plain state that goes in and comes out.
pub struct NavigationState<T> { /* time, position, velocity, air_relative_velocity, quaternion, angular_velocity, mass, altitude, ambient_pressure, dynamic_pressure, mach */ }
pub struct EngineCapability<T> { pub vacuum_thrust: T, pub exit_area: T, pub mass_flow: T, pub minimum_throttle: T, pub maximum_throttle: T }
pub fn attitude_from_nose(nose: &Vector3<T>, shield: &Vector3<T>) -> Quaternion<T>;
pub fn attitude_from_wind_angles(air_relative_velocity: &Vector3<T>, up: &Vector3<T>, angle_of_attack: T, bank_angle: T) -> Quaternion<T>;

// cosmos_dynamics::flexible_body, N generalized coordinates
pub struct MassParticle<T, const N: usize> { pub mass: T, pub position: Vector3<T>, pub mode_shapes: [Vector3<T>; N] }
pub struct ShapeIntegrals<T, const N: usize> { /* linear in the particle masses */ }
pub struct StructuralModel<T, const N: usize> { pub stiffness: [[T; N]; N], pub damping: [[T; N]; N] }
pub struct InternalFlow<T> { /* propellant drain and exhaust, for the variable-mass terms */ }
pub struct FlexibleState<T, const N: usize>
{
  pub position: Vector3<T>, pub velocity: Vector3<T>,           // of O, inertial components
  pub quaternion: Quaternion<T>, pub angular_velocity: Vector3<T>, // body components
  pub generalized_displacement: [T; N], pub generalized_velocity: [T; N],
}
pub struct GeneralizedForce<T, const N: usize> { pub force: Vector3<T>, pub torque: Vector3<T>, pub generalized: [T; N] } // body, about O
```

## The flexible six-degree-of-freedom equations

The vehicle is a set of particles `m_k` at `p_k = rho_k + Phi_k eta`, with
`Phi_k` the `3 x N` matrix of assumed shapes. Bending, axial and torsional modes
and the lateral displacement of each slosh mass are all generalized coordinates
`eta`. A particle's velocity is `V_O + omega x p_k + Phi_k eta'`, and Kane's
equations with partial velocities `J_k = [1, -hat(p_k), Phi_k]` give, in body
components, with `a_O` the inertial acceleration of O:

```text
[ m 1     -hat(s)   S  ] [ a_O    ]   [ F - w x (w x s) - 2 w x (S eta')          ]
[ hat(s)    J       H  ] [ omega' ] = [ T - w x (J w) - 2 sum m p x (w x Phi eta') ]
[ S^T      H^T      M  ] [ eta''  ]   [ Q - K eta - C eta' + (1/2) w^T (dJ/d eta) w
                                         - 2 sum m Phi^T (w x Phi eta')            ]

s = sum m p,  S = sum m Phi,  J = sum m (|p|^2 1 - p p^T),
H = sum m hat(p) Phi,  M = sum m Phi^T Phi
```

For the particle system these are exact at finite `eta`, so with no load, no
damping and no mass flow they conserve linear momentum, angular momentum and
energy. That is the module's main test.

Four choices follow:

- **Assumed shapes are a basis, not the modes of the moment.** The mode shapes
  come from one reference loading. As propellant drains, `M` and the coupling
  change with the particle masses, `K` stays, and the instantaneous modes come
  out of the equations.
- **Rotary inertia comes from rings of particles**, displaced by beam kinematics
  `(-y v' - z w', v, w)`, not from an added inertia tensor. The system stays a
  particle system, so the conservation laws stay exact.
- **Variable mass.** With quasi-steady internal flow, mass leaving at rate
  `mdot` through `r_e`, and `s'_m`, `J'_m` the rates of `s` and `J` from drain
  alone, the drain adds `-2 w x (s'_m + mdot r_e)` to the force and
  `-(J'_m w + mdot r_e x (w x r_e))` to the torque. The thrust is an external
  force `F_e` at `r_e`.

- **Thrust follows the structure and softens it.** The engine mount turns with
  the bent structure, so the direction of thrust is the gimbal angles plus the
  slope of the shapes at the mount. The axial load that thrust and inertia put
  in the structure lowers its bending stiffness through the foreshortening
  `(1/2) int v'^2 dx`, which linear shapes leave out. The two effects have
  opposite signs: with the first alone, thrust would raise the bending
  frequency. They are therefore applied together, by
  `cosmos_flight::simulation`, which knows the load.

With `a` the axial component of the acceleration that an accelerometer reads,
each mass `m_k` at station `x_k` moves down by `(1/2) int_0^{x_k} v'^2 dx` in the
apparent gravity `a`, so the stiffness becomes `K - a G` with

```text
G_ij = sum_k m_k int_0^{x_k} (v_i' v_j' + w_i' w_j') dx.
```

A liquid counts at its own station, not at the tank bottom: on a bent wall the
liquid pressure `p` pushes sideways with `-(p A v')'` per length, which loads the
beam exactly as the compression `p A` of a solid column would. Ullage pressure
drops out, because the tension it puts in the wall of a closed tank cancels it. A
slosh mass `m_s` with coordinate `eta` adds the symmetric coupling
`-a m_s v_i'(x_s)` between `eta` and bending: a tank that tilts by `v'` moves the
rest position of the liquid. Check: for a shape that is a rigid rotation,
`v = x`, these terms must return what the rigid rows of the equations give.

## The flight layer

`cosmos_flight::simulation` joins the modules. It holds no physics that belongs to
one of them.

- **Vehicle.** Plain data, built on the host, read by every flight: the shape
  integrals of the dry structure; per tank a table over the propellant mass of the
  integrals of its contents, of `G` and of the slosh parameters; the structural
  model; the engine cluster with its flight engines and gimbal actuators; the
  aerodynamic strips and surfaces with the shapes at their stations. Integrals are
  linear in the particle masses, so blending two knots of a table is itself a
  possible mass distribution: the mass matrix stays positive definite, and the
  drain rate is the exact derivative of the blend.
- **State.** `FlexibleState`, propellant masses, chamber pressures, gimbal and
  surface deflections, and the memory of filters and guidance.
- **Step.** At a fixed control period: navigation, guidance, attitude control,
  allocation to engines, surfaces and jets. Between control updates: classical RK4
  on the flexible state with loads evaluated at every stage. Engine and actuator
  states advance by their exact solutions for a held command, so the stages read
  them at the right times and the order of the integration is kept.
- **Phases are code.** `fly_phase(vehicle, environment, settings, state, law, end,
  recorder)` flies until the end condition holds. The guidance law and the end
  condition are functors, in C++ usable in a kernel. A scenario is a sequence of
  such calls; there is no table of modes to interpret.
- **A flight can pause.** After any number of control periods a phase returns, and
  goes on later from plain data with the same bits: state, memories, phase number.
  The GPU flies a long mission in many short launches, because a display on the
  same card ends a kernel that runs for seconds, and a host can save a flight.
- **Records.** On the host a time history; on the device a `FlightSummary` of
  peaks (dynamic pressure, load factor, heat flux, bending), integrals, the state
  at the end, and the time spent outside the range of any model.

## Rules every module meets

1. **Derivation first.** `documents/derivations/<Note>.md` states the physical
   system, the property the method exploits, every symbol with its unit, every
   constant with its source, and every assumption at the step that uses it.
2. **Rust first**, generic over `cosmos_numerical::field::RealField`. Scenario
   data may be `f64`. No `unsafe`.
3. **Names.** Mathematical nouns are types, constants are named and validated,
   and a literal in a function body appears in the note and in a test. Fallible
   construction returns `Result` in Rust and throws `std::invalid_argument` in
   C++.
4. **Tests follow from the mathematics**: conservation, limits, symmetry,
   observed order of convergence, closed forms, an independent method. A book's
   worked number is an extra check, never the reason to accept a method.
5. **C++ twin** in `Cosmos/Source`, header-only, tested in
   `UnitTests/**/<Module>_tests.cpp` (target `CheckVehicle`).
6. **Golden vectors.** C++ emits, Rust reads, the test states its tolerance.
   Never edit a golden file, and never regenerate one to make a comparison pass:
   a disagreement is a finding.
7. **Citations.** `citations.json` in the module's Rust directory, or
   `<file>.citations.json` beside a single-file module, checked by
   `Cosmos/Rust/tools/check_citations.py`.
8. **No invented numbers.** A value with no source is a required input. A value
   that is an estimate says so where it is defined, and says why.
9. **Determinism.** Same inputs, same bits, within one build. A random stream is
   an explicit argument.

Two-space indent, opening brace on its own line, 80 columns, spelled-out names.
Do not run `cargo fmt`: it cannot keep the braces.

### Host and device

A header that a CUDA kernel uses marks its functions `COSMOS_HOST_DEVICE`
(`Utilities/HostDevice.h`), holds its data in trivially copyable aggregates with
C arrays of fixed capacity, and does not throw, allocate or recurse in a marked
function. Validation that throws lives in an unmarked factory. The modules this
covers: fixed-size algebra, Cholesky, RK4, planet, atmosphere, wind, flight
condition, aerodynamics, flight engine, slosh, flexible body, gimbal, attitude
control, chemical equilibrium, guidance, and the flight step.

A batch is a work object: plain data with a host/device `operator()(int index)` that
computes one item and writes only what belongs to it. `Utilities/Batch.h` runs it in
a loop or on host threads, and `Cosmos/SourceCUDA/Utilities/BatchOnDevice.h` holds
the one kernel that runs it on the GPU. So the host tests cover what the GPU runs,
and a speedup compares two runs of the same work.

nvcc is stricter than a host compiler, and clang does not notice all of it. In a
marked function (CUDA C++ Programming Guide 13.0.2, chapter 18):

- Do not call a `constexpr` function that is not marked itself. That covers
  `std::min`, `std::max`, `std::clamp`, `std::swap`, `std::array::operator[]` and
  `std::numeric_limits<T>::epsilon()`. Use a ternary or `std::fmin` and
  `std::fmax`, C arrays, and `Utilities::MACHINE_EPSILON<Field>`.
- A scalar `inline constexpr` constant at namespace scope may be read by value, not
  bound to a reference. An array or an object there may not be used at all: put
  `static constexpr Field table[]` inside the marked function, or carry the table
  in the aggregate.
- No `long double`. Convert an integer before a mathematical function takes it.
- Kernels are free functions that take trivially copyable aggregates by value.

## Build and test

```bash
# Rust
cd Cosmos/Rust && cargo test -p cosmos_atmosphere -p cosmos_propulsion \
  -p cosmos_dynamics -p cosmos_aerodynamics -p cosmos_flight

# C++ (CMake 4 needs the policy flag for the pinned GoogleTest)
cmake -S Cosmos/Source -B Cosmos/BuildGcc -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build Cosmos/BuildGcc --target CheckVehicle && Cosmos/BuildGcc/CheckVehicle

# golden vectors, from the C++ side only
Cosmos/Rust/tools/emit_vehicle_golden.sh <module>

# citations; with a corpus root, every cited equation tag must resolve
python3 Cosmos/Rust/tools/check_citations.py [--corpus-root DIRECTORY]
```
