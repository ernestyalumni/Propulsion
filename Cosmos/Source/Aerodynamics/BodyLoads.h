//------------------------------------------------------------------------------
/// \file BodyLoads.h
/// \brief The load on each part of a vehicle in every regime: the entry point
///   of the module. Note, sections 4 to 9.
///
/// The laws of the other headers are joined here: slender body to Newtonian
/// flow in Mach number, eq. (23), and continuum to free-molecular flow in
/// Knudsen number, eq. (29).
///
/// BodyAerodynamics is plain data. Build it on the host, read it in a kernel
/// through a pointer: its tables take 5 kB, and the parameters of a kernel have
/// room for 4096 bytes.
///
/// Derivation: documents/derivations/StripAerodynamics.md. Equation numbers are
/// the note's. Rust twin: cosmos_aerodynamics::body_loads.
//------------------------------------------------------------------------------
#ifndef AERODYNAMICS_BODY_LOADS_H
#define AERODYNAMICS_BODY_LOADS_H

#include "Aerodynamics/AxialForce.h"
#include "Aerodynamics/Blending.h"
#include "Aerodynamics/Coefficients.h"
#include "Aerodynamics/CompressibleFlow.h"
#include "Aerodynamics/Environment.h"
#include "Aerodynamics/Flap.h"
#include "Aerodynamics/FreeMolecular.h"
#include "Aerodynamics/GridFin.h"
#include "Aerodynamics/Newtonian.h"
#include "Aerodynamics/SlenderBody.h"
#include "Aerodynamics/Strip.h"
#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <stdexcept>
#include <type_traits>

namespace Aerodynamics
{

/// What the laws need to know of the flow at one point of the vehicle.
template <std::floating_point Field = double>
struct StreamNumbers
{
  Field speed;                   // V, m/s
  Field crossflow_speed;         // W, m/s
  Field dynamic_pressure;        // q, Pa
  Field axial_dynamic_pressure;  // q_a, Pa
  Field crossflow_dynamic_pressure;  // q_n, Pa
  Field mach;
  Field axial_mach;
  Field crossflow_mach;
  Field axial_direction;         // sign(u), 0 without axial speed

  COSMOS_HOST_DEVICE static StreamNumbers create(
    const Vector3<Field>& velocity,
    const Atmosphere::AtmosphereState<Field>& air)
  {
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    const Field half_density {static_cast<Field>(0.5) * air.density};
    const Field speed {Algebra::FixedSize::norm(velocity)};
    const Field axial_speed {std::abs(velocity[0])};
    const Field crossflow_speed {
      std::sqrt(velocity[1] * velocity[1] + velocity[2] * velocity[2])};
    return StreamNumbers {
      speed,
      crossflow_speed,
      half_density * speed * speed,
      half_density * axial_speed * axial_speed,
      half_density * crossflow_speed * crossflow_speed,
      speed / air.speed_of_sound,
      axial_speed / air.speed_of_sound,
      crossflow_speed / air.speed_of_sound,
      velocity[0] > zero ? one : (velocity[0] < zero ? -one : zero)};
  }
};

/// The aerodynamics of one vehicle: its reference sizes and the coefficients.
template <std::floating_point Field = double>
struct BodyAerodynamics
{
  Field diameter_;          // D, m
  Field length_;            // l, m
  Field low_speed_factor_;  // eta_0(l / D) of eq. (16)
  AerodynamicCoefficients<Field> coefficients_;

  /// Host only. From the largest diameter and the length of the body in m.
  /// \throws std::invalid_argument unless both are positive and finite.
  static BodyAerodynamics create(
    const Field diameter,
    const Field length,
    const AerodynamicCoefficients<Field>& coefficients)
  {
    const Field zero {static_cast<Field>(0)};
    if (!(diameter > zero) || !std::isfinite(diameter) ||
      !(length > zero) || !std::isfinite(length))
    {
      throw std::invalid_argument("BodyAerodynamics: length not positive");
    }
    return BodyAerodynamics {
      diameter,
      length,
      coefficients.low_speed_end_factor.value(std::log(length / diameter)),
      coefficients};
  }

  COSMOS_HOST_DEVICE Field diameter() const
  {
    return diameter_;
  }

  COSMOS_HOST_DEVICE Field length() const
  {
    return length_;
  }

  COSMOS_HOST_DEVICE const AerodynamicCoefficients<Field>& coefficients() const
  {
    return coefficients_;
  }

  /// Share of free-molecular flow, eq. (28), at the Knudsen number on the
  /// diameter.
  COSMOS_HOST_DEVICE BridgingWeights<Field> bridging(
    const AerodynamicEnvironment<Field>& environment) const
  {
    return bridging_weights(
      environment.atmosphere.mean_free_path / diameter_);
  }

  /// The load on a strip about the axis at its station, body components.
  COSMOS_HOST_DEVICE AerodynamicLoad<Field> strip_load(
    const AerodynamicStrip<Field>& strip,
    const LocalFlow<Field>& flow,
    const AerodynamicEnvironment<Field>& environment) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    const BridgingWeights<Field> share {bridging(environment)};
    const AerodynamicLoad<Field> continuum {
      share.normal < one || share.axial < one ?
        continuum_strip_load(strip, flow, environment) :
        AerodynamicLoad<Field>::zero()};
    if (share.normal == zero && share.axial == zero)
    {
      return continuum;
    }
    return bridged(
      continuum,
      MolecularStream<Field>::create(flow.velocity, environment).strip_load(
        strip),
      share);
  }

  /// The load on a flat end about its centre. The thrust itself is not in it.
  COSMOS_HOST_DEVICE AerodynamicLoad<Field> end_face_load(
    const EndFace<Field>& face,
    const Vector3<Field>& velocity,
    const EngineExhaust<Field>& exhaust,
    const AerodynamicEnvironment<Field>& environment) const
  {
    const Field zero {static_cast<Field>(0)};
    const StreamNumbers<Field> stream {
      StreamNumbers<Field>::create(velocity, environment.atmosphere)};
    AerodynamicLoad<Field> continuum {AerodynamicLoad<Field>::zero()};
    if (stream.speed != zero)
    {
      continuum.force = velocity[0] * face.outward() > zero ?
        leading_face_force(face, velocity, stream, exhaust, environment) :
        trailing_face_force(face, stream, exhaust, environment);
    }
    const BridgingWeights<Field> share {bridging(environment)};
    if (share.normal == zero && share.axial == zero)
    {
      return continuum;
    }
    const Vector3<Field> normal {{face.outward(), zero, zero}};
    const AerodynamicLoad<Field> molecular {
      Algebra::FixedSize::scale(
        MolecularStream<Field>::create(velocity, environment).traction(normal),
        face.area()),
      Algebra::FixedSize::zero_vector<Field>()};
    return bridged(continuum, molecular, share);
  }

  /// The load on a flap about its hinge position, from the velocity of its
  /// centroid.
  COSMOS_HOST_DEVICE FlapLoad<Field> flap_load(
    const FlapSurface<Field>& flap,
    const Field deflection,
    const Vector3<Field>& velocity_of_centroid,
    const AerodynamicEnvironment<Field>& environment) const
  {
    using namespace Algebra::FixedSize;
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    const Atmosphere::AtmosphereState<Field>& air {environment.atmosphere};
    const Vector3<Field>& velocity {velocity_of_centroid};
    const SurfaceAxes<Field> at {flap.axes(deflection)};
    const StreamNumbers<Field> stream {
      StreamNumbers<Field>::create(velocity, air)};

    Field normal_force {zero};
    if (stream.speed != zero)
    {
      const Field normal_speed {dot(velocity, at.normal)};
      const Field coefficient {plate_normal_force_coefficient(
        stream.mach,
        minimum(std::abs(normal_speed) / stream.speed, one),
        coefficients_.plate_level.value(stream.mach),
        air.heat_capacity_ratio)};
      const Field size {stream.dynamic_pressure * flap.area * coefficient};
      // The plate is pushed away from the side that leads.
      normal_force = normal_speed < zero ? size : -size;
    }
    const BridgingWeights<Field> share {bridging(environment)};
    const Vector3<Field> continuum {
      scale(at.normal, (one - share.normal) * normal_force)};
    AerodynamicLoad<Field> load {
      continuum,
      cross(flap.center_of_pressure(deflection, velocity), continuum)};
    if (share.normal != zero || share.axial != zero)
    {
      const Vector3<Field> traction {scale(
        MolecularStream<Field>::create(velocity, environment).plate_traction(
          at.normal),
        flap.area)};
      const Field along_normal {dot(traction, at.normal)};
      const Vector3<Field> molecular {add_scaled(
        scale(at.normal, share.normal * along_normal),
        share.axial,
        add_scaled(traction, -along_normal, at.normal))};
      load = load.add(AerodynamicLoad<Field> {
        molecular,
        cross(scale(at.along, flap.centroid_distance), molecular)});
    }
    return FlapLoad<Field> {load, dot(flap.hinge_axis, load.moment)};
  }

  /// The force on a grid fin at its position, eq. (37), N.
  COSMOS_HOST_DEVICE Vector3<Field> grid_fin_force(
    const GridFin<Field>& fin,
    const Field deflection,
    const Vector3<Field>& velocity,
    const AerodynamicEnvironment<Field>& environment) const
  {
    const Atmosphere::AtmosphereState<Field>& air {environment.atmosphere};
    const Field mach {Algebra::FixedSize::norm(velocity) / air.speed_of_sound};
    return fin.force(
      deflection,
      velocity,
      air.density,
      coefficients_.grid_fin_normal_slope,
      coefficients_.grid_fin_axial.value(mach));
  }

  /// C_b of eq. (20), negative, from the axial Mach number.
  COSMOS_HOST_DEVICE Field lee_pressure_coefficient(
    const Field axial_mach,
    const Field heat_capacity_ratio) const
  {
    return -minimum(
      coefficients_.base_suction.value(axial_mach),
      vacuum_pressure_coefficient(axial_mach, heat_capacity_ratio));
  }

  /// w of eq. (23).
  COSMOS_HOST_DEVICE static Field newtonian_share(const Field mach)
  {
    return smooth_step(
      mach,
      static_cast<Field>(newtonian_blend_start_mach),
      static_cast<Field>(newtonian_blend_end_mach));
  }

  /// Eq. (29).
  COSMOS_HOST_DEVICE static AerodynamicLoad<Field> bridged(
    const AerodynamicLoad<Field>& continuum,
    const AerodynamicLoad<Field>& molecular,
    const BridgingWeights<Field>& share)
  {
    const Field one {static_cast<Field>(1)};
    AerodynamicLoad<Field> load {AerodynamicLoad<Field>::zero()};
    for (int i {0}; i < 3; ++i)
    {
      const Field weight {i == 0 ? share.axial : share.normal};
      load.force[i] = (one - weight) * continuum.force[i] +
        weight * molecular.force[i];
      load.moment[i] = (one - share.normal) * continuum.moment[i] +
        share.normal * molecular.moment[i];
    }
    return load;
  }

  /// Eq. (23): pressure and separation of a strip, with the friction of (17).
  COSMOS_HOST_DEVICE AerodynamicLoad<Field> continuum_strip_load(
    const AerodynamicStrip<Field>& strip,
    const LocalFlow<Field>& flow,
    const AerodynamicEnvironment<Field>& environment) const
  {
    using namespace Algebra::FixedSize;
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    const Atmosphere::AtmosphereState<Field>& air {environment.atmosphere};
    const StreamNumbers<Field> stream {
      StreamNumbers<Field>::create(flow.velocity, air)};
    if (stream.speed == zero)
    {
      return AerodynamicLoad<Field>::zero();
    }
    const Field newtonian {newtonian_share(stream.mach)};
    Vector3<Field> force {zero_vector<Field>()};
    // A share that is not a number has to show in the load.
    if (!(newtonian >= one))
    {
      force = scale(
        slender_strip_force(strip, flow, stream, air),
        one - newtonian);
    }
    if (newtonian > zero)
    {
      force = add_scaled(
        force,
        newtonian,
        newtonian_strip_force(
          strip,
          flow.velocity,
          air.density,
          stagnation_pressure_coefficient(
            stream.mach,
            air.heat_capacity_ratio)));
    }
    const Field friction {skin_friction_coefficient(
      stream.axial_mach,
      air.density * std::abs(flow.velocity[0]) * length_ /
        air.dynamic_viscosity,
      environment.wall_temperature_ratio(),
      air.temperature)};
    force[0] = force[0] - stream.axial_direction *
      stream.axial_dynamic_pressure * friction * static_cast<Field>(2) *
      std::numbers::pi_v<Field> * strip.radius * strip.length;
    return strip.pressure_load(force);
  }

  /// (12), (15) and the pressure of (17), without friction.
  COSMOS_HOST_DEVICE Vector3<Field> slender_strip_force(
    const AerodynamicStrip<Field>& strip,
    const LocalFlow<Field>& flow,
    const StreamNumbers<Field>& stream,
    const Atmosphere::AtmosphereState<Field>& air) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field two {static_cast<Field>(2)};
    const Field drag {
      coefficients_.end_factor(stream.crossflow_mach, low_speed_factor_) *
      coefficients_.crossflow_drag(
        stream.crossflow_mach,
        air.density * stream.crossflow_speed * diameter_ /
          air.dynamic_viscosity)};
    Vector3<Field> force {Algebra::FixedSize::add(
      potential_strip_force(
        strip,
        flow,
        air.density,
        ward_factor(flow.velocity[0], stream.speed)),
      crossflow_strip_force(strip, flow.velocity, air.density, drag))};

    // r_m r' L, the area over 2 pi that the slope shows to the axis.
    const Field frontal {strip.radius * strip.radius_slope * strip.length};
    const Field facing {flow.velocity[0] * strip.radius_slope};
    const Field pressure {facing < zero ?
      windward_slope_pressure_coefficient(
        stream.axial_mach,
        std::abs(strip.radius_slope) / std::sqrt(strip.slant_squared()),
        air.heat_capacity_ratio) :
      lee_pressure_coefficient(stream.axial_mach, air.heat_capacity_ratio)};
    force[0] = stream.axial_dynamic_pressure * pressure * two *
        std::numbers::pi_v<Field> * frontal +
      stream.crossflow_dynamic_pressure *
        coefficients_.crossflow_axial_pressure.value(stream.mach) * frontal;
    return force;
  }

  /// (21) and (14), blended with the Newtonian face, less what a jet shields.
  COSMOS_HOST_DEVICE Vector3<Field> leading_face_force(
    const EndFace<Field>& face,
    const Vector3<Field>& velocity,
    const StreamNumbers<Field>& stream,
    const EngineExhaust<Field>& exhaust,
    const AerodynamicEnvironment<Field>& environment) const
  {
    const Field one {static_cast<Field>(1)};
    const Atmosphere::AtmosphereState<Field>& air {environment.atmosphere};
    const Field newtonian {newtonian_share(stream.mach)};
    const Field area {face.area()};
    const Field slender_pressure {
      stream.dynamic_pressure * leading_face_pressure_coefficient(
        stream.mach,
        std::abs(velocity[0]) / stream.speed,
        air.heat_capacity_ratio)};
    const Field newtonian_pressure {
      stream.axial_dynamic_pressure * stagnation_pressure_coefficient(
        stream.mach,
        air.heat_capacity_ratio)};
    const Field kept {coefficients_.retained_face_share.value(
      exhaust.thrust_coefficient(stream.dynamic_pressure, area))};
    Vector3<Field> force {Algebra::FixedSize::scale(
      leading_end_force(
        area,
        velocity,
        air.density,
        ward_factor(velocity[0], stream.speed)),
      one - newtonian)};
    force[0] = -face.outward() * area * kept *
      ((one - newtonian) * slender_pressure + newtonian * newtonian_pressure);
    return force;
  }

  /// (20) without engines, (22) with them.
  COSMOS_HOST_DEVICE Vector3<Field> trailing_face_force(
    const EndFace<Field>& face,
    const StreamNumbers<Field>& stream,
    const EngineExhaust<Field>& exhaust,
    const AerodynamicEnvironment<Field>& environment) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    const Field area {face.area()};
    const Field suction {-lee_pressure_coefficient(
      stream.axial_mach,
      environment.atmosphere.heat_capacity_ratio)};
    const Field firing {minimum(
      one,
      exhaust.thrust_coefficient(stream.dynamic_pressure, area))};
    const Field open_area {maximum(area - exhaust.exit_area, zero)};
    const Field effective_area {(one - firing) * area + firing *
      coefficients_.engine_on_base_ratio.value(stream.mach) * open_area};
    return Vector3<Field> {{
      face.outward() * stream.axial_dynamic_pressure * suction *
        effective_area,
      zero,
      zero}};
  }
};

static_assert(std::is_trivially_copyable_v<StreamNumbers<double>>);
static_assert(std::is_trivially_copyable_v<BodyAerodynamics<double>>);

} // namespace Aerodynamics

#endif // AERODYNAMICS_BODY_LOADS_H
