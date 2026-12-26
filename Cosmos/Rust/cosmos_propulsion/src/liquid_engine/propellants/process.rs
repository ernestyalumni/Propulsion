//! What a pump and a heated channel do to a propellant.
//!
//! Derivation: `documents/derivations/CryogenicPropellantProperties.md`
//! section 10. C++ twin: `Process.h`.

use cosmos_numerical::field::RealField;

use super::{EquilibriumState, FluidState, Propellant, PropellantError};

/// A steady adiabatic compression. Energies in J/kg.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Compression<T>
{
  /// A liquid below the critical pressure can boil if the losses are large.
  pub outlet: EquilibriumState<T>,
  /// Shaft work per mass, without the change of kinetic energy.
  pub enthalpy_rise: T,
  /// The work of the same pressure rise without losses.
  pub isentropic_enthalpy_rise: T,
}

/// Compression of a propellant to `outlet_pressure`, Pa. The isentropic
/// efficiency, in (0, 1], is the work without losses over the work.
///
/// Called with rising outlet pressures it gives the states along the way.
/// `Solid` is returned if the fluid would leave as a solid, which a loss-free
/// pump would do to methane that enters below 97 K and leaves at 800 bar.
pub fn compress<T, P>(
  propellant: &P,
  inlet: &FluidState<T>,
  outlet_pressure: T,
  isentropic_efficiency: T)
  -> Result<Compression<T>, PropellantError<T>>
where
  T: RealField,
  P: Propellant<T> + ?Sized,
{
  if !(isentropic_efficiency > T::zero())
    || !(isentropic_efficiency <= T::one())
  {
    return Err(PropellantError::InvalidArgument {
      name: "isentropic efficiency", value: isentropic_efficiency });
  }
  if !(outlet_pressure >= inlet.pressure)
  {
    return Err(PropellantError::InvalidArgument {
      name: "outlet pressure", value: outlet_pressure });
  }
  let end = propellant
    .isentropic_enthalpy(inlet.specific_entropy, outlet_pressure)?;
  let isentropic_enthalpy_rise = end - inlet.specific_enthalpy;
  let enthalpy_rise = isentropic_enthalpy_rise / isentropic_efficiency;
  let outlet = propellant.state_at_enthalpy(
    inlet.specific_enthalpy + enthalpy_rise, outlet_pressure)?;
  Ok(Compression { outlet, enthalpy_rise, isentropic_enthalpy_rise })
}

/// The state after a propellant has taken up `heat`, J/kg, and has reached
/// `outlet_pressure`, Pa. Negative heat cools it.
pub fn heat<T, P>(
  propellant: &P,
  inlet: &EquilibriumState<T>,
  heat: T,
  outlet_pressure: T)
  -> Result<EquilibriumState<T>, PropellantError<T>>
where
  T: RealField,
  P: Propellant<T> + ?Sized,
{
  propellant.state_at_enthalpy(
    inlet.specific_enthalpy() + heat, outlet_pressure)
}
