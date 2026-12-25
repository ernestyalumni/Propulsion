//! Planets, their gravity and their atmospheres, for vehicles that fly through
//! them. Twin of `Cosmos/Source/Atmosphere`, whose headers the CUDA kernels
//! share.
//!
//! One theorem carries both planets: a perfect gas in hydrostatic equilibrium
//! with a piecewise-linear temperature has a closed-form pressure. Earth and
//! Mars differ in their constants, not in their code.

// Index loops mirror the subscripted equations and the C++ twin.
#![allow(clippy::needless_range_loop)]

pub mod earth;
pub mod flight_condition;
pub mod gas;
pub mod hydrostatic_layers;
pub mod mars;
pub mod planet;
pub mod planetary_atmosphere;
pub mod wind;
