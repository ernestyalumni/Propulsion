//! Flexible six-degree-of-freedom flight of launch and entry vehicles. Twin of
//! `Cosmos/Source/Flight`, whose headers the CUDA kernels share.

// Index loops mirror the subscripted equations and the C++ twin.
#![allow(clippy::needless_range_loop)]

pub mod guidance;
pub mod scenarios;
pub mod simulation;
pub mod starship;
