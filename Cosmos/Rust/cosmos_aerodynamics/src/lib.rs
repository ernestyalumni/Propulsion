//! Aerodynamic loads distributed along a launch or entry vehicle. Twin of
//! `Cosmos/Source/Aerodynamics`, whose headers the CUDA kernels share.
//!
//! Loads are computed strip by strip from the local relative wind, so bending
//! of the vehicle changes them and they force the bending in turn.

// Index loops mirror the subscripted equations and the C++ twin.
#![allow(clippy::needless_range_loop)]
