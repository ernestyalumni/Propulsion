//! Interpolation of tabulated functions.

pub mod bilinear_table;
pub mod fixed_table;
pub mod knots;
pub mod monotone_cubic;
pub mod piecewise_linear;

#[cfg(test)]
mod golden_tests;
