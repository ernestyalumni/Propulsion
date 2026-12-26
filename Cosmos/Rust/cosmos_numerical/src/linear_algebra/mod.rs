//! Direct solution of linear systems (NR chapter 2, read against Trefethen
//! and Bau, and Higham). Each factorization is a type that owns its factors.

pub mod cholesky;
pub mod dense_matrix;
pub mod fixed_size;
pub mod lu;
pub mod symmetric_eigen;

#[cfg(test)]
pub(crate) mod golden_tests;
