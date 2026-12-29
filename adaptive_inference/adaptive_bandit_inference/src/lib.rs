//! Parallel Rust engine for adaptive bandit assignment, doubly robust online
//! estimation, and anytime-valid confidence sequences.
//!
//! * [`bandit`] — predictable softmax + forced-exploration propensities,
//!   uniform randomization control, AIPW scores, and the worst-case score
//!   bound `B = 1 / pi_min`.
//! * [`cs`] — closed-form Gaussian-mixture e-value confidence sequence,
//!   Wald interval checks, and 128-bit peek masks.
//! * [`sim`] — sequential per-replication simulation with streaming
//!   all-`t` violation checks and a Rayon batch driver that is bit-exact
//!   identical across thread counts.
//!
//! The three core modules are pure safe Rust (`#![forbid(unsafe_code)]`); the
//! PyO3 binding layer lives in `python.rs` behind the optional `python`
//! feature enabled by maturin.

pub mod bandit;
pub mod cs;
pub mod sim;

#[cfg(feature = "python")]
mod python;

#[cfg(test)]
mod tests;
