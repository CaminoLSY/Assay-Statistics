//! Native data-generating process (DGP) for the delayed feedback study.
//!
//! This is a faithful pure-Rust port of the simulation design in
//! `delayed_feedback_calibration.estimators.draw_replication_inputs`:
//!
//! * binary channel drawn from the normalized channel `share` weights;
//! * continuous risk score `z ~ N(0, 1)` (Box-Muller transform);
//! * event time `T ~ Exponential(rate = clip(base_rate[c] * exp(risk_slope * z), 0.05, 10.0))`;
//! * each unit drops out with probability `delay`, in which case follow-up is
//!   `Uniform(0, horizon)`, otherwise follow-up is `horizon`;
//! * selection probability `sigmoid(clip(select_intercept[c] + select_slope[c] * z, -30, 30))`;
//! * observed time `min(T, follow-up)` and observed event `T <= follow-up and T <= horizon`;
//!   unselected units carry zero time and no event.
//!
//! Randomness comes from [`crate::philox`] (Philox4x32-10) rather than
//! NumPy's PCG64, so native draws are statistically equivalent to, not
//! bit-identical with, the Python reference draws. Pointwise parity with the
//! Python estimators is verified on shared pre-drawn arrays instead.

use crate::philox::{stream_key, PhiloxRng};
use crate::{sigmoid, Scratch};

/// Minimum population accepted by the fused native engine.
pub const MIN_POPULATION: usize = 10;

/// Parameters of the delayed feedback DGP, matching the study configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DgpParams {
    pub population: usize,
    pub horizon: f64,
    pub n_bins: usize,
    pub share0: f64,
    pub share1: f64,
    pub base_rate0: f64,
    pub base_rate1: f64,
    pub select_intercept0: f64,
    pub select_intercept1: f64,
    pub select_slope0: f64,
    pub select_slope1: f64,
    pub risk_slope: f64,
    pub delay: f64,
}

impl DgpParams {
    /// Validate all scalar parameters before running any replication.
    pub fn validate(&self) -> Result<(), String> {
        if self.population < MIN_POPULATION {
            return Err(format!(
                "population must be at least {MIN_POPULATION} (got {})",
                self.population
            ));
        }
        if !self.horizon.is_finite() || self.horizon <= 0.0 {
            return Err("horizon must be finite and positive".to_string());
        }
        if self.n_bins == 0 {
            return Err("n_bins must be at least 1".to_string());
        }
        if !self.delay.is_finite() || !(0.0..1.0).contains(&self.delay) {
            return Err("delay must be finite and in [0, 1)".to_string());
        }
        let finite = [
            ("share0", self.share0),
            ("share1", self.share1),
            ("base_rate0", self.base_rate0),
            ("base_rate1", self.base_rate1),
            ("select_intercept0", self.select_intercept0),
            ("select_intercept1", self.select_intercept1),
            ("select_slope0", self.select_slope0),
            ("select_slope1", self.select_slope1),
            ("risk_slope", self.risk_slope),
        ];
        for (name, value) in finite {
            if !value.is_finite() {
                return Err(format!("{name} must be finite"));
            }
        }
        if self.share0 < 0.0 || self.share1 < 0.0 || self.share0 + self.share1 <= 0.0 {
            return Err("channel shares must be non-negative with positive sum".to_string());
        }
        if self.base_rate0 <= 0.0 || self.base_rate1 <= 0.0 {
            return Err("channel base rates must be positive".to_string());
        }
        Ok(())
    }

    /// Estimator parameter block implied by the DGP configuration.
    pub fn estimator_params(&self) -> crate::EstimatorParams {
        crate::EstimatorParams {
            horizon: self.horizon,
            n_bins: self.n_bins,
        }
    }
}

/// Draw one replication into `scratch` using the Philox stream for
/// `(seed, params.delay, rep)`.
///
/// Every unit consumes exactly seven double-precision uniforms (channel,
/// two Box-Muller normals inputs, event time, dropout indicator, follow-up
/// draw, selection indicator), so the stream layout is fixed and independent
/// of branches.
pub fn draw_into(scratch: &mut Scratch, params: &DgpParams, seed: u64, rep: u64) {
    let n = params.population;
    debug_assert_eq!(scratch.z.len(), n);
    let key = stream_key(seed, params.delay);
    let mut rng = PhiloxRng::new(key, rep);
    let total_share = params.share0 + params.share1;
    let p0 = params.share0 / total_share;
    let base_rates = [params.base_rate0, params.base_rate1];
    let intercepts = [params.select_intercept0, params.select_intercept1];
    let slopes = [params.select_slope0, params.select_slope1];
    let horizon = params.horizon;
    let delay = params.delay;
    let risk_slope = params.risk_slope;
    for i in 0..n {
        let u_channel = rng.next_f64();
        let channel = usize::from(u_channel >= p0);
        let u1 = rng.next_f64_open();
        let u2 = rng.next_f64();
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        let rate = (base_rates[channel] * (risk_slope * z).exp()).clamp(0.05, 10.0);
        let event_time = -rng.next_f64_open().ln() / rate;
        let dropout = rng.next_f64() < delay;
        let censor_uniform = rng.next_f64() * horizon;
        let followup = if dropout {
            censor_uniform.min(horizon)
        } else {
            horizon
        };
        let select_prob = sigmoid(intercepts[channel] + slopes[channel] * z);
        let selected = rng.next_f64() < select_prob;
        let raw_time = event_time.min(followup);
        let raw_event = event_time <= followup && event_time <= horizon;
        scratch.z[i] = z;
        scratch.channel[i] = channel as f64;
        scratch.selected[i] = selected;
        scratch.observed_time[i] = if selected { raw_time } else { 0.0 };
        scratch.observed_event[i] = selected && raw_event;
    }
}
