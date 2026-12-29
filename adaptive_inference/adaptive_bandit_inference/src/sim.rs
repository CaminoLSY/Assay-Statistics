//! Sequential simulation, online estimator updates, streaming anytime-valid
//! checks, and Rayon-parallel replication driver.
//!
//! Pure safe Rust (module-level `#![forbid(unsafe_code)]`, no macros). Each
//! replication is an independent sequential loop over `(u_select, u_reward)`
//! pairs; replications are independent and collected by index, so outputs are
//! bit-exact identical for every thread count.

#![forbid(unsafe_code)]

use rayon::prelude::*;

use crate::bandit::{
    aipw_scores, draw_reward, naive_estimate_and_se, propensities, propensity_lower_bound,
    regularized_means, score_bound, select_arm, wald_se, Policy,
};
use crate::cs::{cs_contains_sum, prefix_keep_mask, wald_contains, MaskPair, MAX_PEEKS};

/// Minimum horizon accepted by the public simulation API.
pub const MIN_HORIZON: usize = 10;

/// Upper bound on worker threads accepted by the batch driver.
pub const MAX_THREADS: usize = 256;

/// Final estimates per replication: `[naive, ipw, aipw]`.
pub const N_ESTIMATORS: usize = 3;

/// Final Wald standard errors per replication: `[naive, ipw, aipw]`.
pub const N_SE: usize = 3;

/// Scalar parameters of one experiment cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimParams {
    /// Number of online steps `T`.
    pub horizon: usize,
    /// True reward probability of arm 0.
    pub p0: f64,
    /// True reward probability of arm 1.
    pub p1: f64,
    /// Randomization policy.
    pub policy: Policy,
    /// Softmax inverse temperature (used by the adaptive policy).
    pub eta: f64,
    /// Uniform exploration mixture weight in `(0, 1)`.
    pub eps_explore: f64,
    /// Confidence sequence miscoverage level in `(0, 1)`.
    pub alpha: f64,
    /// Gaussian-mixture scale `t_scale > 0`.
    pub t_scale: f64,
    /// Regularization strength of the predictable arm-mean estimator `> 0`.
    pub prior_strength: f64,
}

impl SimParams {
    /// Analytic target difference `delta = p1 - p0`.
    pub fn delta(&self) -> f64 {
        self.p1 - self.p0
    }

    /// Predictable propensity lower bound `pi_min`.
    pub fn pi_min(&self) -> f64 {
        propensity_lower_bound(self.policy, self.eps_explore)
    }

    /// Worst-case absolute AIPW score bound `B = 1 / pi_min`.
    pub fn bound_b(&self) -> f64 {
        score_bound(self.policy, self.eps_explore)
    }

    /// Validate all scalar parameters, returning a descriptive error otherwise.
    pub fn validate(&self) -> Result<(), String> {
        if self.horizon < MIN_HORIZON {
            return Err(format!(
                "horizon must be at least {MIN_HORIZON} (got {})",
                self.horizon
            ));
        }
        if !self.p0.is_finite() || !(0.0..=1.0).contains(&self.p0) {
            return Err("p0 must be finite and in [0, 1]".to_string());
        }
        if !self.p1.is_finite() || !(0.0..=1.0).contains(&self.p1) {
            return Err("p1 must be finite and in [0, 1]".to_string());
        }
        if !self.eta.is_finite() || self.eta < 0.0 {
            return Err("eta must be finite and non-negative".to_string());
        }
        if !self.eps_explore.is_finite() || self.eps_explore <= 0.0 || self.eps_explore >= 1.0 {
            return Err("eps_explore must be finite and strictly between 0 and 1".to_string());
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 || self.alpha >= 1.0 {
            return Err("alpha must be finite and strictly between 0 and 1".to_string());
        }
        if !self.t_scale.is_finite() || self.t_scale <= 0.0 {
            return Err("t_scale must be finite and positive".to_string());
        }
        if !self.prior_strength.is_finite() || self.prior_strength <= 0.0 {
            return Err("prior_strength must be finite and positive".to_string());
        }
        Ok(())
    }
}

/// Validate that peek times are strictly increasing inside `[2, horizon]`
/// and fit in the 128-bit [`MaskPair`] representation.
pub fn validate_peeks(peek_times: &[usize], horizon: usize) -> Result<(), String> {
    if peek_times.is_empty() {
        return Err("at least one peek time is required".to_string());
    }
    if peek_times.len() > MAX_PEEKS {
        return Err(format!("at most {MAX_PEEKS} peek times are supported"));
    }
    let mut previous = 0usize;
    for &t in peek_times {
        if t < 2 || t > horizon {
            return Err(format!("peek times must lie in [2, horizon], got {t}"));
        }
        if t <= previous {
            return Err("peek times must be strictly increasing".to_string());
        }
        previous = t;
    }
    Ok(())
}

/// Canonical evenly spaced peek schedule: `t_k = (horizon * k + n_peeks / 2) / n_peeks`
/// (integer round-half-up) for `k = 1..=n_peeks`.
pub fn peek_schedule(horizon: usize, n_peeks: usize) -> Result<Vec<usize>, String> {
    if n_peeks == 0 || n_peeks > MAX_PEEKS {
        return Err(format!("n_peeks must be between 1 and {MAX_PEEKS}"));
    }
    if horizon < 2 * n_peeks {
        return Err(format!(
            "canonical peek schedule requires horizon >= 2 * n_peeks (horizon={horizon}, n_peeks={n_peeks})"
        ));
    }
    let half = n_peeks / 2;
    let mut out = Vec::with_capacity(n_peeks);
    for k in 1..=n_peeks {
        out.push((horizon * k + half) / n_peeks);
    }
    validate_peeks(&out, horizon)?;
    Ok(out)
}

/// Resolve and validate the requested worker count.
pub fn resolve_threads(threads: Option<usize>) -> Result<usize, String> {
    match threads {
        None => {
            let available = std::thread::available_parallelism()
                .map(|value| value.get())
                .unwrap_or(1);
            Ok(available.clamp(1, MAX_THREADS))
        }
        Some(value) if value == 0 || value > MAX_THREADS => {
            Err(format!("threads must be between 1 and {MAX_THREADS}"))
        }
        Some(value) => Ok(value),
    }
}

/// Per-replication outputs in compact columnar form.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepOutput {
    pub final_estimates: [f64; N_ESTIMATORS],
    pub final_se: [f64; N_SE],
    pub naive_mask: MaskPair,
    pub aipw_mask: MaskPair,
    pub cs_mask: MaskPair,
    pub ever_miss_wald_all_t: bool,
    pub ever_miss_cs_all_t: bool,
}

/// Columnar outputs for a batch of replications.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BatchOutput {
    pub final_estimates: Vec<[f64; N_ESTIMATORS]>,
    pub final_se: Vec<[f64; N_SE]>,
    pub naive_mask: Vec<MaskPair>,
    pub aipw_mask: Vec<MaskPair>,
    pub cs_mask: Vec<MaskPair>,
    pub ever_miss_wald_all_t: Vec<bool>,
    pub ever_miss_cs_all_t: Vec<bool>,
}

/// Simulate one replication from its `(horizon, 2)` row-major uniform array.
///
/// `params` and `peek_times` are assumed validated by the caller; only the
/// uniform array length is checked here. Bitmasks set bit `k` iff the interval
/// covers `delta = p1 - p0` at `peek_times[k]`.
pub fn simulate_one(
    uniforms_rep: &[f64],
    params: &SimParams,
    peek_times: &[usize],
) -> Result<RepOutput, String> {
    let horizon = params.horizon;
    if uniforms_rep.len() != 2 * horizon {
        return Err(format!(
            "uniform replication slice has length {}, expected {}",
            uniforms_rep.len(),
            2 * horizon
        ));
    }
    let delta = params.delta();
    let bound_b = params.bound_b();
    let prior_strength = params.prior_strength;
    let n_peeks = peek_times.len();

    let mut counts = [0u64; 2];
    let mut sum_y = [0.0_f64; 2];
    let mut ipw_num = [0.0_f64; 2];
    let mut sum_d = 0.0_f64;
    let mut sum_d2 = 0.0_f64;
    let mut sum_iw2 = 0.0_f64;

    let mut naive_mask = MaskPair::default();
    let mut aipw_mask = MaskPair::default();
    let mut cs_mask = MaskPair::default();
    let mut ever_miss_wald = false;
    let mut ever_miss_cs = false;
    let mut next_peek = 0usize;

    for i in 0..horizon {
        let u_select = uniforms_rep[2 * i];
        let u_reward = uniforms_rep[2 * i + 1];

        // Predictable arm means and propensities (F_{i-1}-measurable).
        let (m0, m1) = regularized_means(sum_y, counts, prior_strength);
        let props = propensities(params.policy, params.eta, params.eps_explore, m0, m1);
        let arm = select_arm(props.pi1, u_select);
        let prop = if arm == 1 { props.pi1 } else { props.pi0 };
        let y = draw_reward(arm, params.p0, params.p1, u_reward);
        let (phi0, phi1) = aipw_scores(arm, prop, y, m0, m1);
        let d = phi1 - phi0;
        sum_d += d;
        sum_d2 += d * d;

        let iw = y / prop;
        if arm == 1 {
            counts[1] += 1;
            sum_y[1] += y;
            ipw_num[1] += iw;
        } else {
            counts[0] += 1;
            sum_y[0] += y;
            ipw_num[0] += iw;
        }
        sum_iw2 += iw * iw;

        let t = i + 1;
        if t >= 2 {
            let t_f = t as f64;
            let aipw_hat = sum_d / t_f;
            let se_a = wald_se(sum_d, sum_d2, t);
            let (naive_hat, se_n) = naive_estimate_and_se(sum_y, counts);
            let aipw_hold = wald_contains(aipw_hat, se_a, delta);
            if !ever_miss_wald && !aipw_hold {
                ever_miss_wald = true;
            }
            let cs_hold = cs_contains_sum(sum_d, t, delta, bound_b, params.t_scale, params.alpha);
            if !ever_miss_cs && !cs_hold {
                ever_miss_cs = true;
            }
            if next_peek < n_peeks && t == peek_times[next_peek] {
                if wald_contains(naive_hat, se_n, delta) {
                    naive_mask.set(next_peek);
                }
                if aipw_hold {
                    aipw_mask.set(next_peek);
                }
                if cs_hold {
                    cs_mask.set(next_peek);
                }
                next_peek += 1;
            }
        }
    }

    // Final-T estimates and Wald standard errors (defined for T >= MIN_HORIZON >= 2).
    let t_f = horizon as f64;
    let (naive_hat, se_n) = naive_estimate_and_se(sum_y, counts);
    let sum_psi = ipw_num[1] - ipw_num[0];
    let ipw_hat = sum_psi / t_f;
    let se_ipw = wald_se(sum_psi, sum_iw2, horizon);
    let aipw_hat = sum_d / t_f;
    let se_a = wald_se(sum_d, sum_d2, horizon);

    Ok(RepOutput {
        final_estimates: [naive_hat, ipw_hat, aipw_hat],
        final_se: [se_n, se_ipw, se_a],
        naive_mask,
        aipw_mask,
        cs_mask,
        ever_miss_wald_all_t: ever_miss_wald,
        ever_miss_cs_all_t: ever_miss_cs,
    })
}

/// Run `n_rep` replications laid out as flat row-major `(n_rep, horizon, 2)` uniforms.
///
/// A dedicated Rayon pool of `threads` workers evaluates replications in
/// parallel. Indexed collection preserves replication order and no floating
/// point reduction crosses replications, so the output is bit-exact identical
/// for every valid thread count.
pub fn run_replications(
    uniforms: &[f64],
    n_rep: usize,
    params: &SimParams,
    peek_times: &[usize],
    threads: Option<usize>,
) -> Result<BatchOutput, String> {
    params.validate()?;
    validate_peeks(peek_times, params.horizon)?;
    if n_rep == 0 {
        return Err("at least one replication is required".to_string());
    }
    let row_len = params
        .horizon
        .checked_mul(2)
        .ok_or_else(|| "horizon overflow".to_string())?;
    let expected = n_rep
        .checked_mul(row_len)
        .ok_or_else(|| "array size overflow".to_string())?;
    if uniforms.len() != expected {
        return Err(format!(
            "uniforms array has length {}, expected {} ({} replications x {} steps x 2)",
            uniforms.len(),
            expected,
            n_rep,
            params.horizon
        ));
    }
    let workers = resolve_threads(threads)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .map_err(|err| format!("failed to build thread pool: {err}"))?;
    let results: Vec<Result<RepOutput, String>> = pool.install(|| {
        (0..n_rep)
            .into_par_iter()
            .map(|rep| {
                let start = rep * row_len;
                simulate_one(&uniforms[start..start + row_len], params, peek_times)
            })
            .collect()
    });
    let mut out = BatchOutput {
        final_estimates: Vec::with_capacity(n_rep),
        final_se: Vec::with_capacity(n_rep),
        naive_mask: Vec::with_capacity(n_rep),
        aipw_mask: Vec::with_capacity(n_rep),
        cs_mask: Vec::with_capacity(n_rep),
        ever_miss_wald_all_t: Vec::with_capacity(n_rep),
        ever_miss_cs_all_t: Vec::with_capacity(n_rep),
    };
    for item in results {
        let row = item?;
        out.final_estimates.push(row.final_estimates);
        out.final_se.push(row.final_se);
        out.naive_mask.push(row.naive_mask);
        out.aipw_mask.push(row.aipw_mask);
        out.cs_mask.push(row.cs_mask);
        out.ever_miss_wald_all_t.push(row.ever_miss_wald_all_t);
        out.ever_miss_cs_all_t.push(row.ever_miss_cs_all_t);
    }
    Ok(out)
}

/// Simultaneous coverage over the first `k` evenly spaced peeks for a batch.
///
/// Convenience helper mirroring the Python analysis path; returns the number
/// of replications whose mask contains every bit of `prefix_keep_mask(n_peeks, k)`.
pub fn count_prefix_coverage(
    masks: &[MaskPair],
    n_peeks: usize,
    k: usize,
) -> Result<usize, String> {
    let keep = prefix_keep_mask(n_peeks, k)?;
    Ok(masks.iter().filter(|mask| mask.contains_all(&keep)).count())
}
