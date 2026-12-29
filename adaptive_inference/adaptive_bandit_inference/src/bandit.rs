//! Adaptive bandit assignment policies and doubly robust score construction.
//!
//! Pure safe Rust (module-level `#![forbid(unsafe_code)]`, no macros). Every
//! floating-point expression is written in the same operation order as the
//! Python reference in `src/adaptive_bandit_inference/reference.py` so that
//! both implementations agree pointwise on identical uniform arrays.

#![forbid(unsafe_code)]

/// Prior mean of the regularized arm-mean estimator.
pub const PRIOR_MEAN: f64 = 0.5;

/// Randomization policy for the two-arm online experiment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    /// Softmax (Boltzmann) probabilities mixed with `eps_explore` uniform draws.
    Adaptive,
    /// Uniform randomization `pi_0 = pi_1 = 0.5` at every step.
    Uniform,
}

impl Policy {
    /// Parse the configuration string `"adaptive"` or `"uniform"`.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "adaptive" => Ok(Policy::Adaptive),
            "uniform" => Ok(Policy::Uniform),
            other => Err(format!(
                "policy must be 'adaptive' or 'uniform', got {other:?}"
            )),
        }
    }

    /// Canonical configuration name.
    pub fn as_str(self) -> &'static str {
        match self {
            Policy::Adaptive => "adaptive",
            Policy::Uniform => "uniform",
        }
    }
}

/// Predictable lower bound `pi_min` on both arm propensities.
///
/// Adaptive: `pi_a = (1 - eps) * soft_a + eps / 2 >= eps / 2`.
/// Uniform: `pi_a = 0.5` identically.
pub fn propensity_lower_bound(policy: Policy, eps_explore: f64) -> f64 {
    match policy {
        Policy::Adaptive => eps_explore * 0.5,
        Policy::Uniform => 0.5,
    }
}

/// Worst-case absolute AIPW score bound `B = 1 / pi_min`.
///
/// For every step and every history, `D_i = phi_{i,1} - phi_{i,0}` satisfies
/// `|D_i| <= 1 / pi_min`; see README for the case split.
pub fn score_bound(policy: Policy, eps_explore: f64) -> f64 {
    1.0 / propensity_lower_bound(policy, eps_explore)
}

/// Predictable arm propensities `(pi_0, pi_1)` from pre-action arm means.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Propensities {
    pub pi0: f64,
    pub pi1: f64,
}

/// Compute `F_{i-1}`-measurable propensities from regularized arm means.
pub fn propensities(policy: Policy, eta: f64, eps_explore: f64, m0: f64, m1: f64) -> Propensities {
    match policy {
        Policy::Uniform => Propensities { pi0: 0.5, pi1: 0.5 },
        Policy::Adaptive => {
            let m_max = if m1 >= m0 { m1 } else { m0 };
            let w0 = (eta * (m0 - m_max)).exp();
            let w1 = (eta * (m1 - m_max)).exp();
            let denom = w0 + w1;
            let soft0 = w0 / denom;
            let soft1 = w1 / denom;
            let one_minus_eps = 1.0 - eps_explore;
            let half_eps = eps_explore * 0.5;
            Propensities {
                pi0: one_minus_eps * soft0 + half_eps,
                pi1: one_minus_eps * soft1 + half_eps,
            }
        }
    }
}

/// Regularized arm means from observations strictly before the current step.
pub fn regularized_means(sum_y: [f64; 2], counts: [u64; 2], prior_strength: f64) -> (f64, f64) {
    let prior_term = prior_strength * PRIOR_MEAN;
    let m0 = (sum_y[0] + prior_term) / (counts[0] as f64 + prior_strength);
    let m1 = (sum_y[1] + prior_term) / (counts[1] as f64 + prior_strength);
    (m0, m1)
}

/// Arm draw: `1` if `u_select < pi_1`, otherwise `0`.
#[inline]
pub fn select_arm(pi1: f64, u_select: f64) -> usize {
    if u_select < pi1 {
        1
    } else {
        0
    }
}

/// Bernoulli reward draw `1{u_reward < p_arm}`.
#[inline]
pub fn draw_reward(arm: usize, p0: f64, p1: f64, u_reward: f64) -> f64 {
    let p = if arm == 1 { p1 } else { p0 };
    if u_reward < p {
        1.0
    } else {
        0.0
    }
}

/// Per-observation AIPW scores `(phi_0, phi_1)`.
///
/// `phi_{i,a} = m_{a,i} + 1{A_i = a} / pi_i * (Y_i - m_{a,i})`.
#[inline]
pub fn aipw_scores(arm: usize, prop: f64, y: f64, m0: f64, m1: f64) -> (f64, f64) {
    if arm == 1 {
        (m0, m1 + (y - m1) / prop)
    } else {
        (m0 + (y - m0) / prop, m1)
    }
}

/// Naive difference-in-means and its Wald standard error from running sums.
///
/// Returns `(estimate, se)`. With fewer than two observations in either arm
/// the standard error is defined as `0.0`; an empty arm contributes mean `0.0`.
#[inline]
pub fn naive_estimate_and_se(sum_y: [f64; 2], counts: [u64; 2]) -> (f64, f64) {
    let c0 = counts[0] as f64;
    let c1 = counts[1] as f64;
    let mean0 = if counts[0] > 0 { sum_y[0] / c0 } else { 0.0 };
    let mean1 = if counts[1] > 0 { sum_y[1] / c1 } else { 0.0 };
    let estimate = mean1 - mean0;
    let se = if counts[0] >= 2 && counts[1] >= 2 {
        let var0 = ((sum_y[0] - sum_y[0] * sum_y[0] / c0) / (c0 - 1.0)).max(0.0);
        let var1 = ((sum_y[1] - sum_y[1] * sum_y[1] / c1) / (c1 - 1.0)).max(0.0);
        (var1 / c1 + var0 / c0).sqrt()
    } else {
        0.0
    };
    (estimate, se)
}

/// Sample variance `(sum_sq - sum^2 / n) / (n - 1)` clamped at zero.
#[inline]
pub fn sample_variance(sum: f64, sum_sq: f64, n: usize) -> f64 {
    let n_f = n as f64;
    ((sum_sq - sum * sum / n_f) / (n_f - 1.0)).max(0.0)
}

/// Wald standard error of a running mean from its sum, sum of squares and `n`.
#[inline]
pub fn wald_se(sum: f64, sum_sq: f64, n: usize) -> f64 {
    (sample_variance(sum, sum_sq, n) / n as f64).sqrt()
}
