//! Native engine for the delayed feedback calibration study.
//!
//! The crate has two verification paths sharing one pure safe-Rust estimator
//! kernel (`naive`, `ipw`, `dr`, `calibrated` and their standard errors):
//!
//! * **Pre-drawn NumPy inputs.** [`run_batch`] evaluates [`estimate_one`] on
//!   caller-supplied per-replication arrays (`run_replications` in the Python
//!   binding). This path matches the Python reference pointwise (`< 1e-12`).
//! * **Native Philox streams.** [`run_e2e_delay`] fuses the pure-Rust DGP in
//!   [`dgp`] (driven by the counter-based Philox4x32-10 generator in
//!   [`philox`]) with [`estimate_scratch`], using Rayon `map_init` so each
//!   worker reuses a preallocated [`Scratch`] across replications without
//!   per-replication heap allocations. Native draws are statistically
//!   equivalent to, not bit-identical with, NumPy draws.
//!
//! Both paths collect per-replication results by index in an explicit Rayon
//! pool, preserve replication order, and never reduce floating-point values
//! across replications, so outputs are bit-exact identical for every thread
//! count.

pub mod dgp;
pub mod philox;

use rayon::prelude::*;
use sha2::{Digest, Sha256};

/// Estimator names in output column order.
pub const METHODS: [&str; 4] = ["naive", "ipw", "dr", "calibrated"];
/// Upper bound on worker threads accepted by the batch drivers.
pub const MAX_THREADS: usize = 256;

/// Estimates and standard errors for one replication, in [`METHODS`] order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepOutput {
    pub estimates: [f64; 4],
    pub standard_errors: [f64; 4],
}

/// Study parameters needed by the estimator stage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EstimatorParams {
    pub horizon: f64,
    pub n_bins: usize,
}

/// Python `_sigmoid`: `1 / (1 + exp(-clip(x, -30, 30)))`.
#[inline]
pub(crate) fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

/// Gaussian elimination with partial pivoting for a small dense system.
fn solve_linear<const N: usize>(a: [[f64; N]; N], mut b: [f64; N]) -> Result<[f64; N], String> {
    let mut m = a;
    for col in 0..N {
        let mut pivot = col;
        let mut best = m[col][col].abs();
        for (index, row) in m.iter().enumerate().skip(col + 1) {
            let value = row[col].abs();
            if value > best {
                best = value;
                pivot = index;
            }
        }
        if best == 0.0 || !best.is_finite() {
            return Err("singular linear system in propensity fit".to_string());
        }
        if pivot != col {
            m.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = m[col][col];
        for row in (col + 1)..N {
            let factor = m[row][col] / diag;
            if factor != 0.0 {
                for k in col..N {
                    m[row][k] -= factor * m[col][k];
                }
                b[row] -= factor * b[col];
            }
        }
    }
    let mut x = [0.0_f64; N];
    for i in (0..N).rev() {
        let mut sum = b[i];
        for j in (i + 1)..N {
            sum -= m[i][j] * x[j];
        }
        if m[i][i] == 0.0 || !m[i][i].is_finite() {
            return Err("singular linear system in propensity fit".to_string());
        }
        x[i] = sum / m[i][i];
    }
    Ok(x)
}

/// Newton logistic regression on design `[1, z, c, z*c]` with L2 penalty
/// `1e-3` on the non-intercept coefficients (mirrors `_fit_logistic_propensity`).
fn fit_logistic_propensity_into(
    z: &[f64],
    channel: &[f64],
    selected: &[bool],
    e_hat: &mut [f64],
) -> Result<(), String> {
    let n = z.len();
    if e_hat.len() < n {
        return Err("propensity output buffer is too small".to_string());
    }
    let mut beta = [0.0_f64; 4];
    for _ in 0..25 {
        let mut grad = [0.0_f64; 4];
        let mut hess = [[0.0_f64; 4]; 4];
        for i in 0..n {
            let c = channel[i];
            let zi = z[i];
            let zc = zi * c;
            let design = [1.0, zi, c, zc];
            let eta = beta[0] + beta[1] * zi + beta[2] * c + beta[3] * zc;
            let p = sigmoid(eta);
            let w = p * (1.0 - p);
            let target = if selected[i] { 1.0 } else { 0.0 };
            let residual = p - target;
            for j in 0..4 {
                grad[j] += residual * design[j];
                for k in 0..4 {
                    hess[j][k] += design[j] * design[k] * w;
                }
            }
        }
        for j in 1..4 {
            grad[j] += 1e-3 * beta[j];
            hess[j][j] += 1e-3;
        }
        let step = solve_linear(hess, grad)?;
        for j in 0..4 {
            beta[j] -= step[j];
        }
        let mut max_step = 0.0_f64;
        for value in step {
            let magnitude = value.abs();
            if magnitude > max_step {
                max_step = magnitude;
            }
        }
        if max_step < 1e-8 {
            break;
        }
    }
    for i in 0..n {
        let c = channel[i];
        let zi = z[i];
        let eta = beta[0] + beta[1] * zi + beta[2] * c + beta[3] * (zi * c);
        e_hat[i] = sigmoid(eta);
    }
    Ok(())
}

/// Least squares via Householder QR for a tall matrix with five columns.
/// Operates in place on the first `m` rows of `a` and entries of `b`.
fn householder_lstsq_in_place(
    a: &mut [[f64; 5]],
    b: &mut [f64],
    m: usize,
) -> Result<[f64; 5], String> {
    if m == 0 || a.len() < m || b.len() < m {
        return Err("empty least-squares system".to_string());
    }
    let p = 5usize;
    for k in 0..p {
        let mut norm_sq = 0.0_f64;
        for row in &a[k..m] {
            norm_sq += row[k] * row[k];
        }
        let norm = norm_sq.sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return Err("rank-deficient outcome design matrix".to_string());
        }
        let alpha = if a[k][k] >= 0.0 { -norm } else { norm };
        let v0 = a[k][k] - alpha;
        let mut v_norm_sq = v0 * v0;
        for row in &a[(k + 1)..m] {
            v_norm_sq += row[k] * row[k];
        }
        if v_norm_sq > 0.0 {
            let scale_factor = 2.0 / v_norm_sq;
            for j in (k + 1)..p {
                let mut dot = v0 * a[k][j];
                for row in &a[(k + 1)..m] {
                    dot += row[k] * row[j];
                }
                let scale = scale_factor * dot;
                a[k][j] -= scale * v0;
                for row in &mut a[(k + 1)..m] {
                    row[j] -= scale * row[k];
                }
            }
            let mut dot = v0 * b[k];
            for row_idx in (k + 1)..m {
                dot += a[row_idx][k] * b[row_idx];
            }
            let scale = scale_factor * dot;
            b[k] -= scale * v0;
            for row_idx in (k + 1)..m {
                b[row_idx] -= scale * a[row_idx][k];
            }
        }
        a[k][k] = alpha;
        for row in &mut a[(k + 1)..m] {
            row[k] = 0.0;
        }
    }
    let mut x = [0.0_f64; 5];
    for i in (0..p).rev() {
        if a[i][i] == 0.0 || !a[i][i].is_finite() {
            return Err("rank-deficient outcome design matrix".to_string());
        }
        let mut sum = b[i];
        for j in (i + 1)..p {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
    }
    Ok(x)
}

/// Convenience wrapper allocating its working copy (used by tests).
#[cfg(test)]
fn householder_lstsq(rows: &[[f64; 5]], rhs: &[f64]) -> Result<[f64; 5], String> {
    let m = rows.len();
    if m == 0 || rhs.len() != m {
        return Err("empty least-squares system".to_string());
    }
    let mut a = rows.to_vec();
    let mut b = rhs.to_vec();
    householder_lstsq_in_place(&mut a, &mut b, m)
}

/// Fill `order[..m]` with indices sorted ascending by time, breaking ties by
/// original position. `sort_unstable_by` is safe here because the composite
/// key `(time, original index)` is a strict total order, so the permutation
/// equals the stable merge-sort order without allocating a scratch buffer.
fn time_order_into(times: &[f64], order: &mut [usize]) {
    let m = times.len();
    for (i, slot) in order[..m].iter_mut().enumerate() {
        *slot = i;
    }
    order[..m].sort_unstable_by(|&a, &b| times[a].total_cmp(&times[b]).then(a.cmp(&b)));
}

/// Kaplan-Meier censoring survival `G(t)` at each input time, written into
/// preallocated buffers (`order`, `values`, `out`).
fn km_censoring_survival_into(
    times: &[f64],
    events: &[bool],
    order: &mut [usize],
    values: &mut [f64],
    out: &mut [f64],
) {
    let m = times.len();
    if m == 0 {
        return;
    }
    time_order_into(times, order);
    let mut g = 1.0_f64;
    let mut i = 0usize;
    while i < m {
        let t_i = times[order[i]];
        let mut j = i;
        while j < m && times[order[j]] == t_i {
            j += 1;
        }
        let mut censored = 0usize;
        for &idx in &order[i..j] {
            if !events[idx] {
                censored += 1;
            }
        }
        let at_risk = m - i;
        if censored > 0 && at_risk > 0 {
            g *= 1.0 - censored as f64 / at_risk as f64;
        }
        for value in values[i..j].iter_mut() {
            *value = g;
        }
        i = j;
    }
    for (pos, &idx) in order[..m].iter().enumerate() {
        out[idx] = values[pos];
    }
}

/// Wrapper allocating buffers for the hand-computed unit test.
#[cfg(test)]
fn km_censoring_survival(times: &[f64], events: &[bool]) -> Vec<f64> {
    let m = times.len();
    let mut order = vec![0usize; m];
    let mut values = vec![1.0_f64; m];
    let mut out = vec![0.0_f64; m];
    km_censoring_survival_into(times, events, &mut order, &mut values, &mut out);
    out
}

/// Kaplan-Meier cumulative incidence at `horizon` and Greenwood variance,
/// using a caller-provided `order` buffer.
fn km_incidence_scratch(
    times: &[f64],
    events: &[bool],
    horizon: f64,
    order: &mut [usize],
) -> (f64, f64) {
    let m = times.len();
    if m == 0 {
        return (0.0, 0.0);
    }
    time_order_into(times, order);
    let mut s = 1.0_f64;
    let mut var_sum = 0.0_f64;
    let mut i = 0usize;
    while i < m && times[order[i]] <= horizon {
        let t_i = times[order[i]];
        let mut j = i;
        while j < m && times[order[j]] == t_i {
            j += 1;
        }
        let mut d = 0usize;
        for &idx in &order[i..j] {
            if events[idx] {
                d += 1;
            }
        }
        let at_risk = m - i;
        if d > 0 && at_risk > 0 {
            s *= 1.0 - d as f64 / at_risk as f64;
            if at_risk > d {
                var_sum += d as f64 / (at_risk as f64 * (at_risk - d) as f64);
            }
        }
        i = j;
    }
    let incidence = 1.0 - s;
    let variance = s * s * var_sum;
    (incidence, variance)
}

/// Wrapper allocating the order buffer for the hand-computed unit test.
#[cfg(test)]
fn km_incidence(times: &[f64], events: &[bool], horizon: f64) -> (f64, f64) {
    let mut order = vec![0usize; times.len()];
    km_incidence_scratch(times, events, horizon, &mut order)
}

/// Linear-interpolation sample quantile on ascending data (NumPy default).
fn quantile_linear(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let h = q * (n - 1) as f64;
    let lo = h.floor();
    if lo >= (n - 1) as f64 {
        return sorted[n - 1];
    }
    let lo_idx = lo as usize;
    let frac = h - lo;
    let a = sorted[lo_idx];
    let b = sorted[lo_idx + 1];
    let diff = b - a;
    if frac >= 0.5 {
        b - diff * (1.0 - frac)
    } else {
        a + diff * frac
    }
}

/// `std(values - center, ddof=1) / sqrt(n)` matching the two-pass NumPy formula.
fn mean_centered_se(values: &[f64], center: f64, sqrt_n: f64) -> f64 {
    let n = values.len();
    let n_f = n as f64;
    let mut sum = 0.0_f64;
    for &value in values {
        sum += value - center;
    }
    let mean = sum / n_f;
    let mut ss = 0.0_f64;
    for &value in values {
        let d = (value - center) - mean;
        ss += d * d;
    }
    let variance = ss / (n_f - 1.0);
    variance.sqrt() / sqrt_n
}

/// Reusable per-worker buffers for drawing one replication and estimating all
/// four methods without heap allocation inside the replication loop.
///
/// All buffers are sized once at construction (`O(n)` and `O(n_bins)`); every
/// replication overwrites every live entry before it is read, so reuse across
/// replications and worker counts cannot change results.
pub struct Scratch {
    pub(crate) z: Vec<f64>,
    pub(crate) channel: Vec<f64>,
    pub(crate) selected: Vec<bool>,
    pub(crate) observed_time: Vec<f64>,
    pub(crate) observed_event: Vec<bool>,
    e_hat: Vec<f64>,
    g_hat: Vec<f64>,
    ipcw: Vec<f64>,
    contrib: Vec<f64>,
    m_hat: Vec<f64>,
    dr_terms: Vec<f64>,
    score: Vec<f64>,
    sorted_scores: Vec<f64>,
    edges: Vec<f64>,
    bin_id: Vec<usize>,
    order: Vec<usize>,
    km_values: Vec<f64>,
    km_out: Vec<f64>,
    sel_times: Vec<f64>,
    sel_events: Vec<bool>,
    ls_rows: Vec<[f64; 5]>,
    ls_rhs: Vec<f64>,
}

impl Scratch {
    /// Allocate reusable buffers for population `n` and `n_bins` propensity bins.
    pub fn new(n: usize, n_bins: usize) -> Self {
        Self {
            z: vec![0.0; n],
            channel: vec![0.0; n],
            selected: vec![false; n],
            observed_time: vec![0.0; n],
            observed_event: vec![false; n],
            e_hat: vec![0.0; n],
            g_hat: vec![0.0; n],
            ipcw: vec![0.0; n],
            contrib: vec![0.0; n],
            m_hat: vec![0.0; n],
            dr_terms: vec![0.0; n],
            score: vec![0.0; n],
            sorted_scores: vec![0.0; n],
            edges: vec![0.0; n_bins.saturating_add(1)],
            bin_id: vec![0usize; n],
            order: vec![0usize; n],
            km_values: vec![0.0; n],
            km_out: vec![0.0; n],
            sel_times: vec![0.0; n],
            sel_events: vec![false; n],
            ls_rows: vec![[0.0; 5]; n],
            ls_rhs: vec![0.0; n],
        }
    }

    /// Population per replication.
    pub fn population(&self) -> usize {
        self.z.len()
    }
}

/// Estimate all four methods for one replication using the arrays already
/// stored in `scratch`, reusing the scratch work buffers (no allocations on
/// the normal path once `scratch` is constructed).
pub fn estimate_scratch(
    scratch: &mut Scratch,
    params: EstimatorParams,
) -> Result<RepOutput, String> {
    let Scratch {
        z,
        channel,
        selected,
        observed_time,
        observed_event,
        e_hat,
        g_hat,
        ipcw,
        contrib,
        m_hat,
        dr_terms,
        score,
        sorted_scores,
        edges,
        bin_id,
        order,
        km_values,
        km_out,
        sel_times,
        sel_events,
        ls_rows,
        ls_rhs,
    } = scratch;

    let n = z.len();
    if n == 0 {
        return Err("replication arrays must be non-empty".to_string());
    }
    if channel.len() != n
        || selected.len() != n
        || observed_time.len() != n
        || observed_event.len() != n
    {
        return Err("replication arrays must have equal length".to_string());
    }
    if params.n_bins == 0 {
        return Err("n_bins must be at least 1".to_string());
    }
    if !params.horizon.is_finite() {
        return Err("horizon must be finite".to_string());
    }
    if edges.len() < params.n_bins + 1 {
        return Err("scratch bins do not match estimator parameters".to_string());
    }

    let horizon = params.horizon;
    let n_f = n as f64;
    let sqrt_n = n_f.sqrt();

    let z_vals: &[f64] = z.as_slice();
    let channel_vals: &[f64] = channel.as_slice();
    let selected_vals: &[bool] = selected.as_slice();
    let time_vals: &[f64] = observed_time.as_slice();
    let event_vals: &[bool] = observed_event.as_slice();

    // 1) Naive truncation: observed event fraction among selected units.
    let mut n_sel = 0usize;
    let mut obs_sel_sum = 0.0_f64;
    for i in 0..n {
        if selected_vals[i] {
            n_sel += 1;
            if event_vals[i] {
                obs_sel_sum += 1.0;
            }
        }
    }
    let n_sel_safe = n_sel.max(1) as f64;
    let naive = obs_sel_sum / n_sel_safe;
    let naive_se = ((naive * (1.0 - naive)).max(1e-6) / n_sel_safe).sqrt();

    // Propensity on the full frame: logistic regression on [1, z, c, z*c].
    fit_logistic_propensity_into(z_vals, channel_vals, selected_vals, e_hat.as_mut_slice())?;

    // Censoring survival G(t) estimated by Kaplan-Meier among selected units.
    for value in g_hat.iter_mut() {
        *value = 1.0;
    }
    if n_sel > 0 {
        let mut pos = 0usize;
        for i in 0..n {
            if selected_vals[i] {
                sel_times[pos] = time_vals[i];
                sel_events[pos] = event_vals[i];
                pos += 1;
            }
        }
        km_censoring_survival_into(
            &sel_times[..n_sel],
            &sel_events[..n_sel],
            order.as_mut_slice(),
            km_values.as_mut_slice(),
            km_out.as_mut_slice(),
        );
        let mut pos = 0usize;
        for i in 0..n {
            if selected_vals[i] {
                g_hat[i] = km_out[pos].clamp(0.02, 1.0);
                pos += 1;
            }
        }
    }

    // 2) IPW with selection propensity and KM censoring weights.
    let mut contrib_sum = 0.0_f64;
    for i in 0..n {
        if selected_vals[i] {
            let event_f = if event_vals[i] { 1.0 } else { 0.0 };
            let g = g_hat[i];
            let e = e_hat[i];
            let ipcw_i = event_f / g;
            ipcw[i] = ipcw_i;
            let weight_ipw = 1.0 / (e * g);
            let c_i = weight_ipw * event_f;
            contrib[i] = c_i;
            contrib_sum += c_i;
        } else {
            ipcw[i] = 0.0;
            contrib[i] = 0.0;
        }
    }
    let ipw = contrib_sum / n_f;
    let ipw_se = mean_centered_se(contrib.as_slice(), ipw, sqrt_n);

    // 3) Doubly robust: weighted outcome regression on IPCW pseudo-outcomes.
    if n_sel > 0 {
        let mut pos = 0usize;
        for i in 0..n {
            if selected_vals[i] {
                let c = channel_vals[i];
                let zi = z_vals[i];
                let pseudo = ipcw[i] / e_hat[i];
                let weight = 1.0 / e_hat[i].max(1e-3);
                let sw = weight.max(1e-8).sqrt();
                ls_rows[pos] = [sw, c * sw, zi * sw, (zi * zi) * sw, (c * zi) * sw];
                ls_rhs[pos] = pseudo * sw;
                pos += 1;
            }
        }
        let beta =
            householder_lstsq_in_place(ls_rows.as_mut_slice(), ls_rhs.as_mut_slice(), n_sel)?;
        for i in 0..n {
            let c = channel_vals[i];
            let zi = z_vals[i];
            let linear =
                beta[0] + beta[1] * c + beta[2] * zi + beta[3] * (zi * zi) + beta[4] * (c * zi);
            m_hat[i] = linear.clamp(0.0, 1.0);
        }
    } else {
        for value in m_hat.iter_mut() {
            *value = naive;
        }
    }
    let mut dr_sum = 0.0_f64;
    for i in 0..n {
        let term = if selected_vals[i] {
            m_hat[i] + ipcw[i] / e_hat[i] - m_hat[i] / e_hat[i]
        } else {
            m_hat[i]
        };
        dr_terms[i] = term;
        dr_sum += term;
    }
    let dr = dr_sum / n_f;
    let dr_se = mean_centered_se(dr_terms.as_slice(), dr, sqrt_n);

    // 4) Calibrated KM: population-weighted binned KM by propensity score.
    let n_bins = params.n_bins;
    for i in 0..n {
        score[i] = e_hat[i].clamp(0.0, 1.0);
    }
    sorted_scores[..n].copy_from_slice(&score[..n]);
    sorted_scores[..n].sort_unstable_by(|a, b| a.total_cmp(b));
    let step = 1.0 / n_bins as f64;
    for (k, edge) in edges.iter_mut().enumerate().take(n_bins + 1) {
        let q = if k == n_bins { 1.0 } else { k as f64 * step };
        *edge = quantile_linear(&sorted_scores[..n], q);
    }
    edges[0] -= 1e-9;
    edges[n_bins] += 1e-9;
    let interior = &edges[1..n_bins];
    for i in 0..n {
        let x = score[i];
        let idx = interior.partition_point(|&edge| edge <= x);
        bin_id[i] = idx.min(n_bins - 1);
    }
    let mut calibrated = 0.0_f64;
    let mut variance = 0.0_f64;
    for b in 0..n_bins {
        let mut count = 0usize;
        for &id in bin_id.iter().take(n) {
            if id == b {
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let share = count as f64 / n_f;
        let mut m_sel = 0usize;
        for i in 0..n {
            if selected_vals[i] && bin_id[i] == b {
                sel_times[m_sel] = time_vals[i];
                sel_events[m_sel] = event_vals[i];
                m_sel += 1;
            }
        }
        let (est_b, var_b) = if m_sel == 0 {
            (naive, 0.0)
        } else {
            km_incidence_scratch(
                &sel_times[..m_sel],
                &sel_events[..m_sel],
                horizon,
                order.as_mut_slice(),
            )
        };
        calibrated += share * est_b;
        variance += share * share * var_b;
    }
    let calibrated_se = variance.max(1e-12).sqrt();

    Ok(RepOutput {
        estimates: [naive, ipw, dr, calibrated],
        standard_errors: [naive_se, ipw_se, dr_se, calibrated_se],
    })
}

/// Estimate all four methods for one replication from pre-drawn arrays.
///
/// `selected` marks units present in the observed frame, `observed_time` is the
/// follow-up time (zero for unselected units), and `observed_event` marks units
/// whose event was observed before censoring and the horizon.
pub fn estimate_one(
    z: &[f64],
    channel: &[f64],
    selected: &[bool],
    observed_time: &[f64],
    observed_event: &[bool],
    params: EstimatorParams,
) -> Result<RepOutput, String> {
    let n = z.len();
    if n == 0 {
        return Err("replication arrays must be non-empty".to_string());
    }
    if channel.len() != n
        || selected.len() != n
        || observed_time.len() != n
        || observed_event.len() != n
    {
        return Err("replication arrays must have equal length".to_string());
    }
    if params.n_bins == 0 {
        return Err("n_bins must be at least 1".to_string());
    }
    if !params.horizon.is_finite() {
        return Err("horizon must be finite".to_string());
    }
    let mut scratch = Scratch::new(n, params.n_bins);
    scratch.z.copy_from_slice(z);
    scratch.channel.copy_from_slice(channel);
    scratch.selected.copy_from_slice(selected);
    scratch.observed_time.copy_from_slice(observed_time);
    scratch.observed_event.copy_from_slice(observed_event);
    estimate_scratch(&mut scratch, params)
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

/// Estimate `n_rep` replications laid out as flat row-major `(n_rep, n)` arrays.
///
/// A dedicated Rayon pool of `threads` workers evaluates replications in
/// parallel. Collecting an indexed parallel iterator preserves replication
/// order, and no floating-point reduction crosses replications, so the output
/// is bit-exact identical for any valid thread count.
#[allow(clippy::too_many_arguments)]
pub fn run_batch(
    z: &[f64],
    channel: &[f64],
    selected: &[bool],
    observed_time: &[f64],
    observed_event: &[bool],
    n_rep: usize,
    n: usize,
    params: EstimatorParams,
    threads: Option<usize>,
) -> Result<Vec<RepOutput>, String> {
    if n_rep == 0 {
        return Err("at least one replication is required".to_string());
    }
    if n == 0 {
        return Err("population per replication must be at least 1".to_string());
    }
    let expected = n_rep
        .checked_mul(n)
        .ok_or_else(|| "array size overflow".to_string())?;
    if z.len() != expected
        || channel.len() != expected
        || selected.len() != expected
        || observed_time.len() != expected
        || observed_event.len() != expected
    {
        return Err("replication arrays have inconsistent lengths".to_string());
    }
    if params.n_bins == 0 {
        return Err("n_bins must be at least 1".to_string());
    }
    if !params.horizon.is_finite() {
        return Err("horizon must be finite".to_string());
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
                let start = rep * n;
                let range = start..start + n;
                estimate_one(
                    &z[range.clone()],
                    &channel[range.clone()],
                    &selected[range.clone()],
                    &observed_time[range.clone()],
                    &observed_event[range],
                    params,
                )
            })
            .collect()
    });
    let mut out = Vec::with_capacity(n_rep);
    for item in results {
        out.push(item?);
    }
    Ok(out)
}

/// Fused native draw + estimate for one delay level over all replications.
///
/// Each replication draws from its own Philox4x32-10 counter stream
/// (`key = stream_key(seed, delay)`, counter `[rep_lo, rep_hi, block, 0]`),
/// then runs the estimator kernel on a reusable worker-local [`Scratch`].
/// Indexed parallel collection preserves replication order, so outputs are
/// bit-exact identical for every valid thread count.
pub fn run_e2e_delay(
    params: &dgp::DgpParams,
    n_rep: usize,
    seed: u64,
    threads: Option<usize>,
) -> Result<Vec<RepOutput>, String> {
    params.validate()?;
    if n_rep == 0 {
        return Err("at least one replication is required".to_string());
    }
    let workers = resolve_threads(threads)?;
    let est_params = params.estimator_params();
    let population = params.population;
    let n_bins = params.n_bins;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .map_err(|err| format!("failed to build thread pool: {err}"))?;
    let results: Vec<Result<RepOutput, String>> = pool.install(|| {
        (0..n_rep)
            .into_par_iter()
            .map_init(
                || Scratch::new(population, n_bins),
                |scratch, rep| {
                    dgp::draw_into(scratch, params, seed, rep as u64);
                    estimate_scratch(scratch, est_params)
                },
            )
            .collect()
    });
    let mut out = Vec::with_capacity(n_rep);
    for item in results {
        out.push(item?);
    }
    Ok(out)
}

/// Fused native draw + estimate for a list of delay levels.
///
/// Each delay level is an independent stream because its key mixes the seed
/// with the IEEE-754 bits of the delay value; results do not depend on the
/// order or number of other delay levels in the list.
pub fn run_e2e_delays(
    delays: &[f64],
    base: &dgp::DgpParams,
    n_rep: usize,
    seed: u64,
    threads: Option<usize>,
) -> Result<Vec<Vec<RepOutput>>, String> {
    if delays.is_empty() {
        return Err("at least one delay level is required".to_string());
    }
    let mut out = Vec::with_capacity(delays.len());
    for &delay in delays {
        let params = dgp::DgpParams { delay, ..*base };
        out.push(run_e2e_delay(&params, n_rep, seed, threads)?);
    }
    Ok(out)
}

/// Per-method summary statistics matching the Python bridge schema
/// (`build_run_summary`): bias, RMSE, mean estimate, mean SE, and coverage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MethodSummary {
    pub bias: f64,
    pub rmse: f64,
    pub mean_estimate: f64,
    pub mean_se: f64,
    pub coverage: f64,
}

/// Summary of one delay level, in [`METHODS`] order.
#[derive(Debug, Clone, PartialEq)]
pub struct DelaySummary {
    pub delay: f64,
    pub replications: usize,
    pub theta_true: f64,
    pub horizon: f64,
    pub n_bins: usize,
    pub methods: [MethodSummary; 4],
}

/// Aggregate per-replication outputs into bias/RMSE/coverage summaries using
/// the same formulas as `native_bridge.build_run_summary`.
pub fn summarize_outputs(
    outputs: &[RepOutput],
    theta_true: f64,
    delay: f64,
    horizon: f64,
    n_bins: usize,
) -> Result<DelaySummary, String> {
    if outputs.is_empty() {
        return Err("at least one replication is required".to_string());
    }
    if !theta_true.is_finite() {
        return Err("theta_true must be finite".to_string());
    }
    if !delay.is_finite() {
        return Err("delay must be finite".to_string());
    }
    if !horizon.is_finite() || horizon <= 0.0 {
        return Err("horizon must be finite and positive".to_string());
    }
    if n_bins == 0 {
        return Err("n_bins must be at least 1".to_string());
    }
    let n = outputs.len() as f64;
    let mut methods = [MethodSummary {
        bias: 0.0,
        rmse: 0.0,
        mean_estimate: 0.0,
        mean_se: 0.0,
        coverage: 0.0,
    }; 4];
    for (m, slot) in methods.iter_mut().enumerate() {
        let mut sum_est = 0.0_f64;
        let mut sum_se = 0.0_f64;
        let mut sum_err = 0.0_f64;
        let mut sum_sq_err = 0.0_f64;
        let mut covered = 0usize;
        for out in outputs {
            let est = out.estimates[m];
            let se = out.standard_errors[m];
            if !est.is_finite() || !se.is_finite() {
                return Err("non-finite estimator output".to_string());
            }
            let err = est - theta_true;
            let effective_se = se.max(1e-9);
            sum_est += est;
            sum_se += se;
            sum_err += err;
            sum_sq_err += err * err;
            if err.abs() <= 1.96 * effective_se {
                covered += 1;
            }
        }
        *slot = MethodSummary {
            bias: sum_err / n,
            rmse: (sum_sq_err / n).sqrt(),
            mean_estimate: sum_est / n,
            mean_se: sum_se / n,
            coverage: covered as f64 / n,
        };
    }
    Ok(DelaySummary {
        delay,
        replications: outputs.len(),
        theta_true,
        horizon,
        n_bins,
        methods,
    })
}

/// Lowercase hexadecimal SHA-256 digest of arbitrary bytes.
pub fn sha256_hex_bytes(data: &[u8]) -> String {
    use std::fmt::Write;
    let mut hasher = Sha256::new();
    hasher.update(data);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

#[cfg(feature = "python")]
mod python;

#[cfg(test)]
mod tests {
    use super::dgp::DgpParams;
    use super::philox::{key_from_seed, philox4x32_10, splitmix64_next, stream_key, PhiloxRng};
    use super::*;

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn sigmoid_and_linear_solver_are_consistent() {
        assert!(approx(sigmoid(0.0), 0.5, 0.0));
        assert!(approx(sigmoid(-100.0), sigmoid(-30.0), 0.0));
        assert!(approx(sigmoid(100.0), sigmoid(30.0), 0.0));
        let a = [[2.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 4.0]];
        let x_true = [1.0, -2.0, 0.5];
        let mut b = [0.0_f64; 3];
        for i in 0..3 {
            for j in 0..3 {
                b[i] += a[i][j] * x_true[j];
            }
        }
        let x = solve_linear(a, b).expect("nonsingular system");
        for i in 0..3 {
            assert!(approx(x[i], x_true[i], 1e-12));
        }
        assert!(solve_linear([[0.0, 0.0], [0.0, 0.0]], [1.0, 2.0]).is_err());
    }

    #[test]
    fn km_censoring_survival_matches_hand_computation() {
        let times = [1.0, 2.0, 2.0, 3.0, 4.0];
        let events = [true, false, true, false, true];
        let g = km_censoring_survival(&times, &events);
        let expected = [1.0, 0.75, 0.75, 0.375, 0.375];
        for i in 0..times.len() {
            assert!(approx(g[i], expected[i], 1e-15), "g[{i}] = {}", g[i]);
        }
    }

    #[test]
    fn km_incidence_matches_hand_computation() {
        let times = [1.0, 1.0, 2.0, 3.0, 4.0];
        let events = [true, false, true, true, false];
        let horizon = 3.0;
        let (incidence, variance) = km_incidence(&times, &events, horizon);
        let s1 = 1.0 - 1.0 / 5.0;
        let s2 = s1 * (1.0 - 1.0 / 3.0);
        let s3 = s2 * (1.0 - 1.0 / 2.0);
        let var_sum = 1.0 / (5.0 * 4.0) + 1.0 / (3.0 * 2.0) + 1.0 / (2.0 * 1.0);
        assert!(approx(incidence, 1.0 - s3, 1e-15));
        assert!(approx(variance, s3 * s3 * var_sum, 1e-15));
        assert_eq!(km_incidence(&[], &[], horizon).0, 0.0);
    }

    #[test]
    fn quantile_matches_linear_interpolation() {
        let data = [1.0, 2.0, 4.0, 8.0, 16.0];
        assert!(approx(quantile_linear(&data, 0.0), 1.0, 0.0));
        assert!(approx(quantile_linear(&data, 1.0), 16.0, 0.0));
        assert!(approx(quantile_linear(&data, 0.5), 4.0, 0.0));
        assert!(approx(quantile_linear(&data, 0.25), 2.0, 0.0));
        assert!(approx(quantile_linear(&data, 0.2), 1.8, 1e-15));
    }

    #[test]
    fn householder_lstsq_recovers_coefficients() {
        let beta_true = [0.3, -0.2, 0.15, -0.05, 0.08];
        let mut rows = Vec::new();
        let mut rhs = Vec::new();
        for k in 0..20 {
            let c = (k % 2) as f64;
            let z = -1.3 + 0.17 * k as f64;
            let feats = [1.0, c, z, z * z, c * z];
            let mut y = 0.0_f64;
            for j in 0..5 {
                y += feats[j] * beta_true[j];
            }
            rows.push(feats);
            rhs.push(y);
        }
        let beta = householder_lstsq(&rows, &rhs).expect("full rank system");
        for j in 0..5 {
            assert!(
                approx(beta[j], beta_true[j], 1e-11),
                "beta[{j}] = {}",
                beta[j]
            );
        }
    }

    #[test]
    fn naive_matches_hand_computation_and_bounds_hold() {
        let z = [-1.2, -0.4, 0.3, 0.9, -0.8, 0.2, 1.1, -0.1];
        let channel = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let selected = [true, true, true, true, true, true, false, false];
        let observed_time = [0.4, 0.9, 0.7, 0.2, 0.5, 0.3, 0.0, 0.0];
        let observed_event = [true, false, true, true, false, true, false, false];
        let params = EstimatorParams {
            horizon: 1.0,
            n_bins: 2,
        };
        let out = estimate_one(
            &z,
            &channel,
            &selected,
            &observed_time,
            &observed_event,
            params,
        )
        .expect("regular replication");
        let naive: f64 = 4.0 / 6.0;
        let naive_se = ((naive * (1.0 - naive)).max(1e-6) / 6.0).sqrt();
        assert!(approx(out.estimates[0], naive, 1e-15));
        assert!(approx(out.standard_errors[0], naive_se, 1e-15));
        for value in out.estimates {
            assert!(
                value.is_finite() && (0.0..=1.0).contains(&value),
                "estimate {value}"
            );
        }
        for value in out.standard_errors {
            assert!(value.is_finite() && value > 0.0, "se {value}");
        }
    }

    #[test]
    fn uncensored_balanced_propensity_makes_ipw_equal_naive() {
        // Balanced fixture: 12 units, 6 selected (y = 1 at z in {-1.5, 0.5, 1.0}
        // in each channel). At beta = 0 the score is p = 0.5 and the gradient is
        // orthogonal to [1, z, c, z*c], so the propensity fit is exactly 0.5.
        // Event-free selected units are censored at the horizon, leaving G = 1
        // at every event time, so IPW reduces to the naive event fraction.
        let z = [
            -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5,
        ];
        let channel = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let selected = [
            true, false, false, true, true, false, true, false, false, true, true, false,
        ];
        let observed_time = [0.3, 0.0, 0.0, 0.7, 1.0, 0.0, 0.4, 0.0, 0.0, 0.8, 1.0, 0.0];
        let observed_event = [
            true, false, false, true, false, false, true, false, false, true, false, false,
        ];
        let params = EstimatorParams {
            horizon: 1.0,
            n_bins: 2,
        };
        let out = estimate_one(
            &z,
            &channel,
            &selected,
            &observed_time,
            &observed_event,
            params,
        )
        .expect("regular replication");
        let naive = out.estimates[0];
        let ipw = out.estimates[1];
        assert!(approx(naive, 4.0 / 6.0, 1e-15));
        assert!(approx(ipw, naive, 1e-14), "ipw = {ipw}, naive = {naive}");
    }

    #[test]
    fn calibrated_incidence_is_monotone_in_horizon() {
        let z = [
            -1.1, -0.3, 0.4, 1.2, -0.7, 0.1, 0.8, 1.6, -1.4, 0.6, -0.2, 0.9,
        ];
        let channel = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let selected = [
            true, true, true, true, false, false, true, true, true, false, false, true,
        ];
        let observed_time = [0.2, 0.5, 0.8, 1.1, 0.0, 0.0, 0.3, 0.6, 0.9, 0.0, 0.0, 1.3];
        let observed_event = [
            true, true, false, true, false, false, true, false, true, false, false, false,
        ];
        let mut previous = 0.0_f64;
        for horizon in [0.25, 0.5, 0.75, 1.0, 1.5] {
            let out = estimate_one(
                &z,
                &channel,
                &selected,
                &observed_time,
                &observed_event,
                EstimatorParams { horizon, n_bins: 3 },
            )
            .expect("regular replication");
            let calibrated = out.estimates[3];
            assert!(
                calibrated + 1e-15 >= previous,
                "calibrated decreased at {horizon}"
            );
            previous = calibrated;
        }
    }

    #[test]
    fn tiny_fixture_matches_python_reference() {
        // Fixture generated from the Python reference `estimate_from_inputs`.
        let z = [
            -0.84, 0.21, 1.37, -0.15, 0.63, -1.02, 0.48, -0.29, 1.05, -0.71, 0.34, 0.92, -1.31,
            0.57, -0.46, 0.08, 1.18, -0.93, 0.72, -0.38,
        ];
        let channel = [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0,
        ];
        let selected = [
            true, false, true, true, false, true, true, false, true, false, true, true, false,
            true, true, false, true, true, false, true,
        ];
        let observed_time = [
            0.41, 0.0, 0.87, 0.22, 0.0, 0.65, 0.93, 0.0, 1.0, 0.0, 0.55, 0.18, 0.0, 0.74, 0.96,
            0.0, 0.31, 0.82, 0.0, 0.47,
        ];
        let observed_event = [
            true, false, true, false, false, true, false, false, false, false, true, true, false,
            false, true, false, true, true, false, false,
        ];
        let params = EstimatorParams {
            horizon: 1.0,
            n_bins: 3,
        };
        let out = estimate_one(
            &z,
            &channel,
            &selected,
            &observed_time,
            &observed_event,
            params,
        )
        .expect("regular replication");
        let expected_est = [
            0.615_384_615_384_615_4,
            0.839_993_116_956_140_8,
            0.770_944_422_420_400_1,
            0.85,
        ];
        let expected_se = [
            0.134_932_002_970_312_2,
            0.255_282_475_050_053_7,
            0.193_938_516_642_967_9,
            0.106_066_017_177_982_13,
        ];
        for m in 0..4 {
            assert!(
                approx(out.estimates[m], expected_est[m], 1e-12),
                "estimate[{m}] = {} vs {}",
                out.estimates[m],
                expected_est[m]
            );
            assert!(
                approx(out.standard_errors[m], expected_se[m], 1e-12),
                "se[{m}] = {} vs {}",
                out.standard_errors[m],
                expected_se[m]
            );
        }
    }

    #[test]
    fn run_batch_is_thread_invariant_and_validates_inputs() {
        let n_rep = 12usize;
        let n = 16usize;
        let mut z = Vec::new();
        let mut channel = Vec::new();
        let mut selected = Vec::new();
        let mut observed_time = Vec::new();
        let mut observed_event = Vec::new();
        for rep in 0..n_rep {
            for i in 0..n {
                let zi = ((i as f64) * 0.37 + (rep as f64) * 0.11 - 2.5).sin();
                z.push(zi);
                let c = ((i + rep) % 2) as f64;
                channel.push(c);
                let sel = (i + rep) % 3 != 0;
                selected.push(sel);
                let t = ((i as f64) * 0.19 + (rep as f64) * 0.07).cos().abs() * 1.4;
                observed_time.push(if sel { t } else { 0.0 });
                observed_event.push(sel && (i + rep) % 4 != 1);
            }
        }
        let params = EstimatorParams {
            horizon: 1.0,
            n_bins: 3,
        };
        let single = run_batch(
            &z,
            &channel,
            &selected,
            &observed_time,
            &observed_event,
            n_rep,
            n,
            params,
            Some(1),
        )
        .expect("single-thread batch");
        for threads in [2usize, 4, 8] {
            let multi = run_batch(
                &z,
                &channel,
                &selected,
                &observed_time,
                &observed_event,
                n_rep,
                n,
                params,
                Some(threads),
            )
            .expect("multi-thread batch");
            assert_eq!(single.len(), multi.len());
            for (a, b) in single.iter().zip(multi.iter()) {
                for m in 0..4 {
                    assert_eq!(a.estimates[m].to_bits(), b.estimates[m].to_bits());
                    assert_eq!(
                        a.standard_errors[m].to_bits(),
                        b.standard_errors[m].to_bits()
                    );
                }
            }
        }
        // Invalid parameters and shapes return errors instead of panicking.
        assert!(run_batch(
            &z,
            &channel,
            &selected,
            &observed_time,
            &observed_event,
            n_rep,
            n,
            params,
            Some(0)
        )
        .is_err());
        assert!(run_batch(
            &z,
            &channel,
            &selected,
            &observed_time,
            &observed_event,
            n_rep,
            n,
            params,
            Some(MAX_THREADS + 1)
        )
        .is_err());
        assert!(run_batch(
            &z,
            &channel,
            &selected,
            &observed_time,
            &observed_event,
            0,
            n,
            params,
            Some(1)
        )
        .is_err());
        assert!(run_batch(
            &z[..z.len() - 1],
            &channel,
            &selected,
            &observed_time,
            &observed_event,
            n_rep,
            n,
            params,
            Some(1)
        )
        .is_err());
        let bad_params = EstimatorParams {
            horizon: f64::NAN,
            n_bins: 3,
        };
        assert!(run_batch(
            &z,
            &channel,
            &selected,
            &observed_time,
            &observed_event,
            n_rep,
            n,
            bad_params,
            Some(1)
        )
        .is_err());
        let zero_bins = EstimatorParams {
            horizon: 1.0,
            n_bins: 0,
        };
        assert!(run_batch(
            &z,
            &channel,
            &selected,
            &observed_time,
            &observed_event,
            n_rep,
            n,
            zero_bins,
            Some(1)
        )
        .is_err());
    }

    #[test]
    fn sha256_matches_known_vector() {
        assert_eq!(
            sha256_hex_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    // ---------------------------------------------------------------------
    // Philox4x32-10, native DGP, scratch reuse, and fused e2e tests
    // ---------------------------------------------------------------------

    #[test]
    fn philox_matches_random123_known_answer_vectors() {
        // Published Random123 tests/kat_vectors entries for philox4x32, 10 rounds
        // (Salmon et al., SC'11); counter words followed by key words.
        let cases: [([u32; 4], [u32; 2], [u32; 4]); 3] = [
            (
                [0, 0, 0, 0],
                [0, 0],
                [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8],
            ),
            (
                [0xffff_ffff; 4],
                [0xffff_ffff, 0xffff_ffff],
                [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd],
            ),
            (
                [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
                [0xa409_3822, 0x299f_31d0],
                [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1],
            ),
        ];
        for (counter, key, expected) in cases {
            assert_eq!(philox4x32_10(counter, key), expected);
        }
    }

    #[test]
    fn splitmix_and_key_derivation_match_reference_values() {
        let mut state = 0u64;
        assert_eq!(splitmix64_next(&mut state), 0xe220_a839_7b1d_cdaf);
        assert_eq!(splitmix64_next(&mut state), 0x6e78_9e6a_a1b9_65f4);
        assert_eq!(splitmix64_next(&mut state), 0x06c4_5d18_8009_454f);
        assert_eq!(splitmix64_next(&mut state), 0xf88b_b8a8_724c_81ec);
        let k0 = key_from_seed(0);
        let mut s = 0u64;
        let first = splitmix64_next(&mut s);
        let second = splitmix64_next(&mut s);
        assert_eq!(k0, [(first >> 32) as u32, (second >> 32) as u32]);
        assert_ne!(key_from_seed(0), key_from_seed(1));
        // Delay streams are keyed by delay value and order independent; -0.0 == +0.0.
        assert_eq!(stream_key(7, 0.0), stream_key(7, -0.0));
        assert_ne!(stream_key(7, 0.0), stream_key(7, 0.5));
        assert_ne!(stream_key(7, 0.5), stream_key(8, 0.5));
    }

    #[test]
    fn philox_stream_is_deterministic_and_disjoint_per_rep() {
        let key = key_from_seed(42);
        let mut a = PhiloxRng::new(key, 0);
        let mut b = PhiloxRng::new(key, 0);
        let mut c = PhiloxRng::new(key, 1);
        let mut s0 = Vec::new();
        let mut s1 = Vec::new();
        let mut s2 = Vec::new();
        for _ in 0..1000 {
            let x = a.next_f64();
            s0.push(x);
            assert_eq!(x.to_bits(), b.next_f64().to_bits());
            s1.push(c.next_f64());
        }
        for _ in 0..200 {
            s2.push(a.next_f64());
        }
        // No overlap between replication 0's first 1000 draws and replication 1's.
        assert!(s0.iter().zip(s1.iter()).all(|(x, y)| x != y));
        // The 200 draws after 1000 are a continuation, not a restart.
        assert_ne!(s2[0], s0[0]);
        // Counter block 0 for rep 0 is the known-answer vector with key (0, 0).
        let zero_key = [0u32, 0u32];
        let mut words = PhiloxRng::new(zero_key, 0);
        let pair = words.next_u64();
        let expected_words = philox4x32_10([0, 0, 0, 0], zero_key);
        let expected_pair = ((expected_words[1] as u64) << 32) | expected_words[0] as u64;
        assert_eq!(pair, expected_pair);
    }

    #[test]
    fn uniform_conversions_stay_in_range_over_many_draws() {
        let key = key_from_seed(123);
        let mut rng = PhiloxRng::new(key, 5);
        let mut sum_closed = 0.0_f64;
        let mut sum_open = 0.0_f64;
        let draws = 100_000usize;
        for _ in 0..draws {
            let u = rng.next_f64();
            let u_open = rng.next_f64_open();
            assert!((0.0..1.0).contains(&u), "closed uniform out of range: {u}");
            assert!(
                u_open > 0.0 && u_open < 1.0,
                "open uniform out of range: {u_open}"
            );
            assert!(u_open.is_finite() && (-u_open.ln()).is_finite());
            sum_closed += u;
            sum_open += u_open;
        }
        let mean_closed = sum_closed / draws as f64;
        let mean_open = sum_open / draws as f64;
        assert!((mean_closed - 0.5).abs() < 0.01, "mean {mean_closed}");
        assert!((mean_open - 0.5).abs() < 0.01, "mean {mean_open}");
    }

    fn simple_dgp() -> DgpParams {
        // Both channels share the same constant rate 1.2 and uninformative
        // selection intercept 0 with zero slopes, so the analytic event
        // probability by horizon 1 is exactly 1 - exp(-1.2).
        DgpParams {
            population: 1500,
            horizon: 1.0,
            n_bins: 5,
            share0: 0.5,
            share1: 0.5,
            base_rate0: 1.2,
            base_rate1: 1.2,
            select_intercept0: 0.0,
            select_intercept1: 0.0,
            select_slope0: 0.0,
            select_slope1: 0.0,
            risk_slope: 0.0,
            delay: 0.0,
        }
    }

    #[test]
    fn native_dgp_event_time_mean_matches_analytic_rate() {
        let params = DgpParams {
            population: 20_000,
            horizon: 1000.0,
            n_bins: 5,
            share0: 1.0,
            share1: 0.0,
            base_rate0: 2.0,
            base_rate1: 2.0,
            select_intercept0: 20.0,
            select_intercept1: 20.0,
            select_slope0: 0.0,
            select_slope1: 0.0,
            risk_slope: 0.0,
            delay: 0.0,
        };
        params.validate().expect("valid sanity config");
        let mut scratch = Scratch::new(params.population, params.n_bins);
        dgp::draw_into(&mut scratch, &params, 99, 0);
        let mut sum = 0.0_f64;
        let mut selected_count = 0usize;
        for i in 0..params.population {
            if scratch.selected[i] {
                selected_count += 1;
                sum += scratch.observed_time[i];
            }
        }
        // Near-certain selection (sigmoid(20) ~ 1 - 2e-9); truncation at horizon
        // 1000 is negligible for an Exp(2) mean of 0.5.
        assert!(selected_count > 19_990);
        let mean = sum / selected_count as f64;
        let se = 0.5 / (selected_count as f64).sqrt();
        assert!(
            (mean - 0.5).abs() <= 4.0 * se,
            "mean event time {mean} vs analytic 0.5 (SE {se})"
        );
    }

    #[test]
    fn native_dgp_estimates_match_analytic_theta_within_mc_error() {
        let theta = 1.0 - (-1.2_f64).exp();
        let n_rep = 200usize;
        for delay in [0.0, 0.5] {
            let params = DgpParams {
                delay,
                ..simple_dgp()
            };
            let outputs = run_e2e_delay(&params, n_rep, 2024, Some(4)).expect("native e2e");
            assert_eq!(outputs.len(), n_rep);
            for m in [1usize, 2, 3] {
                let values: Vec<f64> = outputs.iter().map(|o| o.estimates[m]).collect();
                let mean = values.iter().sum::<f64>() / n_rep as f64;
                let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>()
                    / (n_rep as f64 - 1.0);
                let se = var.sqrt() / (n_rep as f64).sqrt();
                assert!(
                    (mean - theta).abs() <= 4.0 * se,
                    "delay {delay} method {m}: mean {mean} vs theta {theta} (SE {se})"
                );
            }
            let naive_mean = outputs.iter().map(|o| o.estimates[0]).sum::<f64>() / n_rep as f64;
            if delay == 0.5 {
                assert!(naive_mean < theta - 0.05, "naive {naive_mean} vs {theta}");
            } else {
                assert!((naive_mean - theta).abs() < 0.03);
            }
        }
    }

    #[test]
    fn scratch_reuse_matches_fresh_scratch_and_estimate_one() {
        let params = DgpParams {
            population: 300,
            delay: 0.4,
            ..simple_dgp()
        };
        let mut reused = Scratch::new(params.population, params.n_bins);
        for rep in 0..6u64 {
            dgp::draw_into(&mut reused, &params, 17, rep);
            let a = estimate_scratch(&mut reused, params.estimator_params()).expect("reused");
            let mut fresh = Scratch::new(params.population, params.n_bins);
            dgp::draw_into(&mut fresh, &params, 17, rep);
            let b = estimate_scratch(&mut fresh, params.estimator_params()).expect("fresh");
            let c = estimate_one(
                &reused.z,
                &reused.channel,
                &reused.selected,
                &reused.observed_time,
                &reused.observed_event,
                params.estimator_params(),
            )
            .expect("estimate_one");
            for m in 0..4 {
                assert_eq!(a.estimates[m].to_bits(), b.estimates[m].to_bits());
                assert_eq!(
                    a.standard_errors[m].to_bits(),
                    b.standard_errors[m].to_bits()
                );
                assert_eq!(a.estimates[m].to_bits(), c.estimates[m].to_bits());
                assert_eq!(
                    a.standard_errors[m].to_bits(),
                    c.standard_errors[m].to_bits()
                );
            }
        }
    }

    #[test]
    fn native_e2e_is_thread_invariant_and_delay_order_independent() {
        let base = DgpParams {
            population: 200,
            n_bins: 4,
            ..simple_dgp()
        };
        let delays = [0.0, 0.5];
        let single = run_e2e_delays(&delays, &base, 24, 5, Some(1)).expect("one thread");
        for threads in [2usize, 3, 8] {
            let multi = run_e2e_delays(&delays, &base, 24, 5, Some(threads)).expect("multi");
            for (d_single, d_multi) in single.iter().zip(multi.iter()) {
                assert_eq!(d_single.len(), d_multi.len());
                for (a, b) in d_single.iter().zip(d_multi.iter()) {
                    for m in 0..4 {
                        assert_eq!(a.estimates[m].to_bits(), b.estimates[m].to_bits());
                        assert_eq!(
                            a.standard_errors[m].to_bits(),
                            b.standard_errors[m].to_bits()
                        );
                    }
                }
            }
        }
        // Reversing the delay list leaves each level's stream unchanged.
        let reversed = run_e2e_delays(&[0.5, 0.0], &base, 24, 5, Some(4)).expect("reversed");
        for (orig, rev) in single.iter().zip(reversed.iter().rev()) {
            for (a, b) in orig.iter().zip(rev.iter()) {
                for m in 0..4 {
                    assert_eq!(a.estimates[m].to_bits(), b.estimates[m].to_bits());
                    assert_eq!(
                        a.standard_errors[m].to_bits(),
                        b.standard_errors[m].to_bits()
                    );
                }
            }
        }
        // Different seeds produce different draws/results.
        let other_seed = run_e2e_delays(&delays, &base, 24, 6, Some(4)).expect("other seed");
        assert_ne!(
            single[0][0].estimates[0].to_bits(),
            other_seed[0][0].estimates[0].to_bits()
        );
    }

    #[test]
    fn native_e2e_validation_rejects_bad_parameters() {
        let ok = simple_dgp();
        assert!(run_e2e_delay(&ok, 2, 1, Some(1)).is_ok());
        assert!(ok.validate().is_ok());
        let bad_pop = DgpParams {
            population: 9,
            ..ok
        };
        assert!(bad_pop.validate().is_err());
        for delay in [-0.01, 1.0, f64::NAN, f64::INFINITY] {
            let bad = DgpParams { delay, ..ok };
            assert!(bad.validate().is_err(), "delay {delay}");
        }
        for horizon in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let bad = DgpParams { horizon, ..ok };
            assert!(bad.validate().is_err(), "horizon {horizon}");
        }
        let bad_bins = DgpParams { n_bins: 0, ..ok };
        assert!(bad_bins.validate().is_err());
        let bad_share = DgpParams {
            share0: 0.0,
            share1: 0.0,
            ..ok
        };
        assert!(bad_share.validate().is_err());
        let bad_rate = DgpParams {
            base_rate1: 0.0,
            ..ok
        };
        assert!(bad_rate.validate().is_err());
        assert!(run_e2e_delay(&ok, 0, 1, Some(1)).is_err());
        for threads in [0usize, MAX_THREADS + 1] {
            assert!(run_e2e_delay(&ok, 2, 1, Some(threads)).is_err());
        }
        assert!(run_e2e_delays(&[], &ok, 2, 1, Some(1)).is_err());
        let bad_delay_list = run_e2e_delays(&[0.0, 1.0], &ok, 2, 1, Some(1));
        assert!(bad_delay_list.is_err());
    }

    #[test]
    fn summarize_outputs_matches_manual_computation() {
        let outputs = vec![
            RepOutput {
                estimates: [0.2, 0.4, 0.5, 0.6],
                standard_errors: [0.1, 0.2, 0.15, 0.05],
            },
            RepOutput {
                estimates: [0.4, 0.6, 0.7, 0.8],
                standard_errors: [0.1, 0.2, 0.15, 0.05],
            },
        ];
        let theta = 0.5;
        let s = summarize_outputs(&outputs, theta, 0.25, 1.0, 5).expect("summary");
        assert_eq!(s.replications, 2);
        assert_eq!(s.delay, 0.25);
        assert_eq!(s.theta_true, theta);
        assert_eq!(s.n_bins, 5);
        // Method 0: errors -0.3, -0.1 -> bias -0.2, rmse sqrt(0.05).
        assert!(approx(s.methods[0].bias, -0.2, 1e-15));
        assert!(approx(s.methods[0].rmse, 0.05_f64.sqrt(), 1e-15));
        // Coverage for method 0: |0.3| > 1.96*0.1 and |0.1| <= 1.96*0.1 -> 0.5.
        assert!(approx(s.methods[0].coverage, 0.5, 0.0));
        assert!(approx(s.methods[0].mean_se, 0.1, 0.0));
        // Method 3: errors 0.1, 0.3; SE 0.05 -> 1.96*0.05 = 0.098 < 0.1 -> 0.0.
        assert!(approx(s.methods[3].coverage, 0.0, 0.0));
        assert!(approx(s.methods[3].bias, 0.2, 1e-15));
        assert!(summarize_outputs(&[], theta, 0.0, 1.0, 5).is_err());
        assert!(summarize_outputs(&outputs, theta, 0.0, 0.0, 5).is_err());
        assert!(summarize_outputs(&outputs, f64::NAN, 0.0, 1.0, 5).is_err());
    }
}
