//! Native estimator kernel for the delayed feedback calibration study.
//!
//! The crate has two layers:
//!
//! * a pure safe-Rust core (this module) implementing the four estimators
//!   (`naive`, `ipw`, `dr`, `calibrated`) and their standard errors exactly as
//!   the Python reference in `delayed_feedback_calibration.estimators` does,
//!   plus a Rayon-parallel batch driver that preserves replication order;
//! * an optional PyO3 binding (`python` feature) that exposes the batch driver
//!   and a SHA-256 helper as the `assay_delayed_rust` extension module.
//!
//! Random draws are not generated here: callers pass pre-drawn per-replication
//! arrays so both engines consume identical inputs. Each replication is
//! estimated independently and collected by index, so results are bit-exact
//! identical for every thread count.

use rayon::prelude::*;
use sha2::{Digest, Sha256};

/// Estimator names in output column order.
pub const METHODS: [&str; 4] = ["naive", "ipw", "dr", "calibrated"];
/// Upper bound on worker threads accepted by [`run_batch`].
pub const MAX_THREADS: usize = 64;

/// Estimates and standard errors for one replication, in [`METHODS`] order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepOutput {
    pub estimates: [f64; 4],
    pub standard_errors: [f64; 4],
}

/// Study parameters needed by the estimator stage (the data-generating process
/// runs in the caller).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EstimatorParams {
    pub horizon: f64,
    pub n_bins: usize,
}

/// Python `_sigmoid`: `1 / (1 + exp(-clip(x, -30, 30)))`.
#[inline]
fn sigmoid(x: f64) -> f64 {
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
fn fit_logistic_propensity(
    z: &[f64],
    channel: &[f64],
    selected: &[bool],
) -> Result<Vec<f64>, String> {
    let n = z.len();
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
    let mut e_hat = Vec::with_capacity(n);
    for i in 0..n {
        let c = channel[i];
        let zi = z[i];
        let eta = beta[0] + beta[1] * zi + beta[2] * c + beta[3] * (zi * c);
        e_hat.push(sigmoid(eta));
    }
    Ok(e_hat)
}

/// Least squares via Householder QR for a tall matrix with five columns.
fn householder_lstsq(rows: &[[f64; 5]], rhs: &[f64]) -> Result<[f64; 5], String> {
    let m = rows.len();
    if m == 0 || rhs.len() != m {
        return Err("empty least-squares system".to_string());
    }
    let p = 5usize;
    let mut a = rows.to_vec();
    let mut b = rhs.to_vec();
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

/// Stable ascending sort of indices by time, breaking ties by original position.
fn time_order(times: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..times.len()).collect();
    order.sort_by(|&a, &b| times[a].total_cmp(&times[b]).then(a.cmp(&b)));
    order
}

/// Kaplan-Meier censoring survival `G(t)` at each input time.
fn km_censoring_survival(times: &[f64], events: &[bool]) -> Vec<f64> {
    let m = times.len();
    let order = time_order(times);
    let mut values = vec![1.0_f64; m];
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
    let mut out = vec![0.0_f64; m];
    for (pos, &idx) in order.iter().enumerate() {
        out[idx] = values[pos];
    }
    out
}

/// Kaplan-Meier cumulative incidence at `horizon` and Greenwood variance.
fn km_incidence(times: &[f64], events: &[bool], horizon: f64) -> (f64, f64) {
    let m = times.len();
    if m == 0 {
        return (0.0, 0.0);
    }
    let order = time_order(times);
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
    let horizon = params.horizon;
    let n_f = n as f64;
    let sqrt_n = n_f.sqrt();

    // 1) Naive truncation: observed event fraction among selected units.
    let mut n_sel = 0usize;
    let mut obs_sel_sum = 0.0_f64;
    for i in 0..n {
        if selected[i] {
            n_sel += 1;
            if observed_event[i] {
                obs_sel_sum += 1.0;
            }
        }
    }
    let n_sel_safe = n_sel.max(1) as f64;
    let naive = obs_sel_sum / n_sel_safe;
    let naive_se = ((naive * (1.0 - naive)).max(1e-6) / n_sel_safe).sqrt();

    // Propensity on the full frame: logistic regression on [1, z, c, z*c].
    let e_hat = fit_logistic_propensity(z, channel, selected)?;

    // Censoring survival G(t) estimated by Kaplan-Meier among selected units.
    let mut g_hat = vec![1.0_f64; n];
    if n_sel > 0 {
        let mut sel_times = Vec::with_capacity(n_sel);
        let mut sel_events = Vec::with_capacity(n_sel);
        for i in 0..n {
            if selected[i] {
                sel_times.push(observed_time[i]);
                sel_events.push(observed_event[i]);
            }
        }
        let g_sel = km_censoring_survival(&sel_times, &sel_events);
        let mut pos = 0usize;
        for i in 0..n {
            if selected[i] {
                g_hat[i] = g_sel[pos].clamp(0.02, 1.0);
                pos += 1;
            }
        }
    }

    // 2) IPW with selection propensity and KM censoring weights.
    let mut ipcw = vec![0.0_f64; n];
    let mut contrib = vec![0.0_f64; n];
    let mut contrib_sum = 0.0_f64;
    for i in 0..n {
        if selected[i] {
            let event_f = if observed_event[i] { 1.0 } else { 0.0 };
            let ipcw_i = event_f / g_hat[i];
            ipcw[i] = ipcw_i;
            let weight_ipw = 1.0 / (e_hat[i] * g_hat[i]);
            let c_i = weight_ipw * event_f;
            contrib[i] = c_i;
            contrib_sum += c_i;
        }
    }
    let ipw = contrib_sum / n_f;
    let ipw_se = mean_centered_se(&contrib, ipw, sqrt_n);

    // 3) Doubly robust: weighted outcome regression on IPCW pseudo-outcomes.
    let mut m_hat = vec![0.0_f64; n];
    if n_sel > 0 {
        let mut rows: Vec<[f64; 5]> = Vec::with_capacity(n_sel);
        let mut rhs: Vec<f64> = Vec::with_capacity(n_sel);
        for i in 0..n {
            if selected[i] {
                let c = channel[i];
                let zi = z[i];
                let pseudo = ipcw[i] / e_hat[i];
                let weight = 1.0 / e_hat[i].max(1e-3);
                let sw = weight.max(1e-8).sqrt();
                rows.push([sw, c * sw, zi * sw, (zi * zi) * sw, (c * zi) * sw]);
                rhs.push(pseudo * sw);
            }
        }
        let beta = householder_lstsq(&rows, &rhs)?;
        for i in 0..n {
            let c = channel[i];
            let zi = z[i];
            let linear =
                beta[0] + beta[1] * c + beta[2] * zi + beta[3] * (zi * zi) + beta[4] * (c * zi);
            m_hat[i] = linear.clamp(0.0, 1.0);
        }
    } else {
        for value in m_hat.iter_mut() {
            *value = naive;
        }
    }
    let mut dr_terms = vec![0.0_f64; n];
    let mut dr_sum = 0.0_f64;
    for i in 0..n {
        let term = if selected[i] {
            m_hat[i] + ipcw[i] / e_hat[i] - m_hat[i] / e_hat[i]
        } else {
            m_hat[i]
        };
        dr_terms[i] = term;
        dr_sum += term;
    }
    let dr = dr_sum / n_f;
    let dr_se = mean_centered_se(&dr_terms, dr, sqrt_n);

    // 4) Calibrated KM: population-weighted binned KM by propensity score.
    let n_bins = params.n_bins;
    let mut score = vec![0.0_f64; n];
    for i in 0..n {
        score[i] = e_hat[i].clamp(0.0, 1.0);
    }
    let mut sorted_scores = score.clone();
    sorted_scores.sort_by(|a, b| a.total_cmp(b));
    let step = 1.0 / n_bins as f64;
    let mut edges = vec![0.0_f64; n_bins + 1];
    for (k, edge) in edges.iter_mut().enumerate() {
        let q = if k == n_bins { 1.0 } else { k as f64 * step };
        *edge = quantile_linear(&sorted_scores, q);
    }
    edges[0] -= 1e-9;
    edges[n_bins] += 1e-9;
    let interior = &edges[1..n_bins];
    let mut bin_id = vec![0usize; n];
    for i in 0..n {
        let x = score[i];
        let idx = interior.partition_point(|&edge| edge <= x);
        bin_id[i] = idx.min(n_bins - 1);
    }
    let mut calibrated = 0.0_f64;
    let mut variance = 0.0_f64;
    for b in 0..n_bins {
        let mut count = 0usize;
        for &id in &bin_id {
            if id == b {
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let share = count as f64 / n_f;
        let mut sel_times = Vec::new();
        let mut sel_events = Vec::new();
        for i in 0..n {
            if selected[i] && bin_id[i] == b {
                sel_times.push(observed_time[i]);
                sel_events.push(observed_event[i]);
            }
        }
        let (est_b, var_b) = if sel_times.is_empty() {
            (naive, 0.0)
        } else {
            km_incidence(&sel_times, &sel_events, horizon)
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

/// Resolve and validate the requested worker count.
pub fn resolve_threads(threads: Option<usize>) -> Result<usize, String> {
    match threads {
        None => {
            let available = std::thread::available_parallelism()
                .map(|value| value.get())
                .unwrap_or(1);
            Ok(available.clamp(1, MAX_THREADS))
        }
        Some(0) => Err("threads must be between 1 and 64".to_string()),
        Some(value) if value > MAX_THREADS => Err("threads must be between 1 and 64".to_string()),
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
            Some(65)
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
}
