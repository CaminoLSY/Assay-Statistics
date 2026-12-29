//! Anytime-valid inference helpers: Gaussian-mixture e-value confidence
//! sequence for bounded martingale difference scores, Wald interval checks,
//! and compact peek bitmasks.
//!
//! Pure safe Rust (module-level `#![forbid(unsafe_code)]`, no macros).
//!
//! Closed-form Gaussian-mixture confidence sequence (Robbins 1970 mixture;
//! Howard, Ramdas, McAuliffe & Sekhon 2021; Ville 1939 inequality). If
//! `D_i - delta` is a `B^2`-sub-Gaussian martingale difference sequence, the
//! mixture e-value at sample size `t` for candidate mean `m` is
//!
//! ```text
//! M_t(m) = (1 + t / t_scale)^(-1/2) * exp( S_t(m)^2 / (2 * B^2 * t_scale * (1 + t / t_scale)) ),
//! S_t(m) = sum_{i=1}^t (D_i - m),
//! ```
//!
//! with `M_t(delta)` a nonnegative supermartingale starting at one. Ville's
//! inequality gives `P(exists t >= 1 : M_t(delta) >= 1 / alpha) <= alpha`, and
//! inverting `M_t(m) < 1 / alpha` yields the closed-form interval
//! `|S_t(m)| <= c_t` with `c_t` from [`cs_critical_value`].

#![forbid(unsafe_code)]

/// Two-sided 95% standard normal critical value (fixed literal shared with Python).
pub const Z_975: f64 = 1.959963984540054;

/// Maximum number of peek times representable by a [`MaskPair`].
pub const MAX_PEEKS: usize = 128;

/// Closed-form Gaussian-mixture critical value `c_t`.
///
/// The confidence sequence for candidate mean `m` is
/// `[ (sum_d - c_t) / t, (sum_d + c_t) / t ]` (before intersection with
/// the bounded parameter space `[-1, 1]`).
pub fn cs_critical_value(t: usize, bound_b: f64, t_scale: f64, alpha: f64) -> f64 {
    let u = t as f64 / t_scale;
    let one_plus_u = 1.0 + u;
    let log_arg = (1.0 / alpha) * one_plus_u.sqrt();
    let inner = 2.0 * t_scale * one_plus_u * log_arg.ln();
    if inner <= 0.0 {
        0.0
    } else {
        bound_b * inner.sqrt()
    }
}

/// Half-width `c_t / t` of the unclipped confidence sequence at sample size `t`.
pub fn cs_half_width(t: usize, bound_b: f64, t_scale: f64, alpha: f64) -> f64 {
    cs_critical_value(t, bound_b, t_scale, alpha) / t as f64
}

/// Closed-form Gaussian-mixture e-value `M_t(m)` for `S = S_t(m)`.
///
/// This is the exact integral of `exp(lambda * S - lambda^2 * B^2 * t / 2)`
/// against `lambda ~ N(0, 1 / (B^2 * t_scale))`.
pub fn gaussian_mixture_evalue(t: usize, s: f64, bound_b: f64, t_scale: f64) -> f64 {
    let u = t as f64 / t_scale;
    let one_plus_u = 1.0 + u;
    let variance = bound_b * bound_b;
    let exponent = s * s / (2.0 * variance * t_scale * one_plus_u);
    (-0.5 * one_plus_u.ln() + exponent).exp()
}

/// Whether the confidence sequence at time `t` contains candidate difference `m`.
///
/// Uses the closed interval `|sum_d - t * m| <= c_t`, a superset of the open
/// inversion set `{m : M_t(m) < 1 / alpha}`, so coverage is at least `1 - alpha`.
#[inline]
pub fn cs_contains_sum(
    sum_d: f64,
    t: usize,
    candidate_delta: f64,
    bound_b: f64,
    t_scale: f64,
    alpha: f64,
) -> bool {
    let c = cs_critical_value(t, bound_b, t_scale, alpha);
    (sum_d - t as f64 * candidate_delta).abs() <= c
}

/// Unclipped confidence sequence interval at time `t` (`lo`, `hi`).
pub fn cs_interval(sum_d: f64, t: usize, bound_b: f64, t_scale: f64, alpha: f64) -> (f64, f64) {
    let c = cs_critical_value(t, bound_b, t_scale, alpha);
    let t_f = t as f64;
    ((sum_d - c) / t_f, (sum_d + c) / t_f)
}

/// Fixed-horizon Wald interval coverage: `|estimate - delta| <= Z_975 * se`.
#[inline]
pub fn wald_contains(estimate: f64, se: f64, delta: f64) -> bool {
    (estimate - delta).abs() <= Z_975 * se
}

/// Compact pair of 64-bit masks representing up to 128 peek bits.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MaskPair {
    pub lo: u64,
    pub hi: u64,
}

impl MaskPair {
    /// Set bit `bit` (0-based peek index).
    #[inline]
    pub fn set(&mut self, bit: usize) {
        if bit < 64 {
            self.lo |= 1u64 << bit;
        } else {
            self.hi |= 1u64 << (bit - 64);
        }
    }

    /// Read bit `bit` (0-based peek index); out-of-range bits read as `false`.
    #[inline]
    pub fn get(&self, bit: usize) -> bool {
        if bit < 64 {
            (self.lo >> bit) & 1 == 1
        } else if bit < MAX_PEEKS {
            (self.hi >> (bit - 64)) & 1 == 1
        } else {
            false
        }
    }

    /// Whether every bit set in `keep` is also set in `self`.
    #[inline]
    pub fn contains_all(&self, keep: &MaskPair) -> bool {
        (self.lo & keep.lo) == keep.lo && (self.hi & keep.hi) == keep.hi
    }

    /// Number of set bits across both halves.
    #[inline]
    pub fn count_ones(&self) -> u32 {
        self.lo.count_ones() + self.hi.count_ones()
    }
}

/// Keep-mask for simultaneous coverage over the first `k` evenly spaced peeks
/// of an `n_peeks` canonical grid.
///
/// Requires `k` to divide `n_peeks`; the selected peek indices are
/// `step - 1, 2 * step - 1, ..., n_peeks - 1` with `step = n_peeks / k`.
pub fn prefix_keep_mask(n_peeks: usize, k: usize) -> Result<MaskPair, String> {
    if n_peeks == 0 || n_peeks > MAX_PEEKS {
        return Err(format!("n_peeks must be between 1 and {MAX_PEEKS}"));
    }
    if k == 0 || k > n_peeks || !n_peeks.is_multiple_of(k) {
        return Err(format!(
            "k must divide n_peeks and satisfy 1 <= k <= n_peeks (n_peeks={n_peeks}, k={k})"
        ));
    }
    let step = n_peeks / k;
    let mut mask = MaskPair::default();
    let mut index = step - 1;
    while index < n_peeks {
        mask.set(index);
        index += step;
    }
    Ok(mask)
}
