//! Unit and statistical tests for the pure safe-Rust core.
//!
//! Module-level `#![forbid(unsafe_code)]`: the tests exercise only the public
//! core API (`bandit`, `cs`, `sim`), with a small deterministic local RNG for
//! statistical checks so `cargo test` needs no Python toolchain.

#![forbid(unsafe_code)]

use crate::bandit::{
    aipw_scores, draw_reward, naive_estimate_and_se, propensities, propensity_lower_bound,
    regularized_means, score_bound, select_arm, wald_se, Policy, PRIOR_MEAN,
};
use crate::cs::{
    cs_contains_sum, cs_critical_value, cs_half_width, cs_interval, gaussian_mixture_evalue,
    prefix_keep_mask, wald_contains, MaskPair, MAX_PEEKS, Z_975,
};
use crate::sim::{
    count_prefix_coverage, peek_schedule, resolve_threads, run_replications, simulate_one,
    validate_peeks, BatchOutput, SimParams, MAX_THREADS,
};

fn approx(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

/// SplitMix64 (Steele, Lea & Flood 2014), used only to draw deterministic
/// uniforms for the statistical tests in this module.
struct TestRng {
    state: u64,
}

impl TestRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }
}

fn uniforms_for(n_rep: usize, horizon: usize, seed: u64) -> Vec<f64> {
    let mut rng = TestRng::new(seed);
    let mut out = Vec::with_capacity(n_rep * horizon * 2);
    for _ in 0..n_rep * horizon * 2 {
        out.push(rng.next_f64());
    }
    out
}

fn base_params(horizon: usize) -> SimParams {
    SimParams {
        horizon,
        p0: 0.45,
        p1: 0.55,
        policy: Policy::Adaptive,
        eta: 8.0,
        eps_explore: 0.2,
        alpha: 0.05,
        t_scale: 25.0,
        prior_strength: 1.0,
    }
}

fn mean_and_mc_se(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let ss: f64 = values.iter().map(|v| (v - mean) * (v - mean)).sum();
    let sd = (ss / (n - 1.0)).sqrt();
    (mean, sd / n.sqrt())
}

#[test]
fn propensity_bounds_sum_and_uniform_control() {
    for eps in [0.02_f64, 0.1, 0.5, 0.8] {
        let pi_min = eps * 0.5;
        assert_eq!(propensity_lower_bound(Policy::Adaptive, eps), pi_min);
        for eta in [0.0_f64, 4.0, 8.0, 32.0] {
            for i in 0..=40 {
                for j in 0..=40 {
                    let m0 = i as f64 / 40.0;
                    let m1 = j as f64 / 40.0;
                    let p = propensities(Policy::Adaptive, eta, eps, m0, m1);
                    assert!(p.pi0 >= pi_min - 1e-15 && p.pi0 <= 1.0 - pi_min + 1e-15);
                    assert!(p.pi1 >= pi_min - 1e-15 && p.pi1 <= 1.0 - pi_min + 1e-15);
                    assert!((p.pi0 + p.pi1 - 1.0).abs() < 1e-12);
                    if eta == 0.0 {
                        assert!(approx(p.pi0, 0.5, 1e-15));
                        assert!(approx(p.pi1, 0.5, 1e-15));
                    }
                }
            }
        }
    }
    // Symmetry and monotonicity in the arm-mean gap.
    let low = propensities(Policy::Adaptive, 8.0, 0.1, 0.20, 0.70);
    let swapped = propensities(Policy::Adaptive, 8.0, 0.1, 0.70, 0.20);
    assert!(approx(low.pi0, swapped.pi1, 1e-15));
    assert!(approx(low.pi1, swapped.pi0, 1e-15));
    assert!(low.pi1 > low.pi0);
    let gap_small = propensities(Policy::Adaptive, 8.0, 0.1, 0.45, 0.55);
    let gap_large = propensities(Policy::Adaptive, 8.0, 0.1, 0.20, 0.80);
    assert!(gap_large.pi1 > gap_small.pi1);
    // Uniform control ignores means and temperature.
    for (m0, m1) in [(0.0, 1.0), (0.9, 0.1), (0.5, 0.5)] {
        let pu = propensities(Policy::Uniform, 50.0, 0.1, m0, m1);
        assert_eq!(pu.pi0, 0.5);
        assert_eq!(pu.pi1, 0.5);
    }
    assert_eq!(Policy::parse("adaptive").unwrap(), Policy::Adaptive);
    assert_eq!(Policy::parse("uniform").unwrap(), Policy::Uniform);
    assert_eq!(Policy::Adaptive.as_str(), "adaptive");
    assert!(Policy::parse("greedy").is_err());
}

#[test]
fn aipw_score_bound_holds_and_is_approached() {
    for (eps, eta) in [(0.1_f64, 8.0_f64), (0.2, 16.0), (0.5, 8.0), (0.5, 32.0)] {
        let bound = score_bound(Policy::Adaptive, eps);
        assert_eq!(bound, 1.0 / (eps * 0.5));
        let mut max_abs = 0.0_f64;
        for i in 0..=200 {
            for j in 0..=200 {
                let m0 = i as f64 / 200.0;
                let m1 = j as f64 / 200.0;
                let p = propensities(Policy::Adaptive, eta, eps, m0, m1);
                for arm in [0usize, 1] {
                    let prop = if arm == 1 { p.pi1 } else { p.pi0 };
                    for y in [0.0_f64, 1.0] {
                        let (phi0, phi1) = aipw_scores(arm, prop, y, m0, m1);
                        let d = (phi1 - phi0).abs();
                        assert!(
                            d <= bound + 1e-12,
                            "eps={eps} eta={eta} m0={m0} m1={m1} arm={arm} y={y} D={d} B={bound}"
                        );
                        if d > max_abs {
                            max_abs = d;
                        }
                    }
                }
            }
        }
        assert!(
            max_abs > 0.5 * bound,
            "bound should be meaningfully approached: max |D| = {max_abs}, B = {bound}"
        );
    }
    // Uniform policy: pi = 0.5, B = 2. Corner m0 = m1 = 0.5, arm 1, Y = 1
    // gives D = 0.5 + (1 - 0.5) / 0.5 = 1.5; extreme means reach 2.
    let pu = propensities(Policy::Uniform, 8.0, 0.1, 0.0, 0.0);
    let (phi0, phi1) = aipw_scores(1, pu.pi1, 1.0, 0.0, 0.0);
    assert!(approx(phi1 - phi0, 2.0, 1e-15));
    assert_eq!(score_bound(Policy::Uniform, 0.1), 2.0);
}

#[test]
fn peek_schedule_and_peek_validation() {
    let sched = peek_schedule(2000, 100).unwrap();
    let expected: Vec<usize> = (1..=100).map(|k| 20 * k).collect();
    assert_eq!(sched, expected);
    let smoke = peek_schedule(400, 100).unwrap();
    assert_eq!(smoke, (1..=100).map(|k| 4 * k).collect::<Vec<_>>());
    let odd = peek_schedule(1234, 100).unwrap();
    assert_eq!(odd.len(), 100);
    assert_eq!(*odd.first().unwrap(), 12);
    assert_eq!(*odd.last().unwrap(), 1234);
    assert!(odd.windows(2).all(|w| w[1] > w[0]));
    // Every K dividing n_peeks selects a subset of the canonical peeks.
    for k in [1usize, 5, 10, 20, 50, 100] {
        let keep = prefix_keep_mask(100, k).unwrap();
        assert_eq!(keep.count_ones() as usize, k);
        assert!(keep.get(99));
    }
    assert!(peek_schedule(199, 100).is_err());
    assert!(peek_schedule(2000, 0).is_err());
    assert!(peek_schedule(2000, MAX_PEEKS + 1).is_err());
    assert!(validate_peeks(&[10, 5, 20], 100).is_err());
    assert!(validate_peeks(&[1, 20], 100).is_err());
    assert!(validate_peeks(&[20, 20], 100).is_err());
    assert!(validate_peeks(&[20, 101], 100).is_err());
    assert!(validate_peeks(&[], 100).is_err());
    let too_many: Vec<usize> = (2..=(MAX_PEEKS + 2)).collect();
    assert!(validate_peeks(&too_many, 300).is_err());
    assert!(validate_peeks(&[2, 100], 100).is_ok());
}

#[test]
fn params_and_thread_validation_reject_invalid_values() {
    let base = base_params(100);
    assert!(base.validate().is_ok());
    let mut cases: Vec<SimParams> = Vec::new();
    cases.push(SimParams { horizon: 9, ..base });
    for p0 in [-0.01_f64, 1.01, f64::NAN, f64::INFINITY] {
        cases.push(SimParams { p0, ..base });
    }
    for p1 in [-0.01_f64, 1.01, f64::NAN] {
        cases.push(SimParams { p1, ..base });
    }
    for eta in [-0.1_f64, f64::NAN, f64::INFINITY] {
        cases.push(SimParams { eta, ..base });
    }
    for eps_explore in [0.0_f64, 1.0, -0.2, 1.2, f64::NAN] {
        cases.push(SimParams {
            eps_explore,
            ..base
        });
    }
    for alpha in [0.0_f64, 1.0, -0.05, 1.5, f64::NAN] {
        cases.push(SimParams { alpha, ..base });
    }
    for t_scale in [0.0_f64, -1.0, f64::INFINITY, f64::NAN] {
        cases.push(SimParams { t_scale, ..base });
    }
    for prior_strength in [0.0_f64, -1.0, f64::INFINITY, f64::NAN] {
        cases.push(SimParams {
            prior_strength,
            ..base
        });
    }
    for bad in cases {
        assert!(bad.validate().is_err(), "should reject {bad:?}");
    }
    // Boundary values that are legal.
    let zero_eta = SimParams { eta: 0.0, ..base };
    assert!(zero_eta.validate().is_ok());
    let extreme_p = SimParams {
        p0: 0.0,
        p1: 1.0,
        ..base
    };
    assert!(extreme_p.validate().is_ok());
    assert_eq!(resolve_threads(Some(1)).unwrap(), 1);
    assert_eq!(resolve_threads(Some(MAX_THREADS)).unwrap(), MAX_THREADS);
    assert!(resolve_threads(Some(0)).is_err());
    assert!(resolve_threads(Some(MAX_THREADS + 1)).is_err());
    assert!((1..=MAX_THREADS).contains(&resolve_threads(None).unwrap()));
}

#[test]
fn cs_critical_value_matches_closed_form_and_scaling() {
    let (b, ts, alpha) = (4.0_f64, 250.0_f64, 0.05_f64);
    let mut prev_c = 0.0_f64;
    for t in [1usize, 2, 5, 10, 50, 100, 250, 500, 1000, 2000] {
        let u = t as f64 / ts;
        let expected = b * (2.0 * ts * (1.0 + u) * ((1.0 / alpha) * (1.0 + u).sqrt()).ln()).sqrt();
        let c = cs_critical_value(t, b, ts, alpha);
        assert!(approx(c, expected, 1e-9 * expected.max(1.0)));
        assert!(c > 0.0);
        assert!(c > prev_c);
        prev_c = c;
        assert!(approx(cs_half_width(t, b, ts, alpha), c / t as f64, 1e-15));
    }
    // Half-width shrinks from T/20 to T for the study scale.
    assert!(cs_half_width(2000, b, ts, alpha) < cs_half_width(100, b, ts, alpha));
    assert!(cs_half_width(2000, b, ts, alpha) < cs_half_width(1000, b, ts, alpha));
    // Smaller alpha is wider; B enters linearly.
    assert!(cs_critical_value(100, b, ts, 0.01) > cs_critical_value(100, b, ts, 0.05));
    assert!(approx(
        cs_critical_value(100, 8.0, ts, alpha),
        2.0 * cs_critical_value(100, b, ts, alpha),
        1e-12
    ));
}

#[test]
fn gaussian_mixture_evalue_matches_numerical_integration() {
    // E_{lambda ~ N(0, sigma^2)}[exp(lambda s - lambda^2 B^2 t / 2)] with
    // sigma^2 = 1 / (B^2 t_scale), integrated over z = lambda / sigma by
    // composite Simpson quadrature on [-10, 10].
    fn quadrature(t: usize, s: f64, b: f64, ts: f64) -> f64 {
        let sigma = 1.0 / (b * ts.sqrt());
        let n = 40_000usize; // even
        let a = -10.0_f64;
        let h = 20.0 / n as f64;
        let g = |z: f64| -> f64 {
            let lambda = sigma * z;
            let exponent = lambda * s - 0.5 * lambda * lambda * b * b * t as f64 - 0.5 * z * z;
            exponent.exp() / (2.0 * std::f64::consts::PI).sqrt()
        };
        let mut sum = g(a) + g(-a);
        for i in 1..n {
            let z = a + i as f64 * h;
            sum += if i % 2 == 0 { 2.0 } else { 4.0 } * g(z);
        }
        sum * h / 3.0
    }

    let cases = [
        (50usize, 3.0_f64, 4.0_f64, 250.0_f64),
        (500, -12.0, 10.0, 250.0),
        (2000, 40.0, 4.0, 250.0),
        (10, 0.0, 2.0, 50.0),
        (2000, -20.0, 20.0, 250.0),
    ];
    for (t, s, b, ts) in cases {
        let closed = gaussian_mixture_evalue(t, s, b, ts);
        let numeric = quadrature(t, s, b, ts);
        assert!(closed > 0.0 && closed.is_finite());
        assert!(
            approx(closed, numeric, 1e-7 * numeric.max(1e-12)),
            "t={t} s={s} B={b} t_scale={ts}: closed={closed} numeric={numeric}"
        );
    }
}

#[test]
fn cs_threshold_interval_and_evalue_are_equivalent() {
    let (b, ts, alpha) = (10.0_f64, 250.0_f64, 0.05_f64);
    for t in [2usize, 10, 100, 1000, 2000] {
        let c = cs_critical_value(t, b, ts, alpha);
        for mult in [-1.001_f64, -0.999, -0.5, 0.0, 0.5, 0.999, 1.001] {
            let s = mult * c;
            let inside = cs_contains_sum(s, t, 0.0, b, ts, alpha);
            let evalue = gaussian_mixture_evalue(t, s, b, ts);
            assert_eq!(inside, evalue <= 1.0 / alpha + 1e-12);
            assert_eq!(mult.abs() < 1.0, inside, "t={t} mult={mult}");
        }
        let (lo, hi) = cs_interval(4.5, t, b, ts, alpha);
        assert!(approx(hi - lo, 2.0 * c / t as f64, 1e-12));
        let mid = 0.5 * (lo + hi);
        assert!(cs_contains_sum(4.5, t, mid, b, ts, alpha));
        assert!(cs_contains_sum(4.5, t, lo + 1e-9, b, ts, alpha));
        assert!(!cs_contains_sum(4.5, t, lo - 1e-6, b, ts, alpha));
        assert!(!cs_contains_sum(4.5, t, hi + 1e-6, b, ts, alpha));
    }
}

#[test]
fn wald_contains_respects_boundary() {
    assert!(wald_contains(0.1 + Z_975 * 0.05, 0.05, 0.1));
    assert!(!wald_contains(0.1 + Z_975 * 0.05 + 1e-9, 0.05, 0.1));
    assert!(!wald_contains(0.1 + 1e-9, 0.0, 0.1));
    assert!(wald_contains(0.1, 0.0, 0.1));
}

#[test]
fn mask_pair_packing_and_prefix_keep_masks() {
    let mut full = MaskPair::default();
    for bit in 0..100 {
        assert!(!full.get(bit));
    }
    for bit in [0usize, 1, 31, 63, 64, 65, 99] {
        let mut m = MaskPair::default();
        m.set(bit);
        assert!(m.get(bit));
        assert_eq!(m.count_ones(), 1);
        if bit < 64 {
            assert_eq!(m.lo, 1u64 << bit);
            assert_eq!(m.hi, 0);
        } else {
            assert_eq!(m.lo, 0);
            assert_eq!(m.hi, 1u64 << (bit - 64));
        }
    }
    assert!(!full.get(100));
    assert!(!full.get(127));
    for bit in 0..100 {
        full.set(bit);
    }
    assert_eq!(full.lo, u64::MAX);
    assert_eq!(full.hi, (1u64 << 36) - 1);
    assert_eq!(full.count_ones(), 100);

    for (k, count) in [
        (1usize, 1usize),
        (5, 5),
        (10, 10),
        (20, 20),
        (50, 50),
        (100, 100),
    ] {
        let keep = prefix_keep_mask(100, k).unwrap();
        assert_eq!(keep.count_ones() as usize, count);
        assert!(full.contains_all(&keep));
    }
    let keep5 = prefix_keep_mask(100, 5).unwrap();
    assert_eq!(keep5.lo, (1u64 << 19) | (1u64 << 39) | (1u64 << 59));
    assert_eq!(keep5.hi, (1u64 << (79 - 64)) | (1u64 << (99 - 64)));
    let keep2 = prefix_keep_mask(100, 2).unwrap();
    assert_eq!(keep2.lo, 1u64 << 49);
    assert_eq!(keep2.hi, 1u64 << (99 - 64));
    let keep1 = prefix_keep_mask(100, 1).unwrap();
    assert_eq!(keep1.lo, 0);
    assert_eq!(keep1.hi, 1u64 << (99 - 64));

    let mut only_last = MaskPair::default();
    only_last.set(99);
    assert!(only_last.contains_all(&keep1));
    assert!(!only_last.contains_all(&keep2));
    assert!(!only_last.contains_all(&keep5));

    assert!(prefix_keep_mask(100, 0).is_err());
    assert!(prefix_keep_mask(100, 3).is_err());
    assert!(prefix_keep_mask(100, 101).is_err());
    assert!(prefix_keep_mask(0, 1).is_err());
    assert!(prefix_keep_mask(MAX_PEEKS + 1, 1).is_err());
}

#[test]
fn subgaussian_mgf_bound_holds_at_concrete_policy_states() {
    let (p0, p1) = (0.45_f64, 0.55_f64);
    let delta = p1 - p0;
    let (eta, eps) = (8.0_f64, 0.1_f64);
    let states = [
        (0.5_f64, 0.5_f64),
        (0.2, 0.3),
        (0.55, 0.65),
        (0.1, 0.9),
        (0.9, 0.1),
    ];
    let lambdas: Vec<f64> = (-30..=30).map(|i| i as f64 * 0.05).collect();

    // Uniform policy first, then adaptive at each state.
    let mut configs: Vec<(Policy, f64, f64)> = vec![(Policy::Uniform, 0.0, 0.0)];
    for (m0, m1) in states {
        configs.push((Policy::Adaptive, m0, m1));
    }
    for (policy, m0, m1) in configs {
        let p = propensities(policy, eta, eps, m0, m1);
        let bound = score_bound(policy, eps);
        let mut outcomes: Vec<(f64, f64)> = Vec::new(); // (prob, D)
        for arm in [0usize, 1] {
            let pi = if arm == 1 { p.pi1 } else { p.pi0 };
            let pa = if arm == 1 { p1 } else { p0 };
            let prop = pi;
            for y in [0.0_f64, 1.0] {
                let prob = pi * if y == 1.0 { pa } else { 1.0 - pa };
                let (phi0, phi1) = aipw_scores(arm, prop, y, m0, m1);
                outcomes.push((prob, phi1 - phi0));
            }
        }
        let prob_sum: f64 = outcomes.iter().map(|(prob, _)| prob).sum();
        assert!(approx(prob_sum, 1.0, 1e-15));
        let mean_d: f64 = outcomes.iter().map(|(prob, d)| prob * d).sum();
        assert!(
            approx(mean_d, delta, 1e-12),
            "conditional mean D should equal delta: {mean_d} vs {delta} at state ({m0},{m1}) policy {policy:?}"
        );
        for &lambda in &lambdas {
            let mgf: f64 = outcomes
                .iter()
                .map(|(prob, d)| prob * (lambda * (d - delta)).exp())
                .sum();
            let bound_mgf = (lambda * lambda * bound * bound * 0.5).exp();
            assert!(
                mgf <= bound_mgf * (1.0 + 1e-12),
                "MGF bound violated at state ({m0},{m1}) policy {policy:?} lambda={lambda}: {mgf} > {bound_mgf}"
            );
        }
    }
}

fn hand_path_uniforms(horizon: usize, u_select: f64, u_reward: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(2 * horizon);
    for _ in 0..horizon {
        out.push(u_select);
        out.push(u_reward);
    }
    out
}

#[test]
fn simulate_one_matches_hand_computed_path_and_streaming_checks() {
    let horizon = 10usize;
    let params = SimParams {
        horizon,
        p0: 0.45,
        p1: 0.55,
        policy: Policy::Uniform,
        eta: 8.0,
        eps_explore: 0.2,
        alpha: 0.05,
        t_scale: 5.0,
        prior_strength: 1.0,
    };
    assert!(params.validate().is_ok());
    let peeks = [2usize, 5, 10];
    // u_select = 0.99 >= pi_1 = 0.5 always chooses arm 0; u_reward = 0.0 < p0
    // always yields Y = 1 on arm 0. Every step contributes one observation to
    // arm 0 and none to arm 1.
    let uniforms = hand_path_uniforms(horizon, 0.99, 0.0);
    let out = simulate_one(&uniforms, &params, &peeks).unwrap();

    // Naive: mean1 = 0 (empty arm convention), mean0 = 1 -> -1; se = 0.
    assert!(approx(out.final_estimates[0], -1.0, 0.0));
    assert!(approx(out.final_se[0], 0.0, 0.0));
    // IPW: arm 0 chosen every step, iw = Y / 0.5 = 2 -> (0 - 20) / 10 = -2; se = 0.
    assert!(approx(out.final_estimates[1], -2.0, 1e-14));
    assert!(approx(out.final_se[1], 0.0, 1e-14));

    // Independent per-step recomputation of the AIPW path.
    let delta = params.delta();
    let bound_b = params.bound_b();
    let mut sum_d = 0.0_f64;
    let mut sum_d2 = 0.0_f64;
    let mut d_values = Vec::new();
    let mut sum_prefix = Vec::new();
    for i in 0..horizon {
        let m0 = (i as f64 + PRIOR_MEAN * 1.0) / (i as f64 + 1.0);
        let m1 = PRIOR_MEAN;
        let (phi0, phi1) = aipw_scores(0, 0.5, 1.0, m0, m1);
        let d = phi1 - phi0;
        d_values.push(d);
        sum_d += d;
        sum_d2 += d * d;
        sum_prefix.push((sum_d, sum_d2));
    }
    let expected_aipw = sum_d / horizon as f64;
    assert!(approx(out.final_estimates[2], expected_aipw, 1e-12));
    assert!(approx(
        out.final_estimates[2],
        -0.5 - 0.05 * (1..=10).map(|k| 1.0 / k as f64).sum::<f64>(),
        1e-12
    ));
    let expected_se_a = wald_se(sum_d, sum_d2, horizon);
    assert!(approx(out.final_se[2], expected_se_a, 1e-12));

    // Recompute peek masks and all-t flags independently.
    let mut expected_naive = MaskPair::default();
    let mut expected_aipw = MaskPair::default();
    let mut expected_cs = MaskPair::default();
    let mut expected_ever_wald = false;
    let mut expected_ever_cs = false;
    for t in 1..=horizon {
        let (sd, sd2) = sum_prefix[t - 1];
        let cs_hold = cs_contains_sum(sd, t, delta, bound_b, params.t_scale, params.alpha);
        if !cs_hold {
            expected_ever_cs = true;
        }
        if t >= 2 {
            let a_hat = sd / t as f64;
            let a_se = wald_se(sd, sd2, t);
            let a_hold = wald_contains(a_hat, a_se, delta);
            if !a_hold {
                expected_ever_wald = true;
            }
            // Naive estimate is -1 with se 0 at every t >= 2 (arm 1 empty).
            let (naive_hat, naive_se) = naive_estimate_and_se([t as f64, 0.0], [t as u64, 0]);
            assert!(approx(naive_hat, -1.0, 0.0));
            assert_eq!(naive_se, 0.0);
            let n_hold = wald_contains(naive_hat, naive_se, delta);
            if let Some(idx) = peeks.iter().position(|&p| p == t) {
                if n_hold {
                    expected_naive.set(idx);
                }
                if a_hold {
                    expected_aipw.set(idx);
                }
                if cs_hold {
                    expected_cs.set(idx);
                }
            }
        }
    }
    assert_eq!(out.naive_mask, expected_naive);
    assert_eq!(out.aipw_mask, expected_aipw);
    assert_eq!(out.cs_mask, expected_cs);
    assert_eq!(out.naive_mask, MaskPair::default());
    assert_eq!(out.ever_miss_wald_all_t, expected_ever_wald);
    assert_eq!(out.ever_miss_cs_all_t, expected_ever_cs);
    // Sanity: the AIPW path has sample variance > 0 since D_t varies with t.
    assert!(d_values.windows(2).any(|w| w[0] != w[1]));
}

#[test]
fn simulate_one_arm_one_path_and_adaptive_state_dependence() {
    let horizon = 10usize;
    let mut params = base_params(horizon);
    params.policy = Policy::Uniform;
    params.p0 = 0.45;
    params.p1 = 0.55;
    let peeks = [5usize, 10];
    // u_select = 0.0 < 0.5 always chooses arm 1; u_reward = 0.0 < p1 -> Y = 1.
    let uniforms = hand_path_uniforms(horizon, 0.0, 0.0);
    let out = simulate_one(&uniforms, &params, &peeks).unwrap();
    assert!(approx(out.final_estimates[0], 1.0, 0.0)); // mean1 = 1, mean0 = 0
    assert!(approx(out.final_estimates[1], 2.0, 1e-14));
    let h10: f64 = (1..=10).map(|k| 1.0 / k as f64).sum();
    assert!(approx(out.final_estimates[2], 0.5 + 0.05 * h10, 1e-12));
    // Determinism: identical inputs produce bit-identical outputs.
    let again = simulate_one(&uniforms, &params, &peeks).unwrap();
    assert_eq!(out, again);

    // Adaptive policy depends on past observations: after arm 1 yields Y = 1,
    // m1 = 0.75 > m0 = 0.5 and pi_1 rises well above 0.5.
    let p_after = propensities(Policy::Adaptive, 8.0, 0.1, 0.5, 0.75);
    assert!(p_after.pi1 > 0.8);
    let p_start = propensities(Policy::Adaptive, 8.0, 0.1, 0.5, 0.5);
    assert!(approx(p_start.pi1, 0.5, 1e-15));
    assert_eq!(select_arm(p_after.pi1, 0.55), 1);
    assert_eq!(select_arm(0.5, 0.55), 0);
    assert_eq!(select_arm(0.5, 0.4999999), 1);
    assert_eq!(draw_reward(1, 0.45, 0.55, 0.54), 1.0);
    assert_eq!(draw_reward(1, 0.45, 0.55, 0.5500001), 0.0);
    let (m0, m1) = regularized_means([1.0, 2.0], [1, 3], 1.0);
    assert!(approx(m0, 0.75, 1e-15));
    assert!(approx(m1, 2.5 / 4.0, 1e-15));

    // Changing one past reward flips the second arm draw under the adaptive
    // policy while the uniform control ignores it.
    let mut u_adaptive = hand_path_uniforms(horizon, 0.55, 0.0);
    u_adaptive[0] = 0.49; // arm 1 at step 1, then Y = 1
    let out_adaptive = simulate_one(&u_adaptive, &params_adaptive(horizon), &peeks).unwrap();
    let out_uniform = simulate_one(&u_adaptive, &params, &peeks).unwrap();
    // Uniform: step 1 selects arm 1 (u = 0.49 < 0.5, Y = 1 since 0.0 < 0.55),
    // steps 2..10 select arm 0 (u = 0.55 >= 0.5, Y = 1 since 0.0 < 0.45), so
    // both arm means are 1 and the naive difference is 0.
    assert!(approx(out_uniform.final_estimates[0], 0.0, 1e-15));
    // Adaptive: step 2 has pi_1 ~ 0.84 > 0.55, so arm 1 is selected again and
    // the arm-0 count stays zero -> naive estimate is +1 with the empty-arm convention.
    assert!(approx(out_adaptive.final_estimates[0], 1.0, 1e-15));
}

fn params_adaptive(horizon: usize) -> SimParams {
    SimParams {
        horizon,
        p0: 0.45,
        p1: 0.55,
        policy: Policy::Adaptive,
        eta: 8.0,
        eps_explore: 0.1,
        alpha: 0.05,
        t_scale: 25.0,
        prior_strength: 1.0,
    }
}

#[test]
fn run_replications_is_thread_invariant_and_matches_single_calls() {
    let n_rep = 24usize;
    let horizon = 60usize;
    let peeks = peek_schedule(horizon, 15).unwrap();
    let uniforms = uniforms_for(n_rep, horizon, 2026);
    for policy in [Policy::Adaptive, Policy::Uniform] {
        let mut params = base_params(horizon);
        params.policy = policy;
        let single = run_replications(&uniforms, n_rep, &params, &peeks, Some(1)).unwrap();
        for threads in [2usize, 4, 8] {
            let multi = run_replications(&uniforms, n_rep, &params, &peeks, Some(threads)).unwrap();
            assert_batch_bit_equal(&single, &multi);
        }
        // Batch rows equal direct per-replication calls bit for bit.
        for rep in 0..n_rep {
            let row = simulate_one(
                &uniforms[rep * 2 * horizon..(rep + 1) * 2 * horizon],
                &params,
                &peeks,
            )
            .unwrap();
            assert_eq!(single.final_estimates[rep], row.final_estimates);
            assert_eq!(single.final_se[rep], row.final_se);
            assert_eq!(single.naive_mask[rep], row.naive_mask);
            assert_eq!(single.aipw_mask[rep], row.aipw_mask);
            assert_eq!(single.cs_mask[rep], row.cs_mask);
            assert_eq!(single.ever_miss_wald_all_t[rep], row.ever_miss_wald_all_t);
            assert_eq!(single.ever_miss_cs_all_t[rep], row.ever_miss_cs_all_t);
        }
        // Coverage helper matches a manual bitmask reduction for valid K.
        for k in [1usize, 3, 5, 15] {
            let keep = prefix_keep_mask(15, k).unwrap();
            let manual = single
                .aipw_mask
                .iter()
                .filter(|mask| mask.contains_all(&keep))
                .count();
            assert_eq!(
                count_prefix_coverage(&single.aipw_mask, 15, k).unwrap(),
                manual
            );
            assert!(manual <= n_rep);
        }
    }
}

fn assert_batch_bit_equal(a: &BatchOutput, b: &BatchOutput) {
    assert_eq!(a.final_estimates.len(), b.final_estimates.len());
    for rep in 0..a.final_estimates.len() {
        for m in 0..3 {
            assert_eq!(
                a.final_estimates[rep][m].to_bits(),
                b.final_estimates[rep][m].to_bits()
            );
            assert_eq!(a.final_se[rep][m].to_bits(), b.final_se[rep][m].to_bits());
        }
        assert_eq!(a.naive_mask[rep], b.naive_mask[rep]);
        assert_eq!(a.aipw_mask[rep], b.aipw_mask[rep]);
        assert_eq!(a.cs_mask[rep], b.cs_mask[rep]);
        assert_eq!(a.ever_miss_wald_all_t[rep], b.ever_miss_wald_all_t[rep]);
        assert_eq!(a.ever_miss_cs_all_t[rep], b.ever_miss_cs_all_t[rep]);
    }
}

#[test]
fn run_replications_rejects_bad_shapes_peeks_and_threads() {
    let params = base_params(30);
    let peeks = [10usize, 20, 30];
    let uniforms = uniforms_for(3, 30, 7);
    assert!(run_replications(&uniforms, 3, &params, &peeks, Some(1)).is_ok());
    // Wrong array length.
    assert!(
        run_replications(&uniforms[..uniforms.len() - 1], 3, &params, &peeks, Some(1)).is_err()
    );
    // Zero replications.
    assert!(run_replications(&[], 0, &params, &peeks, Some(1)).is_err());
    // Bad peek arrays.
    assert!(run_replications(&uniforms, 3, &params, &[], Some(1)).is_err());
    assert!(run_replications(&uniforms, 3, &params, &[10, 10, 30], Some(1)).is_err());
    assert!(run_replications(&uniforms, 3, &params, &[1, 20, 30], Some(1)).is_err());
    assert!(run_replications(&uniforms, 3, &params, &[10, 20, 31], Some(1)).is_err());
    // Bad thread counts.
    assert!(run_replications(&uniforms, 3, &params, &peeks, Some(0)).is_err());
    assert!(run_replications(&uniforms, 3, &params, &peeks, Some(MAX_THREADS + 1)).is_err());
    // Invalid parameters are rejected before running.
    let bad = SimParams {
        alpha: 1.0,
        ..params
    };
    assert!(run_replications(&uniforms, 3, &bad, &peeks, Some(1)).is_err());
    // Direct simulate_one length check.
    assert!(simulate_one(&uniforms[..uniforms.len() - 1], &params, &peeks).is_err());
    assert!(simulate_one(&uniforms[..60], &params, &peeks).is_ok());
}

#[test]
fn final_coverage_and_final_peek_bits_agree() {
    let n_rep = 60usize;
    let horizon = 80usize;
    let peeks = peek_schedule(horizon, 20).unwrap();
    let params = params_adaptive(horizon);
    let uniforms = uniforms_for(n_rep, horizon, 99);
    let out = run_replications(&uniforms, n_rep, &params, &peeks, Some(2)).unwrap();
    let delta = params.delta();
    let mut naive_cov = 0usize;
    let mut aipw_cov = 0usize;
    for rep in 0..n_rep {
        let n_hold = wald_contains(out.final_estimates[rep][0], out.final_se[rep][0], delta);
        let a_hold = wald_contains(out.final_estimates[rep][2], out.final_se[rep][2], delta);
        assert_eq!(n_hold, out.naive_mask[rep].get(19));
        assert_eq!(a_hold, out.aipw_mask[rep].get(19));
        if n_hold {
            naive_cov += 1;
        }
        if a_hold {
            aipw_cov += 1;
        }
        // The all-t Wald flag covers t = 2..=T, which includes the final peek.
        if !a_hold {
            assert!(out.ever_miss_wald_all_t[rep]);
        }
    }
    assert_eq!(
        count_prefix_coverage(&out.naive_mask, 20, 1).unwrap(),
        naive_cov
    );
    assert_eq!(
        count_prefix_coverage(&out.aipw_mask, 20, 1).unwrap(),
        aipw_cov
    );
    // Every estimate and standard error is finite.
    for rep in 0..n_rep {
        for m in 0..3 {
            assert!(out.final_estimates[rep][m].is_finite());
            assert!(out.final_se[rep][m].is_finite() && out.final_se[rep][m] >= 0.0);
        }
    }
}

#[test]
fn aipw_is_unbiased_and_naive_biased_under_adaptive_allocation() {
    let n_rep = 6_000usize;
    let horizon = 200usize;
    let peeks = peek_schedule(horizon, 50).unwrap();
    let uniforms = uniforms_for(n_rep, horizon, 31415);
    let params = params_adaptive(horizon);
    let delta = params.delta();
    let out = run_replications(&uniforms, n_rep, &params, &peeks, Some(1)).unwrap();
    let naive: Vec<f64> = out.final_estimates.iter().map(|e| e[0] - delta).collect();
    let ipw: Vec<f64> = out.final_estimates.iter().map(|e| e[1] - delta).collect();
    let aipw: Vec<f64> = out.final_estimates.iter().map(|e| e[2] - delta).collect();
    let (bias_n, se_n) = mean_and_mc_se(&naive);
    let (bias_i, se_i) = mean_and_mc_se(&ipw);
    let (bias_a, se_a) = mean_and_mc_se(&aipw);
    // Doubly robust online scores are exactly conditionally unbiased.
    assert!(
        bias_a.abs() <= 4.0 * se_a,
        "AIPW bias {bias_a:+.6} +- {se_a:.6} (z={:.2})",
        bias_a / se_a
    );
    assert!(
        bias_i.abs() <= 4.0 * se_i,
        "IPW bias {bias_i:+.6} +- {se_i:.6} (z={:.2})",
        bias_i / se_i
    );
    // Naive difference in means carries positive adaptive-sampling bias at
    // this short horizon and strong temperature; it is statistically clear.
    assert!(
        bias_n > 3.0 * se_n,
        "expected clear positive naive bias, got {bias_n:+.6} +- {se_n:.6} (z={:.2})",
        bias_n / se_n
    );
    // IPW is unbiased but noisier than AIPW under unequal allocation.
    let mean_se_ipw = out.final_se.iter().map(|s| s[1]).sum::<f64>() / n_rep as f64;
    let mean_se_aipw = out.final_se.iter().map(|s| s[2]).sum::<f64>() / n_rep as f64;
    assert!(
        mean_se_ipw > 1.05 * mean_se_aipw,
        "IPW mean SE {mean_se_ipw} vs AIPW {mean_se_aipw}"
    );
    // AIPW final Wald coverage stays near nominal for this adaptive policy.
    let a_cov = out
        .final_estimates
        .iter()
        .zip(out.final_se.iter())
        .filter(|(e, s)| wald_contains(e[2], s[2], delta))
        .count() as f64
        / n_rep as f64;
    assert!((a_cov - 0.95).abs() < 0.025, "AIPW final coverage {a_cov}");
}

#[test]
fn null_time_uniform_cs_holds_over_all_steps_and_peeking_breaks_wald() {
    let n_rep = 4_000usize;
    let horizon = 200usize;
    let n_peeks = 50usize;
    let peeks = peek_schedule(horizon, n_peeks).unwrap();
    let uniforms = uniforms_for(n_rep, horizon, 27182);
    let params = SimParams {
        p0: 0.50,
        p1: 0.50,
        ..params_adaptive(horizon)
    };
    let alpha = params.alpha;
    let out = run_replications(&uniforms, n_rep, &params, &peeks, Some(1)).unwrap();
    let cs_rate = out.ever_miss_cs_all_t.iter().filter(|&&v| v).count() as f64 / n_rep as f64;
    let wald_rate = out.ever_miss_wald_all_t.iter().filter(|&&v| v).count() as f64 / n_rep as f64;
    let mc_se = (alpha * (1.0 - alpha) / n_rep as f64).sqrt();
    let bound = alpha + 4.0 * mc_se;
    assert!(
        cs_rate <= bound,
        "CS ever-exclusion {cs_rate} exceeds Ville band {bound}"
    );
    assert!(
        wald_rate > bound,
        "fixed-sample Wald ever-miss rate {wald_rate} should exceed {bound}"
    );
    // Simultaneous coverage over the first K=1 and K=50 peeks.
    let wald_k1 = count_prefix_coverage(&out.aipw_mask, n_peeks, 1).unwrap() as f64 / n_rep as f64;
    let wald_k50 =
        count_prefix_coverage(&out.aipw_mask, n_peeks, n_peeks).unwrap() as f64 / n_rep as f64;
    let cs_k50 =
        count_prefix_coverage(&out.cs_mask, n_peeks, n_peeks).unwrap() as f64 / n_rep as f64;
    assert!(
        wald_k1 > 0.92 && wald_k1 < 0.98,
        "K=1 Wald coverage {wald_k1}"
    );
    assert!(
        wald_k50 < wald_k1 - 0.05,
        "peeking should reduce Wald coverage: K=1 {wald_k1}, K={n_peeks} {wald_k50}"
    );
    assert!(
        cs_k50 >= 1.0 - alpha - 4.0 * (alpha * (1.0 - alpha) / n_rep as f64).sqrt(),
        "CS simultaneous coverage {cs_k50}"
    );
    assert!(cs_k50 >= wald_k50);
}
