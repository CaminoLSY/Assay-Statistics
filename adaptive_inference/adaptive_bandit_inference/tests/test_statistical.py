"""Statistical verification tests on fixed deterministic seeds.

Every assertion is computed from recorded simulation outputs (bias and Monte
Carlo standard errors from the same replications), never from hard-coded
result constants.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from adaptive_bandit_inference import analyze, engine
from adaptive_bandit_inference import reference as ref

T = 400
R = 4000
N_PEEKS = 100
PEEKS = ref.peek_schedule(T, N_PEEKS)
ALPHA = 0.05
PARAMS = dict(
    eta=16.0,
    eps_explore=0.3,
    alpha=ALPHA,
    t_scale=50.0,
    prior_strength=1.0,
    peek_times=PEEKS,
)


@lru_cache(maxsize=None)
def _run_cell(policy: str, p0: float, p1: float, seed: int) -> dict:
    uniforms = ref.draw_uniform_chunk(seed, 0, R, T)
    return engine.run_replications(
        uniforms, p0=p0, p1=p1, policy=policy, threads=4, **PARAMS
    )


def _bias_and_mc_se(errors: np.ndarray) -> tuple[float, float]:
    errors = np.asarray(errors, dtype=np.float64)
    bias = float(np.mean(errors))
    mc_se = float(np.std(errors, ddof=1) / math.sqrt(len(errors)))
    return bias, mc_se


def _coverage_k(out: dict, method: str, k: int) -> float:
    lo_key, hi_key = {
        "naive_wald": ("naive_mask_lo", "naive_mask_hi"),
        "aipw_wald": ("aipw_mask_lo", "aipw_mask_hi"),
        "aipw_time_uniform_cs": ("cs_mask_lo", "cs_mask_hi"),
    }[method]
    hold = analyze.hold_all_prefix(out[lo_key], out[hi_key], N_PEEKS, k)
    return float(np.mean(hold))


def test_aipw_and_ipw_unbiased_while_naive_biased_under_adaptive_allocation():
    out = _run_cell("adaptive", 0.45, 0.55, 7001)
    delta = 0.10
    results = {}
    for index, name in ((1, "ipw"), (2, "aipw")):
        bias, mc_se = _bias_and_mc_se(out["final_estimates"][:, index] - delta)
        results[name] = (bias, mc_se)
        assert abs(bias) <= 4.0 * mc_se, f"{name} bias {bias:+.6f} +- {mc_se:.6f} (z={bias / mc_se:+.2f})"
    naive_bias, naive_se = _bias_and_mc_se(out["final_estimates"][:, 0] - delta)
    results["naive"] = (naive_bias, naive_se)
    # Naive difference in means carries positive adaptive-sampling bias at
    # T = 400 that is statistically clear at R = 4,000.
    assert naive_bias > 3.0 * naive_se, (
        f"naive bias {naive_bias:+.6f} +- {naive_se:.6f} (z={naive_bias / naive_se:+.2f})"
    )
    # IPW is unbiased but noisier than AIPW under unequal allocation.
    mean_se_ipw = float(np.mean(out["final_se"][:, 1]))
    mean_se_aipw = float(np.mean(out["final_se"][:, 2]))
    assert mean_se_ipw > 1.05 * mean_se_aipw, (mean_se_ipw, mean_se_aipw)


def test_uniform_randomization_removes_naive_bias():
    uniform = _run_cell("uniform", 0.45, 0.55, 8001)
    adaptive = _run_cell("adaptive", 0.45, 0.55, 7001)
    delta = 0.10
    uniform_bias, uniform_se = _bias_and_mc_se(uniform["final_estimates"][:, 0] - delta)
    assert abs(uniform_bias) <= 4.0 * uniform_se, (
        f"uniform naive bias {uniform_bias:+.6f} +- {uniform_se:.6f}"
    )
    adaptive_bias, adaptive_se = _bias_and_mc_se(adaptive["final_estimates"][:, 0] - delta)
    z_diff = (adaptive_bias - uniform_bias) / math.hypot(adaptive_se, uniform_se)
    assert z_diff > 3.0, f"adaptive minus uniform naive bias z = {z_diff:.2f}"
    for index, name in ((1, "ipw"), (2, "aipw")):
        bias, mc_se = _bias_and_mc_se(uniform["final_estimates"][:, index] - delta)
        assert abs(bias) <= 4.0 * mc_se, f"uniform {name} bias {bias:+.6f} +- {mc_se:.6f}"


def test_null_time_uniform_cs_holds_over_all_steps_while_wald_peeking_fails():
    out = _run_cell("adaptive", 0.50, 0.50, 9001)
    mc_se_null = math.sqrt(ALPHA * (1.0 - ALPHA) / R)
    ville_band = ALPHA + 4.0 * mc_se_null
    cs_ever = float(np.mean(out["ever_miss_cs_all_t"]))
    wald_ever = float(np.mean(out["ever_miss_wald_all_t"]))
    assert cs_ever <= ville_band, f"CS ever-exclusion {cs_ever} exceeds band {ville_band}"
    assert wald_ever > ville_band, f"Wald all-t ever-miss {wald_ever} should exceed {ville_band}"

    # Simultaneous coverage over K=1 vs K=100 peeks computed from the bitmasks.
    for method in ("naive_wald", "aipw_wald"):
        cov_k1 = _coverage_k(out, method, 1)
        cov_k100 = _coverage_k(out, method, N_PEEKS)
        assert cov_k100 < cov_k1 - 0.05, f"{method}: K=1 {cov_k1:.4f}, K=100 {cov_k100:.4f}"
    cs_k1 = _coverage_k(out, "aipw_time_uniform_cs", 1)
    cs_k100 = _coverage_k(out, "aipw_time_uniform_cs", N_PEEKS)
    aipw_k100 = _coverage_k(out, "aipw_wald", N_PEEKS)
    assert cs_k1 >= 1.0 - ville_band
    assert cs_k100 >= 1.0 - ville_band
    assert cs_k100 > aipw_k100


def test_final_T_coverage_and_peeking_summary_from_masks():
    out = _run_cell("adaptive", 0.45, 0.55, 7001)
    delta = 0.10
    direct_aipw = np.abs(out["final_estimates"][:, 2] - delta) <= ref.Z_975 * out["final_se"][:, 2]
    aipw_k1 = analyze.hold_all_prefix(out["aipw_mask_lo"], out["aipw_mask_hi"], N_PEEKS, 1)
    # K=1 selects the final peek T=400, which must equal the direct final-T Wald check.
    assert np.array_equal(direct_aipw, aipw_k1)
    final_cov = float(np.mean(direct_aipw))
    assert 0.92 <= final_cov <= 0.98, f"AIPW final coverage {final_cov}"
    aipw_k100 = _coverage_k(out, "aipw_wald", N_PEEKS)
    assert aipw_k100 < final_cov - 0.05, (aipw_k100, final_cov)
    # CS coverage at K=1 and K=100 respects the Ville bound with MC slack.
    mc_se = math.sqrt(0.95 * 0.05 / R)
    for k in (1, 5, 25, N_PEEKS):
        assert _coverage_k(out, "aipw_time_uniform_cs", k) >= 0.95 - 4.0 * mc_se


def test_summary_rows_are_exact_functions_of_recorded_arrays():
    out = _run_cell("adaptive", 0.45, 0.55, 7001)
    delta = 0.10
    masks = {
        "naive_wald": (out["naive_mask_lo"], out["naive_mask_hi"]),
        "aipw_wald": (out["aipw_mask_lo"], out["aipw_mask_hi"]),
        "aipw_time_uniform_cs": (out["cs_mask_lo"], out["cs_mask_hi"]),
    }
    k_values = (1, 5, 10, 20, 50, 100)
    sim_rows = analyze.simultaneous_coverage_rows(
        regime="alt", policy="adaptive", n_replications=R, n_peeks=N_PEEKS,
        k_values=k_values, masks=masks, alpha=ALPHA,
    )
    assert len(sim_rows) == len(k_values) * 3
    for row in sim_rows:
        p = row["n_hold"] / row["n_replications"]
        assert row["simultaneous_coverage"] == p
        assert row["coverage_mc_se"] == math.sqrt(p * (1.0 - p) / R)
        assert row["nominal_target"] == 1.0 - ALPHA
        assert row["n_hold"] == int(np.count_nonzero(_coverage_mask(out, row["method"], row["K"])))

    est_rows = analyze.estimator_bias_and_coverage_rows(
        regime="alt", policy="adaptive", final_estimates=out["final_estimates"],
        final_se=out["final_se"], delta=delta, alpha=ALPHA,
    )
    assert [row["estimator"] for row in est_rows] == ["naive", "ipw", "aipw"]
    for index, row in enumerate(est_rows):
        errors = out["final_estimates"][:, index] - delta
        assert abs(row["bias"] - float(np.mean(errors))) < 1e-15
        assert abs(row["rmse"] - float(np.sqrt(np.mean(errors ** 2)))) < 1e-15
        covered = np.abs(out["final_estimates"][:, index] - delta) <= ref.Z_975 * out["final_se"][:, index]
        assert abs(row["empirical_coverage_at_T"] - float(np.mean(covered))) < 1e-15
        assert abs(row["mean_se"] - float(np.mean(out["final_se"][:, index]))) < 1e-15

    all_t_rows = analyze.all_t_violation_rows(
        regime="alt", policy="adaptive", ever_miss_wald=out["ever_miss_wald_all_t"],
        ever_miss_cs=out["ever_miss_cs_all_t"], alpha=ALPHA,
    )
    by_method = {row["method"]: row for row in all_t_rows}
    assert by_method["aipw_wald"]["exceeds_alpha"] == (
        by_method["aipw_wald"]["violation_rate"] > ALPHA
    )
    assert by_method["aipw_wald"]["exceeds_alpha"] is True
    assert by_method["aipw_time_uniform_cs"]["violation_rate"] <= ALPHA
    assert by_method["aipw_time_uniform_cs"]["exceeds_alpha"] is False


def _coverage_mask(out: dict, method: str, k: int) -> np.ndarray:
    lo_key, hi_key = {
        "naive_wald": ("naive_mask_lo", "naive_mask_hi"),
        "aipw_wald": ("aipw_mask_lo", "aipw_mask_hi"),
        "aipw_time_uniform_cs": ("cs_mask_lo", "cs_mask_hi"),
    }[method]
    return analyze.hold_all_prefix(out[lo_key], out[hi_key], N_PEEKS, k)
