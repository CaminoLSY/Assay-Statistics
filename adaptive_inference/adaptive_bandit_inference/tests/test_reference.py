"""Pure-Python reference tests: formulas, closed forms, hand paths, validation."""
from __future__ import annotations

import math

import numpy as np
import pytest
from adaptive_bandit_inference import analyze
from adaptive_bandit_inference import reference as ref


def test_propensities_bounds_sum_and_uniform_control():
    for eps in (0.02, 0.1, 0.3, 0.8):
        pi_min = ref.propensity_lower_bound("adaptive", eps)
        assert pi_min == eps * 0.5
        for eta in (0.0, 4.0, 16.0, 48.0):
            for m0 in np.linspace(0.0, 1.0, 21):
                for m1 in np.linspace(0.0, 1.0, 21):
                    pi0, pi1 = ref.propensities("adaptive", eta, eps, float(m0), float(m1))
                    assert pi_min - 1e-15 <= pi0 <= 1.0 - pi_min + 1e-15
                    assert pi_min - 1e-15 <= pi1 <= 1.0 - pi_min + 1e-15
                    assert abs(pi0 + pi1 - 1.0) < 1e-12
                    if eta == 0.0:
                        assert abs(pi0 - 0.5) < 1e-15 and abs(pi1 - 0.5) < 1e-15
    # Symmetry and monotonicity.
    a = ref.propensities("adaptive", 16.0, 0.3, 0.2, 0.7)
    b = ref.propensities("adaptive", 16.0, 0.3, 0.7, 0.2)
    assert abs(a[0] - b[1]) < 1e-15 and abs(a[1] - b[0]) < 1e-15
    assert a[1] > a[0]
    # Uniform control ignores mean estimates and temperature.
    for m0, m1 in ((0.0, 1.0), (0.9, 0.1), (0.5, 0.5)):
        assert ref.propensities("uniform", 50.0, 0.1, m0, m1) == (0.5, 0.5)
    assert ref.score_bound("adaptive", 0.3) == 1.0 / 0.15
    assert ref.propensity_lower_bound("uniform", 0.3) == 0.5
    assert ref.score_bound("uniform", 0.3) == 2.0
    with pytest.raises(ValueError):
        ref.propensity_lower_bound("greedy", 0.1)


def test_cs_closed_form_threshold_and_scaling():
    b, t_scale, alpha = 6.0, 250.0, 0.05
    previous = 0.0
    for t in (1, 2, 5, 20, 100, 500, 2000):
        u = t / t_scale
        expected = b * math.sqrt(2.0 * t_scale * (1.0 + u) * math.log((1.0 / alpha) * math.sqrt(1.0 + u)))
        critical = ref.cs_critical_value(t, b, t_scale, alpha)
        assert abs(critical - expected) <= 1e-9 * max(expected, 1.0)
        assert critical > 0.0 and critical > previous
        previous = critical
        assert abs(ref.cs_half_width(t, b, t_scale, alpha) - critical / t) < 1e-15
    assert ref.cs_half_width(2000, b, t_scale, alpha) < ref.cs_half_width(100, b, t_scale, alpha)
    assert ref.cs_critical_value(100, b, t_scale, 0.01) > ref.cs_critical_value(100, b, t_scale, 0.05)
    assert abs(ref.cs_critical_value(100, 2 * b, t_scale, alpha) - 2 * ref.cs_critical_value(100, b, t_scale, alpha)) < 1e-12

    # Inversion equivalence: |S| <= c_t  <=>  M_t(m) <= 1/alpha (on the boundary grid).
    for t in (2, 10, 100, 1000, 2000):
        critical = ref.cs_critical_value(t, b, t_scale, alpha)
        for mult in (-1.001, -0.999, -0.5, 0.0, 0.5, 0.999, 1.001):
            s = mult * critical
            inside = ref.cs_contains_sum(s, t, 0.0, b, t_scale, alpha)
            evalue = ref.gaussian_mixture_evalue(t, abs(s), b, t_scale)
            assert inside == (evalue <= 1.0 / alpha + 1e-12)
            assert inside == (abs(mult) < 1.0)
        lo, hi = ref.cs_interval(3.5, t, b, t_scale, alpha)
        assert abs((hi - lo) - 2.0 * critical / t) < 1e-12
        mid = 0.5 * (lo + hi)
        assert ref.cs_contains_sum(3.5, t, mid, b, t_scale, alpha)
        assert ref.cs_contains_sum(3.5, t, lo + 1e-9, b, t_scale, alpha)
        assert not ref.cs_contains_sum(3.5, t, lo - 1e-6, b, t_scale, alpha)
        assert not ref.cs_contains_sum(3.5, t, hi + 1e-6, b, t_scale, alpha)
    assert ref.gaussian_mixture_evalue(10, 0.0, b, t_scale) == pytest.approx(
        (1.0 + 10.0 / t_scale) ** -0.5, rel=1e-14
    )


def test_simulate_replication_hand_computed_paths():
    horizon = 10
    peeks = [2, 5, 10]
    kw = dict(
        p0=0.45, p1=0.55, policy="uniform", eta=16.0, eps_explore=0.3,
        alpha=0.05, t_scale=5.0, prior_strength=1.0, peek_times=peeks,
    )
    h10 = sum(1.0 / k for k in range(1, 11))

    # u_select = 0.99 (>= 0.5 -> arm 0), u_reward = 0.0 (< 0.45 -> Y = 1): arm 0 fully observed.
    uniforms0 = np.tile(np.array([[0.99, 0.0]]), (horizon, 1))
    out0 = ref.simulate_replication(uniforms0, **kw)
    assert out0["final_estimates"][0] == pytest.approx(-1.0, abs=1e-15)
    assert out0["final_estimates"][1] == pytest.approx(-2.0, abs=1e-14)
    assert out0["final_estimates"][2] == pytest.approx(-0.5 - 0.05 * h10, abs=1e-12)
    assert out0["final_se"][0] == 0.0
    assert out0["final_se"][1] == pytest.approx(0.0, abs=1e-14)
    assert out0["naive_mask"] == 0
    # D_t = -0.5 - 0.5 / t for t = 1..10; recompute the AIPW SE independently.
    d_values = [-0.5 - 0.5 / t for t in range(1, 11)]
    mean_d = sum(d_values) / 10.0
    var_d = sum((d - mean_d) ** 2 for d in d_values) / 9.0
    assert out0["final_se"][2] == pytest.approx(math.sqrt(var_d / 10.0), abs=1e-12)

    # u_select = 0.0 (< 0.5 -> arm 1), u_reward = 0.0 (< 0.55 -> Y = 1): arm 1 fully observed.
    uniforms1 = np.tile(np.array([[0.0, 0.0]]), (horizon, 1))
    out1 = ref.simulate_replication(uniforms1, **kw)
    assert out1["final_estimates"][0] == pytest.approx(1.0, abs=1e-15)
    assert out1["final_estimates"][1] == pytest.approx(2.0, abs=1e-14)
    assert out1["final_estimates"][2] == pytest.approx(0.5 + 0.05 * h10, abs=1e-12)
    assert out0["ever_miss_wald_all_t"] is True
    assert out0["ever_miss_cs_all_t"] is False


def test_peek_schedule_prefix_masks_and_mask_helpers():
    assert ref.peek_schedule(2000, 100) == [20 * k for k in range(1, 101)]
    assert ref.peek_schedule(800, 100) == [8 * k for k in range(1, 101)]
    odd = ref.peek_schedule(1234, 100)
    assert odd[0] == 12 and odd[-1] == 1234
    assert all(b > a for a, b in zip(odd, odd[1:]))
    with pytest.raises(ValueError):
        ref.peek_schedule(199, 100)
    with pytest.raises(ValueError):
        ref.peek_schedule(2000, 0)
    with pytest.raises(ValueError):
        ref.peek_schedule(2000, 129)

    keep5 = ref.prefix_keep_mask(100, 5)
    assert keep5 == sum(1 << bit for bit in (19, 39, 59, 79, 99))
    assert ref.prefix_keep_mask(100, 1) == 1 << 99
    assert ref.prefix_keep_mask(100, 100) == (1 << 100) - 1
    lo, hi = ref.split_mask(keep5)
    assert lo == (1 << 19) | (1 << 39) | (1 << 59)
    assert hi == (1 << (79 - 64)) | (1 << (99 - 64))
    for bad in ((100, 0), (100, 3), (100, 101), (0, 1), (129, 1)):
        with pytest.raises(ValueError):
            ref.prefix_keep_mask(*bad)

    rng = np.random.default_rng(5)
    n_rep, n_peeks = 40, 100
    full_masks = [int.from_bytes(rng.bytes(13), "little") & ((1 << n_peeks) - 1) for _ in range(n_rep)]
    split = [ref.split_mask(mask) for mask in full_masks]
    lo_arr = np.array([p[0] for p in split], dtype=np.uint64)
    hi_arr = np.array([p[1] for p in split], dtype=np.uint64)
    for k in (1, 5, 10, 20, 50, 100):
        hold_np = analyze.hold_all_prefix(lo_arr, hi_arr, n_peeks, k)
        hold_py = np.array([analyze.mask_prefix_holds(mask, n_peeks, k) for mask in full_masks])
        assert np.array_equal(hold_np, hold_py)
        n_hold, cov = analyze.recompute_coverage_from_masks(full_masks, n_peeks, k)
        assert n_hold == int(np.count_nonzero(hold_py))
        assert cov == pytest.approx(float(np.mean(hold_np)), abs=1e-15)
    hexes = analyze.mask_to_hex(lo_arr, hi_arr, n_peeks)
    assert len(hexes[0]) == 25
    assert [analyze.parse_mask_hex(text) for text in hexes] == full_masks


def test_reference_validation_errors():
    good = dict(
        p0=0.45, p1=0.55, policy="adaptive", eta=16.0, eps_explore=0.3,
        alpha=0.05, t_scale=50.0, prior_strength=1.0, peek_times=[2, 10],
    )
    uniforms = np.full((10, 2), 0.25, dtype=np.float64)
    assert ref.simulate_replication(uniforms, **good)["final_estimates"][0] is not None

    # Horizon below 10 (via shape) and malformed array shapes.
    with pytest.raises(ValueError):
        ref.simulate_replication(np.full((9, 2), 0.25), **good)
    with pytest.raises(ValueError):
        ref.simulate_replication(np.full((10, 3), 0.25), **good)
    with pytest.raises(ValueError):
        ref.simulate_reference(np.full((10, 2), 0.25), **good)
    with pytest.raises(ValueError):
        ref.simulate_reference(np.empty((0, 10, 2)), **good)
    for key, bad in (
        ("eps_explore", 0.0), ("eps_explore", 1.0), ("eps_explore", -0.1),
        ("alpha", 0.0), ("alpha", 1.0), ("alpha", -0.5),
        ("p0", -0.01), ("p1", 1.01), ("p0", float("nan")),
        ("eta", -1.0), ("eta", float("inf")),
        ("t_scale", 0.0), ("t_scale", float("nan")),
        ("prior_strength", 0.0), ("prior_strength", -1.0),
        ("policy", "greedy"),
    ):
        with pytest.raises(ValueError):
            ref.simulate_replication(uniforms, **{**good, key: bad})
    for bad_peeks in ([], [1, 5], [5, 5], [5, 11], list(range(2, 140))):
        with pytest.raises(ValueError):
            ref.simulate_replication(uniforms, **{**good, "peek_times": bad_peeks})
    with pytest.raises(ValueError):
        ref.validate_params(4, 0.5, 0.5, "uniform", 8.0, 0.1, 0.05, 10.0, 1.0)
    with pytest.raises(ValueError):
        ref.validate_params(True, 0.5, 0.5, "uniform", 8.0, 0.1, 0.05, 10.0, 1.0)
