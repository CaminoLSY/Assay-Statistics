"""Parity, invariance, property, and validation tests for the Rust estimator kernel."""
from __future__ import annotations

import hashlib

import assay_delayed_rust
import numpy as np
import pytest
from delayed_feedback_calibration import native_bridge as nb
from delayed_feedback_calibration.config import DEFAULT_CONFIG
from delayed_feedback_calibration.estimators import (
    METHODS,
    estimate_from_inputs,
    simulate_replication,
    true_theta,
)

PARITY_TOL = 1e-12
DELAYS = (0.0, 0.2, 0.5, 0.75)


def _small_config(**overrides):
    config = dict(DEFAULT_CONFIG)
    config.update({"population": 250, "n_bins": 4, "horizon": 1.0})
    config.update(overrides)
    return config


def _balanced_uncensored_row():
    """Handcrafted row where the propensity fit is exactly 0.5 and G(t) = 1 at event times."""
    z = np.array([-1.5, -1.0, -0.5, 0.5, 1.0, 1.5, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5])
    channel = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    selected = np.array(
        [True, False, False, True, True, False, True, False, False, True, True, False], dtype=bool
    )
    observed_time = np.array([0.3, 0.0, 0.0, 0.7, 1.0, 0.0, 0.4, 0.0, 0.0, 0.8, 1.0, 0.0])
    observed_event = np.array(
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    )
    return {
        "z": z,
        "channel": channel,
        "selected": selected,
        "observed_time": observed_time,
        "observed_event": observed_event,
    }


def _horizon_monotone_row():
    z = np.array([-1.1, -0.3, 0.4, 1.2, -0.7, 0.1, 0.8, 1.6, -1.4, 0.6, -0.2, 0.9])
    channel = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    selected = np.array([True, True, True, True, False, False, True, True, True, False, False, True])
    observed_time = np.array([0.2, 0.5, 0.8, 1.1, 0.0, 0.0, 0.3, 0.6, 0.9, 0.0, 0.0, 1.3])
    observed_event = np.array(
        [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    )
    return {
        "z": z,
        "channel": channel,
        "selected": selected,
        "observed_time": observed_time,
        "observed_event": observed_event,
    }


@pytest.mark.parametrize("delay_index,delay", list(enumerate(DELAYS)))
def test_pointwise_parity_against_python_reference(delay_index, delay):
    rows = nb.draw_delay_rows(DEFAULT_CONFIG, delay, delay_index, replications=16)
    py_est, py_se = nb.reference_batch(rows, DEFAULT_CONFIG)
    rs_est, rs_se = nb.run_native_batch(rows, DEFAULT_CONFIG, threads=4)
    assert rs_est.shape == (16, len(METHODS))
    assert rs_se.shape == (16, len(METHODS))
    max_est_err = float(np.max(np.abs(py_est - rs_est)))
    max_se_err = float(np.max(np.abs(py_se - rs_se)))
    assert max_est_err < PARITY_TOL, f"estimate max abs error {max_est_err:.3e}"
    assert max_se_err < PARITY_TOL, f"standard error max abs error {max_se_err:.3e}"


def test_bridge_inputs_reproduce_reference_simulation():
    config = _small_config(population=300)
    for rep in range(3):
        seed = 20_000 + rep
        reference = simulate_replication(config, 0.5, seed)
        row = nb.draw_replication_inputs(config, 0.5, seed)
        raw = estimate_from_inputs(
            row["channel"], row["z"], row["selected"], row["observed_time"], row["observed_event"], config
        )
        native_est, native_se = nb.run_native_batch([row], config, threads=1)
        for j, method in enumerate(METHODS):
            # The extracted arrays reproduce the reference path exactly.
            assert raw[f"{method}_est"] == reference[f"{method}_est"]
            assert raw[f"{method}_se"] == reference[f"{method}_se"]
            assert abs(native_est[0, j] - reference[f"{method}_est"]) < PARITY_TOL
            assert abs(native_se[0, j] - reference[f"{method}_se"]) < PARITY_TOL


def test_thread_invariance_and_sha256_receipt():
    config = _small_config(population=300, n_bins=5)
    delay = 0.5
    rows = nb.draw_delay_rows(config, delay, 2, replications=24, seed=7)
    theta = true_theta(config, n_ref=20_000)
    reference = None
    for threads in (1, 2, 4, 8, 16):
        estimates, ses = nb.run_native_batch(rows, config, threads=threads)
        summary = nb.build_run_summary(
            estimates, ses, theta, delay, horizon=config["horizon"], n_bins=config["n_bins"]
        )
        canonical = nb.canonical_json(summary)
        digest = nb.summary_digest(summary)
        assert digest == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        assert digest == assay_delayed_rust.sha256_hex(canonical)
        if reference is None:
            reference = (estimates, ses, summary, canonical, digest)
            continue
        ref_estimates, ref_ses, ref_summary, ref_canonical, ref_digest = reference
        assert estimates.tobytes() == ref_estimates.tobytes()
        assert ses.tobytes() == ref_ses.tobytes()
        assert np.array_equal(estimates, ref_estimates)
        assert np.array_equal(ses, ref_ses)
        assert summary == ref_summary
        assert canonical == ref_canonical
        assert digest == ref_digest


def test_run_native_monte_carlo_receipt_is_thread_invariant():
    config = _small_config(population=200, replications=6)
    single = nb.run_native_monte_carlo(config, delay_values=[0.0, 0.5], replications=6, seed=3, threads=1)
    multi = nb.run_native_monte_carlo(config, delay_values=[0.0, 0.5], replications=6, seed=3, threads=4)
    assert single["receipt_sha256"] == multi["receipt_sha256"]
    assert len(single["receipt_sha256"]) == 64
    assert single["receipt_json"] == multi["receipt_json"]
    assert single["summaries"] == multi["summaries"]
    assert np.array_equal(single["estimates"], multi["estimates"])
    assert np.array_equal(single["ses"], multi["ses"])


def test_estimator_outputs_respect_bounds_and_finiteness():
    config = _small_config(population=300)
    rows = []
    for k, delay in enumerate(DELAYS):
        rows.extend(nb.draw_delay_rows(config, delay, k, replications=6))
    estimates, ses = nb.run_native_batch(rows, config, threads=4)
    assert np.all(np.isfinite(estimates))
    assert np.all(estimates >= 0.0) and np.all(estimates <= 1.0)
    assert np.all(np.isfinite(ses))
    assert np.all(ses > 0.0)


def test_naive_matches_manual_formula_on_drawn_row():
    config = _small_config(population=300)
    row = nb.draw_replication_inputs(config, 0.5, 12_345)
    naive = float(row["observed_event"][row["selected"]].sum() / max(int(row["selected"].sum()), 1))
    naive_se = float(np.sqrt(max(naive * (1.0 - naive), 1e-6) / max(int(row["selected"].sum()), 1)))
    estimates, ses = nb.run_native_batch([row], config, threads=1)
    assert abs(estimates[0, 0] - naive) < 1e-15
    assert abs(ses[0, 0] - naive_se) < 1e-15


def test_uncensored_balanced_propensity_makes_ipw_equal_naive():
    config = {"horizon": 1.0, "n_bins": 2}
    row = _balanced_uncensored_row()
    estimates, _ = nb.run_native_batch([row], config, threads=1)
    naive = float(estimates[0, 0])
    ipw = float(estimates[0, 1])
    assert abs(naive - 4.0 / 6.0) < 1e-15
    assert abs(ipw - naive) < 1e-12


def test_calibrated_estimate_is_monotone_in_horizon():
    row = _horizon_monotone_row()
    previous = -1.0
    for horizon in (0.25, 0.5, 0.75, 1.0, 1.5):
        estimates, _ = nb.run_native_batch([row], {"horizon": horizon, "n_bins": 3}, threads=1)
        calibrated = float(estimates[0, 3])
        assert calibrated + 1e-15 >= previous
        previous = calibrated


def test_sha256_hex_matches_hashlib_and_known_vector():
    known = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert assay_delayed_rust.sha256_hex("abc") == known
    assert assay_delayed_rust.sha256_hex(b"abc") == known
    sample = "réceipt-✓-json"
    assert assay_delayed_rust.sha256_hex(sample) == hashlib.sha256(sample.encode("utf-8")).hexdigest()


def test_engine_info_metadata():
    info = assay_delayed_rust.engine_info()
    assert info["version"] == assay_delayed_rust.__version__
    assert info["methods"] == list(METHODS)
    assert 1 <= info["available_parallelism"]
    assert info["max_threads"] == 64


def test_invalid_inputs_raise_value_error():
    config = _small_config(population=64)
    rows = nb.draw_delay_rows(config, 0.5, 0, replications=2)
    arrays = nb.pack_replication_rows(rows)
    base = {
        "z": arrays["z"],
        "channel": arrays["channel"],
        "selected": arrays["selected"],
        "observed_time": arrays["observed_time"],
        "observed_event": arrays["observed_event"],
        "horizon": float(config["horizon"]),
        "n_bins": int(config["n_bins"]),
        "threads": 1,
    }

    def call(*, overrides=None, **scalar):
        arguments = {**base, **(overrides or {}), **scalar}
        return assay_delayed_rust.run_replications(**arguments)

    # Sanity check: the unmodified inputs are accepted.
    estimates, ses = call()
    assert estimates.shape == (2, len(METHODS)) and ses.shape == (2, len(METHODS))

    # Mismatched replication counts and unit counts.
    for key, value in (
        ("channel", arrays["channel"][:1].copy()),
        ("selected", arrays["selected"][:, :10].copy()),
        ("observed_time", arrays["observed_time"][:1].copy()),
        ("observed_event", arrays["observed_event"][:, :5].copy()),
    ):
        with pytest.raises(ValueError):
            call(overrides={key: value})

    # Empty replication or population dimensions.
    with pytest.raises(ValueError):
        call(overrides={key: value[:0].copy() for key, value in base.items() if key in arrays})
    with pytest.raises(ValueError):
        call(overrides={key: value[:, :0].copy() for key, value in base.items() if key in arrays})

    # Invalid scalar parameters.
    for bad_threads in (0, -1, 65, 1000):
        with pytest.raises(ValueError):
            call(threads=bad_threads)
    for bad_bins in (0, -3):
        with pytest.raises(ValueError):
            call(n_bins=bad_bins)
    for bad_horizon in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            call(horizon=bad_horizon)
    with pytest.raises(ValueError):
        assay_delayed_rust.sha256_hex(123)


def test_pack_replication_rows_rejects_bad_rows():
    config = _small_config(population=32)
    row = nb.draw_replication_inputs(config, 0.5, 1)
    with pytest.raises(ValueError):
        nb.pack_replication_rows([])
    with pytest.raises(ValueError):
        nb.pack_replication_rows([row, {**row, "z": row["z"][:-1]}])
    incomplete = {key: value for key, value in row.items() if key != "selected"}
    with pytest.raises(ValueError):
        nb.pack_replication_rows([incomplete])
