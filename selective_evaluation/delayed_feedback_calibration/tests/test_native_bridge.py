"""Optional integration tests for the Rust bridge (skipped without the extension)."""
import hashlib

import numpy as np
import pytest


def test_native_bridge_parity_and_thread_invariance():
    pytest.importorskip("assay_delayed_rust")
    from delayed_feedback_calibration import native_bridge as nb
    from delayed_feedback_calibration.config import DEFAULT_CONFIG

    config = dict(DEFAULT_CONFIG)
    config.update({"population": 200, "n_bins": 4})
    rows = nb.draw_delay_rows(config, 0.5, 1, replications=4)
    py_est, py_se = nb.reference_batch(rows, config)
    est_1, se_1 = nb.run_native_batch(rows, config, threads=1)
    est_4, se_4 = nb.run_native_batch(rows, config, threads=4)
    assert float(np.max(np.abs(py_est - est_1))) < 1e-12
    assert float(np.max(np.abs(py_se - se_1))) < 1e-12
    assert np.array_equal(est_1, est_4)
    assert np.array_equal(se_1, se_4)


def test_native_philox_e2e_bridge_receipt_and_invariance():
    pytest.importorskip("assay_delayed_rust")
    from delayed_feedback_calibration import native_bridge as nb
    from delayed_feedback_calibration.config import DEFAULT_CONFIG
    from delayed_feedback_calibration.estimators import METHODS, true_theta

    config = dict(DEFAULT_CONFIG)
    config.update({"population": 150, "n_bins": 3})
    delays = [0.0, 0.5]
    theta = true_theta(config)
    single = nb.run_native_monte_carlo_e2e(
        config, delay_values=delays, replications=8, seed=5, threads=1
    )
    multi = nb.run_native_monte_carlo_e2e(
        config, delay_values=delays, replications=8, seed=5, threads=4
    )
    assert single["estimates"].shape == (2, 8, len(METHODS))
    assert single["theta_true"] == theta
    assert single["receipt_sha256"] == multi["receipt_sha256"]
    assert len(single["receipt_sha256"]) == 64
    assert single["receipt_json"] == multi["receipt_json"]
    assert single["summaries"] == multi["summaries"]
    assert np.array_equal(single["estimates"], multi["estimates"])
    assert np.array_equal(single["ses"], multi["ses"])
    payload = {
        "schema": nb.SUMMARY_SCHEMA,
        "theta_true": theta,
        "delays": single["summaries"],
    }
    canonical = nb.canonical_json(payload)
    assert canonical == single["receipt_json"]
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == single["receipt_sha256"]

    with pytest.raises(ValueError):
        nb.run_native_e2e(config, [1.0], replications=2, seed=0, threads=1)
    with pytest.raises(ValueError):
        nb.run_native_e2e(dict(config, population=5), [0.0], replications=2, seed=0, threads=1)
