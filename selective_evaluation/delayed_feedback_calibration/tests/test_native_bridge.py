"""Optional integration test for the Rust estimator bridge (skipped without the extension)."""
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
