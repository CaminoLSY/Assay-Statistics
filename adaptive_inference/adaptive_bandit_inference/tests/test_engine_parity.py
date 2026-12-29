"""Rust-engine tests: pointwise parity, thread invariance, validation, consistency."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest
from adaptive_bandit_inference import analyze, engine
from adaptive_bandit_inference import reference as ref

PARITY_TOL = 1e-12
OUTPUT_KEYS = (
    "final_estimates", "final_se", "naive_mask_lo", "naive_mask_hi",
    "aipw_mask_lo", "aipw_mask_hi", "cs_mask_lo", "cs_mask_hi",
    "ever_miss_wald_all_t", "ever_miss_cs_all_t",
)
MASK_KEYS = (
    "naive_mask_lo", "naive_mask_hi", "aipw_mask_lo", "aipw_mask_hi", "cs_mask_lo", "cs_mask_hi",
)


def _params(policy: str, p0: float, p1: float, t_scale: float = 15.0) -> dict:
    return dict(
        p0=p0, p1=p1, policy=policy, eta=16.0, eps_explore=0.3,
        alpha=0.05, t_scale=t_scale, prior_strength=1.0,
    )


def _digest(out: dict) -> str:
    hasher = hashlib.sha256()
    for key in OUTPUT_KEYS:
        array = np.ascontiguousarray(out[key])
        hasher.update(key.encode("utf-8"))
        hasher.update(str(array.dtype).encode("utf-8"))
        hasher.update(str(array.shape).encode("utf-8"))
        hasher.update(array.tobytes())
    return hasher.hexdigest()


@pytest.mark.parametrize(
    "policy,p0,p1",
    [("adaptive", 0.45, 0.55), ("uniform", 0.45, 0.55), ("adaptive", 0.50, 0.50), ("uniform", 0.50, 0.50)],
)
def test_pointwise_parity_reference_vs_rust(policy, p0, p1):
    horizon, n_rep, n_peeks = 120, 24, 30
    peeks = ref.peek_schedule(horizon, n_peeks)
    uniforms = ref.draw_uniform_chunk(4242, 0, n_rep, horizon)
    params = _params(policy, p0, p1)
    rust = engine.run_replications(uniforms, peek_times=peeks, threads=4, **params)
    python = ref.simulate_reference(uniforms, peek_times=peeks, **params)

    assert rust["final_estimates"].shape == (n_rep, 3)
    assert rust["final_se"].shape == (n_rep, 3)
    max_est_diff = float(np.max(np.abs(rust["final_estimates"] - python["final_estimates"])))
    max_se_diff = float(np.max(np.abs(rust["final_se"] - python["final_se"])))
    assert max_est_diff < PARITY_TOL, f"estimate max abs diff {max_est_diff:.3e}"
    assert max_se_diff < PARITY_TOL, f"standard error max abs diff {max_se_diff:.3e}"
    for key in MASK_KEYS:
        assert rust[key].dtype == np.uint64
        assert np.array_equal(rust[key], python[key]), f"mask mismatch in {key}"
    for key in ("ever_miss_wald_all_t", "ever_miss_cs_all_t"):
        assert rust[key].dtype == bool
        assert np.array_equal(rust[key], python[key]), f"flag mismatch in {key}"
    assert rust["delta"] == pytest.approx(python["delta"], abs=1e-15)
    assert rust["bound_b"] == pytest.approx(python["bound_b"], abs=1e-15)
    assert rust["n_peeks"] == n_peeks
    assert rust["peek_times"] == peeks


def test_chunked_processing_reproduces_single_batch_exactly():
    horizon, n_rep = 80, 30
    peeks = ref.peek_schedule(horizon, 20)
    params = _params("adaptive", 0.45, 0.55, t_scale=10.0)
    seeds = ref.draw_uniform_chunk(900, 0, n_rep, horizon)
    full = engine.run_replications(seeds, peek_times=peeks, threads=2, **params)
    first = engine.run_replications(seeds[:7], peek_times=peeks, threads=2, **params)
    second = engine.run_replications(seeds[7:], peek_times=peeks, threads=2, **params)
    for key in OUTPUT_KEYS:
        joined = np.concatenate([first[key], second[key]], axis=0)
        assert np.array_equal(joined, full[key]), f"chunked mismatch in {key}"
    # Re-drawing the same per-replication seeds reproduces the uniforms bit for bit.
    again = ref.draw_uniform_chunk(900, 0, n_rep, horizon)
    assert np.array_equal(seeds, again)


def test_thread_count_invariance_bit_exact_and_digest():
    horizon, n_rep = 100, 48
    peeks = ref.peek_schedule(horizon, 20)
    uniforms = ref.draw_uniform_chunk(2026, 0, n_rep, horizon)
    params = _params("adaptive", 0.45, 0.55, t_scale=12.5)
    reference_out = None
    reference_digest = None
    digests = {}
    for threads in (1, 2, 4, 8):
        out = engine.run_replications(uniforms, peek_times=peeks, threads=threads, **params)
        digest = _digest(out)
        digests[threads] = digest
        if reference_out is None:
            reference_out, reference_digest = out, digest
            continue
        assert digest == reference_digest, f"digest differs at threads={threads}"
        for key in OUTPUT_KEYS:
            assert np.array_equal(out[key], reference_out[key]), f"{key} differs at threads={threads}"
            if key in ("final_estimates", "final_se"):
                assert out[key].tobytes() == reference_out[key].tobytes()
    assert len(set(digests.values())) == 1
    # A different thread count list order produces the same digest as well.
    reordered = engine.run_replications(uniforms, peek_times=peeks, threads=None, **params)
    assert _digest(reordered) == reference_digest


def test_final_peek_bits_match_direct_final_wald_checks():
    horizon, n_rep, n_peeks = 80, 60, 20
    peeks = ref.peek_schedule(horizon, n_peeks)
    uniforms = ref.draw_uniform_chunk(314, 0, n_rep, horizon)
    params = _params("adaptive", 0.45, 0.55, t_scale=10.0)
    out = engine.run_replications(uniforms, peek_times=peeks, threads=2, **params)
    delta = params["p1"] - params["p0"]
    direct_naive = np.abs(out["final_estimates"][:, 0] - delta) <= ref.Z_975 * out["final_se"][:, 0]
    direct_aipw = np.abs(out["final_estimates"][:, 2] - delta) <= ref.Z_975 * out["final_se"][:, 2]
    # The last peek is T; prefix coverage at K=1 is the direct final-T check.
    assert np.array_equal(
        analyze.hold_all_prefix(out["naive_mask_lo"], out["naive_mask_hi"], n_peeks, 1),
        direct_naive,
    )
    assert np.array_equal(
        analyze.hold_all_prefix(out["aipw_mask_lo"], out["aipw_mask_hi"], n_peeks, 1),
        direct_aipw,
    )
    # All estimates/standard errors are finite; bitmasks use only the first n_peeks bits.
    assert np.all(np.isfinite(out["final_estimates"]))
    assert np.all(np.isfinite(out["final_se"])) and np.all(out["final_se"] >= 0.0)
    hi_mask = 0 if n_peeks <= 64 else (1 << (n_peeks - 64)) - 1
    for key in ("naive_mask_hi", "aipw_mask_hi", "cs_mask_hi"):
        assert np.all((out[key] & ~np.uint64(hi_mask)) == 0)


def test_engine_validation_errors_raise_value_error():
    horizon = 30
    peeks = [10, 20, 30]
    uniforms = ref.draw_uniform_chunk(11, 0, 4, horizon)
    params = _params("adaptive", 0.45, 0.55, t_scale=5.0)
    ok = engine.run_replications(uniforms, peek_times=peeks, threads=1, **params)
    assert ok["final_estimates"].shape == (4, 3)

    # Shapes, dtypes, and array type.
    with pytest.raises(ValueError):
        engine.run_replications(uniforms[0], peek_times=peeks, **params)
    with pytest.raises(ValueError):
        engine.run_replications(uniforms[:, :, :1].copy(), peek_times=peeks, **params)
    with pytest.raises(ValueError):
        engine.run_replications(uniforms.astype(np.float32), peek_times=peeks, **params)
    with pytest.raises(ValueError):
        engine.run_replications(uniforms.tolist(), peek_times=peeks, **params)
    with pytest.raises(ValueError):
        engine.run_replications(uniforms[:0].copy(), peek_times=peeks, **params)
    # Horizon below 10 (shape) and mismatched peeks.
    with pytest.raises(ValueError):
        engine.run_replications(np.zeros((2, 9, 2), dtype=np.float64), peek_times=[2, 9], **params)
    for bad_peeks in ([], [1, 10], [10, 10], [10, 31], list(range(2, 140))):
        with pytest.raises(ValueError):
            engine.run_replications(uniforms, peek_times=bad_peeks, **params)
    # Scalar parameter validation.
    for key, bad in (
        ("eps_explore", 0.0), ("eps_explore", 1.0), ("eps_explore", -0.2),
        ("alpha", 0.0), ("alpha", 1.0), ("alpha", 1.2),
        ("p0", -0.1), ("p1", 1.1), ("p0", float("nan")),
        ("eta", -1.0), ("t_scale", 0.0), ("prior_strength", -1.0),
        ("policy", "softmax"),
    ):
        with pytest.raises(ValueError):
            engine.run_replications(uniforms, peek_times=peeks, **{**params, key: bad})
    for bad_threads in (0, -1, engine.MAX_THREADS + 1, 1.5, True):
        with pytest.raises(ValueError):
            engine.run_replications(uniforms, peek_times=peeks, threads=bad_threads, **params)


def test_engine_info_metadata():
    info = engine.engine_info()
    assert info["version"] == engine.__version__
    assert info["max_threads"] == engine.MAX_THREADS == 256
    assert info["max_peeks"] == engine.MAX_PEEKS == 128
    assert info["z_975"] == ref.Z_975
    assert info["estimators"] == ["naive", "ipw", "aipw"]
    assert info["available_parallelism"] >= 1
    assert ref.MAX_PEEKS == 128 and ref.Z_975 == 1.959963984540054
