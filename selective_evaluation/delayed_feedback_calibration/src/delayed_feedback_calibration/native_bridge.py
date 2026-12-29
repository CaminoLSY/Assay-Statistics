"""Bridge between the Python reference simulation and the optional Rust kernel.

Random draws are generated once in NumPy with the study's seed formula
(``seed + 10000 * delay_index + rep``) and passed unchanged to both engines.
The optional ``assay_delayed_rust`` extension evaluates the four estimators in
parallel with Rayon; each replication is computed independently and collected
by index, so outputs are bit-exact identical for any thread count.
"""
from __future__ import annotations

import json
from typing import Any, Sequence

import numpy as np

from .estimators import (
    METHODS,
    draw_replication_inputs,
    estimate_from_inputs,
    true_theta,
)

SUMMARY_SCHEMA = "assay-native-mc-summary/v1"
_NATIVE_ERROR = (
    "assay_delayed_rust is not installed; build it with "
    "`python -m pip install ./native/delayed_feedback_rust`"
)
ARRAY_KEYS = ("channel", "z", "selected", "observed_time", "observed_event")


def load_native() -> Any:
    """Return the optional ``assay_delayed_rust`` extension module."""
    try:
        import assay_delayed_rust
    except ImportError as exc:  # pragma: no cover - depends on local build
        raise ImportError(_NATIVE_ERROR) from exc
    return assay_delayed_rust


def native_available() -> bool:
    """Whether the compiled extension module can be imported."""
    try:
        load_native()
    except ImportError:
        return False
    return True


def draw_delay_rows(
    config: dict[str, Any],
    delay: float,
    delay_index: int,
    replications: int | None = None,
    seed: int | None = None,
) -> list[dict[str, np.ndarray]]:
    """Draw per-replication inputs for one delay level using the study seed rule."""
    n_rep = int(replications if replications is not None else config["replications"])
    base_seed = int(seed if seed is not None else config["seed"])
    return [
        draw_replication_inputs(config, float(delay), base_seed + 10_000 * int(delay_index) + rep)
        for rep in range(n_rep)
    ]


def pack_replication_rows(rows: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Stack per-replication input dicts into contiguous 2D ``(R, n)`` arrays."""
    if not rows:
        raise ValueError("rows must contain at least one replication")
    n = len(rows[0]["z"])
    for rep, row in enumerate(rows):
        for key in ARRAY_KEYS:
            if key not in row:
                raise ValueError(f"replication {rep} is missing array {key!r}")
            if len(row[key]) != n:
                raise ValueError(
                    f"replication {rep} array {key!r} has length {len(row[key])}, expected {n}"
                )
    return {
        "z": np.ascontiguousarray(np.stack([np.asarray(r["z"], dtype=np.float64) for r in rows])),
        "channel": np.ascontiguousarray(np.stack([np.asarray(r["channel"], dtype=np.int64) for r in rows])),
        "selected": np.ascontiguousarray(np.stack([np.asarray(r["selected"], dtype=bool) for r in rows])),
        "observed_time": np.ascontiguousarray(
            np.stack([np.asarray(r["observed_time"], dtype=np.float64) for r in rows])
        ),
        "observed_event": np.ascontiguousarray(
            np.stack([np.asarray(r["observed_event"], dtype=np.float64) > 0.5 for r in rows])
        ),
    }


def run_native_batch(
    rows: Sequence[dict[str, np.ndarray]],
    config: dict[str, Any],
    threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate pre-drawn replications with the Rust kernel.

    Returns ``(estimates, standard_errors)``, each of shape ``(R, 4)`` in
    ``METHODS`` order (``naive``, ``ipw``, ``dr``, ``calibrated``).
    """
    native = load_native()
    arrays = pack_replication_rows(rows)
    if threads is not None and (isinstance(threads, bool) or int(threads) != threads):
        raise ValueError("threads must be a positive integer or None")
    kwargs: dict[str, Any] = {} if threads is None else {"threads": int(threads)}
    return native.run_replications(
        arrays["z"],
        arrays["channel"],
        arrays["selected"],
        arrays["observed_time"],
        arrays["observed_event"],
        float(config["horizon"]),
        int(config["n_bins"]),
        **kwargs,
    )


def reference_batch(
    rows: Sequence[dict[str, np.ndarray]],
    config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Run the Python reference estimators on the same pre-drawn replication rows."""
    estimates = np.empty((len(rows), len(METHODS)), dtype=np.float64)
    ses = np.empty((len(rows), len(METHODS)), dtype=np.float64)
    for rep, row in enumerate(rows):
        raw = estimate_from_inputs(
            row["channel"],
            row["z"],
            row["selected"],
            row["observed_time"],
            row["observed_event"],
            config,
        )
        for j, method in enumerate(METHODS):
            estimates[rep, j] = raw[f"{method}_est"]
            ses[rep, j] = raw[f"{method}_se"]
    return estimates, ses


def canonical_json(payload: dict[str, Any]) -> str:
    """Deterministic JSON serialization used for run receipts."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_text(text: str) -> str:
    """Lowercase hex SHA-256 computed by the native core."""
    return str(load_native().sha256_hex(text))


def summary_digest(summary: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON encoding of a run summary."""
    return sha256_text(canonical_json(summary))


def build_run_summary(
    estimates: np.ndarray,
    ses: np.ndarray,
    theta_true: float,
    delay: float,
    *,
    horizon: float | None = None,
    n_bins: int | None = None,
) -> dict[str, Any]:
    """Aggregate per-replication estimates into a deterministic summary dictionary."""
    est = np.asarray(estimates, dtype=np.float64)
    se = np.asarray(ses, dtype=np.float64)
    if est.ndim != 2 or est.shape[1] != len(METHODS) or se.shape != est.shape:
        raise ValueError(f"estimates and ses must both have shape (R, {len(METHODS)})")
    if est.shape[0] == 0:
        raise ValueError("at least one replication is required")
    theta = float(theta_true)
    methods: dict[str, Any] = {}
    for j, method in enumerate(METHODS):
        err = est[:, j] - theta
        effective_se = np.maximum(se[:, j], 1e-9)
        methods[method] = {
            "bias": float(err.mean()),
            "rmse": float(np.sqrt(np.mean(err**2))),
            "mean_estimate": float(est[:, j].mean()),
            "mean_se": float(se[:, j].mean()),
            "coverage": float((np.abs(err) <= 1.96 * effective_se).mean()),
        }
    summary: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "delay": float(delay),
        "replications": int(est.shape[0]),
        "theta_true": theta,
        "methods": methods,
    }
    if horizon is not None:
        summary["horizon"] = float(horizon)
    if n_bins is not None:
        summary["n_bins"] = int(n_bins)
    return summary


def run_native_monte_carlo(
    config: dict[str, Any],
    *,
    delay_values: Sequence[float] | None = None,
    replications: int | None = None,
    seed: int | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """Run the study design with NumPy draws and the Rust estimator kernel.

    Returns per-delay arrays plus deterministic summary dictionaries and a
    SHA-256 receipt over the canonical JSON of the combined summaries.
    """
    delays = [float(v) for v in (config["delay_values"] if delay_values is None else delay_values)]
    n_rep = int(config["replications"] if replications is None else replications)
    theta = float(true_theta(config))
    estimates: list[np.ndarray] = []
    ses: list[np.ndarray] = []
    summaries: list[dict[str, Any]] = []
    for k, delay in enumerate(delays):
        rows = draw_delay_rows(config, delay, k, replications=n_rep, seed=seed)
        est, se = run_native_batch(rows, config, threads=threads)
        estimates.append(est)
        ses.append(se)
        summaries.append(
            build_run_summary(
                est,
                se,
                theta,
                delay,
                horizon=float(config["horizon"]),
                n_bins=int(config["n_bins"]),
            )
        )
    receipt_payload = {"schema": SUMMARY_SCHEMA, "theta_true": theta, "delays": summaries}
    return {
        "theta_true": theta,
        "delays": delays,
        "estimates": np.stack(estimates),
        "ses": np.stack(ses),
        "summaries": summaries,
        "receipt_json": canonical_json(receipt_payload),
        "receipt_sha256": sha256_text(canonical_json(receipt_payload)),
    }
