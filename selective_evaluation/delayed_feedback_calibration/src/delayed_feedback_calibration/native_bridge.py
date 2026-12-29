"""Bridge between the Python reference simulation and the optional Rust kernel.

Random draws are generated once in NumPy with the study's seed formula
(``seed + 10000 * delay_index + rep``) and passed unchanged to both engines.
The optional ``assay_delayed_rust`` extension evaluates the four estimators in
parallel with Rayon; each replication is computed independently and collected
by index, so outputs are bit-exact identical for any thread count.
"""
from __future__ import annotations

import json
import math
from typing import Any, Sequence

import numpy as np

from .estimators import (
    METHODS,
    draw_replication_inputs,
    estimate_from_inputs,
    true_theta,
)

SUMMARY_SCHEMA = "assay-native-mc-summary/v1"
MAX_NATIVE_THREADS = 256
MIN_NATIVE_POPULATION = 10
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


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _e2e_scalar_params(config: dict[str, Any]) -> dict[str, Any]:
    """Validate study config scalars for the native Philox e2e entry point."""
    if not isinstance(config, dict):
        raise ValueError("config must be a mapping")
    population = config.get("population")
    if isinstance(population, bool) or not isinstance(population, (int, np.integer)):
        raise ValueError("population must be an integer")
    if int(population) < MIN_NATIVE_POPULATION:
        raise ValueError(f"population must be at least {MIN_NATIVE_POPULATION}")
    n_bins = config.get("n_bins")
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or int(n_bins) < 1:
        raise ValueError("n_bins must be an integer >= 1")
    horizon = _finite_number(config.get("horizon"), "horizon")
    if horizon <= 0.0:
        raise ValueError("horizon must be positive")
    risk_slope = _finite_number(config.get("risk_slope"), "risk_slope")
    channels = config.get("channels")
    if not isinstance(channels, (list, tuple)) or len(channels) != 2:
        raise ValueError("channels must contain exactly two entries")
    parsed: list[dict[str, float]] = []
    for index, channel in enumerate(channels):
        if not isinstance(channel, dict):
            raise ValueError(f"channels[{index}] must be a mapping")
        parsed.append({
            "share": _finite_number(channel.get("share"), f"channels[{index}].share"),
            "base_rate": _finite_number(channel.get("base_rate"), f"channels[{index}].base_rate"),
            "select_intercept": _finite_number(
                channel.get("select_intercept"), f"channels[{index}].select_intercept"
            ),
            "select_slope": _finite_number(channel.get("select_slope"), f"channels[{index}].select_slope"),
        })
    if (
        parsed[0]["share"] < 0.0
        or parsed[1]["share"] < 0.0
        or parsed[0]["share"] + parsed[1]["share"] <= 0.0
    ):
        raise ValueError("channel shares must be non-negative with positive sum")
    for index, channel in enumerate(parsed):
        if channel["base_rate"] <= 0.0:
            raise ValueError(f"channels[{index}].base_rate must be positive")
    return {
        "population": int(population),
        "horizon": horizon,
        "n_bins": int(n_bins),
        "share0": parsed[0]["share"],
        "share1": parsed[1]["share"],
        "base_rate0": parsed[0]["base_rate"],
        "base_rate1": parsed[1]["base_rate"],
        "select_intercept0": parsed[0]["select_intercept"],
        "select_intercept1": parsed[1]["select_intercept"],
        "select_slope0": parsed[0]["select_slope"],
        "select_slope1": parsed[1]["select_slope"],
        "risk_slope": risk_slope,
    }


def _validate_delays(delays: Sequence[float]) -> list[float]:
    if isinstance(delays, (str, bytes)):
        raise ValueError("delays must be a sequence of numbers")
    values = list(delays)
    if not values:
        raise ValueError("at least one delay level is required")
    parsed: list[float] = []
    for value in values:
        delay = _finite_number(value, "delay")
        if not 0.0 <= delay < 1.0:
            raise ValueError("delay must be in [0, 1)")
        parsed.append(delay)
    return parsed


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    value = int(seed)
    if not 0 <= value < 2**64:
        raise ValueError("seed must be in [0, 2**64)")
    return value


def _validate_replications(replications: Any) -> int:
    if isinstance(replications, bool) or not isinstance(replications, (int, np.integer)):
        raise ValueError("replications must be an integer")
    value = int(replications)
    if value < 1:
        raise ValueError("replications must be at least 1")
    return value


def _validate_threads(threads: int | None) -> int | None:
    if threads is None:
        return None
    if isinstance(threads, bool) or not isinstance(threads, (int, np.integer)):
        raise ValueError("threads must be a positive integer or None")
    value = int(threads)
    if not 1 <= value <= MAX_NATIVE_THREADS:
        raise ValueError(f"threads must be between 1 and {MAX_NATIVE_THREADS}")
    return value


def run_native_e2e(
    config: dict[str, Any],
    delays: Sequence[float],
    *,
    replications: int | None = None,
    seed: int | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """Run the fused native Philox draw + estimator kernel over delay levels.

    Returns a dict with ``methods`` (``METHODS`` order), ``delays``, and
    float64 arrays ``estimates`` and ``standard_errors`` of shape
    ``(len(delays), replications, 4)``.
    """
    native = load_native()
    scalar = _e2e_scalar_params(config)
    delay_list = _validate_delays(delays)
    n_rep = _validate_replications(
        config.get("replications") if replications is None else replications
    )
    base_seed = _validate_seed(config.get("seed") if seed is None else seed)
    worker_count = _validate_threads(threads)
    result = native.run_native_e2e(
        seed=base_seed,
        population=scalar["population"],
        n_replications=n_rep,
        delays=delay_list,
        horizon=scalar["horizon"],
        n_bins=scalar["n_bins"],
        share0=scalar["share0"],
        share1=scalar["share1"],
        base_rate0=scalar["base_rate0"],
        base_rate1=scalar["base_rate1"],
        select_intercept0=scalar["select_intercept0"],
        select_intercept1=scalar["select_intercept1"],
        select_slope0=scalar["select_slope0"],
        select_slope1=scalar["select_slope1"],
        risk_slope=scalar["risk_slope"],
        threads=worker_count,
    )
    if not isinstance(result, dict):
        raise RuntimeError("native e2e binding did not return a dict")
    expected_shape = (len(delay_list), n_rep, len(METHODS))
    estimates = np.asarray(result.get("estimates"), dtype=np.float64)
    standard_errors = np.asarray(result.get("standard_errors"), dtype=np.float64)
    if estimates.shape != expected_shape or standard_errors.shape != expected_shape:
        raise RuntimeError(
            f"native e2e returned shapes {estimates.shape} and {standard_errors.shape}, "
            f"expected {expected_shape}"
        )
    if list(result.get("methods", [])) != list(METHODS):
        raise RuntimeError(f"native e2e returned unexpected methods {result.get('methods')!r}")
    return {
        "methods": list(METHODS),
        "delays": delay_list,
        "estimates": estimates,
        "standard_errors": standard_errors,
    }


def summarize_native_e2e(
    estimates: np.ndarray,
    standard_errors: np.ndarray,
    delays: Sequence[float],
    theta_true: float,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate native e2e arrays into per-delay summaries and a SHA-256 receipt."""
    native = load_native()
    scalar = _e2e_scalar_params(config)
    delay_list = _validate_delays(delays)
    theta = _finite_number(theta_true, "theta_true")
    est = np.ascontiguousarray(estimates, dtype=np.float64)
    ses = np.ascontiguousarray(standard_errors, dtype=np.float64)
    if est.ndim != 3 or ses.shape != est.shape:
        raise ValueError(
            f"estimates and standard_errors must have shape ({len(delay_list)}, R, {len(METHODS)})"
        )
    if est.shape[0] != len(delay_list) or est.shape[2] != len(METHODS):
        raise ValueError(
            f"estimates and standard_errors must have shape ({len(delay_list)}, R, {len(METHODS)})"
        )
    if est.shape[1] < 1:
        raise ValueError("at least one replication is required")
    return native.summarize_native_e2e(
        est, ses, delay_list, theta, scalar["horizon"], scalar["n_bins"]
    )


def run_native_monte_carlo_e2e(
    config: dict[str, Any],
    *,
    delay_values: Sequence[float] | None = None,
    replications: int | None = None,
    seed: int | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """Run the study design entirely in native Rust (Philox draws + estimators).

    Returns per-delay arrays plus deterministic summary dictionaries and a
    SHA-256 receipt, matching the layout of ``run_native_monte_carlo`` but with
    native Philox draws instead of NumPy draws.
    """
    delays = list(config["delay_values"] if delay_values is None else delay_values)
    n_rep = _validate_replications(
        config.get("replications") if replications is None else replications
    )
    base_seed = _validate_seed(config.get("seed") if seed is None else seed)
    theta = float(true_theta(config))
    result = run_native_e2e(
        config, delays, replications=n_rep, seed=base_seed, threads=threads
    )
    summary = summarize_native_e2e(
        result["estimates"], result["standard_errors"], delays, theta, config
    )
    return {
        "theta_true": theta,
        "delays": [float(d) for d in delays],
        "estimates": result["estimates"],
        "ses": result["standard_errors"],
        "summaries": summary["delays"],
        "receipt_json": summary["receipt_json"],
        "receipt_sha256": summary["receipt_sha256"],
    }
