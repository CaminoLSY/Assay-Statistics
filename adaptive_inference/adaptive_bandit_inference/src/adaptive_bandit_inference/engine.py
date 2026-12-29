"""Rust-backed batch engine wrapper around the compiled ``_core`` extension."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from . import reference as ref

try:  # The extension is built and placed inside this package by maturin.
    from . import _core
except ImportError as exc:  # pragma: no cover - exercised only without the wheel
    raise ImportError(
        "adaptive_bandit_inference._core is not built; install the package with "
        "`pip install ./adaptive_inference/adaptive_bandit_inference` (requires Rust and maturin)"
    ) from exc

__version__ = _core.__version__
Z_975 = float(_core.Z_975)
MAX_PEEKS = int(_core.MAX_PEEKS)
MAX_THREADS = int(_core.MAX_THREADS)


def _validate_threads(threads: Any) -> int | None:
    if threads is None:
        return None
    if isinstance(threads, bool) or not isinstance(threads, (int, np.integer)):
        raise ValueError("threads must be an integer or None")
    value = int(threads)
    if value <= 0 or value > MAX_THREADS:
        raise ValueError(f"threads must be between 1 and {MAX_THREADS}")
    return value


def run_replications(
    uniforms: Any,
    *,
    p0: float,
    p1: float,
    policy: str = "adaptive",
    eta: float = 8.0,
    eps_explore: float = 0.1,
    alpha: float = 0.05,
    t_scale: float = 250.0,
    prior_strength: float = 1.0,
    peek_times: Sequence[int],
    threads: int | None = None,
) -> dict[str, Any]:
    """Run a batch of replications with the Rust engine.

    ``uniforms`` is an array of shape ``(n_replications, horizon, 2)`` holding
    ``(u_select, u_reward)`` pairs in ``[0, 1)``. Returns the same dictionary
    schema as :func:`adaptive_bandit_inference.reference.simulate_reference`.
    """
    if not isinstance(uniforms, np.ndarray):
        raise ValueError("uniforms must be a numpy.ndarray")
    if uniforms.dtype != np.float64:
        raise ValueError(f"uniforms must have dtype float64, got {uniforms.dtype}")
    if uniforms.ndim != 3 or uniforms.shape[2] != 2:
        raise ValueError(
            f"uniforms must have shape (n_replications, horizon, 2), got {uniforms.shape}"
        )
    n_rep, horizon = int(uniforms.shape[0]), int(uniforms.shape[1])
    if n_rep == 0:
        raise ValueError("at least one replication is required")
    params = ref.validate_params(
        horizon, p0, p1, policy, eta, eps_explore, alpha, t_scale, prior_strength
    )
    peeks = ref.validate_peeks(peek_times, horizon)
    threads_value = _validate_threads(threads)
    contiguous = np.ascontiguousarray(uniforms, dtype=np.float64)
    raw = _core.run_replications(
        contiguous,
        params["p0"],
        params["p1"],
        params["policy"],
        params["eta"],
        params["eps_explore"],
        params["alpha"],
        params["t_scale"],
        params["prior_strength"],
        peeks,
        threads_value,
    )
    out = dict(raw)
    out["delta"] = params["p1"] - params["p0"]
    out["pi_min"] = ref.propensity_lower_bound(params["policy"], params["eps_explore"])
    out["bound_b"] = ref.score_bound(params["policy"], params["eps_explore"])
    out["n_peeks"] = len(peeks)
    out["peek_times"] = peeks
    return out


def engine_info() -> dict[str, Any]:
    """Return static engine metadata (version, thread limits, clock bound)."""
    return dict(_core.engine_info())
