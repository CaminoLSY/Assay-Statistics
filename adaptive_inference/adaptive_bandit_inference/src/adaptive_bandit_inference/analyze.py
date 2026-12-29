"""Summary tables, bitmask reductions, and consistency checks computed from data."""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from . import reference as ref

SIMULTANEOUS_METHODS = ("naive_wald", "aipw_wald", "aipw_time_uniform_cs")
ESTIMATOR_NAMES = ("naive", "ipw", "aipw")
ALL_T_METHODS = ("aipw_wald", "aipw_time_uniform_cs")


def mc_se_of_fraction(p: float, n: int) -> float:
    """Monte Carlo standard error `sqrt(p (1 - p) / n)` of an empirical proportion."""
    if n <= 0:
        raise ValueError("n must be positive")
    return math.sqrt(max(p * (1.0 - p), 0.0) / float(n))


def prefix_keep_mask_pair(n_peeks: int, k: int) -> tuple[int, int]:
    """Split the full-prefix keep mask for the first `k` of `n_peeks` peeks."""
    return ref.split_mask(ref.prefix_keep_mask(n_peeks, k))


def hold_all_prefix(
    mask_lo: np.ndarray, mask_hi: np.ndarray, n_peeks: int, k: int
) -> np.ndarray:
    """Boolean array: replication holds at every one of the first `k` evenly spaced peeks."""
    keep_lo, keep_hi = prefix_keep_mask_pair(n_peeks, k)
    lo = np.asarray(mask_lo, dtype=np.uint64)
    hi = np.asarray(mask_hi, dtype=np.uint64)
    if lo.shape != hi.shape or lo.ndim != 1:
        raise ValueError("mask_lo and mask_hi must be 1D arrays of equal length")
    return ((lo & np.uint64(keep_lo)) == np.uint64(keep_lo)) & (
        (hi & np.uint64(keep_hi)) == np.uint64(keep_hi)
    )


def simultaneous_coverage_rows(
    *,
    regime: str,
    policy: str,
    n_replications: int,
    n_peeks: int,
    k_values: Sequence[int],
    masks: Mapping[str, tuple[np.ndarray, np.ndarray]],
    alpha: float,
) -> list[dict[str, Any]]:
    """Rows for `simultaneous_coverage.csv` computed from per-replication bitmasks."""
    rows: list[dict[str, Any]] = []
    nominal = 1.0 - alpha
    for k in k_values:
        for method in SIMULTANEOUS_METHODS:
            lo, hi = masks[method]
            hold = hold_all_prefix(lo, hi, n_peeks, k)
            n_hold = int(np.count_nonzero(hold))
            coverage = n_hold / float(n_replications)
            rows.append(
                {
                    "regime": regime,
                    "policy": policy,
                    "K": int(k),
                    "method": method,
                    "n_hold": n_hold,
                    "n_replications": int(n_replications),
                    "simultaneous_coverage": coverage,
                    "coverage_mc_se": mc_se_of_fraction(coverage, n_replications),
                    "nominal_target": nominal,
                }
            )
    return rows


def estimator_bias_and_coverage_rows(
    *,
    regime: str,
    policy: str,
    final_estimates: np.ndarray,
    final_se: np.ndarray,
    delta: float,
    alpha: float,
) -> list[dict[str, Any]]:
    """Rows for `estimator_bias_and_coverage.csv` at final time `T`."""
    estimates = np.asarray(final_estimates, dtype=np.float64)
    ses = np.asarray(final_se, dtype=np.float64)
    n_rep = int(estimates.shape[0])
    if estimates.shape != (n_rep, len(ESTIMATOR_NAMES)) or ses.shape != estimates.shape:
        raise ValueError("final_estimates and final_se must both have shape (R, 3)")
    nominal = 1.0 - alpha
    rows: list[dict[str, Any]] = []
    for index, name in enumerate(ESTIMATOR_NAMES):
        errors = estimates[:, index] - delta
        bias = float(np.mean(errors))
        bias_mc_se = float(np.std(errors, ddof=1) / math.sqrt(n_rep))
        rmse = float(np.sqrt(np.mean(errors * errors)))
        mean_se = float(np.mean(ses[:, index]))
        covered = np.abs(estimates[:, index] - delta) <= ref.Z_975 * ses[:, index]
        coverage = float(np.mean(covered))
        rows.append(
            {
                "regime": regime,
                "policy": policy,
                "estimator": name,
                "delta": float(delta),
                "n_replications": n_rep,
                "bias": bias,
                "bias_mc_se": bias_mc_se,
                "rmse": rmse,
                "mean_se": mean_se,
                "empirical_coverage_at_T": coverage,
                "coverage_mc_se": mc_se_of_fraction(coverage, n_rep),
                "nominal_target": nominal,
            }
        )
    return rows


def all_t_violation_rows(
    *,
    regime: str,
    policy: str,
    ever_miss_wald: np.ndarray,
    ever_miss_cs: np.ndarray,
    alpha: float,
) -> list[dict[str, Any]]:
    """Rows for `all_t_violation.csv`: probability true delta is excluded at any t."""
    arrays = {"aipw_wald": np.asarray(ever_miss_wald, dtype=bool), "aipw_time_uniform_cs": np.asarray(ever_miss_cs, dtype=bool)}
    n_rep = int(arrays["aipw_wald"].shape[0])
    if arrays["aipw_time_uniform_cs"].shape != (n_rep,):
        raise ValueError("ever-miss arrays must be 1D and have equal length")
    rows: list[dict[str, Any]] = []
    for method in ALL_T_METHODS:
        flags = arrays[method]
        n_violations = int(np.count_nonzero(flags))
        rate = n_violations / float(n_rep)
        rows.append(
            {
                "regime": regime,
                "policy": policy,
                "method": method,
                "n_violations": n_violations,
                "n_replications": n_rep,
                "violation_rate": rate,
                "violation_mc_se": mc_se_of_fraction(rate, n_rep),
                "nominal_alpha": float(alpha),
                "exceeds_alpha": bool(rate > alpha),
            }
        )
    return rows


def mask_to_hex(mask_lo: np.ndarray | int, mask_hi: np.ndarray | int, n_peeks: int) -> list[str]:
    """Format `(lo, hi)` masks as fixed-width lowercase hex strings covering `n_peeks` bits."""
    if n_peeks < 1 or n_peeks > ref.MAX_PEEKS:
        raise ValueError(f"n_peeks must be between 1 and {ref.MAX_PEEKS}")
    n_hex = (n_peeks + 3) // 4
    lo_arr = np.asarray(mask_lo, dtype=np.uint64)
    hi_arr = np.asarray(mask_hi, dtype=np.uint64)
    if lo_arr.shape != hi_arr.shape:
        raise ValueError("mask_lo and mask_hi must have equal shape")
    out: list[str] = []
    for lo, hi in zip(lo_arr.ravel(), hi_arr.ravel()):
        full = (int(hi) << 64) | int(lo)
        full &= (1 << n_peeks) - 1
        out.append(f"{full:0{n_hex}x}")
    return out


def parse_mask_hex(text: str) -> int:
    """Parse a hex mask string from `replication_summary.csv` into a Python int."""
    if not isinstance(text, str) or not text:
        raise ValueError("mask hex must be a non-empty string")
    return int(text, 16)


def mask_prefix_holds(mask_int: int, n_peeks: int, k: int) -> bool:
    """Whether a full Python-int mask holds at all of the first `k` evenly spaced peeks."""
    keep = ref.prefix_keep_mask(n_peeks, k)
    return (int(mask_int) & keep) == keep


def recompute_coverage_from_masks(
    mask_ints: Sequence[int], n_peeks: int, k: int
) -> tuple[int, float]:
    """Exact `(n_hold, coverage)` recomputed from full Python-int masks."""
    if len(mask_ints) == 0:
        raise ValueError("at least one mask is required")
    keep = ref.prefix_keep_mask(n_peeks, k)
    n_hold = sum(1 for mask in mask_ints if (int(mask) & keep) == keep)
    return n_hold, n_hold / float(len(mask_ints))
