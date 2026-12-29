"""Pure-Python/NumPy reference simulator and closed-form inference formulas.

This module needs no compiled extension. Every floating-point expression is
written in the same operation order as the Rust core (`src/bandit.rs`,
`src/cs.rs`, `src/sim.rs`) so both paths agree pointwise on identical uniform
arrays.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

Z_975 = 1.959963984540054
PRIOR_MEAN = 0.5
MIN_HORIZON = 10
MAX_PEEKS = 128
POLICIES = ("adaptive", "uniform")
ESTIMATORS = ("naive", "ipw", "aipw")


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def validate_policy(policy: Any) -> str:
    if not isinstance(policy, str) or policy not in POLICIES:
        raise ValueError(f"policy must be 'adaptive' or 'uniform', got {policy!r}")
    return policy


def validate_params(
    horizon: Any,
    p0: Any,
    p1: Any,
    policy: Any,
    eta: Any,
    eps_explore: Any,
    alpha: Any,
    t_scale: Any,
    prior_strength: Any,
) -> dict[str, Any]:
    """Validate scalar parameters exactly like `SimParams::validate` in Rust."""
    t = _as_int(horizon, "horizon")
    if t < MIN_HORIZON:
        raise ValueError(f"horizon must be at least {MIN_HORIZON} (got {t})")
    pol = validate_policy(policy)
    p0_f = _as_float(p0, "p0")
    p1_f = _as_float(p1, "p1")
    if not 0.0 <= p0_f <= 1.0:
        raise ValueError("p0 must be finite and in [0, 1]")
    if not 0.0 <= p1_f <= 1.0:
        raise ValueError("p1 must be finite and in [0, 1]")
    eta_f = _as_float(eta, "eta")
    if eta_f < 0.0:
        raise ValueError("eta must be finite and non-negative")
    eps_f = _as_float(eps_explore, "eps_explore")
    if not 0.0 < eps_f < 1.0:
        raise ValueError("eps_explore must be finite and strictly between 0 and 1")
    alpha_f = _as_float(alpha, "alpha")
    if not 0.0 < alpha_f < 1.0:
        raise ValueError("alpha must be finite and strictly between 0 and 1")
    t_scale_f = _as_float(t_scale, "t_scale")
    if t_scale_f <= 0.0:
        raise ValueError("t_scale must be finite and positive")
    prior_f = _as_float(prior_strength, "prior_strength")
    if prior_f <= 0.0:
        raise ValueError("prior_strength must be finite and positive")
    return {
        "horizon": t,
        "p0": p0_f,
        "p1": p1_f,
        "policy": pol,
        "eta": eta_f,
        "eps_explore": eps_f,
        "alpha": alpha_f,
        "t_scale": t_scale_f,
        "prior_strength": prior_f,
    }


def validate_peeks(peek_times: Sequence[Any], horizon: int) -> list[int]:
    """Validate peek times: strictly increasing inside `[2, horizon]`, at most 128."""
    if isinstance(peek_times, (str, bytes)):
        raise ValueError("peek_times must be a sequence of integers")
    peeks = [_as_int(t, "peek time") for t in peek_times]
    if not peeks:
        raise ValueError("at least one peek time is required")
    if len(peeks) > MAX_PEEKS:
        raise ValueError(f"at most {MAX_PEEKS} peek times are supported")
    previous = 0
    for t in peeks:
        if t < 2 or t > horizon:
            raise ValueError(f"peek times must lie in [2, horizon], got {t}")
        if t <= previous:
            raise ValueError("peek times must be strictly increasing")
        previous = t
    return peeks


def propensity_lower_bound(policy: str, eps_explore: float) -> float:
    """Predictable propensity lower bound `pi_min`."""
    validate_policy(policy)
    return eps_explore * 0.5 if policy == "adaptive" else 0.5


def score_bound(policy: str, eps_explore: float) -> float:
    """Worst-case absolute AIPW score bound `B = 1 / pi_min`."""
    return 1.0 / propensity_lower_bound(policy, eps_explore)


def propensities(
    policy: str, eta: float, eps_explore: float, m0: float, m1: float
) -> tuple[float, float]:
    """Predictable propensities `(pi_0, pi_1)` from pre-action arm means."""
    if policy == "uniform":
        return 0.5, 0.5
    m_max = m1 if m1 >= m0 else m0
    w0 = math.exp(eta * (m0 - m_max))
    w1 = math.exp(eta * (m1 - m_max))
    denom = w0 + w1
    soft0 = w0 / denom
    soft1 = w1 / denom
    one_minus_eps = 1.0 - eps_explore
    half_eps = eps_explore * 0.5
    return one_minus_eps * soft0 + half_eps, one_minus_eps * soft1 + half_eps


def regularized_means(
    sum_y0: float, sum_y1: float, count0: int, count1: int, prior_strength: float
) -> tuple[float, float]:
    """Regularized arm means from observations strictly before the current step."""
    prior_term = prior_strength * PRIOR_MEAN
    m0 = (sum_y0 + prior_term) / (float(count0) + prior_strength)
    m1 = (sum_y1 + prior_term) / (float(count1) + prior_strength)
    return m0, m1


def select_arm(pi1: float, u_select: float) -> int:
    """Arm draw: `1` if `u_select < pi1`, otherwise `0`."""
    return 1 if u_select < pi1 else 0


def draw_reward(arm: int, p0: float, p1: float, u_reward: float) -> float:
    """Bernoulli reward draw `1{u_reward < p_arm}`."""
    p = p1 if arm == 1 else p0
    return 1.0 if u_reward < p else 0.0


def aipw_scores(arm: int, prop: float, y: float, m0: float, m1: float) -> tuple[float, float]:
    """Per-observation AIPW scores `(phi_0, phi_1)`."""
    if arm == 1:
        return m0, m1 + (y - m1) / prop
    return m0 + (y - m0) / prop, m1


def naive_estimate_and_se(
    sum_y0: float, sum_y1: float, count0: int, count1: int
) -> tuple[float, float]:
    """Naive difference-in-means and its Wald standard error from running sums."""
    c0 = float(count0)
    c1 = float(count1)
    mean0 = sum_y0 / c0 if count0 > 0 else 0.0
    mean1 = sum_y1 / c1 if count1 > 0 else 0.0
    estimate = mean1 - mean0
    if count0 >= 2 and count1 >= 2:
        var0 = max((sum_y0 - sum_y0 * sum_y0 / c0) / (c0 - 1.0), 0.0)
        var1 = max((sum_y1 - sum_y1 * sum_y1 / c1) / (c1 - 1.0), 0.0)
        se = math.sqrt(var1 / c1 + var0 / c0)
    else:
        se = 0.0
    return estimate, se


def sample_variance(sum_: float, sum_sq: float, n: int) -> float:
    """Sample variance `(sum_sq - sum^2 / n) / (n - 1)` clamped at zero."""
    n_f = float(n)
    return max((sum_sq - sum_ * sum_ / n_f) / (n_f - 1.0), 0.0)


def wald_se(sum_: float, sum_sq: float, n: int) -> float:
    """Wald standard error of a running mean."""
    return math.sqrt(sample_variance(sum_, sum_sq, n) / float(n))


def wald_contains(estimate: float, se: float, delta: float) -> bool:
    """Fixed-horizon Wald coverage: `|estimate - delta| <= Z_975 * se`."""
    return abs(estimate - delta) <= Z_975 * se


def cs_critical_value(t: int, bound_b: float, t_scale: float, alpha: float) -> float:
    """Closed-form Gaussian-mixture critical value `c_t`."""
    u = float(t) / t_scale
    one_plus_u = 1.0 + u
    log_arg = (1.0 / alpha) * math.sqrt(one_plus_u)
    inner = 2.0 * t_scale * one_plus_u * math.log(log_arg)
    if inner <= 0.0:
        return 0.0
    return bound_b * math.sqrt(inner)


def cs_half_width(t: int, bound_b: float, t_scale: float, alpha: float) -> float:
    """Half-width `c_t / t` of the unclipped confidence sequence at time `t`."""
    return cs_critical_value(t, bound_b, t_scale, alpha) / float(t)


def gaussian_mixture_evalue(t: int, s: float, bound_b: float, t_scale: float) -> float:
    """Closed-form Gaussian-mixture e-value `M_t(m)` for `S = S_t(m)`."""
    u = float(t) / t_scale
    one_plus_u = 1.0 + u
    variance = bound_b * bound_b
    exponent = s * s / (2.0 * variance * t_scale * one_plus_u)
    return math.exp(-0.5 * math.log(one_plus_u) + exponent)


def cs_contains_sum(
    sum_d: float, t: int, candidate_delta: float, bound_b: float, t_scale: float, alpha: float
) -> bool:
    """Whether the confidence sequence at time `t` contains `candidate_delta`."""
    c = cs_critical_value(t, bound_b, t_scale, alpha)
    return abs(sum_d - float(t) * candidate_delta) <= c


def cs_interval(
    sum_d: float, t: int, bound_b: float, t_scale: float, alpha: float
) -> tuple[float, float]:
    """Unclipped confidence sequence `(lo, hi)` at time `t`."""
    c = cs_critical_value(t, bound_b, t_scale, alpha)
    t_f = float(t)
    return (sum_d - c) / t_f, (sum_d + c) / t_f


def peek_schedule(horizon: int, n_peeks: int) -> list[int]:
    """Canonical evenly spaced peek schedule (integer round-half-up).

    Mirrors `peek_schedule` in `src/sim.rs`: requires `horizon >= 2 * n_peeks`
    and `1 <= n_peeks <= 128` so every peek lies in `[2, horizon]` and the
    schedule is strictly increasing.
    """
    t = _as_int(horizon, "horizon")
    k_max = _as_int(n_peeks, "n_peeks")
    if k_max < 1 or k_max > MAX_PEEKS:
        raise ValueError(f"n_peeks must be between 1 and {MAX_PEEKS}")
    if t < 2 * k_max:
        raise ValueError(
            f"canonical peek schedule requires horizon >= 2 * n_peeks (horizon={t}, n_peeks={k_max})"
        )
    half = k_max // 2
    out = [(t * k + half) // k_max for k in range(1, k_max + 1)]
    return validate_peeks(out, t)


def prefix_keep_mask(n_peeks: int, k: int) -> int:
    """Full Python-int keep-mask for the first `k` evenly spaced peeks.

    Requires `k` to divide `n_peeks`; selected indices are
    `step - 1, 2 * step - 1, ..., n_peeks - 1` with `step = n_peeks // k`.
    """
    n = _as_int(n_peeks, "n_peeks")
    kk = _as_int(k, "k")
    if n < 1 or n > MAX_PEEKS:
        raise ValueError(f"n_peeks must be between 1 and {MAX_PEEKS}")
    if kk < 1 or kk > n or n % kk != 0:
        raise ValueError(
            f"k must divide n_peeks and satisfy 1 <= k <= n_peeks (n_peeks={n}, k={kk})"
        )
    step = n // kk
    mask = 0
    index = step - 1
    while index < n:
        mask |= 1 << index
        index += step
    return mask


def split_mask(mask: int) -> tuple[int, int]:
    """Split a nonnegative Python-int mask into `(lo, hi)` unsigned 64-bit halves."""
    if mask < 0:
        raise ValueError("mask must be non-negative")
    return mask & 0xFFFFFFFFFFFFFFFF, mask >> 64


def draw_uniforms(seed: int, horizon: int) -> np.ndarray:
    """Draw a `(horizon, 2)` float64 array of `(u_select, u_reward)` pairs."""
    rng = np.random.default_rng(int(seed))
    return rng.random((int(horizon), 2))


def draw_uniform_chunk(cell_seed: int, start_rep: int, count: int, horizon: int) -> np.ndarray:
    """Draw `count` replications using the per-replication seed rule `cell_seed + rep`."""
    out = np.empty((count, horizon, 2), dtype=np.float64)
    for j in range(count):
        out[j] = np.random.default_rng(int(cell_seed) + int(start_rep) + j).random((horizon, 2))
    return out


def simulate_replication(
    uniforms: np.ndarray,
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
) -> dict[str, Any]:
    """Simulate one replication from a `(horizon, 2)` uniform array."""
    arr = np.asarray(uniforms, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"uniforms must have shape (horizon, 2), got {arr.shape}")
    horizon = int(arr.shape[0])
    params = validate_params(
        horizon, p0, p1, policy, eta, eps_explore, alpha, t_scale, prior_strength
    )
    peeks = validate_peeks(peek_times, horizon)
    p0 = params["p0"]
    p1 = params["p1"]
    policy = params["policy"]
    eta = params["eta"]
    eps = params["eps_explore"]
    alpha = params["alpha"]
    t_scale = params["t_scale"]
    prior_strength = params["prior_strength"]

    delta = p1 - p0
    bound_b = score_bound(policy, eps)
    n_peeks = len(peeks)

    counts = [0, 0]
    sum_y = [0.0, 0.0]
    ipw_num = [0.0, 0.0]
    sum_d = 0.0
    sum_d2 = 0.0
    sum_iw2 = 0.0

    naive_mask = 0
    aipw_mask = 0
    cs_mask = 0
    ever_miss_wald = False
    ever_miss_cs = False
    next_peek = 0

    for i in range(horizon):
        u_select = float(arr[i, 0])
        u_reward = float(arr[i, 1])

        m0, m1 = regularized_means(sum_y[0], sum_y[1], counts[0], counts[1], prior_strength)
        pi0, pi1 = propensities(policy, eta, eps, m0, m1)
        arm = select_arm(pi1, u_select)
        prop = pi1 if arm == 1 else pi0
        y = draw_reward(arm, p0, p1, u_reward)
        phi0, phi1 = aipw_scores(arm, prop, y, m0, m1)
        d = phi1 - phi0
        sum_d += d
        sum_d2 += d * d

        iw = y / prop
        if arm == 1:
            counts[1] += 1
            sum_y[1] += y
            ipw_num[1] += iw
        else:
            counts[0] += 1
            sum_y[0] += y
            ipw_num[0] += iw
        sum_iw2 += iw * iw

        t = i + 1
        if t >= 2:
            t_f = float(t)
            aipw_hat = sum_d / t_f
            se_a = wald_se(sum_d, sum_d2, t)
            naive_hat, se_n = naive_estimate_and_se(
                sum_y[0], sum_y[1], counts[0], counts[1]
            )
            aipw_hold = wald_contains(aipw_hat, se_a, delta)
            if not ever_miss_wald and not aipw_hold:
                ever_miss_wald = True
            cs_hold = cs_contains_sum(sum_d, t, delta, bound_b, t_scale, alpha)
            if not ever_miss_cs and not cs_hold:
                ever_miss_cs = True
            if next_peek < n_peeks and t == peeks[next_peek]:
                if wald_contains(naive_hat, se_n, delta):
                    naive_mask |= 1 << next_peek
                if aipw_hold:
                    aipw_mask |= 1 << next_peek
                if cs_hold:
                    cs_mask |= 1 << next_peek
                next_peek += 1

    t_f = float(horizon)
    naive_hat, se_n = naive_estimate_and_se(sum_y[0], sum_y[1], counts[0], counts[1])
    sum_psi = ipw_num[1] - ipw_num[0]
    ipw_hat = sum_psi / t_f
    se_ipw = wald_se(sum_psi, sum_iw2, horizon)
    aipw_hat = sum_d / t_f
    se_a = wald_se(sum_d, sum_d2, horizon)

    return {
        "final_estimates": [naive_hat, ipw_hat, aipw_hat],
        "final_se": [se_n, se_ipw, se_a],
        "naive_mask": naive_mask,
        "aipw_mask": aipw_mask,
        "cs_mask": cs_mask,
        "ever_miss_wald_all_t": ever_miss_wald,
        "ever_miss_cs_all_t": ever_miss_cs,
    }


def simulate_reference(
    uniforms: np.ndarray,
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
) -> dict[str, Any]:
    """Reference batch simulation on a `(n_replications, horizon, 2)` uniform array."""
    arr = np.asarray(uniforms, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 2:
        raise ValueError(f"uniforms must have shape (n_replications, horizon, 2), got {arr.shape}")
    n_rep, horizon = int(arr.shape[0]), int(arr.shape[1])
    if n_rep == 0:
        raise ValueError("at least one replication is required")
    params = validate_params(
        horizon, p0, p1, policy, eta, eps_explore, alpha, t_scale, prior_strength
    )
    peeks = validate_peeks(peek_times, horizon)

    final_estimates = np.empty((n_rep, 3), dtype=np.float64)
    final_se = np.empty((n_rep, 3), dtype=np.float64)
    naive_full = [0] * n_rep
    aipw_full = [0] * n_rep
    cs_full = [0] * n_rep
    ever_wald = np.empty(n_rep, dtype=bool)
    ever_cs = np.empty(n_rep, dtype=bool)
    for rep in range(n_rep):
        out = simulate_replication(
            arr[rep],
            p0=params["p0"],
            p1=params["p1"],
            policy=params["policy"],
            eta=params["eta"],
            eps_explore=params["eps_explore"],
            alpha=params["alpha"],
            t_scale=params["t_scale"],
            prior_strength=params["prior_strength"],
            peek_times=peeks,
        )
        final_estimates[rep] = out["final_estimates"]
        final_se[rep] = out["final_se"]
        naive_full[rep] = out["naive_mask"]
        aipw_full[rep] = out["aipw_mask"]
        cs_full[rep] = out["cs_mask"]
        ever_wald[rep] = out["ever_miss_wald_all_t"]
        ever_cs[rep] = out["ever_miss_cs_all_t"]

    def split_array(masks: list[int]) -> tuple[np.ndarray, np.ndarray]:
        lo = np.array([split_mask(mask)[0] for mask in masks], dtype=np.uint64)
        hi = np.array([split_mask(mask)[1] for mask in masks], dtype=np.uint64)
        return lo, hi

    naive_lo, naive_hi = split_array(naive_full)
    aipw_lo, aipw_hi = split_array(aipw_full)
    cs_lo, cs_hi = split_array(cs_full)
    return {
        "final_estimates": final_estimates,
        "final_se": final_se,
        "naive_mask_lo": naive_lo,
        "naive_mask_hi": naive_hi,
        "aipw_mask_lo": aipw_lo,
        "aipw_mask_hi": aipw_hi,
        "cs_mask_lo": cs_lo,
        "cs_mask_hi": cs_hi,
        "ever_miss_wald_all_t": ever_wald,
        "ever_miss_cs_all_t": ever_cs,
        "delta": params["p1"] - params["p0"],
        "pi_min": propensity_lower_bound(params["policy"], params["eps_explore"]),
        "bound_b": score_bound(params["policy"], params["eps_explore"]),
        "n_peeks": len(peeks),
        "peek_times": peeks,
    }
