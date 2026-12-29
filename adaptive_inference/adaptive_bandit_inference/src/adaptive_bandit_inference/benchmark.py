"""Benchmark CLI: simulate adaptive experiments, verify parity, write tables and figures.

Run from the study directory::

    python -m adaptive_bandit_inference.benchmark --config configs/smoke.yaml --output results_smoke
    python -m adaptive_bandit_inference.benchmark --config configs/full.yaml --output results
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from . import analyze, engine
from . import reference as ref

STUDY_NAME = "adaptive_bandit_inference"
MANIFEST_SCHEMA = "adaptive-bandit-inference-manifest/v1"

OUTPUT_KEYS = (
    "final_estimates",
    "final_se",
    "naive_mask_lo",
    "naive_mask_hi",
    "aipw_mask_lo",
    "aipw_mask_hi",
    "cs_mask_lo",
    "cs_mask_hi",
    "ever_miss_wald_all_t",
    "ever_miss_cs_all_t",
)
MASK_KEYS = (
    "naive_mask_lo",
    "naive_mask_hi",
    "aipw_mask_lo",
    "aipw_mask_hi",
    "cs_mask_lo",
    "cs_mask_hi",
)
FLAG_KEYS = ("ever_miss_wald_all_t", "ever_miss_cs_all_t")

NAVY = "#1B365D"
TERRA = "#C85A32"
TEAL = "#2A7B6F"
AMBER = "#D49A2A"
INK = "#0F172A"
MUTED = "#64748B"
SPINE = "#475569"
GRID = "#E2E8F0"


# ---------------------------------------------------------------------------
# Atomic output helpers
# ---------------------------------------------------------------------------


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _atomic_write_csv(
    frame: pd.DataFrame, path: Path, float_format: str | None = None
) -> None:
    text = frame.to_csv(index=False, lineterminator="\n", float_format=float_format)
    _atomic_write_text(path, text)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


# ---------------------------------------------------------------------------
# Config loading and validation
# ---------------------------------------------------------------------------


def _require_int(value: Any, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"config field {name!r} must be an integer")
    out = int(value)
    if minimum is not None and out < minimum:
        raise ValueError(f"config field {name!r} must be >= {minimum}")
    return out


def validate_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate a benchmark YAML config and return normalized settings."""
    if not isinstance(config, dict):
        raise ValueError("config must be a mapping")
    for key in (
        "horizon",
        "replications",
        "parity_replications",
        "n_peeks",
        "peek_counts",
        "alpha",
        "t_scale",
        "prior_strength",
        "seed",
        "regimes",
        "policies",
    ):
        if key not in config:
            raise ValueError(f"config is missing required field {key!r}")
    horizon = _require_int(config["horizon"], "horizon", ref.MIN_HORIZON)
    replications = _require_int(config["replications"], "replications", 1)
    parity_replications = _require_int(config["parity_replications"], "parity_replications", 1)
    if parity_replications > replications:
        raise ValueError("parity_replications must not exceed replications")
    n_peeks = _require_int(config["n_peeks"], "n_peeks", 1)
    if n_peeks > ref.MAX_PEEKS:
        raise ValueError(f"n_peeks must be at most {ref.MAX_PEEKS}")
    peek_times = ref.peek_schedule(horizon, n_peeks)
    if not isinstance(config["peek_counts"], list) or not config["peek_counts"]:
        raise ValueError("config field 'peek_counts' must be a non-empty list")
    peek_counts = [_require_int(k, "peek_counts entry", 1) for k in config["peek_counts"]]
    if len(set(peek_counts)) != len(peek_counts):
        raise ValueError("peek_counts entries must be unique")
    for k in peek_counts:
        if k > n_peeks or n_peeks % k != 0:
            raise ValueError(f"peek count {k} must divide n_peeks={n_peeks}")
    alpha = float(config["alpha"])
    t_scale = float(config["t_scale"])
    prior_strength = float(config["prior_strength"])
    seed = _require_int(config["seed"], "seed", 0)
    chunk_size = _require_int(config.get("chunk_size", 1000), "chunk_size", 1)
    threads = config.get("threads")
    if threads is not None:
        threads = _require_int(threads, "threads", 1)
        if threads > engine.MAX_THREADS:
            raise ValueError(f"threads must be at most {engine.MAX_THREADS}")
    invariance_replications = _require_int(
        config.get("invariance_replications", 64), "invariance_replications", 1
    )
    invariance_threads = config.get("invariance_threads", [1, 8])
    if not isinstance(invariance_threads, list) or len(invariance_threads) < 2:
        raise ValueError("invariance_threads must be a list of at least two thread counts")
    invariance_threads = [_require_int(t, "invariance_threads entry", 1) for t in invariance_threads]
    if any(t > engine.MAX_THREADS for t in invariance_threads):
        raise ValueError(f"invariance_threads entries must be at most {engine.MAX_THREADS}")

    regimes = config["regimes"]
    if not isinstance(regimes, list) or not regimes:
        raise ValueError("config field 'regimes' must be a non-empty list")
    seen: set[str] = set()
    for regime in regimes:
        for key in ("name", "p0", "p1"):
            if key not in regime:
                raise ValueError(f"regime entry is missing {key!r}")
        if not isinstance(regime["name"], str) or not regime["name"] or regime["name"] in seen:
            raise ValueError("regime names must be non-empty unique strings")
        seen.add(regime["name"])

    policies = config["policies"]
    if not isinstance(policies, list) or not policies:
        raise ValueError("config field 'policies' must be a non-empty list")
    seen = set()
    for policy in policies:
        for key in ("name", "eta", "eps_explore"):
            if key not in policy:
                raise ValueError(f"policy entry is missing {key!r}")
        if policy["name"] not in ref.POLICIES or policy["name"] in seen:
            raise ValueError("policy names must be unique and in {'adaptive', 'uniform'}")
        seen.add(policy["name"])

    for regime in regimes:
        for policy in policies:
            ref.validate_params(
                horizon,
                regime["p0"],
                regime["p1"],
                policy["name"],
                policy["eta"],
                policy["eps_explore"],
                alpha,
                t_scale,
                prior_strength,
            )
    return {
        "horizon": horizon,
        "replications": replications,
        "parity_replications": parity_replications,
        "n_peeks": n_peeks,
        "peek_times": peek_times,
        "peek_counts": sorted(peek_counts),
        "alpha": alpha,
        "t_scale": t_scale,
        "prior_strength": prior_strength,
        "seed": seed,
        "chunk_size": chunk_size,
        "threads": threads,
        "invariance_replications": invariance_replications,
        "invariance_threads": invariance_threads,
        "save_figures": bool(config.get("save_figures", True)),
    }


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    validate_config(config)
    return config


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------


def _find_study_root() -> Path | None:
    cwd = Path.cwd().resolve()
    for candidate in [cwd, *cwd.parents]:
        if (
            (candidate / "Cargo.toml").is_file()
            and (candidate / "src" / "lib.rs").is_file()
            and (candidate / "src" / "adaptive_bandit_inference" / "__init__.py").is_file()
        ):
            return candidate
    pkg_parent = Path(__file__).resolve().parents[1]
    if (pkg_parent / "Cargo.toml").is_file() and (pkg_parent / "src" / "lib.rs").is_file():
        return pkg_parent
    return None


def _code_pin(study_root: Path | None, config_path: Path | None) -> dict[str, Any]:
    if study_root is None:
        return {}
    if study_root.parent.name == "adaptive_inference":
        repo_root = study_root.parents[1]
    else:
        repo_root = study_root.parent
    files: list[Path] = []
    files.extend(sorted(study_root.glob("src/*.rs")))
    files.extend([study_root / "Cargo.toml", study_root / "Cargo.lock", study_root / "pyproject.toml"])
    files.extend(sorted(study_root.glob("src/adaptive_bandit_inference/*.py")))
    files.extend(sorted(study_root.glob("tests/*.py")))
    if config_path is not None:
        try:
            resolved_config = config_path.resolve()
            resolved_config.relative_to(study_root)
            files.append(resolved_config)
        except (OSError, ValueError):
            pass
    pin: dict[str, str] = {}
    for path in files:
        if not path.is_file():
            continue
        try:
            key = path.resolve().relative_to(repo_root).as_posix()
        except ValueError:
            key = path.resolve().relative_to(study_root).as_posix()
        pin[key] = _sha256_file(path)
    return dict(sorted(pin.items()))


def _find_cargo() -> Path | None:
    found = shutil.which("cargo")
    if found:
        return Path(found)
    suffix = ".exe" if os.name == "nt" else ""
    candidate = Path.home() / ".cargo" / "bin" / f"cargo{suffix}"
    return candidate if candidate.is_file() else None


def _rust_toolchain_versions() -> dict[str, str]:
    cargo = _find_cargo()
    out = {"cargo": "unknown", "rustc": "unknown"}
    if cargo is None:
        return out
    env = dict(os.environ)
    env["PATH"] = str(cargo.parent) + os.pathsep + env.get("PATH", "")
    env.setdefault("CARGO_HOME", str(cargo.parent.parent))
    for key, command in (
        ("cargo", [str(cargo), "--version"]),
        ("rustc", [str(cargo.parent / ("rustc.exe" if os.name == "nt" else "rustc")), "--version"]),
    ):
        try:
            proc = subprocess.run(command, capture_output=True, text=True, env=env, timeout=30)
            if proc.returncode == 0 and proc.stdout.strip():
                out[key] = proc.stdout.strip().splitlines()[0].strip()
        except Exception:
            pass
    return out


def _git_commit(study_root: Path | None) -> str:
    cwd = study_root if study_root is not None else Path.cwd()
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _outputs_digest(out: dict[str, Any]) -> str:
    """SHA-256 over canonical dtype/shape/data bytes of all numeric output arrays."""
    hasher = hashlib.sha256()
    for key in OUTPUT_KEYS:
        array = np.ascontiguousarray(out[key])
        hasher.update(key.encode("utf-8"))
        hasher.update(str(array.dtype).encode("utf-8"))
        hasher.update(str(array.shape).encode("utf-8"))
        hasher.update(array.tobytes())
    return hasher.hexdigest()


# ---------------------------------------------------------------------------
# Figure rendering
# ---------------------------------------------------------------------------


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": SPINE,
            "axes.linewidth": 0.85,
            "xtick.color": SPINE,
            "ytick.color": SPINE,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )


def _style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def _policy_label(policy: dict[str, Any]) -> str:
    if policy["name"] == "uniform":
        return "uniform randomization (π = 0.5)"
    return f"adaptive softmax (η = {float(policy['eta']):g}, ε = {float(policy['eps_explore']):g})"


def _regime_title(regime: dict[str, Any]) -> str:
    delta = float(regime["p1"]) - float(regime["p0"])
    if abs(delta) < 1e-12:
        return "Null Δ = 0.00"
    return f"Alt Δ = {delta:.2f}"


def _save_coverage_figure(
    coverage: pd.DataFrame, config: dict[str, Any], settings: dict[str, Any], out_dir: Path
) -> None:
    _apply_style()
    regimes = config["regimes"]
    policies = config["policies"]
    ks = settings["peek_counts"]
    x = np.arange(len(ks), dtype=float)
    style = {
        "naive_wald": ("Naive diff-in-means Wald CI", TERRA, "--", "D", 1.9),
        "aipw_wald": ("AIPW Wald CI (fixed-horizon)", NAVY, "-", "o", 2.1),
        "aipw_time_uniform_cs": ("AIPW Gaussian-mixture CS (anytime-valid)", TEAL, "-", "s", 2.1),
    }
    n_rows, n_cols = len(regimes), len(policies)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(5.9 * n_cols, 4.3 * n_rows), squeeze=False, facecolor="#FFFFFF"
    )
    for i, regime in enumerate(regimes):
        for j, policy in enumerate(policies):
            ax = axes[i][j]
            _style_axis(ax)
            sub = coverage[(coverage["regime"] == regime["name"]) & (coverage["policy"] == policy["name"])]
            for method in analyze.SIMULTANEOUS_METHODS:
                group = sub[sub["method"] == method].set_index("K").loc[ks]
                label, color, linestyle, marker, linewidth = style[method]
                y = group["simultaneous_coverage"].to_numpy(dtype=float)
                band = 1.96 * group["coverage_mc_se"].to_numpy(dtype=float)
                ax.fill_between(
                    x, np.clip(y - band, 0.0, 1.03), np.clip(y + band, 0.0, 1.03),
                    color=color, alpha=0.14, linewidth=0, zorder=2,
                )
                ax.plot(
                    x, y, label=label, color=color, linestyle=linestyle, linewidth=linewidth,
                    marker=marker, markersize=5.0, markeredgecolor="#FFFFFF", markeredgewidth=0.7, zorder=3,
                )
            ax.axhline(0.95, color=SPINE, linestyle=":", linewidth=1.05, zorder=1)
            ax.set_xticks(x)
            ax.set_xticklabels([str(k) for k in ks])
            y_low = min(0.40, float(sub["simultaneous_coverage"].min()) - 0.05)
            ax.set_ylim(max(0.0, y_low), 1.03)
            ax.set_xlabel("Number of pre-specified peeks K (evenly spaced)", fontsize=9.0, labelpad=4)
            if j == 0:
                ax.set_ylabel("Simultaneous coverage across K peeks", fontsize=9.0, labelpad=5)
            ax.set_title(
                f"{_regime_title(regime)} · {_policy_label(policy)}",
                loc="left", fontsize=9.6, fontweight="bold", pad=8,
            )
            ax.text(
                0.99, 0.955, "nominal 0.95", transform=ax.transAxes, ha="right", va="top",
                fontsize=7.8, color=SPINE,
            )
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94),
        ncol=3, frameon=False, fontsize=8.5, columnspacing=1.3,
    )
    fig.suptitle(
        "Simultaneous coverage under optional peeking: fixed-horizon Wald CIs vs. anytime-valid CS",
        x=0.015, ha="left", y=1.02, fontsize=11.3, fontweight="bold", color=INK,
    )
    fig.text(
        0.015, 0.97,
        f"T = {settings['horizon']:,} steps · R = {settings['replications']:,} replications per cell · "
        f"bands: ±1.96 Monte Carlo SE (from n_hold / R)",
        ha="left", fontsize=8.8, color=MUTED,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.895))
    tmp = out_dir / "simultaneous_coverage_vs_peeks.tmp.png"
    fig.savefig(tmp, format="png", dpi=230, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
    plt.close(fig)
    os.replace(tmp, out_dir / "simultaneous_coverage_vs_peeks.png")


def _save_bias_width_figure(
    estimators: pd.DataFrame, config: dict[str, Any], settings: dict[str, Any], out_dir: Path
) -> None:
    _apply_style()
    regimes = config["regimes"]
    policies = config["policies"]
    alt = next((r for r in regimes if abs(float(r["p1"]) - float(r["p0"])) > 1e-12), None)
    if alt is None:
        alt = max(regimes, key=lambda r: abs(float(r["p1"]) - float(r["p0"])))
    alt_name = alt["name"]
    alt_display = _regime_title(alt)
    sub = estimators[estimators["regime"] == alt_name]
    estimator_names = list(analyze.ESTIMATOR_NAMES)
    estimator_labels = {"naive": "Naive diff", "ipw": "IPW", "aipw": "AIPW"}
    policy_style = {
        "uniform": ("Uniform (π = 0.5)", AMBER, "s"),
        "adaptive": ("Adaptive (softmax + ε)", NAVY, "o"),
    }

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.6, 4.7), facecolor="#FFFFFF")
    _style_axis(ax_left)
    _style_axis(ax_right)

    # Left: bias at final T with ±1.96 MC SE error bars (alt regime, both policies).
    n_pol = len(policies)
    offsets = np.linspace(-0.14, 0.14, n_pol) if n_pol > 1 else np.zeros(1)
    for offset, policy in zip(offsets, policies):
        label, color, marker = policy_style.get(
            policy["name"], (policy["name"], NAVY, "o")
        )
        rows = sub[sub["policy"] == policy["name"]].set_index("estimator").loc[estimator_names]
        y = rows["bias"].to_numpy(dtype=float)
        yerr = 1.96 * rows["bias_mc_se"].to_numpy(dtype=float)
        xpos = np.arange(len(estimator_names), dtype=float) + offset
        ax_left.errorbar(
            xpos, y, yerr=yerr, fmt=marker, color=color, ecolor=color,
            markersize=6.6, markeredgecolor="#FFFFFF", markeredgewidth=0.7,
            elinewidth=1.5, capsize=3.2, capthick=1.2, label=label, zorder=3,
        )
    ax_left.axhline(0.0, color=SPINE, linewidth=0.95, zorder=1)
    ax_left.set_xticks(np.arange(len(estimator_names)))
    ax_left.set_xticklabels([estimator_labels[name] for name in estimator_names], fontsize=9.2)
    ax_left.set_ylabel("Bias at T (estimate − Δ)", fontsize=9.2, labelpad=5)
    ax_left.set_title(
        f"Bias at final T · {alt_display}", loc="left",
        fontsize=10.4, fontweight="bold", pad=8,
    )
    ax_left.legend(frameon=False, fontsize=8.3, loc="upper right")
    y_abs = float(np.max(np.abs(sub["bias"]) + 1.96 * sub["bias_mc_se"]))
    ax_left.set_ylim(-max(y_abs * 1.5, 0.001), max(y_abs * 1.5, 0.001))

    # Right: interval half-width vs t from T/20 to T (adaptive CS, uniform CS, fixed Wald).
    horizon = settings["horizon"]
    alpha = settings["alpha"]
    t_scale = settings["t_scale"]
    t_min = max(2, horizon // 20)
    t_grid = np.unique(np.round(np.geomspace(t_min, horizon, 180)).astype(int))
    row_candidates = sub[(sub["estimator"] == "aipw") & (sub["policy"] == "adaptive")]
    if row_candidates.empty:
        row_candidates = sub[sub["estimator"] == "aipw"]
    row_aipw = row_candidates.iloc[0]
    mean_se_T = float(row_aipw["mean_se"])
    wald_half = ref.Z_975 * mean_se_T * np.sqrt(horizon / t_grid)
    ax_right.plot(
        t_grid, wald_half, color=NAVY, linestyle="-", linewidth=2.0,
        label="Fixed Wald half-width (AIPW, adaptive; final SE × √(T/t))", zorder=3,
    )
    for policy in policies:
        eps = float(policy["eps_explore"])
        bound = ref.score_bound(policy["name"], eps)
        hw = np.minimum(
            [ref.cs_half_width(int(t), bound, t_scale, alpha) for t in t_grid], 1.0
        )
        is_adaptive = policy["name"] == "adaptive"
        ax_right.plot(
            t_grid, hw, color=TEAL, linestyle="-" if is_adaptive else "--", linewidth=2.1 if is_adaptive else 1.8,
            label=f"CS half-width · {policy['name']} (B = {bound:.2f}, capped at 1)", zorder=3,
        )
    ax_right.set_xscale("log")
    tick_candidates = [t_min, horizon // 4, horizon // 2, horizon]
    ticks = []
    for value in tick_candidates:
        if value >= t_min and value not in ticks:
            ticks.append(int(value))
    ax_right.set_xticks(ticks)
    ax_right.set_xticklabels([str(t) for t in ticks], fontsize=9.0)
    ax_right.minorticks_off()
    ax_right.set_xlim(t_min, horizon)
    ax_right.set_ylim(0.0, 1.32)
    ax_right.axhline(1.0, color=SPINE, linestyle=":", linewidth=0.9, zorder=1)
    ax_right.set_xlabel("Sample size t (log scale)", fontsize=9.2, labelpad=5)
    ax_right.set_ylabel("Interval half-width", fontsize=9.2, labelpad=5)
    ax_right.set_title(
        f"Interval half-width vs. t · {alt_display}", loc="left",
        fontsize=10.4, fontweight="bold", pad=8,
    )
    ax_right.legend(frameon=False, fontsize=7.8, loc="upper right", borderaxespad=0.3)
    ax_right.text(
        0.01, 0.03, "CS half-widths capped at 1: Δ is bounded in [−1, 1]",
        transform=ax_right.transAxes, ha="left", va="bottom", fontsize=7.8, color=MUTED,
    )

    fig.suptitle(
        "Adaptive bias at T and time-uniform interval width",
        x=0.015, ha="left", y=1.045, fontsize=11.5, fontweight="bold", color=INK,
    )
    fig.text(
        0.015, 0.975,
        f"R = {settings['replications']:,} replications · T = {horizon:,} · α = {alpha:g} · t_scale = {t_scale:g} · "
        "error bars: ±1.96 Monte Carlo SE",
        ha="left", fontsize=8.8, color=MUTED,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    tmp = out_dir / "adaptive_bias_and_width.tmp.png"
    fig.savefig(tmp, format="png", dpi=230, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
    plt.close(fig)
    os.replace(tmp, out_dir / "adaptive_bias_and_width.png")


# ---------------------------------------------------------------------------
# Main benchmark pipeline
# ---------------------------------------------------------------------------


def run(
    config: dict[str, Any],
    output_dir: str | Path,
    config_path: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    settings = validate_config(config)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    horizon = settings["horizon"]
    replications = settings["replications"]
    n_peeks = settings["n_peeks"]
    peeks = settings["peek_times"]
    alpha = settings["alpha"]
    t_scale = settings["t_scale"]
    prior_strength = settings["prior_strength"]
    chunk_size = settings["chunk_size"]
    threads = settings["threads"]
    regimes = config["regimes"]
    policies = config["policies"]
    k_values = settings["peek_counts"]

    sim_rows: list[dict[str, Any]] = []
    est_rows: list[dict[str, Any]] = []
    all_t_rows: list[dict[str, Any]] = []
    rep_frames: list[pd.DataFrame] = []
    parity_rows: list[dict[str, Any]] = []
    cell_seeds: dict[str, int] = {}
    invariance_record: dict[str, Any] | None = None
    finals_consistent = True
    first_cell = True

    for r_idx, regime in enumerate(regimes):
        for p_idx, policy in enumerate(policies):
            cell_seed = int(settings["seed"]) + 10_000 * r_idx + 1_000 * p_idx
            cell_key = f"{regime['name']}/{policy['name']}"
            cell_seeds[cell_key] = cell_seed
            params = {
                "p0": float(regime["p0"]),
                "p1": float(regime["p1"]),
                "policy": policy["name"],
                "eta": float(policy["eta"]),
                "eps_explore": float(policy["eps_explore"]),
                "alpha": alpha,
                "t_scale": t_scale,
                "prior_strength": prior_strength,
                "peek_times": peeks,
            }
            delta = params["p1"] - params["p0"]

            # Chunked simulation: per-replication seeds make chunking irrelevant.
            chunks: dict[str, list[np.ndarray]] = {key: [] for key in OUTPUT_KEYS}
            for start in range(0, replications, chunk_size):
                count = min(chunk_size, replications - start)
                uniforms = ref.draw_uniform_chunk(cell_seed, start, count, horizon)
                out = engine.run_replications(uniforms, threads=threads, **params)
                for key in OUTPUT_KEYS:
                    chunks[key].append(out[key])
            cell = {key: np.concatenate(parts, axis=0) for key, parts in chunks.items()}

            # Pointwise parity against the pure-Python reference on the same uniforms.
            n_par = settings["parity_replications"]
            uniforms_par = ref.draw_uniform_chunk(cell_seed, 0, n_par, horizon)
            rs_par = engine.run_replications(uniforms_par, threads=threads, **params)
            py_par = ref.simulate_reference(uniforms_par, **params)
            max_est_diff = float(
                np.max(np.abs(py_par["final_estimates"] - rs_par["final_estimates"]))
            )
            max_se_diff = float(np.max(np.abs(py_par["final_se"] - rs_par["final_se"])))
            masks_exact = all(
                np.array_equal(py_par[key], rs_par[key]) for key in MASK_KEYS
            )
            flags_exact = all(
                np.array_equal(py_par[key], rs_par[key]) for key in FLAG_KEYS
            )
            chunk_consistent = all(
                np.array_equal(cell[key][:n_par], rs_par[key]) for key in OUTPUT_KEYS
            )
            parity_ok = bool(
                max_est_diff < 1e-12
                and max_se_diff < 1e-12
                and masks_exact
                and flags_exact
                and chunk_consistent
            )
            parity_rows.append(
                {
                    "regime": regime["name"],
                    "policy": policy["name"],
                    "n_replications": n_par,
                    "max_abs_diff_estimates": max_est_diff,
                    "max_abs_diff_se": max_se_diff,
                    "masks_exact": bool(masks_exact),
                    "flags_exact": bool(flags_exact),
                    "chunk_consistent": bool(chunk_consistent),
                    "parity_ok": parity_ok,
                }
            )
            if not parity_ok:
                raise RuntimeError(f"reference parity check failed for cell {cell_key}")

            # Thread-count invariance on the first cell: arrays and digest must be identical.
            if first_cell:
                n_inv = settings["invariance_replications"]
                uniforms_inv = ref.draw_uniform_chunk(cell_seed, 0, n_inv, horizon)
                digests: dict[str, str] = {}
                reference_out: dict[str, Any] | None = None
                identical = True
                for thread_count in settings["invariance_threads"]:
                    inv_out = engine.run_replications(
                        uniforms_inv, threads=int(thread_count), **params
                    )
                    digests[str(thread_count)] = _outputs_digest(inv_out)
                    if reference_out is None:
                        reference_out = inv_out
                    else:
                        for key in OUTPUT_KEYS:
                            identical = identical and bool(
                                np.array_equal(inv_out[key], reference_out[key])
                            )
                identical = bool(identical and len(set(digests.values())) == 1)
                if not identical:
                    raise RuntimeError("thread-count invariance check failed")
                invariance_record = {
                    "regime": regime["name"],
                    "policy": policy["name"],
                    "replications": n_inv,
                    "threads": [int(t) for t in settings["invariance_threads"]],
                    "identical": identical,
                    "sha256": digests,
                }
                first_cell = False

            # Final-peek consistency: when T is the last canonical peek, bit n_peeks-1
            # must equal the direct Wald check computed from final_estimates/final_se.
            if peeks[-1] == horizon:
                final_naive = analyze.hold_all_prefix(
                    cell["naive_mask_lo"], cell["naive_mask_hi"], n_peeks, 1
                )
                final_aipw = analyze.hold_all_prefix(
                    cell["aipw_mask_lo"], cell["aipw_mask_hi"], n_peeks, 1
                )
                direct_naive = np.abs(cell["final_estimates"][:, 0] - delta) <= (
                    ref.Z_975 * cell["final_se"][:, 0]
                )
                direct_aipw = np.abs(cell["final_estimates"][:, 2] - delta) <= (
                    ref.Z_975 * cell["final_se"][:, 2]
                )
                if not (np.array_equal(final_naive, direct_naive) and np.array_equal(final_aipw, direct_aipw)):
                    finals_consistent = False

            masks = {
                "naive_wald": (cell["naive_mask_lo"], cell["naive_mask_hi"]),
                "aipw_wald": (cell["aipw_mask_lo"], cell["aipw_mask_hi"]),
                "aipw_time_uniform_cs": (cell["cs_mask_lo"], cell["cs_mask_hi"]),
            }
            sim_rows.extend(
                analyze.simultaneous_coverage_rows(
                    regime=regime["name"],
                    policy=policy["name"],
                    n_replications=replications,
                    n_peeks=n_peeks,
                    k_values=k_values,
                    masks=masks,
                    alpha=alpha,
                )
            )
            est_rows.extend(
                analyze.estimator_bias_and_coverage_rows(
                    regime=regime["name"],
                    policy=policy["name"],
                    final_estimates=cell["final_estimates"],
                    final_se=cell["final_se"],
                    delta=delta,
                    alpha=alpha,
                )
            )
            all_t_rows.extend(
                analyze.all_t_violation_rows(
                    regime=regime["name"],
                    policy=policy["name"],
                    ever_miss_wald=cell["ever_miss_wald_all_t"],
                    ever_miss_cs=cell["ever_miss_cs_all_t"],
                    alpha=alpha,
                )
            )
            rep_frames.append(
                pd.DataFrame(
                    {
                        "regime": regime["name"],
                        "policy": policy["name"],
                        "rep": np.arange(replications, dtype=np.int64),
                        "naive": cell["final_estimates"][:, 0],
                        "ipw": cell["final_estimates"][:, 1],
                        "aipw": cell["final_estimates"][:, 2],
                        "naive_se": cell["final_se"][:, 0],
                        "ipw_se": cell["final_se"][:, 1],
                        "aipw_se": cell["final_se"][:, 2],
                        "naive_mask": analyze.mask_to_hex(
                            cell["naive_mask_lo"], cell["naive_mask_hi"], n_peeks
                        ),
                        "aipw_mask": analyze.mask_to_hex(
                            cell["aipw_mask_lo"], cell["aipw_mask_hi"], n_peeks
                        ),
                        "cs_mask": analyze.mask_to_hex(
                            cell["cs_mask_lo"], cell["cs_mask_hi"], n_peeks
                        ),
                        "ever_miss_wald_all_t": cell["ever_miss_wald_all_t"],
                        "ever_miss_cs_all_t": cell["ever_miss_cs_all_t"],
                    }
                )
            )
            if verbose:
                print(f"[cell {cell_key}] seed={cell_seed} parity_ok={parity_ok}", flush=True)

    if not finals_consistent:
        raise RuntimeError("final-peek mask bits disagree with direct final-T Wald checks")

    coverage_frame = pd.DataFrame(sim_rows)
    estimator_frame = pd.DataFrame(est_rows)
    all_t_frame = pd.DataFrame(all_t_rows)
    replication_frame = pd.concat(rep_frames, ignore_index=True)
    parity_frame = pd.DataFrame(parity_rows)

    _atomic_write_csv(coverage_frame, out_dir / "simultaneous_coverage.csv")
    _atomic_write_csv(estimator_frame, out_dir / "estimator_bias_and_coverage.csv")
    _atomic_write_csv(all_t_frame, out_dir / "all_t_violation.csv")
    _atomic_write_csv(parity_frame, out_dir / "parity.csv", float_format="%.3e")
    _atomic_write_csv(replication_frame, out_dir / "replication_summary.csv", float_format="%.10g")

    figure_names: list[str] = []
    if settings["save_figures"]:
        _save_coverage_figure(coverage_frame, config, settings, out_dir)
        _save_bias_width_figure(estimator_frame, config, settings, out_dir)
        figure_names = ["simultaneous_coverage_vs_peeks.png", "adaptive_bias_and_width.png"]

    study_root = _find_study_root()
    config_path_obj = Path(config_path) if config_path is not None else None
    config_name = config_path_obj.name if config_path_obj is not None else "default"
    config_sha = (
        _sha256_file(config_path_obj)
        if config_path_obj is not None and config_path_obj.is_file()
        else None
    )
    records = json.loads(json.dumps(config))
    elapsed = time.perf_counter() - started
    manifest = {
        "study": STUDY_NAME,
        "schema": MANIFEST_SCHEMA,
        "package": "adaptive-bandit-inference",
        "package_version": engine.__version__,
        "config": config_name,
        "config_sha256": config_sha,
        "config_snapshot": records,
        "command": f"python -m adaptive_bandit_inference.benchmark --config configs/{config_name} --output results",
        "date_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git_commit(study_root),
        "elapsed_seconds": round(elapsed, 3),
        "elapsed_seconds_note": "runtime diagnostic only; all statistical outputs are seed-deterministic",
        "python": sys.version.split()[0],
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "cpu_count": os.cpu_count(),
        },
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "pyyaml": yaml.__version__,
        },
        "rust": {
            **_rust_toolchain_versions(),
            "engine_version": engine.__version__,
            "available_parallelism": int(engine.engine_info().get("available_parallelism", 1)),
        },
        "seed": settings["seed"],
        "cell_seeds": cell_seeds,
        "rep_seed_rule": "cell_seed + rep (rep = 0..R-1); each replication draws numpy.random.default_rng(seed).random((horizon, 2))",
        "horizon": horizon,
        "replications": replications,
        "parity_replications": settings["parity_replications"],
        "n_peeks": n_peeks,
        "peek_counts": k_values,
        "peek_times": peeks,
        "alpha": alpha,
        "t_scale": t_scale,
        "prior_strength": prior_strength,
        "z_975": ref.Z_975,
        "regimes": [
            {
                "name": r["name"],
                "p0": float(r["p0"]),
                "p1": float(r["p1"]),
                "delta": float(r["p1"]) - float(r["p0"]),
            }
            for r in regimes
        ],
        "policies": [
            {
                "name": p["name"],
                "eta": float(p["eta"]),
                "eps_explore": float(p["eps_explore"]),
                "pi_min": ref.propensity_lower_bound(p["name"], float(p["eps_explore"])),
                "bound_b": ref.score_bound(p["name"], float(p["eps_explore"])),
            }
            for p in policies
        ],
        "chunk_size": chunk_size,
        "threads_requested": threads,
        "parity": parity_rows,
        "thread_invariance": invariance_record,
        "checks": {
            "parity_all_ok": bool(all(row["parity_ok"] for row in parity_rows)),
            "thread_invariance_identical": bool(
                invariance_record is not None and invariance_record["identical"]
            ),
            "final_peek_consistency_ok": bool(finals_consistent),
        },
        "code_pin": _code_pin(study_root, config_path_obj),
        "outputs": [
            "simultaneous_coverage.csv",
            "estimator_bias_and_coverage.csv",
            "all_t_violation.csv",
            "parity.csv",
            "replication_summary.csv",
            "manifest.json",
            *figure_names,
        ],
    }
    _atomic_write_text(out_dir / "manifest.json", json.dumps(manifest, indent=2, sort_keys=False) + "\n")

    if verbose:
        print("\nEstimator bias and coverage at T:")
        print(estimator_frame.round(4).to_string(index=False))
        print("\nSimultaneous coverage (selected rows):")
        selected = coverage_frame[coverage_frame["K"].isin([k_values[0], k_values[-1]])]
        print(selected.round(4).to_string(index=False))
        print("\nAll-t violation rates:")
        print(all_t_frame.round(4).to_string(index=False))
        print(f"\nSaved outputs to: {out_dir} (elapsed {elapsed:.2f}s)")
    return {
        "coverage": coverage_frame,
        "estimators": estimator_frame,
        "all_t": all_t_frame,
        "replications": replication_frame,
        "parity": parity_frame,
        "manifest": manifest,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    output_dir = args.output or "results"
    run(config, output_dir=output_dir, config_path=args.config, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
