#!/usr/bin/env python3
"""Benchmark the Rust estimator kernel against the Python reference.

Every engine consumes the same NumPy-seeded draws for a delay level. Phases are
timed and reported separately: NumPy draw generation, Python reference
estimators on a measured subset, full Python ``simulate_replication`` on a
smaller subset, and the Rust kernel at each thread count over the full grid
(warmup plus repeated timed passes). Summary, raw timing, parity, manifest, and
figure files are written with crash-safe temp-file + fsync + ``os.replace``.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import datetime as dt
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDY_SRC = REPO_ROOT / "selective_evaluation" / "delayed_feedback_calibration" / "src"
if STUDY_SRC.is_dir() and str(STUDY_SRC) not in sys.path:
    sys.path.insert(0, str(STUDY_SRC))

from delayed_feedback_calibration import native_bridge as nb  # noqa: E402
from delayed_feedback_calibration.config import load_config  # noqa: E402
from delayed_feedback_calibration.estimators import (  # noqa: E402
    METHODS,
    draw_replication_inputs,
    simulate_replication,
    true_theta,
)

DEFAULT_CONFIG = REPO_ROOT / "selective_evaluation" / "delayed_feedback_calibration" / "configs" / "full.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "benchmarks" / "results"
PARITY_TOLERANCE = 1e-12
ARRAY_KEYS = ("z", "channel", "selected", "observed_time", "observed_event")
BUFFER_DTYPES = {
    "z": np.float64,
    "channel": np.int64,
    "selected": bool,
    "observed_time": np.float64,
    "observed_event": bool,
}

FULL_DEFAULTS: dict[str, Any] = {
    "replications": 20_000,
    "delays": [0.0, 0.15, 0.3, 0.45, 0.6, 0.75],
    "threads": [1, 2, 4, 8, 16],
    "repetitions": 5,
    "python_reps": 500,
    "python_full_reps": 100,
}
SMOKE_DEFAULTS: dict[str, Any] = {
    "replications": 500,
    "delays": [0.0, 0.6],
    "threads": [1, 2, 4, 8, 16],
    "repetitions": 3,
    "python_reps": 100,
    "python_full_reps": 30,
}

NAVY = "#1B365D"
TERRA = "#C85A32"
TEAL = "#2A7B6F"
INK = "#0F172A"
MUTED = "#64748B"
SPINE = "#475569"
GRID = "#E2E8F0"


# ---------------------------------------------------------------------------
# Crash-safe file writes (stdlib only)
# ---------------------------------------------------------------------------
def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes via a sibling temp file, fsync, then atomic replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text via a sibling temp file, fsync, then atomic replace."""
    atomic_write_bytes(path, text.encode("utf-8"))


def csv_text(rows: list[dict[str, Any]], fieldnames: list[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: ("" if row.get(key) is None else row.get(key)) for key in fieldnames})
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Host / provenance helpers
# ---------------------------------------------------------------------------
def _run_quiet(command: list[str]) -> str | None:
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _windows_registry_cpu() -> str | None:
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            return str(value).strip() or None
    except Exception:
        return None


def cpu_model() -> str:
    if sys.platform.startswith("win"):
        name = _windows_registry_cpu()
        if name:
            return name
    if sys.platform == "darwin":
        name = _run_quiet(["sysctl", "-n", "machdep.cpu.brand_string"])
        if name:
            return name
    if sys.platform.startswith("linux"):
        try:
            text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def _physical_cores_linux() -> int | None:
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    pairs: set[tuple[str, str]] = set()
    physical: str | None = None
    core: str | None = None
    for line in text.splitlines():
        if not line.strip():
            if physical is not None and core is not None:
                pairs.add((physical, core))
            physical = core = None
            continue
        if line.startswith("physical id"):
            physical = line.split(":", 1)[1].strip()
        elif line.startswith("core id"):
            core = line.split(":", 1)[1].strip()
    if physical is not None and core is not None:
        pairs.add((physical, core))
    return len(pairs) or None


def _physical_cores_windows() -> int | None:
    try:
        kernel32 = ctypes.windll.kernel32
        relation_processor_core = 0
        length = ctypes.c_ulong(0)
        kernel32.GetLogicalProcessorInformationEx(
            relation_processor_core, None, ctypes.byref(length)
        )
        if length.value == 0:
            return None
        buffer = ctypes.create_string_buffer(length.value)
        ok = kernel32.GetLogicalProcessorInformationEx(
            relation_processor_core, buffer, ctypes.byref(length)
        )
        if not ok:
            return None
        raw = bytes(buffer)
        count = 0
        offset = 0
        while offset + 8 <= len(raw):
            relationship = int.from_bytes(raw[offset : offset + 4], "little")
            size = int.from_bytes(raw[offset + 4 : offset + 8], "little")
            if size <= 0:
                break
            if relationship == relation_processor_core:
                count += 1
            offset += size
        return count or None
    except Exception:
        return None


def physical_cores() -> int | None:
    if sys.platform.startswith("linux"):
        return _physical_cores_linux()
    if sys.platform == "darwin":
        out = _run_quiet(["sysctl", "-n", "hw.physicalcpu"])
        return int(out) if out and out.isdigit() else None
    if sys.platform.startswith("win"):
        return _physical_cores_windows()
    return None


def rustc_version() -> str:
    candidates = ["rustc"]
    cargo_bin = Path.home() / ".cargo" / "bin"
    candidates.append(str(cargo_bin / ("rustc.exe" if os.name == "nt" else "rustc")))
    for candidate in candidates:
        out = _run_quiet([candidate, "--version"])
        if out:
            return out
    return "unavailable"


def git_commit() -> str:
    return _run_quiet(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]) or "unknown"


def code_pin(config_path: Path | None) -> dict[str, str]:
    """SHA-256 of the source, lockfile, and config files that define this run."""
    study = REPO_ROOT / "selective_evaluation" / "delayed_feedback_calibration"
    native = REPO_ROOT / "native" / "delayed_feedback_rust"
    files: list[Path] = [
        study / "src" / "delayed_feedback_calibration" / "estimators.py",
        study / "src" / "delayed_feedback_calibration" / "native_bridge.py",
        study / "configs" / "full.yaml",
        native / "Cargo.toml",
        native / "Cargo.lock",
        REPO_ROOT / "benchmarks" / "run_native_benchmark.py",
    ]
    files.extend(sorted((native / "src").rglob("*.rs")))
    if config_path is not None:
        files.append(config_path)
    pin: dict[str, str] = {}
    for path in files:
        try:
            rel = path.resolve().relative_to(REPO_ROOT).as_posix()
        except (ValueError, OSError):
            continue
        if path.is_file():
            pin[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pin


def _sanitize_arg(value: str) -> str:
    candidate = Path(value)
    if candidate.is_absolute():
        try:
            return candidate.resolve().relative_to(REPO_ROOT).as_posix()
        except (ValueError, OSError):
            return f"<external>/{candidate.name}"
    return value.replace("\\", "/")


def command_line() -> str:
    try:
        script = Path(__file__).resolve().relative_to(REPO_ROOT).as_posix()
    except (ValueError, OSError):
        script = f"<external>/{Path(__file__).name}"
    return "python " + " ".join([script, *(_sanitize_arg(arg) for arg in sys.argv[1:])])


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def median_iqr(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    median = float(np.median(array))
    q1, q3 = np.percentile(array, [25.0, 75.0])
    return median, float(q3 - q1)


def _relativize(path_text: str | None, default: Path) -> Path:
    if path_text is None:
        return default
    candidate = Path(path_text)
    if not candidate.is_absolute() and not candidate.exists() and (REPO_ROOT / candidate).exists():
        return REPO_ROOT / candidate
    return candidate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="Study YAML config (default: study configs/full.yaml)")
    parser.add_argument("--output", default=None, help="Output directory (default: benchmarks/results)")
    parser.add_argument("--smoke", action="store_true", help="Small smoke workload (R=500, 2 delay levels)")
    parser.add_argument("--replications", type=int, default=None, help="Replications per delay level")
    parser.add_argument("--delays", default=None, help="Comma-separated delay levels")
    parser.add_argument("--threads", default=None, help="Comma-separated thread counts (1..64)")
    parser.add_argument("--repetitions", type=int, default=None, help="Timed repetitions per thread count")
    parser.add_argument("--python-reps", type=int, default=None, help="Replications timed for Python estimators")
    parser.add_argument("--python-full-reps", type=int, default=None, help="Replications timed for full simulate_replication")
    parser.add_argument("--warmup-reps", type=int, default=64, help="Warmup replications for the Rust kernel")
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Benchmark core
# ---------------------------------------------------------------------------
def run_level(
    config: dict[str, Any],
    native: Any,
    delay: float,
    delay_index: int,
    *,
    replications: int,
    python_reps: int,
    python_full_reps: int,
    threads_list: list[int],
    repetitions: int,
    warmup_reps: int,
) -> dict[str, Any]:
    """Draw one delay level once and time every phase on those inputs."""
    delay_label = f"{delay:.4g}"
    base_seed = int(config["seed"])
    population = int(config["population"])
    horizon = float(config["horizon"])
    n_bins = int(config["n_bins"])

    buffers = {key: np.empty((replications, population), dtype=dtype) for key, dtype in BUFFER_DTYPES.items()}
    raw_rows: list[dict[str, Any]] = []

    started = time.perf_counter()
    for rep in range(replications):
        row = draw_replication_inputs(config, delay, base_seed + 10_000 * delay_index + rep)
        buffers["z"][rep] = row["z"]
        buffers["channel"][rep] = row["channel"]
        buffers["selected"][rep] = row["selected"]
        buffers["observed_time"][rep] = row["observed_time"]
        buffers["observed_event"][rep] = row["observed_event"] > 0.5
    draw_s = time.perf_counter() - started
    raw_rows.append({
        "delay": delay_label, "engine": "numpy_draws", "threads": None,
        "repetition": 0, "measured_reps": replications, "seconds": draw_s, "phase": "timed",
    })

    subset_rows = [
        {key: buffers[key][rep] for key in ARRAY_KEYS}
        for rep in range(python_reps)
    ]

    # Python reference estimators on the measured subset.
    nb.reference_batch(subset_rows[: min(3, python_reps)], config)
    started = time.perf_counter()
    py_est, py_se = nb.reference_batch(subset_rows, config)
    py_s = time.perf_counter() - started
    raw_rows.append({
        "delay": delay_label, "engine": "python_estimator", "threads": None,
        "repetition": 0, "measured_reps": python_reps, "seconds": py_s, "phase": "timed",
    })

    # Parity on the exact same subset rows.
    rust_subset = min(threads_list)
    rs_est, rs_se = nb.run_native_batch(subset_rows, config, threads=rust_subset)
    parity_rows: list[dict[str, Any]] = []
    for j, method in enumerate(METHODS):
        parity_rows.append({
            "delay": delay_label, "method": method, "parameter": "estimate",
            "n_replications": python_reps,
            "max_abs_error": float(np.max(np.abs(py_est[:, j] - rs_est[:, j]))),
        })
        parity_rows.append({
            "delay": delay_label, "method": method, "parameter": "se",
            "n_replications": python_reps,
            "max_abs_error": float(np.max(np.abs(py_se[:, j] - rs_se[:, j]))),
        })

    # Full Python reference path (draws + true_theta + estimators) on a smaller subset.
    for rep in range(min(2, python_full_reps)):
        simulate_replication(config, delay, base_seed + 10_000 * delay_index + rep)
    started = time.perf_counter()
    for rep in range(python_full_reps):
        simulate_replication(config, delay, base_seed + 10_000 * delay_index + rep)
    full_s = time.perf_counter() - started
    raw_rows.append({
        "delay": delay_label, "engine": "python_full_simulate", "threads": None,
        "repetition": 0, "measured_reps": python_full_reps, "seconds": full_s, "phase": "timed",
    })

    # Rust kernel over the full grid at each thread count.
    rust_timings: dict[int, list[float]] = {}
    output_hashes: dict[int, str] = {}
    warmup_rows = subset_rows[: min(len(subset_rows), warmup_reps)]
    for threads in threads_list:
        started = time.perf_counter()
        nb.run_native_batch(warmup_rows, config, threads=threads)
        warm_elapsed = time.perf_counter() - started
        raw_rows.append({
            "delay": delay_label, "engine": "rust", "threads": threads,
            "repetition": 0, "measured_reps": len(warmup_rows), "seconds": warm_elapsed, "phase": "warmup",
        })
        timed: list[float] = []
        for repetition in range(repetitions):
            started = time.perf_counter()
            est, se = native.run_replications(
                buffers["z"], buffers["channel"], buffers["selected"],
                buffers["observed_time"], buffers["observed_event"],
                horizon, n_bins, threads=threads,
            )
            elapsed = time.perf_counter() - started
            timed.append(elapsed)
            raw_rows.append({
                "delay": delay_label, "engine": "rust", "threads": threads,
                "repetition": repetition, "measured_reps": replications, "seconds": elapsed, "phase": "timed",
            })
            if repetition == 0:
                output_hashes[threads] = hashlib.sha256(est.tobytes() + se.tobytes()).hexdigest()
        if len(set(output_hashes.values())) != 1:
            raise RuntimeError(f"Rust outputs differ across thread counts at delay {delay_label}")
        rust_timings[threads] = timed

    del buffers, subset_rows
    return {
        "delay": float(delay),
        "delay_label": delay_label,
        "replications": replications,
        "python_reps": python_reps,
        "python_full_reps": python_full_reps,
        "draw_s": draw_s,
        "python_estimator_s": py_s,
        "python_full_s": full_s,
        "rust_timings": rust_timings,
        "parity_rows": parity_rows,
        "raw_rows": raw_rows,
        "output_hash": output_hashes[threads_list[0]],
    }


def build_summary_rows(
    level: dict[str, Any],
    threads_list: list[int],
    repetitions: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Per-delay and pooled summary rows for one completed delay level."""
    replications = int(level["replications"])
    python_reps = int(level["python_reps"])
    full_reps = int(level["python_full_reps"])
    delay = level["delay"]

    py_thr = python_reps / level["python_estimator_s"]
    full_thr = full_reps / level["python_full_s"]
    entries: list[dict[str, Any]] = [
        {
            "engine": "numpy_draws", "threads": None, "measured_reps": replications, "repetitions": 1,
            "median_s": level["draw_s"], "iqr_s": 0.0, "throughput_reps_per_s": replications / level["draw_s"],
        },
        {
            "engine": "python_estimator", "threads": None, "measured_reps": python_reps, "repetitions": 1,
            "median_s": level["python_estimator_s"], "iqr_s": 0.0,
            "throughput_reps_per_s": python_reps / level["python_estimator_s"],
        },
        {
            "engine": "python_full_simulate", "threads": None, "measured_reps": full_reps, "repetitions": 1,
            "median_s": level["python_full_s"], "iqr_s": 0.0,
            "throughput_reps_per_s": full_reps / level["python_full_s"],
        },
    ]
    for threads in threads_list:
        median_s, iqr_s = median_iqr(level["rust_timings"][threads])
        entries.append({
            "engine": "rust", "threads": threads, "measured_reps": replications, "repetitions": repetitions,
            "median_s": median_s, "iqr_s": iqr_s, "throughput_reps_per_s": replications / median_s,
        })
    rows: list[dict[str, Any]] = []
    for entry in entries:
        throughput = entry["throughput_reps_per_s"]
        rows.append({
            "delay": delay,
            **entry,
            "speedup_vs_python_estimator": throughput / py_thr,
            "speedup_vs_full_python": throughput / full_thr,
        })
    parity_rows = [{**row, "n_replications": int(row["n_replications"])} for row in level["parity_rows"]]
    return rows, parity_rows


def build_pooled_rows(
    levels: list[dict[str, Any]],
    threads_list: list[int],
    repetitions: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pooled rows: time totals over all delay levels, throughput per second."""
    n_levels = len(levels)
    replications = int(levels[0]["replications"])
    python_reps = int(levels[0]["python_reps"])
    full_reps = int(levels[0]["python_full_reps"])
    total_reps = replications * n_levels
    total_py_reps = python_reps * n_levels
    total_full_reps = full_reps * n_levels

    draw_s = sum(level["draw_s"] for level in levels)
    py_s = sum(level["python_estimator_s"] for level in levels)
    full_s = sum(level["python_full_s"] for level in levels)
    py_thr = total_py_reps / py_s
    full_thr = total_full_reps / full_s

    entries: list[dict[str, Any]] = [
        {
            "engine": "numpy_draws", "threads": None, "measured_reps": total_reps, "repetitions": 1,
            "median_s": draw_s, "iqr_s": 0.0, "throughput_reps_per_s": total_reps / draw_s,
        },
        {
            "engine": "python_estimator", "threads": None, "measured_reps": total_py_reps, "repetitions": 1,
            "median_s": py_s, "iqr_s": 0.0, "throughput_reps_per_s": py_thr,
        },
        {
            "engine": "python_full_simulate", "threads": None, "measured_reps": total_full_reps, "repetitions": 1,
            "median_s": full_s, "iqr_s": 0.0, "throughput_reps_per_s": full_thr,
        },
    ]
    for threads in threads_list:
        totals = [
            sum(level["rust_timings"][threads][rep] for level in levels)
            for rep in range(repetitions)
        ]
        median_s, iqr_s = median_iqr(totals)
        entries.append({
            "engine": "rust", "threads": threads, "measured_reps": total_reps, "repetitions": repetitions,
            "median_s": median_s, "iqr_s": iqr_s, "throughput_reps_per_s": total_reps / median_s,
        })
    rows: list[dict[str, Any]] = []
    for entry in entries:
        throughput = entry["throughput_reps_per_s"]
        rows.append({
            "delay": "pooled",
            **entry,
            "speedup_vs_python_estimator": throughput / py_thr,
            "speedup_vs_full_python": throughput / full_thr,
        })
    parity_rows: list[dict[str, Any]] = []
    for method in METHODS:
        for parameter in ("estimate", "se"):
            matching = [
                row for row in (r for level in levels for r in level["parity_rows"])
                if row["method"] == method and row["parameter"] == parameter
            ]
            parity_rows.append({
                "delay": "pooled", "method": method, "parameter": parameter,
                "n_replications": sum(int(row["n_replications"]) for row in matching),
                "max_abs_error": max(float(row["max_abs_error"]) for row in matching),
            })
    return rows, parity_rows


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _apply_style() -> None:
    plt.rcParams.update({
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
    })


def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def _figure_bytes(fig: plt.Figure) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=240, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
    plt.close(fig)
    return buffer.getvalue()


def _pooled(summary_rows: list[dict[str, Any]], engine: str, threads: int | None = None) -> dict[str, Any]:
    for row in summary_rows:
        if row["delay"] == "pooled" and row["engine"] == engine and (threads is None or row["threads"] == threads):
            return row
    raise KeyError((engine, threads))


def plot_speedup(summary_rows: list[dict[str, Any]]) -> bytes:
    _apply_style()
    rust_rows = sorted(
        (row for row in summary_rows if row["delay"] == "pooled" and row["engine"] == "rust"),
        key=lambda row: row["threads"],
    )
    py_row = _pooled(summary_rows, "python_estimator")
    full_row = _pooled(summary_rows, "python_full_simulate")
    py_thr = py_row["throughput_reps_per_s"]
    full_thr = full_row["throughput_reps_per_s"]

    labels = [str(row["threads"]) for row in rust_rows]
    x = np.arange(len(rust_rows), dtype=np.float64)
    throughput = np.array([row["throughput_reps_per_s"] for row in rust_rows])
    median_s = np.array([row["median_s"] for row in rust_rows])
    iqr_s = np.array([row["iqr_s"] for row in rust_rows])
    reps = np.array([row["measured_reps"] for row in rust_rows], dtype=np.float64)
    speedups = np.array([row["speedup_vs_python_estimator"] for row in rust_rows])
    t_low = np.maximum(median_s - iqr_s / 2.0, median_s * 0.5)
    t_high = median_s + iqr_s / 2.0
    yerr = np.vstack([throughput - reps / t_high, reps / t_low - throughput])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.6, 4.3), facecolor="#FFFFFF", gridspec_kw={"width_ratios": [1.45, 1.0]}
    )
    _style_axis(ax1)
    _style_axis(ax2)

    ax1.bar(x, throughput, width=0.58, color=NAVY, zorder=3, label="Rust kernel (median)")
    ax1.errorbar(x, throughput, yerr=yerr, fmt="none", ecolor=INK, elinewidth=1.1, capsize=4, zorder=4)
    ax1.set_yscale("log")
    ax1.set_xticks(x, labels)
    ax1.set_xlim(-0.6, len(x) - 0.4)
    ax1.set_xlabel("Worker threads (Rayon pool)")
    ax1.set_ylabel("Estimator throughput (replications / s, log scale)")
    ax1.set_title("Estimator throughput by thread count", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    ax1.axhline(py_thr, color=TERRA, linestyle="--", linewidth=1.3, zorder=2)
    ax1.axhline(full_thr, color=TEAL, linestyle=":", linewidth=1.4, zorder=2)
    legend_handles = [
        Patch(facecolor=NAVY),
        Line2D([0], [0], color=TERRA, linestyle="--", linewidth=1.3),
        Line2D([0], [0], color=TEAL, linestyle=":", linewidth=1.4),
    ]
    legend_labels = [
        "Rust kernel (median, IQR)",
        f"Python estimators only: {py_thr:,.1f}/s",
        f"Full Python simulate_replication: {full_thr:,.1f}/s",
    ]
    ax1.legend(legend_handles, legend_labels, loc="upper left", frameon=False, fontsize=8.0)
    for xi, value, row in zip(x, throughput, rust_rows):
        ax1.text(
            xi, value * 1.14, f"x{row['speedup_vs_python_estimator']:.0f}",
            ha="center", va="bottom", fontsize=8.3, color=INK, fontweight="bold",
        )
    ymin = max(min(throughput.min(), full_thr) / 2.2, 1e-3)
    ymax = throughput.max() * 4.5
    ax1.set_ylim(ymin, ymax)

    ax2.bar(x, speedups, width=0.58, color=TEAL, zorder=3)
    ax2.set_xticks(x, labels)
    ax2.set_xlim(-0.6, len(x) - 0.4)
    ax2.set_xlabel("Worker threads (Rayon pool)")
    ax2.set_ylabel("Throughput ratio vs Python estimators")
    ax2.set_title("Estimator-stage speedup", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    ax2.set_ylim(0.0, speedups.max() * 1.22)
    for xi, value in zip(x, speedups):
        ax2.text(xi, value * 1.03, f"x{value:.0f}", ha="center", va="bottom", fontsize=8.3, color=INK, fontweight="bold")

    fig.tight_layout(w_pad=1.6)
    return _figure_bytes(fig)


def plot_parity_scaling(summary_rows: list[dict[str, Any]], parity_rows: list[dict[str, Any]]) -> bytes:
    _apply_style()
    pooled = [row for row in parity_rows if row["delay"] == "pooled"]
    methods = list(METHODS)
    floor = 1e-17
    est_err = [
        max(float(row["max_abs_error"]) for row in pooled if row["method"] == m and row["parameter"] == "estimate")
        for m in methods
    ]
    se_err = [
        max(float(row["max_abs_error"]) for row in pooled if row["method"] == m and row["parameter"] == "se")
        for m in methods
    ]

    rust_rows = sorted(
        (row for row in summary_rows if row["delay"] == "pooled" and row["engine"] == "rust"),
        key=lambda row: row["threads"],
    )
    threads = np.array([row["threads"] for row in rust_rows], dtype=np.float64)
    throughput = np.array([row["throughput_reps_per_s"] for row in rust_rows])
    speedup = throughput / throughput[0]
    efficiency = speedup / threads

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4), facecolor="#FFFFFF")
    _style_axis(ax1)
    _style_axis(ax2)

    y = np.arange(len(methods), dtype=np.float64)
    height = 0.36
    ax1.barh(y + height / 2, np.maximum(est_err, floor), height, color=NAVY, zorder=3, label="Estimate")
    ax1.barh(y - height / 2, np.maximum(se_err, floor), height, color=TEAL, zorder=3, label="Standard error")
    ax1.axvline(PARITY_TOLERANCE, color=TERRA, linestyle="--", linewidth=1.25, zorder=4)
    ax1.text(
        PARITY_TOLERANCE * 0.72, -0.44, "parity tolerance 1e-12",
        ha="right", va="top", fontsize=8.0, color=TERRA,
    )
    for yi, ev, sv in zip(y, est_err, se_err):
        if ev == 0.0 and sv == 0.0:
            ax1.text(floor * 3.2, yi, "both exact (0)", ha="left", va="center", fontsize=7.8, color=INK)
            continue
        for offset, value in ((height / 2, ev), (-height / 2, sv)):
            label = "0 (exact)" if value == 0.0 else f"{value:.2e}"
            ax1.text(max(value, floor) * 2.0, yi + offset, label, ha="left", va="center", fontsize=7.6, color=INK)
    ax1.set_xscale("log")
    ax1.set_xlim(1e-18, 1e-9)
    ax1.set_ylim(len(methods) - 0.45, -0.55)
    ax1.set_yticks(y, [m.capitalize() for m in methods])
    ax1.grid(False, axis="y")
    ax1.grid(True, axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax1.set_xlabel("Max |Rust - Python| on identical draws (log scale)")
    ax1.set_ylabel("Estimator")
    ax1.set_title("Pointwise parity with Python reference", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", frameon=False, fontsize=8.2)

    line_speedup, = ax2.plot(
        threads, speedup, color=NAVY, marker="o", linewidth=2.0, markersize=5.5, label="Speedup vs 1 thread", zorder=4
    )
    line_ideal, = ax2.plot(
        threads, threads, color=MUTED, linestyle="--", linewidth=1.0, label="Ideal linear", zorder=2
    )
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(threads, [str(int(t)) for t in threads])
    ax2.minorticks_off()
    ax2.set_xlabel("Worker threads (Rayon pool)")
    ax2.set_ylabel("Speedup vs 1 thread")
    ax2.set_title("Parallel scaling (pooled estimator stage)", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    ax2.set_ylim(0.0, max(threads.max(), speedup.max()) * 1.12)

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    line_eff, = ax2b.plot(
        threads, efficiency, color=TEAL, marker="s", linestyle="-.", linewidth=1.7, markersize=4.8,
        label="Efficiency (speedup / threads)", zorder=3,
    )
    ax2b.set_ylim(0.0, 1.12)
    ax2b.set_ylabel("Parallel efficiency", color=TEAL)
    ax2b.tick_params(axis="y", colors=TEAL)
    for spine in ("left", "bottom", "right"):
        ax2b.spines[spine].set_visible(False)
    ax2b.grid(False)

    handles = [line_speedup, line_ideal, line_eff]
    ax2.legend(handles, [h.get_label() for h in handles], loc="lower right", frameon=False, fontsize=8.0)

    fig.tight_layout(w_pad=2.4)
    return _figure_bytes(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    defaults = SMOKE_DEFAULTS if args.smoke else FULL_DEFAULTS
    config_path = _relativize(args.config, DEFAULT_CONFIG)
    output_dir = _relativize(args.output, DEFAULT_OUTPUT)
    config = load_config(config_path)
    native = nb.load_native()

    delays = (
        [float(value) for value in args.delays.split(",") if value.strip()]
        if args.delays is not None
        else list(defaults["delays"])
    )
    threads_list = (
        [int(value) for value in args.threads.split(",") if value.strip()]
        if args.threads is not None
        else list(defaults["threads"])
    )
    threads_list = sorted(set(threads_list))
    replications = int(args.replications if args.replications is not None else defaults["replications"])
    repetitions = int(args.repetitions if args.repetitions is not None else defaults["repetitions"])
    python_reps = int(args.python_reps if args.python_reps is not None else defaults["python_reps"])
    python_full_reps = int(
        args.python_full_reps if args.python_full_reps is not None else defaults["python_full_reps"]
    )
    warmup_reps = int(args.warmup_reps)

    if replications < 1 or repetitions < 1 or warmup_reps < 1:
        raise ValueError("replications, repetitions, and warmup-reps must be at least 1")
    if not 1 <= python_full_reps <= python_reps <= replications:
        raise ValueError("require 1 <= python-full-reps <= python-reps <= replications")
    if not delays:
        raise ValueError("at least one delay level is required")
    if not threads_list or any(t < 1 or t > 64 for t in threads_list):
        raise ValueError("threads must be integers between 1 and 64")

    started_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    theta = float(true_theta(config))
    print(f"Native benchmark ({'smoke' if args.smoke else 'full'}): delays={delays}, R={replications}, "
          f"threads={threads_list}, repetitions={repetitions}, python_reps={python_reps}, "
          f"python_full_reps={python_full_reps}, theta_true={theta:.6f}")

    levels: list[dict[str, Any]] = []
    all_summary: list[dict[str, Any]] = []
    all_parity: list[dict[str, Any]] = []
    all_raw: list[dict[str, Any]] = []
    output_hashes: dict[str, str] = {}

    for k, delay in enumerate(delays):
        level = run_level(
            config,
            native,
            float(delay),
            k,
            replications=replications,
            python_reps=python_reps,
            python_full_reps=python_full_reps,
            threads_list=threads_list,
            repetitions=repetitions,
            warmup_reps=warmup_reps,
        )
        levels.append(level)
        summary_rows, parity_rows = build_summary_rows(level, threads_list, repetitions)
        all_summary.extend(summary_rows)
        all_parity.extend(parity_rows)
        all_raw.extend(level["raw_rows"])
        output_hashes[level["delay_label"]] = level["output_hash"]
        rust_bits = ", ".join(
            f"t={t}: {level['rust_timings'][t][0]:.4f}s" for t in threads_list
        )
        max_parity = max(float(row["max_abs_error"]) for row in level["parity_rows"])
        print(
            f"  delay {delay:>5}: draw={level['draw_s']:.3f}s | py_est({python_reps})={level['python_estimator_s']:.3f}s"
            f" | py_full({python_full_reps})={level['python_full_s']:.3f}s | rust {rust_bits} |"
            f" max parity err={max_parity:.2e}"
        )

    pooled_summary, pooled_parity = build_pooled_rows(levels, threads_list, repetitions)
    all_summary.extend(pooled_summary)
    all_parity.extend(pooled_parity)

    summary_fields = [
        "delay", "engine", "threads", "measured_reps", "repetitions", "median_s", "iqr_s",
        "throughput_reps_per_s", "speedup_vs_python_estimator", "speedup_vs_full_python",
    ]
    raw_fields = ["delay", "engine", "threads", "repetition", "measured_reps", "seconds", "phase"]
    parity_fields = ["delay", "method", "parameter", "n_replications", "max_abs_error"]

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_name = "native_benchmark_summary.csv"
    raw_name = "native_benchmark_raw_timings.csv"
    parity_name = "native_benchmark_parity.csv"
    manifest_name = "manifest.json"
    speedup_name = "rust_speedup.png"
    parity_fig_name = "rust_parity_and_scaling.png"

    atomic_write_text(output_dir / summary_name, csv_text(all_summary, summary_fields))
    atomic_write_text(output_dir / raw_name, csv_text(all_raw, raw_fields))
    atomic_write_text(output_dir / parity_name, csv_text(all_parity, parity_fields))
    atomic_write_bytes(output_dir / speedup_name, plot_speedup(all_summary))
    atomic_write_bytes(output_dir / parity_fig_name, plot_parity_scaling(all_summary, all_parity))

    max_parity = max(float(row["max_abs_error"]) for row in pooled_parity)
    manifest = {
        "schema": "assay-native-benchmark-manifest/v1",
        "timestamp_utc": started_utc,
        "finished_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": command_line(),
        "git_commit": git_commit(),
        "smoke": bool(args.smoke),
        "host": {
            "cpu_model": cpu_model(),
            "physical_cores": physical_cores(),
            "logical_cores": os.cpu_count(),
            "os": platform.platform(),
            "system": platform.system(),
            "machine": platform.machine(),
        },
        "runtime": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "assay_delayed_rust": native.__version__,
            "rustc": rustc_version(),
        },
        "seed": int(config["seed"]),
        "workload": {
            "delay_values": [float(d) for d in delays],
            "replications": replications,
            "population": int(config["population"]),
            "horizon": float(config["horizon"]),
            "n_bins": int(config["n_bins"]),
            "threads": threads_list,
            "timed_repetitions": repetitions,
            "warmup_reps": warmup_reps,
            "python_estimator_reps": python_reps,
            "python_full_reps": python_full_reps,
            "seed_rule": "seed + 10000 * delay_index + rep",
        },
        "config_snapshot": {
            key: config[key] for key in ("population", "horizon", "n_bins", "channels", "risk_slope", "seed")
        },
        "parity_tolerance": PARITY_TOLERANCE,
        "max_abs_parity_error": max_parity,
        "thread_invariant": True,
        "rust_output_sha256_by_delay": output_hashes,
        "code_pin": code_pin(config_path),
        "outputs": sorted([summary_name, raw_name, parity_name, manifest_name, speedup_name, parity_fig_name]),
    }
    atomic_write_text(output_dir / manifest_name, json.dumps(manifest, indent=2) + "\n")

    pooled_rust = {row["threads"]: row for row in pooled_summary if row["engine"] == "rust"}
    py_thr = _pooled(all_summary, "python_estimator")["throughput_reps_per_s"]
    full_thr = _pooled(all_summary, "python_full_simulate")["throughput_reps_per_s"]
    print(f"Pooled: python_estimator={py_thr:.2f} reps/s | python_full_simulate={full_thr:.2f} reps/s | "
          f"max parity error={max_parity:.3e}")
    for threads in threads_list:
        row = pooled_rust[threads]
        print(
            f"  threads={threads:>2}: median={row['median_s']:.4f}s iqr={row['iqr_s']:.4f}s "
            f"throughput={row['throughput_reps_per_s']:.1f} reps/s "
            f"speedup_vs_py_estimator={row['speedup_vs_python_estimator']:.1f}x "
            f"speedup_vs_full_python={row['speedup_vs_full_python']:.1f}x"
        )
    print(f"Wrote benchmark outputs to: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
