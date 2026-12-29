"""Matched-scope end-to-end benchmark for the native Rust engine.

Every headline number compares full end-to-end draw + estimate work on the
exact same number of replications per delay level and trial, with no subsets
and no extrapolation:

* ``python_full`` - Python ``draw_replication_inputs`` followed by
  ``estimate_from_inputs`` (all four estimators and their standard errors) for
  all ``R`` replications of every delay level. The deterministic shared
  analytic truth ``true_theta(config)`` is computed once before timing (the
  study's ``simulate_replication`` recomputes that same constant per call, so
  it is excluded from both engines' timed region).
* ``rust_native_e2e`` - fused native Philox4x32-10 draw plus all four Rust
  estimators and standard errors in Rayon with reusable scratch buffers, on
  exactly the same ``R`` replications per level for every thread count.

Secondary diagnostics (``stage = "estimator_only_on_numpy_draws"``) time
NumPy draws alone and the pre-drawn ``from_arrays`` Rust estimator kernel;
they are clearly separated and never used in headline end-to-end speedups.

Two verification tiers are recorded separately: pointwise ``< 1e-12`` parity
on identical pre-drawn NumPy arrays (``native_benchmark_parity.csv``), and
statistical equivalence between the native Philox engine and the Python DGP
(``native_statistical_equivalence.csv``), plus exact thread-count invariance of
the native e2e outputs and receipts.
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
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
STUDY_SRC = REPO_ROOT / "selective_evaluation" / "delayed_feedback_calibration" / "src"
if STUDY_SRC.is_dir() and str(STUDY_SRC) not in sys.path:
    sys.path.insert(0, str(STUDY_SRC))

from delayed_feedback_calibration import native_bridge as nb  # noqa: E402
from delayed_feedback_calibration.config import load_config  # noqa: E402
from delayed_feedback_calibration.estimators import (  # noqa: E402
    METHODS,
    draw_replication_inputs,
    estimate_from_inputs,
    simulate_replication,
    true_theta,
)

DEFAULT_CONFIG = (
    REPO_ROOT / "selective_evaluation" / "delayed_feedback_calibration" / "configs" / "full.yaml"
)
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
STAGE_E2E = "end_to_end"
STAGE_DIAGNOSTIC = "estimator_only_on_numpy_draws"

FULL_DEFAULTS: dict[str, Any] = {
    "replications": 2_000,
    "delays": [0.0, 0.25, 0.5, 0.75],
    "threads": [1, 2, 4, 8, 16],
    "repetitions": 5,
    "python_repetitions": 3,
    "parity_reps": 500,
    "parity_delays": [0.0, 0.15, 0.3, 0.45, 0.6, 0.75],
    "diagnostic_threads": [1, 16],
    "warmup_reps": 8,
}
SMOKE_DEFAULTS: dict[str, Any] = {
    "replications": 200,
    "delays": [0.0, 0.5],
    "threads": [1, 2, 4, 8, 16],
    "repetitions": 3,
    "python_repetitions": 2,
    "parity_reps": 20,
    "parity_delays": [0.0, 0.15, 0.3, 0.45, 0.6, 0.75],
    "diagnostic_threads": [1, 16],
    "warmup_reps": 4,
}

NAVY = "#1B365D"
TEAL = "#2A7B6F"
TERRA = "#C85A32"
AMBER = "#D49A2A"
INK = "#0F172A"
MUTED = "#64748B"
SPINE = "#475569"
GRID = "#E2E8F0"
DELAY_COLORS = (NAVY, TEAL, TERRA, AMBER)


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
        clean = {}
        for key in fieldnames:
            value = row.get(key)
            clean[key] = "" if value is None else value
        writer.writerow(clean)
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


def ram_gb() -> float | None:
    if sys.platform.startswith("win"):
        try:
            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(float(status.ullTotalPhys) / (1024.0**3), 2)
        except Exception:
            pass
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kib = float(line.split()[1])
                    return round(kib / (1024.0 * 1024.0), 2)
        except (OSError, ValueError, IndexError):
            pass
    if sys.platform == "darwin":
        out = _run_quiet(["sysctl", "-n", "hw.memsize"])
        if out and out.isdigit():
            return round(int(out) / (1024.0**3), 2)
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


def _relativize(path_text: str | None, default: Path) -> Path:
    if path_text is None:
        return default
    candidate = Path(path_text)
    if not candidate.is_absolute() and not candidate.exists() and (REPO_ROOT / candidate).exists():
        return REPO_ROOT / candidate
    return candidate


def _label(delay: float) -> str:
    return f"{float(delay):.4g}"


def _thread_value(threads: int | None) -> str:
    return "" if threads is None else str(int(threads))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default=None, help="Study YAML config (default: full.yaml)")
    parser.add_argument("--output", default=None, help="Output directory (default: benchmarks/results)")
    parser.add_argument("--smoke", action="store_true", help="Small smoke workload (R=200, 2 delay levels)")
    parser.add_argument("--replications", type=int, default=None, help="Replications per delay level")
    parser.add_argument("--delays", default=None, help="Comma-separated delay levels")
    parser.add_argument("--threads", default=None, help="Comma-separated thread counts (1..256)")
    parser.add_argument(
        "--repetitions", type=int, default=None, help="Timed Rust repetitions per delay and thread count"
    )
    parser.add_argument(
        "--python-repetitions",
        type=int,
        default=None,
        help="Timed full Python end-to-end repetitions per delay level",
    )
    parser.add_argument(
        "--parity-reps", type=int, default=None, help="Replications per delay for pointwise parity"
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Timing and statistics
# ---------------------------------------------------------------------------
def median_iqr(values: list[float]) -> tuple[float, float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    median = float(np.median(array))
    q1, q3 = np.percentile(array, [25.0, 75.0])
    return median, float(q3 - q1), float(array.min()), float(array.max())


def _native_e2e_base_kwargs(
    config: dict[str, Any], replications: int, seed: int, threads: int | None
) -> dict[str, Any]:
    channels = config["channels"]
    return {
        "seed": int(seed),
        "population": int(config["population"]),
        "n_replications": int(replications),
        "horizon": float(config["horizon"]),
        "n_bins": int(config["n_bins"]),
        "share0": float(channels[0]["share"]),
        "share1": float(channels[1]["share"]),
        "base_rate0": float(channels[0]["base_rate"]),
        "base_rate1": float(channels[1]["base_rate"]),
        "select_intercept0": float(channels[0]["select_intercept"]),
        "select_intercept1": float(channels[1]["select_intercept"]),
        "select_slope0": float(channels[0]["select_slope"]),
        "select_slope1": float(channels[1]["select_slope"]),
        "risk_slope": float(config["risk_slope"]),
        "threads": None if threads is None else int(threads),
    }


def _output_digest(estimates: np.ndarray, standard_errors: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(estimates, dtype=np.float64).tobytes()
        + np.ascontiguousarray(standard_errors, dtype=np.float64).tobytes()
    ).hexdigest()


def _python_level_trial(
    config: dict[str, Any],
    delay: float,
    delay_index: int,
    replications: int,
    base_seed: int,
    collect: bool,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """Time draw_replication_inputs + estimate_from_inputs for all R reps."""
    est_rows: list[list[float]] | None = [] if collect else None
    se_rows: list[list[float]] | None = [] if collect else None
    last: dict[str, float] | None = None
    started = time.perf_counter()
    for rep in range(replications):
        seed = base_seed + 10_000 * delay_index + rep
        row = draw_replication_inputs(config, delay, seed)
        out = estimate_from_inputs(
            row["channel"],
            row["z"],
            row["selected"],
            row["observed_time"],
            row["observed_event"],
            config,
        )
        last = out
        if est_rows is not None and se_rows is not None:
            est_rows.append([out[f"{method}_est"] for method in METHODS])
            se_rows.append([out[f"{method}_se"] for method in METHODS])
    elapsed = time.perf_counter() - started
    if last is None:
        raise RuntimeError("python trial produced no replications")
    if est_rows is None or se_rows is None:
        return elapsed, None, None
    return elapsed, np.asarray(est_rows, dtype=np.float64), np.asarray(se_rows, dtype=np.float64)


def _record(
    trials: list[dict[str, Any]],
    *,
    stage: str,
    engine: str,
    delay: str,
    threads: int | None,
    trial_index: int,
    measured_reps: int,
    seconds: float,
) -> None:
    trials.append({
        "stage": stage,
        "engine": engine,
        "delay": delay,
        "threads": threads,
        "trial": int(trial_index),
        "measured_reps": int(measured_reps),
        "seconds": float(seconds),
    })


def run_parity_check(
    config: dict[str, Any],
    native: Any,
    parity_delays: list[float],
    parity_reps: int,
    threads: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pointwise parity tier 1: Rust from_arrays vs Python on identical draws."""
    rows: list[dict[str, Any]] = []
    for k, delay in enumerate(parity_delays):
        rows_for_delay = nb.draw_delay_rows(config, delay, k, replications=parity_reps)
        py_est, py_se = nb.reference_batch(rows_for_delay, config)
        rs_est, rs_se = nb.run_native_batch(rows_for_delay, config, threads=threads)
        label = _label(delay)
        for j, method in enumerate(METHODS):
            rows.append({
                "delay": label,
                "method": method,
                "parameter": "estimate",
                "n_replications": parity_reps,
                "max_abs_error": float(np.max(np.abs(py_est[:, j] - rs_est[:, j]))),
            })
            rows.append({
                "delay": label,
                "method": method,
                "parameter": "se",
                "n_replications": parity_reps,
                "max_abs_error": float(np.max(np.abs(py_se[:, j] - rs_se[:, j]))),
            })
    pooled: list[dict[str, Any]] = []
    total_reps = parity_reps * len(parity_delays)
    for method in METHODS:
        for parameter in ("estimate", "se"):
            matching = [
                row
                for row in rows
                if row["method"] == method and row["parameter"] == parameter
            ]
            pooled.append({
                "delay": "pooled",
                "method": method,
                "parameter": parameter,
                "n_replications": total_reps,
                "max_abs_error": max(float(row["max_abs_error"]) for row in matching),
            })
    return rows, pooled


def build_equivalence_rows(
    py_est_by_delay: list[np.ndarray],
    py_se_by_delay: list[np.ndarray],
    native_est_by_delay: list[np.ndarray],
    native_se_by_delay: list[np.ndarray],
    delays: list[float],
    theta: float,
) -> list[dict[str, Any]]:
    """Compute bias/coverage comparison statistics from recorded estimates."""
    rows: list[dict[str, Any]] = []
    for k, delay in enumerate(delays):
        label = _label(delay)
        for j, method in enumerate(METHODS):
            py_est = np.asarray(py_est_by_delay[k][:, j], dtype=np.float64)
            py_se = np.asarray(py_se_by_delay[k][:, j], dtype=np.float64)
            rs_est = np.asarray(native_est_by_delay[k][:, j], dtype=np.float64)
            rs_se = np.asarray(native_se_by_delay[k][:, j], dtype=np.float64)
            n_py, n_rs = len(py_est), len(rs_est)
            py_err = py_est - theta
            rs_err = rs_est - theta
            py_bias = float(py_err.mean())
            rs_bias = float(rs_err.mean())
            py_bias_se = float(py_err.std(ddof=1) / np.sqrt(n_py)) if n_py > 1 else None
            rs_bias_se = float(rs_err.std(ddof=1) / np.sqrt(n_rs)) if n_rs > 1 else None
            py_cov = float(np.mean(np.abs(py_err) <= 1.96 * np.maximum(py_se, 1e-9)))
            rs_cov = float(np.mean(np.abs(rs_err) <= 1.96 * np.maximum(rs_se, 1e-9)))
            py_cov_se = float(np.sqrt(py_cov * (1.0 - py_cov) / n_py)) if n_py > 0 else None
            rs_cov_se = float(np.sqrt(rs_cov * (1.0 - rs_cov) / n_rs)) if n_rs > 0 else None
            bias_diff = rs_bias - py_bias
            if py_bias_se is not None and rs_bias_se is not None:
                bias_diff_se = float(np.sqrt(py_bias_se**2 + rs_bias_se**2))
            else:
                bias_diff_se = None
            bias_diff_z = (
                float(bias_diff / bias_diff_se) if bias_diff_se and bias_diff_se > 0 else None
            )
            cov_diff = rs_cov - py_cov
            if py_cov_se is not None and rs_cov_se is not None:
                cov_diff_se = float(np.sqrt(py_cov_se**2 + rs_cov_se**2))
            else:
                cov_diff_se = None
            cov_diff_z = float(cov_diff / cov_diff_se) if cov_diff_se and cov_diff_se > 0 else None
            rs_bias_z = float(rs_bias / rs_bias_se) if rs_bias_se and rs_bias_se > 0 else None
            py_bias_z = float(py_bias / py_bias_se) if py_bias_se and py_bias_se > 0 else None
            rs_cov_z = (
                float((rs_cov - 0.95) / rs_cov_se) if rs_cov_se and rs_cov_se > 0 else None
            )
            rows.append({
                "delay": label,
                "method": method,
                "python_replications": n_py,
                "native_replications": n_rs,
                "theta_true": float(theta),
                "python_bias": py_bias,
                "python_bias_mc_se": py_bias_se,
                "python_coverage": py_cov,
                "python_coverage_mc_se": py_cov_se,
                "native_bias": rs_bias,
                "native_bias_mc_se": rs_bias_se,
                "native_coverage": rs_cov,
                "native_coverage_mc_se": rs_cov_se,
                "bias_diff": bias_diff,
                "bias_diff_se": bias_diff_se,
                "bias_diff_z": bias_diff_z,
                "coverage_diff": cov_diff,
                "coverage_diff_se": cov_diff_se,
                "coverage_diff_z": cov_diff_z,
                "python_bias_z_vs_truth": py_bias_z,
                "native_bias_z_vs_truth": rs_bias_z,
                "native_coverage_z_vs_0_95": rs_cov_z,
            })
    return rows


def _group_summary_rows(
    trials: list[dict[str, Any]],
    delays: list[float],
    threads_list: list[int],
    diagnostic_threads: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Turn raw trial rows into pooled and per-delay summary rows."""
    grouped: dict[tuple[str, str, str, int | None], list[dict[str, Any]]] = {}
    for row in trials:
        key = (row["stage"], row["engine"], row["delay"], row["threads"])
        grouped.setdefault(key, []).append(row)

    def make_row(key: tuple[str, str, str, int | None], py_ref_median: float | None) -> dict[str, Any]:
        stage, engine, delay, threads = key
        rows = sorted(grouped[key], key=lambda item: item["trial"])
        measured = sorted({int(item["measured_reps"]) for item in rows})
        if len(measured) != 1:
            raise RuntimeError(f"inconsistent measured replications for {key}: {measured}")
        measured_reps = measured[0]
        median, iqr, minimum, maximum = median_iqr([float(item["seconds"]) for item in rows])
        throughput = measured_reps / median if median > 0 else float("inf")
        speedup: float | None = None
        if stage == STAGE_E2E:
            if engine == "python_full":
                speedup = 1.0
            else:
                if py_ref_median is None or median <= 0:
                    raise RuntimeError(f"missing python reference median for {key}")
                speedup = py_ref_median / median
        return {
            "stage": stage,
            "delay": delay,
            "engine": engine,
            "threads": _thread_value(threads),
            "measured_reps_total": measured_reps,
            "timed_trials": len(rows),
            "median_s": median,
            "iqr_s": iqr,
            "min_s": minimum,
            "max_s": maximum,
            "throughput_reps_per_s": throughput,
            "speedup_vs_python_full": speedup,
        }

    pooled_rows: list[dict[str, Any]] = []
    by_delay_rows: list[dict[str, Any]] = []

    # End-to-end pooled rows: Python reference first.
    py_pooled_key = (STAGE_E2E, "python_full", "pooled", None)
    py_pooled_median = median_iqr(
        [float(r["seconds"]) for r in sorted(grouped[py_pooled_key], key=lambda r: r["trial"])]
    )[0]
    pooled_rows.append(make_row(py_pooled_key, py_pooled_median))
    for threads in threads_list:
        key = (STAGE_E2E, "rust_native_e2e", "pooled", threads)
        pooled_rows.append(make_row(key, py_pooled_median))

    # Diagnostic pooled rows separated by stage.
    pooled_rows.append(make_row((STAGE_DIAGNOSTIC, "numpy_draws", "pooled", None), None))
    for threads in diagnostic_threads:
        pooled_rows.append(make_row((STAGE_DIAGNOSTIC, "rust_from_arrays", "pooled", threads), None))

    # Per-delay rows ordered by delay level.
    for delay in delays:
        label = _label(delay)
        py_key = (STAGE_E2E, "python_full", label, None)
        py_median = median_iqr(
            [float(r["seconds"]) for r in sorted(grouped[py_key], key=lambda r: r["trial"])]
        )[0]
        row = make_row(py_key, py_median)
        row["delay"] = label
        by_delay_rows.append(row)
        for threads in threads_list:
            row = make_row((STAGE_E2E, "rust_native_e2e", label, threads), py_median)
            row["delay"] = label
            by_delay_rows.append(row)
        row = make_row((STAGE_DIAGNOSTIC, "numpy_draws", label, None), None)
        row["delay"] = label
        by_delay_rows.append(row)
        for threads in diagnostic_threads:
            row = make_row((STAGE_DIAGNOSTIC, "rust_from_arrays", label, threads), None)
            row["delay"] = label
            by_delay_rows.append(row)

    return pooled_rows, by_delay_rows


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


def _pooled_row(
    summary_rows: list[dict[str, Any]], stage: str, engine: str, threads: int | None = None
) -> dict[str, Any]:
    for row in summary_rows:
        if (
            row["stage"] == stage
            and row["engine"] == engine
            and (threads is None or str(row["threads"]) == str(threads))
        ):
            return row
    raise KeyError((stage, engine, threads))


def _scope_subtitle(meta: dict[str, Any]) -> str:
    total = meta["replications"] * len(meta["delays"])
    return (
        f"n = {meta['population']:,}; R = {meta['replications']:,}/level x {len(meta['delays'])} "
        f"delay levels = {total:,} replications measured per engine per trial (no subset extrapolation); "
        f"{meta['python_repetitions']} Python trials, {meta['rust_repetitions']} Rust trials per level."
    )


def plot_end_to_end_speedup(summary_rows: list[dict[str, Any]], meta: dict[str, Any]) -> bytes:
    _apply_style()
    py_row = _pooled_row(summary_rows, STAGE_E2E, "python_full")
    py_median = float(py_row["median_s"])
    rust_rows = sorted(
        (row for row in summary_rows if row["stage"] == STAGE_E2E and row["engine"] == "rust_native_e2e"),
        key=lambda row: int(row["threads"]),
    )
    labels = [str(row["threads"]) for row in rust_rows]
    x = np.arange(len(rust_rows), dtype=np.float64)
    speedup = np.array([float(row["speedup_vs_python_full"]) for row in rust_rows])
    low = np.array([py_median / float(row["max_s"]) for row in rust_rows])
    high = np.array([py_median / float(row["min_s"]) for row in rust_rows])
    yerr = np.vstack([np.maximum(speedup - low, 0.0), np.maximum(high - speedup, 0.0)])

    fig, ax = plt.subplots(figsize=(8.6, 4.7), facecolor="#FFFFFF")
    _style_axis(ax)
    bars = ax.bar(x, speedup, width=0.58, color=NAVY, zorder=3, label="Rust native e2e (median)")
    ax.errorbar(x, speedup, yerr=yerr, fmt="none", ecolor=INK, elinewidth=1.1, capsize=4, zorder=4)
    ax.axhline(1.0, color=TERRA, linestyle="--", linewidth=1.3, zorder=2)
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_xlabel("Worker threads (Rayon pool)")
    ax.set_ylabel("End-to-end speedup vs Python full")
    ax.set_title(
        "Matched-scope end-to-end speedup (draw + estimate)",
        loc="left",
        fontsize=11.0,
        fontweight="bold",
        pad=8,
    )
    for bar, value, high_value in zip(bars, speedup, high):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(value, high_value) * 1.03,
            f"x{value:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color=INK,
            fontweight="bold",
        )
    ax.set_ylim(0.0, max(float(high.max()), 1.0) * 1.22)
    handles = [
        Patch(facecolor=NAVY),
        Line2D([0], [0], color=TERRA, linestyle="--", linewidth=1.3),
    ]
    ax.legend(
        handles,
        [
            f"Rust native e2e (median, min-max trial ratio); Python median {py_median:.2f} s",
            "Python full end-to-end draw + estimate (1.0x)",
        ],
        loc="upper left",
        frameon=False,
        fontsize=7.8,
    )
    fig.text(0.01, -0.01, _scope_subtitle(meta), fontsize=7.4, color=MUTED)
    fig.tight_layout()
    return _figure_bytes(fig)


def plot_end_to_end_throughput(summary_rows: list[dict[str, Any]], meta: dict[str, Any]) -> bytes:
    _apply_style()
    py_row = _pooled_row(summary_rows, STAGE_E2E, "python_full")
    py_tput = float(py_row["throughput_reps_per_s"])
    rust_rows = sorted(
        (row for row in summary_rows if row["stage"] == STAGE_E2E and row["engine"] == "rust_native_e2e"),
        key=lambda row: int(row["threads"]),
    )
    labels = [str(row["threads"]) for row in rust_rows]
    x = np.arange(len(rust_rows), dtype=np.float64)
    tput = np.array([float(row["throughput_reps_per_s"]) for row in rust_rows])
    reps = np.array([float(row["measured_reps_total"]) for row in rust_rows])
    low = reps / np.array([float(row["max_s"]) for row in rust_rows])
    high = reps / np.array([float(row["min_s"]) for row in rust_rows])
    yerr = np.vstack([np.maximum(tput - low, 0.0), np.maximum(high - tput, 0.0)])

    diag_draw = _pooled_row(summary_rows, STAGE_DIAGNOSTIC, "numpy_draws")
    diag_threads = sorted(
        int(row["threads"]) for row in summary_rows
        if row["stage"] == STAGE_DIAGNOSTIC and row["engine"] == "rust_from_arrays"
    )
    diag_rows = [_pooled_row(summary_rows, STAGE_DIAGNOSTIC, "rust_from_arrays", t) for t in diag_threads]
    diag_labels = ["NumPy\ndraws only"] + [f"Rust from_arrays\n{t} threads" for t in diag_threads]
    diag_values = [float(diag_draw["throughput_reps_per_s"])] + [
        float(row["throughput_reps_per_s"]) for row in diag_rows
    ]
    diag_colors = [AMBER] + [TEAL] * len(diag_rows)
    diag_x = np.arange(len(diag_labels), dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.6), facecolor="#FFFFFF", gridspec_kw={"width_ratios": [1.25, 1.0]}
    )
    _style_axis(ax1)
    _style_axis(ax2)

    ax1.bar(x, tput, width=0.58, color=NAVY, zorder=3)
    ax1.errorbar(x, tput, yerr=yerr, fmt="none", ecolor=INK, elinewidth=1.1, capsize=4, zorder=4)
    ax1.axhline(py_tput, color=TERRA, linestyle="--", linewidth=1.35, zorder=2)
    ax1.set_yscale("log")
    ax1.set_xticks(x, labels)
    ax1.set_xlim(-0.6, len(x) - 0.4)
    ax1.set_xlabel("Worker threads (Rayon pool)")
    ax1.set_ylabel("Throughput (replications / s, log scale)")
    ax1.set_title(
        "Matched end-to-end throughput (draw + estimate)",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    for xi, value in zip(x, tput):
        ax1.text(xi, value * 1.12, f"{value:,.0f}", ha="center", va="bottom", fontsize=7.8, color=INK)
    handles = [
        Patch(facecolor=NAVY),
        Line2D([0], [0], color=TERRA, linestyle="--", linewidth=1.35),
    ]
    ax1.legend(
        handles,
        [
            "Rust native e2e (median, min-max)",
            f"Python full end-to-end: {py_tput:,.0f} reps/s",
        ],
        loc="upper left",
        frameon=False,
        fontsize=7.8,
    )
    ax1.set_ylim(min(py_tput, float(low.min())) * 0.55, max(float(high.max()), py_tput) * 3.0)

    ax2.bar(diag_x, diag_values, width=0.58, color=diag_colors, zorder=3)
    ax2.axhline(py_tput, color=TERRA, linestyle="--", linewidth=1.25, zorder=2)
    ax2.set_yscale("log")
    ax2.set_xticks(diag_x, diag_labels)
    ax2.set_xlim(-0.6, len(diag_x) - 0.4)
    ax2.set_ylabel("Throughput (replications / s, log scale)")
    ax2.set_title(
        "Diagnostic only: pre-drawn array stages",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    for xi, value in zip(diag_x, diag_values):
        ax2.text(xi, value * 1.14, f"{value:,.0f}", ha="center", va="bottom", fontsize=7.8, color=INK)
    ax2.set_ylim(min(min(diag_values), py_tput) * 0.55, max(max(diag_values), py_tput) * 3.2)
    diag_handles = [
        Patch(facecolor=AMBER),
        Patch(facecolor=TEAL),
        Line2D([0], [0], color=TERRA, linestyle="--", linewidth=1.25),
    ]
    ax2.legend(
        diag_handles,
        [
            "NumPy draws only (shared input stage)",
            "Rust from_arrays estimators only",
            f"Python full end-to-end: {py_tput:,.0f} reps/s",
        ],
        loc="upper left",
        frameon=False,
        fontsize=7.2,
    )
    fig.text(0.01, -0.01, _scope_subtitle(meta), fontsize=7.4, color=MUTED)
    fig.tight_layout(w_pad=1.8)
    return _figure_bytes(fig)


def plot_native_equivalence(equiv_rows: list[dict[str, Any]], meta: dict[str, Any]) -> bytes:
    _apply_style()
    delays = [float(d) for d in meta["delays"]]
    lookup = {(str(row["delay"]), str(row["method"])): row for row in equiv_rows}
    methods_plot = ["ipw", "dr", "calibrated"]
    method_labels = {"ipw": "IPW", "dr": "DR (AIPW)", "calibrated": "Calibrated KM"}
    colors = DELAY_COLORS[: len(delays)] if len(delays) <= len(DELAY_COLORS) else [
        plt.cm.viridis(i / max(len(delays) - 1, 1)) for i in range(len(delays))
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), facecolor="#FFFFFF")
    _style_axis(ax1)
    _style_axis(ax2)

    # Left: bias vs analytic theta with +-4 MC SE error bars.
    offsets = np.linspace(-0.27, 0.27, len(delays)) if len(delays) > 1 else np.array([0.0])
    for mi, method in enumerate(methods_plot):
        for di, delay in enumerate(delays):
            row = lookup[(_label(delay), method)]
            color = colors[di]
            x_py = mi + offsets[di] + 0.032
            x_rs = mi + offsets[di] - 0.032
            py_se = row["python_bias_mc_se"] or 0.0
            rs_se = row["native_bias_mc_se"] or 0.0
            ax1.errorbar(
                x_py, float(row["python_bias"]), yerr=4.0 * float(py_se),
                fmt="s", color=color, mfc="white", mec=color, ms=5.0,
                capsize=2.0, elinewidth=1.1, zorder=3,
            )
            ax1.errorbar(
                x_rs, float(row["native_bias"]), yerr=4.0 * float(rs_se),
                fmt="o", color=color, mfc=color, mec=color, ms=5.2,
                capsize=2.0, elinewidth=1.1, zorder=3,
            )
    ax1.axhline(0.0, color=MUTED, linestyle=":", linewidth=0.9, zorder=1)
    ax1.set_xticks(np.arange(len(methods_plot)), [method_labels[m] for m in methods_plot])
    ax1.set_xlim(-0.55, len(methods_plot) - 0.45)
    ax1.set_ylabel("Bias vs analytic truth (mean estimate - theta)")
    ax1.set_title(
        "Bias vs analytic truth (+-4 MC SE)",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    legend_handles = [
        Line2D([0], [0], marker="o", color=colors[di], linestyle="", markersize=5.2,
               label=f"delay {_label(delay)}")
        for di, delay in enumerate(delays)
    ]
    legend_handles.extend([
        Line2D([0], [0], marker="o", color=MUTED, linestyle="", markersize=5.2,
               label="Native Philox"),
        Line2D([0], [0], marker="s", color=MUTED, markerfacecolor="white",
               linestyle="", markersize=5.2, label="Python NumPy"),
    ])
    ax1.legend(handles=legend_handles, loc="lower left", frameon=False, fontsize=7.2, ncol=2)

    # Right: empirical coverage vs 0.95 nominal with MC band.
    x = np.arange(len(delays), dtype=np.float64)
    min_reps = min(
        int(lookup[(_label(delay), method)]["python_replications"])
        for delay in delays
        for method in methods_plot
    )
    band = 1.96 * float(np.sqrt(0.95 * 0.05 / min_reps))
    ax2.axhspan(0.95 - band, 0.95 + band, color=GRID, alpha=0.75, zorder=1)
    ax2.axhline(0.95, color=INK, linestyle=":", linewidth=1.0, zorder=2)
    method_colors = {"ipw": NAVY, "dr": TEAL, "calibrated": TERRA}
    for method in methods_plot:
        color = method_colors[method]
        py_cov = [float(lookup[(_label(delay), method)]["python_coverage"]) for delay in delays]
        rs_cov = [float(lookup[(_label(delay), method)]["native_coverage"]) for delay in delays]
        ax2.plot(
            x + 0.025, py_cov, color=color, linestyle="--", marker="s", mfc="white",
            mec=color, markersize=5.0, linewidth=1.3, zorder=3,
        )
        ax2.plot(
            x - 0.025, rs_cov, color=color, linestyle="-", marker="o", mfc=color,
            mec=color, markersize=5.2, linewidth=1.4, zorder=4,
        )
    ax2.set_xticks(x, [_label(delay) for delay in delays])
    ax2.set_xlabel("Follow-up dropout delay")
    ax2.set_ylabel("Empirical 95% CI coverage")
    ax2.set_title(
        "Empirical coverage (native vs Python DGP)",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    cov_values = [
        float(lookup[(_label(delay), method)][field])
        for delay in delays
        for method in methods_plot
        for field in ("python_coverage", "native_coverage")
    ]
    lo = min(min(cov_values), 0.95 - band)
    hi = max(max(cov_values), 0.95 + band)
    margin = max((hi - lo) * 0.12, 0.01)
    ax2.set_ylim(max(0.0, lo - margin), min(1.02, hi + margin))
    cov_handles = [
        Line2D([0], [0], color=method_colors[m], linewidth=1.5, label=method_labels[m])
        for m in methods_plot
    ]
    cov_handles.extend([
        Line2D([0], [0], color=MUTED, linestyle="--", marker="s", mfc="white",
               markersize=5.0, label="Python NumPy"),
        Line2D([0], [0], color=MUTED, linestyle="-", marker="o", markersize=5.0,
               label="Native Philox"),
        Patch(facecolor=GRID, alpha=0.75, label="0.95 +- 1.96 MC SE"),
    ])
    ax2.legend(handles=cov_handles, loc="lower left", frameon=False, fontsize=7.0, ncol=2)

    subtitle = (
        f"Python R = {min_reps:,}; native R = {min_reps:,} replications per delay; "
        f"{len(delays)} delay levels; coverage band uses R = {min_reps:,} "
        "(native and Python share the same replication count per level)."
    )
    fig.text(0.01, -0.01, subtitle, fontsize=7.4, color=MUTED)
    fig.tight_layout(w_pad=2.2)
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
        else [float(value) for value in defaults["delays"]]
    )
    threads_list = (
        [int(value) for value in args.threads.split(",") if value.strip()]
        if args.threads is not None
        else [int(value) for value in defaults["threads"]]
    )
    threads_list = sorted(set(threads_list))
    replications = int(
        args.replications if args.replications is not None else defaults["replications"]
    )
    repetitions = int(args.repetitions if args.repetitions is not None else defaults["repetitions"])
    python_repetitions = int(
        args.python_repetitions
        if args.python_repetitions is not None
        else defaults["python_repetitions"]
    )
    parity_reps = int(args.parity_reps if args.parity_reps is not None else defaults["parity_reps"])
    parity_delays = [float(value) for value in defaults["parity_delays"]]
    diagnostic_threads = sorted({int(value) for value in defaults["diagnostic_threads"]})
    warmup_reps = int(defaults["warmup_reps"])

    if replications < 1 or repetitions < 1 or python_repetitions < 1 or parity_reps < 1:
        raise ValueError("replications, repetitions, python-repetitions, parity-reps must be >= 1")
    if not delays or any(not np.isfinite(delay) or not 0.0 <= delay < 1.0 for delay in delays):
        raise ValueError("delays must be finite values in [0, 1)")
    if not threads_list or any(t < 1 or t > nb.MAX_NATIVE_THREADS for t in threads_list):
        raise ValueError(f"threads must be integers between 1 and {nb.MAX_NATIVE_THREADS}")
    if any(t < 1 or t > nb.MAX_NATIVE_THREADS for t in diagnostic_threads):
        raise ValueError("diagnostic threads out of range")

    base_seed = int(config["seed"])
    population = int(config["population"])
    horizon = float(config["horizon"])
    n_bins = int(config["n_bins"])
    total_reps = replications * len(delays)

    started_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    theta = float(true_theta(config))
    print(
        f"Matched-scope native benchmark ({'smoke' if args.smoke else 'full'}): "
        f"delays={delays}, R={replications} per level ({total_reps} total), threads={threads_list}, "
        f"rust_repetitions={repetitions}, python_repetitions={python_repetitions}, "
        f"parity={parity_reps} x {len(parity_delays)} delays, theta_true={theta:.6f}"
    )

    # Shared-scope consistency check: draw + estimate matches simulate_replication
    # exactly once theta is computed once outside the timed region.
    sample_seed = base_seed
    sample_row = draw_replication_inputs(config, delays[0], sample_seed)
    sample_raw = estimate_from_inputs(
        sample_row["channel"],
        sample_row["z"],
        sample_row["selected"],
        sample_row["observed_time"],
        sample_row["observed_event"],
        config,
    )
    reference = simulate_replication(config, delays[0], sample_seed)
    scope_fields = [
        f"{method}_{suffix}" for method in METHODS for suffix in ("est", "se")
    ]
    matched_scope_exact = bool(
        abs(reference["theta_true"] - theta) == 0.0
        and all(sample_raw[field] == reference[field] for field in scope_fields)
    )
    if not matched_scope_exact:
        raise RuntimeError("Python draw + estimate path does not match simulate_replication")

    trials: list[dict[str, Any]] = []
    py_est_by_delay: list[np.ndarray | None] = [None] * len(delays)
    py_se_by_delay: list[np.ndarray | None] = [None] * len(delays)

    # --- 1) Python full end-to-end (draw + all four estimators + SEs) ---
    for k, delay in enumerate(delays):
        label = _label(delay)
        for trial_index in range(python_repetitions):
            collect = trial_index == 0
            elapsed, est_arr, se_arr = _python_level_trial(
                config, delay, k, replications, base_seed, collect=collect
            )
            _record(
                trials,
                stage=STAGE_E2E,
                engine="python_full",
                delay=label,
                threads=None,
                trial_index=trial_index,
                measured_reps=replications,
                seconds=elapsed,
            )
            if collect and est_arr is not None and se_arr is not None:
                py_est_by_delay[k] = est_arr
                py_se_by_delay[k] = se_arr
        print(f"  python_full delay={label}: {python_repetitions} trials recorded")
    for trial_index in range(python_repetitions):
        total_seconds = sum(
            row["seconds"]
            for row in trials
            if row["stage"] == STAGE_E2E
            and row["engine"] == "python_full"
            and row["threads"] is None
            and row["trial"] == trial_index
        )
        _record(
            trials,
            stage=STAGE_E2E,
            engine="python_full",
            delay="pooled",
            threads=None,
            trial_index=trial_index,
            measured_reps=total_reps,
            seconds=total_seconds,
        )

    # --- 2) Rust native fused e2e (Philox draws + estimators) ---
    reference_thread = min(threads_list)
    native_est_by_delay: list[np.ndarray | None] = [None] * len(delays)
    native_se_by_delay: list[np.ndarray | None] = [None] * len(delays)
    e2e_first_pass: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
    e2e_digests: dict[tuple[int, str], str] = {}
    warmup_count = max(1, min(warmup_reps, replications))

    for threads in threads_list:
        warm_kwargs = _native_e2e_base_kwargs(config, warmup_count, base_seed, threads)
        warm_kwargs["delays"] = [delays[0]]
        native.run_native_e2e(**warm_kwargs)
        for k, delay in enumerate(delays):
            label = _label(delay)
            call_kwargs = _native_e2e_base_kwargs(config, replications, base_seed, threads)
            call_kwargs["delays"] = [delay]
            for trial_index in range(repetitions):
                started = time.perf_counter()
                result = native.run_native_e2e(**call_kwargs)
                elapsed = time.perf_counter() - started
                _record(
                    trials,
                    stage=STAGE_E2E,
                    engine="rust_native_e2e",
                    delay=label,
                    threads=threads,
                    trial_index=trial_index,
                    measured_reps=replications,
                    seconds=elapsed,
                )
                if trial_index == 0:
                    est = np.asarray(result["estimates"][0], dtype=np.float64)
                    se = np.asarray(result["standard_errors"][0], dtype=np.float64)
                    e2e_first_pass[(threads, label)] = (est.copy(), se.copy())
                    e2e_digests[(threads, label)] = _output_digest(est, se)
                    if threads == reference_thread:
                        native_est_by_delay[k] = est
                        native_se_by_delay[k] = se
        for trial_index in range(repetitions):
            total_seconds = sum(
                row["seconds"]
                for row in trials
                if row["stage"] == STAGE_E2E
                and row["engine"] == "rust_native_e2e"
                and row["threads"] == threads
                and row["delay"] != "pooled"
                and row["trial"] == trial_index
            )
            _record(
                trials,
                stage=STAGE_E2E,
                engine="rust_native_e2e",
                delay="pooled",
                threads=threads,
                trial_index=trial_index,
                measured_reps=total_reps,
                seconds=total_seconds,
            )
        print(f"  rust_native_e2e threads={threads}: {repetitions} trials per delay recorded")

    # Exact thread-count invariance check on first-pass native e2e arrays.
    thread_invariant = True
    native_output_sha256_by_delay: dict[str, str] = {}
    for delay in delays:
        label = _label(delay)
        digests = {e2e_digests[(threads, label)] for threads in threads_list}
        thread_invariant = thread_invariant and len(digests) == 1
        ref_est, ref_se = e2e_first_pass[(reference_thread, label)]
        for threads in threads_list:
            est, se = e2e_first_pass[(threads, label)]
            same = (
                np.array_equal(est, ref_est)
                and np.array_equal(se, ref_se)
                and est.tobytes() == ref_est.tobytes()
                and se.tobytes() == ref_se.tobytes()
            )
            thread_invariant = thread_invariant and bool(same)
        native_output_sha256_by_delay[label] = e2e_digests[(reference_thread, label)]
    if not thread_invariant:
        raise RuntimeError("native e2e outputs differ across thread counts")

    # --- 3) Diagnostic: NumPy draws alone + pre-drawn from_arrays kernel ---
    estimator_only_thread_invariant = True
    for k, delay in enumerate(delays):
        label = _label(delay)
        buffers = {
            key: np.empty((replications, population), dtype=dtype)
            for key, dtype in BUFFER_DTYPES.items()
        }
        started = time.perf_counter()
        for rep in range(replications):
            row = draw_replication_inputs(config, delay, base_seed + 10_000 * k + rep)
            for key in ARRAY_KEYS:
                buffers[key][rep] = row[key]
        draw_seconds = time.perf_counter() - started
        _record(
            trials,
            stage=STAGE_DIAGNOSTIC,
            engine="numpy_draws",
            delay=label,
            threads=None,
            trial_index=0,
            measured_reps=replications,
            seconds=draw_seconds,
        )
        diag_base = {
            "z": buffers["z"],
            "channel": buffers["channel"],
            "selected": buffers["selected"],
            "observed_time": buffers["observed_time"],
            "observed_event": buffers["observed_event"],
            "horizon": horizon,
            "n_bins": n_bins,
        }
        diag_first_outputs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for diag_threads in diagnostic_threads:
            call_kwargs = {**diag_base, "threads": diag_threads}
            native.run_replications(
                **{**call_kwargs, "z": buffers["z"][:warmup_count],
                   "channel": buffers["channel"][:warmup_count],
                   "selected": buffers["selected"][:warmup_count],
                   "observed_time": buffers["observed_time"][:warmup_count],
                   "observed_event": buffers["observed_event"][:warmup_count]}
            )
            for trial_index in range(repetitions):
                started = time.perf_counter()
                est, se = native.run_replications(**call_kwargs)
                elapsed = time.perf_counter() - started
                _record(
                    trials,
                    stage=STAGE_DIAGNOSTIC,
                    engine="rust_from_arrays",
                    delay=label,
                    threads=diag_threads,
                    trial_index=trial_index,
                    measured_reps=replications,
                    seconds=elapsed,
                )
                if trial_index == 0:
                    diag_first_outputs[diag_threads] = (
                        np.asarray(est, dtype=np.float64),
                        np.asarray(se, dtype=np.float64),
                    )
        ref_diag = diag_first_outputs[diagnostic_threads[0]]
        for diag_threads in diagnostic_threads:
            est, se = diag_first_outputs[diag_threads]
            estimator_only_thread_invariant = estimator_only_thread_invariant and bool(
                np.array_equal(est, ref_diag[0])
                and np.array_equal(se, ref_diag[1])
                and est.tobytes() == ref_diag[0].tobytes()
                and se.tobytes() == ref_diag[1].tobytes()
            )
        del buffers, diag_first_outputs
        print(f"  diagnostics delay={label}: numpy_draws={draw_seconds:.3f}s | from_arrays threads={diagnostic_threads}")
    if not estimator_only_thread_invariant:
        raise RuntimeError("from_arrays outputs differ across diagnostic thread counts")

    for diag_threads in diagnostic_threads:
        for trial_index in range(repetitions):
            total_seconds = sum(
                row["seconds"]
                for row in trials
                if row["stage"] == STAGE_DIAGNOSTIC
                and row["engine"] == "rust_from_arrays"
                and row["threads"] == diag_threads
                and row["delay"] != "pooled"
                and row["trial"] == trial_index
            )
            _record(
                trials,
                stage=STAGE_DIAGNOSTIC,
                engine="rust_from_arrays",
                delay="pooled",
                threads=diag_threads,
                trial_index=trial_index,
                measured_reps=total_reps,
                seconds=total_seconds,
            )
    draw_total = sum(
        row["seconds"]
        for row in trials
        if row["stage"] == STAGE_DIAGNOSTIC
        and row["engine"] == "numpy_draws"
        and row["delay"] != "pooled"
    )
    _record(
        trials,
        stage=STAGE_DIAGNOSTIC,
        engine="numpy_draws",
        delay="pooled",
        threads=None,
        trial_index=0,
        measured_reps=total_reps,
        seconds=draw_total,
    )

    # --- 4) Pointwise parity on identical NumPy drawings ---
    parity_threads = min(threads_list)
    parity_rows, pooled_parity = run_parity_check(
        config, native, parity_delays, parity_reps, parity_threads
    )
    max_parity_error = max(float(row["max_abs_error"]) for row in pooled_parity)
    if max_parity_error >= PARITY_TOLERANCE:
        raise RuntimeError(
            f"pointwise parity failed: max error {max_parity_error:.3e} >= {PARITY_TOLERANCE}"
        )

    # --- 5) Statistical equivalence native Philox vs Python DGP ---
    if any(arr is None for arr in py_est_by_delay + py_se_by_delay + native_est_by_delay + native_se_by_delay):
        raise RuntimeError("missing per-replication outputs for equivalence table")
    equivalence_rows = build_equivalence_rows(
        [arr for arr in py_est_by_delay if arr is not None],
        [arr for arr in py_se_by_delay if arr is not None],
        [arr for arr in native_est_by_delay if arr is not None],
        [arr for arr in native_se_by_delay if arr is not None],
        delays,
        theta,
    )

    # --- 6) Summaries ---
    pooled_summary, by_delay_summary = _group_summary_rows(
        trials, delays, threads_list, diagnostic_threads
    )

    # --- 7) Figures ---
    meta = {
        "population": population,
        "replications": replications,
        "delays": delays,
        "python_repetitions": python_repetitions,
        "rust_repetitions": repetitions,
    }
    speedup_fig = plot_end_to_end_speedup(pooled_summary, meta)
    throughput_fig = plot_end_to_end_throughput(pooled_summary, meta)
    equivalence_fig = plot_native_equivalence(equivalence_rows, meta)

    # --- 8) Write outputs atomically ---
    summary_fields = [
        "stage",
        "engine",
        "threads",
        "measured_reps_total",
        "timed_trials",
        "median_s",
        "iqr_s",
        "min_s",
        "max_s",
        "throughput_reps_per_s",
        "speedup_vs_python_full",
    ]
    by_delay_fields = ["stage", "delay", *summary_fields[1:]]
    trial_fields = ["stage", "engine", "delay", "threads", "trial", "measured_reps", "seconds"]
    parity_fields = ["delay", "method", "parameter", "n_replications", "max_abs_error"]
    equivalence_fields = [
        "delay",
        "method",
        "python_replications",
        "native_replications",
        "theta_true",
        "python_bias",
        "python_bias_mc_se",
        "python_coverage",
        "python_coverage_mc_se",
        "native_bias",
        "native_bias_mc_se",
        "native_coverage",
        "native_coverage_mc_se",
        "bias_diff",
        "bias_diff_se",
        "bias_diff_z",
        "coverage_diff",
        "coverage_diff_se",
        "coverage_diff_z",
        "python_bias_z_vs_truth",
        "native_bias_z_vs_truth",
        "native_coverage_z_vs_0_95",
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    names = {
        "summary": "end_to_end_summary.csv",
        "by_delay": "end_to_end_by_delay.csv",
        "native_summary": "native_benchmark_summary.csv",
        "trials": "native_benchmark_trials.csv",
        "parity": "native_benchmark_parity.csv",
        "equivalence": "native_statistical_equivalence.csv",
        "manifest": "manifest.json",
        "speedup_fig": "end_to_end_speedup.png",
        "throughput_fig": "end_to_end_throughput.png",
        "equivalence_fig": "native_equivalence.png",
    }
    summary_csv = csv_text(pooled_summary, summary_fields)
    atomic_write_text(output_dir / names["summary"], summary_csv)
    atomic_write_text(output_dir / names["native_summary"], summary_csv)
    atomic_write_text(output_dir / names["by_delay"], csv_text(by_delay_summary, by_delay_fields))
    atomic_write_text(output_dir / names["trials"], csv_text(trials, trial_fields))
    atomic_write_text(
        output_dir / names["parity"],
        csv_text([*parity_rows, *pooled_parity], parity_fields),
    )
    atomic_write_text(
        output_dir / names["equivalence"],
        csv_text(equivalence_rows, equivalence_fields),
    )
    atomic_write_bytes(output_dir / names["speedup_fig"], speedup_fig)
    atomic_write_bytes(output_dir / names["throughput_fig"], throughput_fig)
    atomic_write_bytes(output_dir / names["equivalence_fig"], equivalence_fig)

    def max_abs_defined(rows: list[dict[str, Any]], field: str, methods: set[str] | None = None) -> float | None:
        values = []
        for row in rows:
            if methods is not None and row["method"] not in methods:
                continue
            value = row.get(field)
            if value is not None and np.isfinite(float(value)):
                values.append(abs(float(value)))
        return max(values) if values else None

    corrected = {"ipw", "dr", "calibrated"}
    manifest = {
        "schema": "assay-native-benchmark-manifest/v2",
        "timestamp_utc": started_utc,
        "finished_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": command_line(),
        "git_commit": git_commit(),
        "smoke": bool(args.smoke),
        "scope": "matched_end_to_end_draw_plus_estimate",
        "host": {
            "cpu_model": cpu_model(),
            "physical_cores": physical_cores(),
            "logical_cores": os.cpu_count(),
            "ram_gb": ram_gb(),
            "os": platform.platform(),
            "system": platform.system(),
            "machine": platform.machine(),
        },
        "runtime": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": _safe_version("pandas"),
            "matplotlib": matplotlib.__version__,
            "assay_delayed_rust": native.__version__,
            "rustc": rustc_version(),
        },
        "seed": base_seed,
        "theta_true": theta,
        "theta_true_by_delay": {_label(delay): theta for delay in delays},
        "workload": {
            "delay_values": [float(d) for d in delays],
            "replications_per_delay": replications,
            "measured_reps_total_per_trial": total_reps,
            "population": population,
            "horizon": horizon,
            "n_bins": n_bins,
            "threads": threads_list,
            "rust_timed_repetitions": repetitions,
            "python_timed_repetitions": python_repetitions,
            "diagnostic_threads": diagnostic_threads,
            "diagnostic_timed_repetitions": repetitions,
            "warmup_reps": warmup_reps,
            "parity_replications_per_delay": parity_reps,
            "parity_delay_values": parity_delays,
            "python_seed_rule": "seed + 10000 * delay_index + rep",
            "timed_python_functions": "draw_replication_inputs + estimate_from_inputs",
            "shared_analytic_truth": "true_theta(config) computed once before timing",
            "matched_scope_exact_equal_to_simulate_replication": matched_scope_exact,
            "native_rng": "Philox4x32-10 counter-based",
            "native_stream_key": "SplitMix64(seed xor delay_bits * 0x9E3779B97F4A7C15) -> two 32-bit key words",
            "native_counter": "[rep_lo, rep_hi, block, 0]",
            "rust_timed_call": "assay_delayed_rust.run_native_e2e (single delay level per call)",
            "diagnostic_note": "estimator_only_on_numpy_draws rows are excluded from headline end-to-end speedups",
        },
        "config_snapshot": {
            key: config[key]
            for key in ("population", "horizon", "n_bins", "channels", "risk_slope", "seed", "delay_values")
            if key in config
        },
        "parity_tolerance": PARITY_TOLERANCE,
        "max_abs_parity_error": max_parity_error,
        "thread_invariant": bool(thread_invariant),
        "estimator_only_thread_invariant": bool(estimator_only_thread_invariant),
        "native_e2e_output_sha256_by_delay": native_output_sha256_by_delay,
        "equivalence_summary": {
            "corrected_methods_max_abs_bias_diff_z": max_abs_defined(equivalence_rows, "bias_diff_z", corrected),
            "corrected_methods_max_abs_coverage_diff_z": max_abs_defined(equivalence_rows, "coverage_diff_z", corrected),
            "all_methods_max_abs_bias_diff_z": max_abs_defined(equivalence_rows, "bias_diff_z"),
        },
        "code_pin": code_pin(config_path),
        "outputs": sorted(names.values()),
    }
    manifest_text = json.dumps(manifest, indent=2, allow_nan=False)
    if re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", manifest_text):
        raise RuntimeError("manifest unexpectedly contains a local drive path")
    home_pattern = r"(?<![A-Za-z0-9:/])(?:/" + "Users/|/" + "home/)[A-Za-z0-9._-]+"
    if re.search(home_pattern, manifest_text):
        raise RuntimeError("manifest unexpectedly contains a local home path")
    atomic_write_text(output_dir / names["manifest"], manifest_text + "\n")

    # --- 9) Console report ---
    py_full = _pooled_row(pooled_summary, STAGE_E2E, "python_full")
    print(
        f"Python full end-to-end: median={py_full['median_s']:.4f}s "
        f"throughput={py_full['throughput_reps_per_s']:.2f} reps/s over {total_reps} reps/trial"
    )
    for row in pooled_summary:
        if row["stage"] == STAGE_E2E and row["engine"] == "rust_native_e2e":
            print(
                f"  rust_native_e2e threads={row['threads']}: median={row['median_s']:.4f}s "
                f"throughput={row['throughput_reps_per_s']:.1f} reps/s "
                f"speedup={row['speedup_vs_python_full']:.2f}x"
            )
    print(
        f"  diagnostics: numpy_draws={_pooled_row(pooled_summary, STAGE_DIAGNOSTIC, 'numpy_draws')['throughput_reps_per_s']:.1f} reps/s"
    )
    for t in diagnostic_threads:
        row = _pooled_row(pooled_summary, STAGE_DIAGNOSTIC, "rust_from_arrays", t)
        print(f"  diagnostic from_arrays threads={t}: throughput={row['throughput_reps_per_s']:.1f} reps/s")
    print(f"  pointwise parity max abs error: {max_parity_error:.3e}; thread invariant: {thread_invariant}")
    print(f"Wrote matched-scope benchmark outputs to: {_sanitize_arg(str(output_dir))}")
    return 0


def _safe_version(package: str) -> str:
    try:
        module = __import__(package)
    except ImportError:
        return "unavailable"
    return str(getattr(module, "__version__", "unavailable"))


if __name__ == "__main__":
    sys.exit(main())
