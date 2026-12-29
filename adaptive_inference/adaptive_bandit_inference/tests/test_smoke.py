"""End-to-end smoke test for the benchmark CLI and recomputation from raw CSVs."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from adaptive_bandit_inference import analyze
from adaptive_bandit_inference import reference as ref

STUDY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILES = (
    "simultaneous_coverage.csv",
    "estimator_bias_and_coverage.csv",
    "all_t_violation.csv",
    "parity.csv",
    "replication_summary.csv",
    "manifest.json",
    "simultaneous_coverage_vs_peeks.png",
    "adaptive_bias_and_width.png",
)


def _run_smoke(output_dir: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "MPLBACKEND": "Agg"}
    return subprocess.run(
        [
            sys.executable, "-m", "adaptive_bandit_inference.benchmark",
            "--config", "configs/smoke.yaml",
            "--output", str(output_dir),
            "--quiet",
        ],
        cwd=STUDY_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )


def test_smoke_cli_outputs_manifest_and_recomputable_tables(tmp_path):
    proc = _run_smoke(tmp_path)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    for name in OUTPUT_FILES:
        path = tmp_path / name
        assert path.is_file(), name
        assert path.stat().st_size > 0, name
    config = yaml.safe_load((STUDY_ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    R = int(config["replications"])
    n_peeks = int(config["n_peeks"])
    ks = sorted(int(k) for k in config["peek_counts"])
    alpha = float(config["alpha"])

    coverage = pd.read_csv(tmp_path / "simultaneous_coverage.csv")
    estimators = pd.read_csv(tmp_path / "estimator_bias_and_coverage.csv")
    all_t = pd.read_csv(tmp_path / "all_t_violation.csv")
    parity = pd.read_csv(tmp_path / "parity.csv")
    replications = pd.read_csv(tmp_path / "replication_summary.csv")
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))

    n_cells = len(config["regimes"]) * len(config["policies"])
    assert len(coverage) == n_cells * len(ks) * 3
    assert len(estimators) == n_cells * 3
    assert len(all_t) == n_cells * 2
    assert len(parity) == n_cells
    assert len(replications) == n_cells * R
    assert set(coverage["method"]) == set(analyze.SIMULTANEOUS_METHODS)
    assert set(estimators["estimator"]) == set(analyze.ESTIMATOR_NAMES)
    assert parity["parity_ok"].all()
    assert parity["masks_exact"].all() and parity["flags_exact"].all() and parity["chunk_consistent"].all()

    # Manifest checks are computed, never hard-coded constants.
    assert manifest["study"] == "adaptive_bandit_inference"
    assert manifest["config"] == "smoke.yaml"
    assert manifest["replications"] == R
    assert manifest["checks"]["parity_all_ok"] is True
    assert manifest["checks"]["thread_invariance_identical"] is True
    assert manifest["checks"]["final_peek_consistency_ok"] is True
    invariance = manifest["thread_invariance"]
    assert invariance["identical"] is True
    assert len(set(invariance["sha256"].values())) == 1
    assert invariance["threads"] == [1, 8]
    assert manifest["code_pin"], "code_pin must not be empty when run from the study directory"
    for key in manifest["code_pin"]:
        assert not Path(key).is_absolute()
        assert ":" not in key and "\\" not in key
        assert key.startswith("adaptive_inference/adaptive_bandit_inference/")
    manifest_text = (tmp_path / "manifest.json").read_text(encoding="utf-8")
    assert re.search(r"[A-Za-z]:[\\/]", manifest_text) is None

    # 1) Recompute simultaneous coverage exactly from raw bitmasks in replication_summary.csv.
    mask_column = {
        "naive_wald": "naive_mask",
        "aipw_wald": "aipw_mask",
        "aipw_time_uniform_cs": "cs_mask",
    }
    keep_masks = {k: ref.prefix_keep_mask(n_peeks, k) for k in ks}
    for row in coverage.itertuples(index=False):
        cell = replications[(replications["regime"] == row.regime) & (replications["policy"] == row.policy)]
        masks = [analyze.parse_mask_hex(text) for text in cell[mask_column[row.method]]]
        keep = keep_masks[int(row.K)]
        n_hold = sum(1 for mask in masks if (mask & keep) == keep)
        assert int(row.n_hold) == n_hold
        assert int(row.n_replications) == R
        p = n_hold / R
        assert abs(float(row.simultaneous_coverage) - p) < 1e-12
        assert abs(float(row.coverage_mc_se) - np.sqrt(p * (1.0 - p) / R)) < 1e-9
        assert abs(float(row.nominal_target) - (1.0 - alpha)) < 1e-12

    # 2) Recompute final-T bias and coverage from replication rows.
    for row in estimators.itertuples(index=False):
        cell = replications[(replications["regime"] == row.regime) & (replications["policy"] == row.policy)]
        errors = cell[row.estimator].to_numpy() - float(row.delta)
        assert abs(float(row.bias) - float(np.mean(errors))) < 1e-7
        assert abs(float(row.rmse) - float(np.sqrt(np.mean(errors ** 2)))) < 1e-7
        covered = np.abs(errors) <= ref.Z_975 * cell[f"{row.estimator}_se"].to_numpy()
        assert abs(float(row.empirical_coverage_at_T) - float(np.mean(covered))) < 1e-12
        assert int(row.n_replications) == R

    # 3) Recompute all-t violation counts from boolean columns.
    flag_column = {"aipw_wald": "ever_miss_wald_all_t", "aipw_time_uniform_cs": "ever_miss_cs_all_t"}
    for row in all_t.itertuples(index=False):
        cell = replications[(replications["regime"] == row.regime) & (replications["policy"] == row.policy)]
        n_violations = int(cell[flag_column[row.method]].astype(bool).sum())
        assert int(row.n_violations) == n_violations
        rate = n_violations / R
        assert abs(float(row.violation_rate) - rate) < 1e-12
        assert abs(float(row.nominal_alpha) - alpha) < 1e-12
        assert bool(row.exceeds_alpha) == (rate > alpha)


def test_smoke_cli_is_deterministic_across_runs(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    proc1 = _run_smoke(first)
    proc2 = _run_smoke(second)
    assert proc1.returncode == 0, proc1.stderr + proc1.stdout
    assert proc2.returncode == 0, proc2.stderr + proc2.stdout
    for name in (
        "simultaneous_coverage.csv",
        "estimator_bias_and_coverage.csv",
        "all_t_violation.csv",
        "parity.csv",
        "replication_summary.csv",
    ):
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
    manifest1 = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    manifest2 = json.loads((second / "manifest.json").read_text(encoding="utf-8"))
    for key in ("thread_invariance", "parity", "checks", "cell_seeds", "code_pin"):
        assert manifest1[key] == manifest2[key], key
