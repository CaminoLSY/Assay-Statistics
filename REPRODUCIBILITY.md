# Reproducibility

How to recreate every number and figure in Assay. Full result tables are in [RESULTS.md](RESULTS.md); each study's `results/` folder holds the committed raw CSV/JSON files, figures, and a `manifest.json` recording the command, seed, package versions, and git commit at run time.

## Environment

- Python >= 3.10. CI runs Python 3.12 on `ubuntu-latest` with `ruff==0.16.4`, `pytest==9.1.1`, `maturin>=1.7,<2`, and a stable Rust toolchain; the committed full runs used Python 3.14.6 on Windows 11 (numpy 2.5.1, pandas 3.0.5). Both studies are CPU-only and need only `numpy`, `pandas`, `matplotlib`, and `pyyaml`. The optional native Rust engine additionally needs a stable Rust toolchain (edition 2021) and `numpy>=1.24`.
- Install the pure-Python studies editable and the optional native package as a wheel from the repository root (same split as CI):

```bash
for p in $(find . -name pyproject.toml -not -path './.git/*' -not -path '*/target/*' | sort); do
  d=$(dirname "$p")
  if grep -q '^\[tool.maturin\]' "$p"; then
    python -m pip install "$d"
  else
    python -m pip install -e "$d"
  fi
done
```

- CI runs `ruff check .`, `cargo fmt --check`, `cargo clippy --all-targets --features python -- -D warnings`, `cargo test`, and `pytest -q <project-dir>` for every project with a `[project]` table: 5 tests per pure-Python study, 2 optional native-bridge tests in `delayed_feedback_calibration` (skipped when the extension is not installed), and 19 tests in `native/delayed_feedback_rust`. The native crate has 21 Rust unit tests, including Philox4x32-10 known-answer vectors. Figures are rendered with the non-interactive `Agg` backend.

## 1. Delayed feedback calibration

Directory: `selective_evaluation/delayed_feedback_calibration/`

```bash
cd selective_evaluation/delayed_feedback_calibration
python -m pip install -e .

# Fast CPU smoke test (20 replications, 2 dropout levels)
python -m delayed_feedback_calibration.cli --config configs/smoke.yaml --output results_smoke

# Full run: 16 dropout levels x 300 replications (about 2 minutes on CPU)
python -m delayed_feedback_calibration.cli --config configs/full.yaml --output results
```

- **Design and seeds** (`configs/full.yaml`): `population: 1500`, `replications: 300`, `delay_values: [0.0, 0.05, ..., 0.75]` (16 levels), `horizon: 1.0`, `n_bins: 5`, `seed: 0`. Replication `rep` at delay index `k` uses seed `seed + 10000 * k + rep`.
- **Outputs**: `results/replications.csv` (one row per delay × method × replication), `summary.csv` (bias, RMSE, mean reported SE, coverage, plus `bias_mc_se`, `rmse_mc_se`, `coverage_mc_se`), `manifest.json`, and `delayed_feedback.png` (four panels with ±1.96 Monte Carlo SE bands).
- **Notes**: fully synthetic; no external datasets or models. Monte Carlo standard errors are computed from the 300 replications; the reported-interval panel shows `1.96 × mean_se`.

## 2. Budgeted audit allocation

Directory: `selective_evaluation/budgeted_audit_allocation/`

```bash
cd selective_evaluation/budgeted_audit_allocation
python -m pip install -e .

# Fast CPU smoke test
python -m budgeted_audit_allocation.cli --config configs/smoke.yaml --output results_smoke

# Full run: main setting + budget and ICC sweeps (about 1 minute on CPU)
python -m budgeted_audit_allocation.cli --config configs/full.yaml --output results
```

- **Design and seeds** (`configs/full.yaml`): five groups with population weights `[0.30, 0.25, 0.20, 0.15, 0.10]`, costs `1.0–3.0`, cluster size 10, shared pilot of 12 clusters per group; main setting `ICC = 0.15`, `budget = 400`, 300 replications, `seed = 0`; budget and ICC sweeps use 100 replications per cell.
- **Outputs**: `results/main_summary.csv`, `main_replications.csv`, `budget_curve.csv`, `icc_sweep.csv`, `summary.json`, `manifest.json`, and the figures `policy_metrics.png`, `budget_curve.png`, `icc_effect.png`.
- **Notes**: superpopulation beta-binomial cluster counts sampled with replacement and no finite-population correction; the interval is a Wald interval `theta_hat ± 1.96 * sqrt(sum_g w_g^2 s_g^2 / n_g)`. Fully synthetic; no external datasets or models.

## 3. Native Rust engine

Directory: `native/delayed_feedback_rust/` (crate `assay-delayed-rust`, Python module `assay_delayed_rust`). Overview and API: [native/delayed_feedback_rust/README.md](native/delayed_feedback_rust/README.md).

```bash
python -m pip install ./native/delayed_feedback_rust

# Rust unit tests, formatting, and lints (Python bindings live behind the `python` feature)
cargo test --manifest-path native/delayed_feedback_rust/Cargo.toml --locked
cargo fmt --manifest-path native/delayed_feedback_rust/Cargo.toml --check
cargo clippy --manifest-path native/delayed_feedback_rust/Cargo.toml --all-targets --features python -- -D warnings

# Parity (< 1e-12), statistical equivalence, thread invariance, and validation tests
pytest -q native/delayed_feedback_rust
```

- **Design**: one pure safe-Rust estimator kernel serves two paths. Path A (`run_replications`) consumes NumPy draws made with the study seed rule (`seed + 10000 * delay_index + rep`); the extension copies arrays into owned buffers, releases the GIL, and evaluates all replications in a Rayon pool (`threads = 1..256`, default available parallelism). Path B (`run_native_e2e`) fuses a pure-Rust port of the same DGP, driven by counter-based Philox4x32-10 streams (per-delay key from SplitMix64 of seed mixed with delay bits; counter `[rep_lo, rep_hi, block, 0]` per replication), with the estimators in Rayon using reusable per-worker scratch buffers (`map_init`, no heap allocations inside the per-replication loop). Indexed collection preserves replication order and no floating-point reduction crosses replications, so arrays are bit-exact identical across thread counts.
- **Verification**: Path A agrees pointwise with `estimate_from_inputs` to `< 1e-12` (typically `O(1e-15)`), tested over delays `0.0, 0.2, 0.5, 0.75`; canonical-JSON summary dictionaries and SHA-256 digests are identical across thread counts. Path B uses a different RNG than NumPy, so it is verified by statistical equivalence to the same DGP and analytic `true_theta` (`R_native = 10,000`, `R_python = 2,000`, delays `0.0` and `0.5`) and exact thread-count equality (`threads = 1, 3, 7`) of estimate/SE arrays, summaries, and receipts. `assay_delayed_rust.summarize_native_e2e` returns per-delay bias/RMSE/coverage summaries and a SHA-256 receipt over canonical JSON matching the Python bridge schema; `assay_delayed_rust.run_native_e2e` exposes explicit scalar parameters.
- **Benchmark**: `python benchmarks/run_native_benchmark.py --config selective_evaluation/delayed_feedback_calibration/configs/full.yaml --output benchmarks/results` measures matched-scope end-to-end (draw + estimate) wall time on the same full workload for both engines: delay levels `[0.0, 0.25, 0.5, 0.75]`, `R = 2,000` replications per level (`8,000` replications measured per engine per trial), `n = 1,500`, `horizon = 1.0`, `n_bins = 5`, seed `0`, threads `1, 2, 4, 8, 16`. Python times `draw_replication_inputs` + `estimate_from_inputs` for every replication (3 repetitions per level); Rust times `run_native_e2e` on the same full `R` per level (5 repetitions per level and thread count); shared `true_theta(config)` is computed once outside the timed regions. Speedup is `python_full_median_s / engine_median_s` on pooled totals. Diagnostics (`stage = estimator_only_on_numpy_draws`) separately time NumPy draws alone and the pre-drawn `from_arrays` kernel at threads 1 and 16 and never enter headline speedups. A smoke mode (`--smoke`: `R = 200`, 2 delay levels, 2 Python repetitions, 3 Rust repetitions) finishes in seconds and can be written to a scratch directory outside the repository.
- **Outputs**: `end_to_end_summary.csv` and the identical `native_benchmark_summary.csv` (pooled matched-scope rows plus separated diagnostic rows: stage, engine, threads, measured replications per trial, trials, median, IQR, min, max, throughput, speedup), `end_to_end_by_delay.csv`, `native_benchmark_trials.csv` (every timed trial), `native_benchmark_parity.csv` (500 replications × 6 delays by default), `native_statistical_equivalence.csv` (bias/coverage with MC SEs and z-scores), `manifest.json` (host, runtimes, seed, `theta_true` by delay, workload, config snapshot, git commit, SHA-256 `code_pin`, parity error, thread-invariance flags and digests), and figures `end_to_end_speedup.png`, `end_to_end_throughput.png`, `native_equivalence.png`. Writes are atomic (sibling temp file, `flush`, `os.fsync`, `os.replace`).
- **Cross-platform CI**: `.github/workflows/cross-platform.yml` runs the native parity and thread-invariance tests weekly (Monday 03:23 UTC) and on manual dispatch on `ubuntu-latest`, `windows-latest`, and `macos-latest` with Python 3.12. [scripts/check.py](scripts/check.py) mirrors the main CI checks locally and locates `cargo` on `PATH` or under the default rustup home.

## Verification

```bash
ruff check .
(cd selective_evaluation/delayed_feedback_calibration && pytest -q)
(cd selective_evaluation/budgeted_audit_allocation && pytest -q)
pytest -q native/delayed_feedback_rust
python scripts/check.py   # cargo fmt, clippy, cargo test, ruff, and pytest per project
```

CI runs the same steps on every push (Python 3.12, CPU). Re-running a full command rewrites the tracked outputs in `results/`; compare `manifest.json` to see the exact run that produced the committed files.
