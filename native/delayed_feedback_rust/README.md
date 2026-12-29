# Native Rust estimator engine (`assay-delayed-rust`)

Standalone maturin/PyO3 extension module (`assay_delayed_rust`) that evaluates the four estimators of the [delayed feedback calibration study](../../selective_evaluation/delayed_feedback_calibration/README.md) in parallel with Rayon, together with their standard errors. Pointwise outputs match the Python reference (`max |Rust - Python| < 1e-12`, typically `O(1e-15)`) and are bit-exact identical across thread counts. A canonical JSON summary is hashed with SHA-256 inside the native core to produce a run receipt.

![Rust Monte Carlo estimator engine](../../assets/rust-mc-architecture.svg)

## Design

The pipeline separates randomness from estimation:

1. **Draw once in NumPy.** Per-replication arrays (`channel`, `z`, `selected`, `observed_time`, `observed_event`) are produced by `delayed_feedback_calibration.estimators.draw_replication_inputs` with the study seed rule `seed + 10000 * delay_index + rep` and NumPy's `default_rng`. Randomness is deliberately not reimplemented in Rust, so both engines consume bit-for-bit identical inputs.
2. **PyO3 boundary.** The extension receives contiguous 2-D `(R, n)` arrays (`z`, `observed_time` float64; `channel` int64; `selected`, `observed_event` bool). It copies the views into owned buffers, releases the GIL with `Python::detach`, and runs the pure-Rust core.
3. **Rayon over replications.** `run_batch` builds an explicit pool with `ThreadPoolBuilder::new().num_threads(threads)` and evaluates `(0..R).into_par_iter().map(estimate_one).collect::<Vec<_>>()`. Each replication runs the same per-unit arithmetic as `estimate_from_inputs`: Newton logistic propensity on `[1, z, c, z*c]`, Kaplan-Meier censoring weights clipped to `[0.02, 1.0]`, IPW, weighted linear outcome model on `[1, c, z, z^2, c*z]` solved by Householder QR with the AIPW correction, and population-weighted binned Kaplan-Meier incidence with Greenwood variance.
4. **Order-preserving output.** Collecting an indexed parallel iterator keeps replication order. No floating-point reduction crosses replication boundaries, so outputs are bit-exact identical for `threads = 1, 2, 4, 8, 16` (or any count in `1..=64`).
5. **Run receipt.** `native_bridge.canonical_json(summary)` uses `json.dumps(..., sort_keys=True, separators=(",", ":"), allow_nan=False)`; `summary_digest` and `assay_delayed_rust.sha256_hex` hash that string with the Rust `sha2` crate. Identical thread counts yield identical summary dictionaries and identical 64-character hex digests.

Why bit-exact thread invariance matters: Monte Carlo results are often pinned by a small digest, and any thread-dependent floating-point reassociation would make the digest depend on scheduler load or machine core count. With per-replication independence plus indexed collection, `threads=1` is a valid oracle for every parallel run.

The `naive` and `calibrated` estimates and SEs usually agree bit-for-bit (zero error); `ipw` and `dr` differ at `O(1e-15)` because the Python reference sums logistic Newton gradients and Hessians through BLAS GEMM while the Rust core accumulates left-to-right in index order.

## Python API

```python
import assay_delayed_rust

estimates, standard_errors = assay_delayed_rust.run_replications(
    z, channel, selected, observed_time, observed_event,
    horizon, n_bins, threads=4,  # threads=None uses available parallelism; valid range 1..=64
)  # each returned array is float64 with shape (n_replications, 4): naive, ipw, dr, calibrated

digest = assay_delayed_rust.sha256_hex("canonical json string")  # str or bytes -> lowercase hex
info = assay_delayed_rust.engine_info()  # version, methods, max_threads, available_parallelism
```

Invalid input (mismatched array shapes, empty replication or population dimension, `threads` outside `1..=64`, `n_bins <= 0`, non-finite horizon) raises `ValueError`; no Rust panic unwinds into Python.

The study package provides a convenience bridge in `delayed_feedback_calibration.native_bridge`:

- `draw_delay_rows(config, delay, delay_index, replications, seed)` - NumPy draws for one delay level.
- `reference_batch(rows, config)` and `run_native_batch(rows, config, threads)` - Python reference and Rust kernel on identical rows, returning `(estimates, ses)` of shape `(R, 4)`.
- `build_run_summary(...)`, `canonical_json(...)`, `summary_digest(...)` - deterministic aggregation and SHA-256 receipt.
- `run_native_monte_carlo(config, delay_values=..., replications=..., seed=..., threads=...)` - full study loop with per-delay summaries and a combined `receipt_sha256`.

## Build and test

Requires a stable Rust toolchain (edition 2021) and Python >= 3.10. The pure-Python study and its five original tests work without the extension; the optional bridge test skips cleanly.

```bash
# From the repository root (non-editable wheel build, same path as CI)
python -m pip install ./native/delayed_feedback_rust

# For local development, either install editable or run maturin inside an active virtualenv
python -m pip install -e ./native/delayed_feedback_rust
# (cd native/delayed_feedback_rust && maturin develop --release)

# Rust unit tests (pure core, Python bindings gated behind the `python` feature)
cargo test --manifest-path native/delayed_feedback_rust/Cargo.toml
cargo fmt --manifest-path native/delayed_feedback_rust/Cargo.toml --check
cargo clippy --manifest-path native/delayed_feedback_rust/Cargo.toml --all-targets --features python -- -D warnings

# Python parity, invariance, property, and validation tests
pytest -q native/delayed_feedback_rust
```

Rust tests cover hand-computed Kaplan-Meier censoring and incidence values, linear solver and QR least squares, a small fixture generated from the Python reference (`< 1e-12`), the uncensored balanced-propensity identity `IPW = naive`, horizon monotonicity of the calibrated KM estimate, thread-count bit invariance, SHA-256 test vectors, and validation errors. Python tests cover pointwise parity over dropout levels `0.0, 0.2, 0.5, 0.75` (`n_rep = 16`, population `1500`, tolerance `1e-12`), exact reproduction of `simulate_replication` from extracted bridge inputs, thread invariance at `1, 2, 4, 8, 16` with identical summary dictionaries and SHA-256 digests, bounds and finiteness, the IPW/naive identity, horizon monotonicity, and `ValueError` paths.

[`.github/workflows/cross-platform.yml`](../../.github/workflows/cross-platform.yml) runs the native parity and thread-invariance tests weekly on `ubuntu-latest`, `windows-latest`, and `macos-latest` with Python 3.12.

## Benchmark

[`benchmarks/run_native_benchmark.py`](../../benchmarks/run_native_benchmark.py) compares the engine on equal footing on the study's full population (`n = 1500`, `horizon = 1.0`, `n_bins = 5`) with delay levels `0.0, 0.15, 0.3, 0.45, 0.6, 0.75` and `R = 20,000` replications per level by default:

```bash
python benchmarks/run_native_benchmark.py \
  --config selective_evaluation/delayed_feedback_calibration/configs/full.yaml \
  --output benchmarks/results

# Fast smoke check (R = 500, 2 delay levels), writes to a scratch directory
python benchmarks/run_native_benchmark.py --smoke --output results_smoke
```

Reported phases (never silently extrapolated; `measured_reps` and `repetitions` are columns in the CSVs):

- `numpy_draws` - drawing all `R` replication inputs once in NumPy (common to both engines).
- `python_estimator` - Python reference estimators on a measured subset (`--python-reps`, default 500 per delay).
- `python_full_simulate` - actual `simulate_replication` calls on a smaller subset (`--python-full-reps`, default 100 per delay), including the per-replication `true_theta` recalibration performed by the study CLI; throughput is normalized per replication.
- `rust` - the full `R` grid per delay at each thread count `1, 2, 4, 8, 16` after a warmup subset, with `--repetitions` (default 5) timed passes; median and IQR are reported.

Outputs written to `--output`: `native_benchmark_summary.csv` (per-delay and pooled rows; `median_s`, `iqr_s`, `throughput_reps_per_s`, `speedup_vs_python_estimator`, `speedup_vs_full_python`), `native_benchmark_raw_timings.csv` (every timed pass and warmup), `native_benchmark_parity.csv` (max absolute error per delay, method, and parameter), `manifest.json` (CPU, cores, OS, Python/NumPy/Rust versions, seed, workload, config snapshot, git commit, and `code_pin` SHA-256 digests of the estimator, bridge, Rust sources, `Cargo.lock`, benchmark script, and config), and two figures: `rust_speedup.png` and `rust_parity_and_scaling.png`. All CSV, JSON, and PNG files are written through a sibling temporary file with `flush()`, `os.fsync()`, and `os.replace()`.

The benchmark also verifies parity on the measured Python subset and checks that the SHA-256 of the Rust estimate and SE bytes is identical across all thread counts for every delay level; the manifest records `thread_invariant: true` and the per-delay hashes.

## Safety and limitations

- The estimator core in `src/lib.rs` is safe Rust with no `unsafe` blocks; `src/python.rs` is the only PyO3 boundary and owns all Python object access. Python bindings compile only with the `python` feature, which maturin enables.
- Only the estimator stage is accelerated. Draw generation stays in NumPy to preserve the reference data-generating process bit-for-bit; the benchmark reports draw, Python estimator, and Rust timings separately.
- A rank-deficient outcome design (for example fewer selected units than the five outcome-model columns) returns `ValueError` rather than a minimum-norm fallback; the study configurations (`population >= 300`) are far from this edge.
- Pointwise parity relies on IEEE-754 double arithmetic and standard `exp`/`sqrt`; it is enforced on the CI platforms rather than assumed for unlisted libm implementations.
- Parallel speedup depends on physical cores, memory bandwidth, and background load. Logical cores from SMT typically add less than a physical core; the benchmark reports medians with IQR error bars rather than single-run numbers.
