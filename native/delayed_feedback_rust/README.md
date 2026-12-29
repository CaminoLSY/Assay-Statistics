# Native Rust engine (`assay-delayed-rust`)

Standalone maturin/PyO3 extension module (`assay_delayed_rust`) for the [delayed feedback calibration study](../../selective_evaluation/delayed_feedback_calibration/README.md). One pure safe-Rust estimator kernel evaluates the four estimators (`naive`, `ipw`, `dr`, `calibrated`) with standard errors in parallel with Rayon and serves two verification paths:

1. **Pre-drawn NumPy inputs** (`run_replications`): consumes the same per-replication NumPy arrays as the Python reference and agrees pointwise (`max |Rust - Python| < 1e-12`, typically `O(1e-15)`).
2. **Native Philox4x32-10 draws** (`run_native_e2e`): draws from the same probability model in pure Rust and fuses draw + estimation in Rayon with reusable per-worker scratch buffers (no heap allocations inside the per-replication loop). Native draws use a different RNG than NumPy, so this path is verified by statistical equivalence to the same DGP and analytic `true_theta`, plus exact thread-count invariance.

Both paths collect per-replication results by index, so outputs are bit-exact identical for every valid thread count (`1..=256`). Canonical JSON summaries are hashed with SHA-256 inside the native core to produce a run receipt.

![Rust Monte Carlo engine architecture](../../assets/rust-mc-architecture.svg)

## Design

### Shared pure-Rust estimator kernel

For each replication the estimator computes the same operations as `delayed_feedback_calibration.estimators.estimate_from_inputs`:

- `naive`: observed event fraction among selected units;
- `ipw`: Newton logistic selection propensity on `[1, z, c, z*c]` with `1e-3` L2 penalty on non-intercept terms, Kaplan-Meier censoring survival `G(t)` clipped to `[0.02, 1.0]`, inverse-propensity × inverse-censoring weights;
- `dr`: weighted linear probability outcome model on `[1, c, z, z^2, c*z]` fit by Householder QR on the IPCW pseudo-outcome, then the AIPW correction;
- `calibrated`: population-weighted binned Kaplan-Meier incidence at the horizon (`n_bins` quantile bins of the fitted propensity score) with Greenwood variance.

### Path A: pre-drawn NumPy arrays (`run_replications`)

Per-replication arrays (`z`, `channel`, `selected`, `observed_time`, `observed_event`) are produced by `draw_replication_inputs` with the study seed rule `seed + 10000 * delay_index + rep` and NumPy's `default_rng`. The extension copies the contiguous 2-D `(R, n)` views into owned buffers, releases the GIL, and runs the estimator kernel in a Rayon pool. Because both engines consume bit-for-bit identical inputs, this path is the pointwise parity oracle (`< 1e-12`; `naive` and `calibrated` usually differ by exactly `0`, while `ipw` and `dr` differ at `O(1e-15)` because Python accumulates Newton gradients/Hessians through BLAS GEMM while Rust accumulates left-to-right in index order).

### Path B: native Philox4x32-10 streams and fused draw + estimate

- **DGP (`src/dgp.rs`)**: faithful pure-Rust port of `draw_replication_inputs`. Binary channel from normalized `share` weights; `z ~ N(0, 1)` by Box-Muller; event time `T ~ Exponential(rate)`, `rate = clip(base_rate[c] * exp(risk_slope * z), 0.05, 10.0)`; with probability `delay` follow-up is `Uniform(0, horizon)`, otherwise `horizon`; selection probability `sigmoid(clip(select_intercept[c] + select_slope[c] * z, -30, 30))`; observed time `min(T, follow-up)` and observed event `T <= follow-up and T <= horizon`, zeroed for unselected units. Each unit consumes a fixed seven double-precision uniforms, so the stream layout does not depend on branches.
- **RNG (`src/philox.rs`)**: canonical [Random123 Philox4x32-10](https://github.com/DEShawResearch/random123) (`M0 = 0xD2511F53`, `M1 = 0xCD9E8D57`, key bumps `W0 = 0x9E3779B9`, `W1 = 0xBB67AE85`; per round `(hi0, lo0) = M0 * c0`, `(hi1, lo1) = M1 * c2`, next state `[hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0]`; key advances by `(W0, W1)` before each round after the first). Unit tests cross-check three published Random123 `philox4x32` 10-round known-answer vectors (zero counter/key, all-ones, and digits of pi).
- **Independent streams**: for delay `d`, the 64-bit seed is mixed with the IEEE-754 bits of `d` (`seed xor delay_bits * 0x9E3779B97F4A7C15`, with `-0.0` normalized to `+0.0`) and expanded by two SplitMix64 calls into the two 32-bit key words. Replication `rep` uses counter `[rep_lo, rep_hi, block, 0]` where `block = 0, 1, 2, ...` increments per four-word Philox block. Every replication therefore owns a disjoint counter range determined only by `(seed, delay, rep)`, independent of thread count, scheduling, and sibling delay levels.
- **Uniform conversion**: two consecutive 32-bit Philox words are assembled into a 64-bit word; the closed uniform is `(word >> 11) * 2^-53` in `[0, 1)` and the open uniform for logarithms is `((word >> 11) + 0.5) * 2^-53` in `(0, 1)`, so `-ln(u)` and Box-Muller normals are always finite. Native Philox draws are statistically equivalent to, not bit-identical with, NumPy PCG64 draws.
- **Scratch reuse (`src/lib.rs`)**: `Scratch` allocates all per-replication arrays and estimator work buffers once per Rayon worker via `(0..R).into_par_iter().map_init(|| Scratch::new(n, n_bins), |scratch, rep| { draw_into(...); estimate_scratch(...) })`. Sorting uses `sort_unstable_by` on a strict total-order key (time, original index), so it allocates no temporary buffer and preserves the exact order of the Python stable sort. No heap allocation occurs inside the per-replication loop after scratch initialization; scratch state is fully overwritten each replication, so reuse cannot change results.
- **Order-preserving output and receipts**: indexed parallel collection preserves replication order and no floating-point reduction crosses replications. `threads = 1, 3, 7` (and any count up to `256`) return byte-identical estimate/SE arrays and identical summary dictionaries and SHA-256 receipts.

## Verification tiers and tests

- **Tier 1 pointwise parity** (`run_replications` / `from_arrays` path): `estimate_one` vs Python `estimate_from_inputs` on identical NumPy draws; max absolute difference `< 1e-12` across all methods, delays, estimates, and SEs.
- **Tier 2 statistical equivalence** (native Philox path): native bias vs analytic `true_theta` and Python DGP bias/coverage agree within Monte Carlo uncertainty; `naive` bias degrades with delay in both engines while `ipw`, `dr`, and `calibrated` stay near the truth. (Calibrated KM retains the study's small finite-sample binning bias, and IPW coverage is conservative, as in the Python reference; equivalence tests therefore compare engines within MC error and test zero-bias only for IPW/DR.)
- **Thread invariance**: native e2e arrays are `np.array_equal` and byte-identical for `threads = 1, 3, 7`; summary dictionaries, canonical JSON, and SHA-256 receipts match. Rust unit tests also check bit equality for `threads = 1, 2, 3, 8`.

```bash
# From the repository root (non-editable wheel build, same path as CI)
python -m pip install ./native/delayed_feedback_rust

# Local development: editable install or maturin inside an active virtualenv
python -m pip install -e ./native/delayed_feedback_rust

# Rust checks (pure core; Python bindings gated behind the `python` feature)
cargo fmt --manifest-path native/delayed_feedback_rust/Cargo.toml --check
cargo clippy --manifest-path native/delayed_feedback_rust/Cargo.toml --all-targets --features python -- -D warnings
cargo test --manifest-path native/delayed_feedback_rust/Cargo.toml --locked

# Python parity, statistical equivalence (< 10 s), invariance, and validation tests
pytest -q native/delayed_feedback_rust
```

Rust tests cover Philox known-answer vectors, SplitMix64 key derivation, open/closed uniform ranges over 100,000 draws, stream determinism/disjointness, analytic event-time and `true_theta` sanity checks for the native DGP, scratch reuse vs fresh scratch and `estimate_one`, thread-count bit invariance, delay-order independence, validation errors, summary arithmetic, hand-computed Kaplan-Meier and least-squares checks, a Python-reference fixture (`< 1e-12`), the uncensored balanced-propensity identity `IPW = naive`, horizon monotonicity, and SHA-256 test vectors. Python tests cover pointwise parity over delays `0.0, 0.2, 0.5, 0.75`, statistical equivalence (`R_native = 10,000`, `R_python = 2,000`, delays `0.0` and `0.5`), exact thread-count equality and receipt consistency (`threads = 1, 3, 7`), bounds/finiteness, `ValueError` paths, and bridge integration.

[`.github/workflows/cross-platform.yml`](../../.github/workflows/cross-platform.yml) runs the native parity and thread-invariance tests weekly on `ubuntu-latest`, `windows-latest`, and `macos-latest` with Python 3.12.

## Python API

```python
import assay_delayed_rust

# Path A: pre-drawn NumPy arrays -> (estimates, standard_errors), each (R, 4)
estimates, standard_errors = assay_delayed_rust.run_replications(
    z, channel, selected, observed_time, observed_event,
    horizon, n_bins, threads=4,  # threads=None uses available parallelism; valid range 1..=256
)

# Path B: fused native draw + estimate -> dict
result = assay_delayed_rust.run_native_e2e(
    seed=0,
    population=1500,
    n_replications=2000,
    delays=[0.0, 0.25, 0.5, 0.75],
    horizon=1.0,
    n_bins=5,
    share0=0.45, share1=0.55,
    base_rate0=0.7, base_rate1=1.5,
    select_intercept0=1.5, select_intercept1=-0.4,
    select_slope0=0.6, select_slope1=-0.6,
    risk_slope=0.5,
    threads=8,
)
# result["methods"] == ["naive", "ipw", "dr", "calibrated"]
# result["delays"] == [0.0, 0.25, 0.5, 0.75]
# result["estimates"] and result["standard_errors"]: float64 arrays (D, R, 4)

# Summary helper: per-delay bias/rmse/mean_estimate/mean_se/coverage + SHA-256 receipt
summary = assay_delayed_rust.summarize_native_e2e(
    result["estimates"], result["standard_errors"], result["delays"],
    theta_true, result_horizon, result_n_bins,
)
# summary["delays"] follows the build_run_summary schema; summary["receipt_json"]
# canonicalizes {"schema", "theta_true", "delays"} with Python json.dumps
# (sort_keys=True, separators=(",", ":"), allow_nan=False); summary["receipt_sha256"] is its SHA-256.

digest = assay_delayed_rust.sha256_hex("canonical json string")  # str or bytes -> lowercase hex
info = assay_delayed_rust.engine_info()  # version, methods, max_threads=256, rng="philox4x32-10"
```

The Rust binding validates all scalar ranges (`population >= 10`, `0 <= delay < 1`, finite positive `horizon`, `n_bins >= 1`, `n_replications >= 1`, `threads` in `1..=256`, finite channel parameters, non-negative shares with positive sum, positive base rates) and raises `ValueError` rather than panicking. Invalid shapes, empty arrays, negative seeds, or non-finite values also raise Python exceptions.

The study package exposes matching bridge helpers in `delayed_feedback_calibration.native_bridge` (which also repeats the scalar validation in Python before calling the extension):

- `draw_delay_rows`, `reference_batch`, `run_native_batch` - NumPy draws and both engines on identical pre-drawn rows (Path A).
- `run_native_e2e(config, delays, replications=..., seed=..., threads=...)` - Path B, returning `methods`, `delays`, `estimates`, `standard_errors`.
- `summarize_native_e2e(...)`, `build_run_summary(...)`, `canonical_json(...)`, `summary_digest(...)` - deterministic summaries and SHA-256 receipts.
- `run_native_monte_carlo(config, ...)` - Path A study loop over NumPy draws; `run_native_monte_carlo_e2e(config, ...)` - Path B study loop with native Philox draws, same receipt layout.

## Benchmark

[`benchmarks/run_native_benchmark.py`](../../benchmarks/run_native_benchmark.py) measures **matched-scope end-to-end (draw + estimate)** wall time on the exact same full workload for every engine, with no subsets and no extrapolation:

- Defaults: delay levels `[0.0, 0.25, 0.5, 0.75]`, `R = 2,000` replications per level (`8,000` replications measured per engine per trial), `n = 1,500`, `horizon = 1.0`, `n_bins = 5`, seed `0`, Rust threads `[1, 2, 4, 8, 16]`.
- `python_full`: `draw_replication_inputs` + `estimate_from_inputs` (all four estimators and SEs) for all `R` replications of every delay level, 3 timed repetitions per level; study seed rule `seed + 10000 * delay_index + rep`. The shared analytic `true_theta(config)` is computed once before timing; `simulate_replication`'s per-call recalibration of that same constant is excluded from both engines' timed regions (the script checks exact equality of the timed Python path with `simulate_replication` once outside timing).
- `rust_native_e2e`: `run_native_e2e` on `R` replications per level at each thread count, 5 timed repetitions per level and thread count, including the fused draw + estimator call. Every trial time is written to `native_benchmark_trials.csv`; pooled trial times are sums over delay levels.
- `speedup_vs_python_full = python_full_median_s / engine_median_s` on pooled totals; `throughput_reps_per_s = measured_reps_total / median_s`. Matched per-level rows are in `end_to_end_by_delay.csv`.
- Diagnostics (`stage = "estimator_only_on_numpy_draws"`): NumPy draws alone and the pre-drawn `from_arrays` Rust estimator kernel at threads 1 and 16. They are separated with their own `stage` column and never enter headline speedups.
- Verification outputs: `native_benchmark_parity.csv` (Tier 1 pointwise parity, full defaults `500` replications × `6` delays, tolerance `< 1e-12`), `native_statistical_equivalence.csv` (Tier 2 bias/coverage with MC SEs and z-scores computed from the recorded trial-0 outputs of both engines), and exact array/digest thread-invariance checks recorded in `manifest.json`.

```bash
# Full matched-scope run (several minutes; roughly 8-10 minutes expected on a 16-core Ryzen 9 5950X)
python benchmarks/run_native_benchmark.py \
  --config selective_evaluation/delayed_feedback_calibration/configs/full.yaml \
  --output benchmarks/results

# Fast smoke check (R = 200, 2 delay levels, 2 Python trials, 3 Rust trials), scratch directory outside the repo
python benchmarks/run_native_benchmark.py --smoke --output /path/to/scratch
```

CLI overrides: `--replications`, `--delays`, `--threads`, `--repetitions`, `--python-repetitions`, `--parity-reps`.

Outputs written atomically (sibling temp file, `flush`, `os.fsync`, `os.replace`) to `--output`: `end_to_end_summary.csv` and the identical `native_benchmark_summary.csv` (pooled matched-scope rows plus clearly separated diagnostic rows), `end_to_end_by_delay.csv`, `native_benchmark_trials.csv` (every timed trial), `native_benchmark_parity.csv`, `native_statistical_equivalence.csv`, `manifest.json` (CPU, physical/logical cores, RAM, OS, Python/NumPy/pandas/matplotlib/Rust versions, git commit, seed, `theta_true` by delay, workload, config snapshot, parity max error, thread-invariance flags and per-delay output SHA-256 digests, `code_pin` SHA-256 of estimator/bridge/Rust sources/`Cargo.lock`/benchmark script/config, and relative output names), and three figures: `end_to_end_speedup.png`, `end_to_end_throughput.png`, and `native_equivalence.png`.

An earlier estimator-only comparison omitted NumPy draw time on the Rust side and was superseded by this matched-scope end-to-end protocol.

Matched-scope end-to-end results (tables generated into `benchmarks/results/`; see root README for the full table and figures):

| Engine | Threads | Measured reps | Wall time (s), median [IQR] | Throughput (reps/s) | End-to-end speedup vs. Python full |
|---|---:|---:|---:|---:|---:|
| Python full (draw + estimate) | — | 8000 | 46.4329 [0.1279] | 172.3 | 1.00× |
| Rust native Philox e2e (draw + estimate) | 1 | 8000 | 4.8205 [0.0501] | 1,659.6 | 9.63× |
| Rust native Philox e2e (draw + estimate) | 2 | 8000 | 2.4559 [0.0394] | 3,257.4 | 18.91× |
| Rust native Philox e2e (draw + estimate) | 4 | 8000 | 1.1003 [0.0868] | 7,270.7 | 42.20× |
| Rust native Philox e2e (draw + estimate) | 8 | 8000 | 0.4493 [0.0360] | 17,805.4 | 103.34× |
| Rust native Philox e2e (draw + estimate) | 16 | 8000 | 0.3601 [0.0075] | 22,214.4 | 128.93× |

## Safety and limitations

- All Rust core modules (`src/lib.rs`, `src/philox.rs`, `src/dgp.rs`) are safe Rust with no `unsafe` blocks; `src/python.rs` is the only PyO3 boundary and owns all Python object access. Python bindings compile only with the `python` feature, which maturin enables.
- Native draws come from Philox4x32-10 while the Python reference uses NumPy PCG64, so the two draw streams are not bit-identical by design; equivalence is statistical, not pointwise. Pointwise `< 1e-12` parity applies to the shared pre-drawn array path.
- A rank-deficient outcome design (for example fewer selected units than the five outcome-model columns) returns `ValueError` rather than a minimum-norm fallback; the study configurations (`population >= 300`) are far from this edge. `run_native_e2e` requires `population >= 10`.
- Pointwise parity relies on IEEE-754 double arithmetic and standard `exp`/`sqrt`; it is enforced on the CI platforms rather than assumed for unlisted libm implementations.
- Calibrated KM has a small finite-sample binning bias and IPW intervals are conservative in this design (as measured in the Python study); the equivalence table and figure report them without adjustment.
- Parallel speedup depends on physical cores, memory bandwidth, and background load, especially on shared machines. The benchmark reports the median of repeated full-workload trials with min/max ranges and records every individual trial.
