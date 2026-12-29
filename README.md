<p align="center">
  <img src="assets/assay-wordmark.svg" width="640" alt="Assay · Statistics">
</p>

<p align="center"><strong>Selective evaluation, censoring calibration, and budgeted audit simulations.</strong></p>

<p align="center">
  <a href="https://github.com/CaminoLSY/Assay-Statistics/actions/workflows/ci.yml"><img src="https://github.com/CaminoLSY/Assay-Statistics/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2A7B6F?style=flat-square" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-1B365D?style=flat-square" alt="Python 3.10+">
  <a href="https://github.com/CaminoLSY/Assay-Statistics/releases"><img src="https://img.shields.io/github/v/release/CaminoLSY/Assay-Statistics?style=flat-square" alt="Release"></a>
</p>

<p align="center">
  <a href="#studies">Studies</a> · <a href="#results">Results</a> · <a href="#native-rust-engine">Native engine</a> · <a href="RESULTS.md">All results</a> · <a href="REPRODUCIBILITY.md">Reproduce</a>
</p>

![Assay · Statistics study map](assets/assay-overview.svg)

## Studies

| Study | Setting | Result |
|---|---|---|
| [delayed_feedback_calibration](selective_evaluation/delayed_feedback_calibration/) | 16 dropout levels (`0–0.75`), `R = 300` | Naive bias `-0.050 → -0.228` (coverage `0.00`); IPW / DR / KM max abs bias `0.006`, coverage `0.92–1.00` |
| [budgeted_audit_allocation](selective_evaluation/budgeted_audit_allocation/) | 5 groups (`B=400`, `ICC=0.15`, `R=300`) | Pilot Neyman CI coverage `0.857` (nominal `0.95`); `0.75` at `ICC = 0.30` |

## Results

### Delayed feedback calibration

![Delayed feedback calibration](selective_evaluation/delayed_feedback_calibration/results/delayed_feedback.png)
*Bias, RMSE, 95% CI coverage, and reported half-width over 16 dropout levels (`n = 1,500`, `R = 300`; ±1.96 MC SE bands).*

### Budgeted audit allocation

![Audit policy metrics](selective_evaluation/budgeted_audit_allocation/results/policy_metrics.png)
*Estimation MSE and 95% CI coverage at `B = 400`, `ICC = 0.15`, `R = 300`.*

![Budget curves](selective_evaluation/budgeted_audit_allocation/results/budget_curve.png)
*Recall@B and MSE across budgets `B ∈ {150, 300, 600, 1000}` (`R = 100`).*

![ICC effect](selective_evaluation/budgeted_audit_allocation/results/icc_effect.png)
*MSE and mean CI half-width across `ICC ∈ [0, 0.3]`.*

All tables (16 dropout levels, budget and ICC sweeps): [RESULTS.md](RESULTS.md).

## Native Rust Engine

![Rust Monte Carlo estimator engine](assets/rust-mc-architecture.svg)

`native/delayed_feedback_rust` is an optional PyO3 + Rayon extension (`assay_delayed_rust`) that evaluates the four delayed-feedback estimators from the same NumPy-seeded draws. Outputs agree pointwise with the Python reference (`max |Rust - Python| < 1e-12`) and are bit-exact identical across thread counts because each replication is computed independently and collected by index; canonical JSON summaries are hashed into a SHA-256 run receipt. Build, test, and benchmark commands are in [native/delayed_feedback_rust/README.md](native/delayed_feedback_rust/README.md).

Pooled full run on AMD Ryzen 9 5950X (16 cores / 32 threads; delays `[0.0, 0.15, 0.3, 0.45, 0.6, 0.75]`, `R = 20,000` per delay = `120,000` replications, `n = 1,500`, 5 timed repetitions). Pointwise max error vs. the Python reference over the parity-check subset (`500` replications per delay, `3,000` total) was **`1.89e-15`** (`naive` and `calibrated KM` exact `0`); results and SHA-256 digests are bit-identical across all thread counts.

| Engine | Threads | Measured reps | Wall time (s), median [IQR] | Throughput (reps/s) | vs. Python estimators | vs. full Python `simulate_replication` |
|---|---:|---:|---:|---:|---:|---:|
| Python estimators only (on shared draws) | 1 (Python) | 3,000 | 19.182 (1 run) | 156.4 | 1.00× | 2.59× |
| Full Python `simulate_replication` | 1 (Python) | 600 | 9.952 (1 run) | 60.3 | — | 1.00× |
| NumPy draws (common input stage) | — | 120,000 | 29.840 (1 run) | 4,021.4 | — | — |
| Rust estimators (Rayon) | 1 | 120,000 | 50.541 [0.313] | 2,374.3 | **15.18×** | **39.38×** |
| Rust estimators (Rayon) | 4 | 120,000 | 12.936 [0.315] | 9,276.1 | **59.31×** | **153.86×** |
| Rust estimators (Rayon) | 16 | 120,000 | 4.823 [0.025] | 24,882.2 | **159.10×** | **412.70×** |

*Python timings use 500 estimator-only reps and 100 full-simulation reps per delay level (measured once on the quiet machine); Rust rows are medians of 5 runs on all 120,000 replications. Draw generation in NumPy (`4,021 reps/s`) is shared by Rust and not accelerated — full end-to-end Python-vs-Rust time is `draw + estimator`.*

![Rust estimator throughput and speedup](benchmarks/results/rust_speedup.png)
![Pointwise parity and parallel scaling](benchmarks/results/rust_parity_and_scaling.png)

Raw tables and manifest (`code_pin`, hardware, config): `benchmarks/results/` (`native_benchmark_summary.csv`, `native_benchmark_raw_timings.csv`, `native_benchmark_parity.csv`, `manifest.json`). Reproduce: [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Data

Synthetic simulations only; no external data, models, or weights.

## Quick start

CPU smoke run; full commands and seeds in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

```bash
python -m pip install -e selective_evaluation/delayed_feedback_calibration
cd selective_evaluation/delayed_feedback_calibration
python -m delayed_feedback_calibration.cli --config configs/smoke.yaml --output results_smoke
```

MIT License ([LICENSE](LICENSE)).

## 中文

选择性评测与预算审计仿真：流失延迟 0 → 0.75 时 naive 偏差 -0.050 → -0.228（覆盖率跌至 0.00），IPW / DR / KM 最大绝对偏差 0.006、覆盖率 0.92–1.00；预算审计中 pilot Neyman 区间覆盖 0.857（名义 0.95）。全表见 [RESULTS.md](RESULTS.md)。另含可选 Rust 原生估计引擎（PyO3 + Rayon）：与 Python 参考逐点误差 < 1e-12、不同线程数结果逐位一致，并生成 SHA-256 运行摘要，Ryzen 9 5950X 全量实测：12 万次仿真计时，其中 3,000 次逐点对拍最大误差 1.89e-15；单线程 Rust 估计核快 15.2×（全流程口径 39.4×），16 线程估计核快 159.1×（全流程口径 412.7×，不含共享的 NumPy 抽样阶段），1–16 线程输出逐比特一致。详见 [native/delayed_feedback_rust/README.md](native/delayed_feedback_rust/README.md)。
