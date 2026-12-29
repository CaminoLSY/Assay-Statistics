<p align="center">
  <img src="assets/assay-wordmark.svg" width="640" alt="Assay · Statistics">
</p>

<p align="center"><strong>Selective evaluation, censoring calibration, budgeted audit simulations, and adaptive bandit inference.</strong></p>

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
| [adaptive_bandit_inference](adaptive_inference/adaptive_bandit_inference/) | 2-arm Bernoulli (`μ0=0.45, μ1=0.55`), `T=2,000`, `R=10,000` | Adaptive AIPW & time-uniform CS vs. naive peeked CIs (see below) |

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

### Adaptive bandit inference

<!-- ADAPTIVE_RESULTS -->

Protocol, formulas, and output schema: [adaptive_inference/adaptive_bandit_inference/README.md](adaptive_inference/adaptive_bandit_inference/README.md) and [RESULTS.md](RESULTS.md).

## Native Rust Engine

![Rust Monte Carlo engine architecture](assets/rust-mc-architecture.svg)

`native/delayed_feedback_rust` is an optional PyO3 + Rayon extension (`assay_delayed_rust`) with two verified paths sharing one pure safe-Rust estimator kernel (`naive`, `ipw`, `dr`, `calibrated` plus standard errors):

- **Pre-drawn NumPy inputs** (`run_replications`): consumes the same NumPy-seeded per-replication arrays as the Python reference and matches it pointwise (`max |Rust - Python| < 1e-12` on estimates and SEs).
- **Native Philox4x32-10 draws** (`run_native_e2e`): fused draw + estimator in Rayon using counter-based streams (one counter range per replication, keyed from the seed and delay value) and reusable per-worker scratch buffers, with no per-replication heap allocations. Native draws use a different RNG than NumPy, so this path is verified by statistical equivalence to the same DGP and analytic `true_theta` within Monte Carlo uncertainty, plus exact thread-count invariance of both arrays and canonical-JSON SHA-256 receipts.

Both paths collect per-replication results by index in an explicit Rayon pool, so outputs are bit-exact identical for every thread count and independent of scheduling. The benchmark measures **matched-scope end-to-end (draw + estimate)** wall time on the exact same full `R` replications per delay level and trial for every engine (no subsets or extrapolation); pre-drawn `from_arrays` timings are reported only as a clearly separated diagnostic. Build, test, and benchmark commands are in [native/delayed_feedback_rust/README.md](native/delayed_feedback_rust/README.md).

The [adaptive bandit inference](adaptive_inference/adaptive_bandit_inference/) study likewise ships a self-contained PyO3 + Rayon engine (`adaptive_bandit_inference._core`) with the same verification contract: identical seeded uniform arrays for the Python reference and Rust kernel (pointwise parity `< 1e-12` plus exact bitmask and flag equality) and bit-exact thread-count invariance with a SHA-256 digest over all output arrays.

<!-- BENCHMARK_RESULTS -->

Raw tables and manifest (`code_pin`, hardware, config): `benchmarks/results/` (`end_to_end_summary.csv`, `end_to_end_by_delay.csv`, `native_benchmark_summary.csv`, `native_benchmark_trials.csv`, `native_benchmark_parity.csv`, `native_statistical_equivalence.csv`, `manifest.json`) with figures `end_to_end_speedup.png`, `end_to_end_throughput.png`, and `native_equivalence.png`. Reproduce: [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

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

选择性评测与预算审计仿真：流失延迟 0 → 0.75 时 naive 偏差 -0.050 → -0.228（覆盖率跌至 0.00），IPW / DR / KM 最大绝对偏差 0.006、覆盖率 0.92–1.00；预算审计中 pilot Neyman 区间覆盖 0.857（名义 0.95）。全表见 [RESULTS.md](RESULTS.md)。另含可选 Rust 原生引擎（PyO3 + Rayon），两条路径共用同一纯安全 Rust 估计核：共享 NumPy 抽样的 `run_replications` 与 Python 参考逐点误差 < 1e-12；原生 Philox4x32-10 计数流融合抽样与估计的 `run_native_e2e` 为每次重复分配独立计数流并复用线程内 scratch 缓冲（无逐重复堆分配），以同一 DGP 与解析 `true_theta` 的统计等价性及不同线程数结果与 SHA-256 摘要逐位一致验证。基准在相同全量 `R` 次重复上对比两种引擎的端到端（抽样 + 估计）耗时，不做子集外推；预抽样数组的仅估计耗时作为独立诊断单列。详见 [native/delayed_feedback_rust/README.md](native/delayed_feedback_rust/README.md)。

新增自适应 bandit 分配与随时有效（anytime-valid）推断研究（两臂 Bernoulli，`T = 2,000`，`R = 10,000`）：比较朴素均值差、IPW 与使用可预测结果均值的在线 AIPW，并对照固定 Wald 区间与高斯混合 e-值随时有效置信序列；含 Python 参考与 Rust Rayon 引擎逐点一致（最大误差 0.0）及线程数不变性验证。详见 [adaptive_inference/adaptive_bandit_inference/README.md](adaptive_inference/adaptive_bandit_inference/README.md)。
