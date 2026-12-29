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

Seed-deterministic Monte Carlo (`R = 10,000` per regime × policy cell, `T = 2,000`; Python reference and Rust pointwise error `0.0` on parity subset):

- **Final-`T` estimation under adaptive assignment (`alt_effect`, `Δ = 0.10`)**: naive bias `+0.00204 ± 0.00025` (~8 MC SE); IPW `+0.00010 ± 0.00036`; online AIPW `+0.00008 ± 0.00026`.
- **Simultaneous coverage across `K` peeks (`null_effect`, adaptive policy)**: naive Wald `0.9499` (`K = 1`) → `0.4963` (`K = 100`); AIPW Wald `0.9530` → `0.5661`; time-uniform CS `1.0000` → `1.0000`.
- **All-`t` violation rate `P(∃ t : true Δ excluded)`** across `t = 1..T` (`2,000` steps): AIPW fixed Wald reaches `0.78–0.83` (far above `0.05`), whereas time-uniform CS records **`0 / 10,000` (`0.0000`)** — conservative due to the Hoeffding variance bound (`V = B²`), documented in Limitations.

![adaptive_bias_and_width.png](adaptive_inference/adaptive_bandit_inference/results/adaptive_bias_and_width.png)

![simultaneous_coverage_vs_peeks.png](adaptive_inference/adaptive_bandit_inference/results/simultaneous_coverage_vs_peeks.png)

Protocol, formulas, and output schema: [adaptive_inference/adaptive_bandit_inference/README.md](adaptive_inference/adaptive_bandit_inference/README.md) and [RESULTS.md](RESULTS.md).

## Native Rust Engine

![Rust Monte Carlo engine architecture](assets/rust-mc-architecture.svg)

`native/delayed_feedback_rust` is an optional PyO3 + Rayon extension (`assay_delayed_rust`) with two verified paths sharing one pure safe-Rust estimator kernel (`naive`, `ipw`, `dr`, `calibrated` plus standard errors):

- **Pre-drawn NumPy inputs** (`run_replications`): consumes the same NumPy-seeded per-replication arrays as the Python reference and matches it pointwise (`max |Rust - Python| < 1e-12` on estimates and SEs).
- **Native Philox4x32-10 draws** (`run_native_e2e`): fused draw + estimator in Rayon using counter-based streams (one counter range per replication, keyed from the seed and delay value) and reusable per-worker scratch buffers, with no per-replication heap allocations. Native draws use a different RNG than NumPy, so this path is verified by statistical equivalence to the same DGP and analytic `true_theta` within Monte Carlo uncertainty, plus exact thread-count invariance of both arrays and canonical-JSON SHA-256 receipts.

Both paths collect per-replication results by index in an explicit Rayon pool, so outputs are bit-exact identical for every thread count and independent of scheduling. The benchmark measures **matched-scope end-to-end (draw + estimate)** wall time on the exact same full `R` replications per delay level and trial for every engine (no subsets or extrapolation); pre-drawn `from_arrays` timings are reported only as a clearly separated diagnostic. Build, test, and benchmark commands are in [native/delayed_feedback_rust/README.md](native/delayed_feedback_rust/README.md).

The [adaptive bandit inference](adaptive_inference/adaptive_bandit_inference/) study likewise ships a self-contained PyO3 + Rayon engine (`adaptive_bandit_inference._core`) with the same verification contract: identical seeded uniform arrays for the Python reference and Rust kernel (pointwise parity `< 1e-12` plus exact bitmask and flag equality) and bit-exact thread-count invariance with a SHA-256 digest over all output arrays.

Full matched-scope run on AMD Ryzen 9 5950X (`R = 2,000` per delay level × 4 levels = `8,000` measured end-to-end replications per engine per trial; Python timed on all `8,000` in each of 3 trials, Rust on all `8,000` in 5 trials — no subset extrapolation). Draw and estimate are both included on every row below:

| Engine | Threads | Measured reps | Wall time (s), median [IQR] | Throughput (reps/s) | End-to-end speedup vs. Python full |
|---|---:|---:|---:|---:|---:|
| Python full (draw + estimate) | — | 8000 | 46.4329 [0.1279] | 172.3 | 1.00× |
| Rust native Philox e2e (draw + estimate) | 1 | 8000 | 4.8205 [0.0501] | 1,659.6 | 9.63× |
| Rust native Philox e2e (draw + estimate) | 2 | 8000 | 2.4559 [0.0394] | 3,257.4 | 18.91× |
| Rust native Philox e2e (draw + estimate) | 4 | 8000 | 1.1003 [0.0868] | 7,270.7 | 42.20× |
| Rust native Philox e2e (draw + estimate) | 8 | 8000 | 0.4493 [0.0360] | 17,805.4 | 103.34× |
| Rust native Philox e2e (draw + estimate) | 16 | 8000 | 0.3601 [0.0075] | 22,214.4 | 128.93× |

Component-only diagnostics (excluded from headline speedups; `numpy_draws` and pre-drawn `rust_from_arrays`):

| Diagnostic component (not end-to-end) | Threads | Throughput (reps/s) |
|---|---:|---:|
| `numpy_draws` | — | 4,386.4 |
| `rust_from_arrays` | 1 | 2,401.2 |
| `rust_from_arrays` | 16 | 22,943.7 |

Pointwise parity on the shared NumPy-input path (`500 × 6` check): max abs error `1.89e-15`; native end-to-end outputs and SHA-256 summary digests are bit-identical across thread counts `1–16`.

![end_to_end_speedup.png](benchmarks/results/end_to_end_speedup.png)

![end_to_end_throughput.png](benchmarks/results/end_to_end_throughput.png)

![native_equivalence.png](benchmarks/results/native_equivalence.png)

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

选择性评测与预算审计仿真：流失延迟 0 → 0.75 时 naive 偏差 -0.050 → -0.228（覆盖率跌至 0.00），IPW / DR / KM 最大绝对偏差 0.006、覆盖率 0.92–1.00；预算审计中 pilot Neyman 区间覆盖 0.857（名义 0.95）。全表见 [RESULTS.md](RESULTS.md)。另含可选 Rust 原生引擎（PyO3 + Rayon），两条路径共用同一纯安全 Rust 估计核：共享 NumPy 抽样的 `run_replications` 与 Python 参考逐点误差 < 1e-12；原生 Philox4x32-10 计数流融合抽样与估计的 `run_native_e2e` 为每次重复分配独立计数流并复用线程内 scratch 缓冲（无逐重复堆分配），以同一 DGP 与解析 `true_theta` 的统计等价性及不同线程数结果与 SHA-256 摘要逐位一致验证。基准在相同全量 `R=8,000` 次重复上实测端到端（抽样+估计）耗时、不外推：Python 中位数 46.43s，原生 Rust 1 线程 4.82s（9.63×）、16 线程 0.360s（128.93×，端到端口径）详见 [native/delayed_feedback_rust/README.md](native/delayed_feedback_rust/README.md)。

新增自适应 bandit 分配与随时有效（anytime-valid）推断研究（两臂 Bernoulli，`T = 2,000`，`R = 10,000`）：比较朴素均值差、IPW 与使用可预测结果均值的在线 AIPW，并对照固定 Wald 区间与高斯混合 e-值随时有效置信序列；Python 参考与 Rust 逐点误差为 0。实测偷看次数 K=1→100 时固定 Wald 同时覆盖率从 ~0.95 跌至 0.50–0.57（AIPW Wald）/ 0.50–0.61（朴素 Wald），而 AIPW 时间一致 CS 保持 1.000（Hoeffding 保守界使宽度偏大、覆盖偏保守）；自适应下朴素均值偏差 +0.00204（约 8 MC SE），AIPW 偏差 +0.00008。详见 [adaptive_inference/adaptive_bandit_inference/README.md](adaptive_inference/adaptive_bandit_inference/README.md)。
