# Results

Full numerical tables for the three simulation studies in Assay. Every value is read from the committed `results/` files; commands and environments are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## 1. Delayed feedback calibration

Protocol: 1,500 units per replication with a binary channel and continuous risk score; selection into the observed log depends on channel and score; event times are exponential with channel/score-dependent rates; a fraction `delay` of selected units drops out early (uniform censoring before horizon `H = 1.0`). Target: population event probability by `H`. Four estimators: `naive`, `ipw`, `dr`, and `calibrated`. 16 delay levels from 0.00 to 0.75 in steps of 0.05, 300 replications per level, seed 0. Config: `selective_evaluation/delayed_feedback_calibration/configs/full.yaml`.

### Bias and empirical 95% CI coverage (cell = bias / coverage)

| Delay | Naive | IPW | DR (AIPW) | Calibrated KM |
|---:|---|---|---|---|
| 0.00 | -0.050 / 0.143 | -0.001 / 1.000 | -0.001 / 0.967 | -0.005 / 0.953 |
| 0.05 | -0.060 / 0.063 | 0.001 / 1.000 | 0.001 / 0.963 | -0.003 / 0.943 |
| 0.10 | -0.071 / 0.017 | 0.001 / 1.000 | 0.000 / 0.970 | -0.003 / 0.950 |
| 0.15 | -0.084 / 0.000 | 0.000 / 1.000 | 0.000 / 0.947 | -0.004 / 0.927 |
| 0.20 | -0.096 / 0.000 | 0.000 / 1.000 | 0.000 / 0.967 | -0.004 / 0.937 |
| 0.25 | -0.109 / 0.000 | 0.000 / 0.997 | 0.000 / 0.980 | -0.004 / 0.947 |
| 0.30 | -0.121 / 0.000 | -0.001 / 1.000 | -0.001 / 0.953 | -0.005 / 0.920 |
| 0.35 | -0.133 / 0.000 | -0.001 / 0.997 | -0.001 / 0.967 | -0.005 / 0.927 |
| 0.40 | -0.146 / 0.000 | -0.002 / 0.997 | -0.002 / 0.967 | -0.005 / 0.947 |
| 0.45 | -0.157 / 0.000 | -0.001 / 1.000 | -0.001 / 0.977 | -0.005 / 0.953 |
| 0.50 | -0.169 / 0.000 | -0.000 / 0.993 | -0.000 / 0.950 | -0.004 / 0.933 |
| 0.55 | -0.182 / 0.000 | -0.001 / 0.990 | -0.001 / 0.967 | -0.005 / 0.933 |
| 0.60 | -0.194 / 0.000 | -0.001 / 0.997 | -0.002 / 0.973 | -0.006 / 0.933 |
| 0.65 | -0.204 / 0.000 | 0.001 / 0.990 | 0.000 / 0.983 | -0.003 / 0.927 |
| 0.70 | -0.218 / 0.000 | -0.001 / 0.990 | -0.001 / 0.963 | -0.006 / 0.933 |
| 0.75 | -0.228 / 0.000 | 0.001 / 1.000 | 0.001 / 0.967 | -0.004 / 0.943 |

### RMSE and mean reported 95% CI half-width (cell = RMSE / 1.96 × mean SE)

| Delay | Naive | IPW | DR (AIPW) | Calibrated KM |
|---:|---|---|---|---|
| 0.00 | 0.0520 / 0.0324 | 0.0155 / 0.0532 | 0.0154 / 0.0326 | 0.0162 / 0.0302 |
| 0.05 | 0.0621 / 0.0325 | 0.0172 / 0.0540 | 0.0170 / 0.0336 | 0.0174 / 0.0306 |
| 0.10 | 0.0733 / 0.0326 | 0.0167 / 0.0545 | 0.0165 / 0.0348 | 0.0167 / 0.0312 |
| 0.15 | 0.0860 / 0.0328 | 0.0183 / 0.0555 | 0.0179 / 0.0360 | 0.0178 / 0.0319 |
| 0.20 | 0.0974 / 0.0328 | 0.0178 / 0.0559 | 0.0176 / 0.0370 | 0.0179 / 0.0323 |
| 0.25 | 0.1102 / 0.0330 | 0.0182 / 0.0570 | 0.0180 / 0.0382 | 0.0173 / 0.0327 |
| 0.30 | 0.1224 / 0.0330 | 0.0189 / 0.0577 | 0.0190 / 0.0394 | 0.0185 / 0.0333 |
| 0.35 | 0.1345 / 0.0330 | 0.0202 / 0.0587 | 0.0199 / 0.0409 | 0.0196 / 0.0342 |
| 0.40 | 0.1471 / 0.0330 | 0.0192 / 0.0597 | 0.0189 / 0.0423 | 0.0187 / 0.0349 |
| 0.45 | 0.1582 / 0.0330 | 0.0188 / 0.0607 | 0.0186 / 0.0436 | 0.0193 / 0.0358 |
| 0.50 | 0.1694 / 0.0330 | 0.0217 / 0.0617 | 0.0218 / 0.0453 | 0.0205 / 0.0366 |
| 0.55 | 0.1826 / 0.0330 | 0.0223 / 0.0632 | 0.0223 / 0.0470 | 0.0217 / 0.0378 |
| 0.60 | 0.1947 / 0.0329 | 0.0224 / 0.0644 | 0.0223 / 0.0487 | 0.0216 / 0.0388 |
| 0.65 | 0.2052 / 0.0329 | 0.0233 / 0.0661 | 0.0228 / 0.0509 | 0.0219 / 0.0402 |
| 0.70 | 0.2183 / 0.0327 | 0.0252 / 0.0675 | 0.0249 / 0.0528 | 0.0236 / 0.0414 |
| 0.75 | 0.2290 / 0.0326 | 0.0252 / 0.0698 | 0.0253 / 0.0556 | 0.0230 / 0.0431 |

Across the full 16-level grid, naive bias moves from -0.050 to -0.228 and its coverage drops from 0.143 to 0.000; the three corrected estimators keep maximum absolute bias 0.002-0.006 and coverage 0.92-1.00. Monte Carlo SE columns (`bias_mc_se`, `rmse_mc_se`, `coverage_mc_se`) are in `summary.csv`.

Raw files: `selective_evaluation/delayed_feedback_calibration/results/summary.csv`, `replications.csv`, `manifest.json`.

## 2. Budgeted audit allocation

Protocol: five cluster-correlated groups with population weights 0.30, 0.25, 0.20, 0.15, 0.10; per-cluster costs 1.0 to 3.0; cluster size 10; superpopulation beta-binomial cluster error counts (sampled with replacement, no finite-population correction) with intra-cluster correlation `ICC`. Shared pilot of 12 clusters per group; estimate is a stratified mean with Wald 95% interval. Main setting: `ICC = 0.15`, budget 400, 300 replications, seed 0. Config: `selective_evaluation/budgeted_audit_allocation/configs/full.yaml`.

### Main setting (`B = 400`, `ICC = 0.15`, `R = 300`)

| Policy | Replications | MSE | MSE MC SE | Mean CI half-width | Coverage | Recall@B | Mean samples |
|---|---:|---:|---:|---:|---:|---:|---:|
| uniform | 300 | 7.97e-05 | 6.51e-06 | 0.01694 | 0.940 | 0.0599 | 219.8 |
| stratified | 300 | 7.63e-05 | 5.88e-06 | 0.01697 | 0.950 | 0.0572 | 228.0 |
| neyman | 300 | 1.05e-04 | 8.12e-06 | 0.01609 | 0.857 | 0.0628 | 206.8 |
| ucb | 300 | 7.22e-05 | 5.42e-06 | 0.01644 | 0.940 | 0.0597 | 219.0 |

MSE differences across policies are within replication noise. Pilot Neyman gives slightly narrower intervals but its Wald interval under-covers (0.857; 0.75 at `ICC = 0.30`), while stratified stays at 0.95.

### Budget sweep: empirical 95% CI coverage (100 replications per cell)

| budget | uniform | stratified | neyman | ucb |
|---:|---:|---:|---:|---:|
| 150 | 0.98 | 0.88 | 0.91 | 0.95 |
| 300 | 0.94 | 0.95 | 0.85 | 0.91 |
| 600 | 0.97 | 0.97 | 0.90 | 0.95 |
| 1000 | 0.94 | 0.95 | 0.88 | 0.98 |

### ICC sweep: empirical 95% CI coverage (100 replications per cell)

| icc | uniform | stratified | neyman | ucb |
|---:|---:|---:|---:|---:|
| 0 | 0.96 | 0.93 | 0.93 | 0.95 |
| 0.1 | 0.97 | 0.94 | 0.88 | 0.94 |
| 0.2 | 0.89 | 0.96 | 0.86 | 0.90 |
| 0.3 | 0.94 | 0.94 | 0.75 | 0.90 |

Raw files: `selective_evaluation/budgeted_audit_allocation/results/main_summary.csv`, `main_replications.csv`, `budget_curve.csv`, `icc_sweep.csv`, `summary.json`, `manifest.json`.

## 3. Native Rust matched-scope end-to-end benchmark

Protocol: both engines process the exact same full workload per trial with no subsets and no extrapolation. Defaults: delay levels `[0.0, 0.25, 0.5, 0.75]`, `R = 2,000` replications per level (`8,000` replications measured per engine per trial), `n = 1,500`, horizon `1.0`, `n_bins = 5`, seed `0`.

- **Python full end-to-end**: `draw_replication_inputs` followed by `estimate_from_inputs` (all four estimators and their SEs) for every replication of every delay level. Rep `rep` at benchmark delay index `k` uses seed `seed + 10000 * k + rep`; the shared analytic truth `true_theta(config)` is computed once before timing (the study's `simulate_replication` recomputes that same constant per call, so it is excluded from both engines' timed region). Three timed repetitions per level; the median across the per-trial totals is reported and every trial time is recorded.
- **Rust native end-to-end**: `run_native_e2e` fuses a pure-Rust port of the same DGP, driven by counter-based Philox4x32-10 streams (one independent counter range per replication, keyed from seed and delay value), with all four Rust estimators and SEs in Rayon using reusable per-worker scratch buffers (no per-replication heap allocations). Measured on the same full `R` replications per level at threads `1, 2, 4, 8, 16` with 5 timed repetitions per level and thread count. Indexed collection preserves replication order, so arrays and canonical-JSON SHA-256 receipts are bit-identical across thread counts.
- **Speedup definition**: `python_full_median_s / engine_median_s`, evaluated on the pooled total of all delay levels (matched per-level tables are also written). Throughput is `measured_reps_total / median_s`.
- **Diagnostics (never used in headline speedups)**: `stage = estimator_only_on_numpy_draws` rows time NumPy draws alone and the pre-drawn `from_arrays` Rust estimator kernel (`run_replications`) at threads 1 and 16. These are reported separately in `end_to_end_summary.csv` and `end_to_end_by_delay.csv`.
- **Verification tier 1**: pointwise parity of the pre-drawn `from_arrays` path against Python `estimate_from_inputs` on identical NumPy draws, 500 replications × 6 delay levels (`0.0, 0.15, 0.3, 0.45, 0.6, 0.75`), tolerance `< 1e-12`.
- **Verification tier 2**: statistical equivalence of native Philox e2e against the Python DGP and analytic `true_theta` (bias with Monte Carlo SE, empirical coverage, mean-difference z-scores computed from the recorded trial-0 estimates of both engines), plus exact thread-count equality of arrays, summaries, and SHA-256 receipts.

Benchmark outputs written by [`benchmarks/run_native_benchmark.py`](benchmarks/run_native_benchmark.py) (atomic writes): `benchmarks/results/end_to_end_summary.csv`, `benchmarks/results/end_to_end_by_delay.csv`, `benchmarks/results/native_benchmark_summary.csv` (same matched-scope summary), `benchmarks/results/native_benchmark_trials.csv` (every timed trial), `benchmarks/results/native_benchmark_parity.csv`, `benchmarks/results/native_statistical_equivalence.csv`, `benchmarks/results/manifest.json` (hardware, runtimes, seeds, `theta_true`, `code_pin`, thread-invariance digests), and figures `benchmarks/results/end_to_end_speedup.png`, `benchmarks/results/end_to_end_throughput.png`, `benchmarks/results/native_equivalence.png`.

An earlier estimator-only comparison omitted NumPy draw time on the Rust side and was superseded by this matched-scope end-to-end protocol. Full measured tables and figures are inserted at the benchmark-results marker in the root README and native engine README after a full benchmark run.

## 4. Adaptive bandit and anytime-valid inference

Protocol: two-arm online experiment with binary rewards `Y ∈ {0, 1}` and analytic true means `p0 = 0.45`, `p1 = 0.55` (`alt_effect`, `Δ = 0.10`) or `p0 = p1 = 0.50` (`null_effect`, `Δ = 0`), horizon `T = 2,000`. At each step `t`, regularized arm means `m_{a,t} = (Σ_{j<t, A_j=a} Y_j + 0.5) / (N_{a,t} + 1)` and propensities are computed from past observations only. Policies: `adaptive` softmax with forced uniform exploration (`η = 16`, `ε = 0.30`, `π_{a,t} = (1 - ε) softmax(η m_t)_a + ε / 2 ∈ [0.15, 0.85]`, guaranteed propensity floor `π_min = 0.15`) and `uniform` randomization (`π_0 = π_1 = 0.5`). Three online estimators are compared at `T`: naive difference in means (`Ȳ_1 - Ȳ_0`), IPW, and online AIPW with predictable outcome means (`φ_{t,a} = m_{a,t} + 1{A_t = a}/π_t · (Y_t - m_{a,t})`, `D_t = φ_{t,1} - φ_{t,0}`), whose scores satisfy `E[D_t | F_{t-1}] = Δ` at every step. Fixed-horizon 95% Wald intervals (`± 1.959963984540054 · SE`) are evaluated at `K ∈ {1, 5, 10, 20, 50, 100}` evenly spaced pre-specified peeks of a 100-peek canonical grid (`t_k = 20k`, `K = 1` is the final-`T` analysis). The anytime-valid comparator is the closed-form Gaussian-mixture e-value confidence sequence on `D_t` with worst-case score bound `B = 1/π_min` (`B = 20/3` adaptive, `B = 2` uniform), Hoeffding proxy `V = B²`, `α = 0.05`, prior scale `t_scale = 250`: `CS_t = [(Σ D_i ± c_t)/t] ∩ [-1, 1]` with `c_t = B √(2 t_scale (1 + t/t_scale) ln((1/α) √(1 + t/t_scale)))`, valid simultaneously over all steps `t = 1..T` by Ville's inequality. Each cell uses `R = 10,000` replications; replication `rep` draws `numpy.random.default_rng(cell_seed + rep).random((T, 2))` with cell seed `seed + 10,000 · regime_index + 1,000 · policy_index` (`seed = 0`; cell seeds `0, 1000, 10000, 11000`). Config: `adaptive_inference/adaptive_bandit_inference/configs/full.yaml`.

Bias at T (alt, adaptive): naive `+0.00204 ± 0.00025`, IPW `+0.00010 ± 0.00036`, AIPW `+0.00008 ± 0.00026`. Simultaneous coverage at K=100 (null, adaptive): naive Wald `0.4963`, AIPW Wald `0.5661`, time-uniform CS `1.0000` (K=1: `0.9499` / `0.9530` / `1.0000`). Raw files: `adaptive_inference/adaptive_bandit_inference/results/`.

Raw files (written by the full run): `adaptive_inference/adaptive_bandit_inference/results/simultaneous_coverage.csv`, `estimator_bias_and_coverage.csv`, `all_t_violation.csv`, `parity.csv`, `replication_summary.csv`, `manifest.json`, and figures `simultaneous_coverage_vs_peeks.png`, `adaptive_bias_and_width.png`. The full run is generated by `cd adaptive_inference/adaptive_bandit_inference && python -m adaptive_bandit_inference.benchmark --config configs/full.yaml --output results`; all statistical outputs are seed-deterministic and `simultaneous_coverage.csv` / `estimator_bias_and_coverage.csv` carry exact integer numerators (`n_hold`, `n_replications`) so every coverage entry can be recomputed from the hex bitmasks in `replication_summary.csv`.

## Notes

- All three studies are synthetic simulations with fixed seeds and parametric designs; estimates and coverage describe these setups only.
- Full runs overwrite the tracked CSVs and figures in `results/`; the committed `manifest.json` records the command, seed, package versions, and commit at run time.
