# Adaptive bandit inference

Monte Carlo study of adaptive two-arm bandit assignment, online doubly robust estimation, and anytime-valid confidence sequences under optional peeking.

![Adaptive bandit inference overview](../../assets/adaptive-inference-overview.svg)

## Question

An online experiment assigns binary rewards `Y ∈ {0, 1}` to two arms with true means `μ0 < μ1` (target difference `Δ = μ1 - μ0`). A response-adaptive policy updates its assignment propensities from past rewards, so the realized arm counts and within-arm means are correlated with the outcomes. Three questions follow:

1. **Estimation under adaptivity.** Does the naive difference in means remain unbiased? Do inverse-probability weighting (IPW) and an online augmented IPW (AIPW) estimator with predictable outcome means remove the bias for every sample size?
2. **Optional peeking.** If fixed-horizon 95% Wald intervals are inspected at `K` pre-specified peeks, how far below nominal does the probability of covering `Δ` at *all* peeks fall — under adaptive and under uniform assignment, in null and alternative regimes?
3. **Anytime-valid inference.** Does a closed-form Gaussian-mixture e-value confidence sequence (CS), built on bounded AIPW martingale differences and Ville's inequality, keep coverage `≥ 1 - α` simultaneously over all `T` steps while remaining finite and computable in closed form?

## Setup

Each replication draws a fixed `(T, 2)` array of uniforms `(u_select, u_reward)` and runs `T = 2,000` steps with `p0 = 0.45`, `p1 = 0.55` (`alt_effect`, `Δ = 0.10`) or `p0 = p1 = 0.50` (`null_effect`, `Δ = 0`). At step `i` (1-based `t = i`), everything below is computed from observations with index `< i` only:

- **Predictable regularized arm means**
  `m_{a,i} = (Σ_{j<i} 1{A_j=a} Y_j + prior_strength · 0.5) / (N_{a,i} + prior_strength)`, with `prior_strength = 1`, `N_{a,i} = Σ_{j<i} 1{A_j=a}`.
- **Adaptive softmax policy with forced uniform exploration**
  `m_max = max(m_{0,i}, m_{1,i})`, `w_a = exp(η (m_{a,i} - m_max))`, `p_soft,a = w_a / (w_0 + w_1)`,
  `π_{a,i} = (1 - ε) p_soft,a + ε / 2`.
  A draw `A_i = 1{u_select < π_{1,i}}` selects arm `A_i`; its recorded propensity is `π_i = π_{A_i,i}`. Because `p_soft,a ∈ [0, 1]`, both propensities satisfy `π_{a,i} ∈ [π_min, 1 - π_min]` with `π_min = ε / 2`, and they sum to one. The uniform control sets `π_{0,i} = π_{1,i} = 0.5` (`π_min = 0.5`).
- **Reward** `Y_i = 1{u_reward < p_{A_i}}`, i.e. `Y_i | (A_i = a, F_{i-1}) ~ Bernoulli(p_a)` independently across steps, where `F_{i-1}` is the history before step `i`.
- **Benchmark defaults** (`configs/full.yaml`): adaptive policy `η = 16`, `ε = 0.30` (`π_min = 0.15`, worst-case score bound `B = 1/π_min = 20/3 ≈ 6.67`); uniform control `π = 0.5` (`π_min = 0.5`, `B = 2`). `T = 2,000`, `R = 10,000` replications per cell, `α = 0.05`, `t_scale = 250`, `100` canonical peeks `t_k = 20k`. A pilot check at the reference setting `η = 8`, `ε = 0.10` gave a smaller naive bias (`≈ 0.0013`, still detectable at `R = 10,000`) but `B = 20`, for which the range-based CS half-width at `T = 2,000` exceeds `1` and the interval degenerates to the whole bounded range `[-1, 1]`; `η = 16`, `ε = 0.30` keeps adaptation strong while making both the naive bias and the CS non-degenerate. All reported numbers come from the committed configuration, whatever their direction.

### Estimators

All estimators are computed from the same running sums at every step `t = 1..T` (final-`T` values are reported in `estimator_bias_and_coverage.csv`):

1. **Naive difference in means** `Δ̂_naive,t = Ȳ_{1,t} - Ȳ_{0,t}`, with the Wald standard error from the two within-arm sample variances (empty arms contribute mean `0`; fewer than two observations in either arm gives standard error `0`).
2. **IPW** `Δ̂_IPW,t = (1/t) Σ_{i=1}^t ψ_i`, where `ψ_i = (1{A_i=1}/π_i - 1{A_i=0}/π_i) Y_i`. Its influence term has conditional mean `E[ψ_i | F_{i-1}] = p_1 - p_0 = Δ` because propensities are predictable and known.
3. **Online AIPW with predictable outcome means**
   `φ_{i,a} = m_{a,i} + (1{A_i = a} / π_i) (Y_i - m_{a,i})`, `D_i = φ_{i,1} - φ_{i,0}`, `Δ̂_AIPW,t = (1/t) Σ_{i=1}^t D_i`.

**Exact conditional unbiasedness of AIPW.** `m_{a,i}` and `π_i` are `F_{i-1}`-measurable, `P(A_i = a | F_{i-1}) = π_{a,i}`, and `E[Y_i | A_i = a, F_{i-1}] = p_a`. Therefore, for every step `i` and each arm `a`,

`E[φ_{i,a} | F_{i-1}] = m_{a,i} + π_{a,i}^{-1} · π_{a,i} · (p_a - m_{a,i}) = p_a`,

so `E[D_i | F_{i-1}] = Δ` exactly. `{D_i - Δ}` is a martingale difference sequence and `E[Δ̂_AIPW,t] = Δ` for every `t` (and for stopping times under integrability), including non-Markov adaptive policies. Naive difference in means does not have this property: arm counts depend on past rewards, so the within-arm means are not unbiased for `p_a` under response-adaptive allocation.

**Worst-case score bound.** For `π_a := π_{a,i} ∈ [π_min, 1 - π_min]` and `m_a ∈ [0, 1]`:

- If `A_i = 1`: `D_i = (m_1 - m_0) + (Y_i - m_1)/π_1`. For `Y_i = 1` this lies in `[0, 1/π_1]`; for `Y_i = 0` it lies in `[-1/π_1, 0]`.
- If `A_i = 0`: `D_i = (m_1 - m_0) - (Y_i - m_0)/π_0`. For `Y_i = 1` this lies in `[-1/π_0, 0]`; for `Y_i = 0` it lies in `[0, 1/π_0]`.

Hence `|D_i| ≤ 1/π_min =: B` deterministically at every step (`B = 6.67` adaptive, `B = 2` uniform), and `Δ ∈ [-1, 1] ⊆ [-B, B]`. Conditional on `F_{i-1}`, `D_i - Δ` has support of width at most `2B`, so Hoeffding's lemma gives the exact sub-Gaussian bound

`E[exp(λ (D_i - Δ)) | F_{i-1}] ≤ exp(λ² B² / 2)` for all `λ ∈ R`; write `V = B²`.

### Fixed-horizon Wald intervals

At step `t ≥ 2` we form `Δ̂_t ± z_0.975 √(s²_t / t)` with `z_0.975 = 1.959963984540054` and `s²_t = (1/(t-1)) Σ_{i=1}^t (X_i - X̄_t)²` for the estimator's influence sequence (`X_i = D_i` for AIPW, `ψ_i` for IPW; naive uses the arm-variance standard error). Each interval is calibrated for a single fixed-horizon analysis; inspecting it at `K` peeks makes the simultaneous coverage `P(∀ k ∈ {1..K}: Δ ∈ CI_{t_k})` drop below `0.95`.

### Anytime-valid Gaussian-mixture confidence sequence

For candidate mean `m ∈ [-1, 1]` define `S_t(m) = Σ_{i=1}^t (D_i - m)`. For any fixed `λ ∈ R`, `exp(λ S_t(m) - λ² V t / 2)` is a nonnegative supermartingale at `m = Δ` by the conditional sub-Gaussian bound above. Mixing over `λ ~ N(0, 1/(V t_scale))` with a fixed prior scale `t_scale > 0` gives the closed-form nonnegative supermartingale (e-value)

`M_t(m) = (1 + t/t_scale)^{-1/2} · exp( S_t(m)² / (2 V t_scale (1 + t/t_scale)) )`, `M_0 = 1`.

By Ville's inequality, `P(∃ t ≥ 1 : M_t(Δ) ≥ 1/α) ≤ α` for every `α ∈ (0, 1)` — a time-uniform guarantee over all integer times, with no union bound and no asymptotics. Inverting `M_t(m) < 1/α` gives `|S_t(m)| < c_t` with (`V = B²`)

`c_t = B · sqrt( 2 t_scale (1 + t/t_scale) · ln( (1/α) · sqrt(1 + t/t_scale) ) )`,

and the closed-form confidence sequence

`CS_t = [ (Σ_{i=1}^t D_i - c_t) / t , (Σ_{i=1}^t D_i + c_t) / t ] ∩ [-1, 1]`.

The implementation tests the closed interval `|S_t(Δ)| ≤ c_t`, a superset of the open inversion set, so coverage is at least `1 - α`. `t_scale` is a fixed prior scale (here `250 = T/8`, where the boundary `c_t / t` is near its minimum at `t = T`); it is not chosen from the data. In the Rust core and Python reference, each replication streams a running check over every step `t = 2..T` for the AIPW Wald interval and `t = 1..T` for the CS (`ever_miss_wald_all_t`, `ever_miss_cs_all_t`), so the all-`t` guarantees are verified at every integer time, not only at the pre-specified peeks.

### Monte Carlo protocol

- **Peeks and prefix reduction.** The canonical grid is `t_k = (T k + K_max/2) // K_max` for `k = 1..K_max = 100` (`t_k = 20k` at `T = 2,000`). Bit `k - 1` of each replication's mask is set iff the interval covers `Δ` at `t_k`. For `K ∈ {1, 5, 10, 20, 50, 100}` (each dividing `K_max`), the `K` peeks are the subset `{t_{j·step} : j = 1..K}`, `step = K_max / K`; simultaneous coverage is the exact fraction of replications whose mask contains every bit of the prefix keep-mask. `K = 1` is the final-`T` analysis; `K = 100` uses every canonical peek.
- **Seeds.** Cell seed `= seed + 10,000 · regime_index + 1,000 · policy_index`; replication `rep` uses `numpy.random.default_rng(cell_seed + rep).random((T, 2))`. With `seed = 0`, regimes `[null_effect, alt_effect]`, policies `[adaptive, uniform]`, the cell seeds are `0, 1000, 10000, 11000` (recorded in `manifest.json`).
- **Two implementations, identical inputs.** The Python reference (`reference.py`) and the Rust engine (`src/bandit.rs`, `src/cs.rs`, `src/sim.rs`, PyO3 binding `src/python.rs`) consume the same uniform arrays with the same operation order. Replications are independent and collected by index in a Rayon pool, so outputs are bit-exact identical across thread counts. Parity is checked on the first 100 replications of every cell in the full config (12 in smoke); thread invariance is checked on 120 replications of the first cell at threads 1 and 8.
- **Estimator summary.** For each regime, policy and estimator (`naive`, `ipw`, `aipw`) at `T`: bias (`mean(estimate - Δ)`), Monte Carlo SE (`sd(estimate - Δ)/√R`), RMSE, mean Wald SE, empirical coverage of `estimate ± z_0.975 · SE`, and coverage MC SE.
- **All-`t` violation summary.** For each regime and policy, the fraction of replications in which the AIPW Wald interval misses `Δ` at any step (checked over `t = 2..T`) and in which the CS misses `Δ` at any step (checked over `t = 1..T`).

## Key Results

Seed-deterministic Monte Carlo (`R = 10,000` per regime × policy cell, `T = 2,000`; Python reference and Rust pointwise error `0.0` on parity subset):

- **Final-`T` estimation under adaptive assignment (`alt_effect`, `Δ = 0.10`)**: naive bias `+0.00204 ± 0.00025` (~8 MC SE); IPW `+0.00010 ± 0.00036`; online AIPW `+0.00008 ± 0.00026`.
- **Simultaneous coverage across `K` peeks (`null_effect`, adaptive policy)**: naive Wald `0.9499` (`K = 1`) → `0.4963` (`K = 100`); AIPW Wald `0.9530` → `0.5661`; time-uniform CS `1.0000` → `1.0000`.
- **All-`t` violation rate `P(∃ t : true Δ excluded)`** across `t = 1..T` (`2,000` steps): AIPW fixed Wald reaches `0.78–0.83` (far above `0.05`), whereas time-uniform CS records **`0 / 10,000` (`0.0000`)** — conservative due to the Hoeffding variance bound (`V = B²`), documented in Limitations.

![adaptive_bias_and_width.png](results/adaptive_bias_and_width.png)

![simultaneous_coverage_vs_peeks.png](results/simultaneous_coverage_vs_peeks.png)

Verified at commit time from the committed code and tests (no benchmark-dependent claims here):

- **Pointwise parity.** On identical uniform arrays, Python reference and Rust engine agree to max absolute difference `0.0` (tolerance `< 1e-12`) on final `naive`/`ipw`/`aipw` estimates and standard errors, with exact integer equality of every peek bitmask and all-`t` flag; this is asserted on 4 cells × 24 replications × 120 steps in `pytest` and on 4 cells × 100 replications × 2,000 steps in the full benchmark (`parity.csv`).
- **Thread-count invariance.** Outputs for threads `1, 2, 4, 8` are array-identical and share one SHA-256 digest of all ten output arrays (`parity`/`manifest.json`), and the Rust unit test checks threads `1, 2, 4, 8` bit for bit.
- **Deterministic replications.** Per-replication seeds make chunked processing and reruns reproduce identical CSV bytes; `tests/test_smoke.py` runs the smoke CLI twice and asserts byte-identical CSV outputs.
- **Tests.** 17 Rust unit tests (`cargo test --locked`), including closed-form mixture e-value vs. numerical quadrature, algebraic inversion equivalence, Hoeffding MGF check at concrete adaptive states, hand-computed path, mask packing and prefix masks, thread invariance, and statistical checks; 21 Python tests (`pytest -q`), including pointwise parity, thread invariance, error validation, statistical bias/coverage checks computed from recorded arrays, and end-to-end recomputation of every benchmark table from `replication_summary.csv`.

## Reproduce

Requires Python `>= 3.10`, a stable Rust toolchain (edition 2021), and `maturin>=1.7,<2`; Python dependencies are `numpy`, `pandas`, `matplotlib`, `pyyaml`.

```bash
# From the repository root: build and install the mixed Rust/Python package (non-editable)
python -m pip install ./adaptive_inference/adaptive_bandit_inference

cd adaptive_inference/adaptive_bandit_inference

# Fast CPU smoke run (T = 800, R = 300 per cell; a few seconds)
python -m adaptive_bandit_inference.benchmark --config configs/smoke.yaml --output results_smoke

# Full run (T = 2,000, R = 10,000 per cell; about 10 seconds on a 16-core CPU)
python -m adaptive_bandit_inference.benchmark --config configs/full.yaml --output results
```

Rust checks (from the study directory; maturin enables the optional `python` feature):

```bash
cargo fmt --check
cargo test --locked
cargo clippy --all-targets --locked --features python -- -D warnings
pytest -q
```

Outputs written by the benchmark (atomic writes; full run writes into `results/`):
`results/simultaneous_coverage.csv` (per regime, policy, `K`, method: `n_hold`, `n_replications`, `simultaneous_coverage`, `coverage_mc_se`, `nominal_target`), `results/estimator_bias_and_coverage.csv` (per regime, policy, estimator: `bias`, `bias_mc_se`, `rmse`, `mean_se`, `empirical_coverage_at_T`, `coverage_mc_se`, `nominal_target`), `results/all_t_violation.csv` (per regime, policy, method: `n_violations`, `violation_rate`, `violation_mc_se`, `nominal_alpha`, `exceeds_alpha`), `results/parity.csv` (pointwise parity and chunk-consistency per cell), `results/replication_summary.csv` (one row per replication with final estimates, SEs, three hex bitmasks, and the two all-`t` flags; estimates and SEs are rounded to 10 significant digits in this CSV), `results/manifest.json` (hardware, versions, seeds, config snapshot, parity, thread-invariance SHA-256 digests, computed checks, and repo-relative `code_pin` SHA-256 of every Rust source, Python module, manifest, config, and test), and figures `results/simultaneous_coverage_vs_peeks.png` and `results/adaptive_bias_and_width.png`. `elapsed_seconds` in the manifest is a runtime diagnostic only; all statistical outputs are deterministic functions of the seeds and code.

## Limitations

- **Conservative CS width.** The Hoeffding range proxy `V = B² = (1/π_min)²` uses the worst-case AIPW score magnitude. With `π_min = 0.15` (`B ≈ 6.67`) the actual per-step standard deviation of `D_i` is about `0.9–1.0`, so the CS half-width at `T = 2,000` is about `0.45` versus about `0.05` for the fixed-horizon AIPW Wald interval, and empirical CS coverage is `1.000` (0/10,000 exclusions all steps) rather than a tight `0.95`. The empirical type-I violation rate is therefore far below `α = 0.05`; the guarantee holds with large slack. Variance-adaptive or betting-based sequential methods (e.g. empirical-Bernstein or hedged capital processes) would tighten the interval substantially. Range-based CS width scales as `1/π_min`, so small exploration floors make the CS wide (at `ε = 0.10`, `B = 20`, the half-width at `T = 2,000` exceeds the whole parameter range `[-1, 1]`).
- **Known, bounded propensities are required.** AIPW unbiasedness and CS validity need propensities that are known, strictly positive, and bounded below (guaranteed here by forced uniform exploration `ε > 0`). Logged propensities from an adaptive policy must be recorded correctly; clipping or mis-specifying them breaks both guarantees.
- **Small naive bias at this horizon.** Under the chosen adaptive policy the naive difference-in-means bias at `T = 2,000` is statistically clear (about eight MC SE) but small in absolute terms (≈ `0.002`, roughly `2%` of `Δ` and `8%` of its own standard error), so its fixed-`T` coverage loss is mild. The bias is an `O(1/T)` adaptive-sampling effect that grows with temperature and with the disparity in allocation; we do not tune the policy to exaggerate it.
- **Wald finite-sample effects at early peeks.** The `K = 100` simultaneous coverage drop mixes multiple-testing inflation with poor normal calibration of studentized Wald intervals at the smallest peeks (`t = 20`, `1%` of `T`), and the all-`t` Wald violation rates (`t = 2..T`) are dominated by very early steps where the sample variance is estimated from a handful of observations. The AIPW Wald comparison at `K = 1` (`t = T`) is well calibrated; we report the full `K` curve rather than isolating the source of each miss.
- **Scope of the data-generating process.** Rewards are independent Bernoulli draws given the chosen arm and past history, stationary across time, with no context, delays, batched arrivals, or missingness. Contextual, non-stationary, or dependent-reward settings are out of scope.
- **Parallelism scope.** Rayon parallelizes independent replications; the policy and estimator recursion is inherently sequential within a replication. Reported Monte Carlo precision reflects `R = 10,000` simulations; Monte Carlo SE columns are included in every aggregate table.
- **Simulation-only evidence.** All numbers describe this synthetic design; no external datasets or models are used.

## References

- Horvitz, D. G., & Thompson, D. J. (1952). A generalization of sampling without replacement from a finite universe. *Journal of the American Statistical Association*, 47(260), 663–685.
- Robins, J. M., Rotnitzky, A., & Zhao, L. P. (1994). Estimation of regression coefficients when some regressors are not always observed. *Journal of the American Statistical Association*, 89(427), 846–866.
- Bang, H., & Robins, J. M. (2005). Doubly robust estimation in missing data and causal inference models. *Biometrics*, 61(4), 962–973.
- Robbins, H. (1970). Statistical methods related to the law of the iterated logarithm. *Annals of Mathematical Statistics*, 41(5), 1397–1409.
- Ville, J. (1939). *Étude critique de la notion de collectif*. Gauthier-Villars, Paris.
- Hoeffding, W. (1963). Probability inequalities for sums of bounded random variables. *Journal of the American Statistical Association*, 58(301), 13–30.
- Howard, S. R., Ramdas, A., McAuliffe, J., & Sekhon, J. (2020). Time-uniform Chernoff bounds via nonnegative supermartingales. *Probability Surveys*, 17, 257–317; see also Howard, S. R., Ramdas, A., McAuliffe, J., & Sekhon, J. (2021). Time-uniform, nonparametric, nonasymptotic confidence sequences. *Annals of Statistics*, 49(2), 1055–1080.
- Waudby-Smith, I., & Ramdas, A. (2024). Estimating means of bounded random variables by betting. *Journal of the Royal Statistical Society: Series B*, 86(1), 1–27 (arXiv:2010.09686, 2020/2023).
- Lattimore, T., & Szepesvári, C. (2020). *Bandit Algorithms*. Cambridge University Press.

## 中文摘要

自适应 bandit 分配下的在线估计与随时有效（anytime-valid）推断仿真：两臂 Bernoulli 奖励（`p0 = 0.45`、`p1 = 0.55`，`Δ = 0.10`；零假设 `p0 = p1 = 0.50`），`T = 2,000`，每格 `R = 10,000` 次重复。策略以历史正则化臂均值构造 softmax 概率并混入固定均匀探索（`η = 16`、`ε = 0.30`，`π_min = 0.15`），另设 `π = 0.5` 的均匀随机对照。比较朴素均值差、IPW 与使用可预测结果均值的在线 AIPW。AIPW 影响得分满足 `E[D_i | F_{i-1}] = Δ`（每步条件无偏的鞅差），且 `|D_i| ≤ B = 1/π_min`；据此以 Hoeffding 次高斯界 `V = B²` 和高斯混合 e-值构造闭式随时有效置信序列（CS），由 Ville 不等式给出对所有时间 `t` 同时成立的 `1 - α` 覆盖保证。Python 参考实现与 Rust 并行引擎在相同均匀数组上逐点一致（最大绝对误差 `0.0 < 1e-12`，位掩码与全时刻标志完全相等），不同线程数输出与 SHA-256 摘要逐位一致；完整数值表与图由 `configs/full.yaml` 基准生成后写入 `results/` 与 [RESULTS.md](../../RESULTS.md)。
