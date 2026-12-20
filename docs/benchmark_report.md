# Lotka–Volterra HMC on the MacBook CPU

7 paired repetitions · JAX 0.11.1 · stanc3 v2.40.0 (Unix) · float64 · 1000 warmup and 1000 retained draws per chain in the four-chain comparison.

The selected JAX implementation uses **split** leapfrog, **forward** ODE differentiation and **threads** scheduling. The RK4 grid, priors, production step size and 31-step trajectory are unchanged.

This first campaign ran in stages as the harness was developed. The manifest records the final source snapshot. Some notebook and four-chain timings overlapped validation, Git or test activity. Use the fresh fixed-work comparison for attribution.

## How close is JAX to Stan?

Each ratio divides JAX cost by Stan cost. Lower is better. Brackets give a 95% bootstrap interval for the median paired ratio. The target is at most 1.10×.

| Measure | JAX | Stan | Cost ratio | Timing target |
|---|---:|---:|---:|---|
| Fixed-length transition (ms) | 3.06 | 5.29 | 0.58× [0.58, 0.59] | Met |
| Sampling ms per effective draw (minimum bulk or tail ESS) | 3.14 | 6.53 | 0.47× [0.43, 0.58] | Met |
| Sampling ms per effective draw (minimum bulk ESS) | 0.96 | 6.53 | 0.14× [0.13, 0.15] | Met |
| Sampling ms per effective draw (minimum tail ESS) | 3.14 | 4.59 | 0.62× [0.55, 0.97] | Met |
| Four-chain job, reused tuning (s) | 8.52 | 14.12 | 0.60× [0.59, 0.63] | Met |
| Job plus one full tuning fit (s) | 23.53 | 14.12 | 1.66× [1.64, 1.72] | Above |

**Sampling quality — Passed.** 7/7 half-step burn-in pairs passed the convergence and posterior comparison checks. Timing alone cannot establish equivalent inference. The conservative ESS denominator is the smallest bulk or tail ESS over eight physical parameters. ESS timing uses retained-sampling seconds only. In Stan this is the maximum per-chain sampling timer, including CSV and transformed-parameter output. In JAX it includes dispatch, synchronization and collection in memory.

The first seed-42 fit took 15.01 s. Adding this once estimates the current cost of generating the saved tuning from scratch. Its draws do not contribute to JAX ESS. The interval holds this single pilot cost fixed. Both jobs start fresh Python processes, with a prebuilt Stan executable and JAX compilation included. The full Stan job includes printed diagnostics, rereading the CSV and archiving the benchmark draws. Exact seed-42 tuning archive match = True.

## Which part of leapfrog mattered?

![Paired transition measurements](transition.png)

| Same fixed workload | Median ms | JAX / Stan | Speedup from original JAX |
|---|---:|---:|---:|
| Original JAX | 15.348 | 2.89× [2.80, 2.91] | 1.00× [1.00, 1.00] |
| Explicit drifts | 6.251 | 1.18× [1.16, 1.20] | 2.44× [2.39, 2.47] |
| Merged drifts | 6.607 | 1.25× [1.23, 1.26] | 2.30× [2.27, 2.37] |
| Selected JAX | 3.062 | 0.58× [0.58, 0.59] | 5.01× [4.89, 5.03] |
| Stan static | 5.289 | 1.00× [1.00, 1.00] | 2.89× [2.80, 2.91] |

Each unprofiled run timed 128 transitions from the notebook position, using the same diagonal inverse metric, ε = 0.106674575 and T = 3.306911825. Stan used the non-adapting unsaved warmup timer and JAX returned only the final position. The JAX timer includes momentum refresh and Metropolis selection with pre-generated keys. JAX uses position-first leapfrog and Stan uses momentum-first. The same number of steps does not imply the same endpoint.

The original compiled scan contained 2 reverse likelihood loops in each step. The explicit version retained 1. For a 31-step proposal the count went from 62 to 31 potential gradients, with two extra energy-only evaluations in both. Combining adjacent position half-steps cost 1.06× [1.01, 1.07] relative to explicit drifts alone. Those half-steps only multiply velocity by the step size.

**Implementation order.** First remove redundant ODE gradients. The explicit drifts saved 59% of the original median cost. Then use the selected derivative strategy. Its median paired cost relative to explicit drifts was 0.49× [0.48, 0.51]. Keep the notebook as a regression reference. The remaining cold-start expense is the external tuning fit. See the [implementation catalog](../../README.md).

## Application performance and initialization

![Four-chain phase breakdown](wall-time.png)

The original single-chain notebook replay took 32.21 s for 1,000 burn-in and 2,000 retained draws in the full experiment. Its paired ratio against the four-chain Stan CLI was 2.42× [2.33, 2.48]. The complete CmdStanPy script was replayed separately. The ratio to that replay was 2.27× [2.23, 2.36]. The latter pairing uses repetition index across separate timing blocks. Both comparisons are descriptive and cover different workloads.

| Four-chain workload | Job s | Warmup s | Sampling s | JIT s | Mean acceptance¹ | Stuck chains | Passed diagnostics |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original, four chains | 21.18 | 9.96 | 9.62 | 0.47 | 0.923 | 3 | 5/7 |
| Selected JAX | 8.44 | 3.55 | 3.41 | 0.32 | 0.923 | 3 | 5/7 |
| Stan NUTS CLI | 13.31 | 6.47 | 6.83 | 0.00 | 0.931 | 0 | 7/7 |
| Selected, half-step burn-in | 8.52 | 3.50 | 3.36 | 0.59 | 0.927 | 0 | 7/7 |
| Stan NUTS script | 14.12 | 6.47 | 6.80 | — | 0.931 | 0 | 7/7 |

¹ Values are medians across repetitions. JAX reports the fraction of accepted proposals. Stan reports the mean NUTS acceptance statistic. A stuck chain remained at a single position for every retained draw. A diagnostic pass requires finite, distinct chains, rank-normalized split R-hat below 1.01 and both minimum ESS values at least 400.

Both JAX variants used the same dispersed starts and per-chain random keys. The supplemental experiment reran all 7 pairs using ε/2 during burn-in, keeping 31 steps and restoring ε for production. This halves the burn-in integration time per proposal. It adds a second JIT compilation. This follow-up tests the observed starts. Other initial conditions may behave differently.

The scheduling pilot measured 3.107 ms/draw serially, 0.824 with four threads and 1.121 with vmap. The pilot excludes final stacking for serial and threaded runs. The process timings include it.

## Sampling checks for the follow-up

| Pair | JAX max R-hat | Min bulk | Min tail | Stan max R-hat | Min bulk | Min tail | Max discrepancy in MCSEs | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1.0035 | 4309 | 993 | 1.0025 | 1139 | 1672 | 1.47 | True |
| 2 | 1.0082 | 3517 | 1072 | 1.0025 | 1052 | 1401 | 1.12 | True |
| 3 | 1.0068 | 3485 | 1211 | 1.0034 | 914 | 1350 | 1.70 | True |
| 4 | 1.0048 | 3337 | 804 | 1.0038 | 1219 | 1734 | 1.26 | True |
| 5 | 1.0072 | 3991 | 1168 | 1.0031 | 1068 | 1308 | 2.69 | True |
| 6 | 1.0076 | 3100 | 827 | 1.0033 | 936 | 1575 | 2.12 | True |
| 7 | 1.0048 | 3905 | 1181 | 1.0020 | 1071 | 1419 | 1.43 | True |

Across follow-up runs there were 0 Stan divergences, 0 nonfinite JAX energy differences and 0 retained-phase JAX proposals with |ΔH| > 1000. The last count is an energy-error flag. Each pair compares eight means and eight standard deviations with a three-combined-MCSE threshold. A flag warrants investigation and may occur by chance across many checks.

### Posterior on the physical scale

The median lag-one correlation of the initial hare population was -0.71. Negative serial correlation can raise estimated bulk ESS above the draw count, as explained in the [Stan reference manual](https://mc-stan.org/docs/reference-manual/analysis.html). The headline measure also includes tail ESS.

Each cell shows the median of the individual run summaries. No chains are pooled across trials. The last column gives the largest difference between paired means in combined MCSE units.

| Parameter | JAX mean | Stan mean | JAX SD | Stan SD | JAX bulk ESS | Stan bulk ESS | Max mean discrepancy |
|---|---:|---:|---:|---:|---:|---:|---:|
| alpha | 0.54802 | 0.54850 | 0.06365 | 0.06290 | 3890 | 1090 | 2.10 |
| beta | 0.02779 | 0.02780 | 0.00422 | 0.00418 | 4144 | 1170 | 2.69 |
| gamma | 0.79888 | 0.79817 | 0.09026 | 0.08844 | 3517 | 1068 | 2.05 |
| delta | 0.02407 | 0.02403 | 0.00357 | 0.00349 | 4072 | 1169 | 1.67 |
| sigma_u | 0.24849 | 0.24801 | 0.04392 | 0.04337 | 14057 | 2843 | 1.07 |
| sigma_v | 0.25125 | 0.25114 | 0.04347 | 0.04421 | 13006 | 3052 | 1.43 |
| u0 | 34.03312 | 34.06707 | 2.95185 | 2.90842 | 14408 | 3029 | 0.96 |
| v0 | 5.94052 | 5.94268 | 0.52730 | 0.52842 | 7677 | 2201 | 1.60 |

## Profiling and numerical controls

![Cost versus accuracy](accuracy.png)

At 65 shared positions the maximum centered log-density discrepancy versus Stan was 1.19e-05. The maximum scaled gradient discrepancy was 2.08e-05. The final 31-step JAX variant differed from the original by at most 9.8e-15 in q, 1.8e-12 in p and 4.7e-13 in ΔH. Maximum reversal errors were 4.9e-15 and 1.3e-12, respectively.

| Solver | Value + gradient µs | Max relative state error | Max absolute U error | Max scaled gradient error | Pass |
|---|---:|---:|---:|---:|---|
| base | 193.7 | 1.5e-07 | 2.5e-06 | 5.3e-06 | True |
| scalar | 518.7 | 1.5e-07 | 2.5e-06 | 5.3e-06 | True |
| unroll2 | 231.3 | 1.5e-07 | 2.5e-06 | 5.3e-06 | True |
| unroll4 | 407.5 | 1.5e-07 | 2.5e-06 | 5.3e-06 | True |
| forward | 96.0 | 1.5e-07 | 2.5e-06 | 5.3e-06 | True |
| coarse | 133.8 | 2.4e-06 | 4.1e-05 | 8.5e-05 | True |
| fine | 320.4 | 9.5e-09 | 1.6e-07 | 3.3e-07 | True |
| adaptive | 5112.6 | 1.4e-07 | 2.1e-06 | 2.4e-06 | True |

A DOP853 reference integrated both populations and 12 sensitivity components with relative and absolute tolerances 1e−11 and 1e−12. Screening limits were 1e−5 relative population error, 1e−3 absolute potential error and 1e−3 scaled gradient error. At each point the latter divides the infinity-norm error by max(1, reference gradient infinity norm).

Stan spent 168.7 µs per evaluation in the ODE, 1.43 µs in the likelihood and 1.15 µs in the prior. The ODE represents 98.5% of those three blocks. A separate audit counted 1214.6 mean RHS calls per gradient (1096–1324). Each Stan call contributes to a coupled sensitivity solve. The JAX primal alone takes 1,600 RHS calls at 400 steps. Call counts have different costs.

### JAX component timings

| Operation | Median µs | Temporary KiB | Compile ms |
|---|---:|---:|---:|
| solve | 10.46 | 1.1 | 41.6 |
| potential | 10.65 | 1.2 | 45.2 |
| likelihood_only | 0.68 | 0.2 | 23.2 |
| prior_jacobian | 0.38 | 0.2 | 22.1 |
| refresh | 1.24 | 1.8 | 79.5 |
| accept | 0.34 | 1.2 | 30.3 |
| original-1 | 396.61 | 107.8 | 214.6 |
| original-31 | 17673.35 | 108.3 | 221.8 |
| split-1 | 199.93 | 56.1 | 125.4 |
| split-31 | 6062.28 | 56.5 | 136.3 |
| merged-1 | 188.91 | 56.1 | 137.6 |
| merged-31 | 5873.02 | 108.1 | 189.0 |
| kdk-1 | 377.64 | 107.8 | 182.0 |
| kdk-31 | 6029.89 | 57.6 | 195.0 |

Units overlap and should not be summed. The likelihood-only test keeps the predictions and observations fixed, allowing constant folding. It is a lower bound. Temporary storage is the compiler estimate for the entire mapped block.

### Exploratory screen

| Variant | Transitions | Median ms | Stan ratio | Speedup from original | Speedup from explicit |
|---|---:|---:|---:|---:|---:|
| original | 128 | 15.395 | 2.85× [2.84, 3.24] | 1.00× | 0.42× |
| split | 128 | 6.583 | 1.24× [1.18, 1.40] | 2.37× | 1.00× |
| merged | 128 | 6.851 | 1.28× [1.24, 1.29] | 2.27× | 0.93× |
| kdk | 128 | 6.839 | 1.28× [1.25, 1.30] | 2.25× | 0.94× |
| cached | 128 | 4.552 | 0.87× [0.84, 1.18] | 3.28× | 1.40× |
| split-scalar | 32 | 14.656 | 2.76× [2.69, 2.78] | 1.06× | 0.45× |
| split-unroll2 | 32 | 7.537 | 1.41× [1.37, 1.45] | 2.02× | 0.87× |
| split-unroll4 | 32 | 13.436 | 2.54× [2.49, 2.67] | 1.13× | 0.49× |
| split-forward | 32 | 3.053 | 0.58× [0.56, 0.58] | 5.09× | 2.13× |
| split-coarse | 32 | 4.691 | 0.88× [0.87, 0.94] | 3.28× | 1.45× |
| split-fine | 32 | 9.960 | 1.87× [1.86, 1.90] | 1.53× | 0.66× |
| split-adaptive | 4 | 34.573 | 6.52× [6.37, 6.70] | 0.45× | 0.19× |
| cached-forward | 128 | 3.024 | 0.57× [0.57, 0.58] | 5.02× | 2.18× |
| merged-forward | 128 | 3.341 | 0.63× [0.62, 0.64] | 4.60× | 1.93× |
| stan | 128 | 5.328 | 1.00× [1.00, 1.00] | 2.85× | 1.24× |

These shorter runs screen candidates. The fixed-work table comes from a separate unprofiled process, with equal block lengths and fresh JAX keys. Stan repeated the same seeds. The final choice preserves position-first HMC and the original RK4 grid.

## Reproducibility

See the [benchmark guide](../../README.md), [run measurements](measurements.csv) and [full summary](summary.json). Intervals resample paired trial indices 10,000 times with seed 281. Seven timings on one shared laptop give a local estimate. The trials do not capture other devices or all possible posteriors.
