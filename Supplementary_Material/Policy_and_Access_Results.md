# Policy and access supplementary results

The first execution of this extension was not saved; the results below come from a second execution of the same protocol, whose general outcome was already known. The results are exploratory and are not independent confirmation. All declared policies and access groups are retained. Bootstrap intervals use 10,000 resamples, seed 720007; seed cells with one observation have no SD/interval. Source records overlap across seeds and earlier evaluations; request counts are not independent replicate counts.

## Policy calibration

| Task | Test load | Completion gap pp | Gate minus pruning | Gate minus local |
| --- | --- | --- | --- | --- |
| Digits | reference | 11.537 [8.767, 14.200] | 0.793 [0.350, 1.330] | 9.541 [8.467, 10.691] |
| Digits | overload | 62.722 [61.153, 64.243] | 0.068 [-0.111, 0.258] | 0.087 [-0.374, 0.487] |
| Synthetic | reference | 10.335 [7.986, 12.870] | 0.485 [0.317, 0.662] | 6.953 [6.195, 7.681] |
| Synthetic | overload | 62.946 [61.292, 64.837] | 0.102 [-0.006, 0.214] | -0.513 [-0.729, -0.283] |
| Dry Bean | reference | 0.270 [-1.524, 2.151] | 0.634 [0.553, 0.709] | 0.690 [0.566, 0.819] |
| Dry Bean | overload | 45.882 [43.210, 48.554] | 1.389 [1.273, 1.501] | -0.069 [-0.173, 0.028] |
| WDBC | reference | 4.492 [-2.834, 12.149] | 0.419 [0.178, 0.641] | 0.177 [-0.589, 1.054] |
| WDBC | overload | 59.706 [49.576, 67.830] | 0.977 [0.527, 1.537] | -0.878 [-1.469, -0.119] |

![Completion calibration](../Figures/completion_calibration.png)

Plots pool eligible attempts within fixed probability bins for the gate, with no request-level inferential claim. policy_calibration.csv retains every policy/model/bin/load cell with counts. calibration_intervals.csv and calibration_grid.csv report seed uncertainty; grid means average delays within seed. Local-only completion calibration is undefined. policy_outcomes.csv, policy_absolute.csv, policy_paired_seeds.csv and policy_paired_intervals.csv provide all outcomes and contrasts. Changes in policy alter the selected population and congestion, precluding simple causal attribution.

## Feature access

| Task | Local view | Exact minus restricted local | Exact minus full local |
| --- | --- | --- | --- |
| Digits | original | 15.278 [14.639, 15.917] | -15.778 [-16.917, -14.611] |
| Digits | shifted | 6.361 [5.361, 7.417] | -7.806 [-8.583, -7.028] |
| Digits | expanded | 1.583 [0.694, 2.333] | -3.278 [-3.889, -2.667] |
| Synthetic | original | 12.750 [11.566, 14.083] | 0.317 [-3.534, 3.408] |
| Synthetic | shifted | 12.925 [10.942, 14.975] | -3.350 [-6.217, -0.308] |
| Synthetic | expanded | 10.117 [8.633, 11.650] | 7.733 [4.917, 10.367] |
| Dry Bean | original | 1.115 [0.845, 1.384] | -0.779 [-1.000, -0.554] |
| Dry Bean | shifted | 3.248 [3.060, 3.440] | -0.971 [-1.185, -0.768] |
| Dry Bean | expanded | 1.037 [0.794, 1.285] | -0.749 [-0.971, -0.520] |
| WDBC | original | 1.053 [-0.000, 2.105] | -3.158 [-3.947, -2.368] |
| WDBC | shifted | 6.053 [4.298, 7.982] | -6.316 [-8.158, -4.649] |
| WDBC | expanded | 0.526 [-0.175, 1.316] | -2.368 [-3.158, -1.491] |

| Task | Restriction origin | Enforcement evidence | Local access cost | Feasible baseline |
| --- | --- | --- | --- | --- |
| Digits | Designed raster groups | Column mask only; no governance test | Not measured | Same-mask local; full local if access allowed |
| Synthetic | Designed shuffled-feature groups | Column mask only; no governance test | Not measured | Same-mask local; full local if access allowed |
| Dry Bean | Designed descriptor groups | Column mask only; no governance test | Not measured | Same-mask local; full local if access allowed |
| WDBC | Mean/error descriptor groups | Column mask only; no governance test | Not measured | Same-mask local; full local if access allowed |

feature_outcomes.csv, feature_paired_seeds.csv and feature_intervals.csv contain all 480 outcomes and 36 declared contrasts. Split and data hashes are in feature_split_manifest.csv. Validation errors are diagnostic only. Forty provider configurations and 120 local/gain configurations were fitted; all groups share providers within seed. The original 40/30/30 split differs from this 40/20/20/20 extension, so differences from the main benchmark are not pure access effects.

## Gain quality and attribution

![Gain calibration](../Figures/gain_calibration.png)

Gain reliability uses realized correctness differences, not true conditional means. gain_diagnostics.csv supplies rank/precision/MAE; gain_class_strata.csv supplies class counts and local/score errors; gain_reliability.csv retains bins. decomposition.csv verifies the signed oracle-to-fitted, fitted-to-policy and noncompletion identity for all 1,280 policy rows; decomposition_intervals.csv reports uncertainty. Terms are diagnostic, can be negative, and do not identify pure estimation error or independent causal effects.

## Systems and inferential limits

http_counts.csv reconstructs all 36 non-warm phases from retained caller/server logs: requests, attempts, server acceptance, on-time returns, rejection types, transport timeouts, fallbacks, latency percentiles and sampled pending occupancy. Server acceptance may precede a caller timeout and is not equivalent to successful return. The 12 three-second trials deliberately combine outage and fourfold load. They establish only single-host feasibility and transient drainage, not sustainable capacity, batch-flow validation or distributed resilience.

Seed variation combines fitting and splits; held-out population uncertainty is not separately estimated and domain variation is unmeasured. No application-based equivalence margin exists, so near-zero effects are not labeled equivalent. The complete prior 2×2 cost grid ranks all policies at the evaluated points only, with no continuous-region interpolation or economic-price interpretation. Failure rate, workers and queue size remain fixed.

| Method | Reproduced concept | Replaced | Omitted | Retuned |
| --- | --- | --- | --- | --- |
| DeCCaF adaptation | Pooled provider-aware correctness | LightGBM/CP-SAT replaced by histogram/HiGHS; changed feedback and cost | Original end-to-end pipeline | Four candidates, not published 120-trial search |
| OvA adaptation | Independent correctness heads | Published surrogate replaced by binary histograms minus fixed local confidence | Full surrogate/calibration/conformal pipeline | Four candidates; original total search budget unestablished |

| Category | Components | Boundary |
| --- | --- | --- |
| Implemented and tested | Offline exact/greedy, queue simulator, fitted predictors, HTTP transport/fallback | Batch flow not run in HTTP path |
| Implemented but not evaluated | No additional deployed component claimed | No reliability inference |
| Proposed only | Batch-flow HTTP integration and policy recalibration | Not implemented or tested |
| Out of scope | Multi-organization governance, semantic negotiation, authentication, discovery, coordinator replication and WAN resilience | No supporting experiment |

## Reproduction boundary

All 1,760 new outcome rows are reconstructed and checked. Prior isolated-install refits are prior internal evidence. No independent person, natural-provider domain, public deposit or current journal compliance is claimed. Result filenames in this supplement refer to Results/Policy_and_Access. The package manifest lists current file hashes. Superseded archives are not included.
