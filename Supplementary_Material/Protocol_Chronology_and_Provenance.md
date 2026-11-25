# Protocol chronology and evidence dependencies

This study is exploratory. Each protocol file was frozen before its own execution, but later protocols were written after earlier results had been seen. There is no external preregistration and no independently held-out application domain. The hypotheses organize the evidence; they do not constitute one prospectively registered confirmatory family.

| Stage | Timing relative to evidence | Protocol and outputs | Interpretation |
| --- | --- | --- | --- |
| Stage 1 | Before initial executions | Code_and_Data/base_protocol.json; results | Digits and generated synthetic classification |
| Stage 2 | After initial results | Code_and_Data/benchmark_protocol.json; Results/Benchmark_Predictions | Adds heterogeneous predictors, raw Dry Bean, diagnostics and service simulation |
| Stage 3 | After duplicate audit | Code_and_Data/cleaned_benchmark_protocol.json; Results/Cleaned_Predictions and Results/State_Stress | All current Dry Bean results replaced using 13,543 unique records; WDBC and stress regimes added |
| Stage 4 | After stage 3 results | Code_and_Data/mechanism_protocol.json; Results/Mechanisms_and_HTTP | Equal-candidate selection, all partner subsets, known-gain factorial |
| Stage 4a, prototype | After tuning/mechanism execution and before HTTP execution | Code_and_Data/http_protocol.json | Actual refitted inference and fourfold overload; changes apply only to prototype |
| Stage 5 | After stage 4 results | Code_and_Data/service_protocol.json; Results/Service_and_Robustness | Learned completion comparison and broader finite-pool controls; all declared conditions retained |

## Data versions used by result family

| Result family | Digits and synthetic source | Dry Bean source | WDBC source | Current role |
| --- | --- | --- | --- | --- |
| Initial homogeneous baselines | results | Not evaluated | Not evaluated | Historical reproducibility and supplemental baseline |
| Primary, diagnostics, full view and ordinary sensitivity | Results/Benchmark_Predictions | Results/Cleaned_Predictions, 13,543 cleaned rows | Results/Cleaned_Predictions | Current benchmark evidence |
| Earlier dynamic service comparison | Results/Benchmark_Predictions | Results/Cleaned_Predictions, cleaned | Results/Cleaned_Predictions | Supplementary service evidence |
| Five-regime stress | Cached predictions from above; new common events | Cleaned prediction cache | Current prediction cache | Current simulated service evidence |
| Tuned models and full-feature alternatives | Results/Mechanisms_and_HTTP, refitted selected routers | Cleaned loader | Current loader | Secondary scoring comparison |
| All partner subsets and assignment diagnostics | Retained current predictions | Cleaned prediction cache | Current prediction cache | Composition sensitivity; no new model fits |
| Completion comparison | Ten current restricted heterogeneous fits per task | Cleaned prediction cache | Current prediction cache | New completion calibration, reused classification fits |
| Two-by-two and four-by-three controls | Constructed means and events | No observed dataset | No observed dataset | Mechanism evidence only |
| HTTP prototype | Digits heterogeneous seed 0, provider models refitted | Not evaluated | Not evaluated | Functional single-host proof of concept |
| Historical raw Dry Bean outputs | Not applicable | Results/Benchmark_Predictions, 13,611 rows | Not applicable | Excluded from current tables and conclusions |

The duplicate audit and data hashes are recorded in Results/Mechanisms_and_HTTP/data_provenance.json and Results/Benchmarks/data_audit.json. The audit verifies that the cleaned Dry Bean features contain no exact duplicate vectors. Historical and corrected results are not paired leakage-bias estimates: removing records changes both the record universe and split membership. Do not merge historical raw Dry Bean rows with current results.

## Dependency map and inferential units

Observed source records (reused across seeds) → stratified train/router/test split → trained local/partner models and router → retained predictions → allocations under multiple budgets or service conditions → request outcomes → within-seed metrics → descriptive paired seed summaries.

| Analysis | What is fitted anew | What is reused | Unit and limits |
| --- | --- | --- | --- |
| Twenty-seed static benchmark | Models within each dataset/pool/seed | Source records across splits | Paired seed configuration; not independent domains |
| Full-view ablation | Local predictor and routers | Partners and split IDs | Paired view contrast |
| Ten-seed tuning | Candidate routers and selected refit | Original partner models and split | Paired seed; equal candidate count, not equal compute |
| Resource/subset sensitivities | None | Predictions and often random uniforms | Conditions within a seed; dependent rows |
| Service stress | None | Predictions; paired primitive events | Seed/condition; queues depend on assignments |
| Completion comparison | Completion frequency tables | Forty retained classification configurations | Eighty unique seed/regime/delay telemetry calibrations shared across four tasks; no new classification models |
| Conditional controls | No learned predictor | Random arrays shared across conditions | Designed seed/block; no domain-prevalence inference |
| HTTP | One predictor configuration refitted | Models across twelve trials | Three arrival repetitions per rate/poll setting; short transient trials |

Output-row counts document artifact coverage, not independent evidence strength. The completion telemetry is deliberately identical across tasks for a given seed/regime/delay; duplicated calibration rows must not be treated as independent fits.

## Reproduction coverage

An earlier clean-directory rerun started without prediction caches, retrained all 80 heterogeneous dataset/seed configurations in the same installed environment, and matched 800 primary rows, 400 full-view rows and 160 diagnostic rows, excluding timing. Its report is in Results/Internal_Validation/clean_refit. It did not refit the homogeneous pool or the tuning search, simulate every service condition, or rerun HTTP.

A separate regeneration check rebuilt the completion comparison, finite-pool control, data audit and summaries from the retained prediction caches without retraining classification models. Its report is in Results/Internal_Validation/service_regeneration. HTTP summaries reconstruct existing event logs; they do not rerun live timing. The individual experiment scripts are listed in Code_and_Data/README.md.

All these checks are internal. A second researcher using a separately installed environment has not reproduced the study. Pinned Python dependencies are in requirements.txt; runtime details and hashes are retained in the execution reports. Numerical tolerance is 1e-10 for non-timing checks, not permission to ignore a discrepancy. Hardware and scheduling prevent bitwise timing reproduction.

## Cost-grid extension

An exploratory extension adds the two off-diagonal cost pairs to the cost grid after earlier results had been seen. It uses frozen current classifier predictions and previously estimated telemetry rates; it is not preregistered. The protocol is Code_and_Data/cost_protocol.json. The execution report identifies the 5,120 new and 10,240 total rows. The current canonical cleaned Dry Bean data and shared split hashes are in Results/Cost_and_Comparisons. Primary analysis, cost extension and HTTP summaries have different inferential roles. Prior clean refit and service-regeneration reports are retained as earlier internal checks; independent-person replication and public deposit remain open.

## Policy-load and access extension

The first execution of this extension was not saved. The reported results come from a second execution of the same protocol, whose general outcome was already known, so the results are exploratory and not independent confirmation. Results/Policy_and_Access/input_audit.json records verification of the input source package. Seeds 10–19 reuse the static-benchmark classifier fits; seeds 20–29 fit the declared access groups. All 1,760 added outcome rows pass event reconstruction.
