# Fitted gain, service completion and state pruning in capacity-constrained classifier routing

Code, data, protocols and complete results for the manuscript "Fitted Gain, Service Completion and State Pruning in Capacity-Constrained Classifier Routing: A Controlled Empirical Study".

The study separates three quantities in classifier routing under shared capacity: the fitted correctness gain that the router optimises, whether the partner call completes, and the utility left after attempt costs. It uses four classification tasks, exact (flow-based) and greedy allocators, a matched queue simulator, exhaustive known-mean controls and a single-host HTTP prototype.

## Main findings

- On fitted benchmarks, exact assignment exceeds greedy assignment by at most 0.17 percentage points, because the fitted gains rank partners weakly (Spearman correlation 0.09 to 0.34). Constructed two-request bottlenecks with known gains reach 9.7 points.
- A completion-adjusted score raises utility over state pruning by 0.56 to 0.90 points on every task at attempt charge 0.01 and failure penalty 0.05, mainly by avoiding failed calls.
- Completion estimates fitted on reference-load telemetry overpredict completion by 46 to 63 points under overload, and routing then falls below local prediction on two tasks.
- Pruning partners on a delayed readiness signal has a negative mean effect in 54 of 80 stress cells and helps only when outages persist longer than the observation delay.
- A full-feature local model beats restricted-view routing on three of four tasks; with full local features, routing still adds 10.0 points on the synthetic task.

## Repository layout

```
Code_and_Data/            experiment code, frozen protocol files, pinned dependencies, source data
  data/                   dry_bean.csv (13,611 rows), Dry_Bean_Dataset.arff, wdbc.csv
  *_protocol.json         protocols frozen before each experiment
Results/
  Manuscript_Tables/      one CSV per manuscript table, figure and section result (start here)
  Benchmarks/             primary 20-seed static benchmark, diagnostics, full-view and sensitivity results
  Cleaned_Predictions/    predictions and results on duplicate-free Dry Bean and WDBC
  Benchmark_Predictions/  prediction caches for Digits and Synthetic, and historical raw Dry Bean outputs
  State_Stress/           80-cell state-pruning stress test
  Service_and_Robustness/ completion comparison, finite-pool controls, HTTP joint summaries
  Cost_and_Comparisons/   full cost grid, paired intervals, allocation audit, HTTP trial summary
  Mechanisms_and_HTTP/    two-request known-mean controls, tuning, partner subsets, HTTP prototype logs
  Policy_and_Access/      calibration under load shift and feature-access extension
  Internal_Validation/    clean-directory refit, service regeneration and calibration checks
Supplementary_Material/   supplementary methods, tables S0 to S6, simulator parameters, matrices, evidence map
Figures/                  Figures 1 to 4 of the manuscript
```

Prediction and event caches are stored as `.npz` files (640 files, each under 10 MB).

## Setup

Python 3.12 on Linux was used.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r Code_and_Data/scientific_requirements.lock
```

`Code_and_Data/requirements.txt` lists the direct dependencies (numpy 2.3.5, scipy 1.17.0, scikit-learn 1.8.0, pandas 2.2.3, matplotlib 3.10.8, threadpoolctl 3.6.0). Scripts find the repository root from their own location, so run them from the root. Most scripts overwrite files in `Results/`; work in a copy if you want to keep the delivered results.

## Reproducing the experiments

| Script | Experiment | Writes to |
| --- | --- | --- |
| `cleaned_benchmarks.py` | 20-seed static benchmark on duplicate-free Dry Bean and WDBC | `Results/Cleaned_Predictions` |
| `benchmark_models.py` | Model, router and allocation library; Digits and Synthetic prediction caches | `Results/Benchmark_Predictions` |
| `state_stress.py` | State-pruning stress test (5 regimes, 2 delays, 2 views) | `Results/State_Stress` |
| `service_simulation.py` | Completion-adjusted routing in the queue simulator | `Results/Service_and_Robustness` |
| `cost_grid.py`, `cost_event_audit.py` | Full cost grid and event reconstruction | `Results/Cost_and_Comparisons` |
| `finite_pool_robustness.py` | Four-request known-mean control (162 conditions) | `Results/Service_and_Robustness` |
| `mechanism_controls.py` | Two-request known-mean control (128 conditions) | `Results/Mechanisms_and_HTTP` |
| `router_tuning.py` | Equal-candidate tuning and full-feature local models | `Results/Mechanisms_and_HTTP` |
| `provider_subsets.py` | All partner subsets | `Results/Mechanisms_and_HTTP` |
| `http_prototype.py` | Single-host HTTP prototype (starts local server processes) | `Results/Mechanisms_and_HTTP` |
| `service_summaries.py` | Summaries of service, finite-pool and HTTP results | `Results/Service_and_Robustness` |
| `policy_access_experiments.py`, `policy_access_analysis.py` | Calibration under load shift and feature access | `Results/Policy_and_Access` |
| `calibration_diagnostics.py` | Completion calibration diagnostics | `Results/Internal_Validation` |

`model_primitives.py` and `benchmark_models.py` are imported by other scripts. Their standalone runners use the raw Dry Bean file and must not replace the cleaned benchmark. `Results/Benchmarks` holds the merged primary results used in the manuscript.

Example:

```bash
python Code_and_Data/policy_access_experiments.py
python Code_and_Data/policy_access_analysis.py
```

## From manuscript to files

`Results/Manuscript_Tables/README.md` maps every table and figure to a CSV and to its source file. `Supplementary_Material/Reproduction_Map.md` gives the same map at the level of result folders.

| Manuscript item | File |
| --- | --- |
| Table 4, static accuracy | `Results/Manuscript_Tables/Table04_static_accuracy.csv` |
| Table 5, exact minus greedy | `Results/Manuscript_Tables/Table05_exact_minus_greedy.csv` |
| Table 6, gain diagnostics | `Results/Manuscript_Tables/Table06_gain_diagnostics.csv` |
| Section 5.2, full-view and tuning | `Results/Manuscript_Tables/Section5_2_*.csv` |
| Tables 7 and 8, utility by policy | `Results/Manuscript_Tables/Table07_08_utility_by_policy_c0.01_l0.05.csv` |
| Table 9, cost grid | `Results/Manuscript_Tables/Table09_gate_cost_grid.csv` |
| Table 10, load shift | `Results/Manuscript_Tables/Table10_load_shift_source.csv` |
| Section 5.5, state pruning | `Results/Manuscript_Tables/Section5_5_state_pruning_cells.csv` |
| Figure 4, four-request control | `Results/Manuscript_Tables/Figure4_four_request_gaps.csv` |
| Table 11, HTTP prototype | `Results/Manuscript_Tables/Table11_http_trials.csv` |
| Table 12, feature access | `Results/Manuscript_Tables/Table12_feature_access.csv` |
| Table 13, allocation audit | `Results/Manuscript_Tables/Table13_allocation_audit.csv` |

## Data

- Digits: the 1,797-example scikit-learn sample of the UCI Optical Recognition of Handwritten Digits data (doi:10.24432/C50P49), loaded with scikit-learn 1.8.
- Dry Bean: UCI Dry Bean Dataset (doi:10.24432/C50S4B), CC BY 4.0, redistributed in `Code_and_Data/data`. The analyses remove 68 exact duplicate feature vectors before splitting, leaving 13,543 rows.
- WDBC: UCI Breast Cancer Wisconsin (Diagnostic) (doi:10.24432/C5DW2B), also loaded with scikit-learn. It is used only as a routing benchmark, with no clinical claim.
- Synthetic: generated per seed with `make_classification` (see `model_primitives.py`).

## Statistical reporting

The unit of analysis is a paired seed. Intervals are descriptive 95% percentile intervals from 10,000 bootstrap resamples of paired seed differences. Observed datasets are re-split across seeds, so intervals describe the repeated protocol, not new datasets.

## Validation

Every allocation is checked for eligibility, per-request, budget and capacity constraints. `Results/Internal_Validation` contains a clean-directory refit of the 80 heterogeneous configurations, a regeneration of the service results from cached predictions, and calibration checks. These checks were run in the same pinned environment; no independent reproduction has been performed.

## Notes

- Protocol files and execution reports are kept exactly as they were frozen; their hashes are recorded in the execution reports. Their status fields record that later protocols were written after earlier results had been seen.
- `Results/Benchmark_Predictions` also contains historical outputs on the raw 13,611-row Dry Bean file. They are excluded from all manuscript tables and must not be merged with the cleaned results.

## License

Code is released under the MIT License (see `LICENSE`). The Dry Bean data keep their CC BY 4.0 licence.

## Citation

Citation details will be added after publication.
