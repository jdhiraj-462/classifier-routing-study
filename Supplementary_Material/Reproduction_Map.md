# Evidence map for the FCDS manuscript

| Manuscript item | Content | Source file |
| --- | --- | --- |
| Table 1 | Notation | Manuscript only |
| Table 2 | Tasks and split sizes | Code_and_Data/model_primitives.py, Code_and_Data/cleaned_benchmarks.py |
| Table 3 | Simulator regimes | Supplementary_Material/Simulator_Parameters.md, Code_and_Data/state_stress.py |
| Table 4 | Static benchmark accuracy, all policies | Results/Benchmarks/primary.csv; full-local contrast in Results/Cost_and_Comparisons/primary_contrast_summary.csv |
| Table 5 | Exact minus greedy accuracy | Results/Cost_and_Comparisons/primary_contrast_summary.csv |
| Table 6 | Held-out gain diagnostics | Results/Benchmarks/diagnostics.csv (heterogeneous pool, test split) |
| Section 5.2 | Full-view routing and tuned routers | Results/Benchmarks/full_view.csv; Results/Mechanisms_and_HTTP/tuning_test.csv and tuning_paired_effects.csv |
| Tables 7 and 8 | Utility and attempts by policy | Results/Cost_and_Comparisons/cost_grid.csv (grid means); Supplementary Table D |
| Table 9 | Cost-grid paired differences | Results/Cost_and_Comparisons/cost_paired_intervals.csv |
| Table 10 | Calibration under load shift | Results/Policy_and_Access/policy_grid_paired.csv and calibration_grid.csv |
| Section 5.5 | State-pruning stress cells | Results/Cost_and_Comparisons/state_pruning_all_conditions.csv; gate choices in Results/Service_and_Robustness/completion_calibration.csv |
| Section 5.6 | Known-mean controls | Results/Mechanisms_and_HTTP/mechanism_means.csv; Results/Service_and_Robustness/robustness.csv and robustness_condition_gaps.csv |
| Table 11 | HTTP prototype | Results/Cost_and_Comparisons/http_trial_summary.csv; audit counts in Results/Mechanisms_and_HTTP/audit.json and prototype_overhead.csv |
| Table 12 | Feature access | Results/Policy_and_Access/feature_intervals.csv |
| Table 13 | Allocation calls and time | Results/Cost_and_Comparisons/primary_allocation_audit.csv |
| Figure 1 | System roles | Figures/fig_architecture.png |
| Figure 2 | Gain reliability | Figures/fig_gain_reliability.png; Results/Policy_and_Access/gain_reliability.csv |
| Figure 3 | Completion calibration | Figures/fig_completion_calibration.png; Results/Policy_and_Access/policy_calibration.csv |
| Figure 4 | Four-request control gaps | Figures/fig_finite_pool_gaps.png; Results/Service_and_Robustness/robustness_condition_gaps.csv |

Full-view intervals in Section 5.2 are percentile intervals from 10,000 bootstrap resamples of the 20 paired seed differences. Code_and_Data/README.md identifies the executable path. Internal validation reports are in Results/Internal_Validation.
