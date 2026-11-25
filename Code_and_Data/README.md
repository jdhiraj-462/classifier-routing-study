# Scientific code and data

Run from the package root with Python 3.12 and the dependencies in scientific_requirements.lock (requirements.txt lists the direct packages). Scripts resolve the package root from their own location. Source data are in the data subfolder.

Policy-load and feature-access extension:

```bash
python Code_and_Data/policy_access_experiments.py
python Code_and_Data/policy_access_analysis.py
```

These overwrite Results/Policy_and_Access and generate 1,280 service and 480 access outcome rows; the analysis checks all 1,760 saved outcomes. Run them in a disposable copy to keep the delivered files.

Other entry points: service_simulation.py, finite_pool_robustness.py, cost_grid.py, cost_event_audit.py, state_stress.py, mechanism_controls.py, router_tuning.py, provider_subsets.py and http_prototype.py. The HTTP script starts local processes. model_primitives.py and benchmark_models.py are imported libraries; cleaned_benchmarks.py implements the cleaned Dry Bean and WDBC pipeline. Results/Benchmarks holds the primary benchmark results, and Results/Manuscript_Tables maps every manuscript table and figure to its result file.

Prediction and event caches (*.npz) are included only in the full reproducibility package. Scripts that re-run allocations from cached predictions need that package.
