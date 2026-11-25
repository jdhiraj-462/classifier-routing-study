# Ten-field baseline deviation matrix

| Field | DeCCaF adaptation | OvA adaptation |
| --- | --- | --- |
| Method and citation | DeCCaF [6] | OvA [7] |
| Original objective | Expected misclassification cost | Multi-expert deferral risk |
| Feedback | Supports one expert prediction per training record | Supervised labels and expert predictions |
| Capacity | Global workload constraints | Expert choice/conformal set; batch caps added here |
| Failure/completion | No matched queue/failure experiment from this paper | No matched queue/failure experiment from this paper |
| Optimizer | LightGBM and CP-SAT with 60-second allocation limit | Surrogate learning and expert choice |
| Tuning | 120 Bayesian trials, 100 startup, month-seven validation | Original aggregate search budget not established by source check |
| Current adaptation | Pooled histogram correctness model with provider identity, fixed local baseline, HiGHS, four candidates | Three binary histogram correctness heads minus fixed local confidence; four candidates |
| Deviations | Different feedback, model, costs, search and allocator; full machine predictions available here | Full surrogate, conformal and calibration pipeline not reproduced |
| Permitted inference | Component-level comparison only; no end-to-end reproduction or inherited guarantee | Independent-head component comparison only; no inherited theoretical guarantee |

Primary sources: https://arxiv.org/html/2403.06906v3 (Sections 3.3 and Appendix D); https://proceedings.mlr.press/v206/verma23a/verma23a.pdf . See manuscript references for full citations.
