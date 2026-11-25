# Method fidelity

| Method | Reproduced concept | Replaced | Omitted | Retuned |
| --- | --- | --- | --- | --- |
| DeCCaF adaptation | Pooled provider-aware correctness | LightGBM/CP-SAT replaced by histogram/HiGHS; changed feedback and cost | Original end-to-end pipeline | Four candidates, not published 120-trial search |
| OvA adaptation | Independent correctness heads | Published surrogate replaced by binary histograms minus fixed local confidence | Full surrogate/calibration/conformal pipeline | Four candidates; original total search budget unestablished |

Concept implementation is not numerical reproduction of a published experiment. Detailed primary sources are in Supplementary_Material/Baseline_Deviation_Matrix.md.
