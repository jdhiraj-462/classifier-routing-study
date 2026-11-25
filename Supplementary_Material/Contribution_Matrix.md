# Contribution comparison

The primary contribution is an empirical characterization of allocation and service-state failure regimes, supported by controlled conditional-gain experiments and a single-host HTTP prototype. No new deferral loss, matching algorithm, general value-of-information theorem or first-ever failure-aware orchestration method is claimed.

This matrix compares problem formulations. It is not a ranking of published systems, and the numerical baselines are explicitly adaptations. References use source names to avoid ambiguity when manuscript references are renumbered.

| Work | Objective | Key assumptions | Feedback requirements | Constraints | Failure and state model | Guarantees | Empirical scope and distinction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Alves et al., DeCCaF, TMLR 2024 | Expected error cost | Expert correctness model and specified error costs | Supports one expert prediction per training instance | Expert workloads and global assignment | Capacity model; does not supply this paper's paired heartbeat/queue experiment | Stated correctness/assignment formulation; not a guarantee for our forest | Fraud-alert benchmark and synthetic analysts; already combines correctness and constrained assignment. Our question isolates stale observations and completion under common potential events. |
| Verma et al., AISTATS 2023 | Multi-expert deferral risk | Classifier and expert demonstrations; specified surrogate losses | Joint labels and expert predictions in the supervised formulation | Expert selection and conformal subset selection | Does not evaluate this prototype's persistent service queues | Consistency and calibration analysis for proposed losses | Image, galaxy, skin-lesion and hate-speech tasks; our histogram-head adaptation is not its complete system. |
| Mao et al., ICML 2025 | Multi-expert deferral risk | Hypothesis-class and stated noise assumptions | Learning formulation in proceedings record | One- and two-stage routing | Queue/state cost experiment not established from the inspected record | Realizable H-consistency, H-consistency and related guarantees under stated assumptions | Record-level positioning only; full PDF retrieval failed. No claim that this paper exhaustively excludes overlap. |
| Dang et al., online deferral preprint v5, 2026 | Online deferral regret | Evolving experts and specified calibration/comparator assumptions | Queried-action bandit correctness | Sequential decisions over a changing pool | Time-varying availability and reliability | Regret bounds under stated assumptions | Availability-aware deferral is already explicit. Our offline full-feedback experiments cannot compete with its online guarantees; they examine fixed-policy allocation and completed outcomes. |
| Zhou et al., IET Software 2020 | QoS-aware service composition | Parametric service and environment models | Model parameters rather than this classifier-training feedback | Functional composition and QoS specifications | Explicit probabilistic environment changes | Probabilistic verification and policy analysis | Service-composition examples; establishes that environment-aware orchestration is prior work. Our scope is classification utility under paired assignments and a small operational implementation. |
| Present study | Characterize when state use and assignment precision change completed classification and utility | Fixed benchmark access contract; known means only in the constructed control; injected prototype workload | Complete offline machine feedback; no online learning | Count budgets, partner admission capacities; utility penalties for heterogeneous attempts | Static masks, simulated dynamic queues, factorial conditional completion, real loopback HTTP queues | Standard flow/error observations and exhaustive control checks; no general estimator guarantee | Three observed datasets, one synthetic task, full-view alternatives, tuned variants, all partner subsets and 12 HTTP trials. External access constraints, long-run multi-host behaviour and independent reproduction remain absent. |

## Baseline implementation differences

| Comparison | Published setting inspected | Implemented here | Reason and remaining limitation |
| --- | --- | --- | --- |
| Pooled correctness inspired by DeCCaF | LightGBM correctness models, cost-sensitive fraud setting and 120-trial Bayesian tuning | Histogram boosting on pooled machine-partner correctness, local features/probabilities and partner identity; four candidates | Common inputs and allocation isolate scoring representation. Different model, feedback, costs and search prevent an end-to-end DeCCaF performance claim. |
| Independent correctness inspired by OvA | Multi-class/expert surrogate construction and calibration/conformal analysis | Three binary correctness heads with the same fixed logistic local model; four candidates | Isolates independent correctness estimation. Does not reproduce the full classifier/rejector training or conformal expert ensemble. |
| Gain regression | Benchmark implementation, not a named published method | Forest regression on partner-minus-local realized correctness; four candidates | Directly targets incremental gain, but finite-sample realized targets do not identify conditional means. |

All three searches use the same router inner split, selection metric, four candidate configurations, test partition, eligibility, budget and capacity. All selected models are refit using the original router data. Equal candidate counts are not equal compute or equal architectural expressiveness. Candidate records, selected IDs, separate costs and test score diagnostics are distributed.

## Source inspection record

Inspected 10 October 2026 using primary sources. The following are a targeted comparison, not an exhaustive systematic review.

- DeCCaF full text, method and Appendix D: https://arxiv.org/html/2403.06906v3 ; publication record: https://openreview.net/forum?id=TAvGZm2Rqb
- Multi-expert OvA full PDF, supervised formulation and consistency/calibration sections: https://proceedings.mlr.press/v206/verma23a/verma23a.pdf
- ICML 2025 verified proceedings record; linked full PDF retrieval failed: https://proceedings.mlr.press/v267/mao25c.html
- Online varying-expert preprint full PDF, formulation and regret assumptions: https://arxiv.org/pdf/2605.12340 ; version record: https://arxiv.org/abs/2605.12340
- QoS/environment composition full text, model and verification sections: https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/iet-sen.2019.0152

Queries covered multi-expert deferral, workload/capacity constraints, online varying experts, and failure/QoS-aware service composition. Search incompleteness remains possible; the paper avoids priority language such as “first” and does not use this matrix to certify novelty.

## Optimizer and tuning boundary

No contribution is assigned to a standard optimizer or expectation formula.

| Work or implemented comparator | Optimization method | Tuning effort and boundary | Properties not reproduced here |
| --- | --- | --- | --- |
| DeCCaF | OR-Tools CP-SAT assignment; reported 60-second stopping limit | Inspected appendix specifies 120 Bayesian trials; no equal-compute replication | Fraud pipeline, LightGBM models, partial-feedback setting and unequal error-cost design |
| Published multi-expert OvA | Surrogate classifier/rejector learning and expert selection; our constrained LP is an added wrapper | Original full system's search is not reproduced or claimed equal | Complete surrogate/calibration pipeline, conformal ensemble and inherited consistency guarantees |
| Mao consistency analysis | Theoretical one/two-stage learning formulations | No numerical competitor implementation; proceedings-record positioning only | Full theoretical setup and empirical reproduction |
| Online varying-expert deferral | Online queried-action learning with stated regret comparator | No online comparator tuning performed here | Bandit feedback, online adaptation and its guarantee assumptions |
| QoS/environment composition | Probabilistic service/environment analysis | No classifier-router search correspondence asserted | Its service-composition model and verification objectives |
| Present fixed gain/pooled/independent variants | Same HiGHS linear relaxation of a standard integral flow problem; greedy ablation | Fixed settings plus four candidates per family in ten-seed extension; search times retained | No state-of-the-art ranking or equal-time search claim |
| Present completion comparison | Same allocator with estimated completion-adjusted score | Laplace frequency tables from independent randomized telemetry; held-out Brier gate | Does not model full policy-dependent queue feedback or establish optimal information value |
| Present known-mean controls | Exhaustive feasible-assignment enumeration | Numerical factorial, no learned router | Knows conditional means; cannot be substituted for learned benchmark performance |

These comparisons are sufficient to identify component-level differences under common constraints. They are not sufficient to rank complete published systems or certify an exhaustive novelty gap.

## Table B Baseline deviation matrix verified from primary sources

| Field | DeCCaF inspired pooled adaptation | OvA inspired independent adaptation |
| --- | --- | --- |
| Original objective | Cost-sensitive deferral under workload constraints | Multi-expert deferral risk and calibrated correctness |
| Original task | Fraud alerts and simulated analysts | Image, galaxy, skin-lesion and hate-speech classification |
| Feedback | Supports one expert prediction per training instance | Labels and expert demonstrations |
| Capacity | Workload equality or upper-bound assignment | Our batch constraint wrapper is added |
| Completion/failure | Does not supply our queue/Markov experiment | Does not supply our queue/Markov experiment |
| Optimizer | LightGBM correctness models and OR-Tools CP-SAT assignment | Surrogate learning and expert selection |
| Guarantee boundary | Published cost/correctness assumptions | Consistency/calibration under stated loss assumptions; not inherited here |
| Published tuning | 120 Bayesian trials, 100 startup; validation month seven | Matched search budget not established by this source audit |
| Implemented here | Histogram model with provider identity and fixed local prediction | Three binary histogram correctness heads minus fixed local confidence |
| Tuning here | Fixed settings plus four-candidate ten-seed extension | Same inner split and metric, four candidates; not equal computation |
| Omitted properties | Fraud costs, partial feedback, original architecture, original allocation/search | Complete surrogate/calibration/conformal pipeline and original architectures |
| Permitted interpretation | Common-input component comparison, not full reproduction | Common-input component comparison, not full reproduction |

Primary text inspection: https://arxiv.org/html/2403.06906v3 sections 3.3 and Appendix D; https://proceedings.mlr.press/v206/verma23a/verma23a.pdf sections 3–5. OvA does not necessarily require joint classifier/rejector training; that earlier characterization is corrected. The broader matrix positions online changing-expert and QoS/environment work. This is targeted rather than exhaustive; novelty is not certified by absence.
