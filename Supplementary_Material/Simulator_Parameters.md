# Table C Complete simulator parameters

| Regime | Ready→down / down→ready | Initial/stationary ready | Delay | Background Poisson mean | Slot loss | Deadline ms |
| --- | --- | --- | --- | --- | --- | --- |
| Reference | .1 / .3 | .75 | 0 or 3 | 2 | .2 | 100 |
| Persistent | .02 / .06 | .75 | 0 or 3 | 2 | .2 | 100 |
| Rapid | .25 / .75 | .75 | 0 or 3 | 2 | .2 | 100 |
| Overload | .1 / .3 | .75 | 0 or 3 | 8 | .5 | 50 |

Three providers, two workers each, batch at most 64, per-provider capacity floor(.25n), attempt budget floor(.4n), ineligibility .25. Service lognormal means 8/12/18 ms, log standard deviation .35, execution failure .05. Allocation t=3+2b observes t−delay; reservation t+1. No common outage multiplier. Each worker starts at backlog × provider mean / 2. Requests enter in ascending row order; rejection wait 1 ms; timeout at accumulated worker finish time, with timed-out jobs retaining occupancy. Execution failure follows the deadline check. Queues reset per batch. Local fallback label and zero additional local wait are conventions. The cost grid crosses (0,0), (0,.05), (.01,0) and (.01,.05); all attempts pay c and statuses 2–5 additionally pay lambda.

Telemetry: 8192 training and 4096 validation requests per unique seed/regime/delay; 80 fits shared across tasks. Laplace rates condition on provider/readiness among eligible attempted calls; marginal ignores readiness; gate selects lower eligible-validation Brier, ties marginal. Shared exogenous events do not remove assignment-dependent queueing. Model has no policy-invariance guarantee.
