# Team handoff and file ownership

Suggested ownership: B owns `bandits/environment.py`, `estimators.py`, `runner.py`, `metrics.py`, `run_experiments.py`, `analyze_results.py`, `configs/`, `tests/test_core.py`, and baseline results. A owns new theory files under `theory/`. C owns new `bandits/lam.py`, `bandits/exploration.py`, `run_lam.py`, and LAM tests/results. Do not edit each other's files concurrently; propose interface changes before editing B's frozen files.

## C integration

Implement the protocol in `bandits/estimators.py`. No subclass is required. Use `run_estimator` with a factory-created estimator per seed and `make_environment` / `policy_randomness` to reproduce B's exact scenarios. Start with the default epsilon-greedy policy to isolate memory effects, then pass a policy callable for gap/staleness exploration. The policy signature is `(estimator, t, random_row) -> arm`; keep last_visit in the policy instance. Because the callable executes before observation, it can read the chosen arm's old last_visit, apply any intended stale-weight reset, then record the current visit. Never access env.means, budgets or noise in the learned estimator/policy.

```python
import json
from pathlib import Path
from bandits.environment import make_environment, policy_randomness
from bandits.runner import run_estimator
# from bandits.lam import LAM  # supplied by C
cfg = json.loads(Path('configs/frozen.json').read_text())
env = make_environment(cfg, rho=.05, delta=.5, seed=0)
randoms = policy_randomness(cfg['horizon'], 0)
# output = run_estimator(env, LAM(cfg['k']), randoms,
#                        epsilon=cfg['epsilon'], trace_every=cfg['trace_every'])
# actions, post_update_estimates, cumulative_regret, times, horizons = output
```

Use the same reward before update for squared prediction loss. Freeze eta, mixing floor alpha, c, optimism coefficient and tau in a C-owned config. The generic runner does not enforce estimator internals. Provide ablation flags in C's runner for select/mixture, optimism and gap weighting. LAM is not a hidden stub in B's reported results.

## A review points

- Visit-clock windows versus calendar-clock windows are different estimators.
- T_k=T/K is a design allocation, not the endogenous realized number of visits.
- Abrupt B_k and smooth drift B_k do not imply the same tight bias model.
- The local formula is privileged, but is not a regret-optimal oracle.
- Dynamic pseudo-regret compares to the instantaneous optimal mean at each round.
- Empirical recovery is not a statistical change alarm.
- No rho^(1/3) improvement is assumed or asserted by the implementation.

No remote repository was configured or supplied. The project skeleton is ready for version control and team transfer; no claim of a remote push is made.
