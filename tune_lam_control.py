"""C training: select the global_gap control window on tuning seeds only.

Same 4-candidate grid as B's locked_global, same two predeclared abrupt cells,
seeds 100..109. LAM hyperparameters are retained from the milestone (selection
history disclosed in configs/lam_final.json), not retuned here.
"""
import csv, json
from pathlib import Path
import numpy as np
from bandits.environment import policy_randomness
from bandits.final_environment import make_final_environment
from bandits.final_policies import run_policy
from bandits.lam_final import build, DEFAULTS

cfg = json.loads(Path('configs/final_report.json').read_text())
rows = []
for cell in cfg['tuning_cells']:
    for seed in range(cfg['tuning_seeds'][0], cfg['tuning_seeds'][1] + 1):
        env = make_final_environment(cfg, cell['rho'], cell['delta'], seed, cell['schedule'])
        R = policy_randomness(cfg['horizon'], seed)
        for w in cfg['global_windows']:
            p = build('global_gap', env, cfg, dict(DEFAULTS, control_window=w))
            _, reg, _, _ = run_policy(env, p, R)
            rows.append(dict(rho=cell['rho'], seed=seed, window=w, regret=float(reg[-1])))
out = Path('results/final/tuning/lam_control_runs.csv')
with out.open('w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
means = {w: np.mean([r['regret'] for r in rows if r['window'] == w]) for w in cfg['global_windows']}
for w, m in means.items():
    print(w, round(m, 1), {rho: round(np.mean([r['regret'] for r in rows if r['window'] == w and r['rho'] == rho]), 1) for rho in (.05, .25)})
best = min(means, key=means.get)
print('selected', best)
Path('configs/lam_final.json').write_text(json.dumps(dict(
    parameters=dict(DEFAULTS, control_window=int(best)),
    candidates_per_method=dict(global_gap=len(means), lam_per_arm=0, lam_global=0, lam_ucb=0),
    control_training_mean_regret={str(k): v for k, v in means.items()},
    stale_pull_reset=False,
    selection_history=('eta, alpha, c, c0 retained from the milestone: coordinate-wise tuning on '
                       'seeds 100-104 in the milestone U(0,1)+promotion environment at rho=0.1. '
                       'Not retuned on this grid. lam_ucb uses the harness ucb_bonus (untuned). '
                       'global_gap window: 4 candidates (B locked_global grid) on seeds 100-109, '
                       'abrupt rho in {0.05,0.25}, Delta=0.5, by mean regret.')), indent=2))
