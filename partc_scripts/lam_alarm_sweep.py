"""LAM detection sweep: alarms at every threshold for LAM methods, one cell/seed."""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bandits.environment import policy_randomness
from bandits.final_environment import make_final_environment
from bandits.final_metrics import alarm_metrics
from bandits.final_policies import run_policy
from bandits.lam_final import make_policies
from run_final_cell import cells

cell, seed, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
cfg = json.loads(Path(str(Path(__file__).resolve().parent.parent / 'configs/final_report.json')).read_text())
schedule, rho, delta = cells(cfg)[cell]
env = make_final_environment(cfg, rho, delta, seed, schedule)
R = policy_randomness(cfg['horizon'], seed)
summary, events = [], []
for name, pol in make_policies(env, cfg, {}, methods=('lam_per_arm', 'lam_global', 'lam_per_arm_uniform', 'lam_ucb')):
    actions, _, _, _ = run_policy(env, pol, R)
    for h, alarms in pol.alarms_by_threshold.items():
        s = alarm_metrics(alarms, actions, env)
        summary.append(dict(schedule=schedule, rho=rho, delta=delta, seed=seed, method=name, threshold=h,
                            alarms=len(alarms), miss=s['event_miss_fraction'],
                            stable_fa=s['stable_false_per_1000'], pre_fa=s['pre_change_false_per_1000']))
        for e in s['events']:
            events.append(dict(schedule=schedule, rho=rho, delta=delta, seed=seed, method=name, threshold=h,
                               arm=e['arm'], change_round=e['change_round'], delay=e['delay'], missed=e['missed'],
                               pre_change_gap=e['pre_change_gap'], was_pre_change_best=e['was_pre_change_best'],
                               pulls_after=int((actions[e['change_round']:e['change_round'] + 5000] == e['arm']).sum())))
out.mkdir(parents=True, exist_ok=True)
for fn, rows in ((f'cell{cell:02d}_seed{seed:04d}_summary.csv', summary), (f'cell{cell:02d}_seed{seed:04d}_events.csv', events)):
    if rows:
        tmp = out / (fn + '.tmp')
        with tmp.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        tmp.replace(out / fn)
