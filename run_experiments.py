"""python run_experiments.py --config configs/frozen.json --output results/full"""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
from bandits.environment import make_environment, policy_randomness
from bandits.estimators import oracle_windows
from bandits.metrics import recovery_delays
from bandits.runner import run_compiled


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/frozen.json')
    parser.add_argument('--output', default='results/full')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.smoke:
        cfg.update(horizon=1000, seeds=2, rhos=[.05], deltas=[.5], trace_every=50)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out/'traces').mkdir(exist_ok=True)
    (out/'config.json').write_text(json.dumps(cfg, indent=2))
    start = time.time()
    rows, delays, selections = [], [], []
    k, horizon = cfg['k'], cfg['horizon']
    methods = [('full_history', 0, horizon), ('fixed_memory', 2, 1),
               ('periodic_restart', 3, 1)]
    methods += [(f'sw_{w}', 1, w) for w in cfg['windows']]
    methods += [('oracle_local', 1, -1)]
    for schedule in cfg['schedules']:
        for rho in cfg['rhos']:
            for delta in cfg['deltas']:
                cell = []
                for seed in range(cfg['seeds']):
                    env = make_environment(cfg, rho, delta, seed, schedule)
                    randoms = policy_randomness(horizon, seed)
                    for name, mode, w in methods:
                        windows = (oracle_windows(env.budgets, cfg['sigma'], horizon) if w == -1
                                   else np.full(k, w, dtype=np.int64))
                        actions, estimates, regret, times, trace = run_compiled(
                            env.means, env.noise, randoms, mode, windows,
                            cfg['fixed_memory'], cfg['restart_period'], cfg['epsilon'], cfg['trace_every'])
                        # Drift recovery begins once the ramp has completed.
                        anchor = env.drift_end
                        delay = recovery_delays(estimates, actions, env.means, env.changed,
                                                anchor, delta, cfg['recovery_tolerance_fraction'],
                                                cfg['recovery_consecutive_visits'])
                        dd = delay[env.changed]
                        restricted = np.where(np.isnan(dd), horizon-anchor, dd)
                        row = dict(schedule=schedule, rho=rho, delta=delta, seed=seed, method=name,
                                   regret=float(regret[-1]), pre_regret=float(regret[env.change_time-1]),
                                   post_regret=float(regret[-1]-regret[env.change_time-1]),
                                   recovery_restricted_mean=float(restricted.mean()),
                                   recovery_observed_mean=float(np.nanmean(dd)) if np.any(~np.isnan(dd)) else '',
                                   censored_fraction=float(np.isnan(dd).mean()))
                        rows.append(row)
                        cell.append(row)
                        for arm in np.flatnonzero(env.changed):
                            delays.append(dict(schedule=schedule, rho=rho, delta=delta, seed=seed,
                                               method=name, arm=int(arm), delay='' if np.isnan(delay[arm]) else delay[arm],
                                               censored=bool(np.isnan(delay[arm])), censor_limit=horizon-anchor))
                        filename = f'{schedule}_rho{rho}_delta{delta}_seed{seed}_{name}.npz'
                        np.savez_compressed(out/'traces'/filename, times=times,
                                            regret=regret[times-1], w_eff=trace, changed=env.changed,
                                            windows=windows, budgets=env.budgets,
                                            actions=actions.astype(np.int16))
                # One global W per scenario selected on the mean over ALL seeds.
                candidates = {f'sw_{w}': np.mean([r['regret'] for r in cell if r['method'] == f'sw_{w}'])
                              for w in cfg['windows']}
                winner = min(candidates, key=candidates.get)
                selections.append(dict(schedule=schedule, rho=rho, delta=delta,
                                       selected_window=int(winner[3:]), mean_regret=candidates[winner]))
                for row in cell:
                    if row['method'] == winner:
                        rows.append(dict(row, method='oracle_global'))
                for row in list(delays):
                    if (row['schedule'], row['rho'], row['delta'], row['method']) == (schedule, rho, delta, winner):
                        delays.append(dict(row, method='oracle_global'))
                write_csv(out/'runs.csv', rows)
                write_csv(out/'detection_delays.csv', delays)
                write_csv(out/'oracle_selection.csv', selections)
                print(f'{schedule} rho={rho} delta={delta}: best {winner}, complete', flush=True)
    source_files = list(Path('bandits').glob('*.py'))+[Path('run_experiments.py'), Path(args.config)]
    manifest = dict(elapsed_seconds=time.time()-start, python=platform.python_version(),
                    numpy=np.__version__, platform=platform.platform(), trajectories=len(rows),
                    source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files})
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
