"""GLR threshold/delay/false-alarm sweep for the final detection comparison."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from bandits.environment import policy_randomness
from bandits.final_environment import make_final_environment
from bandits.final_metrics import alarm_metrics
from bandits.final_policies import GaussianGLRUCB, run_policy
from run_final_cell import cells, exact_git_tag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/final_report.json')
    parser.add_argument('--lock', default='results/final/final_lock.json')
    parser.add_argument('--cell-index', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', default='results/final/detection_sweep')
    parser.add_argument('--thresholds', type=float, nargs='+', default=[5., 10., 15., 20., 25.])
    parser.add_argument('--provisional', action='store_true')
    parser.add_argument('--horizon', type=int)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if args.horizon:
        if not args.provisional:
            raise ValueError('short horizon only allowed for provisional smoke tests')
        cfg['horizon'] = args.horizon
    if not args.provisional:
        if not cfg['evaluation_seeds'][0] <= args.seed <= cfg['evaluation_seeds'][1]:
            raise ValueError('evaluation seed outside pinned range')
        lock = json.loads(Path(args.lock).read_text(encoding='utf-8'))
        if lock['status'] != 'prepared' or exact_git_tag() is None:
            raise RuntimeError('formal detection sweep requires the tagged final lock')
        for source, digest in lock['source_sha256'].items():
            if hashlib.sha256(Path(source).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f'changed locked source: {source}')
        selections = lock['selections']
    else:
        selections = {f'glr_{kind}': {'parameters': {'alpha': cfg['glr_alpha']}}
                      for kind in ('local', 'global')}
    schedule, rho, delta = cells(cfg)[args.cell_index]
    env = make_final_environment(cfg, rho, delta, args.seed, schedule)
    randoms = policy_randomness(cfg['horizon'], args.seed)
    summaries, events = [], []
    for kind in ('local', 'global'):
        alpha = selections[f'glr_{kind}']['parameters']['alpha']
        for threshold in args.thresholds:
            policy = GaussianGLRUCB(cfg['k'], cfg['sigma'], kind, alpha, threshold,
                                    cfg['glr_check_every'], cfg['glr_split_every'], cfg['ucb_bonus'])
            actions, regret, _, _ = run_policy(env, policy, randoms, cfg['trace_every'])
            scored = alarm_metrics(policy.alarms, actions, env)
            summaries.append(dict(schedule=schedule, rho=rho, delta=delta, seed=args.seed,
                method=f'glr_{kind}', alpha=alpha, threshold=threshold,
                regret=float(regret[-1]), alarms=len(policy.alarms),
                stable_false_per_1000=scored['stable_false_per_1000'],
                pre_change_false_per_1000=scored['pre_change_false_per_1000'],
                event_miss_fraction=scored['event_miss_fraction'], provisional=args.provisional))
            for event in scored['events']:
                events.append(dict(method=f'glr_{kind}', threshold=threshold, seed=args.seed,
                                   schedule=schedule, rho=rho, delta=delta, **event))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    stem = f'cell{args.cell_index:02d}_seed{args.seed:04d}'
    for suffix, rows in [('summary', summaries), ('events', events)]:
        if rows:
            with (out / f'{stem}_{suffix}.csv').open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print(f'{len(summaries)} GLR trajectories, {len(events)} event rows')


if __name__ == '__main__':
    main()
