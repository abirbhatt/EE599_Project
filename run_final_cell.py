"""Run one configuration/seed of the final harness.

Final evaluation requires a tagged final lock and C's `bandits.lam_final` plugin.
`--allow-missing-lam --provisional` is only for integration smoke tests.
"""
import argparse
import csv
import hashlib
import importlib
import json
import subprocess
from pathlib import Path
import numpy as np
from bandits.environment import policy_randomness
from bandits.estimators import oracle_windows
from bandits.final_environment import make_final_environment, changed_best_fraction
from bandits.final_metrics import alarm_metrics
from bandits.final_policies import (RandomPolicy, TrueMeansPolicy, SlidingWindowUCB,
    DiscountedUCB, GaussianGLRUCB, run_policy)
from bandits.runner import run_compiled


def cells(cfg):
    return [('stationary', 0., .5)] + [(schedule, rho, delta)
        for schedule in cfg['schedules'] for rho in cfg['rhos'] for delta in cfg['deltas']]


def git_head():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def exact_git_tag():
    try:
        return subprocess.check_output(['git', 'describe', '--tags', '--exact-match'],
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def policy_methods(env, cfg, selections, allow_missing_lam):
    k, sigma = cfg['k'], cfg['sigma']
    yield 'random', RandomPolicy(k)
    yield 'true_uniform', TrueMeansPolicy(env.means, cfg['epsilon'], 'uniform')
    yield 'true_gap', TrueMeansPolicy(env.means, cfg['epsilon'], 'gap', cfg['gap_c'])
    yield 'sw_ucb', SlidingWindowUCB(k, sigma,
        selections['sw_ucb']['parameters']['window'], cfg['ucb_bonus'])
    yield 'd_ucb', DiscountedUCB(k, sigma,
        selections['d_ucb']['parameters']['gamma'], cfg['ucb_bonus'])
    for kind in ('global', 'local'):
        yield f'glr_{kind}', GaussianGLRUCB(k, sigma, kind,
            selections[f'glr_{kind}']['parameters']['alpha'],
            selections[f'glr_{kind}']['parameters']['threshold'],
            cfg['glr_check_every'], cfg['glr_split_every'], cfg['ucb_bonus'])
    try:
        plugin = importlib.import_module('bandits.lam_final')
    except ModuleNotFoundError as exc:
        if not allow_missing_lam or exc.name != 'bandits.lam_final':
            raise RuntimeError('C must supply bandits/lam_final.py with make_policies(env, cfg, selections)') from exc
    else:
        yield from plugin.make_policies(env, cfg, selections)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/final_report.json')
    parser.add_argument('--lock', default='results/final/final_lock.json')
    parser.add_argument('--output', default='results/final/evaluation')
    parser.add_argument('--cell-index', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--allow-missing-lam', action='store_true')
    parser.add_argument('--provisional', action='store_true')
    parser.add_argument('--horizon', type=int)
    parser.add_argument('--save-traces', action='store_true')
    args = parser.parse_args()
    if args.allow_missing_lam and not args.provisional:
        raise ValueError('LAM may be omitted only in provisional smoke tests')
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if args.horizon:
        if not args.provisional:
            raise ValueError('short horizon is allowed only for provisional smoke tests')
        cfg['horizon'] = args.horizon
    all_cells = cells(cfg)
    if not 0 <= args.cell_index < len(all_cells):
        raise ValueError('cell index out of range')
    if not args.provisional and not cfg['evaluation_seeds'][0] <= args.seed <= cfg['evaluation_seeds'][1]:
        raise ValueError('evaluation seed out of range')
    if args.provisional:
        selections = dict(locked_global=dict(parameters=dict(window=32)),
                          sw_ucb=dict(parameters=dict(window=128)),
                          d_ucb=dict(parameters=dict(gamma=.999)),
                          glr_global=dict(parameters=dict(alpha=cfg['glr_alpha'], threshold=15.)),
                          glr_local=dict(parameters=dict(alpha=cfg['glr_alpha'], threshold=15.)))
    else:
        lock = json.loads(Path(args.lock).read_text(encoding='utf-8'))
        if lock['status'] != 'prepared' or lock['tuning_seed_range'] != cfg['tuning_seeds']:
            raise ValueError('invalid or incomplete final lock')
        if exact_git_tag() is None:
            raise RuntimeError('formal evaluation requires an exact Git tag at HEAD')
        tracked_paths = [args.lock, *lock['source_sha256']]
        dirty = subprocess.check_output(['git', 'status', '--porcelain', '--', *tracked_paths],
                                        text=True).strip()
        if dirty:
            raise RuntimeError(f'locked files are not committed at tagged HEAD: {dirty}')
        for source, digest in lock['source_sha256'].items():
            if hashlib.sha256(Path(source).read_bytes()).hexdigest() != digest:
                raise ValueError(f'code changed after training lock: {source}')
        selections = lock['selections']
    schedule, rho, delta = all_cells[args.cell_index]
    env = make_final_environment(cfg, rho, delta, args.seed, schedule)
    randoms = policy_randomness(cfg['horizon'], args.seed)
    horizon, k = env.means.shape
    best = env.means.max(axis=1)
    expected_random = float(np.sum(best - env.means.mean(axis=1)))
    rows, alarm_rows, event_rows, saved = [], [], [], {}
    source_head = git_head() or ''

    def record(name, actions, regret, trace_times, trace, policy=None):
        if any(row['method'] == name for row in rows):
            raise ValueError(f'duplicate method name: {name}')
        recalculated = float(np.sum(best - env.means[np.arange(horizon), actions]))
        assert np.isclose(regret[-1], recalculated, atol=1e-6)
        detector = policy is not None and hasattr(policy, 'alarms')
        alarms = list(policy.alarms) if detector else []
        scored = alarm_metrics(alarms, actions, env) if detector else None
        rows.append(dict(schedule=schedule, rho=rho, delta=delta, seed=args.seed,
            method=name, regret=float(regret[-1]),
            pre_regret=float(regret[int(horizon * cfg['change_fraction']) - 1])
            if schedule != 'stationary' else '',
            expected_random_regret=expected_random,
            expected_uniform_tax=cfg['epsilon'] * expected_random,
            best_arm_change_fraction=changed_best_fraction(env),
            exploration_regret=getattr(policy, 'exploration_regret', ''),
            exploitation_regret=getattr(policy, 'exploitation_regret', ''),
            alarm_count=len(alarms) if detector else '',
            event_miss_fraction=scored['event_miss_fraction'] if scored else '',
            stable_false_per_1000=scored['stable_false_per_1000'] if scored else '',
            pre_change_false_per_1000=scored['pre_change_false_per_1000'] if scored else '',
            git_hash=source_head, provisional=args.provisional))
        for alarm in alarms:
            alarm_rows.append(dict(method=name, arm=alarm.arm,
                alarm_round=alarm.alarm_round, pull_index=alarm.pull_index,
                threshold=alarm.threshold, statistic=alarm.statistic))
        for event in scored['events'] if scored else []:
            matched = next((a for a in alarms if a.arm == event['arm']
                            and a.alarm_round == event['alarm_round']), None)
            event_rows.append(dict(method=name, **event,
                pull_index=matched.pull_index if matched else '',
                threshold=matched.threshold if matched else '',
                statistic=matched.statistic if matched else ''))
        if args.save_traces:
            saved[name + '_actions'] = actions
            saved[name + '_regret'] = regret[trace_times - 1]
            saved[name + '_w_eff'] = trace
            saved[name + '_times'] = trace_times

    compiled = [('full_history', 0, horizon), ('fixed_memory', 2, 1),
                ('periodic_restart', 3, 1),
                ('locked_global', 1, selections['locked_global']['parameters']['window']),
                ('formula_local', 1, -1)]
    compiled += [(f'window_{w}', 1, w) for w in cfg['oracle_global_windows']]
    for name, mode, w in compiled:
        windows = oracle_windows(env.budgets, cfg['sigma'], horizon) if w == -1 else np.full(k, w)
        actions, _, regret, times, trace = run_compiled(env.means, env.noise, randoms,
            mode, windows.astype(np.int64), 128, 4096, cfg['epsilon'], cfg['trace_every'])
        record(name, actions, regret, times, trace)
    for name, policy in policy_methods(env, cfg, selections, args.allow_missing_lam):
        actions, regret, times, trace = run_policy(env, policy, randoms, cfg['trace_every'])
        record(name, actions, regret, times, trace, policy)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    stem = f'cell{args.cell_index:02d}_seed{args.seed:04d}'
    run_path = out / f'{stem}.csv'
    run_temp = out / f'{stem}.csv.tmp'
    with run_temp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    alarm_path = out / f'{stem}_alarms.csv'
    if alarm_rows:
        alarm_temp = out / f'{stem}_alarms.csv.tmp'
        with alarm_temp.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(alarm_rows[0]))
            writer.writeheader()
            writer.writerows(alarm_rows)
        alarm_temp.replace(alarm_path)
    elif alarm_path.exists():
        alarm_path.unlink()
    if event_rows:
        event_path = out / f'{stem}_events.csv'
        event_temp = out / f'{stem}_events.csv.tmp'
        with event_temp.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(event_rows[0]))
            writer.writeheader()
            writer.writerows(event_rows)
        event_temp.replace(event_path)
    if args.save_traces:
        trace_path = out / f'{stem}.npz'
        trace_temp = out / f'{stem}.npz.tmp'
        with trace_temp.open('wb') as f:
            np.savez_compressed(f, **saved)
        trace_temp.replace(trace_path)
    # The CSV is the completion marker used by resumable launchers.
    run_temp.replace(run_path)
    print(f'{stem}: {len(rows)} methods; {len(alarm_rows)} alarms')


if __name__ == '__main__':
    main()
