"""Tune B-owned final baselines on the preregistered training seeds only.

The output is a local lock manifest. A shared Git tag should record it before
the final 0..49 evaluation is launched.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from bandits.environment import policy_randomness
from bandits.final_environment import make_final_environment
from bandits.final_policies import SlidingWindowUCB, DiscountedUCB, GaussianGLRUCB, run_policy
from bandits.runner import run_compiled


def candidates(cfg):
    k, sigma, bonus = cfg['k'], cfg['sigma'], cfg['ucb_bonus']
    for window in cfg['global_windows']:
        yield 'locked_global', {'window': window}, None
    for window in cfg['sw_ucb_windows']:
        yield 'sw_ucb', {'window': window}, lambda w=window: SlidingWindowUCB(k, sigma, w, bonus)
    for gamma in cfg['d_ucb_gammas']:
        yield 'd_ucb', {'gamma': gamma}, lambda g=gamma: DiscountedUCB(k, sigma, g, bonus)
    for kind in ('local', 'global'):
        for alpha in cfg['glr_alpha_values']:
            for threshold in cfg['glr_thresholds']:
                yield f'glr_{kind}', {'alpha': alpha, 'threshold': threshold}, (
                    lambda typ=kind, a=alpha, th=threshold:
                    GaussianGLRUCB(k, sigma, typ, a, th,
                                   cfg['glr_check_every'], cfg['glr_split_every'], bonus))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/final_report.json')
    parser.add_argument('--output', default='results/final/tuning')
    parser.add_argument('--seeds', type=int, default=10)
    args = parser.parse_args()
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    if not 1 <= args.seeds <= 10:
        raise ValueError('tuning seeds must be 1..10')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cell in cfg['tuning_cells']:
        for seed in range(cfg['tuning_seeds'][0], cfg['tuning_seeds'][0] + args.seeds):
            env = make_final_environment(cfg, cell['rho'], cell['delta'], seed, cell['schedule'])
            randoms = policy_randomness(cfg['horizon'], seed)
            for name, params, factory in candidates(cfg):
                if factory is None:
                    _, _, regret, _, _ = run_compiled(
                        env.means, env.noise, randoms, 1,
                        np.full(cfg['k'], params['window'], dtype=np.int64),
                        128, 4096, cfg['epsilon'], cfg['trace_every'])
                else:
                    _, regret, _, _ = run_policy(env, factory(), randoms, cfg['trace_every'])
                rows.append(dict(schedule=cell['schedule'], rho=cell['rho'], delta=cell['delta'],
                                 seed=seed, method=name, parameters=json.dumps(params, sort_keys=True),
                                 regret=float(regret[-1])))
            print(cell, seed, 'complete', flush=True)
    with (out / 'runs.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_candidate = {}
    for row in rows:
        key = (row['method'], row['parameters'])
        by_candidate.setdefault(key, []).append(row['regret'])
    selections = {}
    for method in sorted(set(method for method, _ in by_candidate)):
        options = [(float(np.mean(scores)), params) for (name, params), scores in by_candidate.items()
                   if name == method]
        mean, params = min(options)
        selections[method] = dict(parameters=json.loads(params), mean_regret=mean,
                                  n_scores=len(by_candidate[(method, params)]))
    source_paths = [cfg_path, Path('bandits/final_environment.py'), Path('bandits/final_policies.py'),
                    Path('bandits/runner.py'), Path('tune_final_baselines.py')]
    manifest = dict(status='training_only', tuning_seed_range=[cfg['tuning_seeds'][0],
                    cfg['tuning_seeds'][0] + args.seeds - 1], evaluation_seed_range=cfg['evaluation_seeds'],
                    candidate_count_per_method={m: sum(name == m for name, _, _ in candidates(cfg))
                                                for m in selections}, selections=selections,
                    source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths})
    assert max(manifest['candidate_count_per_method'].values()) <= cfg['max_tuning_candidates_per_method']
    (out / 'locked_baselines.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(selections, indent=2))


if __name__ == '__main__':
    main()
