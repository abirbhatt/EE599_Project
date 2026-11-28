"""Small unified-harness pilot and deterministic oracle sanity check.

The full final grid must wait for C's LAM port and a separately locked tuning run.
This script exercises B-owned reference and UCB/GLR policies on the primary geometry.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from bandits.environment import policy_randomness
from bandits.final_environment import make_final_environment, changed_best_fraction
from bandits.final_policies import (RandomPolicy, TrueMeansPolicy,
    SlidingWindowUCB, DiscountedUCB, GaussianGLRUCB, run_policy)


def methods(env, cfg):
    k, sigma = cfg['k'], cfg['sigma']
    yield 'random', RandomPolicy(k)
    yield 'true_uniform', TrueMeansPolicy(env.means, cfg['epsilon'], 'uniform')
    yield 'true_gap', TrueMeansPolicy(env.means, cfg['epsilon'], 'gap', cfg['gap_c'])
    yield 'sw_ucb', SlidingWindowUCB(k, sigma, 128, cfg['ucb_bonus'])
    yield 'd_ucb', DiscountedUCB(k, sigma, .999, cfg['ucb_bonus'])
    for kind in ('global', 'local'):
        yield f'glr_{kind}', GaussianGLRUCB(k, sigma, kind,
            cfg['glr_alpha'], 15., cfg['glr_check_every'],
            cfg['glr_split_every'], cfg['ucb_bonus'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/final_report.json')
    parser.add_argument('--output', default='results/final/pilot.csv')
    parser.add_argument('--horizon', type=int, default=None)
    parser.add_argument('--seeds', type=int, default=5)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if args.horizon is not None:
        cfg['horizon'] = args.horizon
    if args.seeds < 1 or args.seeds > 5:
        raise ValueError('pilot accepts 1..5 seeds')
    seeds = range(cfg['pilot_seeds'][0], cfg['pilot_seeds'][0] + args.seeds)
    cells = [('stationary', 0., .5), ('abrupt', .05, .5),
             ('abrupt', .25, .5), ('abrupt', 1., .5),
             ('repeated', .05, .5), ('drift', .05, .5)]
    rows = []
    for schedule, rho, delta in cells:
        for seed in seeds:
            env = make_final_environment(cfg, rho, delta, seed, schedule)
            randoms = policy_randomness(cfg['horizon'], seed)
            best = env.means.max(axis=1)
            expected_random = float(np.sum(best - env.means.mean(axis=1)))
            expected_uniform_tax = cfg['epsilon'] * expected_random
            for name, policy in methods(env, cfg):
                actions, regret, _, _ = run_policy(env, policy, randoms, cfg['trace_every'])
                recalculated = float(np.sum(best - env.means[np.arange(len(actions)), actions]))
                assert np.isclose(regret[-1], recalculated, atol=1e-7)
                rows.append(dict(schedule=schedule, rho=rho, delta=delta, seed=seed,
                    method=name, regret=float(regret[-1]),
                    expected_random_regret=expected_random,
                    expected_uniform_tax=expected_uniform_tax,
                    exploration_regret=policy.exploration_regret,
                    exploitation_regret=policy.exploitation_regret,
                    best_arm_change_fraction=changed_best_fraction(env),
                    alarms=len(getattr(policy, 'alarms', []))))
        print(schedule, rho, delta, 'complete', flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} trajectories -> {out}')


if __name__ == '__main__':
    main()
