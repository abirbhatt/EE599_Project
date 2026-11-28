"""Independent five-seed pilot checks against exact oracle expectations."""
import csv
import json
from pathlib import Path
import numpy as np
from bandits.final_environment import make_final_environment, changed_best_fraction


def main():
    cfg = json.loads(Path('configs/final_report.json').read_text(encoding='utf-8'))
    path = Path('results/final/pilot_five_seeds.csv')
    with path.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    expected_methods = {'random', 'true_uniform', 'true_gap', 'sw_ucb',
                        'd_ucb', 'glr_global', 'glr_local'}
    expected_cells = {('stationary', 0., .5), ('abrupt', .05, .5),
                      ('abrupt', .25, .5), ('abrupt', 1., .5),
                      ('repeated', .05, .5), ('drift', .05, .5)}
    index = {(r['schedule'], float(r['rho']), float(r['delta']), int(r['seed']), r['method']): r
             for r in rows}
    assert len(index) == len(rows) == len(expected_cells) * 5 * len(expected_methods)
    results = []
    for schedule, rho, delta in sorted(expected_cells):
        random_differences, uniform_differences = [], []
        random_variance, uniform_variance = 0., 0.
        for seed in range(cfg['pilot_seeds'][0], cfg['pilot_seeds'][1] + 1):
            env = make_final_environment(cfg, rho, delta, seed, schedule)
            gaps = env.means.max(axis=1)[:, None] - env.means
            mean_gap = gaps.mean(axis=1)
            second = (gaps ** 2).mean(axis=1)
            expected_random = float(mean_gap.sum())
            expected_uniform = cfg['epsilon'] * expected_random
            random_variance += float(np.sum(second - mean_gap ** 2))
            uniform_variance += float(np.sum(cfg['epsilon'] * second -
                                             cfg['epsilon'] ** 2 * mean_gap ** 2))
            for method in expected_methods:
                row = index[(schedule, rho, delta, seed, method)]
                assert np.isfinite(float(row['regret'])) and float(row['regret']) >= 0
                assert np.isclose(float(row['expected_random_regret']), expected_random)
                assert np.isclose(float(row['expected_uniform_tax']), expected_uniform)
                assert np.isclose(float(row['best_arm_change_fraction']), changed_best_fraction(env))
            random_differences.append(float(index[(schedule, rho, delta, seed, 'random')]['regret']) -
                                      expected_random)
            uniform_differences.append(float(index[(schedule, rho, delta, seed, 'true_uniform')]['regret']) -
                                       expected_uniform)
        random_z = sum(random_differences) / np.sqrt(random_variance)
        uniform_z = sum(uniform_differences) / np.sqrt(uniform_variance)
        if abs(random_z) > 5 or abs(uniform_z) > 5:
            raise AssertionError(f'oracle sanity check failed in {schedule}, rho={rho}: '
                                 f'z_random={random_z}, z_uniform={uniform_z}')
        results.append(dict(schedule=schedule, rho=rho, delta=delta,
                            z_random=float(random_z), z_true_uniform=float(uniform_z)))
    report = dict(status='passed', rows_checked=len(rows), scenarios=len(expected_cells),
                  seeds_per_scenario=5, checks=['complete unique method grid',
                  'finite nonnegative regret', 'independently recomputed exact random expectation',
                  'independently recomputed exact uniform exploration tax',
                  'best-arm change metadata', 'five-sigma Monte Carlo sanity gate'],
                  scenario_z_scores=results)
    out = path.with_name('pilot_verification.json')
    out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
