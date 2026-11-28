"""Aggregate the locked final grid and produce B's main figure and table.

No final results are produced until all 31 x 50 cell/seed files are present.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_final_cell import cells
from bandits.final_stats import paired_bootstrap, paired_signflip_p, holm_adjust


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_interval(values, rng, draws=10000):
    values = np.asarray(values, dtype=float)
    means = values[rng.integers(len(values), size=(draws, len(values)))].mean(axis=1)
    return float(values.mean()), *map(float, np.quantile(means, [.025, .975]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/final_report.json')
    parser.add_argument('--input', default='results/final/evaluation')
    parser.add_argument('--output', default='results/final/analysis')
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    root = Path(args.input)
    expected = [(i, seed) for i in range(len(cells(cfg)))
                for seed in range(cfg['evaluation_seeds'][0], cfg['evaluation_seeds'][1] + 1)]
    missing = [f'cell{i:02d}_seed{seed:04d}.csv' for i, seed in expected
               if not (root / f'cell{i:02d}_seed{seed:04d}.csv').exists()]
    if missing and not args.allow_partial:
        raise RuntimeError(f'incomplete final grid: {len(missing)} missing files; first: {missing[0]}')
    rows = []
    for i, seed in expected:
        path = root / f'cell{i:02d}_seed{seed:04d}.csv'
        if path.exists():
            with path.open(newline='', encoding='utf-8') as f:
                rows.extend(csv.DictReader(f))
    if not rows:
        raise RuntimeError('no results')
    if not args.allow_partial and any(row['provisional'] != 'False' for row in rows):
        raise RuntimeError('provisional results cannot be included in final analysis')
    by_cell = {}
    for row in rows:
        key = (row['schedule'], float(row['rho']), float(row['delta']))
        by_cell.setdefault(key, {}).setdefault(row['method'], {})[int(row['seed'])] = float(row['regret'])
    if not args.allow_partial:
        for key, methods in by_cell.items():
            if 'lam_per_arm' not in methods or 'lam_global' not in methods:
                raise RuntimeError(f'missing required LAM locality comparison in {key}')
            expected_seeds = cfg['evaluation_seeds'][1] - cfg['evaluation_seeds'][0] + 1
            if any(len(seed_map) != expected_seeds for seed_map in methods.values()):
                raise RuntimeError(f'incomplete method/seed grid in {key}')
    for methods in by_cell.values():
        windows = {name: float(np.mean(list(seeds.values()))) for name, seeds in methods.items()
                   if name.startswith('window_')}
        if windows:
            winner = min(windows, key=windows.get)
            methods['oracle_global_hindsight'] = methods[winner]
    rng = np.random.default_rng(20261123)
    summary = []
    for (schedule, rho, delta), methods in sorted(by_cell.items()):
        for name, seed_map in sorted(methods.items()):
            mean, lo, hi = mean_interval(list(seed_map.values()), rng)
            summary.append(dict(schedule=schedule, rho=rho, delta=delta, method=name,
                n_seeds=len(seed_map), mean_regret=mean, ci95_low=lo, ci95_high=hi))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'summary.csv', summary)
    key_cells = [('stationary', 0., .5), ('abrupt', .05, .5), ('abrupt', .25, .5),
                 ('abrupt', 1., .5), ('repeated', .05, .5), ('drift', .05, .5)]
    table = [r for r in summary if (r['schedule'], r['rho'], r['delta']) in key_cells
             and r['method'] in {'random', 'true_uniform', 'true_gap', 'locked_global',
               'oracle_global_hindsight', 'sw_ucb', 'd_ucb', 'glr_global', 'glr_local',
               'lam_per_arm', 'lam_global', 'lam_ucb'}]
    if table:
        write_csv(out / 'table1.csv', table)
    hypotheses = json.loads(Path('configs/final_hypotheses.json').read_text(encoding='utf-8'))
    contrasts = []
    for family, spec in hypotheses.items():
        family_rows = []
        first, second = spec['methods']
        for (schedule, rho, delta), methods in sorted(by_cell.items()):
            if schedule not in spec['schedules'] or rho not in spec['rhos'] or delta not in spec['deltas']:
                continue
            if first not in methods or second not in methods:
                continue
            common = sorted(set(methods[first]) & set(methods[second]))
            if len(common) < 2:
                continue
            differences = [methods[first][seed] - methods[second][seed] for seed in common]
            mean, low, high = paired_bootstrap(differences, rng)
            p = paired_signflip_p(differences, rng)
            family_rows.append(dict(family=family, schedule=schedule, rho=rho, delta=delta,
                first=first, second=second, n_seeds=len(common), mean_first_minus_second=mean,
                ci95_low=low, ci95_high=high, p_randomization=p))
        if family_rows:
            adjusted = holm_adjust([r['p_randomization'] for r in family_rows])
            for row, p in zip(family_rows, adjusted):
                row['p_holm'] = float(p)
            contrasts.extend(family_rows)
    if contrasts:
        write_csv(out / 'paired_hypotheses.csv', contrasts)
    colors = dict(locked_global='#1f77b4', sw_ucb='#ff7f0e', d_ucb='#2ca02c',
                  glr_global='#9467bd', glr_local='#8c564b',
                  lam_per_arm='#d62728', lam_global='#17becf')
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, schedule in zip(axes, cfg['schedules']):
        for method, color in colors.items():
            data = sorted((r for r in summary if r['schedule'] == schedule
                           and r['delta'] == .5 and r['method'] == method),
                          key=lambda r: r['rho'])
            if data:
                x = np.array([r['rho'] for r in data])
                y = np.array([r['mean_regret'] for r in data])
                ax.plot(x, y, marker='o', label=method, color=color)
                ax.fill_between(x, [r['ci95_low'] for r in data],
                                [r['ci95_high'] for r in data], alpha=.14, color=color)
        ax.set_title(schedule.title())
        ax.set_xlabel('Fraction of changing arms (rho)')
        ax.grid(alpha=.25)
    axes[0].set_ylabel('Dynamic pseudo-regret')
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, .83])
    fig.savefig(out / 'figure3_regret_vs_sparsity.png', dpi=180)
    fig.savefig(out / 'figure3_regret_vs_sparsity.pdf')
    plt.close(fig)
    print(f'{len(summary)} summary rows; {len(missing)} missing cell/seed files')


if __name__ == '__main__':
    main()
