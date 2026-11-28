"""Summarize the deliberately provisional five-seed final-harness pilot."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np


def main():
    source = Path('results/final/pilot_five_seeds.csv')
    with source.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['schedule'], float(row['rho']), float(row['delta']), row['method'])].append(row)
    summary = []
    for (schedule, rho, delta, method), records in sorted(grouped.items()):
        summary.append(dict(schedule=schedule, rho=rho, delta=delta, method=method,
            n_seeds=len(records), mean_regret=float(np.mean([float(r['regret']) for r in records])),
            exact_mean_random_expectation=float(np.mean([
                float(r['expected_random_regret']) for r in records])),
            exact_mean_uniform_tax=float(np.mean([
                float(r['expected_uniform_tax']) for r in records]))))
    path = source.with_name('pilot_summary.csv')
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    selected = {'random', 'true_uniform', 'true_gap', 'sw_ucb', 'd_ucb',
                'glr_global', 'glr_local'}
    lines = ['# Five-seed integration pilot', '',
             'All policies ran for 50,000 rounds on seeds 3000–3004. This is a correctness and '
             'runtime gate, not the locked final evaluation. Windows, discount factors, and GLR '
             'settings here are provisional; no LAM policy was included.', '',
             '| Schedule | rho | Method | Mean dynamic regret |',
             '|---|---:|---|---:|']
    for row in summary:
        if row['method'] in selected:
            lines.append(f"| {row['schedule']} | {row['rho']:.2f} | {row['method']} | "
                         f"{row['mean_regret']:.1f} |")
    lines += ['', 'The exact random-policy and uniform-epsilon oracle expectations are in '
              '`pilot_summary.csv`; the independent verification is in `pilot_verification.json`. '
              'The true-gap reference uses staleness/(true gap+c), so its tax is conditional '
              'on that precise rule. The final LAM port must match this convention or replace '
              'the reference before cross-policy interpretation. All final claims require '
              'separate tuning, locking, and the 50-seed integrated grid.', '']
    source.with_name('PILOT_ANALYSIS.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'{len(summary)} summary rows -> {path}')


if __name__ == '__main__':
    main()
