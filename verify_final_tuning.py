"""Audit the complete training-only grid and shared GLR lock."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def main():
    root = Path('results/final/tuning')
    cfg = json.loads(Path('configs/final_report.json').read_text(encoding='utf-8'))
    lock = json.loads((root / 'locked_baselines_shared.json').read_text(encoding='utf-8'))
    with (root / 'runs.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    expected_cells = {(c['schedule'], float(c['rho']), float(c['delta']))
                      for c in cfg['tuning_cells']}
    expected_seeds = set(range(cfg['tuning_seeds'][0], cfg['tuning_seeds'][1] + 1))
    evaluation_seeds = set(range(cfg['evaluation_seeds'][0], cfg['evaluation_seeds'][1] + 1))
    assert expected_seeds.isdisjoint(evaluation_seeds)
    methods = {'locked_global', 'sw_ucb', 'd_ucb', 'glr_global', 'glr_local'}
    index = {(r['schedule'], float(r['rho']), float(r['delta']), int(r['seed']),
              r['method'], r['parameters']): r for r in rows}
    assert len(index) == len(rows) == len(expected_cells) * len(expected_seeds) * len(methods) * 4
    grouped = defaultdict(list)
    for row in rows:
        assert (row['schedule'], float(row['rho']), float(row['delta'])) in expected_cells
        assert int(row['seed']) in expected_seeds
        assert row['method'] in methods
        assert np.isfinite(float(row['regret'])) and float(row['regret']) >= 0
        grouped[(row['method'], row['parameters'])].append(float(row['regret']))
    for method in methods:
        options = [(params, values) for (name, params), values in grouped.items() if name == method]
        assert len(options) == 4
        assert all(len(values) == len(expected_cells) * len(expected_seeds) for _, values in options)
    for method in methods - {'glr_global', 'glr_local'}:
        expected = min((float(np.mean(values)), params)
                       for (name, params), values in grouped.items() if name == method)[1]
        assert lock['selections'][method]['parameters'] == json.loads(expected)
    glr_candidates = sorted(params for method, params in grouped if method == 'glr_local')
    shared = min(glr_candidates, key=lambda params: (
        np.mean(grouped[('glr_local', params)]) +
        np.mean(grouped[('glr_global', params)]), params))
    for method in ('glr_local', 'glr_global'):
        assert lock['selections'][method]['parameters'] == json.loads(shared)
    assert lock['tuning_seed_range'] == cfg['tuning_seeds']
    assert lock['training_runs_sha256'] == hashlib.sha256((root / 'runs.csv').read_bytes()).hexdigest()
    assert lock['raw_lock_sha256'] == hashlib.sha256((root / 'locked_baselines.json').read_bytes()).hexdigest()
    for source, digest in lock['source_sha256'].items():
        assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == digest, source
    report = dict(status='passed', training_rows=len(rows), methods=sorted(methods),
        candidates_per_method=4, seed_range=cfg['tuning_seeds'],
        shared_glr=lock['selections']['glr_local']['parameters'],
        checks=['complete unique training grid', 'no evaluation seeds',
                'finite nonnegative regret', 'all candidate means and selections',
                'matched GLR settings', 'source and raw data hashes'])
    (root / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
