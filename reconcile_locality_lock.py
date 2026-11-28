"""Select one shared GLR setting from the complete B training grid.

The raw tuning runner evaluates every candidate in both restart variants. This
postprocessor locks the pair using their average regret, preserving identical
alpha and detector boundary for the H3 locality comparison.
"""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def main():
    root = Path('results/final/tuning')
    preliminary = json.loads((root / 'locked_baselines.json').read_text(encoding='utf-8'))
    if preliminary['status'] != 'training_only' or preliminary['tuning_seed_range'] != [100, 109]:
        raise ValueError('complete ten-seed tuning results are required')
    with (root / 'runs.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    scores = defaultdict(list)
    for row in rows:
        if row['method'] in ('glr_local', 'glr_global'):
            scores[(row['method'], row['parameters'])].append(float(row['regret']))
    pairs = sorted(set(params for _, params in scores))
    if len(pairs) != 4:
        raise ValueError('expected four shared GLR candidates')
    expected_scores = 2 * 10
    if any(len(scores[(method, params)]) != expected_scores
           for method in ('glr_local', 'glr_global') for params in pairs):
        raise ValueError('incomplete GLR candidate/seed grid')
    selected = min(pairs, key=lambda params: (
        np.mean(scores[('glr_local', params)]) +
        np.mean(scores[('glr_global', params)]), params))
    for method in ('glr_local', 'glr_global'):
        preliminary['selections'][method] = dict(parameters=json.loads(selected),
            mean_regret=float(np.mean(scores[(method, selected)])),
            n_scores=expected_scores)
    preliminary['selection_rule'] = ('GLR local/global share one alpha/threshold pair; '
        'candidate minimizes the mean of their two training mean regrets')
    preliminary['postprocessor_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    preliminary['training_runs_sha256'] = hashlib.sha256((root / 'runs.csv').read_bytes()).hexdigest()
    preliminary['raw_lock_sha256'] = hashlib.sha256((root / 'locked_baselines.json').read_bytes()).hexdigest()
    out = root / 'locked_baselines_shared.json'
    out.write_text(json.dumps(preliminary, indent=2), encoding='utf-8')
    print(f'{out}: shared GLR settings {selected}')


if __name__ == '__main__':
    main()
