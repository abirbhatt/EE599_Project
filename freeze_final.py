"""Prepare a content-hash lock after C's LAM port and B's training are complete.

Commit this manifest and all listed sources, then tag that commit. The formal
runner requires an exact Git tag at HEAD and matching hashes.
"""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--training-lock', default='results/final/tuning/locked_baselines_shared.json')
    parser.add_argument('--output', default='results/final/final_lock.json')
    args = parser.parse_args()
    train = json.loads(Path(args.training_lock).read_text(encoding='utf-8'))
    if train['status'] != 'training_only' or train['tuning_seed_range'] != [100, 109]:
        raise ValueError('full ten-seed B training lock is required')
    for path, digest in train['source_sha256'].items():
        if sha(path.replace('\\', '/')) != digest:
            raise ValueError(f'B source changed after training: {path}')
    if train.get('postprocessor_sha256') != sha('reconcile_locality_lock.py'):
        raise ValueError('shared GLR selection postprocessor changed')
    if train.get('training_runs_sha256') != sha('results/final/tuning/runs.csv'):
        raise ValueError('training result table changed after shared selection')
    if train.get('raw_lock_sha256') != sha('results/final/tuning/locked_baselines.json'):
        raise ValueError('raw training lock changed after shared selection')
    plugin = Path('bandits/lam_final.py')
    if not plugin.exists():
        raise FileNotFoundError('C must add bandits/lam_final.py before final lock')
    cfg = json.loads(Path('configs/final_report.json').read_text(encoding='utf-8'))
    sources = [Path(p) for p in [
        'configs/final_report.json', 'configs/final_hypotheses.json',
        'bandits/final_environment.py', 'bandits/final_policies.py',
        'bandits/final_metrics.py', 'bandits/final_stats.py',
        'bandits/lam_final.py', 'bandits/runner.py',
        'run_final_cell.py', 'run_glr_detection_sweep.py',
        'reconcile_locality_lock.py',
        'analyze_final_grid.py',
        'results/final/tuning/runs.csv',
        'results/final/tuning/locked_baselines.json',
        'results/final/tuning/locked_baselines_shared.json']]
    sources.extend(sorted(p for pattern in ('lam*.py', 'exploration*.py')
                          for p in Path('bandits').glob(pattern) if p not in sources))
    sources.extend(sorted(Path('configs').glob('lam*.json')))
    sources = list(dict.fromkeys(sources))
    manifest = dict(status='prepared', required_git_state='tagged_commit_at_HEAD',
        tuning_seed_range=train['tuning_seed_range'],
        evaluation_seed_range=cfg['evaluation_seeds'],
        selections=train['selections'],
        source_sha256={str(p): sha(p) for p in sources})
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'{out}: {len(sources)} source hashes; commit and tag before evaluation')


if __name__ == '__main__':
    main()
