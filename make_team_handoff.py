"""Create a compact, self-contained archive for the LAM integration handoff."""
import csv
from io import StringIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).parent
TARGET = ROOT / 'deliverables' / 'EE599_Team_Integration_Handoff.zip'
PATHS = [
    'README.md', 'CLAUDE.md', 'requirements.txt',
    'EE599 Final Report Plan Selective Forgetting.pdf', 'run_experiments.py',
    'make_team_handoff.py',
    'bandits/__init__.py', 'bandits/environment.py', 'bandits/estimators.py',
    'bandits/runner.py', 'bandits/metrics.py', 'bandits/sensitivity.py',
    'bandits/confirmation.py', 'configs/frozen.json', 'configs/sensitivity.json',
    'configs/confirmation.json', 'docs/TEAM_LAM_HANDOFF.md', 'docs/PROTOCOL.md',
    'docs/HANDOFF.md', 'tests/test_core.py', 'tests/test_sensitivity.py',
    'tests/test_confirmation.py',
]
OPTIONAL = ['bandits/final_environment.py', 'bandits/final_policies.py',
            'bandits/final_metrics.py', 'configs/final_report.json',
            'bandits/final_stats.py', 'configs/final_hypotheses.json',
            'run_final_pilot.py', 'tune_final_baselines.py', 'tests/test_final.py',
            'docs/FINAL_PROTOCOL.md', 'docs/FINAL_INTEGRATION_STATUS.md',
            'run_final_cell.py', 'run_final_local.py',
            'freeze_final.py', 'reconcile_locality_lock.py',
            'analyze_final_grid.py', 'verify_final_pilot.py',
            'verify_final_tuning.py',
            'analyze_final_pilot.py',
            'run_glr_detection_sweep.py',
            'scripts/final_array.sbatch',
            'results/final/pilot_five_seeds.csv',
            'results/final/pilot_verification.json',
            'results/final/pilot_summary.csv',
            'results/final/PILOT_ANALYSIS.md',
            'results/final/tuning/locked_baselines.json',
            'results/final/tuning/locked_baselines_shared.json',
            'results/final/tuning/runs.csv',
            'results/final/tuning/verification.json']

def main():
    TARGET.parent.mkdir(exist_ok=True)
    with ZipFile(TARGET, 'w', ZIP_DEFLATED) as archive:
        archive.write(ROOT / 'deliverables/MESSAGE_TO_TEAMMATE.txt', 'MESSAGE_TO_TEAMMATE.txt')
        archive.write(ROOT / 'docs/TEAM_LAM_HANDOFF.md', 'START_HERE.md')
        for name in PATHS + OPTIONAL:
            path = ROOT / name
            if path.exists():
                archive.write(path, name)
        source = ROOT / 'results/full/runs.csv'
        with source.open(newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))[:15]
        sample = StringIO()
        writer = csv.DictWriter(sample, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        archive.writestr('sample_runs.csv', sample.getvalue())
        summary = ROOT / 'results/full/summary.csv'
        if summary.exists():
            archive.write(summary, 'results/full/summary.csv')
    print(f'{TARGET} ({TARGET.stat().st_size / 1024:.1f} KiB)')

if __name__ == '__main__':
    main()
