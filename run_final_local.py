"""Resumable local multiprocessing fallback for the locked final grid."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
from run_final_cell import cells


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/final_report.json')
    parser.add_argument('--output', default='results/final/evaluation')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--cell-start', type=int, default=0)
    parser.add_argument('--cell-stop', type=int, default=31)
    parser.add_argument('--save-traces', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    if args.cell_stop > len(cells(cfg)) or args.cell_start < 0 or args.cell_start >= args.cell_stop:
        raise ValueError('invalid cell range')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for cell_index in range(args.cell_start, args.cell_stop):
        for seed in range(cfg['evaluation_seeds'][0], cfg['evaluation_seeds'][1] + 1):
            stem = f'cell{cell_index:02d}_seed{seed:04d}'
            if (out / f'{stem}.csv').exists():
                continue
            jobs.append((cell_index, seed))

    def run(job):
        cell_index, seed = job
        command = [sys.executable, 'run_final_cell.py', '--config', args.config,
                   '--output', args.output, '--cell-index', str(cell_index),
                   '--seed', str(seed)]
        if args.save_traces:
            command.append('--save-traces')
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f'{job}: {result.stderr}')
        return result.stdout.strip()

    print(f'{len(jobs)} remaining jobs', flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run, job) for job in jobs]):
            print(future.result(), flush=True)


if __name__ == '__main__':
    main()
