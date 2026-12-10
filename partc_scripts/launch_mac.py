"""Resumable 50-seed launcher for the Mac (Dec 9 run).

Order (so a cutoff still leaves the report's core results complete):
  tier 1: stationary + abrupt + repeated at Delta=0.5   (cells 0,1,3,...,19)
  tier 2: drift at Delta=0.5                             (cells 21,23,25,27,29)
  tier 3: everything at Delta=1.0                        (even cells 2..30)
Within a tier, seeds go 0..49 so every cell gains seeds evenly.

Usage:  python partc_scripts/launch_mac.py [workers]      # run / resume
        python partc_scripts/launch_mac.py status         # progress only
"""
import os, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EV = REPO / 'results/final/evaluation'
TIERS = [
    ('tier1 core (D=0.5 stationary/abrupt/repeated)', [0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19]),
    ('tier2 drift D=0.5', [21, 23, 25, 27, 29]),
    ('tier3 D=1.0 (all schedules)', list(range(2, 31, 2))),
]
SEEDS = range(50)


def stem(c, s):
    return f'cell{c:02d}_seed{s:04d}'


def done(c, s):
    return (EV / f'{stem(c, s)}.csv').exists()


def jobs():
    for _, cells in TIERS:
        for s in SEEDS:
            for c in cells:
                yield (c, s)


def status():
    for name, cells in TIERS:
        n = sum(done(c, s) for c in cells for s in SEEDS)
        print(f'  {name:48s} {n:5d} / {len(cells) * 50}')


def run(job):
    c, s = job
    if done(c, s):
        return job, 0.0, None
    t0 = time.time()
    cmd = [sys.executable, 'run_final_cell.py', '--cell-index', str(c),
           '--seed', str(s), '--output', str(EV)]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    return job, time.time() - t0, (r.stderr[-400:] if r.returncode else None)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'status':
        status(); sys.exit()
    os.environ.setdefault('NUMBA_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 1)
    todo = [j for j in jobs() if not done(*j)]
    print(f'{len(todo)} jobs to run on {workers} workers', flush=True); status()
    if not todo:
        print('ALL DONE'); sys.exit()
    t0, n, fails = time.time(), 0, 0
    with Pool(workers) as p:
        for (c, s), dt, err in p.imap(run, todo):
            n += 1
            if err:
                fails += 1
                print(f'FAIL cell{c:02d} seed{s}: {err}', flush=True)
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                eta = el / n * (len(todo) - n)
                print(f'{n}/{len(todo)}  elapsed {el/60:5.1f} min  '
                      f'ETA {eta/60:5.1f} min  (last job {dt:.0f}s)', flush=True)
    status()
    print('ALL DONE' if not fails else f'DONE with {fails} failures (rerun to retry)')
