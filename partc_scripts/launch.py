"""Priority-ordered, resumable launcher (2 workers)."""
import subprocess, sys
from multiprocessing import Pool
from pathlib import Path
REPO = Path(str(Path(__file__).resolve().parent.parent)); EV = REPO / 'results/final/evaluation'
LS = REPO / 'results/final/lam_detection'; GS = REPO / 'results/final/detection_sweep'
PRIORITY = [0, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19]
REST = [c for c in range(31) if c not in PRIORITY]
ABRUPT = [1, 3, 5, 7, 9]

def jobs():
    def block(cellset, seeds, traces, sweeps):
        for s in seeds:
            for c in cellset:
                yield ('main', c, s, traces)
                if sweeps and c != 0:
                    yield ('lam', c, s, False)
                if sweeps and c in ABRUPT:
                    yield ('glr', c, s, False)
    yield from block(PRIORITY, range(10), True, True)
    yield from block(REST, range(10), False, False)
    yield from block(PRIORITY, range(10, 50), False, False)
    yield from block(REST, range(10, 50), False, False)

def done(job):
    kind, c, s, _ = job
    stem = f'cell{c:02d}_seed{s:04d}'
    if kind == 'main': return (EV / f'{stem}.csv').exists()
    if kind == 'lam': return (LS / f'{stem}_summary.csv').exists()
    return any(GS.glob(f'*{c:02d}*seed{s:04d}*')) or any(GS.glob(f'*cell{c}_*seed{s}*'))

def run(job):
    kind, c, s, traces = job
    if done(job): return
    if kind == 'main':
        cmd = ['python', 'run_final_cell.py', '--cell-index', str(c), '--seed', str(s), '--output', str(EV)] + (['--save-traces'] if traces else [])
    elif kind == 'lam':
        cmd = ['python', str(REPO / 'partc_scripts/lam_alarm_sweep.py'), str(c), str(s), str(LS)]
    else:
        cmd = ['python', 'run_glr_detection_sweep.py', '--cell-index', str(c), '--seed', str(s), '--output', str(GS)]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if r.returncode: print('FAIL', job, r.stderr[-300:], flush=True)

if __name__ == '__main__':
    js = list(jobs()); print(len(js), 'jobs', flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as p:
        for i, _ in enumerate(p.imap(run, js), 1):
            if i % 25 == 0: print(i, flush=True)
    print('ALL DONE', flush=True)
