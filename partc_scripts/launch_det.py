"""Detection sweeps (LAM thresholds + GLR) for seeds 10-49. Resumable.
Usage: .venv/bin/python partc_scripts/launch_det.py [workers]"""
import os, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent
LS = REPO / 'results/final/lam_detection'; GS = REPO / 'results/final/detection_sweep'
LAM_CELLS = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]; GLR_CELLS = [1, 3, 5, 7, 9]
def done(j):
    k, c, s = j
    if k == 'lam': return (LS / f'cell{c:02d}_seed{s:04d}_summary.csv').exists()
    return any(GS.glob(f'*{c:02d}*seed{s:04d}*')) or any(GS.glob(f'*cell{c}_*seed{s}*'))
def run(j):
    k, c, s = j
    if done(j): return j, None
    cmd = ([sys.executable, str(REPO / 'partc_scripts/lam_alarm_sweep.py'), str(c), str(s), str(LS)] if k == 'lam'
           else [sys.executable, 'run_glr_detection_sweep.py', '--cell-index', str(c), '--seed', str(s), '--output', str(GS)])
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    return j, (r.stderr[-300:] if r.returncode else None)
if __name__ == '__main__':
    os.environ.setdefault('NUMBA_NUM_THREADS', '1')
    js = [('lam', c, s) for s in range(50) for c in LAM_CELLS] + [('glr', c, s) for s in range(50) for c in GLR_CELLS]
    todo = [j for j in js if not done(j)]
    w = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) - 1)
    print(len(todo), 'detection jobs on', w, 'workers', flush=True); t0 = time.time()
    with Pool(w) as p:
        for i, (j, err) in enumerate(p.imap_unordered(run, todo), 1):
            if err: print('FAIL', j, err, flush=True)
            if i % 20 == 0 or i == len(todo):
                el = time.time() - t0; print(f'{i}/{len(todo)}  elapsed {el/60:.1f} min  ETA {el/i*(len(todo)-i)/60:.1f} min', flush=True)
    out = Path.home() / 'Downloads/EE599_detection_50seed.zip'
    subprocess.run(['zip', '-qr', str(out), 'results/final/lam_detection', 'results/final/detection_sweep'], cwd=REPO)
    print('ALL DONE. Packed:', out)
