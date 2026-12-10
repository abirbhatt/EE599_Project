"""Per-seed relative gains (mean of (a-b)/a) with bootstrap CI and sign-flip p, Holm per family."""
import csv, glob, json, sys, numpy as np
from collections import defaultdict
sys.path.insert(0, '.')
import run_final_cell as R
cells = R.cells(json.load(open('configs/final_report.json')))
reg = defaultdict(dict)
for f in glob.glob('results/final/evaluation/cell*_seed*.csv'):
    import re
    if not re.search(r'cell\d\d_seed\d{4}\.csv$', f): continue
    c = int(f.split('cell')[1][:2]); s = int(f.split('seed')[1][:4])
    for r in csv.DictReader(open(f)): reg[(c, r['method'])][s] = float(r['regret'])
rng = np.random.default_rng(599)
def stat(c, a, b, rel=True):
    S = sorted(set(reg[(c, a)]) & set(reg[(c, b)]))
    A = np.array([reg[(c, a)][s] for s in S]); B = np.array([reg[(c, b)][s] for s in S])
    d = (A - B) / A if rel else A - B
    bs = rng.choice(d, (10000, len(d))).mean(1)
    flips = rng.choice([-1, 1], (10000, len(d))) * d
    p = (np.sum(np.abs(flips.mean(1)) >= abs(d.mean())) + 1) / 10001
    return d.mean(), *np.percentile(bs, [2.5, 97.5]), p, len(d)
def holm(ps):
    o = np.argsort(ps); m = len(ps); out = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, min(1, (m - i) * ps[j])); out[j] = run
    return out
fams = {'locality_lam': ('lam_global', 'lam_per_arm'), 'locality_glr': ('glr_global', 'glr_local'),
        'gap_vs_uniform': ('lam_per_arm_uniform', 'lam_per_arm'), 'lam_vs_control': ('global_gap', 'lam_per_arm'),
        'lam_vs_dUCB': ('d_ucb', 'lam_per_arm'), 'lam_vs_swUCB': ('sw_ucb', 'lam_per_arm'),
        'lam_vs_lockedglobal': ('locked_global', 'lam_per_arm')}
rows = []
for fam, (a, b) in fams.items():
    rs = [(ci, *stat(ci, a, b)) for ci in range(31)]
    ph = holm(np.array([r[4] for r in rs]))
    for r, h in zip(rs, ph):
        s, rho, dl = cells[r[0]]
        rows.append(dict(family=fam, a=a, b=b, schedule=s, rho=rho, delta=dl, gain_pct=round(100*r[1], 2),
                         lo=round(100*r[2], 2), hi=round(100*r[3], 2), p=round(r[4], 5), p_holm31=round(h, 5), n=r[5]))
w = csv.DictWriter(open('results/final/partC/gains_all_cells.csv', 'w', newline=''), fieldnames=rows[0].keys())
w.writeheader(); w.writerows(rows)
for fam in fams:
    print('==', fam, '(positive = %s better)' % fams[fam][1])
    for r in rows:
        if r['family'] == fam:
            sig = '*' if r['p_holm31'] < .05 else ' '
            print(f"  {r['schedule'][:4]} {r['rho']:<4} {r['delta']}  {r['gain_pct']:+6.1f}% [{r['lo']:+6.1f},{r['hi']:+6.1f}] pH={r['p_holm31']:.3f}{sig}")
