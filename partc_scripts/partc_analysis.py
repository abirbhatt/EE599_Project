"""Part C analysis: decomposition, locality gain, detection trade-off, w_eff traces.

Reads whatever evaluation output exists (resumable grid), so it can run on partial data.
Usage: python -I partc_analysis.py [max_seed_exclusive]
"""
import csv, glob, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bandits.final_stats import paired_bootstrap, paired_signflip_p, holm_adjust
from bandits.final_environment import make_final_environment

REPO = Path(str(Path(__file__).resolve().parent.parent)); RES = REPO / 'results/final'
OUT = REPO / 'results/final/partC'; OUT.mkdir(parents=True, exist_ok=True)
MAXSEED = int(sys.argv[1]) if len(sys.argv) > 1 else 50
CFG = json.loads((REPO / 'configs/final_report.json').read_text())
RNG = np.random.default_rng(599)

# Fixed method -> color mapping (categorical slots in fixed order), used in every figure.
COL = dict(lam_per_arm='#257de0', lam_global='#f47230', global_gap='#00b894',
           glr_local='#ee7fac', glr_global='#008a17', lam_per_arm_uniform='#257de0',
           locked_global='#8a8a8a', d_ucb='#f2a600', sw_ucb='#b0b0b0', lam_ucb='#257de0')
LABEL = dict(lam_per_arm='Per-arm LAM + gap', lam_global='Global LAM + gap',
             global_gap='Fixed window (W=32) + gap', lam_per_arm_uniform='Per-arm LAM + uniform ε',
             lam_global_uniform='Global LAM + uniform ε', locked_global='Fixed window (W=32) + uniform ε',
             true_uniform='True means + uniform ε', true_gap_lam='True means + gap rule',
             glr_local='GLR-UCB, local restart', glr_global='GLR-UCB, global restart',
             sw_ucb='SW-UCB', d_ucb='D-UCB', lam_ucb='LAM-UCB (per-arm)', lam_ucb_global='LAM-UCB (global)',
             random='Random')
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#888', 'axes.labelcolor': '#333', 'xtick.color': '#555',
                     'ytick.color': '#555', 'axes.titlesize': 12, 'axes.titleweight': 'bold',
                     'legend.frameon': False, 'figure.dpi': 150})


def load_main():
    rows = []
    for f in sorted(glob.glob(str(RES / 'evaluation/cell*_seed*.csv'))):
        if f.endswith(('_alarms.csv', '_events.csv')):
            continue
        for r in csv.DictReader(open(f)):
            if int(r['seed']) < MAXSEED:
                rows.append(r)
    data = defaultdict(dict)  # (schedule, rho, delta) -> method -> {seed: row}
    for r in rows:
        data[(r['schedule'], float(r['rho']), float(r['delta']))].setdefault(r['method'], {})[int(r['seed'])] = r
    return data


def vals(cell, method, key='regret'):
    d = DATA.get(cell, {}).get(method, {})
    return {s: float(r[key]) for s, r in d.items() if r[key] not in ('', 'nan')}


def paired(cell, a, b, rel=False):
    """mean of (a - b) [or (a-b)/a] over common seeds, with 95% CI and sign-flip p."""
    va, vb = vals(cell, a), vals(cell, b)
    seeds = sorted(set(va) & set(vb))
    if len(seeds) < 2:
        return None
    d = np.array([(va[s] - vb[s]) / (va[s] if rel else 1.) for s in seeds])
    m, lo, hi = paired_bootstrap(d, RNG, draws=5000)
    return dict(mean=m, lo=lo, hi=hi, p=paired_signflip_p(d, RNG, draws=5000), n=len(seeds))


DATA = load_main()
NSEEDS = {c: len(DATA[c].get('lam_per_arm', {})) for c in DATA}
STAT = ('stationary', 0.0, 0.5)


def cell(schedule, rho, delta=.5):
    return STAT if schedule == 'stationary' else (schedule, rho, delta)


# ------------------------------------------------------------- summary table
TABLE_METHODS = ['random', 'true_uniform', 'true_gap_lam', 'locked_global', 'global_gap',
                 'lam_per_arm_uniform', 'lam_global_uniform', 'lam_per_arm', 'lam_global',
                 'sw_ucb', 'd_ucb', 'glr_global', 'glr_local', 'lam_ucb', 'lam_ucb_global']
with open(OUT / 'table_regret.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['schedule', 'rho', 'delta', 'method', 'n_seeds', 'mean_regret', 'ci_lo', 'ci_hi',
                'mean_exploration_regret', 'mean_exploitation_regret'])
    for c in sorted(DATA):
        for m in TABLE_METHODS:
            v = vals(c, m)
            if len(v) < 2:
                continue
            arr = np.array(list(v.values()))
            boot = arr[RNG.integers(len(arr), size=(5000, len(arr)))].mean(1)
            ex = vals(c, m, 'exploration_regret'); ep = vals(c, m, 'exploitation_regret')
            w.writerow([*c, m, len(arr), round(arr.mean(), 1), round(np.quantile(boot, .025), 1),
                        round(np.quantile(boot, .975), 1),
                        round(np.mean(list(ex.values())), 1) if ex else '',
                        round(np.mean(list(ep.values())), 1) if ep else ''])

# ------------------------------------------------------------- contrasts (H1, H2, H3)
contrasts = []
def add(family, c, a, b, what):
    r = paired(c, a, b)
    if r:
        contrasts.append(dict(family=family, schedule=c[0], rho=c[1], delta=c[2], a=a, b=b,
                              contrast=what, **r))

FULL = max(NSEEDS.values())
for c in sorted(DATA):
    if c[2] != .5 or NSEEDS.get(c, 0) < FULL:  # Holm families only over complete cells
        continue
    add('H2_lam_locality', c, 'lam_global', 'lam_per_arm', 'global minus per-arm (positive = per-arm better)')
    add('H3_glr_locality', c, 'glr_global', 'glr_local', 'global minus local (positive = local better)')
    add('H1_exploration', c, 'lam_per_arm_uniform', 'lam_per_arm', 'uniform minus gap, per-arm LAM')
    add('H1_tax', c, 'true_uniform', 'true_gap_lam', 'oracle tax: uniform minus gap rule')
    add('memory_vs_control', c, 'global_gap', 'lam_per_arm', 'fixed window+gap minus per-arm LAM+gap')
    add('memory_vs_control', c, 'global_gap', 'lam_global', 'fixed window+gap minus global LAM+gap')
    add('H4_ucb', c, 'd_ucb', 'lam_ucb', 'D-UCB minus LAM-UCB')
for fam in {x['family'] for x in contrasts}:
    group = [x for x in contrasts if x['family'] == fam]
    for x, p in zip(group, holm_adjust([x['p'] for x in group])):
        x['p_holm'] = float(p)
with open(OUT / 'contrasts.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(contrasts[0])); w.writeheader(); w.writerows(contrasts)

# ------------------------------------------------------------- Fig: decomposition
def fig_decomposition():
    cells_ = [(STAT, 'Stationary (ρ = 0)'), (('abrupt', .05, .5), 'Abrupt, ρ = 0.05'),
              (('repeated', .05, .5), 'Repeated, ρ = 0.05')]
    methods = [('locked_global', 'true_uniform'), ('lam_per_arm_uniform', 'true_uniform'),
               ('global_gap', 'true_gap_lam'), ('lam_global', 'true_gap_lam'), ('lam_per_arm', 'true_gap_lam')]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharex=True)
    for ax, (c, title) in zip(axes, cells_):
        y = np.arange(len(methods))[::-1]
        for yi, (m, ref) in zip(y, methods):
            tot, tax = vals(c, m), vals(c, ref)
            seeds = sorted(set(tot) & set(tax))
            if not seeds:
                continue
            t_mean = np.mean([tax[s] for s in seeds]); e_mean = np.mean([tot[s] - tax[s] for s in seeds])
            ax.barh(yi, t_mean, color='#c9c9c9', height=.62, edgecolor='white', linewidth=2)
            ax.barh(yi, e_mean, left=t_mean, color=COL.get(m, '#257de0'), height=.62, edgecolor='white', linewidth=2)
            ax.text(t_mean + e_mean + 60, yi, f'{t_mean + e_mean:,.0f}', va='center', fontsize=9.5, color='#333')
        ax.set_yticks(y)
        ax.set_yticklabels([LABEL[m] for m, _ in methods] if ax is axes[0] else [])
        ax.set_title(f'{title}  (n = {NSEEDS.get(c, 0)})', loc='left')
        ax.set_xlabel('Dynamic regret')
        ax.grid(axis='x', color='#eee'); ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    fig.legend([Patch(color='#c9c9c9'), Patch(color='#888')],
               ['Exploration tax (true-means oracle, same exploration rule)', 'Estimation regret (total − tax), method color'],
               loc='lower center', ncol=2, bbox_to_anchor=(.55, -.02))
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.savefig(OUT / 'fig2_decomposition.png', bbox_inches='tight'); plt.close(fig)


# ------------------------------------------------------------- Fig: locality gain vs rho
def fig_locality():
    rhos = [0.0] + CFG['rhos']
    specs = (('fig4_locality_gain_lam.png', 'lam_global', 'lam_per_arm', COL['lam_per_arm'],
              'Per-arm vs global LAM (same exploration and hyperparameters)'),
             ('fig4b_locality_gain_glr.png', 'glr_global', 'glr_local', COL['glr_local'],
              'GLR-UCB: local vs global restart (shared alpha, threshold)'))
    for fname, a, b, col, sup in specs:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
        for ax, sched in zip(axes, ('abrupt', 'repeated')):
            xs, ms, los, his = [], [], [], []
            for rho in rhos:
                r = paired(cell('stationary' if rho == 0 else sched, rho), a, b, rel=True)
                if r:
                    xs.append(rho); ms.append(100 * r['mean']); los.append(100 * r['lo']); his.append(100 * r['hi'])
            if xs:
                ms = np.array(ms)
                ax.errorbar(np.log10(np.maximum(xs, .02)), ms, yerr=[ms - los, np.array(his) - ms], color=col,
                            marker='o', ms=7, lw=2, capsize=3, mec='white', mew=1.5)
            ax.axhline(0, color='#888', lw=1)
            ax.set_xticks(np.log10([.02, .05, .1, .25, .5, 1]))
            ax.set_xticklabels(['0\n(stationary)', '0.05', '0.1', '0.25', '0.5', '1'])
            ax.set_xlabel('ρ (fraction of arms that change)')
            ax.set_title(f'{sched.capitalize()} change, Δ = 0.5  (n = {NSEEDS.get((sched, .05, .5), 0)})', loc='left')
            ax.grid(axis='y', color='#eee'); ax.set_axisbelow(True)
        axes[0].set_ylabel('Locality gain (% of global regret)\npositive = local wins; 95% CI')
        fig.suptitle(sup, x=.01, ha='left', fontsize=12, color='#333')
        fig.tight_layout(); fig.savefig(OUT / fname, bbox_inches='tight'); plt.close(fig)


# ------------------------------------------------------------- detection
def load_detection():
    lam_sum = [r for f in glob.glob(str(RES / 'lam_detection/*_summary.csv')) for r in csv.DictReader(open(f))
               if int(r['seed']) < MAXSEED]
    lam_ev = [r for f in glob.glob(str(RES / 'lam_detection/*_events.csv')) for r in csv.DictReader(open(f))
              if int(r['seed']) < MAXSEED]
    glr_sum = [r for f in glob.glob(str(RES / 'detection_sweep/*_summary.csv')) for r in csv.DictReader(open(f))]
    glr_ev = [r for f in glob.glob(str(RES / 'detection_sweep/*_events.csv')) for r in csv.DictReader(open(f))]
    return lam_sum, lam_ev, glr_sum, glr_ev


def fig_detection():
    lam_sum, lam_ev, glr_sum, glr_ev = load_detection()
    if not lam_ev:
        return None
    rows = []
    def summarize(method, thr, sums, evs, label):
        sums = [r for r in sums if r['schedule'] == 'abrupt']
        evs = [r for r in evs if r['schedule'] == 'abrupt']
        if not evs:
            return
        fa = np.mean([float(r['stable_false_per_1000'] if 'stable_false_per_1000' in r else r['stable_fa'])
                      for r in sums if (r.get('stable_false_per_1000') or r.get('stable_fa')) not in ('', None)])
        missed = np.array([r['missed'] == 'True' for r in evs])
        delays = np.array([float(r['delay']) for r in evs if r['missed'] != 'True'])
        rows.append(dict(detector=label, method=method, threshold=thr, events=len(evs),
                         miss_rate=missed.mean(), median_delay=np.median(delays) if len(delays) else np.nan,
                         p75_delay=np.quantile(delays, .75) if len(delays) else np.nan, stable_fa_per_1000=fa))
    for m in ('lam_per_arm', 'lam_global', 'lam_per_arm_uniform'):
        for h in ('0.3', '0.5', '0.7'):
            summarize(m, float(h), [r for r in lam_sum if r['method'] == m and r['threshold'] == h],
                      [r for r in lam_ev if r['method'] == m and r['threshold'] == h], LABEL[m])
    tkey = next((k for k in (glr_ev[0].keys() if glr_ev else []) if 'threshold' in k and k != 'threshold'), 'threshold')
    for m in sorted({r['method'] for r in glr_ev}):
        for h in sorted({r.get('base_threshold', r.get(tkey)) for r in glr_ev if r['method'] == m}, key=float):
            pick = lambda r: r['method'] == m and r.get('base_threshold', r.get(tkey)) == h
            summarize(m, float(h), [r for r in glr_sum if pick(r)], [r for r in glr_ev if pick(r)], LABEL.get(m, m))
    with open(OUT / 'detection_tradeoff.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for det in dict.fromkeys(r['method'] for r in rows):
        rr = sorted([r for r in rows if r['method'] == det], key=lambda r: r['threshold'])
        col = COL.get(det, '#888'); ls = '--' if 'uniform' in det else '-'
        x = [r['stable_fa_per_1000'] for r in rr]
        axes[0].plot(x, [r['median_delay'] for r in rr], linestyle=ls, color=col, marker='o', ms=7, lw=2,
                     mec='white', mew=1.5, label=LABEL.get(det, det))
        axes[1].plot(x, [100 * r['miss_rate'] for r in rr], linestyle=ls, color=col, marker='o', ms=7, lw=2, mec='white', mew=1.5)
        for r in ((rr[0], rr[-1]) if det.startswith('lam') else ()):
            axes[0].annotate(f"{r['threshold']:g}", (r['stable_fa_per_1000'], r['median_delay']),
                             textcoords='offset points', xytext=(6, 4), fontsize=8.5, color='#555')
    for ax in axes:
        ax.set_xscale('symlog', linthresh=.1); ax.set_xlabel('False alarms per 1,000 pulls (unchanged arms)')
        ax.grid(color='#eee'); ax.set_axisbelow(True)
    axes[0].set_yscale('log'); axes[0].set_ylabel('Median detection delay (rounds)')
    axes[0].set_title('Delay vs false alarms (abrupt, all ρ, Δ = 0.5)', loc='left')
    axes[1].set_ylabel('Missed changes (%)'); axes[1].set_title('Misses (no alarm within 5,000 rounds)', loc='left')
    axes[0].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / 'fig5_detection.png', bbox_inches='tight'); plt.close(fig)
    return rows


# ------------------------------------------------------------- w_eff traces
def fig_weff():
    c_idx, c = 1, ('abrupt', .05, .5)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, m in zip(axes, ('lam_per_arm', 'lam_global')):
        ch_all, un_all, times = [], [], None
        for f in sorted(glob.glob(str(RES / f'evaluation/cell{c_idx:02d}_seed*.npz'))):
            seed = int(f[-8:-4]); z = np.load(f)
            if f'{m}_w_eff' not in z:
                continue
            env = make_final_environment(CFG, c[1], c[2], seed, c[0])
            tr = z[f'{m}_w_eff']; times = z[f'{m}_times']
            ch_all.append(tr[:, env.changed].mean(1)); un_all.append(tr[:, ~env.changed].mean(1))
        if not ch_all:
            continue
        series = ((np.array(ch_all), 'changed arm', '-'), (np.array(un_all), 'unchanged arms', '--'))
        if m == 'lam_global':
            series = ((np.array(ch_all), 'every arm (one shared weight vector)', '-'),)
        for arr, lab, ls in series:
            mu = arr.mean(0); se = arr.std(0) / np.sqrt(len(arr))
            ax.plot(times, mu, ls, color=COL[m], lw=2, label=lab)
            ax.fill_between(times, mu - se, mu + se, color=COL[m], alpha=.15, lw=0)
        ax.axvline(25000, color='#888', lw=1, ls=':')
        ax.set_title(f'{LABEL[m]}  (abrupt ρ = 0.05, n = {len(ch_all)})', loc='left')
        ax.set_xlabel('Round'); ax.grid(axis='y', color='#eee'); ax.set_axisbelow(True)
        ax.legend(fontsize=9)
    axes[0].set_ylabel('Effective memory W_eff (per-arm obs.)')
    fig.tight_layout(); fig.savefig(OUT / 'figC2_weff_traces.png', bbox_inches='tight'); plt.close(fig)


fig_decomposition(); fig_locality(); det = fig_detection(); fig_weff()
print('cells:', {f'{k[0]}-{k[1]}-{k[2]}': v for k, v in sorted(NSEEDS.items())})
print('wrote', sorted(p.name for p in OUT.iterdir()))
