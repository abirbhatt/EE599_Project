"""Run the ported LAM policy inside the milestone's reconstructed environment."""
from pathlib import Path
import sys, pickle, numpy as np
sys.path.insert(0, '/home/claude/x/partc/lam'); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lam as old
from bandits.lam_final import EstimatorPolicy, LAMEstimator
res = pickle.load(open('/home/claude/x/partc/lam/res_abrupt_0.05.pkl', 'rb'))
mile = [v['regret'] for k, v in res.items() if k[1] == 0.5 and k[4] == 'LAM']
print('milestone LAM (old code, with reset):', len(mile), round(np.mean(mile), 1))
out = []
for sd in range(10):
    env = old.Env(0.05, 0.5, 'abrupt', sd)
    rng = np.random.default_rng([sd, 999]); R = rng.random((old.T, 3))
    pol = EstimatorPolicy('lam_per_arm', LAMEstimator(old.K, old.SIGMA, 1.0, 0.001), old.K, .1, 'gap', .5, .1)
    reg = 0.
    for t in range(old.T):
        mu = env.mu(t); a = pol.select(t, R[t])
        pol.update(a, mu[a] + env.Z[t, a], t); reg += mu.max() - mu[a]
    out.append(reg)
print('port (no reset):', round(np.mean(out), 1), '+/-', round(np.std(out) / np.sqrt(10), 1))
