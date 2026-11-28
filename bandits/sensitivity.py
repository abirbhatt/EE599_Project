"""Additional environments; the original frozen experiment is not modified."""
import numpy as np
from .environment import BanditEnvironment, make_environment


def make_sensitivity_environment(cfg, family, rho, delta, seed):
    if family.startswith('original_'):
        return make_environment(cfg, rho, delta, seed, family.split('_', 1)[1])
    gap = cfg['stable_gaps'][family]
    k, horizon = cfg['k'], cfg['horizon']
    rng = np.random.default_rng(np.random.SeedSequence([seed, 100]))
    noise_rng = np.random.default_rng(np.random.SeedSequence([seed, 200]))
    initial = .3 - gap * rng.uniform(1., 2., k)
    initial[0] = .3
    order = rng.permutation(np.arange(1, k))
    m = round(rho*k)
    changed = np.zeros(k, dtype=bool)
    changed[order[:min(m, k-1)]] = True
    if m == k:
        changed[0] = True
    cp = int(horizon*cfg['change_fraction'])
    change_times = np.arange(cp, horizon, cfg['repeat_period'])
    state = np.zeros(horizon)
    for index, start in enumerate(change_times):
        state[start:] = 1. if index % 2 == 0 else 0.
    means = np.broadcast_to(initial, (horizon, k)).copy()
    # Changed arms alternate below/above the stable incumbent by delta/2.
    # Small fixed offsets break ties without changing per-jump magnitude.
    offsets = rng.uniform(0., gap/4, k)
    for arm in np.flatnonzero(changed):
        sign = -1. if m == k and arm % 2 == 0 else 1.
        means[:, arm] = .3 + sign*(state-.5)*delta - offsets[arm]
    budgets = np.abs(np.diff(means, axis=0)).sum(axis=0)
    return BanditEnvironment(means, noise_rng.normal(0., cfg['sigma'], (horizon, k)),
                             changed, budgets, cp, int(change_times[-1]))
