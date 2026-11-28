"""Primary benchmark extension for the unified final-report grid.

The original frozen environment is left unchanged; this module adds rho=0 and a
repeated schedule with exactly the same initial geometry and CRN streams.
"""
from dataclasses import dataclass
import numpy as np
from .environment import make_environment


@dataclass
class FinalEnvironment:
    means: np.ndarray
    noise: np.ndarray
    changed: np.ndarray
    budgets: np.ndarray
    change_times: np.ndarray
    schedule: str

    def reward(self, arm, t):
        return float(self.means[t, arm] + self.noise[t, arm])


def make_final_environment(cfg, rho, delta, seed, schedule):
    if schedule not in ('stationary', 'abrupt', 'repeated', 'drift'):
        raise ValueError(schedule)
    if schedule == 'stationary' and rho != 0:
        raise ValueError('stationary requires rho=0')
    if schedule != 'stationary' and rho <= 0:
        raise ValueError('nonstationary schedule requires rho>0')
    k, horizon = cfg['k'], cfg['horizon']
    if schedule in ('abrupt', 'drift'):
        base = make_environment(cfg, rho, delta, seed, schedule)
        return FinalEnvironment(base.means, base.noise, base.changed,
                                base.budgets, np.array([base.change_time]), schedule)
    geom = np.random.default_rng(np.random.SeedSequence([seed, 100]))
    noise_rng = np.random.default_rng(np.random.SeedSequence([seed, 200]))
    initial = geom.uniform(0., .2, k)
    initial[0] = .3
    order = geom.permutation(np.arange(1, k))
    changed = np.zeros(k, dtype=bool)
    shift = np.zeros(k)
    if schedule == 'stationary':
        change_times = np.empty(0, dtype=int)
    else:
        m = max(1, int(round(k * rho)))
        changed[order[:min(m, k - 1)]] = True
        shift[changed] = delta
        if m == k:
            changed[0] = True
            shift[0] = -delta
        cp = int(horizon * cfg['change_fraction'])
        change_times = np.arange(cp, horizon, cfg.get('repeat_period', 5000), dtype=int)
    # A repeated change toggles between original and shifted levels.
    state = np.zeros(horizon, dtype=float)
    for i, start in enumerate(change_times):
        state[start:] = float(i % 2 == 0)
    means = initial[None, :] + state[:, None] * shift[None, :]
    noise = noise_rng.normal(0., cfg['sigma'], (horizon, k))
    budgets = np.abs(shift) * len(change_times)
    return FinalEnvironment(means, noise, changed, budgets, change_times, schedule)


def changed_best_fraction(env):
    """Fraction of actual events at which the identity of the best arm changes."""
    if len(env.change_times) == 0:
        return 0.
    if env.schedule == 'drift':
        cp = int(env.change_times[0])
        # Evaluate a ramp once complete, rather than at its first small increment.
        end = min(len(env.means) - 1, cp + max(1, len(env.means) // 10))
        return float(np.argmax(env.means[cp - 1]) != np.argmax(env.means[end]))
    return float(np.mean([np.argmax(env.means[t - 1]) != np.argmax(env.means[t])
                          for t in env.change_times]))
