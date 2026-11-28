from dataclasses import dataclass
import numpy as np


@dataclass
class BanditEnvironment:
    means: np.ndarray
    noise: np.ndarray
    changed: np.ndarray
    budgets: np.ndarray
    change_time: int
    drift_end: int

    def reward(self, arm, t):
        return float(self.means[t, arm] + self.noise[t, arm])


def make_environment(config, rho, delta, seed, schedule='abrupt'):
    if schedule not in ('abrupt', 'drift'):
        raise ValueError(schedule)
    k, horizon = config['k'], config['horizon']
    # Independent streams for geometry, potential outcomes, and policy randomization.
    geom = np.random.default_rng(np.random.SeedSequence([seed, 100]))
    noise_rng = np.random.default_rng(np.random.SeedSequence([seed, 200]))
    initial = geom.uniform(0.0, 0.2, k)
    initial[0] = 0.3
    order = geom.permutation(np.arange(1, k))
    m = max(1, int(round(k*rho)))
    changed = np.zeros(k, dtype=bool)
    changed[order[:min(m, k-1)]] = True
    shift = changed.astype(float)*delta
    if m == k:
        # Do not add an equal offset to every arm: that would preserve all gaps.
        changed[0] = True
        shift[0] = -delta
    cp = int(horizon*config['change_fraction'])
    end = min(horizon-1, cp + max(1, horizon//10))
    progress = np.zeros(horizon)
    if schedule == 'abrupt':
        progress[cp:] = 1.
        end = cp
    else:
        progress[cp:] = np.minimum(1., (np.arange(cp, horizon)-cp+1)/(end-cp+1))
    means = initial[None, :] + progress[:, None]*shift[None, :]
    return BanditEnvironment(means, noise_rng.normal(0., config['sigma'], (horizon, k)),
                             changed, np.abs(shift), cp, end)


def policy_randomness(horizon, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 300]))
    return rng.random((horizon, 3))
