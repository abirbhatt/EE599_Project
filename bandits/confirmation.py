"""Matched-geometry controls and event-specific retrospective recovery metrics."""
import numpy as np
from numba import njit
from .sensitivity import make_sensitivity_environment


def make_confirmation_environment(cfg, family, rho, delta, seed, condition):
    if condition not in ('single', 'repeated'):
        raise ValueError(condition)
    local_cfg = dict(cfg)
    if condition == 'single':
        local_cfg['repeat_period'] = cfg['horizon']
    return make_sensitivity_environment(local_cfg, family, rho, delta, seed)


@njit(cache=True)
def event_recovery(estimates, actions, means, changed, start, end, delta):
    """Three accurate post-update visits, censored before the NEXT change.

    Nonchanging arms and unrecovered arms receive NaN; changed identifies the
    denominator. The function returns one-based global-round delays per arm.
    """
    k = len(changed)
    streak = np.zeros(k, dtype=np.int64)
    delay = np.full(k, np.nan)
    for t in range(start, end):
        arm = actions[t]
        if changed[arm] and np.isnan(delay[arm]):
            if abs(estimates[t]-means[t, arm]) <= delta/4:
                streak[arm] += 1
            else:
                streak[arm] = 0
            if streak[arm] >= 3:
                delay[arm] = t-start+1
    return delay
