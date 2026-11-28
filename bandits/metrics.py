import numpy as np


def dynamic_regret(means, actions):
    """Realized action-path pseudo-regret against the instantaneous best mean."""
    return np.cumsum(means.max(axis=1) - means[np.arange(len(actions)), actions])


def recovery_delays(estimates, actions, means, changed, anchor, delta,
                    tolerance_fraction=.25, consecutive=3):
    """Retrospective recovery proxy, not an online change-point detector.

    First completion of consecutive accurate POST-update visits to a changed arm.
    Wall-clock delay is one-based; missing events are NaN (right-censored).
    """
    k = means.shape[1]
    streak = np.zeros(k, dtype=int)
    delays = np.full(k, np.nan)
    for t in range(anchor, len(actions)):
        arm = actions[t]
        if changed[arm] and np.isnan(delays[arm]):
            streak[arm] = streak[arm]+1 if abs(estimates[t]-means[t, arm]) <= tolerance_fraction*delta else 0
            if streak[arm] >= consecutive:
                delays[arm] = t-anchor+1
    return delays
