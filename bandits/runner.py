"""Reference plugin runner and numerically equivalent compiled baseline runner."""
import numpy as np
from numba import njit


def choose_arm(reward, n_eff, random_row, epsilon):
    unseen = np.flatnonzero(n_eff == 0)
    if len(unseen):
        return int(unseen[min(int(random_row[2]*len(unseen)), len(unseen)-1)])
    if random_row[0] < epsilon:
        return min(int(random_row[1]*len(reward)), len(reward)-1)
    ties = np.flatnonzero(reward == np.max(reward))
    return int(ties[min(int(random_row[2]*len(ties)), len(ties)-1)])


def run_estimator(env, estimator, randoms, epsilon=.1, trace_every=250, policy=None):
    """Person C entry point. Optional policy(estimator,t,random_row)->arm.

    Policy owns last_visit and any exploration/ablation state. Only update sees r.
    """
    horizon, k = env.means.shape
    actions = np.empty(horizon, dtype=np.int64)
    estimates = np.empty(horizon)
    regrets = np.empty(horizon)
    traces, times = [], []
    for t in range(horizon):
        arm = (choose_arm(estimator.reward, estimator.n_eff, randoms[t], epsilon)
               if policy is None else int(policy(estimator, t, randoms[t])))
        actions[t] = arm
        estimator.update(arm, env.reward(arm, t), t)
        estimates[t] = estimator.reward[arm]
        regrets[t] = env.means[t].max()-env.means[t, arm]
        if (t+1) % trace_every == 0 or t == horizon-1:
            times.append(t+1)
            traces.append(estimator.w_eff.copy())
    return actions, estimates, np.cumsum(regrets), np.array(times), np.array(traces)


@njit(cache=True)
def run_compiled(means, noise, randoms, mode, windows, memory, period, epsilon, trace_every):
    # mode: 0 full history, 1 FIFO (including local), 2 EMA, 3 global restart
    horizon, k = means.shape
    q = np.zeros(k)
    counts = np.zeros(k, dtype=np.int64)
    sums = np.zeros(k)
    square_weights = np.zeros(k)
    buffer = np.zeros((k, np.max(windows) if mode == 1 else 1))
    actions = np.empty(horizon, dtype=np.int64)
    estimates = np.empty(horizon)
    regret = np.empty(horizon)
    times = np.empty((horizon+trace_every-1)//trace_every, dtype=np.int64)
    trace = np.zeros((len(times), k))
    candidates = np.empty(k, dtype=np.int64)
    total = 0.
    idx = 0
    gain = 2./(memory+1)
    for t in range(horizon):
        n = 0
        for a in range(k):
            if counts[a] == 0:
                candidates[n] = a
                n += 1
        if n:
            arm = candidates[min(int(randoms[t, 2]*n), n-1)]
        elif randoms[t, 0] < epsilon:
            arm = min(int(randoms[t, 1]*k), k-1)
        else:
            best = np.max(q)
            for a in range(k):
                if q[a] == best:
                    candidates[n] = a
                    n += 1
            arm = candidates[min(int(randoms[t, 2]*n), n-1)]
        r = means[t, arm]+noise[t, arm]
        if mode == 1:
            pos = counts[arm] % windows[arm]
            sums[arm] += r-buffer[arm, pos]
            buffer[arm, pos] = r
            counts[arm] += 1
            q[arm] = sums[arm]/min(counts[arm], windows[arm])
        elif mode == 2:
            if counts[arm] == 0:
                q[arm] = r
                square_weights[arm] = 1.
            else:
                q[arm] += gain*(r-q[arm])
                square_weights[arm] = (1-gain)**2*square_weights[arm]+gain*gain
            counts[arm] += 1
        else:
            counts[arm] += 1
            q[arm] += (r-q[arm])/counts[arm]
        if mode == 3 and (t+1) % period == 0:
            q[:] = 0.
            counts[:] = 0
        actions[t] = arm
        estimates[t] = q[arm]
        total += np.max(means[t])-means[t, arm]
        regret[t] = total
        if (t+1) % trace_every == 0 or t == horizon-1:
            times[idx] = t+1
            for a in range(k):
                if mode == 1:
                    trace[idx, a] = min(counts[a], windows[a])
                elif mode == 2:
                    trace[idx, a] = 1./square_weights[a] if counts[a] else 0.
                else:
                    trace[idx, a] = counts[a]
            idx += 1
    return actions, estimates, regret, times, trace
