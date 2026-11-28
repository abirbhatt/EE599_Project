"""Policy API and reference/index policies for the unified final-report harness."""
from dataclasses import dataclass
from typing import Protocol, runtime_checkable
from collections import deque
import numpy as np


@runtime_checkable
class Policy(Protocol):
    def select(self, t: int, random_row: np.ndarray) -> int: ...
    def update(self, arm: int, reward: float, t: int) -> None: ...


def random_choice(weights, u):
    cumulative = np.cumsum(weights, dtype=float)
    return int(np.searchsorted(cumulative, u * cumulative[-1], side='right'))


def best_index(values, u):
    choices = np.flatnonzero(values == np.max(values))
    return int(choices[min(int(u * len(choices)), len(choices) - 1)])


class RandomPolicy:
    def __init__(self, k):
        self.k = k
        self.last_explore = True

    def select(self, t, random_row):
        return min(int(random_row[1] * self.k), self.k - 1)

    def update(self, arm, reward, t):
        pass


class TrueMeansPolicy:
    """Privileged exploration-tax reference; receives the true means at select time."""
    def __init__(self, means, epsilon=.1, exploration='uniform', gap_c=.05):
        self.means = means
        self.epsilon = epsilon
        self.exploration = exploration
        self.gap_c = gap_c
        self.last_visit = np.full(means.shape[1], -1, dtype=int)
        self.last_explore = False

    def select(self, t, random_row):
        values = self.means[t]
        self.last_explore = bool(random_row[0] < self.epsilon)
        if self.last_explore:
            if self.exploration == 'uniform':
                arm = min(int(random_row[1] * len(values)), len(values) - 1)
            elif self.exploration == 'gap':
                gap = np.max(values) - values
                stale = t - self.last_visit
                weights = stale / (gap + self.gap_c)
                arm = random_choice(weights, random_row[1])
            else:
                raise ValueError(self.exploration)
        else:
            arm = best_index(values, random_row[2])
        return arm

    def update(self, arm, reward, t):
        self.last_visit[arm] = t


class SlidingWindowUCB:
    """Gaussian UCB over the last `window` global rounds.

    This follows the calendar-clock SW-UCB convention, unlike B's pre-existing
    SlidingWindow estimator, whose window counts visits to each arm.
    """
    def __init__(self, k, sigma, window, bonus=1.):
        self.k, self.sigma, self.window, self.bonus = k, sigma, window, bonus
        self.buffers = [deque() for _ in range(k)]
        self.sums = np.zeros(k)
        self.counts = np.zeros(k, dtype=np.int64)

    def select(self, t, random_row):
        oldest = t - self.window
        for arm, queue in enumerate(self.buffers):
            while queue and queue[0][0] < oldest:
                _, reward = queue.popleft()
                self.sums[arm] -= reward
                self.counts[arm] -= 1
        unseen = np.flatnonzero(self.counts == 0)
        if len(unseen):
            return int(unseen[min(int(random_row[2] * len(unseen)), len(unseen) - 1)])
        mean = self.sums / self.counts
        bonus = self.bonus * self.sigma * np.sqrt(
            2 * np.log(max(min(t + 1, self.window), 2)) / self.counts)
        return best_index(mean + bonus, random_row[2])

    def update(self, arm, reward, t):
        self.buffers[arm].append((t, reward))
        self.sums[arm] += reward
        self.counts[arm] += 1


class DiscountedUCB:
    """Gaussian UCB with per-global-round exponential discounting."""
    def __init__(self, k, sigma, gamma, bonus=1.):
        if not 0 < gamma < 1:
            raise ValueError('gamma must be in (0,1)')
        self.k, self.sigma, self.gamma, self.bonus = k, sigma, gamma, bonus
        self.weight = np.zeros(k)
        self.squared_weight = np.zeros(k)
        self.sums = np.zeros(k)
        self.visits = np.zeros(k, dtype=np.int64)
        self.last_round = 0

    def _decay(self, t):
        factor = self.gamma ** (t - self.last_round)
        self.weight *= factor
        self.squared_weight *= factor ** 2
        self.sums *= factor
        self.last_round = t

    @property
    def w_eff(self):
        return np.divide(self.weight ** 2, self.squared_weight,
                         out=np.zeros(self.k), where=self.squared_weight > 0)

    def select(self, t, random_row):
        self._decay(t)
        unseen = np.flatnonzero(self.visits == 0)
        if len(unseen):
            return int(unseen[min(int(random_row[2] * len(unseen)), len(unseen) - 1)])
        mean = self.sums / np.maximum(self.weight, 1e-12)
        bonus = self.bonus * self.sigma * np.sqrt(2 * np.log(max(np.sum(self.weight), 2)) /
                                                  np.maximum(self.weight, 1e-12))
        return best_index(mean + bonus, random_row[2])

    def update(self, arm, reward, t):
        self.weight[arm] += 1
        self.squared_weight[arm] += 1
        self.sums[arm] += reward
        self.visits[arm] += 1


@dataclass
class Alarm:
    method: str
    arm: int
    alarm_round: int
    pull_index: int
    threshold: float
    statistic: float


class GaussianGLRUCB:
    """Gaussian GLR change detector with UCB selection and global/local restart.

    This is a Gaussian GLR-UCB adaptation; it is not a literal Bernoulli klUCB.
    Checks are lazy to bound runtime. `threshold` is -log(delta_test), so the
    active boundary after n pulls is threshold + 1.5*log(n). The confidence
    parameter and forced exploration must be tuned on training seeds.
    """
    def __init__(self, k, sigma, restart='local', alpha=.05, threshold=10.,
                 check_every=10, split_every=10, bonus=1.):
        if restart not in ('local', 'global'):
            raise ValueError(restart)
        self.k, self.sigma, self.restart = k, sigma, restart
        self.alpha, self.threshold = alpha, threshold
        self.check_every, self.split_every, self.bonus = check_every, split_every, bonus
        self.prefixes = [[] for _ in range(k)]
        self.counts = np.zeros(k, dtype=np.int64)
        self.sums = np.zeros(k)
        self.total_pulls = np.zeros(k, dtype=np.int64)
        self.last_restart = np.zeros(k, dtype=np.int64)
        self.alarms = []
        self.last_explore = False

    def select(self, t, random_row):
        unseen = np.flatnonzero(self.counts == 0)
        if len(unseen):
            self.last_explore = True
            return int(unseen[min(int(random_row[2] * len(unseen)), len(unseen) - 1)])
        if random_row[0] < self.alpha:
            self.last_explore = True
            return min(int(random_row[1] * self.k), self.k - 1)
        self.last_explore = False
        mean = self.sums / self.counts
        since_restart = np.maximum(t - self.last_restart + 1, 2)
        bonus = self.bonus * self.sigma * np.sqrt(2 * np.log(since_restart) / self.counts)
        return best_index(mean + bonus, random_row[2])

    def update(self, arm, reward, t):
        prefix = self.prefixes[arm]
        prefix.append(reward + (prefix[-1] if prefix else 0.))
        self.counts[arm] += 1
        self.sums[arm] += reward
        self.total_pulls[arm] += 1
        n = self.counts[arm]
        if n < 2 * self.split_every or n % self.check_every:
            return
        splits = np.arange(self.split_every, n - self.split_every + 1, self.split_every)
        left_sums = np.fromiter((prefix[s - 1] for s in splits), dtype=float, count=len(splits))
        left = left_sums / splits
        right = (prefix[-1] - left_sums) / (n - splits)
        stats = splits * (n - splits) / (2 * n * self.sigma**2) * (left - right)**2
        stat = float(np.max(stats))
        boundary = self.threshold + 1.5 * np.log(n)
        if stat > boundary:
            self.alarms.append(Alarm(f'glr_{self.restart}', arm, t,
                                     int(self.total_pulls[arm]), boundary, stat))
            if self.restart == 'global':
                self.prefixes = [[] for _ in range(self.k)]
                self.counts[:] = 0
                self.sums[:] = 0
                self.last_restart[:] = t + 1
            else:
                self.prefixes[arm] = []
                self.counts[arm] = 0
                self.sums[arm] = 0.
                self.last_restart[arm] = t + 1


def run_policy(env, policy, randoms, trace_every=250):
    horizon, k = env.means.shape
    actions = np.empty(horizon, dtype=np.int16)
    cumulative = np.empty(horizon)
    trace_times, trace = [], []
    exploration_regret = 0.
    exploitation_regret = 0.
    total = 0.
    for t in range(horizon):
        arm = policy.select(t, randoms[t])
        if not 0 <= arm < k:
            raise ValueError(f'invalid arm {arm}')
        actions[t] = arm
        instant = float(np.max(env.means[t]) - env.means[t, arm])
        total += instant
        if hasattr(policy, 'last_explore'):
            if policy.last_explore:
                exploration_regret += instant
            else:
                exploitation_regret += instant
        cumulative[t] = total
        policy.update(arm, env.reward(arm, t), t)
        if (t + 1) % trace_every == 0 or t == horizon - 1:
            trace_times.append(t + 1)
            if hasattr(policy, 'w_eff'):
                trace.append(np.asarray(policy.w_eff).copy())
            elif hasattr(policy, 'estimator') and hasattr(policy.estimator, 'w_eff'):
                trace.append(np.asarray(policy.estimator.w_eff).copy())
            elif hasattr(policy, 'weight'):
                trace.append(policy.weight.copy())
            elif hasattr(policy, 'counts'):
                trace.append(policy.counts.copy())
            else:
                trace.append(np.zeros(k))
    policy.exploration_regret = exploration_regret if hasattr(policy, 'last_explore') else np.nan
    policy.exploitation_regret = exploitation_regret if hasattr(policy, 'last_explore') else np.nan
    return actions, cumulative, np.asarray(trace_times), np.asarray(trace)
