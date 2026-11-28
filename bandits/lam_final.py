"""Person C plugin for the unified final-report harness.

Local Adaptive Memory (LAM), its global (shared-weight) variant, gap-weighted
exploration, the matched control and references, and per-update online alarms.

Entry point: make_policies(env, cfg, selections) yields (name, policy) pairs.
Every policy implements select(t, random_row) and update(arm, reward, t).

Methods
  lam_per_arm          LAM, one mixture-weight vector per arm, gap-weighted eps
  lam_global           identical, except ONE weight vector shared by all arms
  lam_per_arm_uniform  per-arm LAM with uniform eps (exploration contrast)
  lam_global_uniform   global LAM with uniform eps
  global_gap           fixed common FIFO window + the same gap rule (control)
  true_gap_lam         true-means oracle using the same gap rule (exploration tax)
  lam_ucb              per-arm LAM reward + bonus*sigma*sqrt(2 log t / n_eff), no eps
  lam_ucb_global       same index on global LAM

Conventions (match bandits/runner.py and final_policies.py)
  random_row[0] < epsilon triggers exploration; random_row[1] draws uniform
  exploration; random_row[2] breaks ties and picks among unseen arms.
  The gap rule is deterministic: argmax of staleness / (max(0, gap - c*sqrt(log t /
  n_eff)) + c0), exactly as in the milestone (lam.py::priority). The milestone's
  stale-pull weight reset is NOT used (it changed 1 of 8 ablation cells, and in
  global LAM it would reset every arm, confounding the locality contrast).

Alarms
  For each arm, the short-scale mass (weight on W in {8, 32}) is read after each
  update of that arm. An alarm at threshold h fires on an update where the mass is
  >= h and the arm's previous >= 3 own updates all had mass < h (an up-crossing).
  Alarms at h in ALARM_THRESHOLDS are logged in one run; `.alarms` holds h = 0.5.
  For global LAM the mass is shared, so the same rule is applied to the shared
  value as seen at each arm's own updates.
"""
import json
import math
from pathlib import Path
import numpy as np
from .estimators import SlidingWindow
from .final_policies import Alarm, best_index

SCALES = (8., 32., 128., 512., math.inf)
W_PLOT = (8., 32., 128., 512., 4096.)
ALARM_THRESHOLDS = (0.3, 0.5, 0.7)
MIN_BELOW = 3
DEFAULTS = dict(eta=1.0, alpha=0.001, c=0.5, c0=0.1, control_window=32)
CONFIG_PATH = Path(__file__).resolve().parent.parent / 'configs' / 'lam_final.json'


class LAMEstimator:
    """Discounted means at several scales mixed by exponential weights + fixed share.

    shared=False: one weight vector per arm (per-arm LAM).
    shared=True:  one weight vector for all arms, updated by every pull's losses.
    Scale means are per arm in both cases. Properties describe post-update state.
    """

    def __init__(self, k, sigma, eta=1.0, alpha=0.001, shared=False,
                 scales=SCALES, w_plot=W_PLOT):
        self.k, self.sigma, self.eta, self.alpha, self.shared = k, sigma, eta, alpha, shared
        self.s = len(scales)
        self.decay = np.array([1. if math.isinf(w) else 1. - 1. / w for w in scales])
        self.w_plot = np.asarray(w_plot, float)
        self.n = np.zeros((k, self.s))
        self.m = np.zeros((k, self.s))
        self.weights = np.full(self.s, 1. / self.s) if shared else np.full((k, self.s), 1. / self.s)

    def _w(self):
        return np.broadcast_to(self.weights, (self.k, self.s)) if self.shared else self.weights

    def update(self, arm, r, t):
        if self.n[arm, 0] > 0:  # score every scale on r before it sees r
            loss = (r - self.m[arm]) ** 2 / (2 * self.sigma ** 2)
            old = self.weights if self.shared else self.weights[arm]
            w = old * np.exp(-self.eta * (loss - loss.min()))
            w /= w.sum()
            w = (1 - self.alpha) * w + self.alpha / self.s
            if self.shared:
                self.weights = w
            else:
                self.weights[arm] = w
        self.n[arm] = self.decay * self.n[arm] + 1.
        self.m[arm] += (r - self.m[arm]) / self.n[arm]

    @property
    def reward(self):
        return (self._w() * self.m).sum(1)

    @property
    def n_eff(self):
        return (self._w() * self.n).sum(1)

    @property
    def w_eff(self):
        return self._w() @ self.w_plot

    def short_mass(self, arm):
        w = self.weights if self.shared else self.weights[arm]
        return float(w[0] + w[1])


class _AlarmLog:
    def __init__(self, method, k, thresholds=ALARM_THRESHOLDS):
        self.method, self.thresholds = method, tuple(thresholds)
        self.below = {h: np.zeros(k, dtype=np.int64) for h in self.thresholds}
        self.by_threshold = {h: [] for h in self.thresholds}

    def observe(self, arm, mass, t, pull_index):
        for h in self.thresholds:
            below = self.below[h]
            if mass >= h:
                if below[arm] >= MIN_BELOW:
                    self.by_threshold[h].append(
                        Alarm(self.method, int(arm), int(t), int(pull_index), h, mass))
                below[arm] = 0
            else:
                below[arm] += 1


class EstimatorPolicy:
    """eps-greedy (gap-weighted or uniform) or UCB-index policy over an estimator."""

    def __init__(self, name, estimator, k, epsilon=.1, explore='gap', c=.5, c0=.1,
                 index='greedy', ucb_bonus=1., sigma=.3, log_alarms=True):
        if explore not in ('gap', 'uniform') or index not in ('greedy', 'ucb'):
            raise ValueError((explore, index))
        self.name, self.estimator, self.k = name, estimator, k
        self.epsilon, self.explore, self.c, self.c0 = epsilon, explore, c, c0
        self.index, self.ucb_bonus, self.sigma = index, ucb_bonus, sigma
        self.last_visit = np.full(k, -1, dtype=np.int64)
        self.pulls = np.zeros(k, dtype=np.int64)
        if index == 'greedy':
            self.last_explore = False  # enables tax/exploitation split in run_policy
        self._log = (_AlarmLog(name, k) if log_alarms and hasattr(estimator, 'short_mass')
                     else None)

    @property
    def alarms(self):
        return self._log.by_threshold[0.5] if self._log else []

    @property
    def alarms_by_threshold(self):
        return self._log.by_threshold if self._log else {}

    @property
    def w_eff(self):
        return self.estimator.w_eff

    def gap_priority(self, reward, n_eff, t):
        gap = reward.max() - reward
        gap = gap - self.c * np.sqrt(math.log(max(t, 2)) / np.maximum(n_eff, 1e-9))
        stale = t - self.last_visit
        return stale / (np.maximum(0., gap) + self.c0)

    def select(self, t, random_row):
        n_eff = self.estimator.n_eff
        unseen = np.flatnonzero(n_eff == 0)
        if len(unseen):
            if self.index == 'greedy':
                self.last_explore = True
            return int(unseen[min(int(random_row[2] * len(unseen)), len(unseen) - 1)])
        reward = self.estimator.reward
        if self.index == 'ucb':
            bonus = self.ucb_bonus * self.sigma * np.sqrt(2 * math.log(t + 1) / n_eff)
            return best_index(reward + bonus, random_row[2])
        if random_row[0] < self.epsilon:
            self.last_explore = True
            if self.explore == 'uniform':
                return min(int(random_row[1] * self.k), self.k - 1)
            return int(np.argmax(self.gap_priority(reward, n_eff, t)))
        self.last_explore = False
        return best_index(reward, random_row[2])

    def update(self, arm, reward, t):
        self.estimator.update(arm, reward, t)
        self.last_visit[arm] = t
        self.pulls[arm] += 1
        if self._log is not None:
            self._log.observe(arm, self.estimator.short_mass(arm), t, self.pulls[arm])


class TrueGapPolicy:
    """Privileged reference: the same gap rule and eps, but with the true means.

    Its regret is the exploration tax of LAM's gap rule (no estimation error).
    """

    def __init__(self, means, epsilon=.1, c0=.1):
        self.means, self.epsilon, self.c0 = means, epsilon, c0
        self.k = means.shape[1]
        self.last_visit = np.full(self.k, -1, dtype=np.int64)
        self.last_explore = False

    def select(self, t, random_row):
        values = self.means[t]
        self.last_explore = bool(random_row[0] < self.epsilon)
        if self.last_explore:
            stale = t - self.last_visit
            return int(np.argmax(stale / (values.max() - values + self.c0)))
        return best_index(values, random_row[2])

    def update(self, arm, reward, t):
        self.last_visit[arm] = t


def load_lam_config(path=CONFIG_PATH):
    params = dict(DEFAULTS)
    if Path(path).exists():
        params.update(json.loads(Path(path).read_text(encoding='utf-8'))['parameters'])
    return params


def build(name, env, cfg, params):
    k, sigma, eps = cfg['k'], cfg['sigma'], cfg['epsilon']
    lam = dict(eta=params['eta'], alpha=params['alpha'])
    gap = dict(c=params['c'], c0=params['c0'])
    if name == 'lam_per_arm':
        return EstimatorPolicy(name, LAMEstimator(k, sigma, **lam), k, eps, 'gap', **gap)
    if name == 'lam_global':
        return EstimatorPolicy(name, LAMEstimator(k, sigma, shared=True, **lam), k, eps, 'gap', **gap)
    if name == 'lam_per_arm_uniform':
        return EstimatorPolicy(name, LAMEstimator(k, sigma, **lam), k, eps, 'uniform', **gap)
    if name == 'lam_global_uniform':
        return EstimatorPolicy(name, LAMEstimator(k, sigma, shared=True, **lam), k, eps, 'uniform', **gap)
    if name == 'global_gap':
        return EstimatorPolicy(name, SlidingWindow(k, int(params['control_window'])), k, eps,
                               'gap', **gap)
    if name == 'true_gap_lam':
        return TrueGapPolicy(env.means, eps, params['c0'])
    if name == 'lam_ucb':
        return EstimatorPolicy(name, LAMEstimator(k, sigma, **lam), k, index='ucb',
                               ucb_bonus=cfg.get('ucb_bonus', 1.), sigma=sigma)
    if name == 'lam_ucb_global':
        return EstimatorPolicy(name, LAMEstimator(k, sigma, shared=True, **lam), k, index='ucb',
                               ucb_bonus=cfg.get('ucb_bonus', 1.), sigma=sigma)
    raise ValueError(name)


METHODS = ('lam_per_arm', 'lam_global', 'lam_per_arm_uniform', 'lam_global_uniform',
           'global_gap', 'true_gap_lam', 'lam_ucb', 'lam_ucb_global')


def make_policies(env, cfg, selections, methods=METHODS, params=None):
    params = load_lam_config() if params is None else params
    for name in methods:
        yield name, build(name, env, cfg, params)
