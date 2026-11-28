"""Visit-clock memories. Properties describe state AFTER the last update."""
from typing import Protocol, runtime_checkable
import numpy as np


@runtime_checkable
class Estimator(Protocol):
    @property
    def reward(self) -> np.ndarray: ...
    @property
    def n_eff(self) -> np.ndarray: ...
    @property
    def w_eff(self) -> np.ndarray: ...
    def update(self, arm: int, r: float, t: int) -> None: ...


class FullHistory:
    def __init__(self, k):
        self._reward = np.zeros(k)
        self.count = np.zeros(k, dtype=np.int64)

    @property
    def reward(self):
        return self._reward.copy()

    @property
    def n_eff(self):
        return self.count.astype(float)

    @property
    def w_eff(self):
        return self.n_eff

    def update(self, arm, r, t):
        self.count[arm] += 1
        self._reward[arm] += (r - self._reward[arm]) / self.count[arm]


class SlidingWindow(FullHistory):
    def __init__(self, k, window):
        super().__init__(k)
        self.windows = np.broadcast_to(np.asarray(window, dtype=int), (k,)).copy()
        if np.any(self.windows < 1):
            raise ValueError('Windows must be positive visit counts')
        self.buffer = np.zeros((k, int(max(self.windows))))
        self.sums = np.zeros(k)

    @property
    def n_eff(self):
        return np.minimum(self.count, self.windows).astype(float)

    def update(self, arm, r, t):
        pos = self.count[arm] % self.windows[arm]
        self.sums[arm] += r - self.buffer[arm, pos]
        self.buffer[arm, pos] = r
        self.count[arm] += 1
        self._reward[arm] = self.sums[arm] / min(self.count[arm], self.windows[arm])


class FixedMemory(FullHistory):
    """Constant-gain EMA, initialized at first reward; asymptotic ESS = memory."""
    def __init__(self, k, memory=128):
        super().__init__(k)
        if memory < 1:
            raise ValueError('memory must be >= 1')
        self.gain = 2.0 / (memory + 1.0)
        self.sum_squared_weights = np.zeros(k)

    @property
    def n_eff(self):
        return np.divide(1., self.sum_squared_weights,
                         out=np.zeros_like(self._reward), where=self.count > 0)

    def update(self, arm, r, t):
        if self.count[arm] == 0:
            self._reward[arm] = r
            self.sum_squared_weights[arm] = 1.
        else:
            a = self.gain
            self._reward[arm] += a * (r - self._reward[arm])
            self.sum_squared_weights[arm] = (1-a)**2 * self.sum_squared_weights[arm] + a*a
        self.count[arm] += 1


class PeriodicRestart(FullHistory):
    """Global reset AFTER times period-1, 2*period-1, ...; next action sees reset."""
    def __init__(self, k, period=4096):
        super().__init__(k)
        if period < 1:
            raise ValueError('period must be positive')
        self.period = period

    def update(self, arm, r, t):
        super().update(arm, r, t)
        if (t + 1) % self.period == 0:
            self._reward[:] = 0
            self.count[:] = 0


def oracle_windows(budgets, sigma, horizon):
    """Plug-in allocation, not a proved optimum for abrupt changes.

    T_k = T/K is a fixed balanced-design exposure, never realized policy visits.
    B_k=0 receives full history. Constant of proportionality is fixed at one.
    """
    budgets = np.asarray(budgets)
    result = np.full(len(budgets), horizon, dtype=np.int64)
    changed = budgets > 0
    result[changed] = np.clip(np.rint(
        (sigma**2 * (horizon/len(budgets))**2 / budgets[changed]**2)**(1/3)), 1, horizon).astype(int)
    return result
