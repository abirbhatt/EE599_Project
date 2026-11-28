import numpy as np
import pytest
from bandits.environment import make_environment, policy_randomness
from bandits.estimators import FullHistory, SlidingWindow, FixedMemory, PeriodicRestart, oracle_windows
from bandits.runner import run_compiled, run_estimator
from bandits.metrics import dynamic_regret, recovery_delays


CFG = dict(k=4, horizon=400, sigma=.3, change_fraction=.5)


@pytest.mark.parametrize('mode,estimator,w', [
    (0, lambda: FullHistory(4), 400),
    (1, lambda: SlidingWindow(4, 8), 8),
    (1, lambda: SlidingWindow(4, [4, 8, 16, 400]), [4, 8, 16, 400]),
    (2, lambda: FixedMemory(4, 16), 1),
    (3, lambda: PeriodicRestart(4, 37), 1)])
def test_compiled_matches_public_interface(mode, estimator, w):
    env = make_environment(CFG, .5, .5, 3)
    randoms = policy_randomness(400, 3)
    actual = run_compiled(env.means, env.noise, randoms, mode,
                          np.broadcast_to(np.array(w), (4,)).copy(), 16, 37, .1, 17)
    expected = run_estimator(env, estimator(), randoms, .1, 17)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual[2], dynamic_regret(env.means, actual[0]))


@pytest.mark.parametrize('schedule', ['abrupt', 'drift'])
def test_environment_budget_crn_and_switch(schedule):
    env = make_environment(CFG, .5, .5, 7, schedule)
    other = make_environment(CFG, 1., 1., 7, schedule)
    np.testing.assert_array_equal(env.noise, other.noise)
    np.testing.assert_allclose(np.abs(np.diff(env.means, axis=0)).sum(axis=0), env.budgets)
    assert env.changed.sum() == 2
    assert env.means[0].argmax() == 0
    assert env.means[-1].argmax() != 0
    assert np.all(env.means[:200] == env.means[0])


def test_fifo_and_ema_ess():
    sw = SlidingWindow(2, 2)
    for t, r in enumerate([1., 2., 6.]):
        sw.update(0, r, t)
    assert sw.reward[0] == 4
    assert sw.n_eff[0] == 2
    ema = FixedMemory(2, 8)
    weights = np.array([1.])
    for t in range(12):
        ema.update(0, float(t), t)
        if t:
            weights = np.r_[weights*(1-ema.gain), ema.gain]
        assert np.isclose(ema.n_eff[0], 1/np.sum(weights**2))


def test_oracle_zero_budget_and_recovery_censoring():
    windows = oracle_windows(np.array([0., .5, 1.]), .3, 50000)
    assert windows[0] == 50000 and windows[1] > windows[2]
    means = np.ones((6, 2))
    delay = recovery_delays(np.ones(6), np.zeros(6, dtype=int), means,
                             np.ones(2, dtype=bool), 2, 1., consecutive=3)
    assert delay[0] == 3 and np.isnan(delay[1])
