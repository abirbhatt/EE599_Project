import json
from pathlib import Path
import numpy as np
from bandits.environment import make_environment, policy_randomness
from bandits.final_environment import make_final_environment, changed_best_fraction
from bandits.final_policies import (SlidingWindowUCB, DiscountedUCB,
                                   GaussianGLRUCB, run_policy)
from bandits.final_metrics import alarm_metrics
from bandits.final_stats import paired_bootstrap, holm_adjust


CFG = json.loads(Path('configs/final_report.json').read_text())


def test_primary_abrupt_matches_frozen_and_stationary_is_truly_stationary():
    cfg = dict(CFG, horizon=1000)
    old = make_environment(cfg, .05, .5, 42, 'abrupt')
    new = make_final_environment(cfg, .05, .5, 42, 'abrupt')
    assert np.array_equal(old.means, new.means)
    assert np.array_equal(old.noise, new.noise)
    stationary = make_final_environment(cfg, 0., .5, 42, 'stationary')
    assert not np.any(np.diff(stationary.means, axis=0))
    assert stationary.budgets.sum() == 0
    assert len(stationary.change_times) == 0
    drift = make_final_environment(cfg, .05, .5, 42, 'drift')
    assert changed_best_fraction(drift) == 1.


def test_repeated_toggles_and_common_random_numbers():
    cfg = dict(CFG, horizon=1200, repeat_period=100)
    env = make_final_environment(cfg, .05, .5, 7, 'repeated')
    cp = 600
    assert np.array_equal(env.means[cp - 1], env.means[cp + 100])
    assert np.array_equal(env.means[cp], env.means[cp + 200])
    assert np.all(env.budgets[env.changed] == 3.)
    assert changed_best_fraction(env) == 1.
    abrupt = make_final_environment(cfg, .05, .5, 7, 'abrupt')
    assert np.array_equal(abrupt.noise, env.noise)
    assert np.array_equal(abrupt.means[:cp + 100], env.means[:cp + 100])


def test_index_policies_and_glr_alarm_on_known_jump():
    cfg = dict(CFG, k=2, horizon=1000, sigma=.05)
    env = make_final_environment(cfg, 1., .5, 12, 'abrupt')
    randoms = policy_randomness(cfg['horizon'], 12)
    for policy in (SlidingWindowUCB(2, .05, 32), DiscountedUCB(2, .05, .99),
                   GaussianGLRUCB(2, .05, 'local', .1, 8., 10, 10)):
        actions, regret, times, trace = run_policy(env, policy, randoms, 50)
        assert len(actions) == 1000 and len(times) == 20
        assert trace.shape == (20, 2)
        assert np.isclose(regret[-1], np.sum(env.means.max(axis=1) - env.means[np.arange(1000), actions]))
    glr = GaussianGLRUCB(1, .05, 'local', .1, 8., 10, 10)
    for t in range(100):
        glr.update(0, 0. if t < 50 else 1., t)
    assert any(a.alarm_round >= 50 for a in glr.alarms)


def test_sw_ucb_expires_unvisited_arm_on_global_clock():
    policy = SlidingWindowUCB(2, .3, window=3)
    policy.update(0, 1., 0)
    policy.update(1, 0., 1)
    policy.select(4, np.array([.5, .5, .5]))
    assert policy.counts[0] == 0
    assert policy.counts[1] == 1


def test_alarm_metric_distinguishes_prechange_false_alarm_and_miss():
    from bandits.final_policies import Alarm
    cfg = dict(CFG, horizon=1000)
    env = make_final_environment(cfg, .05, .5, 5, 'abrupt')
    changed_arm = int(np.flatnonzero(env.changed)[0])
    actions = np.tile(np.arange(cfg['k']), cfg['horizon'] // cfg['k'])
    alarms = [Alarm('glr_local', changed_arm, 100, 6, 10., 11.),
              Alarm('glr_local', changed_arm, 510, 26, 10., 11.),
              Alarm('glr_local', 0, 400, 20, 10., 11.)]
    score = alarm_metrics(alarms, actions, env)
    assert score['pre_change_false_alarms'] == 1
    assert score['stable_false_alarms'] == 1
    assert score['events'][0]['delay'] == 10
    assert score['event_miss_fraction'] == 0


def test_paired_interval_and_holm_keep_seed_as_unit():
    differences = np.array([1., 2., 3., 4.])
    mean, low, high = paired_bootstrap(differences, np.random.default_rng(1), 1000)
    assert mean == 2.5 and 1 <= low <= high <= 4
    assert np.allclose(holm_adjust([.01, .04, .03]), [.03, .06, .06])


def test_glr_restart_scope_preserves_unaffected_arm_only_locally():
    policies = [GaussianGLRUCB(2, .05, kind, .1, 8., 10, 10)
                for kind in ('local', 'global')]
    for policy in policies:
        for t in range(20):
            policy.update(0, 0., t)
        for t in range(20):
            policy.update(1, 0., 20 + t)
        for t in range(20):
            policy.update(1, 1., 40 + t)
        assert policy.alarms
    assert policies[0].counts[0] == 20
    assert policies[1].counts[0] == 0


def test_discounted_effective_horizon_uses_weight_squared_ratio():
    policy = DiscountedUCB(1, .3, .5)
    policy.update(0, 1., 0)
    policy.select(1, np.array([.5, .5, .5]))
    policy.update(0, 1., 1)
    assert np.isclose(policy.w_eff[0], 1.5 ** 2 / 1.25)
