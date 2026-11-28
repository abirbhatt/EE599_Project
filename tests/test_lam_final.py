import json
from pathlib import Path
import numpy as np
from bandits.environment import policy_randomness
from bandits.final_environment import make_final_environment
from bandits.final_metrics import alarm_metrics
from bandits.final_policies import run_policy
from bandits.lam_final import LAMEstimator, EstimatorPolicy, make_policies, METHODS

CFG = json.loads(Path('configs/final_report.json').read_text())


def test_global_equals_per_arm_with_one_arm():
    a, b = LAMEstimator(1, .3), LAMEstimator(1, .3, shared=True)
    rng = np.random.default_rng(0)
    for t in range(500):
        r = rng.normal(0 if t < 250 else 1, .3)
        a.update(0, r, t)
        b.update(0, r, t)
    assert np.allclose(a.reward, b.reward) and np.allclose(a.w_eff, b.w_eff)


def test_per_arm_weights_local_global_weights_shared():
    per, glob = LAMEstimator(3, .3), LAMEstimator(3, .3, shared=True)
    for est in (per, glob):
        for t in range(50):
            est.update(0, 0., t)
        for t in range(50, 80):
            est.update(0, 2., t)
    assert np.allclose(per.weights[1], .2) and not np.allclose(per.weights[0], .2)
    assert np.allclose(glob.w_eff, glob.w_eff[0])  # one weight vector for all arms
    assert glob.short_mass(2) == glob.short_mass(0)


def test_alarm_is_upcrossing_after_three_below():
    pol = EstimatorPolicy('lam_per_arm', LAMEstimator(1, .3), 1)
    for t in range(400):
        pol.update(0, 0. if t < 300 else 1.5, t)
    assert pol.alarms, 'jump should raise an alarm'
    assert all(a.alarm_round >= 300 for a in pol.alarms)
    assert pol.alarms[0].alarm_round < 320
    for h, alarms in pol.alarms_by_threshold.items():
        assert all(a.threshold == h and a.statistic >= h for a in alarms)


def test_plugin_runs_and_scores_on_short_horizon():
    cfg = dict(CFG, horizon=2000)
    env = make_final_environment(cfg, .25, .5, 5, 'abrupt')
    randoms = policy_randomness(2000, 5)
    names = []
    for name, policy in make_policies(env, cfg, {}):
        actions, regret, times, trace = run_policy(env, policy, randoms, 250)
        assert trace.shape == (8, 20)
        assert np.isclose(regret[-1], np.sum(env.means.max(1) - env.means[np.arange(2000), actions]))
        if hasattr(policy, 'alarms'):
            alarm_metrics(policy.alarms, actions, env)
        names.append(name)
    assert tuple(names) == METHODS


def test_same_seed_same_result():
    cfg = dict(CFG, horizon=1500)
    env = make_final_environment(cfg, .05, .5, 3, 'repeated')
    randoms = policy_randomness(1500, 3)
    runs = [run_policy(env, dict(make_policies(env, cfg, {}))['lam_global'], randoms)[1][-1]
            for _ in range(2)]
    assert runs[0] == runs[1]
