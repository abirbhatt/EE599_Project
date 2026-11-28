import json
from pathlib import Path
import numpy as np
from bandits.confirmation import make_confirmation_environment, event_recovery


def test_matched_geometry_and_crn():
    cfg = json.loads(Path('configs/confirmation.json').read_text())
    for family in cfg['families']:
        a = make_confirmation_environment(cfg,family,.1,.5,2000,'single')
        b = make_confirmation_environment(cfg,family,.1,.5,2000,'repeated')
        np.testing.assert_array_equal(a.noise,b.noise)
        np.testing.assert_array_equal(a.changed,b.changed)
        np.testing.assert_array_equal(a.means[:30000],b.means[:30000])
        np.testing.assert_array_equal(a.means[:,~a.changed],b.means[:,~b.changed])
        np.testing.assert_allclose(a.budgets[a.changed],.5)
        np.testing.assert_allclose(b.budgets[b.changed],2.5)


def test_recovery_stops_at_next_change():
    means = np.ones((8,2))
    actions = np.zeros(8,dtype=np.int64)
    estimates = np.ones(8)
    changed = np.array([True,False])
    a = event_recovery(estimates,actions,means,changed,0,2,1.)
    assert np.isnan(a[0]) and np.isnan(a[1])
    b = event_recovery(estimates,actions,means,changed,2,8,1.)
    assert b[0]==3 and np.isnan(b[1])


def test_recovery_requires_consecutive_accurate_visits():
    means = np.ones((8,2))
    actions = np.array([0,0,1,0,0,1,0,0],dtype=np.int64)
    estimates = np.array([1.,1.,1.,0.,1.,1.,1.,1.])
    delay = event_recovery(estimates,actions,means,np.ones(2,dtype=bool),0,8,1.)
    assert delay[0]==8 and np.isnan(delay[1])
