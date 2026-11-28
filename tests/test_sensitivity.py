import json
from pathlib import Path
import numpy as np
import pytest
from bandits.sensitivity import make_sensitivity_environment


@pytest.mark.parametrize('rho', [.05, .25, 1.])
@pytest.mark.parametrize('family', ['repeated_close', 'repeated_wide'])
def test_repeated_budget_and_switches(family, rho):
    cfg = json.loads(Path('configs/sensitivity.json').read_text())
    env = make_sensitivity_environment(cfg, family, rho, .5, 100)
    assert env.changed.sum() == round(20*rho)
    np.testing.assert_allclose(env.budgets[env.changed], 2.5)
    np.testing.assert_array_equal(env.budgets[~env.changed], 0.)
    for t in [25000, 30000, 35000, 40000, 45000]:
        assert env.means[t].argmax() != env.means[t-1].argmax()
    other = make_sensitivity_environment(cfg, family, rho, 1., 100)
    np.testing.assert_array_equal(env.noise, other.noise)
