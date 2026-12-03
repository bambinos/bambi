import numpy as np
import pandas as pd

import bambi as bmb


def test_r2_fitted_bernoulli_adds_missing_parameter(mock_pymc_sample):
    rng = np.random.default_rng(1061)
    x = rng.normal(size=20)
    data = pd.DataFrame({"x": x, "binary": rng.binomial(1, 1 / (1 + np.exp(-1.5 * x)))})
    model = bmb.Model("binary ~ x", data, family="bernoulli")
    idata = model.fit(tune=100, draws=100, chains=1, random_seed=1061, progressbar=False)
    assert set(idata.posterior) == {"Intercept", "Intercept_centered", "x"}

    summary = model.r2_score(idata)
    r2_draws = model.r2_score(idata, summary=False)

    # R² computes and stores the missing response parameter.
    assert set(idata.posterior) == {"Intercept", "Intercept_centered", "x", "p"}
    assert r2_draws.shape == (100,)
    assert np.all((0 <= r2_draws) & (r2_draws <= 1))
    assert 0 < summary[0] < 1
