from bambi.terms import HSGPTerm
import numpy as np
import pandas as pd
import pymc as pm
from tests.helpers import assert_ip_dlogp
import bambi as bmb


def test_minimal_1d_predicts(data_1d_single_group, mock_pymc_sample):
    model = bmb.Model("y ~ 0 + hsgp(x, c=1.5, m=10)", data_1d_single_group)
    model.build()
    assert_ip_dlogp(model)
    idata = model.fit(tune=500, draws=500, chains=2, random_seed=1234)

    new_data = pd.DataFrame({"x": np.linspace(0, 5, num=10)})

    # Mean: In-sample
    new_idata = model.predict(idata, inplace=False)
    assert new_idata.posterior["mu"].dims == ("chain", "draw", "__obs__")
    assert new_idata.posterior["mu"].to_numpy().shape == (2, 500, 100)
    assert new_idata.posterior["hsgp(x, c=1.5, m=10)"].dims == (
        "chain",
        "draw",
        "__obs__",
    )
    assert new_idata.posterior["hsgp(x, c=1.5, m=10)"].to_numpy().shape == (2, 500, 100)

    # Mean: Out-of-sample
    new_idata = model.predict(idata, data=new_data, inplace=False)
    assert new_idata.predictions["mu"].dims == ("chain", "draw", "__obs__")
    assert new_idata.predictions["mu"].to_numpy().shape == (2, 500, 10)

    # Posterior predictive: In-sample
    new_idata = model.predict(idata, kind="response", inplace=False)
    assert new_idata.posterior_predictive["y"].dims == ("chain", "draw", "__obs__")
    assert new_idata.posterior_predictive["y"].to_numpy().shape == (2, 500, 100)

    # Predictions: Out-of-sample
    new_idata = model.predict(idata, data=new_data, kind="response", inplace=False)
    assert new_idata.predictions["y"].dims == ("chain", "draw", "__obs__")
    assert new_idata.predictions["y"].to_numpy().shape == (2, 500, 10)


def test_hsgp_contributes_to_conditional_parameter(data_1d_single_group):
    model = bmb.Model("y ~ 0 + hsgp(x, c=1.5, m=10)", data_1d_single_group)
    model.build()
    term = model.parameters["mu"].hsgp_terms["hsgp(x, c=1.5, m=10)"]
    assert isinstance(term, HSGPTerm)

    np.testing.assert_allclose(model.backend.model[f"{term.label}_data"].get_value(), term.data)

    mu, contribution = pm.draw(
        [model.backend.model["mu"], model.backend.model["hsgp(x, c=1.5, m=10)"]]
    )

    np.testing.assert_allclose(mu, contribution)


def test_fixed_covariance_parameters_2d_by_groups(data_2d_multiple_groups):
    term = "hsgp(x, y, by=group, c=1.5, m=10, share_cov=False)"
    priors = {term: {"sigma": 1.5, "ell": 2.0}}
    model = bmb.Model(f"outcome ~ 0 + {term}", data_2d_multiple_groups, priors=priors)

    model.build()
    assert_ip_dlogp(model)
