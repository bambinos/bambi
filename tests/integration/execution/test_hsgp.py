import numpy as np
import pandas as pd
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


def test_multiple_hsgp_and_by(data_1d_multiple_groups, mock_pymc_sample):
    rng = np.random.default_rng(1234)
    df = data_1d_multiple_groups.copy()
    df["fac2"] = rng.choice(["a", "b", "c"], size=df.shape[0])

    formula = "y ~ 1 + x0 + hsgp(x1, by=fac, m=10, c=2) + hsgp(x1, by=fac2, m=10, c=2)"
    model = bmb.Model(formula=formula, data=df, categorical=["fac"])
    model.build()
    assert_ip_dlogp(model)
    idata = model.fit(tune=400, draws=200, chains=2, target_accept=0.9)

    bmb.interpret.plot_predictions(
        model,
        idata,
        conditional="x1",
        subplot_kwargs={"main": "x1", "group": "fac2", "panel": "fac2"},
    )

    bmb.interpret.plot_predictions(
        model,
        idata,
        conditional={"x1": np.linspace(0, 1, num=100), "fac2": ["a", "b", "c"]},
        subplot_kwargs={"main": "x1", "group": "fac2", "panel": "fac2"},
    )
