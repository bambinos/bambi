import numpy as np
import pandas as pd
import pytest
import xarray as xr

import bambi as bmb
from bambi import interpret


@pytest.fixture
def lognormal(mock_pymc_sample):
    data = pd.DataFrame({"x": [0.0, 1.0, 0.0, 1.0], "y": [1.0, 2.0, 3.0, 4.0]})
    model = bmb.Model(bmb.Formula("y ~ 1", "sigma ~ 0 + x"), data, family="lognormal")
    model.set_alias({"mu": {"mu": "location"}, "sigma": {"sigma": "scale"}, "y": "time"})
    idata = model.fit(chains=2, draws=10, random_seed=42).copy(deep=True)
    idata.posterior["Intercept"].values[...] = 0
    idata.posterior["sigma_x"].values[...] = np.log(0.5)
    return model, idata


def test_link_average_with_alias(lognormal):
    """Use the log link of sigma and keep the alias in the original prediction draws."""
    model, idata = lognormal

    result = interpret.predictions(
        model, idata, target="sigma", average_by="all", average_scale="link"
    )

    assert result.summary.estimate.item() == pytest.approx(np.sqrt(0.5))
    np.testing.assert_allclose(result.draws.predictions["scale"][0, 0], [1.0, 0.5, 1.0, 0.5])


def test_default_mean_and_variance(lognormal, mocker):
    """Compute both response moments in one prediction and preserve the input draws."""
    model, idata = lognormal
    original = idata.copy(deep=True)
    predict = mocker.spy(model, "predict")
    grid = {"x": [0.0, 1.0]}

    result = interpret.predictions(model, idata, conditional=grid)

    predict.assert_called_once()
    xr.testing.assert_identical(idata, original)
    moments = result.draws.moments
    assert set(moments.data_vars) == {"mean", "variance"}
    sigma2 = np.array([1.0, 0.25])
    np.testing.assert_allclose(result.summary.estimate, np.exp(sigma2 / 2))
    np.testing.assert_allclose(moments["mean"][0, 0], np.exp(sigma2 / 2))
    np.testing.assert_allclose(moments["variance"][0, 0], np.expm1(sigma2) * np.exp(sigma2))


@pytest.mark.parametrize(
    "target, expected",
    [
        ("mu", [0, 0]),
        ("sigma", [1, 0.5]),
        ("mean", np.exp([0.5, 0.125])),
        ("variance", np.expm1([1.0, 0.25]) * np.exp([1.0, 0.25])),
    ],
)
def test_lognormal_targets(lognormal, target, expected):
    """Distinguish aliased parameters from response moments in summaries and plots."""
    model, idata = lognormal
    grid = {"x": [0.0, 1.0]}

    result = interpret.predictions(model, idata, conditional=grid, target=target)
    figure = interpret.plot_predictions(model, idata, conditional=grid, target=target)

    np.testing.assert_allclose(result.summary.estimate, expected)
    np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), result.summary.estimate)


@pytest.mark.parametrize("sigma", [None, 2.0])
def test_shared_variance(mock_pymc_sample, sigma):
    """Expand a common Gaussian variance over chains, draws and grid rows."""
    data = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [1.0, 3.0, 2.0]})
    priors = {"sigma": sigma} if sigma is not None else None
    model = bmb.Model("y ~ x", data, priors=priors)
    idata = model.fit(chains=2, draws=10, random_seed=42)
    expected = idata.posterior.get("sigma", sigma) ** 2
    grid = {"x": [0.0, 1.0, 2.0, 3.0]}

    result = interpret.predictions(model, idata, conditional=grid, target="variance")
    figure = interpret.plot_predictions(model, idata, conditional=grid, target="variance")
    scale = interpret.predictions(model, idata, conditional=grid, target="sigma")

    np.testing.assert_allclose(scale.summary.estimate, np.sqrt(expected).mean())
    variance = result.draws.moments["variance"]
    assert variance.dims == ("chain", "draw", "__obs__")
    assert variance.shape == (2, 10, 4)
    np.testing.assert_allclose(
        variance, np.broadcast_to(np.asarray(expected)[..., None], variance.shape)
    )
    np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), np.mean(expected))


def test_average_variance(lognormal):
    """Average conditional variances within each draw even when the means differ."""
    model, idata = lognormal
    idata.posterior["sigma_x"].values[...] = np.linspace(-1, 0, 10)
    sigma2 = np.exp(2 * idata.posterior["sigma_x"].values)
    averaged = (np.expm1(1) * np.e + np.expm1(sigma2) * np.exp(sigma2)) / 2

    result = interpret.predictions(
        model, idata, target="variance", average_by="all", prob=0.8, use_hdi=False
    )

    np.testing.assert_allclose(
        result.summary.iloc[0], [averaged.mean(), *np.quantile(averaged, [0.1, 0.9])]
    )


def test_comparisons_of_moments(lognormal):
    """Transform contrasts of the selected moment after comparing paired rows."""
    model, idata = lognormal
    contrast = {"x": [0.0, 1.0]}

    means = interpret.comparisons(model, idata, contrast, transforms={"time": np.square})
    variances = interpret.comparisons(model, idata, contrast, target="variance", comparison="ratio")

    np.testing.assert_allclose(means.summary.estimate, (np.exp(0.125) - np.exp(0.5)) ** 2)
    expected = np.expm1(0.25) * np.exp(0.25) / (np.expm1(1) * np.e)
    np.testing.assert_allclose(variances.summary.estimate, expected)


def test_slopes_of_moments(lognormal):
    """Differentiate the transformed response moment when only the scale varies."""
    model, idata = lognormal
    wrt = {"x": 0.0}

    means = interpret.slopes(model, idata, wrt, transforms={"time": np.log}, eps=1e-6)
    variances = interpret.slopes(model, idata, wrt, target="variance", eps=1e-6)

    np.testing.assert_allclose(means.summary.estimate, np.log(0.5), rtol=1e-5)
    expected = 2 * np.log(0.5) * (2 * np.exp(2) - np.e)
    np.testing.assert_allclose(variances.summary.estimate, expected, rtol=1e-5)


def test_unavailable_moments(food_choice):
    """Propagate the family error when a categorical response has no scalar moments."""
    model, idata = food_choice

    with pytest.raises(NotImplementedError, match="categorical"):
        interpret.predictions(model, idata)


@pytest.mark.parametrize(
    "effect, plot_effect, kwargs",
    [
        (interpret.comparisons, interpret.plot_comparisons, {"wrt": {"hp": [100, 150]}}),
        (interpret.slopes, interpret.plot_slopes, {"wrt": "hp"}),
    ],
)
def test_constant_variance_effects(mtcars_fixture, effect, plot_effect, kwargs):
    """Show zero change in a constant variance for both comparisons and slopes."""
    model, idata = mtcars_fixture
    grid = {"drat": [3.0, 4.0]}

    result = effect(model, idata, conditional=grid, target="variance", **kwargs)
    figure = plot_effect(model, idata, conditional=grid, target="variance", **kwargs)

    np.testing.assert_allclose(result.summary.estimate, 0)
    np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), result.summary.estimate)


def test_response_named_variance(mock_pymc_sample):
    """Disambiguate a response named `variance` with an alias."""
    data = pd.DataFrame({"x": [0.0, 1.0, 2.0], "variance": [1.0, 3.0, 2.0]})
    model = bmb.Model("variance ~ x", data, priors={"sigma": 2})
    idata = model.fit(chains=2, draws=10, random_seed=42)

    result = interpret.predictions(model, idata, target="variance")
    np.testing.assert_allclose(result.summary.estimate, 4)

    model.set_alias({"variance": "outcome"})
    model.build()
    predictive = interpret.predictions(model, idata, target="outcome")

    assert "outcome" in predictive.draws.predictions
