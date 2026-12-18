"""Integration tests for prior sampling and plotting."""

import numpy as np
import pandas as pd
import pymc as pm
import pytest
from matplotlib import pyplot as plt

import bambi as bmb


def test_poisson_prior_predictive_selection(binomial_dose_by_site):
    """Test prior predictive sampling respects variable selection and response support."""
    data = binomial_dose_by_site
    model = bmb.Model("successes ~ dose + site", data, family="poisson")
    model.build()

    prior = model.prior_predictive(draws=10, var_names=["successes", "dose"], random_seed=42)
    samples = prior["prior_predictive"]["successes"]

    # Only the requested coefficient is retained in the prior group.
    assert set(prior["prior"].data_vars) == {"dose"}
    assert prior["prior"]["dose"].dims == ("chain", "draw")

    # Response draws follow the support of the Poisson distribution.
    assert samples.dims == ("chain", "draw", "__obs__")
    assert samples.shape == (1, 10, len(data))
    assert np.issubdtype(samples.dtype, np.integer)
    assert (samples >= 0).all()
    np.testing.assert_array_equal(prior["observed_data"]["successes"], data["successes"])


def test_prior_predictive_intercept_only():
    """Requesting only the intercept uses the slopes without returning them."""
    data = pd.DataFrame({"x": [8, 10, 12], "y": [2, 3, 4]})
    priors = {name: bmb.Prior("Uniform", lower=1, upper=2) for name in ("Intercept", "x")}
    model = bmb.Model("y ~ x", data, priors=priors)
    model.build()

    prior = model.prior_predictive(draws=5, var_names="Intercept", random_seed=1234).prior

    assert set(prior.data_vars) == {"Intercept"}
    # The centered intercept is positive, but subtracting 10 times the slope makes it negative.
    assert (prior["Intercept"] < 0).all()


def test_multivariate_intercept_scale():
    """Each logit gets its own adjustment for a multivariate intercept prior."""
    data = pd.DataFrame({"x": [2, 3, 4, 5, 6, 7], "y": ["a", "b", "c"] * 2})
    prior = bmb.Prior("MvNormal", mu=np.zeros(2), cov=np.eye(2))
    model = bmb.Model("y ~ x", data, family="categorical", priors={"Intercept": prior})
    model.set_alias({"Intercept": "baseline", "x": "slope"})
    model.build()

    draws = model.prior_predictive(draws=5, random_seed=1234).prior

    logits = draws["baseline"].values[..., None, :] + (
        data["x"].to_numpy()[:, None] * draws["slope"].values[..., None, :]
    )
    probabilities = draws["p"].values
    np.testing.assert_allclose(np.log(probabilities[..., 1:] / probabilities[..., :1]), logits)


def test_plot_priors_requires_built_model():
    """Test plotting priors requires a built model."""
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)

    with pytest.raises(ValueError, match="Model is not built yet"):
        model.plot_priors()


@pytest.mark.parametrize("term", ["x", "Intercept"])
def test_plot_priors_selects_requested_term(term):
    """Test prior plots include only the requested term."""
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)
    model.build()

    existing_figures = set(plt.get_fignums())
    try:
        collection = model.plot_priors(var_names=term, draws=10, random_seed=42)
        assert set(collection.viz["plot"].data_vars) == {term}
    finally:
        # Close only figures created by this test.
        for number in set(plt.get_fignums()) - existing_figures:
            plt.close(number)


def test_plot_priors_with_r2d2_on_one_column():
    """Test prior plots work for an R2D2 prior on one column, which has no constant weight."""
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data, priors={bmb.Block("common"): bmb.R2D2()})
    model.build()

    existing_figures = set(plt.get_fignums())
    try:
        collection = model.plot_priors(random_seed=42)
        assert {"R2", "x"} < set(collection.viz["plot"].data_vars)
    finally:
        # Close only figures created by this test.
        for number in set(plt.get_fignums()) - existing_figures:
            plt.close(number)


@pytest.mark.parametrize(
    "priors",
    [
        {"Intercept": bmb.Prior("Normal", mu=0, sigma=2)},
        {"Intercept": bmb.Prior("Uniform", lower=1, upper=2)},
        {"Intercept": bmb.Prior("HalfStudentT", nu=4, sigma=2)},
        {
            "upper": bmb.Prior("LogNormal", mu=0, sigma=1),
            "Intercept": bmb.Prior("Uniform", lower=0, upper=bmb.Param("upper")),
        },
    ],
    ids=["normal", "bounded", "positive", "random-upper-bound"],
)
def test_centered_intercept_sampling_coordinates(priors):
    """The log density and gradient match an explicitly centered PyMC model."""
    data = pd.DataFrame({"x": [8.0, 10.0, 12.0], "y": [1.0, 2.0, 1.5]})
    priors = {**priors, "x": bmb.Prior("Normal", mu=0, sigma=1), "sigma": 1}
    model = bmb.Model("y ~ x", data, priors=priors)
    model.build()
    actual = model.backend.model
    with pm.Model() as expected:
        prior = priors["Intercept"]
        args = prior.args.copy()
        if "upper" in priors:
            args["upper"] = pm.LogNormal("upper", mu=0, sigma=1)
        slope = pm.Normal("x")
        intercept = getattr(pm, prior.name)("Intercept", **args)
        mu = intercept + slope * (data.x.to_numpy() - data.x.mean())
        pm.Normal("y", mu, 1, observed=data.y.to_numpy())

    # Compare at a nonzero slope so the shift matters.
    points = []
    for graph in (actual, expected):
        point = graph.initial_point()
        point["x"] = np.array(0.3)
        point[graph.rvs_to_values[graph["Intercept"]].name] = np.array(0.2)
        points.append(point)

    np.testing.assert_allclose(actual.compile_logp()(points[0]), expected.compile_logp()(points[1]))
    np.testing.assert_allclose(
        actual.compile_dlogp()(points[0]), expected.compile_dlogp()(points[1])
    )


def test_custom_intercept_prior():
    """A user-defined mixture prior applies to the centered intercept."""

    def mixture(name, dims):
        components = pm.Uniform.dist(lower=[1, 3], upper=[2, 4])
        return pm.Mixture(name, w=[0.5, 0.5], comp_dists=components, dims=dims)

    data = pd.DataFrame({"x": [8, 10, 12], "y": [1, 2, 3]})
    model = bmb.Model("y ~ x", data, priors={"Intercept": bmb.Prior("Mixture", dist=mixture)})
    model.build()

    draws = model.prior_predictive(draws=10, random_seed=42).prior

    centered = draws["Intercept"] + data.x.mean() * draws["x"]
    assert (((centered > 1) & (centered < 2)) | ((centered > 3) & (centered < 4))).all()
