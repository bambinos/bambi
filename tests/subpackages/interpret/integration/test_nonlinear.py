from functools import partial

import numpy as np
import pandas as pd
import pymc as pm
import pytest
from matplotlib.figure import Figure
from scipy.special import expit

import bambi as bmb
from bambi.families.types import DimType, ParamSpec
from bambi.interpret import (
    comparisons,
    plot_comparisons,
    plot_predictions,
    plot_slopes,
    predictions,
    slopes,
)


@pytest.mark.usefixtures("mock_pymc_sample")
def test_nonlinear_categorical_interpret(vector_counts):
    """Preserve total probability across nonlinear categorical predictions and effects."""
    model = bmb.Model(
        bmb.Formula("y ~ shared * x + rate", "rate ~ 0 + z", nlpars=("shared", "rate")),
        vector_counts,
        family="categorical",
    )
    idata = model.fit(draws=5, chains=2, random_seed=105)
    conditional = {"x": [-0.2, 0.3], "z": [0.1]}
    result = predictions(model, idata, conditional=conditional, target="p").summary
    assert len(result) == 6
    assert set(result.y_dim) == {"middle", "first", "last"}
    np.testing.assert_allclose(result.groupby("x").estimate.sum(), 1)
    for function, kwargs in (
        (comparisons, {"contrast": {"x": [-0.2, 0.3]}}),
        (slopes, {"wrt": "x"}),
    ):
        result = function(model, idata, conditional={"z": [0.1]}, target="p", **kwargs).summary
        assert set(result.y_dim) == {"middle", "first", "last"}
        np.testing.assert_allclose(result.estimate.sum(), 0, atol=1e-8)


@pytest.mark.usefixtures("mock_pymc_sample")
@pytest.mark.parametrize("family", ["multinomial", "dirichlet_multinomial"])
def test_nonlinear_count_interpret(family, vector_counts):
    """Match per-category summaries to nonlinear count-model predictions."""
    model = bmb.Model(
        bmb.Formula(
            "counts(c1, c2, c3, n=n) ~ shared * x + rate",
            "rate ~ 0 + z",
            nlpars=("shared", "rate"),
        ),
        vector_counts,
        family=family,
    )
    idata = model.fit(draws=5, chains=2, random_seed=107)
    conditional = {"x": [-0.2, 0.3], "z": [0.1], "n": [4]}
    summary = predictions(
        model, idata, conditional=conditional, target=model.family.likelihood.parent
    ).summary
    assert len(summary) == 6
    assert set(summary.c1_c2_c3_dim) == {"c1", "c2", "c3"}
    data = pd.DataFrame({"x": [-0.2, 0.3], "z": [0.1, 0.1], "n": [4, 4]})
    result = model.predict(idata, data=data, inplace=False)
    expected = result.predictions[model.family.likelihood.parent].mean(("chain", "draw"))
    actual = summary.pivot(index="x", columns="c1_c2_c3_dim", values="estimate")
    np.testing.assert_allclose(actual[["c1", "c2", "c3"]], expected)


@pytest.mark.parametrize(
    "function, kwargs",
    [
        (predictions, {"conditional": {"x": [0.0, 1.0], "z": [-1.0, 1.0]}}),
        (comparisons, {"contrast": {"x": [0.0, 1.0]}, "conditional": "z"}),
        (slopes, {"wrt": {"x": 1.0}, "conditional": "z", "eps": 1e-6}),
    ],
)
def test_effects(nonlinear_interpret_fixture, function, kwargs):
    """Recover predictions, contrasts, and slopes of a known nonlinear response."""
    model, idata = nonlinear_interpret_fixture

    summary = function(model, idata, **kwargs).summary
    if function is predictions:
        expected = 1.0 + 0.4 * summary.z + 2.0 * np.exp(-summary.x)
        assert len(summary) == 4
    elif function is comparisons:
        expected = 2.0 * (np.exp(-1.0) - 1.0)
    else:
        expected = -2.0 * np.exp(-1.0)
    np.testing.assert_allclose(summary.estimate, expected, rtol=1e-6)
    for column in summary.filter(regex="^(lower_|upper_)"):
        np.testing.assert_allclose(summary[column], expected, rtol=1e-6)


def test_predictions_with_proportion_response(mock_pymc_sample):
    """Predict decreasing success probabilities as putt distance increases."""
    size = 4
    data = pd.DataFrame(
        {
            "distance": [2.0, 3.0, 4.0, 5.0],
            "attempts": [1443, 694, 455, 353],
            "successes": [1346, 577, 337, 208],
            "ball_radius": np.repeat((1.68 / 2) / 12, size),
            "hole_radius": np.repeat((4.25 / 2) / 12, size),
        }
    )
    formula = bmb.Formula(
        "prop(successes, attempts) ~ "
        "2 * normal_cdf("
        "asin((hole_radius - ball_radius) / distance) / sigma_angle"
        ") - 1",
        nlpars=("sigma_angle",),
    )
    model = bmb.Model(
        formula,
        data,
        family="binomial",
        link="identity",
        priors={
            "sigma_angle": bmb.Prior("HalfNormal", sigma=0.5),
        },
    )
    idata = model.fit(draws=4, chains=2)

    result = predictions(model, idata, conditional={"distance": [2.0, 5.0, 10.0]})

    assert result.summary["distance"].tolist() == [2.0, 5.0, 10.0]
    assert result.summary["estimate"].is_monotonic_decreasing


@pytest.mark.parametrize(
    "function, kwargs",
    [
        (plot_predictions, {"conditional": "x"}),
        (plot_comparisons, {"contrast": "x", "conditional": "z"}),
        (plot_slopes, {"wrt": "x", "conditional": "z"}),
    ],
)
def test_plots(nonlinear_interpret_fixture, function, kwargs):
    """Render each effect for a nonlinear model."""
    model, idata = nonlinear_interpret_fixture

    result = function(model, idata, **kwargs)

    assert isinstance(result, Figure)


def test_ordinal_category_probabilities_and_slopes(vector_counts, mock_pymc_sample):
    """Summarize cumulative probabilities and their derivatives by response level."""
    model = bmb.Model(
        bmb.Formula("y ~ slope*x", nlpars=("slope",)),
        vector_counts,
        family="cumulative",
        priors={"slope": 0.4},
    )
    idata = model.fit(draws=4, chains=1, random_seed=42)
    idata.posterior["threshold"].values[...] = [-1, 1]
    x = 0.2
    levels = vector_counts["y"].cat.categories
    cdf = expit(np.array([-1, 1]) - 0.4 * x)

    probs = predictions(model, idata, conditional={"x": [x]}, target="p", prob=None).summary
    derivatives = slopes(
        model, idata, wrt={"x": x}, average_by="all", eps=1e-6, target="p", prob=None
    ).summary

    # Differencing the cumulative probabilities gives each category's mass and slope.
    np.testing.assert_allclose(
        probs.set_index("y_dim").loc[levels, "estimate"], np.diff([0, *cdf, 1])
    )
    dcdf = -0.4 * cdf * (1 - cdf)
    np.testing.assert_allclose(
        derivatives.set_index("y_dim").loc[levels, "estimate"], np.diff([0, *dcdf, 0]), atol=1e-7
    )


def test_competing_risks_summary_keeps_cause_labels(competing_risks_data, mock_pymc_sample):
    """Report the aliased mean for each competing cause at the requested covariates."""
    model = bmb.Model(
        bmb.Formula("risks(time, status, cause) ~ 0 + nl(rate*x) + z", nlpars=("rate",)),
        competing_risks_data,
        family="exponential",
        priors={"rate": 0.25},
        center_predictors=False,
    )
    model.set_alias({"mu": {"mu": "event_rate"}})
    idata = model.fit(draws=4, chains=1, random_seed=42)
    idata.posterior["z"].values[...] = [0.3, -0.2]

    summary = predictions(
        model, idata, conditional={"x": [0.2], "z": [0.1]}, target="mu", prob=None
    ).summary

    by_cause = summary.set_index("cause_dim").estimate.sort_index()
    assert by_cause.index.tolist() == ["cause_a", "cause_b"]
    np.testing.assert_allclose(by_cause, np.exp([0.08, 0.03]))


def test_numeric_vector_summary_keeps_response_components(vector_counts, mock_pymc_sample):
    """Summarize a nonlinear vector mean by predictor value and component."""

    class VectorNormal(bmb.Family):
        RESPONSE_NDIM = 1
        PARAMETERS = {"mu": ParamSpec(links=["identity"], ndim=1, coefs_dim=DimType.RESPONSE)}

    likelihood = bmb.Likelihood(
        "VectorNormal", params=["mu"], parent="mu", dist=partial(pm.MvNormal, cov=np.eye(2))
    )
    model = bmb.Model(
        bmb.Formula("c(c1, c2) ~ 0 + nl(rate*x) + z", nlpars=("rate",)),
        vector_counts,
        family=VectorNormal("vector_normal", likelihood, "identity"),
        priors={"rate": 0.3},
        center_predictors=False,
    )
    model.set_alias({"mu": {"mu": "mean"}, "c1_c2": "outcome"})
    idata = model.fit(draws=4, chains=1, random_seed=42)
    idata.posterior["z"].values[...] = [-0.15, 0.2]

    summary = predictions(
        model, idata, conditional={"x": [-0.2, 0.3], "z": [0.1]}, target="mu", prob=None
    ).summary

    means = summary.pivot(index="x", columns="c1_c2_dim", values="estimate")
    assert means.columns.tolist() == [0, 1]
    np.testing.assert_allclose(means, [[-0.075, -0.04], [0.075, 0.11]])
