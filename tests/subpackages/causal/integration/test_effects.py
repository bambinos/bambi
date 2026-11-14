"""Integration tests for posterior g-computation in bambi.causal."""

import warnings
from collections import UserDict

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import bambi as bmb
from bambi.causal import (
    CausalResult,
    ate,
    att,
    atu,
    dose_response,
    plot_effects,
    standardized_means,
)
from bambi.utils import as_dataset


@pytest.fixture
def reference():
    return pd.DataFrame({"t": [0, 0, 1, 1], "z": [0, 0, 1, 1], "y": [1, 2, 3, 4]})


def posterior(**coefficients):
    """Use fixed posterior coefficients with nondefault chain and draw coordinates."""
    coords = {"chain": [11, 23], "draw": [2, 5, 9]}
    draws = {
        name: (("chain", "draw"), np.broadcast_to(value, (2, 3)))
        for name, value in coefficients.items()
    }
    return xr.DataTree.from_dict({"posterior": xr.Dataset(draws, coords=coords)})


def effects(result):
    assert isinstance(result, CausalResult)
    draws = as_dataset(result.draws["effects"])["estimate"]
    assert draws.dims == ("chain", "draw", "__obs__")
    assert draws.sizes["__obs__"] == len(result.summary)
    return draws.values


def assert_draws(result, expected):
    actual = effects(result)
    target = np.broadcast_to(np.asarray(expected), actual.shape)
    np.testing.assert_allclose(actual, target, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result.summary["estimate"], actual.mean(axis=(0, 1)))


def linear_case(reference, theta=1.0):
    model = bmb.Model("y ~ t * z", reference, priors={"sigma": 1}, center_predictors=False)
    model.build()
    idata = posterior(Intercept=1.0, z=1.0, t=theta, **{"t:z": 3 * theta})
    return model, idata


@pytest.mark.parametrize(
    "function,kwargs,expected",
    [
        (ate, {}, [2.5]),
        (ate, {"by": {"z": [1, 0]}}, [4, 1]),
        (ate, {"by": "z"}, [1, 4]),
        (att, {}, [4]),
        (atu, {}, [1]),
        (dose_response, {"values": [0, 1, 3]}, [1.5, 4, 9]),
        (standardized_means, {}, [1.5, 4]),
    ],
)
def test_public_estimands(reference, function, kwargs, expected):
    """Recover the population means or contrasts implied by the outcome model."""
    model, idata = linear_case(reference)

    result = function(model, idata, "t", **kwargs)

    assert_draws(result, expected)
    assert result.metadata["estimand"] == result.summary["estimand"].iat[0]
    assert result.metadata["comparison"] == result.summary["comparison"].iat[0]


def test_model_defaults_match_explicit_arguments(reference):
    """Use the training rows and the observed binary levels by default."""
    model, idata = linear_case(reference)
    default = ate(model, idata, "t")
    explicit = ate(model, idata, "t", data=model.data, values=[0, 1])
    for node in ("effects", "standardized"):
        xr.testing.assert_identical(
            as_dataset(default.draws[node]), as_dataset(explicit.draws[node])
        )
    pd.testing.assert_frame_equal(default.summary, explicit.summary)
    assert default.metadata == explicit.metadata


def test_nonbinary_treatment_requires_values(reference):
    """Require explicit intervention values for treatments with more than two levels."""
    frame = reference.assign(t=[0.0, 0.5, 1.0, 2.0])
    model, idata = linear_case(frame)
    with pytest.raises(ValueError, match="exactly two observed levels"):
        ate(model, idata, "t")


def test_dose_response_requires_numeric_treatment(reference):
    """Reject a categorical treatment for a dose-response curve."""
    categorical = reference.assign(t=pd.Categorical(["a", "b", "a", "b"]))
    categorical_model = bmb.Model("y ~ t + z", categorical)

    with pytest.raises(ValueError, match="numeric treatment"):
        dose_response(categorical_model, posterior(), "t", values=[0, 1])


@pytest.mark.parametrize("estimand,multiplier", [(ate, 2.5), (att, 4), (atu, 1)])
def test_population_effects_are_paired_draws(reference, estimand, multiplier):
    """Pair both interventions within each chain and draw."""
    theta = np.array([[0.8, 1, 1.2], [1.4, 1.6, 1.8]])
    model, idata = linear_case(reference, theta)
    result = estimand(model, idata, "t", data=reference)
    assert_draws(result, theta[..., None] * multiplier)
    np.testing.assert_array_equal(result.draws["effects"].coords["chain"], [11, 23])
    np.testing.assert_array_equal(result.draws["effects"].coords["draw"], [2, 5, 9])


def test_ate_matches_interpret_comparisons_on_model_data(reference):
    """Match the Gaussian difference averaged over the training population."""
    model, idata = linear_case(reference, theta=np.arange(6).reshape(2, 3))
    idata["data"] = xr.Dataset.from_dataframe(reference.rename_axis("__obs__"))
    contrast = bmb.interpret.comparisons(model, idata, {"t": [0, 1]}, average_by="all")

    result = ate(model, idata, "t")

    np.testing.assert_allclose(result.summary["estimate"], contrast.summary["estimate"])
    assert_draws(result, contrast.draws.estimates["estimate"].values)


def test_weighted_reference_and_membership_weights_renormalize(reference):
    """Renormalize weights over the original treated or untreated cohort."""
    model, idata = linear_case(reference)
    weights = [3, 3, 1, 1]
    treated = [False, False, True, True]
    untreated = [True, True, False, False]

    weighted = ate(model, idata, "t", weights=weights)
    treated_effect = att(model, idata, "t", membership=treated, weights=weights)
    untreated_effect = atu(model, idata, "t", membership=untreated, weights=weights)

    assert_draws(weighted, 1.75)
    assert_draws(treated_effect, 4)
    assert_draws(untreated_effect, 1)


def test_metadata_describes_estimation_without_copying_reference_rows(reference):
    """Keep only the estimand and estimation settings for a weighted cohort."""
    model, idata = linear_case(reference)

    result = att(model, idata, "t", membership=[False, False, True, False], weights=[1, 2, 3, 4])

    assert result.metadata == {
        "method": "g_computation",
        "estimand": "att",
        "treatment": "t",
        "outcome": "y",
        "values": [0, 1],
        "comparison": "difference",
        "include_group_specific": True,
    }


def test_weights_follow_rows_within_each_stratum(reference):
    """Normalize positional weights separately for interleaved strata and each draw."""
    frame = reference.assign(site=["b", "a", "b", "a"])
    theta = np.arange(1, 7).reshape(2, 3)
    model, idata = linear_case(frame, theta)

    result = ate(model, idata, "t", data=frame, by="site", weights=[3, 0, 1, 2])

    assert result.summary.site.tolist() == ["b", "a"]
    assert_draws(result, theta[..., None] * [1.75, 4.0])


def test_large_weights_are_normalized_before_multiplication(reference):
    """Keep the posterior mean finite when the unscaled weighted sum would overflow."""
    model, idata = linear_case(reference)

    result = ate(model, idata, "t", weights=[0, 0, 1e308, 0])

    assert_draws(result, 4)


def test_standardized_mean_and_ordered_dose_response(reference):
    """Keep the requested dose order in the summary and standardized draws."""
    model, idata = linear_case(reference)
    assert_draws(standardized_means(model, idata, "t", data=reference, values=[1]), 4)
    result = dose_response(model, idata, "t", data=reference, values=[0, 1, 3])
    assert_draws(result, np.array([1.5, 4, 9]))
    assert result.summary["value"].tolist() == [0, 1, 3]
    assert set(result.summary["comparison"]) == {"mean"}
    standardized = as_dataset(result.draws["standardized"])["mean"]
    assert standardized.dims == ("chain", "draw", "intervention", "stratum")
    np.testing.assert_allclose(standardized.values[..., 0], np.broadcast_to([1.5, 4, 9], (2, 3, 3)))


def test_dose_reference_need_not_be_in_grid(reference):
    """Compare every requested dose with a separate reference dose."""
    model, idata = linear_case(reference)
    result = dose_response(model, idata, "t", data=reference, values=[3, 0], reference_value=1)
    assert_draws(result, np.array([5, -2.5]))
    assert result.summary["reference"].tolist() == [1, 1]
    assert result.summary["value"].tolist() == [3, 0]


@pytest.mark.parametrize("by", ["z", ("z",), UserDict({"z": (0, 1)})])
def test_group_effects_match_across_by_specifications(reference, by):
    """Report the same group effects and labels for column names and explicit levels."""
    model, idata = linear_case(reference)

    result = ate(model, idata, "t", by=by)

    assert result.metadata["estimand"] == "gate"
    assert result.summary["estimand"].tolist() == ["gate", "gate"]
    assert result.summary["z"].tolist() == [0, 1]
    assert result.summary["n_reference"].tolist() == [2, 2]
    assert_draws(result, [1, 4])


def test_selected_groups_preserve_associated_adjustment_distribution(reference):
    """Preserve the association between the stratum and the other covariates."""
    frame = reference.assign(w=[1, 3, 8, 12])
    model = bmb.Model("y ~ 0 + t:w + z", frame, priors={"sigma": 1})
    model.build()
    idata = posterior(z=0.0, **{"t:w": 1.0})

    result = ate(model, idata, "t", data=frame, by={"z": [0, 1]})

    assert dict(zip(result.summary.z, effects(result).mean(axis=(0, 1)))) == {0: 2, 1: 10}


def test_requested_combinations_preserve_order(reference):
    """Compute each requested combination over its observed reference rows."""
    frame = reference.assign(site=["b", "a", "b", "a"])
    model, idata = linear_case(frame)

    result = ate(model, idata, "t", by={"site": ["a"], "z": [1, 0]})

    assert result.summary["site"].tolist() == ["a", "a"]
    assert result.summary["z"].tolist() == [1, 0]
    assert_draws(result, [4, 1])

    with pytest.raises(ValueError, match="No reference rows.*99"):
        ate(model, idata, "t", by={"z": [0, 99]})


def test_gate_keeps_first_observed_order_for_multiple_grouping_columns(reference):
    """Use the first occurrence of each combination to order the strata."""
    frame = reference.assign(site=["b", "a", "b", "a"])
    model, idata = linear_case(frame)

    result = ate(model, idata, "t", by=["site", "z"], data=frame)

    assert list(result.summary[["site", "z"]].itertuples(index=False, name=None)) == [
        ("b", 0),
        ("a", 0),
        ("b", 1),
        ("a", 1),
    ]
    assert_draws(result, [1, 1, 4, 4])


def test_gate_aggregates_original_groups_and_retains_order(reference):
    """Report observed groups in order and recover the pooled effect."""
    frame = reference.iloc[[2, 0, 3, 1]].copy()
    model, idata = linear_case(frame)
    result = ate(model, idata, "t", data=frame, by="z")
    assert result.summary.z.tolist() == [1, 0]
    assert_draws(result, np.array([4, 1]))
    pooled = np.average(effects(result), axis=-1, weights=result.summary.n_reference)
    np.testing.assert_allclose(pooled, 2.5)


def binary_case(reference):
    frame = reference.assign(y=[0, 1, 0, 1])
    model = bmb.Model("y ~ t + z", frame, family="bernoulli", center_predictors=False)
    model.build()
    # Baseline risks of 0.1 and 0.8 with a treatment odds ratio of 2.
    idata = posterior(Intercept=-np.log(9), z=np.log(36), t=np.log(2))
    return model, idata, frame


@pytest.mark.parametrize(
    "comparison,expected",
    [
        ("difference", 53 / 99 - 9 / 20),
        ("risk_ratio", 1060 / 891),
        ("odds_ratio", 583 / 414),
    ],
)
def test_binary_marginal_scales_are_not_unit_ratio_averages(reference, comparison, expected):
    """Form marginal ratios from standardized event probabilities."""
    model, idata, frame = binary_case(reference)
    result = ate(model, idata, "t", data=frame, comparison=comparison)
    assert_draws(result, expected)
    if comparison == "risk_ratio":
        assert not np.isclose(expected, np.mean([20 / 11, 10 / 9]))
    if comparison == "odds_ratio":
        assert not np.isclose(expected, 2)


@pytest.mark.parametrize(
    "comparison, operation", [("risk_ratio", "ratio"), ("odds_ratio", "odds_ratio")]
)
def test_marginal_ratios_match_interpret(reference, comparison, operation):
    """Match ratios of average risks or their odds within each posterior draw."""
    model, idata, _ = binary_case(reference)
    idata.posterior["t"] = idata.posterior["t"] * np.arange(1, 4)
    idata["data"] = xr.Dataset.from_dataframe(model.data.rename_axis("__obs__"))
    contrast = bmb.interpret.comparisons(
        model, idata, wrt={"t": [0, 1]}, average_by="all", average_first=True, comparison=operation
    )

    result = ate(model, idata, "t", comparison=comparison)

    assert_draws(result, contrast.draws.estimates["estimate"].values)


@pytest.mark.parametrize(
    "categories,values",
    [([0, 1], [1, 0, 0, 1]), ([False, True], [True, False, False, True])],
)
def test_categorical_bernoulli_nonstring_event_labels(reference, categories, values):
    """Use the fitted probability for numeric and boolean category labels."""
    frame = reference.assign(y=pd.Categorical(values, categories=categories))
    model = bmb.Model("y ~ t + z", frame, family="bernoulli")
    model.build()
    idata = posterior(Intercept=-np.log(3), t=0.0, z=0.0)

    result = standardized_means(model, idata, "t")

    assert_draws(result, 0.25)


def test_bernoulli_event_selected_in_formula(reference):
    """Use the response label selected in the formula even when it sorts last."""
    frame = reference.assign(y=["yes", "no", "yes", "no"])
    model = bmb.Model("y['yes'] ~ t + z", frame, family="bernoulli")
    model.build()
    idata = posterior(Intercept=-np.log(3), t=0.0, z=0.0)

    result = standardized_means(model, idata, "t")

    assert_draws(result, 0.25)


@pytest.mark.parametrize("estimand,comparison", [(att, "risk_ratio"), (atu, "odds_ratio")])
def test_population_and_scale_are_independent(reference, estimand, comparison):
    """Apply the requested contrast to the selected cohort."""
    model, idata, frame = binary_case(reference)
    z = 1 if estimand is att else 0
    p0 = [0.1, 0.8][z]
    p1 = 2 * p0 / (1 + p0)
    expected = p1 / p0 if comparison == "risk_ratio" else 2
    assert_draws(
        estimand(model, idata, "t", data=frame, comparison=comparison, values=[0, 1]), expected
    )


def test_intervals_summarize_estimand_draws_after_averaging(reference):
    """Compute uncertainty intervals after averaging over the reference rows."""
    theta = np.array([[0, 0.1, 0.2], [1, 3, 8]])
    model, idata = linear_case(reference, theta)
    result = ate(model, idata, "t", data=reference, prob=0.8, use_hdi=False)
    sample = (2.5 * theta).ravel()
    lower = next(c for c in result.summary if c.startswith("lower_"))
    upper = next(c for c in result.summary if c.startswith("upper_"))
    np.testing.assert_allclose(
        result.summary[[lower, upper]].iloc[0], np.quantile(sample, [0.1, 0.9])
    )


@pytest.mark.parametrize("estimand", [att, atu])
def test_nonbinary_membership_must_be_explicit(reference, estimand):
    """Require a cohort mask for a nonbinary treatment."""
    frame = reference.assign(t=[0.0, 0.5, 1.0, 2.0])
    model, idata = linear_case(frame)
    with pytest.raises(ValueError, match="membership"):
        estimand(model, idata, "t", data=frame, values=[0, 1])
    selected = [False, False, True, True] if estimand is att else [True, True, False, False]
    result = estimand(model, idata, "t", data=frame, membership=selected, values=[0, 1])
    assert_draws(result, 4 if estimand is att else 1)


@pytest.mark.parametrize(
    "function,kwargs",
    [
        (ate, {"treatment": "other"}),
        (ate, {"by": ["t", "z"]}),
        (ate, {"values": [0]}),
        (ate, {"values": [0, 1, 2]}),
        (dose_response, {"values": [0, 0]}),
        (dose_response, {"values": [0, np.inf]}),
        (dose_response, {"values": [0, 1], "reference_value": np.nan}),
        (dose_response, {"values": [0, 1], "reference_value": np.inf}),
        (ate, {"comparison": "unit_ratio"}),
        (ate, {"comparison": "risk_ratio"}),
    ],
)
def test_invalid_declarations_raise(reference, function, kwargs):
    """Reject invalid interventions and incompatible comparisons."""
    model, idata = linear_case(reference)
    arguments = {"treatment": "t", **kwargs}

    message = "reference_value" if "reference_value" in kwargs else None
    with pytest.raises(ValueError, match=message):
        function(model, idata, **arguments)


@pytest.mark.parametrize(
    "function,kwargs",
    [
        (ate, {"weights": [-1, 1, 1, 1]}),
        (ate, {"weights": [0, 0, 0, 0]}),
        (ate, {"weights": [1, np.nan, 1, 1]}),
        (ate, {"weights": [1, np.inf, 1, 1]}),
        (ate, {"weights": [1e308] * 4}),
        (ate, {"weights": [1, 2]}),
        (att, {"membership": [0, 1, 0, 1]}),
        (att, {"membership": [True, False]}),
        (att, {"membership": [False] * 4}),
        (ate, {"by": "z", "weights": [1, 1, 0, 0]}),
    ],
)
def test_invalid_weights_and_membership_raise(reference, function, kwargs):
    """Reject invalid weights, invalid cohort masks and empty target populations."""
    model, idata = linear_case(reference)

    with pytest.raises(ValueError):
        function(model, idata, "t", **kwargs)


def test_reference_positions_survive_duplicate_reordered_indexes(reference):
    """Match reference rows by position when index labels repeat."""
    frame = reference.iloc[[3, 0, 2, 1]].copy()
    frame.index = [7, 7, -3, 12]
    frame["z"] = [1, 0, 0, 1]
    model, idata = linear_case(frame)

    result = att(model, idata, "t", data=frame, weights=[3, 1, 1, 1])

    assert_draws(result, (3 * 4 + 1) / 4)
    assert result.summary["n_reference"].item() == 2


def test_reference_data_without_outcome(reference):
    """Use only model covariates to predict the counterfactual outcomes."""
    model, idata = linear_case(reference)

    result = ate(model, idata, "t", data=reference.drop(columns="y"))

    assert_draws(result, 2.5)


def test_custom_family_supplies_its_own_moments(reference):
    """Accept a custom family that provides its own conditional mean."""

    class ShiftedFamily(bmb.Family):
        def moments(self, params):
            return params["mu"] + 2, params["sigma"] ** 2

    family = ShiftedFamily("shifted", bmb.Likelihood("Normal"), "identity")
    model = bmb.Model("y ~ 0 + t", reference, family=family, priors={"sigma": 1})
    model.build()

    result = standardized_means(model, posterior(t=1.0), "t")

    assert_draws(result, [2, 3])


def test_undefined_student_mean_raises(reference):
    """Reject undefined means before summarizing treatment effects."""
    model = bmb.Model("y ~ 0 + t", reference, family="t")
    model.build()
    idata = posterior(t=1.0, nu=1.0, sigma=1.0)

    with pytest.warns(UserWarning, match="nu"), pytest.raises(ValueError, match="finite"):
        ate(model, idata, "t")


@pytest.mark.parametrize(
    "formula",
    [
        "truncated(y, -5, 5) ~ t + z",
        "constrained(y, -5, 5) ~ t + z",
        "censored(y, status) ~ t + z",
        "weighted(y, w) ~ t + z",
        "np.log(y) ~ t + z",
    ],
)
def test_wrapped_or_transformed_response_raises(reference, formula):
    """Reject responses whose scale or observation process has changed."""
    frame = reference.assign(status=["none", "right", "none", "none"], w=[1, 2, 1, 2])
    model = bmb.Model(formula, frame)
    with pytest.raises(ValueError):
        ate(model, posterior(), "t", data=frame)


def test_nonlinear_formula_uses_model_predictions(reference):
    """Use the model's nonlinear predictor to evaluate both interventions."""
    formula = bmb.Formula("y ~ a * t + z", nlpars=("a",))
    model = bmb.Model(formula, reference, priors={"sigma": 1})
    model.build()
    idata = xr.DataTree.from_dict(
        {"posterior": xr.Dataset({"a": (("chain", "draw"), [[2.0, 3.0]])})}
    )

    result = ate(model, idata, "t")

    assert_draws(result, [[[2.0], [3.0]]])


@pytest.mark.parametrize("family", ["vonmises", "categorical", "cumulative"])
def test_non_arithmetic_outcomes_raise(reference, family):
    """Reject responses that cannot be averaged on a scalar linear scale."""
    frame = reference.copy()
    if family != "vonmises":
        frame["y"] = pd.Categorical(["a", "b", "a", "c"], ordered=True)
    model = bmb.Model("y ~ t + z", frame, family=family)

    with pytest.raises(ValueError, match="scalar, noncircular"):
        ate(model, posterior(), "t")


@pytest.mark.parametrize(
    "risk,comparison", [(0, "risk_ratio"), (0, "odds_ratio"), (1, "odds_ratio")]
)
def test_undefined_risk_contrasts_raise(reference, risk, comparison):
    """Reject ratios that are undefined at the standardized event risk."""
    frame = reference.assign(y=[0, 1, 0, 1])
    model = bmb.Model("y ~ t", frame, family="bernoulli", link="identity")
    model.build()
    idata = posterior(Intercept=float(risk), t=0.0)

    with pytest.raises(ValueError, match=comparison):
        ate(model, idata, "t", comparison=comparison)


@pytest.mark.parametrize("location_change", [0.0, 0.5])
def test_distributional_intervention(reference, location_change):
    """Recompute the lognormal mean even when only the scale changes."""
    formula = bmb.Formula("y ~ 0 + t", "sigma ~ 0 + t")
    model = bmb.Model(formula, reference, family="lognormal")
    model.set_alias({"sigma": {"sigma": "scale"}})
    model.build()
    idata = posterior(t=location_change, sigma_t=np.log(2))

    result = standardized_means(model, idata, "t")

    assert_draws(result, np.exp([0.5, location_change + 2.0]))


def test_fixed_auxiliary_and_parent_alias(reference):
    """Use the outcome mean for an aliased lognormal model with fixed scale."""
    model = bmb.Model("y ~ 0 + t", reference, family="lognormal", priors={"sigma": 2.0})
    model.set_alias({"mu": "location", "sigma": "scale", "y": "observed"})
    model.build()

    result = standardized_means(model, posterior(t=0.5), "t", values=[1])

    assert_draws(result, np.exp(2.5))


@pytest.mark.parametrize("family", ["binomial", "beta_binomial"])
@pytest.mark.parametrize("trials", ["n", "5"])
def test_binomial_effects_use_expected_counts(reference, family, trials):
    """Average the change in expected successes over the reference trial counts."""
    frame = reference.assign(n=[4, 5, 6, 7])
    model = bmb.Model(f"p(y, {trials}) ~ t", frame, family=family)
    model.build()
    idata = posterior(Intercept=0.0, t=np.log(3), kappa=2.0)
    data = frame.assign(n=[2, 4, 6, 12]).drop(columns="y")

    result = ate(model, idata, "t", data=data)

    assert_draws(result, 0.25 * (data.n.mean() if trials == "n" else 5))


@pytest.mark.parametrize(
    "family,formula",
    [
        ("multinomial", "counts(y, n) ~ t + z"),
        ("dirichlet_multinomial", "counts(y, n) ~ t + z"),
    ],
)
def test_multivariate_counts_are_rejected(reference, family, formula):
    """Reject multivariate count responses."""
    frame = reference.assign(y=[0, 1, 0, 1], n=[2, 3, 2, 3])
    model = bmb.Model(formula, frame, family=family)
    with pytest.raises(ValueError):
        ate(model, posterior(), "t", data=frame)


def test_finite_weight_rescaling_preserves_every_draw(reference):
    """Preserve each effect draw when all reference weights are rescaled."""
    model, idata = linear_case(reference)
    weights = np.array([1, 2, 3, 4], dtype=float)
    first = ate(model, idata, "t", data=reference, weights=weights)
    second = ate(model, idata, "t", data=reference, weights=weights * 1e200)
    np.testing.assert_allclose(effects(first), effects(second), rtol=1e-12)
    assert_draws(first, 3.1)


@pytest.mark.parametrize("column", ["value", "estimate", "n_reference"])
def test_group_labels_cannot_overwrite_summary_columns(reference, column):
    """Preserve summary fields when a grouping column has the same name."""
    model, idata = linear_case(reference)
    frame = reference.assign(**{column: reference.z})

    with pytest.raises(ValueError):
        ate(model, idata, "t", data=frame, by=column)


@pytest.mark.parametrize(
    "by, message",
    [
        ("y", "outcome"),
        ({"y": [1]}, "outcome"),
        ("region", "region"),
        (["z", "region"], "region"),
        ({"region": ["a"]}, "region"),
        ("site", "missing values"),
        (["z", "site"], "missing values"),
        ({"site": ["a"]}, "missing values"),
    ],
)
def test_invalid_grouping_columns_raise(reference, by, message):
    """Reject grouping on the outcome, absent columns, or columns with missing values."""
    model, idata = linear_case(reference)
    data = reference.assign(site=["a", None, "b", "a"])

    with pytest.raises(ValueError, match=message):
        ate(model, idata, "t", data=data, by=by)


@pytest.mark.parametrize("prob", [0, 1, -0.1, 1.1, np.nan])
def test_invalid_prob_raises(reference, prob):
    """Reject invalid credible interval probabilities."""
    model, idata = linear_case(reference)
    with pytest.raises(ValueError):
        ate(model, idata, "t", data=reference, prob=prob)


@pytest.mark.parametrize("estimand", [att, atu])
def test_explicit_binary_membership_preserves_original_cohort(reference, estimand):
    """Allow a mask to select a subset of the original cohort."""
    model, idata = linear_case(reference)
    selected = [False, False, True, True] if estimand is att else [True, True, False, False]
    expected = 4 if estimand is att else 1
    assert_draws(estimand(model, idata, "t", data=reference.loc[selected]), expected)
    assert_draws(estimand(model, idata, "t", data=reference, membership=selected), expected)
    subset = [False, False, True, False] if estimand is att else [True, False, False, False]
    assert_draws(estimand(model, idata, "t", data=reference, membership=subset), expected)


@pytest.mark.parametrize(
    "estimand,mask",
    [
        (att, [True, False, False, False]),
        (atu, [False, False, True, False]),
        (att, [True, True, True, True]),
        (atu, [True, True, True, True]),
        (att, [True, False, True, False]),
        (atu, [True, False, True, False]),
    ],
)
def test_explicit_binary_membership_cannot_include_the_opposite_cohort(reference, estimand, mask):
    """Reject cohort masks that include rows from the opposite arm."""
    model, idata = linear_case(reference)
    with pytest.raises(ValueError):
        estimand(model, idata, "t", data=reference, membership=mask)


def deterministic_native_posterior(model, coefficients):
    """Fixed posterior draws for the common terms of the parent parameter."""
    model.build()
    arrays = {"Intercept": (("chain", "draw"), np.full((2, 3), 0.5))}
    coords = {"chain": [11, 23], "draw": [2, 5, 9]}
    for name, component in model.conditional_parameters.items():
        if name != model.family.likelihood.parent:
            continue
        for term_name, term in component.common_terms.items():
            dims = model.backend.model.named_vars_to_dims[term.label]
            shape = tuple(len(model.backend.model.coords[dim]) for dim in dims)
            value = np.asarray(coefficients.get(term_name, np.ones(shape or (1,))))
            arrays[term.label] = (
                ("chain", "draw", *dims),
                np.broadcast_to(value.squeeze() if not shape else value, (2, 3, *shape)).copy(),
            )
            coords.update({dim: np.asarray(model.backend.model.coords[dim]) for dim in dims})
    return xr.DataTree.from_dict({"posterior": xr.Dataset(arrays, coords=coords)})


@pytest.mark.parametrize(
    "family,auxiliary,means",
    [
        ("poisson", {}, [1, 2]),
        ("negativebinomial", {"alpha": 1.5}, [1, 2]),
        ("zero_inflated_poisson", {"psi": 0.25}, [0.25, 0.5]),
        ("hurdle_poisson", {"psi": 0.25}, [0.25 / (1 - np.exp(-1)), 0.5 / (1 - np.exp(-2))]),
    ],
)
def test_count_model_interventions(reference, family, auxiliary, means):
    """Compute count means from predicted rates and fitted marginal parameters."""
    model = bmb.Model("y ~ 0 + t", reference, family=family)
    model.build()
    params = {"t": np.log(2), **auxiliary}
    idata = posterior(**params)

    result = standardized_means(model, idata, "t")

    assert_draws(result, means)


@pytest.mark.parametrize("expression", ["scale(t)", "center(t)", "bs(t, knots=knots, degree=1)"])
def test_native_interventions_reuse_training_transform_state(expression):
    """Reuse the fitted centering, scaling and knots under intervention."""
    frame = pd.DataFrame(
        {
            "t": [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 3.0],
            "z": [0, 1] * 4,
            "y": np.arange(8, dtype=float),
        }
    )
    model = bmb.Model(
        f"y ~ {expression} + z",
        frame,
        priors={"sigma": 1},
        center_predictors=False,
        extra_namespace={"knots": np.array([1.0, 2.0])},
    )
    transformed_name = next(
        name for name in model.conditional_parameters["mu"].common_terms if name != "z"
    )
    if expression.startswith("bs"):
        coefficient = np.array([0.2, 0.4, 0.9])
        coefficients = {transformed_name: coefficient, "z": 0.3}
        term = model.get_terms()[transformed_name]
        at_constant = np.asarray(term.eval_new_data(frame.assign(t=0.25)))[0]
        endpoints = np.asarray(term.eval_new_data(frame.assign(t=[0.0] * 4 + [3.0] * 4)))
        expected = (endpoints[-1] - endpoints[0]) @ coefficient
        expected_at_constant = 0.5 + 0.3 * frame.z.mean() + at_constant @ coefficient
    else:
        coefficients = {transformed_name: 2.0, "z": 0.3}
        # Read the affine map from the training design instead of assuming a ddof.
        original = np.asarray(
            model.conditional_parameters["mu"].common_terms[transformed_name].data
        ).reshape(-1)
        origin = original[frame.t.to_numpy() == 0][0]
        slope = (original[frame.t.to_numpy() == 3][0] - origin) / 3
        np.testing.assert_allclose(original, origin + slope * frame.t.to_numpy())
        expected = 6 * slope
        expected_at_constant = 0.5 + 0.3 * frame.z.mean() + 2 * (origin + slope * 0.25)
    idata = deterministic_native_posterior(model, coefficients)
    # A constant intervention must reuse the training centering, scaling and knots.
    standardized = standardized_means(model, idata, "t", data=frame, values=[0.25])
    assert_draws(standardized, expected_at_constant)
    result = ate(model, idata, "t", data=frame, values=[0.0, 3.0])
    assert np.isfinite(effects(result)).all()
    assert_draws(result, expected)
    # Repeated reference rows must not change the transform either.
    repeated = pd.concat([frame.iloc[[3]], frame.iloc[[0]]] * 3)
    assert_draws(ate(model, idata, "t", data=repeated, values=[0.0, 3.0]), expected)


def test_native_categorical_intervention_keeps_training_contrasts():
    """Keep the training contrasts when assigning categorical treatments."""
    frame = pd.DataFrame(
        {"t": pd.Categorical(["a", "b", "a", "b"]), "z": [0, 0, 1, 1], "y": [1, 2, 3, 4]}
    )
    model = bmb.Model("y ~ t + z", frame, priors={"sigma": 1}, center_predictors=False)
    idata = deterministic_native_posterior(model, {"t": 2.0, "z": 0.3})
    assert_draws(ate(model, idata, "t", data=frame, values=["a", "b"]), 2)
    with pytest.raises(ValueError):
        ate(model, idata, "t", data=frame, values=["a", "unseen"])


def test_native_default_centering_matches_manual_posterior_arithmetic():
    """Use the posterior intercept on the original predictor scale after centering."""
    frame = pd.DataFrame(
        {
            "t": [0.0, 0.0, 1.0, 1.0],
            "z": [-2.0, 0.0, 2.0, 4.0],
            "y": [1.0, 2.0, 3.0, 4.0],
        }
    )
    model = bmb.Model("y ~ t + z", frame, priors={"sigma": 1})
    idata = deterministic_native_posterior(model, {"t": 1.75, "z": -0.4})

    result = standardized_means(model, idata, "t", data=frame, values=[1.0])

    expected = 0.5 + 1.75 - 0.4 * frame.z.mean()
    assert_draws(result, expected)


@pytest.mark.parametrize("kind", ["object", "numeric_categorical"])
def test_categorical_levels_from_object_and_c(kind):
    """Check treatment levels for both object columns and explicit categorical terms."""
    frame = pd.DataFrame(
        {
            "t": ["a", "b", "a", "b"] if kind == "object" else [0, 1, 2, 0],
            "z": [0, 0, 1, 1],
            "y": [1, 2, 3, 4],
        }
    )
    formula = "y ~ t + z" if kind == "object" else "y ~ C(t) + z"
    values = ["a", "b"] if kind == "object" else [0, 2]
    model = bmb.Model(formula, frame, priors={"sigma": 1}, center_predictors=False)
    name = next(name for name in model.conditional_parameters["mu"].common_terms if name != "z")
    coefficient = 2.0 if kind == "object" else np.array([1.5, 3.0])
    idata = deterministic_native_posterior(model, {name: coefficient, "z": 0.3})
    assert_draws(ate(model, idata, "t", data=frame, values=values), 2 if kind == "object" else 3)
    unknown = "unseen" if kind == "object" else 3
    with pytest.raises(ValueError):
        ate(model, idata, "t", data=frame, values=[values[0], unknown])


def test_inputs_are_unchanged(reference):
    """Leave model data, reference rows and posterior draws unchanged."""
    model, idata = linear_case(reference)
    before_model = model.data.copy()
    before_reference = reference.copy()
    before_idata = idata.copy(deep=True)

    result = ate(model, idata, "t", data=reference, include_group_specific=False)

    pd.testing.assert_frame_equal(model.data, before_model)
    pd.testing.assert_frame_equal(reference, before_reference)
    xr.testing.assert_identical(idata, before_idata)
    assert result.metadata["include_group_specific"] is False


def test_plot_omits_reference_line_by_default(reference):
    """Leave the reference line out unless requested."""
    model, idata = linear_case(reference)
    result = ate(model, idata, "t", by="z")

    figure = plot_effects(result, main="z")

    assert all(line.get_linestyle() != "--" for line in figure.axes[0].lines)


def test_plot_standardized_means_without_reference_line(reference):
    """Omit the reference line for standardized means even when requested."""
    model, idata = linear_case(reference)
    result = standardized_means(model, idata, "t")

    figure = plot_effects(result, main="value", reference_line=True)

    assert all(line.get_linestyle() != "--" for line in figure.axes[0].lines)


@pytest.mark.parametrize(
    "comparison, baseline", [("difference", 0), ("risk_ratio", 1), ("odds_ratio", 1)]
)
def test_plot_reference_line_on_each_panel(reference, comparison, baseline):
    """Show the null value for each comparison on every panel when requested."""
    model, idata, frame = binary_case(reference)
    result = ate(model, idata, "t", data=frame, comparison=comparison, by="z")

    figure = plot_effects(result, main="value", group="z", panel="z", reference_line=True)

    assert len(figure.axes) == 2
    for axis in figure.axes:
        (line,) = [line for line in axis.lines if line.get_linestyle() == "--"]
        np.testing.assert_allclose(line.get_ydata(), [baseline, baseline])


@pytest.fixture(scope="module")
def fitted_gaussian():
    """Small NUTS fit of a Gaussian model with a group-specific intercept."""
    rng = np.random.default_rng(105501)
    n = 48
    group = np.repeat(np.arange(6).astype(str), 8)
    t = rng.integers(0, 2, n)
    z = rng.normal(size=n)
    y = 0.7 + 0.9 * t + 0.4 * z + 0.3 * t * z + rng.normal(scale=0.4, size=n)
    frame = pd.DataFrame({"y": y, "t": t, "z": z, "group": group})
    model = bmb.Model("y ~ t * z + (1 | group)", frame)
    idata = model.fit(
        tune=60,
        draws=60,
        chains=2,
        cores=1,
        random_seed=105501,
        target_accept=0.9,
        progressbar=False,
    )
    return model, idata, frame


@pytest.fixture(scope="module")
def fitted_bernoulli():
    """Small NUTS fit of a Bernoulli model with a logit link."""
    rng = np.random.default_rng(105502)
    n = 64
    t = rng.integers(0, 2, n)
    z = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-0.5 + 0.9 * t + 0.4 * z)))
    frame = pd.DataFrame({"y": rng.binomial(1, p), "t": t, "z": z})
    model = bmb.Model("y ~ t + z", frame, family="bernoulli")
    idata = model.fit(
        tune=60,
        draws=60,
        chains=2,
        cores=1,
        random_seed=105502,
        target_accept=0.9,
        progressbar=False,
    )
    return model, idata, frame


@pytest.mark.real_sampling
@pytest.mark.parametrize("fixture,parent", [("fitted_gaussian", "mu"), ("fitted_bernoulli", "p")])
def test_fitted_models_match_predict(request, fixture, parent):
    """Match separate intervention predictions for fitted Gaussian and Bernoulli models."""
    model, idata, frame = request.getfixturevalue(fixture)
    before = as_dataset(idata["posterior"]).copy(deep=True)
    means = []
    for value in [0, 1]:
        predicted = model.predict(
            idata,
            data=frame.assign(t=value),
            kind="response_params",
            inplace=False,
            include_group_specific=True,
        )
        means.append(
            as_dataset(predicted["predictions"])[parent].transpose("chain", "draw", "__obs__")
        )
    result = ate(model, idata, "t", data=frame)
    expected = (means[1] - means[0]).mean("__obs__").values[..., None]
    np.testing.assert_allclose(effects(result), expected)
    assert result.metadata["include_group_specific"] is True
    xr.testing.assert_identical(as_dataset(idata["posterior"]).copy(deep=True), before)


@pytest.mark.real_sampling
@pytest.mark.parametrize("include", [True, False])
def test_new_groups_follow_model_predictions(fitted_gaussian, include):
    """Use Bambi's prediction behavior for a new group under both interventions."""
    model, idata, frame = fitted_gaussian
    data = frame.assign(group="unseen")

    result = ate(model, idata, "t", data=data, include_group_specific=include)

    # The shared group intercept cancels in the paired difference.
    expected = idata.posterior["t"] + idata.posterior["t:z"] * frame.z.mean()
    assert_draws(result, expected.values[..., None])


def test_list_intervention_values_do_not_warn(reference):
    """Accept an ordered list of interventions without emitting warnings."""
    model, idata = linear_case(reference)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = ate(model, idata, "t", values=[0, 1])

    assert result.metadata["values"] == [0, 1]
