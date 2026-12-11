from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from formulae import design_matrices

from bambi.defaults import get_builtin_family
from bambi.parameters import ConditionalParameter, MarginalParameter
from bambi.priors import Prior
from bambi.scaling import scale_priors
from bambi.terms import ResponseTerm
from bambi.transformations import transformations_namespace


@pytest.fixture
def prior_model():
    def make_model(formula, data, family_name="gaussian", priors=None):
        design = design_matrices(formula, data, extra_namespace={**transformations_namespace})
        family = get_builtin_family(family_name)
        model = SimpleNamespace(
            family=family,
            response_term=ResponseTerm(design.response),
            auto_scale=True,
            noncentered=True,
        )
        priors = priors or {}
        parent = family.likelihood.parent
        model.parameters = {
            parent: ConditionalParameter(parent, design, priors, model, is_parent=True),
            **{
                name: MarginalParameter(name, priors.get(name), model)
                for name in family.auxiliary_parameters
            },
        }
        for parameter in model.parameters.values():
            parameter.build_priors()
        return model

    return make_model


@pytest.mark.parametrize(
    ("family", "response"),
    [
        ("gaussian", "censored(y, status)"),
        ("gaussian", "truncated(y, lb=0, ub=100)"),
        ("t", "constrained(y, ub=100)"),
    ],
)
def test_scaling_uses_observations_without_response_metadata(prior_model, family, response):
    """Test response metadata does not affect data-based prior scaling."""
    data = pd.DataFrame(
        {"y": [2, 4, 6, 8], "x": [-2, -2, 2, 2], "status": ["none", "left", "none", "right"]}
    )
    model = prior_model(f"{response} ~ x", data, family)

    scale_priors(model)

    mu = model.parameters["mu"]

    # Scaling uses the observed response values, not censoring or truncation metadata.
    assert mu.intercept_term.prior.args["mu"] == 5
    assert mu.intercept_term.prior.args["sigma"] == pytest.approx(2.5 * np.sqrt(5))
    assert mu.common_terms["x"].prior.args["sigma"] == pytest.approx(1.25 * np.sqrt(5))
    assert model.parameters["sigma"].prior.args["sigma"] == pytest.approx(np.sqrt(5))


def test_group_specific_slope_scales_like_common_slope(prior_model, sleepstudy):
    """Test group-specific slope scales match the corresponding common slope."""
    model = prior_model("Reaction ~ Days + (0 + Days | Subject)", sleepstudy)
    mu = model.parameters["mu"]
    original_group_prior = mu.group_specific_terms["Days|Subject"].prior

    scale_priors(model)

    group_scale = mu.group_specific_terms["Days|Subject"].prior.args["sigma"]

    # The group-specific hyperprior inherits the common slope scale.
    assert group_scale.args["sigma"] == pytest.approx(mu.common_terms["Days"].prior.args["sigma"])
    assert original_group_prior.args["sigma"].args["sigma"] == 1


def test_multicolumn_logistic_prior_scales_each_column(prior_model):
    """Test logistic prior scales account for each column and zero variance."""
    data = pd.DataFrame(
        {"y": [0, 1, 1, 0], "dose": [-1, -1, 1, 1], "age": [-2, 2, -2, 2], "constant": 0}
    )
    term = "c(dose, age, constant)"
    model = prior_model(f"y ~ {term}", data, "bernoulli")

    with pytest.warns(RuntimeWarning, match=r"1 column\(s\) with std=0"):
        scale_priors(model)

    prior = model.parameters["p"].common_terms[term].prior

    # Constant columns receive a finite fallback scale.
    np.testing.assert_allclose(prior.args["sigma"], [1, 0.5, 1])


def test_binomial_dose_by_site_interaction_uses_unit_scale(prior_model, binomial_dose_by_site):
    """Test binomial interaction terms and numeric slopes use their expected scales."""
    model = prior_model(
        "prop(successes, trials) ~ 0 + dose:site", binomial_dose_by_site, "binomial"
    )
    numeric_model = prior_model(
        "prop(successes, trials) ~ 0 + dose", binomial_dose_by_site, "binomial"
    )

    scale_priors(model)
    scale_priors(numeric_model)

    interaction = model.parameters["p"].common_terms["dose:site"].prior
    slope = numeric_model.parameters["p"].common_terms["dose"].prior

    # The categorical interaction uses unit scales rather than the numeric slope scale.
    np.testing.assert_allclose(interaction.args["sigma"], [1, 1])
    assert slope.args["sigma"] == pytest.approx(np.sqrt(3 / 8))


@pytest.mark.parametrize("link", ["logit", "probit"])
def test_probability_slope_scales_are_moderated_jointly(prior_model, link):
    data = pd.DataFrame({"y": [0, 1, 1, 0], "x": [9, 9, 11, 11], "z": [1, 5, 1, 5]})
    model = prior_model("y ~ x + z", data, "bernoulli")
    model.family.link = {"p": link}
    original_prior = model.parameters["p"].common_terms["x"].prior

    scale_priors(model)

    slopes = model.parameters["p"].common_terms
    factor = 1 / np.sqrt(1 + 10**2 + 1.5**2)
    assert slopes["x"].prior.args["sigma"] == pytest.approx(factor)
    assert slopes["z"].prior.args["sigma"] == pytest.approx(factor / 2)
    assert original_prior.args["sigma"] == 1


def test_grouped_smooth_scales_each_linear_basis_on_its_own_rows(prior_model, grouped_smooth_data):
    """Test grouped smooth priors scale basis components using their group data."""
    term = "cr(x, df=6, by=group)"
    model = prior_model(f"y ~ {term}", grouped_smooth_data)

    scale_priors(model)

    prior = model.parameters["mu"].smooth_terms[term].prior
    response_scale = grouped_smooth_data["y"].std(ddof=0)

    # Each group's linear basis has unit variance on that group's rows.
    np.testing.assert_allclose(prior["linear"].args["sigma"], [2.5 * response_scale] * 3)
    assert prior["curvature"].args["sigma"].args["sigma"] == pytest.approx(response_scale)


def test_scaling_preserves_explicit_normal_and_auxiliary_priors(prior_model):
    """Test automatic scaling leaves explicitly configured priors unchanged."""
    data = pd.DataFrame({"y": [2, 4, 6, 8], "x": [-2, -2, 2, 2]})
    priors = {
        "Intercept": Prior("Normal", mu=10, sigma=2),
        "x": Prior("Normal", mu=3, sigma=4),
        "sigma": Prior("HalfNormal", sigma=5),
    }
    model = prior_model("y ~ x", data, priors=priors)

    scale_priors(model)

    mu = model.parameters["mu"]

    # User-provided priors take precedence over automatic scaling.
    assert mu.intercept_term.prior.args == {"mu": 10, "sigma": 2}
    assert mu.common_terms["x"].prior.args == {"mu": 3, "sigma": 4}
    assert model.parameters["sigma"].prior == Prior("HalfNormal", auto_scale=False, sigma=5)
