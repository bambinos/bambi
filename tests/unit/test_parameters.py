"""Unit tests for marginal and conditional parameter configuration."""

import textwrap
from types import SimpleNamespace

import numpy as np
import pytest
from formulae import design_matrices

from bambi import Family, Likelihood
from bambi.defaults import get_builtin_family
from bambi.parameters import ConditionalParameter, MarginalCoefficient, MarginalParameter
from bambi.priors import Prior


def test_marginal_parameter_dist_repr():
    """Test marginal parameter representations reflect aliases and numeric priors."""
    parameter = MarginalParameter("sigma", Prior("HalfNormal", sigma=1), spec=None)

    # Updating the alias changes the displayed name, not the prior.
    assert parameter.dist_repr() == "sigma ~ HalfNormal(sigma: 1)"
    parameter.alias = "scale"
    assert parameter.dist_repr() == "scale ~ HalfNormal(sigma: 1)"

    # Constant priors use compact formatting for small and large values.
    parameter.prior = 1
    assert parameter.dist_repr() == "scale ~ 1"
    parameter.prior = 1.0
    assert parameter.dist_repr() == "scale ~ 1"
    parameter.prior = 0.0000000123456
    assert parameter.dist_repr() == "scale ~ 1.23e-08"
    parameter.prior = 1234567.0
    assert parameter.dist_repr() == "scale ~ 1.23e+06"


def test_marginal_coefficient_dist_repr():
    """Test marginal coefficient representations use the configured alias."""
    coefficient = MarginalCoefficient("a", Prior("Normal", mu=0, sigma=1), spec=None)

    assert coefficient.dist_repr() == "a ~ Normal(mu: 0, sigma: 1)"
    coefficient.alias = "alpha"
    assert coefficient.dist_repr() == "alpha ~ Normal(mu: 0, sigma: 1)"


def test_marginal_dist_repr_array_prior():
    """Test large array-valued priors are summarized within the requested width."""
    parameter = MarginalParameter("sigma", Prior("HalfNormal", sigma=np.ones(100)), spec=None)
    coefficient = MarginalCoefficient("a", Prior("Normal", mu=np.zeros(100), sigma=1), spec=None)

    expected_parameter = textwrap.dedent("""
    sigma ~ HalfNormal(
        sigma: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, ...] (100 values)
    )
    """).strip("\n")
    expected_coefficient = textwrap.dedent("""
    a ~ Normal(
        mu: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...] (100 values),
        sigma: 1
    )
    """).strip("\n")

    parameter_repr = parameter.dist_repr(width=70)
    coefficient_repr = coefficient.dist_repr(width=70)

    # Long arrays are abbreviated without exceeding the requested line width.
    assert parameter_repr == expected_parameter
    assert coefficient_repr == expected_coefficient
    assert max(map(len, parameter_repr.splitlines())) <= 70
    assert max(map(len, coefficient_repr.splitlines())) <= 70


def test_marginal_parameter_rejects_missing_prior_for_custom_family():
    """Test custom-family auxiliary parameters require an explicit prior."""
    family = Family("custom", Likelihood("Normal"), "identity")
    parameter = MarginalParameter("sigma", None, SimpleNamespace(family=family))

    with pytest.raises(ValueError, match="The parameter 'sigma' needs a prior"):
        parameter.build_priors()


@pytest.mark.parametrize("auto_scale", [True, False])
def test_marginal_coefficient_builds_prior_with_model_autoscaling_setting(auto_scale):
    """Test default coefficient priors follow the model autoscaling setting."""
    if auto_scale:
        expected = Prior("Normal", auto_scale=True, mu=0, sigma=1)
    else:
        expected = Prior("Flat")

    coefficient = MarginalCoefficient("rate", None, SimpleNamespace(auto_scale=auto_scale))
    coefficient.build_priors()

    assert coefficient.prior == expected


def test_marginal_parameter_can_replace_family_default_with_constant():
    """Test replacing a default auxiliary prior does not mutate the family default."""
    family = get_builtin_family("gaussian")
    parameter = MarginalParameter("sigma", None, SimpleNamespace(family=family))
    parameter.build_priors()

    # An unset parameter initially inherits its family's default prior.
    assert parameter.prior == family.default_priors["sigma"]

    parameter.update_priors(2.5)
    parameter.build_priors()

    # Replacing the parameter prior leaves the family-level default unchanged.
    assert parameter.prior == 2.5
    assert isinstance(family.default_priors["sigma"], Prior)


def test_conditional_build_and_update_prior_precedence(group_data):
    """Test term-specific and group-specific priors follow update precedence."""
    design = design_matrices("x + z + (1 + x | g)", group_data)
    spec = SimpleNamespace(auto_scale=True, noncentered=True)
    common = Prior("Normal", mu=0, sigma=2)
    named = Prior("Normal", mu=1, sigma=3)
    group = Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=4))
    parameter = ConditionalParameter(
        "mu", design, {"common": common, "x": named}, spec, is_parent=True
    )

    parameter.build_priors()

    # Named terms override the common default; group-specific terms retain hyperpriors.
    assert parameter.common_terms["x"].prior.args["mu"] == 1
    assert parameter.common_terms["z"].prior.args["sigma"] == 2
    assert parameter.group_specific_terms["x|g"].prior.args["sigma"].name == "HalfNormal"

    replacement = Prior("Normal", mu=0, sigma=5)
    parameter.update_priors({"common": replacement, "z": common, "group_specific": group})
    parameter.build_priors()

    # Explicit updates override previous term priors and apply to every group effect.
    assert parameter.common_terms["x"].prior.args["sigma"] == 5
    assert parameter.common_terms["z"].prior.args["sigma"] == 2
    for term in parameter.group_specific_terms.values():
        assert term.prior.args["sigma"].args["sigma"] == 4
        assert term.prior.auto_scale is False


@pytest.mark.parametrize("name", ["Intercept", "x"])
def test_conditional_rejects_hyperprior_for_intercept_and_slope(common_data, name):
    """The intercept and common slopes reject nested priors."""
    design = design_matrices("x", common_data)
    priors = {name: Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1))}

    with pytest.raises(ValueError, match=f"Trying to set hyperprior on '{name}'"):
        ConditionalParameter("mu", design, priors, spec=None, is_parent=True)
