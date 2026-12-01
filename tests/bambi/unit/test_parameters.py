import textwrap

from bambi.parameters import MarginalCoefficient, MarginalParameter
from bambi.priors import Prior
import numpy as np


def test_marginal_parameter_dist_repr():
    parameter = MarginalParameter("sigma", Prior("HalfNormal", sigma=1), spec=None)

    assert parameter.dist_repr() == "sigma ~ HalfNormal(sigma: 1)"
    parameter.alias = "scale"
    assert parameter.dist_repr() == "scale ~ HalfNormal(sigma: 1)"
    parameter.prior = 1
    assert parameter.dist_repr() == "scale ~ 1"
    parameter.prior = 1.0
    assert parameter.dist_repr() == "scale ~ 1"
    parameter.prior = 0.0000000123456
    assert parameter.dist_repr() == "scale ~ 1.23e-08"
    parameter.prior = 1234567.0
    assert parameter.dist_repr() == "scale ~ 1.23e+06"


def test_marginal_coefficient_dist_repr():
    coefficient = MarginalCoefficient("a", Prior("Normal", mu=0, sigma=1), spec=None)

    assert coefficient.dist_repr() == "a ~ Normal(mu: 0, sigma: 1)"
    coefficient.alias = "alpha"
    assert coefficient.dist_repr() == "alpha ~ Normal(mu: 0, sigma: 1)"


def test_marginal_dist_repr_array_prior():
    parameter = MarginalParameter("sigma", Prior("HalfNormal", sigma=np.ones(100)), spec=None)
    coefficient = MarginalCoefficient("a", Prior("Normal", mu=np.zeros(100), sigma=1), spec=None)

    expected = textwrap.dedent("""
    sigma ~ HalfNormal(
        sigma: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, ...] (100 values)
    )
    """).strip("\n")
    assert parameter.dist_repr(width=70) == expected

    expected = textwrap.dedent("""
    a ~ Normal(
        mu: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...] (100 values),
        sigma: 1
    )
    """).strip("\n")
    assert coefficient.dist_repr(width=70) == expected
    assert max(map(len, parameter.dist_repr(width=70).splitlines())) <= 70
    assert max(map(len, coefficient.dist_repr(width=70).splitlines())) <= 70
