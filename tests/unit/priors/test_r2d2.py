"""Hyperpriors for R2D2 and R2D2M2 blocks."""

from types import SimpleNamespace

import numpy as np
import pytest

import bambi as bmb


def make_terms(**columns):
    """Terms with the given number of design columns. A single column can be a vector."""
    return {
        name: SimpleNamespace(predictor=np.zeros((6, size) if size > 1 else 6))
        for name, size in columns.items()
    }


@pytest.mark.parametrize("constructor", [bmb.R2D2, bmb.R2D2M2])
def test_keyword_only_arguments(constructor):
    """Both block priors require hyperparameters to be passed by name."""
    with pytest.raises(TypeError, match="positional"):
        constructor(0.3)


@pytest.mark.parametrize("constructor", [bmb.R2D2, bmb.R2D2M2])
def test_default_hyperparameters(constructor):
    """Both priors enable scaling by default and fix that choice at construction."""
    prior = constructor()

    priors = prior.get_hyperpriors(make_terms(x=1, c=2))

    assert priors["R2"] == bmb.Prior("Beta", alpha=1, beta=1)
    assert priors["phi"] == bmb.Prior("Dirichlet", a=np.full(3, 0.5))
    assert prior.scale is True
    with pytest.raises(AttributeError, match="scale"):
        prior.scale = False


@pytest.mark.parametrize("constructor", [bmb.R2D2, bmb.R2D2M2])
@pytest.mark.parametrize(
    ("kwargs", "alpha", "beta"),
    [
        ({"mean_r2": 0.2, "prec_r2": 10}, 2, 8),
        ({"alpha": 2, "beta": 8}, 2, 8),
        ({"mean_r2": 0.25}, 0.5, 1.5),
        ({"prec_r2": 6}, 3, 3),
    ],
)
def test_beta_parameterizations(constructor, kwargs, alpha, beta):
    """Either parameterization determines the Beta prior without changing the allocation."""
    priors = constructor(**kwargs, a=[1, 2]).get_hyperpriors(make_terms(x=1, z=1))

    assert priors["R2"] == bmb.Prior("Beta", alpha=alpha, beta=beta)
    assert priors["phi"] == bmb.Prior("Dirichlet", a=np.array([1, 2]))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"alpha": 2}, "together"),
        ({"beta": 3}, "together"),
        ({"alpha": 2, "beta": 3, "mean_r2": 0.5}, "either"),
        ({"alpha": 2, "beta": 3, "prec_r2": 2}, "either"),
        ({"alpha": 0, "beta": 3}, "'alpha' must be"),
        ({"alpha": np.nan, "beta": 3}, "'alpha' must be"),
        ({"alpha": 2, "beta": -1}, "'beta' must be"),
        ({"alpha": 2, "beta": np.inf}, "'beta' must be"),
        ({"alpha": [1, 2], "beta": 3}, "'alpha' must be"),
    ],
)
def test_invalid_beta_parameterization(kwargs, message):
    """The Beta prior requires a single, complete parameterization with valid shapes."""
    with pytest.raises(ValueError, match=message):
        bmb.R2D2(**kwargs)


def test_block_hyperpriors():
    """The block declares one allocation weight per design column and no term scales."""
    terms = make_terms(x=1, c=3, z=1)

    priors = bmb.R2D2(a=2).get_hyperpriors(terms)

    assert set(priors) == {"R2", "phi"}
    assert priors["phi"] == bmb.Prior("Dirichlet", a=np.full(5, 2))


def test_concentration_per_column():
    """The concentration can differ between design columns."""
    concentration = np.array([1.0, 2.0, 3.0])

    priors = bmb.R2D2(a=concentration).get_hyperpriors(make_terms(x=1, c=2))

    assert priors["phi"] == bmb.Prior("Dirichlet", a=concentration)


def test_concentration_of_the_wrong_size():
    """The concentration needs one value or as many as there are design columns."""
    prior = bmb.R2D2(a=np.ones(2))

    with pytest.raises(ValueError, match="could not be broadcast"):
        prior.get_hyperpriors(make_terms(x=1, c=2))


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("mean_r2", 0),
        ("mean_r2", 1),
        ("mean_r2", np.nan),
        ("mean_r2", np.array([0.5])),
        ("prec_r2", 0),
        ("prec_r2", -1),
        ("prec_r2", np.nan),
        ("prec_r2", np.inf),
        ("prec_r2", np.array([2])),
        ("a", 0),
        ("a", np.nan),
        ("a", np.array([1.0, -1.0])),
        ("a", np.array([1.0, np.inf])),
    ],
)
def test_invalid_hyperparameters(name, value):
    """Values outside the support of the Beta and Dirichlet parameters are rejected."""
    with pytest.raises(ValueError, match=f"'{name}' must be"):
        bmb.R2D2(**{name: value})


def test_repr():
    """The representation shows the hyperparameters."""
    expected = "R2D2M2(mean_r2=0.3, prec_r2=2, a=0.5, scale=True, noncentered=True)"
    assert repr(bmb.R2D2M2(mean_r2=0.3)) == expected
