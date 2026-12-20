import numpy as np
import pymc as pm
import pytensor.tensor as pt
import pytest

from bambi.backend.pymc.terms.coefs import build_distribution
from bambi.backend.pymc.terms.group_specific import (
    flatten_group_axes,
    sparse_coefficient_block,
)
from bambi.backend.pymc.utils import loc_scale_transform
from bambi.priors import Prior


def _offset(model, rv):
    return model.rvs_to_transforms[rv].forward(rv, *rv.owner.inputs)


def test_flatten_group_axes():
    """Group codes index factor combinations without collapsing the predictor or logits."""
    coefficients = pt.as_tensor_variable(np.arange(36).reshape(2, 3, 3, 2))

    result = flatten_group_axes(coefficients, 2)

    np.testing.assert_array_equal(result.eval(), np.arange(36).reshape(6, 3, 2))


@pytest.mark.parametrize("univariate, shape", [(True, (12,)), (False, (6, 2))])
def test_sparse_coefficient_block(univariate, shape):
    """Sparse coefficient blocks keep the response axis after flattening design columns."""
    coefficients = pt.as_tensor_variable(np.arange(12).reshape(2, 3, 2))

    block = sparse_coefficient_block(coefficients, univariate)

    np.testing.assert_array_equal(block.eval(), np.arange(12).reshape(shape))


@pytest.mark.parametrize("noncentered, expected_terms", [(False, []), (True, ["effect"])])
def test_group_distribution_with_hyperprior(noncentered, expected_terms):
    """Group hyperpriors retain response dimensions under both parameterizations."""
    prior = Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=2))
    model = pm.Model(coords={"group": ["a", "b"], "category": ["one", "two"]})
    model.__bambi_attrs__ = {"offset_terms": []}

    rv = build_distribution(
        prior, "effect", ("group",), (), ("category",), noncentered, {"sigma": "scale"}, model
    )

    assert model.named_vars_to_dims["effect"] == ("group", "category")
    assert model.named_vars_to_dims["effect_scale"] == ("category",)
    assert tuple(rv.shape.eval()) == (2, 2)
    assert model.__bambi_attrs__["offset_terms"] == expected_terms
    assert "effect_offset" not in model


@pytest.mark.parametrize("default_noncentered", [False, True])
def test_group_distribution_without_random_hyperprior_is_centered(default_noncentered):
    """Fixed Normal parameters do not introduce an offset random variable."""
    prior = Prior("Normal", mu=0, sigma=1)
    model = pm.Model(coords={"group": ["a", "b"]})
    model.__bambi_attrs__ = {"offset_terms": []}

    rv = build_distribution(prior, "effect", ("group",), (), (), default_noncentered, None, model)

    assert rv is model["effect"]
    assert "effect_offset" not in model
    assert not model.__bambi_attrs__["offset_terms"]
    assert tuple(rv.shape.eval()) == (2,)


@pytest.mark.parametrize("override", [False, True])
def test_group_prior_noncentered_override(override):
    """An explicit prior-level noncentering choice overrides the global default."""
    prior = Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1))
    prior.noncentered = override
    model = pm.Model(coords={"group": ["a", "b"]})
    model.__bambi_attrs__ = {"offset_terms": []}

    build_distribution(prior, "effect", ("group",), (), (), not override, None, model)

    assert "effect_offset" not in model.named_vars
    assert ("effect" in model.__bambi_attrs__["offset_terms"]) is override


class TestNoncenteredNormalLocation:
    @pytest.fixture
    def model(self):
        model = pm.Model(coords={"group": ["a", "b"], "category": ["one", "two"]})
        model.__bambi_attrs__ = {"offset_terms": []}
        return model

    def test_omitted_location(self, model):
        """Use zero when the prior omits the location."""
        prior = Prior("Normal", sigma=Prior("HalfNormal", sigma=1))

        rv = build_distribution(prior, "effect", ("group",), (), ("category",), True, None, model)
        effect, offset, sigma = pm.draw(
            [rv, _offset(model, rv), model["effect_sigma"]], draws=7, random_seed=1
        )

        assert effect.shape == (7, 2, 2)
        np.testing.assert_allclose(effect, offset * sigma[:, None, :])

    @pytest.mark.parametrize(
        ("location", "expected"),
        [
            (np.array([2, -4]), [[2, -4], [2, -4]]),
            (pt.as_tensor_variable([[2.0, -4.0]]), [[2, -4], [2, -4]]),
            (np.array([[2], [-4]]), [[2, 2], [-4, -4]]),
            (np.array([[1, 2], [3, 4]]), [[1, 2], [3, 4]]),
        ],
    )
    def test_fixed_location(self, model, location, expected):
        """A vector indexes categories even when there are as many groups as categories."""
        prior = Prior("Normal", mu=location, sigma=Prior("HalfNormal", sigma=1))

        rv = build_distribution(
            prior, "effect", ("group",), ("category",), (), True, {"sigma": "scale"}, model
        )
        effect, offset, sigma = pm.draw(
            [rv, _offset(model, rv), model["effect_scale"]], draws=9, random_seed=2
        )

        assert model.named_vars_to_dims["effect"] == ("group", "category")
        assert effect.shape == (9, 2, 2)
        np.testing.assert_allclose(effect, expected + offset * sigma[:, None, :])

    def test_location_hyperprior(self, model):
        """Share the location draw across groups for each response category."""
        location = Prior("Normal", mu=2, sigma=0.5)
        prior = Prior("Normal", mu=location, sigma=Prior("HalfNormal", sigma=1))

        rv = build_distribution(prior, "effect", ("group",), (), ("category",), True, None, model)
        effect, offset, sigma, mu = pm.draw(
            [rv, _offset(model, rv), model["effect_sigma"], model["effect_mu"]],
            draws=11,
            random_seed=3,
        )

        assert effect.shape == (11, 2, 2)
        np.testing.assert_allclose(effect, mu[:, None, :] + offset * sigma[:, None, :])

    def test_location_hyperprior_with_fixed_scale(self, model):
        """A random location enables non-centering even when the scale is fixed."""
        prior = Prior("Normal", mu=Prior("Normal", mu=2, sigma=1), sigma=2)

        rv = build_distribution(prior, "effect", ("group",), (), (), True, None, model)

        assert model.rvs_to_transforms[rv] is loc_scale_transform
        assert model.__bambi_attrs__["offset_terms"] == ["effect"]
