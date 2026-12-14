"""Tests for the PyMC builder of marginal parameters."""

from types import SimpleNamespace

import numpy as np
import pymc as pm
import pytest

from bambi.backend.pymc.parameters.marginal import build_marginal_parameter
from bambi.defaults import get_builtin_family
from bambi.parameters import Hyperparameter, MarginalParameter
from bambi.priors import Prior


@pytest.mark.parametrize("size", [1, 3])
def test_dirichlet_cutpoint_dimension(size):
    """Dirichlet cutpoint coefficients form a simplex, including the singleton case."""
    family = get_builtin_family("osm")
    parameter = MarginalParameter("delta", Prior("Dirichlet", a=1), None)
    with pm.Model(coords={"delta_dim": range(size)}) as model:
        model.__bambi_attrs__ = {"response_coords_cutpoints": {"delta_dim": range(size)}}
        result = build_marginal_parameter(parameter, family, model)
    draws = pm.draw(result, draws=5, random_seed=11)

    assert draws.shape == (5, size)
    np.testing.assert_allclose(draws.sum(axis=-1), 1)
    if size == 1:
        np.testing.assert_array_equal(draws, 1)
        assert not model.free_RVs
    else:
        assert model.free_RVs == [result]


@pytest.mark.parametrize("value", [2, 2.5])
def test_fixed_marginal_parameter_preserves_value(value):
    """Both integer and floating-point constants bypass random-variable construction."""
    parameter = MarginalParameter("sigma", value, None)
    with pm.Model() as model:
        result = build_marginal_parameter(parameter, get_builtin_family("gaussian"), model)

    assert model["sigma"] is result
    assert result.get_value() == value
    assert not model.free_RVs


def test_scalar_prior_squeezes_singleton_numpy_arguments():
    """Length-one NumPy arguments define a scalar marginal distribution."""
    parameter = MarginalParameter(
        "sigma", Prior("Normal", mu=np.array([1.5]), sigma=np.array([2.0])), None
    )
    with pm.Model() as model:
        result = build_marginal_parameter(parameter, get_builtin_family("gaussian"), model)

    assert result is model["sigma"]
    assert model.named_vars_to_dims["sigma"] == ()
    assert pm.draw(result, random_seed=3).shape == ()


@pytest.mark.parametrize(
    ("shape", "dims"),
    [
        ((), ()),
        ((1,), ("scale_dim",)),
        ((3, 1), ("scale_dim", "scale_dim_1")),
    ],
)
def test_hyperparameter_dimensions_preserve_singleton_axes(shape, dims):
    """Hyperparameter axes retain their lengths and use the alias for dimension names."""
    parameter = Hyperparameter("tau", Prior("HalfNormal", sigma=np.ones(shape)), None)
    parameter.alias = "scale"

    with pm.Model() as model:
        result = build_marginal_parameter(parameter, get_builtin_family("gaussian"), model)

    assert result.type.shape == shape
    assert model.named_vars_to_dims.get("scale", ()) == dims
    for dim, size in zip(dims, shape, strict=True):
        assert model.coords[dim] == tuple(range(size))


def test_reduced_cutpoint_spec_uses_full_simplex_coordinates():
    """The reduced cutpoint specification uses full coordinates for Dirichlet deltas."""
    family = get_builtin_family("osm")
    parameter = MarginalParameter("delta", Prior("Dirichlet", a=np.array([1.0, 2.0, 3.0])), None)
    with pm.Model(coords={"cutpoints": range(3), "reduced": range(2)}) as model:
        model.__bambi_attrs__ = {
            "response_coords_cutpoints": {"cutpoints": range(3)},
            "response_coords_cutpoints_reduced": {"reduced": range(2)},
        }
        result = build_marginal_parameter(parameter, family, model)

    assert model.named_vars_to_dims["delta"] == ("cutpoints",)
    draws = pm.draw(result, draws=5, random_seed=42)
    assert draws.shape == (5, 3)
    assert np.all(draws > 0)
    np.testing.assert_allclose(draws.sum(axis=-1), 1)


def test_custom_parameter_without_marginal_metadata_is_scalar():
    """Other parameter objects can build distributions without a family specification."""
    parameter = SimpleNamespace(name="extra", label="extra", prior=Prior("Normal", mu=0, sigma=1))
    with pm.Model() as model:
        result = build_marginal_parameter(parameter, get_builtin_family("gaussian"), model)

    assert result is model["extra"]
    assert model.named_vars_to_dims["extra"] == ()


def test_ordered_transform_name_resolves_to_pymc_transform():
    """A string-named prior transform is replaced by its PyMC transform object."""
    parameter = MarginalParameter(
        "threshold",
        Prior("Normal", mu=np.array([0.0, 1.0, 2.0]), sigma=1, transform="ordered"),
        None,
    )
    family = get_builtin_family("cumulative")
    with pm.Model(coords={"threshold_dim": range(3)}) as model:
        model.__bambi_attrs__ = {"response_coords_cutpoints": {"threshold_dim": range(3)}}
        result = build_marginal_parameter(parameter, family, model)

    assert model.rvs_to_transforms[result] is pm.distributions.transforms.ordered


def test_unknown_named_transform_raises_key_error():
    """Unknown transform names are rejected rather than silently ignored."""
    parameter = MarginalParameter(
        "sigma", Prior("Normal", mu=0, sigma=1, transform="does_not_exist"), None
    )
    with pm.Model() as model:
        with pytest.raises(KeyError, match="does_not_exist"):
            build_marginal_parameter(parameter, get_builtin_family("gaussian"), model)
