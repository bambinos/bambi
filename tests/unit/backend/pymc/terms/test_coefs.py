import numpy as np
import pymc as pm
import pytest

from bambi.backend.pymc.terms.coefs import align_prior_arg, build_coefficient_rv
from bambi.backend.pymc.utils import loc_scale_transform
from bambi.priors import Prior


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([2], 2),
        (range(6), [[0, 1, 2], [3, 4, 5]]),
        ([1, 2], [[1], [2]]),
    ],
)
def test_align_prior_arg(value, expected):
    """Align prior arguments without expanding shared axes."""
    argument = np.array(value)

    actual = align_prior_arg(argument, (2, 3))

    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("group_specific, expected_shape", [(False, (2, 1)), (True, (2,))])
def test_align_vector_with_equal_axis_lengths(group_specific, expected_shape):
    """A vector indexes the first common axis or the last group-specific axis when sizes tie."""
    argument = np.array([2, -4])

    actual = align_prior_arg(argument, (2, 2), group_specific=group_specific)

    assert actual.shape == expected_shape


@pytest.mark.parametrize("shape", [(4,), (2, 1, 1)])
def test_incompatible_prior_shape(shape):
    """Reject arguments that cannot broadcast to the target or would add an extra axis."""
    argument = np.ones(shape)

    with pytest.raises(ValueError, match="broadcast"):
        align_prior_arg(argument, (2, 3))


@pytest.mark.parametrize(
    ("noncentered", "random_scale", "expected_transform"),
    [(True, True, loc_scale_transform), (True, False, None), (False, True, None)],
)
def test_build_coefficient_rv(noncentered, random_scale, expected_transform):
    """Use the offset transform only when requested and a Normal parameter is estimated."""
    with pm.Model(coords={"x_dim": range(2)}) as model:
        model.__bambi_attrs__ = {"offset_terms": []}
        scale = pm.HalfNormal("scale") if random_scale else np.array(1.0)
    kwargs = {"mu": np.array(0.0), "sigma": scale}

    rv = build_coefficient_rv(Prior("Normal"), "x", kwargs, ("x_dim",), noncentered, model)

    assert model.rvs_to_transforms[rv] is expected_transform
    assert model.__bambi_attrs__["offset_terms"] == (["x"] if expected_transform else [])
    assert model.named_vars_to_dims["x"] == ("x_dim",)
