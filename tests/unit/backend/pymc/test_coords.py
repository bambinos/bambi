import numpy as np
import pandas as pd
import pymc as pm
import pytest
from formulae import design_matrices

from bambi.backend.pymc.coords import (
    coords_for_coefficients,
    coords_for_cutpoints,
    coords_from_common,
    coords_from_group_specific,
    coords_from_response,
)
from bambi.defaults import get_builtin_family
from bambi.families.types import DimType, ParamSpec
from bambi.parameters import MarginalParameter
from bambi.terms import CommonTerm, GroupSpecificTerm, ResponseTerm


def test_common_and_group_specific_coordinates():
    """Common and group-specific factors use consistent categorical coordinate labels."""
    data = pd.DataFrame({"x": [1, 2, 3, 4], "g": ["a", "b", "c", "a"]})
    design = design_matrices("1 + g + (x | g)", data)
    common = CommonTerm(design.common.terms["g"], prior=None)
    group = GroupSpecificTerm(design.group.terms["x|g"], prior=None)
    assert coords_from_common(common) == {"g_dim_reduced": ["b", "c"]}
    assert coords_from_group_specific(group) == ({}, {"g_dim": ["a", "b", "c"]})


def test_interaction_coordinates():
    """Interaction terms preserve distinct coordinates for expressions and grouping factors."""
    data = pd.DataFrame(
        {
            "x": range(1, 9),
            "g": ["a", "a", "b", "b"] * 2,
            "h": ["c", "d"] * 4,
            "k": ["u"] * 4 + ["v"] * 4,
        }
    )
    design = design_matrices("1 + x:g + (0 + h | g:k)", data)
    common = CommonTerm(design.common.terms["x:g"], prior=None)
    group = GroupSpecificTerm(design.group.terms["h|g:k"], prior=None)
    assert coords_from_common(common) == {"g_dim": ["a", "b"]}
    assert coords_from_group_specific(group) == (
        {"h_dim": ["c", "d"]},
        {"g_dim": ["a", "b"], "k_dim": ["u", "v"]},
    )


def test_ordinal_response_and_cutpoint_coordinates():
    """Ordinal responses generate adjacent cutpoint labels and reduced coordinates."""
    data = pd.DataFrame(
        {
            "y": pd.Categorical(
                ["low", "medium", "high", "low"], categories=["low", "medium", "high"], ordered=True
            )
        }
    )
    response = ResponseTerm(design_matrices("y ~ 1", data).response)
    family = get_builtin_family("cumulative")
    threshold = MarginalParameter("threshold", prior=1, spec=None)
    coords = coords_from_response(response, family, {"threshold": threshold})
    assert coords["response_coords"]["y_dim"] == ["low", "medium", "high"]
    assert coords["response_coords_cutpoints"]["threshold_dim"] == ["low->medium", "medium->high"]
    assert coords["response_coords_cutpoints_reduced"]["threshold_dim_reduced"] == ["medium->high"]
    assert coords_for_cutpoints("cut", ["a", "b", "c"]) == {"cut_dim": ["a->b", "b->c"]}


@pytest.mark.parametrize(
    ("dim_type", "key"),
    [
        (DimType.RESPONSE, "response_coords"),
        (DimType.RESPONSE_REDUCED, "response_coords_reduced"),
        (DimType.RESPONSE_CUTPOINTS, "response_coords_cutpoints"),
        (DimType.RESPONSE_CUTPOINTS_REDUCED, "response_coords_cutpoints_reduced"),
    ],
)
def test_coefficient_coordinates(dim_type, key):
    """Coefficient dimensions select the matching response-coordinate mapping."""
    with pm.Model() as model:
        model.__bambi_attrs__ = {key: {"category": ["a", "b"]}}
    assert coords_for_coefficients(ParamSpec(["identity"], 1, dim_type), model) == {
        "category": ["a", "b"]
    }


def test_coordinates_for_multicolumn_numeric_by_category():
    """Multicolumn numeric-by-category interactions expose both coordinate axes."""
    data = pd.DataFrame({"x": [1, 2, 3, 4], "g": ["a", "a", "b", "b"]})

    def polynomial(x):
        return np.column_stack([x, x**2])

    design = design_matrices(
        "0 + polynomial(x):g", data, extra_namespace={"polynomial": polynomial}
    )
    term = CommonTerm(design.common.terms["polynomial(x):g"], prior=None)

    assert coords_from_common(term) == {"polynomial(x)_dim": range(2), "g_dim": ["a", "b"]}


def test_hsgp_coordinates_for_grouped_anisotropic_basis():
    """HSGP coordinates include weights, groups, and variable axes when appropriate."""
    from types import SimpleNamespace

    from bambi.backend.pymc.coords import coords_from_hsgp

    term = SimpleNamespace(
        m=np.array([4, 3]),
        drop_first=True,
        label="spatial",
        by_levels=["a", "b"],
        iso=False,
        shape=(10, 2),
    )
    coords = coords_from_hsgp(term)

    assert list(coords["spatial_weights_dim"]) == list(range(11))
    assert coords["spatial_by"] == ["a", "b"]
    assert list(coords["spatial_var"]) == [0, 1]


def test_hsgp_coordinates_omit_unneeded_axes():
    """An ungrouped isotropic HSGP only needs its basis-weight dimension."""
    from types import SimpleNamespace

    from bambi.backend.pymc.coords import coords_from_hsgp

    term = SimpleNamespace(
        m=np.array([5]),
        drop_first=False,
        label="smooth",
        by_levels=None,
        iso=True,
        shape=(10, 1),
    )
    assert coords_from_hsgp(term) == {"smooth_weights_dim": range(5)}


def test_smooth_coordinates_avoid_name_collisions():
    """Smooth basis coordinates receive a distinct name when the grouping name collides."""
    from types import SimpleNamespace

    from bambi.backend.pymc.coords import coords_from_smooth

    term = SimpleNamespace(
        by_levels=["a", "b"],
        by_name="curve",
        label="curve",
        basis_dimension=4,
    )
    coords = coords_from_smooth(term)
    assert coords == {"curve_dim": ["a", "b"], "curve_basis_dim": range(4)}


def test_smooth_coordinates_without_grouping():
    """Ungrouped smooths expose only the basis-coordinate dimension."""
    from types import SimpleNamespace

    from bambi.backend.pymc.coords import coords_from_smooth

    term = SimpleNamespace(by_levels=None, label="s(x)", basis_dimension=3)
    assert coords_from_smooth(term) == {"s(x)_dim": range(3)}


def test_coefficient_coordinates_without_dimension_metadata():
    """Scalar parameter coefficients do not introduce response dimensions."""
    assert coords_for_coefficients(ParamSpec(["identity"]), None) == {}


def test_cutpoint_coordinates_for_two_levels():
    """A binary ordinal response has exactly one adjacent-level cutpoint."""
    assert coords_for_cutpoints("cut", ["low", "high"]) == {"cut_dim": ["low->high"]}
