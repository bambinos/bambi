import pandas as pd
from formulae import design_matrices

from bambi.backend.pymc.coords import coords_from_common, coords_from_smooth
from bambi.backend.pymc.terms.info import CommonTermInfo, GroupSpecificFactorInfo, SmoothTermInfo
from bambi.priors import Prior
from bambi.terms import CommonTerm, GroupSpecificTerm, SmoothTerm
from bambi.transformations import CRSpline


def test_common_term_data_dims():
    """Categorical design data carry a level dimension in addition to observations."""
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "g": ["a", "b", "c", "a"]})
    design = design_matrices("x + g", data)
    numeric = CommonTerm(design.common.terms["x"], prior=None)
    categorical = CommonTerm(design.common.terms["g"], prior=None)

    assert CommonTermInfo(numeric, coords_from_common(numeric)).data_dims == ("__obs__",)
    assert CommonTermInfo(categorical, coords_from_common(categorical)).data_dims == (
        "__obs__",
        "g_dim_reduced",
    )


def test_smooth_term_data_dims(grouped_smooth_data):
    """Grouped smooth data carry observation, group and basis dimensions."""
    name = "cr(x, df=6, by=group)"
    design = design_matrices(name, grouped_smooth_data, extra_namespace={"cr": CRSpline})
    term = SmoothTerm(design.common.terms[name], prior=None)
    info = SmoothTermInfo(term, coords_from_smooth(term))
    assert info.data_dims == ("__obs__", "group_dim", f"{name}_dim")


def test_group_specific_factor_info():
    """Intercepts and slopes for the same factor share level coordinates."""
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "g": ["a", "b", "a", "b"]})
    design = design_matrices("(1 + x | g)", data)
    prior = Prior("Normal", mu=0, sigma=Prior("HalfNormal", sigma=1))
    intercept = GroupSpecificTerm(design.group.terms["1|g"], prior)
    slope = GroupSpecificTerm(design.group.terms["x|g"], prior)

    info = GroupSpecificFactorInfo((intercept, slope))
    assert info.factor_name == "g"
    assert info.factor_ndim == 1
    assert info.groups_n == 2
    assert [entry.term for entry in info.terms] == [intercept, slope]
    assert all(entry.factor_coords == {"g_dim": ["a", "b"]} for entry in info.terms)
    assert all(entry.expression_coords == {} for entry in info.terms)


def test_group_specific_factor_info_with_crossed_factors():
    """Crossed factors retain separate coordinates for factors and predictors."""
    data = pd.DataFrame(
        {
            "g": ["a", "a", "b", "b"] * 2,
            "h": ["c", "d"] * 4,
            "k": ["u"] * 4 + ["v"] * 4,
        }
    )
    design = design_matrices("0 + (0 + h | g:k)", data)
    term = GroupSpecificTerm(design.group.terms["h|g:k"], prior=None)
    info = GroupSpecificFactorInfo((term,))
    assert info.factor_name == "g:k"
    assert info.factor_ndim == 2
    assert info.groups_n == 4
    assert info.terms[0].expression_coords == {"h_dim": ["c", "d"]}
    assert info.terms[0].factor_coords == {"g_dim": ["a", "b"], "k_dim": ["u", "v"]}


def test_term_info_preserves_coordinate_insertion_order():
    """Data dimensions follow the coordinate mapping order after the observation axis."""
    coords = {"group": ["a", "b"], "basis": range(3)}
    common = CommonTermInfo(None, coords)
    smooth = SmoothTermInfo(None, coords)
    expected = ("__obs__", "group", "basis")
    assert common.data_dims == expected
    assert smooth.data_dims == expected


def test_term_info_records_are_frozen():
    """Term build metadata cannot be reassigned after construction."""
    from dataclasses import FrozenInstanceError
    import pytest

    info = CommonTermInfo(None, {})
    with pytest.raises(FrozenInstanceError):
        info.coords = {"x": [1]}
