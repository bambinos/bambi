"""Tests for helpers that identify Formulae term components."""

import numpy as np
import pandas as pd
from formulae import design_matrices

from bambi.terms.utils import (
    is_call_component,
    is_hsgp_term,
    is_response_of_kind,
    is_single_component,
    is_smooth_term,
)
from bambi.transformations import HSGP, CRSpline, transformations_namespace


def test_single_component_distinguishes_interactions():
    """Test a simple predictor has one component and an interaction has multiple."""
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0], "z": [3.0, 2.0, 1.0]})
    design = design_matrices("0 + x + x:z", data)

    assert is_single_component(design.common.terms["x"])
    assert not is_single_component(design.common.terms["x:z"])


def test_call_component_distinguishes_transformed_variables():
    """Test call components are distinguished from bare variables."""
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    design = design_matrices("x + np.log(x)", data)

    assert not is_call_component(design.common.terms["x"].components[0])
    assert is_call_component(design.common.terms["np.log(x)"].components[0])


def test_response_kind_recognizes_censoring():
    """Test response classification recognizes supported response transformations."""
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "status": ["none", "right", "left"]})
    transformed = design_matrices(
        "censored(y, status) ~ 1", data, extra_namespace=transformations_namespace
    ).response.term.term
    plain = design_matrices("y ~ 1", data).response.term.term

    assert is_response_of_kind(transformed, "censored")
    assert not is_response_of_kind(transformed, "weighted")
    assert not is_response_of_kind(plain, "censored")


def test_smooth_and_hsgp_terms_are_identified_by_transform():
    """Test smooth and HSGP classification uses the underlying stateful transform."""
    data = pd.DataFrame({"x": np.linspace(0, 1, 15)})
    design = design_matrices(
        "0 + cr(x, df=6) + hsgp(x, m=5, c=1.5)",
        data,
        extra_namespace={"cr": CRSpline, "hsgp": HSGP},
    )
    smooth = design.common.terms["cr(x, df=6)"]
    hsgp = design.common.terms["hsgp(x, m=5, c=1.5)"]

    assert is_smooth_term(smooth)
    assert not is_hsgp_term(smooth)
    assert is_hsgp_term(hsgp)
    assert not is_smooth_term(hsgp)
