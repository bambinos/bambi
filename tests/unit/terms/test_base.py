"""Tests for the validation and formatting behavior shared by Bambi terms."""

import pandas as pd
import pytest
from formulae import design_matrices

from bambi.priors import Prior
from bambi.terms import CommonTerm


def test_base_term_alias_changes_label_without_renaming_term():
    """Test term aliases affect display labels but preserve canonical names."""
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    design = design_matrices("x", data)
    term = CommonTerm(design.common.terms["x"], prior=Prior("Normal", mu=0, sigma=1))

    term.alias = "slope"

    assert term.name == "x"
    assert term.alias == term.label == "slope"
    assert term.dist_repr() == "slope ~ Normal(mu: 0, sigma: 1)"
    assert "name: x (alias: slope)" in str(term)


def test_base_term_accepts_constant_and_missing_priors():
    """Test shared prior validation permits constants and absent priors."""
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    design = design_matrices("x", data)
    term = CommonTerm(design.common.terms["x"], prior=None)

    assert term.dist_repr() == "x ~ None"
    term.prior = 2.5
    assert term.dist_repr() == "x ~ 2.5"
    term.prior = None
    assert term.prior is None


@pytest.mark.parametrize("prior", ["Normal", [], {}])
def test_base_term_rejects_unsupported_priors(prior):
    """Test shared prior validation rejects unsupported objects."""
    data = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    design = design_matrices("x", data)
    term = CommonTerm(design.common.terms["x"], prior=None)

    with pytest.raises(AssertionError, match="Prior must be one of"):
        term.prior = prior
