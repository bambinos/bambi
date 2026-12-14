import textwrap

import numpy as np
from formulae import design_matrices

from bambi.priors import Prior
from bambi.terms import InterceptTerm


def test_intercept_term(common_data):
    """Test intercept terms retain their design matrix and metadata."""
    design = design_matrices("1 + x", common_data)
    prior = Prior("Normal", mu=0, sigma=1)
    term = InterceptTerm(design.common.terms["Intercept"], prior)

    assert term.term is design.common.terms["Intercept"]
    assert term.prior is prior
    assert term.prefix is None
    assert term.alias is None
    assert term.name == term.label == "Intercept"
    assert term.kind == "intercept"
    assert not term.categorical
    assert term.levels is None
    assert term.spans_intercept
    assert not term.components
    assert term.shape == (6,)
    assert term.ndim == 1
    np.testing.assert_array_equal(term.data, np.ones(6))
    assert term.dist_repr() == "Intercept ~ Normal(mu: 0, sigma: 1)"
    assert repr(term) == (
        "InterceptTerm(term=Intercept(), prior=Prior('Normal', mu=0.0, sigma=1.0), prefix=None)"
    )
    assert str(term) == textwrap.dedent("""
    InterceptTerm(
        name: Intercept,
        prior: Normal(mu: 0, sigma: 1),
        shape: (6,),
        categorical: False
    )
    """).strip("\n")
