import textwrap

import numpy as np
import pandas as pd

from formulae import design_matrices

from bambi.terms import OffsetTerm


def test_numeric_offset():
    """Test numeric offsets expose the supplied values and fixed coefficient."""
    data = pd.DataFrame({"x": [1, 2, 3]})
    design = design_matrices("offset(x)", data)
    term = OffsetTerm(design.common.terms["offset(x)"], prefix=None)

    assert term.term is design.common.terms["offset(x)"]
    assert term.name == term.label == "offset(x)"
    assert term.prior == 1
    assert term.kind == "offset"
    assert not term.categorical
    assert term.levels == []
    assert term.shape == (3,)
    assert term.ndim == 1
    np.testing.assert_array_equal(term.data, [1, 2, 3])
    assert term.dist_repr() == "offset(x) ~ 1"
    term.prefix = "sigma"
    assert term.dist_repr() == "sigma_offset(x) ~ 1"
    assert repr(term) == "OffsetTerm(term=Term([Call(offset(x))]), prefix='sigma')"
    expected = textwrap.dedent("""
    OffsetTerm(
        name: sigma_offset(x),
        prior: 1,
        shape: (3,),
        categorical: False
    )
    """).strip("\n")
    assert str(term) == expected


def test_transformed_offset():
    """Test transformed offsets preserve the evaluated input values."""
    data = pd.DataFrame({"x": [1.0, 2.0, 4.0]})
    design = design_matrices("offset(np.log(x))", data)
    term = OffsetTerm(design.common.terms["offset(np.log(x))"], prefix=None)

    assert term.name == term.label == "offset(np.log(x))"
    assert term.kind == "offset"
    assert term.prior == 1
    assert not term.categorical
    assert term.levels == []
    assert term.shape == (3,)
    np.testing.assert_allclose(term.data, np.log(data["x"]))
    assert term.dist_repr() == "offset(np.log(x)) ~ 1"
    assert repr(term) == "OffsetTerm(term=Term([Call(offset(np.log(x)))]), prefix=None)"
    assert str(term) == textwrap.dedent("""
    OffsetTerm(
        name: offset(np.log(x)),
        prior: 1,
        shape: (3,),
        categorical: False
    )
    """).strip("\n")


def test_constant_offset():
    """Test constant predictors are accepted as offsets."""
    data = pd.DataFrame({"x": [2, 2, 2]})
    design = design_matrices("offset(x)", data)
    term = OffsetTerm(design.common.terms["offset(x)"], prefix=None)

    assert term.kind == "offset"
    assert term.prior == 1
    np.testing.assert_array_equal(term.data, [2, 2, 2])
    assert term.dist_repr() == "offset(x) ~ 1"
    assert repr(term) == "OffsetTerm(term=Term([Call(offset(x))]), prefix=None)"
    assert str(term) == textwrap.dedent("""
    OffsetTerm(
        name: offset(x),
        prior: 1,
        shape: (3,),
        categorical: False
    )
    """).strip("\n")
