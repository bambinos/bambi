import textwrap

import numpy as np
import pandas as pd
import pytest

from formulae import design_matrices

from bambi.priors import Prior
from bambi.terms import CommonTerm


def test_numeric_term(data_diabetes):
    """Test numeric common-term metadata, representations, aliases, and prior updates."""
    design = design_matrices("Y ~ BMI", data_diabetes)
    prior = Prior("Normal", mu=0, sigma=1)
    term = CommonTerm(design.common.terms["BMI"], prior, prefix="sigma")

    assert term.term is design.common.terms["BMI"]
    assert term.prior is prior
    assert term.prefix == "sigma"
    assert term.name == term.label == "sigma_BMI"
    assert term.alias is None
    assert term.kind == "numeric"
    assert not term.categorical
    assert term.levels is None
    assert term.shape == (12,)
    assert term.ndim == 1
    assert not term.spans_intercept
    assert [component.name for component in term.components] == ["BMI"]
    np.testing.assert_array_equal(term.data, data_diabetes["BMI"])

    assert term.dist_repr() == "sigma_BMI ~ Normal(mu: 0, sigma: 1)"
    expected = textwrap.dedent("""
    CommonTerm(
        name: sigma_BMI,
        prior: Normal(mu: 0, sigma: 1),
        shape: (12,),
        categorical: False
    )
    """).strip("\n")

    assert str(term) == expected
    assert repr(term) == (
        "CommonTerm(term=Term([Variable(BMI)]), "
        "prior=Prior('Normal', mu=0.0, sigma=1.0), prefix='sigma')"
    )

    term.alias = "bmi"
    assert term.alias == term.label == "bmi"
    assert term.name == "sigma_BMI"
    assert str(term) == expected.replace("name: sigma_BMI,", "name: sigma_BMI (alias: bmi),")
    assert term.dist_repr() == "bmi ~ Normal(mu: 0, sigma: 1)"
    term.prior = 2
    assert term.prior == 2
    assert term.dist_repr() == "bmi ~ 2"

    constant_design = design_matrices("x", pd.DataFrame({"x": [1, 1, 1]}))
    with pytest.raises(ValueError, match="The term 'x' is constant!"):
        CommonTerm(constant_design.common.terms["x"], prior=None)


def test_intercept_term(common_data):
    """Test intercept terms retain their design matrix and metadata."""
    design = design_matrices("1 + x", common_data)
    prior = Prior("Normal", mu=0, sigma=1)
    term = CommonTerm(design.common.terms["Intercept"], prior)

    assert term.term is design.common.terms["Intercept"]
    assert term.prior is prior
    assert term.prefix is None
    assert term.alias is None
    assert term.name == term.label == "Intercept"
    assert term.kind == "intercept"
    assert not term.categorical
    assert term.shape == (6,)
    assert term.ndim == 1
    np.testing.assert_array_equal(term.data, np.ones(6))
    assert term.dist_repr() == "Intercept ~ Normal(mu: 0, sigma: 1)"
    assert repr(term) == (
        "CommonTerm(term=Intercept(), prior=Prior('Normal', mu=0.0, sigma=1.0), prefix=None)"
    )
    assert str(term) == textwrap.dedent("""
    CommonTerm(
        name: Intercept,
        prior: Normal(mu: 0, sigma: 1),
        shape: (6,),
        categorical: False
    )
    """).strip("\n")


def test_categorical_term(common_data):
    """Test treatment-coded categorical terms expose the expected levels and design."""
    design = design_matrices("c", common_data)
    prior = Prior("Normal", mu=0, sigma=1)
    term = CommonTerm(design.common.terms["c"], prior)

    assert term.term is design.common.terms["c"]
    assert term.prior is prior
    assert term.prefix is None
    assert term.alias is None
    assert term.name == term.label == "c"
    assert term.kind == "categoric"
    assert term.categorical
    assert term.levels == ["b", "c"]
    assert term.shape == (6, 2)
    assert term.ndim == 2
    assert not term.spans_intercept
    assert [component.name for component in term.components] == ["c"]
    np.testing.assert_array_equal(term.data, [[0, 0], [0, 0], [1, 0], [1, 0], [0, 1], [0, 1]])
    assert term.dist_repr() == "c ~ Normal(mu: 0, sigma: 1)"
    assert repr(term) == (
        "CommonTerm(term=Term([Variable(c)]), "
        "prior=Prior('Normal', mu=0.0, sigma=1.0), prefix=None)"
    )
    assert str(term) == textwrap.dedent("""
    CommonTerm(
        name: c,
        prior: Normal(mu: 0, sigma: 1),
        shape: (6, 2),
        categorical: True,
        levels: ['b', 'c']
    )
    """).strip("\n")


def test_categorical_term_without_intercept(common_data):
    """Test categorical terms without an intercept use full-rank coding."""
    design = design_matrices("0 + c", common_data)
    prior = Prior("Normal", mu=0, sigma=1)
    term = CommonTerm(design.common.terms["c"], prior)

    assert term.term is design.common.terms["c"]
    assert term.prior is prior
    assert term.prefix is None
    assert term.alias is None
    assert term.name == term.label == "c"
    assert term.kind == "categoric"
    assert term.categorical
    assert term.levels == ["a", "b", "c"]
    assert term.shape == (6, 3)
    assert term.ndim == 2
    assert term.spans_intercept
    assert [component.name for component in term.components] == ["c"]
    np.testing.assert_array_equal(
        term.data, [[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]]
    )
    assert term.dist_repr() == "c ~ Normal(mu: 0, sigma: 1)"
    assert repr(term) == (
        "CommonTerm(term=Term([Variable(c)]), "
        "prior=Prior('Normal', mu=0.0, sigma=1.0), prefix=None)"
    )
    assert str(term) == textwrap.dedent("""
    CommonTerm(
        name: c,
        prior: Normal(mu: 0, sigma: 1),
        shape: (6, 3),
        categorical: True,
        levels: ['a', 'b', 'c']
    )
    """).strip("\n")

    single_level_design = design_matrices("0 + c", pd.DataFrame({"c": ["a", "a", "a"]}))
    with pytest.raises(ValueError, match="The term 'c' has only 1 category!"):
        CommonTerm(single_level_design.common.terms["c"], prior=None)


def test_numeric_numeric(common_data):
    """Test interactions between two numeric predictors."""
    design = design_matrices("x:z", common_data)
    prior = Prior("Normal", mu=0, sigma=1)
    term = CommonTerm(design.common.terms["x:z"], prior)

    assert term.term is design.common.terms["x:z"]
    assert term.prior is prior
    assert term.prefix is None
    assert term.alias is None
    assert term.name == term.label == "x:z"
    assert term.kind == "interaction"
    assert not term.categorical
    assert term.levels is None
    assert term.shape == (6, 1)
    assert term.ndim == 2
    assert not term.spans_intercept
    assert [component.name for component in term.components] == ["x", "z"]
    np.testing.assert_array_equal(term.data, [[2], [8], [3], [12], [30], [30]])
    assert term.dist_repr() == "x:z ~ Normal(mu: 0, sigma: 1)"
    assert repr(term) == (
        "CommonTerm(term=Term([Variable(x), Variable(z)]), "
        "prior=Prior('Normal', mu=0.0, sigma=1.0), prefix=None)"
    )
    assert str(term) == textwrap.dedent("""
    CommonTerm(
        name: x:z,
        prior: Normal(mu: 0, sigma: 1),
        shape: (6, 1),
        categorical: False
    )
    """).strip("\n")


def test_numeric_categorical(common_data):
    """Test interactions between numeric and categorical predictors."""
    design = design_matrices("x:c", common_data)
    prior = Prior("Normal", mu=0, sigma=1)
    term = CommonTerm(design.common.terms["x:c"], prior)

    assert term.term is design.common.terms["x:c"]
    assert term.prior is prior
    assert term.prefix is None
    assert term.alias is None
    assert term.name == term.label == "x:c"
    assert term.kind == "interaction"
    assert term.categorical
    assert term.levels == ["a", "b", "c"]
    assert term.shape == (6, 3)
    assert term.ndim == 2
    assert not term.spans_intercept
    assert [component.name for component in term.components] == ["x", "c"]
    np.testing.assert_array_equal(
        term.data, [[1, 0, 0], [2, 0, 0], [0, 3, 0], [0, 4, 0], [0, 0, 5], [0, 0, 6]]
    )
    assert term.dist_repr() == "x:c ~ Normal(mu: 0, sigma: 1)"
    assert repr(term) == (
        "CommonTerm(term=Term([Variable(x), Variable(c)]), "
        "prior=Prior('Normal', mu=0.0, sigma=1.0), prefix=None)"
    )
    assert str(term) == textwrap.dedent("""
    CommonTerm(
        name: x:c,
        prior: Normal(mu: 0, sigma: 1),
        shape: (6, 3),
        categorical: True,
        levels: ['a', 'b', 'c']
    )
    """).strip("\n")


def test_categorical_categorical(common_data):
    """Test interactions between categorical predictors."""
    design = design_matrices("c:d", common_data)
    prior = Prior("Normal", mu=0, sigma=1)
    term = CommonTerm(design.common.terms["c:d"], prior)

    assert term.term is design.common.terms["c:d"]
    assert term.prior is prior
    assert term.prefix is None
    assert term.alias is None
    assert term.name == term.label == "c:d"
    assert term.kind == "interaction"
    assert term.categorical
    assert term.levels == ["b, u", "b, v", "c, u", "c, v"]
    assert term.shape == (6, 4)
    assert term.ndim == 2
    assert not term.spans_intercept
    assert [component.name for component in term.components] == ["c", "d"]
    np.testing.assert_array_equal(
        term.data,
        [[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    )
    assert term.dist_repr() == "c:d ~ Normal(mu: 0, sigma: 1)"
    assert repr(term) == (
        "CommonTerm(term=Term([Variable(c), Variable(d)]), "
        "prior=Prior('Normal', mu=0.0, sigma=1.0), prefix=None)"
    )
    assert str(term) == textwrap.dedent("""
    CommonTerm(
        name: c:d,
        prior: Normal(mu: 0, sigma: 1),
        shape: (6, 4),
        categorical: True,
        levels: ['b, u', 'b, v', 'c, u', 'c, v']
    )
    """).strip("\n")


def test_transformed_numeric_term(common_data):
    """Test metadata and values for a transformed numeric predictor."""
    design = design_matrices("np.log(x)", common_data)
    prior = Prior("Normal", mu=0, sigma=1)
    term = CommonTerm(design.common.terms["np.log(x)"], prior)

    assert term.term is design.common.terms["np.log(x)"]
    assert term.prior is prior
    assert term.prefix is None
    assert term.alias is None
    assert term.name == term.label == "np.log(x)"
    assert term.kind == "numeric"
    assert not term.categorical
    assert term.levels is None
    assert term.shape == (6,)
    assert term.ndim == 1
    assert not term.spans_intercept
    assert [component.name for component in term.components] == ["np.log(x)"]
    np.testing.assert_allclose(term.data, np.log(common_data["x"]))
    assert term.dist_repr() == "np.log(x) ~ Normal(mu: 0, sigma: 1)"
    assert repr(term) == (
        "CommonTerm(term=Term([Call(np.log(x))]), "
        "prior=Prior('Normal', mu=0.0, sigma=1.0), prefix=None)"
    )
    assert str(term) == textwrap.dedent("""
    CommonTerm(
        name: np.log(x),
        prior: Normal(mu: 0, sigma: 1),
        shape: (6,),
        categorical: False
    )
    """).strip("\n")


def test_dist_repr_array_prior(data_diabetes):
    """Test common-term prior representations with large arrays."""
    design = design_matrices("BMI", data_diabetes)
    term = CommonTerm(design.common.terms["BMI"], Prior("Normal", mu=np.zeros(100), sigma=1))

    result = term.dist_repr(width=70)
    expected = textwrap.dedent("""
    BMI ~ Normal(
        mu: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...] (100 values),
        sigma: 1
    )
    """).strip("\n")
    assert result == expected

    expected = textwrap.dedent("""
    CommonTerm(
        name: BMI,
        prior: Normal(
            mu: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, ...] (100 values),
            sigma: 1
        ),
        shape: (12,),
        categorical: False
    )
    """).strip("\n")
    assert str(term) == expected
    assert max(map(len, result.splitlines())) <= 70
    assert max(map(len, str(term).splitlines())) <= 96


def test_repr_uses_subclass_name(data_diabetes):
    """Test term representations preserve subclass names."""

    class CustomTerm(CommonTerm):
        pass

    design = design_matrices("BMI", data_diabetes)
    term = CustomTerm(design.common.terms["BMI"], prior=None)
    assert repr(term) == "CustomTerm(term=Term([Variable(BMI)]), prior=None, prefix=None)"


@pytest.mark.parametrize("value", [None, 1, ["alias"]])
def test_common_term_rejects_invalid_alias(common_data, value):
    """Test common-term aliases must be strings."""
    design = design_matrices("x", common_data)
    term = CommonTerm(design.common.terms["x"], prior=None)

    with pytest.raises(AssertionError, match="Alias must be a string"):
        term.alias = value


@pytest.mark.parametrize("value", ["Normal", [1, 2], {"mu": 0}])
def test_common_term_rejects_invalid_prior(common_data, value):
    """Test common terms reject unsupported prior specifications."""
    design = design_matrices("x", common_data)
    term = CommonTerm(design.common.terms["x"], prior=None)

    with pytest.raises(AssertionError, match="Prior must be one of"):
        term.prior = value


def test_common_term_rejects_constant_predictor():
    """Test a numeric predictor with no variation is rejected."""
    data = pd.DataFrame({"x": [2.0, 2.0, 2.0]})
    design = design_matrices("0 + x", data)

    with pytest.raises(ValueError, match="is constant"):
        CommonTerm(design.common.terms["x"], prior=None)
