import bambi as bmb
import pytest


def test_regular_formula():
    """Test a regular formula stores its main expression and has no additional parameters."""
    f1 = bmb.Formula("y ~ x1 + x2")
    assert f1.main == "y ~ x1 + x2"
    assert f1.additionals == ()
    assert f1.additionals_lhs == []
    assert f1.nlpars == ()


def test_additional_empty_response():
    """Test additional formulas require an explicit response name."""
    with pytest.raises(ValueError, match="Additional formulas must contain a response name"):
        bmb.Formula("y ~ x1", "x1")

    with pytest.raises(ValueError, match="Additional formulas must contain a response name"):
        bmb.Formula("y ~ x1", "x1", nlpars=("a",))


def test_additional_call_response():
    """Test additional formula responses must be variable names, not calls."""
    with pytest.raises(ValueError, match="The response must be a name"):
        bmb.Formula("y ~ x1", "log(sigma) ~ x1")

    with pytest.raises(ValueError, match="The response must be a name"):
        bmb.Formula("y ~ x1", "log(sigma) ~ x1", nlpars=("a",))


def test_access_additional_names():
    """Test additional response names are returned in formula order."""
    f1 = bmb.Formula("y ~ x")
    f2 = bmb.Formula("y ~ x1", "sigma ~ 1", "gamma ~ x")

    assert f1.additionals_lhs == []
    assert f2.additionals_lhs == ["sigma", "gamma"]


def test_formula_str():
    """Test string representations include main and additional formulas."""
    f1 = bmb.Formula("y ~ x")
    f2 = bmb.Formula("y ~ x", "sigma ~ 1", "gamma ~ x")

    assert str(f1) == "Formula(y ~ x)"
    assert str(f2) == "Formula(y ~ x, sigma ~ 1, gamma ~ x)"


def test_formula_repr():
    """Test repr includes quoted main and additional formulas."""
    f1 = bmb.Formula("y ~ x")
    f2 = bmb.Formula("y ~ x", "sigma ~ 1", "gamma ~ x")

    assert repr(f1) == "Formula('y ~ x')"
    assert repr(f2) == "Formula('y ~ x', 'sigma ~ 1', 'gamma ~ x')"


def test_empty_nlpars_preserves_regular_formula_representation():
    """Test empty nonlinear parameters preserve regular formula representations."""
    formula = bmb.Formula("y ~ x", nlpars=[])

    assert formula.nlpars == ()
    assert str(formula) == "Formula(y ~ x)"
    assert repr(formula) == "Formula('y ~ x')"


def test_nonlinear_formula_repr():
    """Test nonlinear parameter names appear in formula representations."""
    formula = bmb.Formula("y ~ a + b * x", "a ~ 1 + z", nlpars=["a", "b"])

    assert formula.nlpars == ("a", "b")
    assert str(formula) == "Formula(y ~ a + b * x, a ~ 1 + z, nlpars=('a', 'b'))"
    assert repr(formula) == "Formula('y ~ a + b * x', 'a ~ 1 + z', nlpars=('a', 'b'))"


def test_nlpars_rejects_non_sequences():
    """Test nonlinear parameter names must be supplied as a list or tuple."""
    with pytest.raises(TypeError, match="list or tuple"):
        bmb.Formula("y ~ a", nlpars="a")

    with pytest.raises(TypeError, match="list or tuple"):
        bmb.Formula("y ~ a", nlpars={"a"})

    with pytest.raises(TypeError, match="list or tuple"):
        bmb.Formula("y ~ a", nlpars=1)


def test_nlpars_rejects_invalid_entries():
    """Test nonlinear parameter names must be valid Python identifiers."""
    with pytest.raises(ValueError, match="valid Python identifiers"):
        bmb.Formula("y ~ a", nlpars=["a", 1])

    with pytest.raises(ValueError, match="valid Python identifiers"):
        bmb.Formula("y ~ a", nlpars=["a-b"])

    with pytest.raises(ValueError, match="valid Python identifiers"):
        bmb.Formula("y ~ a", nlpars=[""])

    with pytest.raises(ValueError, match="valid Python identifiers"):
        bmb.Formula("y ~ a", nlpars=["for"])


def test_nlpars_rejects_duplicate_names():
    """Test duplicate nonlinear parameter names are rejected."""
    with pytest.raises(ValueError, match="Duplicate nonlinear parameter name"):
        bmb.Formula("y ~ a", nlpars=("a", "a"))


def test_nonlinear_keyword_is_not_supported():
    """Test the obsolete nonlinear keyword is rejected."""
    with pytest.raises(TypeError, match="unexpected keyword argument 'nonlinear'"):
        bmb.Formula("y ~ a", nonlinear=True)


def test_nonlinear_formula_rejects_duplicate_parameter_formulas():
    """Test duplicate additional formulas for a parameter are rejected."""
    with pytest.raises(ValueError, match="Duplicate parameter formula"):
        bmb.Formula("y ~ a", "a ~ 1", "a ~ x", nlpars=("a",))

    with pytest.raises(ValueError, match="Duplicate parameter formula"):
        bmb.Formula("y ~ a", "sigma ~ z", "sigma ~ 1", nlpars=("a",))


def test_matrix_term_columns():
    """A formula keeps the original column order when the input list changes."""
    columns = ["b", "a"]

    formula = bmb.Formula("y ~ sensors", terms={"sensors": columns})
    columns.reverse()

    assert formula.terms == {"sensors": ("b", "a")}


def test_matrix_terms_repr():
    """Only long column selections are abbreviated in the formula representation."""
    columns = [f"x{i}" for i in range(10)]
    formula = bmb.Formula("y ~ sensors + weather", terms={"sensors": columns, "weather": ["t"]})

    result = repr(formula)

    assert "'sensors': ('x0', 'x1', 'x2', 'x3', 'x4', ... 5 more)" in result
    assert "'weather': ('t',)" in result


@pytest.mark.parametrize(
    "terms, message",
    [
        (["x"], "must map"),
        ({"X": "x"}, "ordered collection"),
        ({"X": {"x", "z"}}, "ordered collection"),
    ],
)
def test_invalid_matrix_terms(terms, message):
    """Formula rejects selections that cannot be copied as ordered collections."""
    with pytest.raises(TypeError, match=message):
        bmb.Formula("y ~ X", terms=terms)
