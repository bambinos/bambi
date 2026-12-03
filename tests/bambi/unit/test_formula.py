import pytest
import bambi as bmb


def test_regular_formula():
    f1 = bmb.Formula("y ~ x1 + x2")
    assert f1.main == "y ~ x1 + x2"
    assert f1.additionals == tuple()
    assert f1.additionals_lhs == list()
    assert f1.nlpars == tuple()


def test_additional_empty_response():
    with pytest.raises(ValueError, match="Additional formulas must contain a response name"):
        bmb.Formula("y ~ x1", "x1")

    with pytest.raises(ValueError, match="Additional formulas must contain a response name"):
        bmb.Formula("y ~ x1", "x1", nlpars=("a",))


def test_additional_call_response():
    with pytest.raises(ValueError, match="The response must be a name"):
        bmb.Formula("y ~ x1", "log(sigma) ~ x1")

    with pytest.raises(ValueError, match="The response must be a name"):
        bmb.Formula("y ~ x1", "log(sigma) ~ x1", nlpars=("a",))


def test_access_additional_names():
    f1 = bmb.Formula("y ~ x")
    f2 = bmb.Formula("y ~ x1", "sigma ~ 1", "gamma ~ x")

    assert f1.additionals_lhs == []
    assert f2.additionals_lhs == ["sigma", "gamma"]


def test_formula_str():
    f1 = bmb.Formula("y ~ x")
    f2 = bmb.Formula("y ~ x", "sigma ~ 1", "gamma ~ x")

    assert str(f1) == "Formula(y ~ x)"
    assert str(f2) == "Formula(y ~ x, sigma ~ 1, gamma ~ x)"


def test_formula_repr():
    f1 = bmb.Formula("y ~ x")
    f2 = bmb.Formula("y ~ x", "sigma ~ 1", "gamma ~ x")

    assert repr(f1) == "Formula('y ~ x')"
    assert repr(f2) == "Formula('y ~ x', 'sigma ~ 1', 'gamma ~ x')"


def test_empty_nlpars_preserves_regular_formula_representation():
    formula = bmb.Formula("y ~ x", nlpars=[])

    assert formula.nlpars == ()
    assert str(formula) == "Formula(y ~ x)"
    assert repr(formula) == "Formula('y ~ x')"


def test_nonlinear_formula_repr():
    formula = bmb.Formula("y ~ a + b * x", "a ~ 1 + z", nlpars=["a", "b"])

    assert formula.nlpars == ("a", "b")
    assert str(formula) == "Formula(y ~ a + b * x, a ~ 1 + z, nlpars=('a', 'b'))"
    assert repr(formula) == "Formula('y ~ a + b * x', 'a ~ 1 + z', nlpars=('a', 'b'))"


def test_nlpars_rejects_non_sequences():
    with pytest.raises(TypeError, match="list or tuple"):
        bmb.Formula("y ~ a", nlpars="a")

    with pytest.raises(TypeError, match="list or tuple"):
        bmb.Formula("y ~ a", nlpars={"a"})

    with pytest.raises(TypeError, match="list or tuple"):
        bmb.Formula("y ~ a", nlpars=1)


def test_nlpars_rejects_invalid_entries():
    with pytest.raises(ValueError, match="valid Python identifiers"):
        bmb.Formula("y ~ a", nlpars=["a", 1])

    with pytest.raises(ValueError, match="valid Python identifiers"):
        bmb.Formula("y ~ a", nlpars=["a-b"])

    with pytest.raises(ValueError, match="valid Python identifiers"):
        bmb.Formula("y ~ a", nlpars=[""])

    with pytest.raises(ValueError, match="valid Python identifiers"):
        bmb.Formula("y ~ a", nlpars=["for"])


def test_nlpars_rejects_duplicate_names():
    with pytest.raises(ValueError, match="Duplicate nonlinear parameter name"):
        bmb.Formula("y ~ a", nlpars=("a", "a"))


def test_nonlinear_keyword_is_not_supported():
    with pytest.raises(TypeError, match="unexpected keyword argument 'nonlinear'"):
        bmb.Formula("y ~ a", nonlinear=True)


def test_nonlinear_formula_rejects_duplicate_parameter_formulas():
    with pytest.raises(ValueError, match="Duplicate parameter formula"):
        bmb.Formula("y ~ a", "a ~ 1", "a ~ x", nlpars=("a",))

    with pytest.raises(ValueError, match="Duplicate parameter formula"):
        bmb.Formula("y ~ a", "sigma ~ z", "sigma ~ 1", nlpars=("a",))
