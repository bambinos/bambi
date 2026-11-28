import warnings
import pandas as pd
import pytest
import bambi as bmb


@pytest.mark.parametrize(
    ("deprecated_name", "replacement_name"),
    [
        ("components", "parameters"),
        ("distributional_components", "conditional_parameters"),
        ("constant_components", "marginal_parameters"),
    ],
)
def test_deprecated_component_properties(deprecated_name, replacement_name):
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)

    with pytest.warns(FutureWarning, match=f"'{deprecated_name}'.*'{replacement_name}'") as record:
        value = getattr(model, deprecated_name)

    assert value == getattr(model, replacement_name)
    assert record[0].filename == __file__


def test_deprecated_response_component():
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.0, 1.0, 2.0]})
    model = bmb.Model("y ~ x", data)

    with pytest.warns(FutureWarning, match="'response_component'.*'response_term'") as record:
        response_component = model.response_component

    assert response_component.term is model.response_term
    assert response_component.response.term.term is model.response_term.term
    assert response_component.spec is model
    assert record[0].filename == __file__


@pytest.mark.parametrize("family", ["multinomial", "dirichlet_multinomial"])
def test_c_response_is_deprecated_alias_for_counts(family):
    data = pd.DataFrame(
        {
            "y1": [1, 2, 3],
            "y2": [3, 4, 3],
            "x": [0.0, 1.0, 2.0],
        }
    )

    with pytest.warns(FutureWarning, match="Use 'counts") as record:
        model = bmb.Model(bmb.Formula("c(y1, y2) ~ x"), data, family=family)

    assert record[0].filename == __file__
    assert model.formula.main == "counts(y1, y2) ~ x"
    assert model.response_term.is_counts is True
    assert model.response_term.name == "y1_y2"


def test_c_predictor_is_not_deprecated_for_count_families():
    data = pd.DataFrame(
        {
            "y1": [1, 2, 3],
            "y2": [3, 4, 3],
            "x1": [0.0, 1.0, 2.0],
            "x2": [2.0, 1.0, 0.0],
        }
    )

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        model = bmb.Model("counts(y1, y2) ~ c(x1, x2)", data, family="multinomial")

    assert not [warning for warning in record if warning.category is FutureWarning]
    assert "c(x1, x2)" in model.parameters["p"].common_terms


@pytest.mark.parametrize("name", ["parameters", "conditional_parameters", "marginal_parameters"])
def test_new_model_component_names_do_not_warn(model, name):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(model, name)

    assert caught == []


def test_parameters_is_stored_components_dictionary(model):
    assert model.parameters is model.parameters


def test_response_term_does_not_warn(model):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        response_term = model.response_term

    assert response_term is model._response_component.term
    assert caught == []


@pytest.mark.parametrize("family", ["multinomial", "dirichlet_multinomial"])
def test_counts_response_and_c_predictor_do_not_warn(count_data, family):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = bmb.Model("counts(y1, y2) ~ c(x1, x2)", count_data, family=family)
        model.build()

    assert [warning for warning in caught if warning.category is FutureWarning] == []
    assert model.response_term.name == "y1_y2"
    assert model.response_term.is_counts is True
    parameter = model.conditional_parameters[model.family.likelihood.parent]
    assert "c(x1, x2)" in parameter.common_terms
