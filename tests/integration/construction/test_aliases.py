from tests.integration.helpers import nonlinear_alias_model
import pytest
import bambi as bmb
import pandas as pd
from tests.helpers import exponential_formula, exponential_priors, linear_data


def test_set_alias_warnings(data_random_n100, mock_pymc_sample):
    # Create a model to use aliases on
    formula = bmb.Formula("continuous1 ~ continuous2")
    model = bmb.Model(formula, data_random_n100)

    # Define cases that throw the various warnings
    test_cases = [
        # Only one unused alias, explicitly tell user the name
        (
            {"unused_alias": "ua"},
            "The following names do not match any terms, "
            "their aliases were not assigned: unused_alias",
        ),
        # Many unused aliases, generic response
        (
            {f"unused_alias{i}": f"ua{i}" for i in range(6)},
            "There are 6 names that do not match any terms, so their aliases were not assigned.",
        ),
    ]

    # Evaluate each case
    for alias_dict, expected_warning in test_cases:
        with pytest.warns(UserWarning) as record:
            model.set_alias(alias_dict)
        assert len(record) == 1
        assert str(record[0].message) == expected_warning


def test_set_alias_distributional_model_errors(data_random_n100):
    formula = bmb.Formula("continuous1 ~ continuous2", "sigma ~ continuous2")
    model = bmb.Model(formula, data_random_n100)

    # Term names must be nested under the name of the parameter they belong to
    with pytest.raises(ValueError, match="'continuous2' is not a parameter of the model"):
        model.set_alias({"continuous2": "b"})

    with pytest.raises(TypeError, match="The aliases for the parameter 'mu' must be a dictionary"):
        model.set_alias({"mu": "m"})

    with pytest.raises(TypeError, match="The alias for 'continuous1' must be a string"):
        model.set_alias({"continuous1": {"continuous1": "response"}})

    # The nested form works
    model.set_alias({"mu": {"continuous2": "b"}})
    assert model.conditional_parameters["mu"].terms["continuous2"].alias == "b"


def test_set_alias(data_random_n100, mock_pymc_sample):
    model = bmb.Model("continuous1 ~ continuous2 + (continuous2|categorical1)", data_random_n100)
    aliases = {
        "Intercept": "α",
        "continuous2": "β",
        "1|categorical1": "α_group",
        "continuous2|categorical1": "β_group",
        "sigma": "σ",
    }
    model.set_alias(aliases)
    model.build()
    new_names = {"α", "β", "α_group", "α_group_σ", "β_group", "β_group_σ", "σ"}
    assert new_names.issubset(set(model.backend.model.named_vars))


@pytest.mark.parametrize("sparse_dot", [False, True])
@pytest.mark.parametrize(
    "formula,aliases,expected_names",
    [
        (
            "continuous1 ~ (1|categorical1)",
            {"sigma": "sd"},
            {"1|categorical1_sd"},
        ),
        (
            "continuous1 ~ continuous2 + (1 + continuous2|categorical1)",
            {"sigma": "group_sd"},
            {"1|categorical1_group_sd", "continuous2|categorical1_group_sd"},
        ),
        (
            "continuous1 ~ (1|categorical1) + (1|categorical2)",
            {
                "1|categorical1": "by_categorical1",
                "1|categorical2": "by_categorical2",
                "sigma": "sd",
            },
            {"by_categorical1_sd", "by_categorical2_sd"},
        ),
    ],
)
def test_group_specific_hyperprior_aliases(
    data_random_n100, monkeypatch, sparse_dot, formula, aliases, expected_names
):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    model = bmb.Model(formula, data_random_n100)
    model.set_alias(aliases)
    model.build()

    assert expected_names.issubset(model.backend.model.named_vars)


def test_transformed_response_accepts_its_full_name_as_an_alias():
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "status": ["none", "right", "none"]})
    model = bmb.Model("censored(y, status) ~ 1", data)
    model.set_alias({"censored(y, status)": "outcome"})

    assert model.response_term.label == "outcome"


def test_alias_unknown_names_types_and_collisions():
    model = nonlinear_alias_model(groups=True)

    with pytest.raises(ValueError, match="'absent' is not a parameter of the model"):
        model.set_alias({"absent": {"Intercept": "other"}})

    with pytest.warns(UserWarning, match="their aliases were not assigned: missing"):
        model.set_alias({"a": {"missing": "unused"}})

    with pytest.raises(AssertionError, match="Alias must be a string"):
        model.set_alias({"mu": {"mu": 5}})

    with pytest.raises(ValueError, match="must be a dictionary"):
        model.set_alias("a")
    model.set_alias({"a": {"a": "mu"}})

    with pytest.raises(ValueError, match="already exists"):
        model.build()


def test_nonlinear_coefficient_alias():
    model = bmb.Model(exponential_formula(), linear_data(), priors=exponential_priors())

    model.set_alias({"a": {"Intercept": "a0"}})
    model.build()
    assert "a0" in model.backend.model.named_vars
    assert "a_Intercept" not in model.backend.model.named_vars
