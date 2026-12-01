import pandas as pd
from bambi.parameters import MarginalCoefficient
from tests.helpers import exponential_formula, exponential_priors, linear_data, normal_prior
from tests.bambi.integration.helpers import nonlinear_alias_model

import pytest
import bambi as bmb


def test_alias_equal_to_name(data_random_n100):
    model = bmb.Model("continuous1 ~ 1 + continuous2", data_random_n100)
    model.build()
    original_names = set(model.backend.model.named_vars)

    model.set_alias({"sigma": "sigma"})
    model.build()

    assert set(model.backend.model.named_vars) == original_names


def test_set_alias_warnings(data_random_n100):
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


def test_alias_unknown_names_and_types(data_random_n100):
    formula = bmb.Formula(
        "continuous1 ~ a * continuous2", "a ~ 1 + (1 | categorical1)", nlpars=("a",)
    )
    model = bmb.Model(formula, data_random_n100, center_predictors=True, noncentered=True)

    with pytest.raises(ValueError, match="'absent' is not a parameter of the model"):
        model.set_alias({"absent": {"Intercept": "other"}})

    with pytest.warns(UserWarning, match="their aliases were not assigned: missing"):
        model.set_alias({"a": {"missing": "unused"}})

    with pytest.raises(AssertionError, match="Alias must be a string"):
        model.set_alias({"mu": {"mu": 5}})

    with pytest.raises(ValueError, match="must be a dictionary"):
        model.set_alias("a")

    with pytest.raises(TypeError, match="The alias for 'sigma' must be a string"):
        model.set_alias({"sigma": {"sigma": "noise"}})


def test_set_alias(data_random_n100):
    model = bmb.Model("continuous1 ~ continuous2 + (continuous2|categorical1)", data_random_n100)
    model.build()
    original_backend = model.backend.model
    aliases = {
        "Intercept": "α",
        "continuous2": "β",
        "1|categorical1": "α_group",
        "continuous2|categorical1": "β_group",
        "sigma": "σ",
        "mu": "mean",
        "continuous1": "outcome",
    }
    model.set_alias(aliases)
    assert not model.built
    model.build()
    backend = model.backend.model
    assert model.built
    assert backend is not original_backend
    new_names = {"α", "β", "α_group", "α_group_σ", "β_group", "β_group_σ", "σ", "mean", "outcome"}
    assert new_names <= backend.named_vars.keys()
    assert (
        not {
            "Intercept",
            "continuous2",
            "1|categorical1",
            "continuous2|categorical1",
            "sigma",
            "mu",
            "continuous1",
            "continuous1_data",
        }
        & backend.named_vars.keys()
    )
    assert {"β_data", "continuous2_data", "outcome_data"} <= backend.named_vars.keys()
    assert backend.observed_RVs[0].name == "outcome"

    with pytest.warns(UserWarning, match="their aliases were not assigned: missing"):
        model.set_alias({"continuous2": "slope", "missing": "unused"})
    assert not model.built
    model.build()
    backend = model.backend.model
    assert {"slope", "slope_data"} <= backend.named_vars.keys()
    assert not {"β", "β_data", "unused"} & backend.named_vars.keys()
    assert new_names - {"β"} <= backend.named_vars.keys()


def test_transformed_response_full_name_alias_reaches_backend():
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "status": ["none", "right", "none"]})
    model = bmb.Model("censored(y, status) ~ 1", data)
    model.set_alias({"censored(y, status)": "outcome"})
    model.build()

    backend = model.backend.model
    assert backend.observed_RVs[0].name == "outcome"
    assert "outcome" in backend.named_vars
    assert not {"y", "censored(y, status)"} & backend.named_vars.keys()


def test_categorical_interaction_aliases():
    data = pd.DataFrame(
        {
            "vote": ["clinton", "dole"] * 3,
            "age": [20, 30, 40, 50, 60, 70],
            "party_id": ["democrat", "independent", "republican"] * 2,
        }
    )
    model = bmb.Model("vote[clinton] ~ age + age:party_id", data, family="bernoulli")
    model.set_alias({"age": "β", "Intercept": "α", "age:party_id": "γ", "vote": "y", "p": "mean"})
    model.build()
    backend = model.backend.model

    assert {variable.name for variable in backend.unobserved_RVs} == {
        "α",
        "α_centered",
        "β",
        "γ",
        "mean",
    }
    assert [variable.name for variable in backend.observed_RVs] == ["y"]
    assert backend.named_vars_to_dims["mean"] == ("__obs__",)
    (interaction_dim,) = backend.named_vars_to_dims["γ"]
    assert backend.coords[interaction_dim] == ("independent", "republican")


def test_alias_collision_is_rejected_by_backend():
    model = nonlinear_alias_model(groups=True, auxiliary=False)
    model.set_alias({"a": {"a": "mu"}})

    with pytest.raises(ValueError, match="already exists"):
        model.build()


@pytest.mark.parametrize(
    "formula, aliases, expected_names, sparse_dot",
    [
        (
            "continuous1 ~ (1|categorical1)",
            {"sigma": "sd"},
            {"1|categorical1_sd"},
            False,
        ),
        (
            "continuous1 ~ continuous2 + (1 + continuous2|categorical1)",
            {"sigma": "group_sd"},
            {"1|categorical1_group_sd", "continuous2|categorical1_group_sd"},
            False,
        ),
        (
            "continuous1 ~ continuous2 + (1 + continuous2|categorical1)",
            {"sigma": "group_sd"},
            {"1|categorical1_group_sd", "continuous2|categorical1_group_sd"},
            True,
        ),
        (
            "continuous1 ~ (1|categorical1) + (1|categorical2)",
            {
                "1|categorical1": "by_categorical1",
                "1|categorical2": "by_categorical2",
                "sigma": "sd",
            },
            {"by_categorical1_sd", "by_categorical2_sd"},
            True,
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


def test_nonlinear_coefficient_alias():
    model = bmb.Model(exponential_formula(), linear_data(), priors=exponential_priors())

    model.set_alias({"a": {"Intercept": "a0"}})
    model.build()
    assert "a0" in model.backend.model.named_vars
    assert "a_Intercept" not in model.backend.model.named_vars


def test_set_distributional_aliases(data_random_n100):
    formula = bmb.Formula("continuous1 ~ continuous2", "sigma ~ continuous2")
    model = bmb.Model(formula, data_random_n100)
    aliases = {
        "continuous1": "response",
        "mu": {"Intercept": "mu_a", "continuous2": "mu_b"},
        "sigma": {"Intercept": "sigma_a", "continuous2": "sigma_b", "sigma": "s"},
    }
    model.set_alias(aliases)
    model.build()
    backend = model.backend.model
    assert {"mu_a", "mu_b", "sigma_a", "sigma_b", "s", "response"} <= backend.named_vars.keys()
    assert (
        not {
            "Intercept",
            "continuous2",
            "sigma_Intercept",
            "sigma_continuous2",
            "sigma",
            "continuous1",
        }
        & backend.named_vars.keys()
    )
    assert backend.observed_RVs[0].name == "response"


@pytest.mark.parametrize("auxiliary, bare", [(False, True), (True, False)])
def test_nonlinear_aliases_survive_prior_update(auxiliary, bare):
    model = nonlinear_alias_model(auxiliary=auxiliary, bare=bare)
    model.build()
    model.set_alias(
        {
            "mu": {"mu": "mean"},
            "a": "a0",
            "sigma": (
                {"sigma": "noise", "Intercept": "s0", "z": "noise_z"} if auxiliary else "noise"
            ),
            "y": "response",
        }
    )
    assert not model.built
    model.build()

    if not bare:
        assert "mean__x_data" in model.backend.model.named_vars
        assert "mu__x_data" not in model.backend.model.named_vars
    names = model.backend.model.named_vars
    assert {"a0", "noise"} <= names.keys()
    assert not {"a", "sigma"} & names.keys()
    if auxiliary:
        assert {"s0", "noise_z"} <= names.keys()
    assert "a0" in str(model)
    model.set_priors({"a": bmb.Prior("Normal", mu=0.4, sigma=0.2)})
    model.build()
    coefficient = model.parameters["mu"].nonlinear_coefficients["a"]
    assert coefficient.prior.args["mu"] == 0.4
    assert "a0" in model.backend.model.named_vars


@pytest.mark.parametrize("prior", [normal_prior(), 0.5])
def test_marginal_coefficient_alias_and_prior_update(prior):
    model = bmb.Model(bmb.Formula("y ~ a * x", nlpars=("a",)), linear_data(), priors={"a": prior})
    coefficient = model.parameters["mu"].nonlinear_coefficients["a"]
    assert isinstance(coefficient, MarginalCoefficient)
    model.set_alias({"a": "slope"})
    model.build()
    assert "slope" in str(model)
    assert "a_Intercept" not in model.backend.model.named_vars
    assert model.backend.model["slope"].ndim == 0
    model.set_priors({"a": bmb.Prior("Normal", mu=0.7, sigma=0.2)})
    assert coefficient.prior.args == {"mu": 0.7, "sigma": 0.2}
    model.build()
    assert "slope" in model.backend.model.named_vars
