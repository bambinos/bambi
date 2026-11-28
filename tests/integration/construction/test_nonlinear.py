from tests.integration.helpers import vector_parent_data
from tests.integration.helpers import ordinal_nonlinear_data
from tests.integration.helpers import nonlinear_auxiliary_formula
from tests.integration.helpers import nonlinear_auxiliary_data
from tests.integration.helpers import golf_parameter_values
import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr
import bambi as bmb
from bambi.utils import prepare_new_data
from bambi.parameters import (
    ConditionalCoefficient,
    ConditionalParameter,
    MarginalCoefficient,
    MarginalParameter,
)
from tests.helpers import (
    assert_ip_dlogp,
    censored_nonlinear_data,
    censored_nonlinear_model,
    competing_risks_nonlinear_data,
    exponential_formula,
    exponential_priors,
    join_vector_response,
    linear_data,
    normal_prior,
    vector_normal_data,
    vector_normal_family,
    vector_student_t_family,
    weighted_nonlinear_data,
    weighted_nonlinear_model,
)
import pytensor.tensor as pt
from bambi.families.types import DimType, ParamSpec
from bambi.parameters import ConditionalCoefficient, MarginalCoefficient
from tests.helpers import (
    assert_ip_dlogp,
    join_vector_response,
    linear_data,
    normal_prior,
    vector_normal_data,
    vector_student_t_family,
    weighted_nonlinear_data,
    weighted_nonlinear_model,
)


def test_nonlinear_coefficients_are_owned_by_expression_parameters(nonlinear_ownership_data):
    data = nonlinear_ownership_data
    formula = bmb.Formula("y ~ a * x", "sigma ~ sqrt(a ** 2 + 0.1)", nlpars=("a",))

    model = bmb.Model(formula, data)

    mu = model.parameters["mu"]
    sigma = model.parameters["sigma"]
    assert isinstance(mu, ConditionalParameter)
    assert isinstance(sigma, ConditionalParameter)
    assert mu.is_nonlinear
    assert sigma.is_nonlinear
    assert model.parameter_graph.nodes["mu"] is mu
    assert model.parameter_graph.nodes["sigma"] is sigma
    assert set(mu.nonlinear_coefficients) == {"a"}
    assert set(sigma.nonlinear_coefficients) == {"a"}
    assert mu.nonlinear_coefficients["a"] is sigma.nonlinear_coefficients["a"]
    assert not hasattr(model, "_nonlinear_predictors")
    assert not hasattr(model, "nonlinear_predictors")
    assert not hasattr(model, "additive_parameters")


def test_nonlinear_auxiliary_owns_its_coefficient(nonlinear_ownership_data):
    formula = bmb.Formula(
        "y ~ b * x",
        "sigma ~ exp(sigma_b * x)",
        nlpars=("b", "sigma_b"),
    )

    model = bmb.Model(formula, nonlinear_ownership_data)
    model.build()

    mu = model.parameters["mu"]
    sigma = model.parameters["sigma"]
    assert set(mu.nonlinear_coefficients) == {"b"}
    assert set(sigma.nonlinear_coefficients) == {"sigma_b"}
    assert "b" in model.backend.model.named_vars
    assert "sigma_b" in model.backend.model.named_vars


def test_intermediate_expression_owns_its_direct_coefficients(nonlinear_ownership_data):
    data = nonlinear_ownership_data
    formula = bmb.Formula(
        "y ~ eta * x",
        "eta ~ a + b * z",
        nlpars=("eta", "b", "a"),
    )

    model = bmb.Model(formula, data)

    mu = model.parameters["mu"]
    eta = model.parameter_graph.nodes["eta"]
    assert eta not in model.parameters.values()
    assert mu.nonlinear_coefficients["eta"] is eta
    assert set(eta.nonlinear_coefficients) == {"a", "b"}
    assert model.parameter_graph.order.index("eta") < model.parameter_graph.order.index("mu")


def test_additive_and_marginal_likelihood_parameters_keep_their_roles(
    nonlinear_ownership_data,
):
    data = nonlinear_ownership_data
    conditional = bmb.Model(bmb.Formula("y ~ a * x", "sigma ~ z", nlpars=("a",)), data)
    marginal = bmb.Model(bmb.Formula("y ~ a * x", nlpars=("a",)), data)

    sigma = conditional.parameters["sigma"]
    assert isinstance(sigma, ConditionalParameter)
    assert not sigma.is_nonlinear
    assert set(sigma.terms) == {"Intercept", "z"}
    assert isinstance(marginal.parameters["sigma"], MarginalParameter)


def test_one_edge_parameter_dependency_matches_direct_calculation():
    data = pd.DataFrame({"y": [0.2, 0.3, 0.4], "x": [1.0, 2.0, 3.0]})
    formula = bmb.Formula("y ~ a * x", "sigma ~ a ** 2 + 0.1", nlpars=("a",))
    model = bmb.Model(formula, data, center_predictors=False)
    model.build()
    draws = xr.Dataset({"a": (("chain", "draw"), [[0.5, -0.25]])})

    with model.backend.model:
        actual = pm.compute_deterministics(draws, var_names=["sigma"], progressbar=False)

    expected = np.exp(draws.a**2 + 0.1).values[..., None]
    np.testing.assert_allclose(actual.sigma, np.broadcast_to(expected, actual.sigma.shape))


def test_nonlinear_parameter_dag_matches_golf_calculation(
    nonlinear_parameter_dag_model, nonlinear_parameter_dag_draws
):
    model = nonlinear_parameter_dag_model
    with model.backend.model:
        actual = pm.compute_deterministics(
            nonlinear_parameter_dag_draws, var_names=["mu", "sigma"], progressbar=False
        )
    expected_mu, expected_sigma = golf_parameter_values(nonlinear_parameter_dag_draws, model.data)

    np.testing.assert_allclose(actual.mu, expected_mu)
    np.testing.assert_allclose(actual.sigma, expected_sigma)


def test_exponential_log_density_matches_direct_pymc(nonlinear_exponential_model):
    data = nonlinear_exponential_model.data
    with pm.Model(coords={"__obs__": np.arange(len(data))}) as reference:
        x = pm.Data("x", data["x"], dims="__obs__")
        z = pm.Data("z", data["z"], dims="__obs__")
        a_intercept = pm.Normal("a_Intercept", mu=0, sigma=2)
        a_z = pm.Normal("a_z", mu=0, sigma=1)
        b = pm.Normal("b", mu=1, sigma=2)
        k = pm.LogNormal("k", mu=0, sigma=0.5)
        sigma = pm.HalfNormal("sigma", sigma=1)
        mu = a_intercept + a_z * z + b * pm.math.exp(-k * x)
        pm.Normal("y", mu=mu, sigma=sigma, observed=data["y"], dims="__obs__")

    actual_logp = nonlinear_exponential_model.backend.model.compile_logp()
    expected_logp = reference.compile_logp()
    for a_intercept, a_z, b, k, sigma in [(0.4, 0.2, 1.5, 0.8, 0.3), (-0.2, 0.5, 2, 1.2, 0.7)]:
        point = {
            "a_Intercept": np.array(a_intercept),
            "a_z": np.array(a_z),
            "b": np.array(b, dtype=float),
            "k_log__": np.log(k),
            "sigma_log__": np.log(sigma),
        }
        np.testing.assert_allclose(actual_logp(point), expected_logp(point))


@pytest.mark.parametrize("coefficient_formula", [None, "a ~ 1", "a ~ 0 + 1"])
def test_nonlinear_coefficient_type_depends_on_formula(coefficient_formula):
    prior = normal_prior()
    additionals = ()
    coefficient_prior = prior
    if coefficient_formula is not None:
        additionals = (coefficient_formula,)
        coefficient_prior = {"Intercept": prior}
    model = bmb.Model(
        bmb.Formula("y ~ a * x", *additionals, nlpars=("a",)),
        linear_data(),
        priors={"a": coefficient_prior},
    )
    coefficient = model.parameter_graph.nonlinear_coefficients["a"]
    if coefficient_formula is None:
        assert isinstance(coefficient, MarginalCoefficient)
    else:
        assert isinstance(coefficient, ConditionalCoefficient)
        assert set(coefficient.terms) == {"Intercept"}
        assert coefficient.terms["Intercept"].prior.args == prior.args
    model.build()
    if coefficient_formula is None:
        assert "a_Intercept" not in model.backend.model.named_vars
    else:
        assert "a_Intercept" in model.backend.model.named_vars


def test_invalid_family_link_remains_rejected():
    with pytest.raises(ValueError, match="cannot be used"):
        bmb.Model(
            bmb.Formula("y ~ a", nlpars=("a",)),
            pd.DataFrame({"y": [0, 1]}),
            family="poisson",
            link="logit",
        )


@pytest.mark.parametrize(
    ("additionals", "order"),
    [((), ("sigma", "mu")), (("sigma ~ z",), ("mu", "sigma"))],
)
def test_additive_model_dependency_graph(additionals, order):
    model = bmb.Model(bmb.Formula("y ~ x", *additionals), linear_data())

    assert set(model.parameter_graph.nodes) == set(model.parameters)
    for name, parameter in model.parameters.items():
        assert model.parameter_graph.nodes[name] is parameter
    assert model.parameter_graph.dependencies == {"mu": (), "sigma": ()}
    assert model.parameter_graph.order == order
    assert model.parameter_graph.expression_nodes == {}
    assert model.parameter_graph.nonlinear_coefficients == {}


@pytest.mark.parametrize(
    "rhs, expected_terms, expected_covariates",
    [
        ("nl(exp(b * x) + x) + z", {"Intercept", "z"}, {"x", "z"}),
        (
            "z - exp(b * x) + (1 + x | group)",
            {"Intercept", "z", "1|group", "x|group"},
            {"x", "z", "group"},
        ),
        ("0 + nl(b * x) + x:z", {"x:z"}, {"x", "z"}),
        ("nl(b * x) - 1", set(), {"x"}),
    ],
)
def test_mixed_predictor_terms_and_ownership(rhs, expected_terms, expected_covariates):
    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "x": [0.0, 1.0, 2.0, 3.0],
            "z": [1.0, 0.0, 3.0, 2.0],
            "group": ["a", "a", "b", "b"],
        }
    )
    model = bmb.Model(bmb.Formula(f"y ~ {rhs}", nlpars=("b",)), data)
    parent = model.parameters["mu"]
    assert set(parent.terms) == expected_terms
    assert set(parent.nonlinear_coefficients) == {"b"}
    assert parent.data_names == ("x",)
    assert set(model.get_covariates()) == expected_covariates
    model.build()
    assert "nl" not in model.backend.model.named_vars


def test_mixed_predictor_missing_rows_are_aligned():
    data = pd.DataFrame(
        {"y": [1.0, 2.0, 3.0, 4.0], "x": [0.0, np.nan, 2.0, 3.0], "z": [1.0, 0.0, np.nan, 2.0]}
    )
    formula = bmb.Formula("y ~ nl(b * x) + z", nlpars=("b",))
    with pytest.raises(ValueError, match="2 incomplete rows"):
        bmb.Model(formula, data)
    model = bmb.Model(formula, data, dropna=True)
    assert list(model.data.index) == [0, 3]
    assert len(model.parameters["mu"].design.common.design_matrix) == 2
    model.build()


@pytest.mark.parametrize(
    ("main", "additionals", "message"),
    [
        ("y ~ mu + a * x", (), "cannot depend on themselves.*mu"),
        ("y ~ sigma * a", ("sigma ~ mu + 1",), "mu -> sigma -> mu"),
        (
            "y ~ a * x",
            ("a ~ sigma", "sigma ~ mu + 1"),
            "mu -> a -> sigma -> mu",
        ),
        (
            "y ~ a * x",
            ("sigma ~ 0 + nl(mu + unknown)",),
            "No nonlinear parameter formula or data column.*unknown",
        ),
    ],
)
def test_parameter_dependency_validation(main, additionals, message):
    formula = bmb.Formula(main, *additionals, nlpars=("a",))
    with pytest.raises(ValueError, match=message):
        bmb.Model(formula, linear_data())


@pytest.mark.parametrize("mu", [0.5, np.nan])
def test_likelihood_parameter_and_expression_data_collision_is_rejected(mu):
    data = linear_data().assign(mu=mu)
    formula = bmb.Formula("y ~ a * x", "sigma ~ nl(mu) + z", nlpars=("a",))

    with pytest.raises(ValueError, match="parameter names must not also be data columns.*mu"):
        bmb.Model(formula, data)


def test_predictor_dependent_parameter_builds_expected_graph():
    data = linear_data()
    model = bmb.Model(exponential_formula(), data, priors=exponential_priors())
    model.build()

    assert_ip_dlogp(model)
    coefficients = model.parameters["mu"].nonlinear_coefficients
    assert set(coefficients) == {"a", "b", "k"}
    assert set(coefficients["a"].terms) == {"Intercept", "z"}
    assert isinstance(coefficients["b"], MarginalCoefficient)
    assert isinstance(coefficients["k"], MarginalCoefficient)
    assert model.backend.model.named_vars_to_dims["mu"] == ("__obs__",)
    assert model.backend.model.named_vars_to_dims["a"] == ("__obs__",)
    assert model.backend.model.named_vars_to_dims["mu__x_data"] == ("__obs__",)
    assert {"a_Intercept", "a_z", "b", "k"} <= set(model.backend.model.named_vars)


@pytest.mark.parametrize(
    "formula, error",
    [
        (
            bmb.Formula("y ~ 0 + nl(a + b * x)", nlpars=("b",)),
            "No nonlinear parameter formula or data column",
        ),
        (
            bmb.Formula("y ~ a + x", nlpars=("a", "b")),
            "not used by the expression",
        ),
        (
            bmb.Formula("y ~ 0 + nl(a + unknown)", nlpars=("a",)),
            "No nonlinear parameter formula or data column",
        ),
    ],
)
def test_validation_errors(formula, error):
    with pytest.raises(ValueError, match=error):
        bmb.Model(formula, linear_data())


@pytest.mark.parametrize(
    "additionals",
    [("a ~ 1 + b",), ("a ~ 1", "sigma ~ 1 + b")],
)
def test_data_name_collision_is_reported_before_parameter_dependency(additionals):
    data = linear_data()
    data["b"] = 1.0
    formula = bmb.Formula("y ~ a + b * x", *additionals, nlpars=("a", "b"))

    with pytest.raises(ValueError, match=r"must not also be data columns: \['b'\]"):
        bmb.Model(formula, data)


def test_malformed_expression():
    formula = bmb.Formula("y ~ a +", nlpars=("a",))
    with pytest.raises(ValueError, match="Malformed nonlinear expression"):
        bmb.Model(formula, linear_data())


@pytest.mark.parametrize("unknown", [False, True])
def test_nonnumeric_expression_data(unknown):
    data = linear_data()
    data["label"] = "a"
    expression = "a + label + unknown" if unknown else "a + label"
    formula = bmb.Formula(f"y ~ 0 + nl({expression})", nlpars=("a",))

    with pytest.raises(ValueError, match="Nonlinear expression data must be numeric") as error:
        bmb.Model(formula, data)
    if unknown:
        assert "No nonlinear parameter formula or data column" in str(error.value)
        assert "unknown" in str(error.value)


@pytest.mark.parametrize("formula", ["y ~ x", "y ~ log(sigma)"])
def test_additive_model_accepts_likelihood_parameter_names_in_data(formula):
    data = linear_data().assign(sigma=np.linspace(0.1, 1, 30), mu=np.nan)
    model = bmb.Model(formula, data)
    model.build()
    assert not model.parameter_graph.expression_nodes
    assert len(model.data) == len(data)


def test_likelihood_parameter_covariate_respects_dropna():
    data = pd.DataFrame({"y": [1.0, 2.0, 3.0], "sigma": [np.nan, 0.5, 1.0]})
    model = bmb.Model("y ~ log(sigma)", data, dropna=True)
    model.build()
    assert model.data.index.tolist() == [1, 2]
    np.testing.assert_allclose(
        model.parameters["mu"].terms["log(sigma)"].data.ravel(), np.log([0.5, 1.0])
    )


@pytest.mark.parametrize(
    ("linear_formula", "missing_column"),
    [("group + (x | group)", "group"), ("(x | group)", "x")],
)
def test_prepare_new_data_missing_groups_do_not_hide_missing_predictors(
    linear_formula, missing_column
):
    training = pd.DataFrame({"y": [1, 2, 1, 2], "x": [1, 2, 3, 4], "group": ["a", "a", "b", "b"]})
    model = bmb.Model(f"y ~ {linear_formula}", training)
    data = pd.DataFrame({"group": ["a", "b"], "x": [1.0, 2.0]})
    data.loc[0, missing_column] = None

    with pytest.raises(ValueError, match="1 incomplete row"):
        prepare_new_data(model, data)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_prepare_new_data_checks_response_only_when_requested(nonlinear, monkeypatch):
    training = pd.DataFrame({"y": [1, 2, 1, 2], "x": [1, 2, 3, 4], "group": ["a", "a", "b", "b"]})
    data = pd.DataFrame({"y": [1.0, np.nan], "x": [1.0, 2.0], "group": ["a", None]})
    original = data.copy(deep=True)
    if nonlinear:
        formula = bmb.Formula("y ~ a*x + (1 | group)", "a ~ 1", nlpars=("a",))
    else:
        formula = bmb.Formula("y ~ x + (1 | group)")
    model = bmb.Model(formula, training)
    monkeypatch.setattr(
        "formulae.model_description", lambda *_: pytest.fail("New data must not reparse formulas")
    )

    prepared = prepare_new_data(model, data)

    assert prepared.index.tolist() == [0, 1]
    assert prepared.group.dtype == "category"
    pd.testing.assert_frame_equal(data, original)
    with pytest.raises(ValueError, match="1 incomplete row"):
        prepare_new_data(model, data, include_response=True)


@pytest.mark.parametrize("kind", ["linear", "nonlinear", "nonlinear_auxiliary"])
def test_dropna_aligns_all_model_inputs(kind):
    data = linear_data(8)
    data.index = [4, 4, 2, 2, 9, 9, 1, 1]
    data["group"] = ["g", "h"] * 4
    data["unused"] = np.nan
    for row, column in enumerate(["y", "x", "z", "group"]):
        data.iloc[row, data.columns.get_loc(column)] = np.nan
    original = data.copy(deep=True)
    if kind == "linear":
        formula = bmb.Formula("y ~ x", "sigma ~ z + (1 | group)")
    elif kind == "nonlinear_auxiliary":
        formula = bmb.Formula(
            "y ~ a * x", "a ~ 1 + (1 | group)", "sigma ~ z + (1 | group)", nlpars=("a",)
        )
    else:
        formula = bmb.Formula(
            "y ~ a + b * x", "a ~ 1 + z", "b ~ 1 + (1 | group)", nlpars=("a", "b")
        )
    model = bmb.Model(formula, data, dropna=True)
    model.build()

    expected = data.iloc[4:].copy()
    expected["group"] = expected["group"].astype("category")
    pd.testing.assert_frame_equal(model.data, expected)
    pd.testing.assert_frame_equal(data, original)
    np.testing.assert_array_equal(model.response_term.data, data.y.iloc[4:])
    if kind == "nonlinear":
        coefficient = model.parameters["mu"].nonlinear_coefficients["a"]
    else:
        coefficient = model.parameters["sigma"]
    np.testing.assert_array_equal(coefficient.terms["z"].data, data.z.iloc[4:])
    assert_ip_dlogp(model)
    with pytest.raises(ValueError, match="incomplete rows"):
        bmb.Model(formula, data)


@pytest.mark.parametrize("column", ["successes", "attempts", "x"])
def test_dropna_aligns_nonlinear_proportion_inputs(column):
    data = pd.DataFrame(
        {
            "successes": [6.0, 13.0, 18.0],
            "attempts": [59.0, 60.0, 62.0],
            "x": [0.1, 0.2, 0.3],
        }
    )
    data.loc[0, column] = np.nan
    formula = bmb.Formula("prop(successes, attempts) ~ normal_cdf(a + b * x)", nlpars=("a", "b"))

    model = bmb.Model(formula, data, family="binomial", link="identity", dropna=True)
    model.build()

    pd.testing.assert_frame_equal(model.data, data.iloc[1:])
    np.testing.assert_array_equal(model.response_term.data, data.loc[1:, ["successes", "attempts"]])
    np.testing.assert_array_equal(model.backend.model["p__x_data"].get_value(), data.x.iloc[1:])


@pytest.mark.parametrize("column", ["y", "x", "z"])
def test_missing_model_inputs_raise_without_dropna(column):
    data = linear_data()
    data.loc[0, column] = np.nan
    with pytest.raises(ValueError, match="incomplete rows"):
        bmb.Model(exponential_formula(), data)


def test_dropna_rejects_no_complete_observations():
    data = linear_data()
    data["x"] = np.nan
    with pytest.raises(ValueError, match="complete observation"):
        bmb.Model(exponential_formula(), data, dropna=True)


@pytest.mark.parametrize(("rhs", "error"), [("I(b ** 2)", "function 'I'"), ("(1 | b)", "BitOr")])
def test_parameter_dependent_formula_requires_nonlinear_expression_syntax(rhs, error):
    formula = bmb.Formula("y ~ a + b * x", f"a ~ {rhs}", nlpars=("a", "b"))
    with pytest.raises(ValueError, match=error):
        bmb.Model(formula, linear_data())


@pytest.mark.parametrize("name", ["mu", "sigma", "exp", "sin", "normal_cdf", "x"])
def test_reserved_parameter_names_are_rejected(name):
    formula = bmb.Formula(f"y ~ {name}", nlpars=(name,))
    with pytest.raises(ValueError, match="names must not"):
        bmb.Model(formula, linear_data())


def test_dropna_aligns_nonlinear_expression_and_weighted_response():
    data = weighted_nonlinear_data().assign(z=[0.0, np.nan, 0.5, -0.5])
    model = weighted_nonlinear_model(data, dropna=True)

    assert len(model.response_term.data) == 3
    np.testing.assert_array_equal(
        model.response_term.data[:, 0], data.y.dropna().to_numpy()[[0, 2, 3]]
    )
    np.testing.assert_array_equal(
        model.response_term.data[:, 1], data.w.dropna().to_numpy()[[0, 2, 3]]
    )
    np.testing.assert_array_equal(model.data.index, [0, 2, 3])


def test_dropna_aligns_nonlinear_expression_and_censored_response():
    data = censored_nonlinear_data(("left", "right", "none", "right")).assign(
        z=[0.0, np.nan, 0.5, -0.5]
    )
    model = censored_nonlinear_model(data, dropna=True)

    assert len(model.response_term.data) == 3
    np.testing.assert_array_equal(model.response_term.data[:, 0], data.y.iloc[[0, 2, 3]])
    np.testing.assert_array_equal(model.response_term.data[:, 1], [-1, 0, 1])
    np.testing.assert_array_equal(model.data.index, [0, 2, 3])


@pytest.mark.parametrize(
    "family",
    ["exponential", "weibull", "weibull_ph", "lognormal", "loglogistic", "gamma", "wald"],
)
def test_nonlinear_competing_risks_families_build(family):
    data = competing_risks_nonlinear_data()
    formula = bmb.Formula(
        "risks(time, status, cause) ~ nl(rate*x)", "rate ~ 1 + z", nlpars=("rate",)
    )
    model = bmb.Model(formula, data, family=family, link="log" if family == "gamma" else None)

    model.build()

    parent = model.family.likelihood.parent
    assert model.backend.model.named_vars_to_dims[parent] == ("__obs__", "cause_dim")
    assert np.isfinite(model.backend.model.compile_logp()(model.backend.model.initial_point()))


def test_nonlinear_numeric_vector_response_accepts_one_hot_encoding():
    data = pd.DataFrame({"y": pd.Categorical(["a", "b", "a"])})
    model = bmb.Model(bmb.Formula("y ~ 0 + nl(0.7)"), data, family=vector_normal_family())
    model.build()
    np.testing.assert_array_equal(
        model.backend.model["y_data"].get_value(), [[1, 0], [0, 1], [1, 0]]
    )
    assert_ip_dlogp(model)


@pytest.mark.parametrize(
    ("formula", "coefficient"),
    [
        (
            bmb.Formula(
                "join(y1, y2) ~ 0 + nl(rate*x)",
                "nu ~ 0 + nl(rate*z)",
                "rate ~ 1",
                nlpars=("rate",),
            ),
            "rate",
        ),
        (
            bmb.Formula(
                "join(y1, y2) ~ 0 + nl(rate*x)",
                "nu ~ 0 + nl(rate*z)",
                "rate ~ 1 + z",
                nlpars=("rate",),
            ),
            "rate",
        ),
        (
            bmb.Formula(
                "join(y1, y2) ~ 0 + nl(k*x)",
                "nu ~ 0 + nl(k)",
                "k ~ 0 + z + nl(rate*x)",
                "rate ~ 0 + z",
                nlpars=("k", "rate"),
            ),
            "k",
        ),
        (
            bmb.Formula(
                "join(y1, y2) ~ 0 + nl(rate*x)",
                "nu ~ 0 + nl(k)",
                "k ~ 0 + nl(j*x)",
                "j ~ 0 + nl(rate*z)",
                "rate ~ 1 + z",
                nlpars=("k", "j", "rate"),
            ),
            "rate",
        ),
    ],
)
def test_conditional_coefficient_is_shared_across_scalar_and_vector_consumers(formula, coefficient):
    model = bmb.Model(
        formula,
        vector_normal_data(),
        family=vector_student_t_family(),
        extra_namespace={"join": join_vector_response},
    )
    model.build()
    assert model.backend.model.named_vars_to_dims[coefficient] == ("__obs__",)
    assert model.backend.model["mu"].ndim == 2
    assert model.backend.model["nu"].ndim == 1


@pytest.mark.parametrize("nested", [False, True])
def test_nonlinear_auxiliary_preserves_parent_priors(nested):
    data = nonlinear_auxiliary_data()
    formula = bmb.Formula("y ~ x", "sigma ~ exp(a)", nlpars=("a",))
    model = bmb.Model(formula, data)
    reference = bmb.Model("y ~ x", data)
    for name, term in reference.parameters["mu"].terms.items():
        assert model.parameters["mu"].terms[name].prior == term.prior

    slope_prior = bmb.Prior("Normal", mu=0.5, sigma=0.2)
    coefficient_prior = bmb.Prior("Normal", mu=-1, sigma=0.5)
    priors = {"mu": {"x": slope_prior}} if nested else {"x": slope_prior}
    priors["a"] = coefficient_prior
    model = bmb.Model(formula, data, priors=priors)
    assert model.parameters["mu"].terms["x"].prior.args == slope_prior.args
    coefficient = model.parameters["sigma"].nonlinear_coefficients["a"]
    assert coefficient.prior.args == coefficient_prior.args

    slope_prior = bmb.Prior("Normal", mu=1, sigma=0.3)
    coefficient_prior = bmb.Prior("Normal", mu=-0.5, sigma=0.25)
    priors = {"mu": {"x": slope_prior}} if nested else {"x": slope_prior}
    priors["a"] = coefficient_prior
    model.set_priors(priors)
    assert model.parameters["mu"].terms["x"].prior.args == slope_prior.args
    assert coefficient.prior.args == coefficient_prior.args


def test_auxiliary_priors_match_ordinary_model_and_update():
    data = nonlinear_auxiliary_data()
    nonlinear = bmb.Model(nonlinear_auxiliary_formula(), data)
    ordinary = bmb.Model(bmb.Formula("y ~ x", "sigma ~ z"), data)
    for name, term in nonlinear.parameters["sigma"].terms.items():
        assert term.prior == ordinary.parameters["sigma"].terms[name].prior
    nonlinear.set_priors({"sigma": {"z": bmb.Prior("Normal", mu=0.2, sigma=0.4)}})
    assert nonlinear.parameters["sigma"].terms["z"].prior.args["mu"] == 0.2
    nonlinear.build()
    with pytest.warns(UserWarning, match="sigma.unknown"):
        nonlinear.set_priors({"sigma": {"unknown": bmb.Prior("Normal", mu=0, sigma=1)}})
    with pytest.raises(ValueError, match="must be a dictionary"):
        bmb.Model(
            nonlinear_auxiliary_formula(),
            data,
            priors={"sigma": bmb.Prior("HalfNormal", sigma=1)},
        )


def test_constant_parameters_match_linear_regression():
    data = linear_data()
    nonlinear = bmb.Model(
        bmb.Formula("y ~ a + b * x", nlpars=("a", "b")),
        data,
        priors={
            "a": normal_prior(),
            "b": normal_prior(),
        },
        center_predictors=False,
    )
    linear = bmb.Model(
        "y ~ x",
        data,
        priors={"Intercept": normal_prior(), "x": normal_prior()},
        center_predictors=False,
    )
    nonlinear.build()
    linear.build()

    nonlinear_draws = xr.Dataset(
        {
            "a": (("chain", "draw"), [[1.25]]),
            "b": (("chain", "draw"), [[-0.75]]),
            "sigma": (("chain", "draw"), [[1.0]]),
        }
    )
    linear_draws = xr.Dataset(
        {
            "Intercept": (("chain", "draw"), [[1.25]]),
            "x": (("chain", "draw"), [[-0.75]]),
            "sigma": (("chain", "draw"), [[1.0]]),
        }
    )

    with nonlinear.backend.model:
        nonlinear_mu = pm.compute_deterministics(
            nonlinear_draws, var_names=["mu"], progressbar=False
        )["mu"]
    with linear.backend.model:
        linear_mu = pm.compute_deterministics(linear_draws, var_names=["mu"], progressbar=False)[
            "mu"
        ]

    xr.testing.assert_allclose(nonlinear_mu, linear_mu)


def test_omitted_constant_formulas_match_explicit_intercepts():
    data = linear_data()
    formulas = [
        bmb.Formula("y ~ a + b * x", nlpars=("a", "b")),
        bmb.Formula("y ~ a + b * x", "a ~ 1", "b ~ 1", nlpars=("a", "b")),
    ]
    draws = xr.Dataset(
        {
            "a": (("chain", "draw"), [[1.25]]),
            "b": (("chain", "draw"), [[-0.75]]),
            "sigma": (("chain", "draw"), [[1.0]]),
        }
    )
    predictions = []

    for index, formula in enumerate(formulas):
        coefficient_draws = draws
        if index == 1:
            coefficient_draws = draws.rename({"a": "a_Intercept", "b": "b_Intercept"})
        model = bmb.Model(formula, data, center_predictors=False)
        model.build()
        with model.backend.model:
            predictions.append(
                pm.compute_deterministics(
                    coefficient_draws,
                    var_names=["mu"],
                    progressbar=False,
                )["mu"]
            )

    xr.testing.assert_allclose(predictions[0], predictions[1])


@pytest.mark.parametrize(
    "family, auxiliary",
    [
        ("cumulative", "threshold"),
        ("sratio", "threshold"),
        ("cratio", "threshold"),
        ("acat", "threshold"),
        ("osm", "alpha"),
        ("osm", "delta"),
    ],
)
@pytest.mark.parametrize(
    "parent_predictor, auxiliary_predictor",
    [
        ("x", "x"),
        ("a*x", "x"),
        ("0", "0"),
        ("0", "1"),
        ("0", "a*x"),
        ("0", "x + (1 + x|group)"),
    ],
)
def test_ordinal_auxiliary_formulas(family, auxiliary, parent_predictor, auxiliary_predictor):
    data = ordinal_nonlinear_data()
    data["group"] = ["a", "a", "b", "b", "c", "c"]
    nonlinear = "a*x" in (parent_predictor, auxiliary_predictor)
    formula = bmb.Formula(
        f"y ~ {parent_predictor}",
        f"{auxiliary} ~ {auxiliary_predictor}",
        *(("a ~ 1 + z",) if nonlinear else ()),
        nlpars=("a",) if nonlinear else (),
    )
    model = bmb.Model(formula, data, family=family)
    assert auxiliary in model.conditional_parameters
    if auxiliary_predictor == "x":
        assert "x" in model.parameters[auxiliary].terms
    model.build()
    backend = model.backend.model
    auxiliary_value, probabilities = pm.draw([backend[auxiliary], backend["p"]], draws=3)
    assert auxiliary_value.shape == (3, len(data), 2)
    assert probabilities.shape == (3, len(data), 3)
    assert np.all(np.isfinite(probabilities))
    assert np.all(probabilities >= 0)
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1)
    if family == "cumulative":
        assert np.all(np.diff(auxiliary_value, axis=-1) > 0)
    if auxiliary == "delta":
        assert np.all(auxiliary_value > 0)
        np.testing.assert_allclose(auxiliary_value.sum(axis=-1), 1)
    assert np.isfinite(backend.compile_logp()(backend.initial_point()))


def test_osm_marginal_delta_uses_default_prior():
    model = bmb.Model("y ~ 0 + x", ordinal_nonlinear_data(), family="osm")
    assert model.family.link["delta"].name == "softmax"
    assert model.parameters["delta"].prior.name == "Dirichlet"
    model.build()
    delta = model.backend.model["delta"]
    assert model.backend.model.named_vars_to_dims["delta"] == ("delta_dim",)
    assert delta in model.backend.model.free_RVs
    assert delta not in model.backend.model.deterministics


@pytest.mark.parametrize("categories", [3, 4])
@pytest.mark.parametrize("explicit_link", [False, True])
def test_osm_delta_reference_logit(categories, explicit_link):
    from scipy.special import softmax

    data = ordinal_nonlinear_data()
    data["y"] = pd.Categorical(np.arange(len(data)) % categories, ordered=True)
    model = bmb.Model(
        bmb.Formula("y ~ 0 + nl(0.4*x)", "delta ~ 0 + x"),
        data,
        family="osm",
        link={"p": "logit", "alpha": "identity", "delta": "softmax"} if explicit_link else None,
    )
    assert model.family.link["delta"].name == "softmax"
    assert model.family.get_param_spec("delta").links == ["softmax"]
    model.build()
    backend = model.backend.model
    slopes = np.linspace(-0.3, 0.5, categories - 2)
    values = {"alpha": np.zeros(categories - 1), "delta_x": slopes}
    assert backend.named_vars_to_dims["delta_x"] == ("delta_dim_reduced",)
    assert backend.eval_rv_shapes()["delta_x"] == (categories - 2,)
    actual_delta, actual_probability = backend.compile_fn(
        [backend["delta"], backend["p"]], inputs=backend.free_RVs
    )(values)
    logits = np.column_stack([np.zeros(len(data)), data.x.to_numpy()[:, None] * slopes])
    expected_delta = softmax(logits, axis=-1)
    np.testing.assert_allclose(actual_delta, expected_delta)
    phi = np.column_stack(
        [np.zeros(len(data)), np.cumsum(expected_delta[:, :-1], axis=-1), np.ones(len(data))]
    )
    expected_probability = softmax(0.4 * data.x.to_numpy()[:, None] * phi, axis=-1)
    np.testing.assert_allclose(actual_probability, expected_probability)
    assert_ip_dlogp(model)


def test_nonlinear_ordinal_hsgp_uses_a_scalar_predictor():
    data = ordinal_nonlinear_data()
    model = bmb.Model(bmb.Formula("y ~ hsgp(x, m=3, c=1.5) + nl(0.2*x)"), data, family="cumulative")
    model.build()
    assert_ip_dlogp(model)
    probabilities = model.backend.model["p"].eval()
    assert probabilities.shape == (len(data), 3)
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1)


def test_nonlinear_coefficient_can_depend_on_another_coefficient():
    formula = bmb.Formula("y ~ a + b * x", "a ~ 1 + b", nlpars=("a", "b"))
    model = bmb.Model(formula, linear_data())
    model.build()
    draws = xr.Dataset(
        {
            "b": (("chain", "draw"), [[0.25, -0.5]]),
            "sigma": (("chain", "draw"), [[1.0, 1.0]]),
        }
    )

    with model.backend.model:
        actual = pm.compute_deterministics(draws, var_names=["mu"], progressbar=False)

    x = xr.DataArray(linear_data().x.to_numpy(), dims="__obs__")
    expected = 1 + draws.b + draws.b * x
    np.testing.assert_allclose(actual.mu, expected)


@pytest.mark.parametrize("auto_scale", [False, True])
def test_marginal_coefficient_matches_explicit_intercept_density(auto_scale):
    prior = bmb.Prior("Normal", mu=0.3, sigma=1.2)
    models = [
        bmb.Model(
            bmb.Formula("y ~ a * x", *additionals, nlpars=("a",)),
            linear_data(),
            priors={"a": prior, "sigma": 1.0},
            auto_scale=auto_scale,
        )
        for additionals, prior in [
            ((), prior),
            (("a ~ 1",), {"Intercept": prior}),
        ]
    ]
    for model in models:
        model.build()
    for value in (-0.5, 0.0, 1.3):
        points = [{"a": value}, {"a_Intercept": value}]
        logps = [model.backend.model.compile_logp()(point) for model, point in zip(models, points)]
        gradients = [
            model.backend.model.compile_dlogp()(point) for model, point in zip(models, points)
        ]
        np.testing.assert_allclose(*logps)
        np.testing.assert_allclose(*gradients)


def test_nl_wrapper_accepts_underscore_marginal_coefficient():
    model = bmb.Model(bmb.Formula("y ~ 0 + nl(_a * x)", nlpars=("_a",)), linear_data())
    model.build()
    assert "_a" in model.backend.model.named_vars


def test_nonlinear_weighted_response_matches_manual_logp():
    from scipy.stats import halfnorm, norm

    data = weighted_nonlinear_data()
    model = weighted_nonlinear_model(data)
    model.build()
    point = {"a_Intercept": 0.3, "a_z": -0.2, "b": 1.1, "sigma_log__": np.log(1.2)}
    sigma = np.exp(point["sigma_log__"])
    mu = point["a_Intercept"] + point["a_z"] * data.z.to_numpy() + point["b"] * data.x.to_numpy()

    actual_mu = model.backend.model.compile_fn(
        model.backend.model["mu"],
        inputs=[model.backend.model[name] for name in ("a_Intercept", "a_z", "b")],
    )({name: point[name] for name in ("a_Intercept", "a_z", "b")})
    np.testing.assert_allclose(actual_mu, mu)

    expected = np.sum(data.w * norm.logpdf(data.y, loc=mu, scale=sigma))
    expected += sum(
        norm.logpdf(point[name], loc=0, scale=2) for name in ("a_Intercept", "a_z", "b")
    )
    expected += halfnorm.logpdf(sigma, scale=1) + np.log(sigma)
    np.testing.assert_allclose(model.backend.model.compile_logp()(point), expected)


@pytest.mark.parametrize("family", ["categorical", "multinomial", "dirichlet_multinomial"])
@pytest.mark.parametrize("mixed", [False, True])
def test_nonlinear_vector_parent_matches_pymc(family, mixed):
    data = vector_parent_data()
    response = "y" if family == "categorical" else "counts(c1, c2, c3, n=n)"
    parent = "a" if family == "dirichlet_multinomial" else "p"
    size = 3 if family == "dirichlet_multinomial" else 2
    rhs = "z + nl(shared + rate * x)" if mixed else "shared + rate * x"
    formula = bmb.Formula(f"{response} ~ {rhs}", "rate ~ 1 + z", nlpars=("rate", "shared"))
    priors = {"shared": normal_prior(), "rate": {"Intercept": normal_prior(), "z": normal_prior()}}
    if mixed:
        priors[parent] = {"Intercept": normal_prior(), "z": normal_prior()}
    model = bmb.Model(formula, data, family=family, priors=priors, center_predictors=False)
    model.build()
    backend = model.backend.model
    dim = next(iter(backend.__bambi_attrs__["response_coords"]))
    coord_key = "response_coords" if size == 3 else "response_coords_reduced"
    coef_dim = next(iter(backend.__bambi_attrs__[coord_key]))
    assert backend.named_vars_to_dims["rate"] == ("__obs__",)
    assert backend.named_vars_to_dims[parent] == ("__obs__", dim)
    assert backend.named_vars_to_dims["shared"] == ()
    levels = ["middle", "first", "last"] if family == "categorical" else ["c1", "c2", "c3"]
    assert list(backend.coords[dim]) == levels
    if size == 2:
        assert list(backend.coords[coef_dim]) == levels[1:]
    point = {
        "shared": np.array(0.4),
        "rate_Intercept": np.array(0.3),
        "rate_z": np.array(-0.2),
    }
    with pm.Model() as direct:
        shared = pm.Normal("shared", 0, 2)
        intercept = pm.Normal("rate_Intercept", 0, 2)
        slope = pm.Normal("rate_z", 0, 2)
        eta = shared + (intercept + data.z.to_numpy()[:, None] * slope) * data.x.to_numpy()[:, None]
        eta = pt.broadcast_to(eta, (len(data), size))
        if mixed:
            base = pm.Normal("Intercept", 0, 2, shape=size)
            linear = pm.Normal("z", 0, 2, shape=size)
            eta += base + data.z.to_numpy()[:, None] * linear
            point.update(Intercept=np.linspace(0.1, 0.3, size), z=np.linspace(-0.2, 0.1, size))
        if family == "dirichlet_multinomial":
            value = pt.exp(eta)
            pm.DirichletMultinomial(
                "observed", n=data.n, a=value, observed=data[["c1", "c2", "c3"]]
            )
        else:
            value = pt.special.softmax(
                pt.concatenate([pt.zeros((len(data), 1)), eta], axis=1), axis=1
            )
            if family == "categorical":
                pm.Categorical("observed", p=value, observed=data.y.cat.codes)
            else:
                pm.Multinomial("observed", n=data.n, p=value, observed=data[["c1", "c2", "c3"]])
        pm.Deterministic("value", value)
    np.testing.assert_allclose(backend.compile_logp()(point), direct.compile_logp()(point))
    actual = backend.compile_fn(backend[parent], inputs=backend.free_RVs)(point)
    expected = direct.compile_fn(direct["value"], inputs=direct.free_RVs)(point)
    np.testing.assert_allclose(actual, expected)
    if parent == "p":
        np.testing.assert_allclose(actual.sum(axis=-1), 1)


def test_nonlinear_dirichlet_multinomial_constant_concentration():
    data = vector_parent_data()
    model = bmb.Model(
        bmb.Formula("counts(c1, c2, c3, n=n) ~ 0 + nl(0.7)"), data, family="dirichlet_multinomial"
    )
    model.build()
    np.testing.assert_allclose(
        model.backend.model["a"].eval(), np.full((len(data), 3), np.exp(0.7))
    )


def test_nonlinear_coefficient_dimensions_follow_expression_inputs():
    class VectorNormalFamily(bmb.Family):
        RESPONSE_NDIM = 1
        PARAMETERS = {
            "mu": ParamSpec(links=["identity"], ndim=1, coefs_dim=DimType.RESPONSE),
            "sigma": ParamSpec(links=["log"], ndim=1, coefs_dim=DimType.RESPONSE),
        }

    family = VectorNormalFamily(
        "vector_normal",
        bmb.Likelihood("Normal", params=["mu", "sigma"], parent="mu"),
        {"mu": "identity", "sigma": "log"},
    )
    data = vector_normal_data()
    model = bmb.Model(
        bmb.Formula(
            "join(y1, y2) ~ 0 + nl(curve)",
            "sigma ~ 0 + z",
            "curve ~ 0 + x + nl(sigma*x)",
            nlpars=("curve",),
        ),
        data,
        family=family,
        extra_namespace={"join": join_vector_response},
        center_predictors=False,
    )
    model.build()
    backend = model.backend.model
    event_dim = f"{model.response_term.name}_dim"
    assert backend.named_vars_to_dims["curve_x"] == ()
    assert backend.named_vars_to_dims["curve"] == ("__obs__", event_dim)
    point = {"curve_x": 0.3, "sigma_z": np.array([0.2, 0.4])}
    expected_sigma = np.exp(data.z.to_numpy()[:, None] * point["sigma_z"])
    expected_curve = (0.3 + expected_sigma) * data.x.to_numpy()[:, None]
    curve, mu = backend.compile_fn([backend["curve"], backend["mu"]], inputs=backend.free_RVs)(
        point
    )
    np.testing.assert_allclose(curve, expected_curve)
    np.testing.assert_allclose(mu, expected_curve)


def test_scalar_auxiliary_coefficient_chain_stops_at_likelihood_parameter():
    data = vector_normal_data()
    prior = normal_prior(sigma=1)
    chained = bmb.Model(
        bmb.Formula(
            "join(y1, y2) ~ 0 + nl(nu*x)",
            "nu ~ 0 + nl(log(2 + exp(k*x)))",
            "k ~ 0 + z + nl(j*x)",
            "j ~ 0 + z",
            nlpars=("k", "j"),
        ),
        data,
        family=vector_student_t_family(),
        priors={"j": {"z": prior}, "k": {"z": prior}},
        extra_namespace={"join": join_vector_response},
        center_predictors=False,
    )
    chained.build()
    assert chained.backend.model.named_vars_to_dims["j"] == ("__obs__",)
    assert chained.backend.model.named_vars_to_dims["k"] == ("__obs__",)
    chained_point = {"j_z": 0.2, "k_z": 0.1}
    expected_j = chained_point["j_z"] * data.z.to_numpy()
    expected_k = chained_point["k_z"] * data.z.to_numpy() + expected_j * data.x.to_numpy()
    expected_nu = 2 + np.exp(expected_k * data.x.to_numpy())
    expected_mu = np.broadcast_to(expected_nu[:, None] * data.x.to_numpy()[:, None], (len(data), 2))
    actual_nu, actual_mu = chained.backend.model.compile_fn(
        [chained.backend.model["nu"], chained.backend.model["mu"]],
        inputs=chained.backend.model.free_RVs,
    )(chained_point)
    np.testing.assert_allclose(actual_nu, expected_nu)
    np.testing.assert_allclose(actual_mu, expected_mu)


@pytest.mark.parametrize("coefficient_formula", [None, "shared ~ 1", "shared ~ 1 + z"])
def test_coefficient_is_shared_across_scalar_and_vector_consumers(coefficient_formula):
    family = vector_student_t_family()
    data = vector_normal_data()
    additionals = ()
    prior = 0.7
    point = {}
    expected_shared = np.full(len(data), 0.7)
    if coefficient_formula is not None:
        additionals = (coefficient_formula,)
        prior = {"Intercept": normal_prior()}
        point["shared_Intercept"] = 0.7
        if coefficient_formula == "shared ~ 1 + z":
            prior["z"] = normal_prior()
            point["shared_z"] = 0.2
            expected_shared += 0.2 * data.z.to_numpy()
    model = bmb.Model(
        bmb.Formula(
            "join(y1, y2) ~ 0 + nl(shared)",
            "nu ~ 0 + nl(log(shared))",
            *additionals,
            nlpars=("shared",),
        ),
        data,
        family=family,
        priors={"shared": prior},
        extra_namespace={"join": join_vector_response},
        center_predictors=False,
    )
    model.build()
    coefficient = model.parameter_graph.nonlinear_coefficients["shared"]
    if coefficient_formula is None:
        assert isinstance(coefficient, MarginalCoefficient)
    else:
        assert isinstance(coefficient, ConditionalCoefficient)
        assert model.backend.model.named_vars_to_dims["shared"] == ("__obs__",)
    mu, nu = model.backend.model.compile_fn(
        [model.backend.model["mu"], model.backend.model["nu"]],
        inputs=model.backend.model.free_RVs,
    )(point)
    np.testing.assert_allclose(mu, np.broadcast_to(expected_shared[:, None], (len(data), 2)))
    np.testing.assert_allclose(nu, expected_shared)


def test_covariates_include_expression_and_parameter_formula_inputs(nonlinear_interpret_model):
    assert set(nonlinear_interpret_model.get_covariates()) == {"x", "z"}
