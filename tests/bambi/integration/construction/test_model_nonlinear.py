from tests.bambi.integration.helpers import nonlinear_auxiliary_formula
from tests.helpers import (
    exponential_priors,
    join_vector_response,
    vector_normal_data,
    vector_normal_family,
    vector_student_t_family,
)

from tests.bambi.integration.helpers import ordinal_nonlinear_data
from tests.bambi.integration.helpers import nonlinear_auxiliary_data
import numpy as np
import pandas as pd
import pytest
import bambi as bmb
from bambi.utils import prepare_new_data
from bambi.parameters import (
    Conditional,
    ConditionalCoefficient,
    Marginal,
    ConditionalParameter,
    MarginalCoefficient,
    MarginalParameter,
)
from tests.helpers import (
    censored_nonlinear_data,
    censored_nonlinear_model,
    exponential_formula,
    linear_data,
    normal_prior,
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


def test_osm_marginal_delta_uses_default_prior():
    model = bmb.Model("y ~ 0 + x", ordinal_nonlinear_data(), family="osm")
    assert model.family.link["delta"].name == "softmax"
    assert model.parameters["delta"].prior.name == "Dirichlet"
    model.build()
    delta = model.backend.model["delta"]
    assert model.backend.model.named_vars_to_dims["delta"] == ("delta_dim",)
    assert delta in model.backend.model.free_RVs
    assert delta not in model.backend.model.deterministics


def test_nl_wrapper_accepts_underscore_marginal_coefficient():
    model = bmb.Model(bmb.Formula("y ~ 0 + nl(_a * x)", nlpars=("_a",)), linear_data())
    model.build()
    assert "_a" in model.backend.model.named_vars


def test_covariates_include_expression_and_parameter_formula_inputs(nonlinear_interpret_model):
    assert set(nonlinear_interpret_model.get_covariates()) == {"x", "z"}


def test_predictor_dependent_parameter_builds_expected_graph():
    data = linear_data()
    model = bmb.Model(exponential_formula(), data, priors=exponential_priors())
    model.build()

    coefficients = model.parameters["mu"].nonlinear_coefficients
    assert set(coefficients) == {"a", "b", "k"}
    assert set(coefficients["a"].terms) == {"Intercept", "z"}
    assert isinstance(coefficients["b"], MarginalCoefficient)
    assert isinstance(coefficients["k"], MarginalCoefficient)
    assert model.backend.model.named_vars_to_dims["mu"] == ("__obs__",)
    assert model.backend.model.named_vars_to_dims["a"] == ("__obs__",)
    assert model.backend.model.named_vars_to_dims["mu__x_data"] == ("__obs__",)
    assert {"a_Intercept", "a_z", "b", "k"} <= set(model.backend.model.named_vars)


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
    with pytest.raises(ValueError, match="incomplete rows"):
        bmb.Model(formula, data)


def test_nonlinear_numeric_vector_response_accepts_one_hot_encoding():
    data = pd.DataFrame({"y": pd.Categorical(["a", "b", "a"])})
    model = bmb.Model(bmb.Formula("y ~ 0 + nl(0.7)"), data, family=vector_normal_family())
    model.build()
    np.testing.assert_array_equal(
        model.backend.model["y_data"].get_value(), [[1, 0], [0, 1], [1, 0]]
    )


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


def test_dependency_graph_contains_all_quantity_roles(nonlinear_ownership_data):
    model = bmb.Model(
        bmb.Formula("y ~ a + c * x", "a ~ b + c * z + sigma", "c ~ 1 + z", nlpars=("a", "b", "c")),
        nonlinear_ownership_data,
        center_predictors=False,
    )
    nodes = model.parameter_graph.nodes
    assert set(nodes) == {"mu", "sigma", "a", "b", "c"}
    assert set(model.parameters) == {"mu", "sigma"}
    assert isinstance(nodes["mu"], ConditionalParameter)
    assert isinstance(nodes["sigma"], MarginalParameter)
    assert isinstance(nodes["a"], ConditionalCoefficient)
    assert isinstance(nodes["b"], MarginalCoefficient)
    assert isinstance(nodes["c"], ConditionalCoefficient)
    assert isinstance(nodes["a"], Conditional)
    assert isinstance(nodes["b"], Marginal)
    assert nodes["mu"].nonlinear_coefficients["a"] is nodes["a"]
    assert nodes["mu"].nonlinear_coefficients["c"] is nodes["a"].nonlinear_coefficients["c"]
    for name in ("a", "b", "c"):
        assert not hasattr(nodes[name], "is_parent")
        assert not hasattr(nodes[name], "link")
    order = model.parameter_graph.order
    for name, dependencies in model.parameter_graph.dependencies.items():
        assert all(order.index(dependency) < order.index(name) for dependency in dependencies)
    model.build()


def test_nonlinear_auxiliary_aligns_additive_parent_data():
    data = pd.DataFrame(
        {"y": [0.2, 0.4, 0.6, 0.8], "x": [np.nan, 1.0, 2.0, 3.0], "z": [0.0, np.nan, 0.5, 1.0]}
    )
    formula = bmb.Formula("y ~ x", "sigma ~ exp(a * z)", nlpars=("a",))
    model = bmb.Model(formula, data, dropna=True)
    model.build()
    pd.testing.assert_frame_equal(model.data, data.iloc[2:])
    np.testing.assert_array_equal(model.response_term.data, data.y.iloc[2:])
    with pytest.raises(ValueError, match="incomplete rows"):
        bmb.Model(formula, data)


def test_nonlinear_parent_with_additive_auxiliary():
    data = nonlinear_auxiliary_data()
    model = bmb.Model(nonlinear_auxiliary_formula(), data, center_predictors=False)
    model.build()
    assert set(model.parameters["mu"].nonlinear_coefficients) == {"a"}
    assert set(model.parameters["sigma"].terms) == {"Intercept", "z"}
    assert not model.marginal_parameters
    assert "    sigma (link: log)\n" in str(model)
