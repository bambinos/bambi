"""Construction of shared prior parameters."""

import pytest
from pytensor.graph import ancestors

import bambi as bmb


@pytest.fixture
def normal():
    return bmb.Prior("Normal", mu=0, sigma=1)


@pytest.mark.parametrize("update", [False, True])
def test_shared_parameter_dependencies(group_data, update):
    """The intercept and slope share the same scale through a chain of prior dependencies."""
    priors = {
        "x": bmb.Prior("Normal", mu=0, sigma=bmb.Param("tau")),
        "Intercept": bmb.Prior("Normal", mu=0, sigma=bmb.Param("tau")),
        "tau": bmb.Prior("HalfNormal", sigma=bmb.Param("kappa")),
        "kappa": bmb.Prior("HalfNormal", sigma=bmb.Param("sigma")),
    }

    model = bmb.Model("z ~ x", group_data, priors=None if update else priors)
    if update:
        model.set_priors(priors)
    summary = str(model)
    model.set_alias({"tau": "scale"})
    model.build()

    assert model.parameter_graph.order == ("sigma", "kappa", "tau", "mu")
    assert "tau ~ HalfNormal" in summary
    nodes = model.parameter_graph.nodes
    assert nodes["mu"].terms["x"].prior.args["sigma"] is nodes["tau"]
    assert nodes["tau"].prior.args["sigma"] is nodes["kappa"]
    assert nodes["kappa"].prior.args["sigma"] is nodes["sigma"]

    graph = model.backend.model
    assert graph["sigma"] in ancestors([graph["kappa"]])
    assert graph["kappa"] in ancestors([graph["scale"]])
    for name in ("x", "Intercept_centered"):
        assert graph["scale"] in ancestors([graph[name]])


def test_reused_prior_binds_to_each_model(group_data):
    """Updating one model leaves the other model and the original prior unchanged."""
    prior = bmb.Prior("Normal", sigma=bmb.Param("sigma"))
    first = bmb.Model("z ~ x", group_data, priors={"x": prior})
    second = bmb.Model("z ~ x", group_data, priors={"x": prior})

    first.set_alias({"sigma": "scale"})
    first.set_priors({"sigma": bmb.Prior("HalfNormal", sigma=2)})

    assert prior.args["sigma"] == bmb.Param("sigma")
    for model, label in [(first, "scale"), (second, "sigma")]:
        scale = model.parameters["mu"].terms["x"].prior.args["sigma"]
        assert scale is model.parameters["sigma"]
        assert scale.label == label


def test_nonlinear_coefficient_dependency(group_data):
    """A nonlinear coefficient can set the prior mean of another coefficient."""
    formula = bmb.Formula("z ~ a + b * x", nlpars=("a", "b"))
    priors = {"a": bmb.Prior("Normal", mu=bmb.Param("b"), sigma=1)}
    model = bmb.Model(formula, group_data, priors=priors)

    model.build()

    graph = model.backend.model
    assert graph["b"] in ancestors([graph["a"]])


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("missing", "Unknown parameter"),
        ("x", "conflicts"),
        ("mu", "mu.*marginal"),
    ],
)
def test_rejected_reference_update_preserves_graph(group_data, name, message):
    """An invalid reference leaves the built model and its priors unchanged."""
    model = bmb.Model("z ~ x", group_data)
    model.build()
    graph = model.parameter_graph
    prior = model.parameters["mu"].terms["x"].prior

    with pytest.raises(ValueError, match=message):
        model.set_priors({"x": bmb.Prior("Normal", sigma=bmb.Param(name))})

    assert model.built
    assert model.parameter_graph is graph
    assert model.parameters["mu"].terms["x"].prior is prior


def test_hyperparameter_cycle(group_data):
    """The error identifies the cycle in the prior dependencies."""
    priors = {
        "x": bmb.Prior("Normal", sigma=bmb.Param("tau")),
        "tau": bmb.Prior("HalfNormal", sigma=bmb.Param("sigma")),
        "sigma": bmb.Prior("HalfNormal", sigma=bmb.Param("tau")),
    }

    with pytest.raises(ValueError, match="sigma -> tau -> sigma"):
        bmb.Model("z ~ x", group_data, priors=priors)


def test_observation_parameter_is_not_a_slope_scale(group_data):
    """A slope prior cannot use a scale that varies by observation."""
    formula = bmb.Formula("z ~ x", "sigma ~ c")
    priors = {"x": bmb.Prior("Normal", sigma=bmb.Param("sigma"))}

    with pytest.raises(ValueError, match="sigma.*marginal"):
        bmb.Model(formula, group_data, priors=priors)


def test_updating_prior_removes_unused_hyperparameter(group_data, normal):
    """Replacing the last reference removes the hyperparameter from the graph."""
    model = bmb.Model("z ~ x", group_data)
    model.set_priors(
        {
            "x": bmb.Prior("Normal", sigma=bmb.Param("tau")),
            "tau": bmb.Prior("HalfNormal", sigma=1),
        }
    )
    original_graph = model.parameter_graph

    model.set_priors({"x": normal})

    assert "tau" in original_graph.nodes
    assert "tau" not in model.parameter_graph.nodes
    assert not model.parameter_graph.dependencies["mu"]


def test_smooth_and_hsgp_parameters(group_data):
    """A smooth and an HSGP can share a scale through direct and nested references."""
    gp = "hsgp(x, m=4, c=1.5)"
    smooth = "cr(z, df=4)"
    scale = bmb.Param("tau")
    priors = {
        "tau": bmb.Prior("HalfNormal", sigma=1),
        gp: {"sigma": scale, "ell": bmb.Prior("Exponential", lam=scale)},
        smooth: {
            "linear": bmb.Prior("Normal", mu=0, sigma=1),
            "curvature": bmb.Prior("Normal", mu=0, sigma=scale),
        },
    }
    data = group_data.assign(x2=group_data.x**2)
    model = bmb.Model(f"x2 ~ {gp} + {smooth}", data, priors=priors)

    model.build()

    graph = model.backend.model
    for name in (smooth, f"{gp}_ell"):
        assert graph["tau"] in ancestors([graph[name]])


def test_nested_group_scale_depends_on_residual_scale(group_data):
    """The residual scale can parameterize the hyperprior of a group intercept."""
    scale = bmb.Prior("HalfNormal", sigma=bmb.Param("sigma"))
    priors = {"1|g": bmb.Prior("Normal", mu=0, sigma=scale)}
    model = bmb.Model("z ~ x + (1|g)", group_data, priors=priors)

    model.build()

    graph = model.backend.model
    assert graph["sigma"] in ancestors([graph["1|g_sigma"]])
