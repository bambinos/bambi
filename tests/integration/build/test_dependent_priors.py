"""Construction of joint priors and shared parameters."""

import warnings

import numpy as np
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
    assert "scale -> Intercept" in model.graph().source
    assert graph["sigma"] in ancestors([graph["kappa"]])
    assert graph["kappa"] in ancestors([graph["scale"]])
    for name in ("x", "Intercept"):
        assert graph["scale"] in ancestors([graph[name]])


def test_nested_coefficient_priors(group_data):
    """Automatic scaling preserves separate hyperpriors for the intercept and slope."""
    prior = bmb.Prior("Normal", sigma=bmb.Prior("HalfNormal", sigma=1), auto_scale=True)
    model = bmb.Model("z ~ x", group_data, priors={"Intercept": prior, "x": prior})
    model.set_alias({"x": "slope"})

    model.build()

    graph = model.backend.model
    for name in ("Intercept", "slope"):
        assert graph[f"{name}_sigma"] in ancestors([graph[name]])


def test_nested_prior_dimensions(group_data):
    """Slope hyperpriors retain predictor and response axes in that order."""
    model = bmb.Model("c ~ d", group_data, family="categorical", center_predictors=False)
    prior = bmb.Prior("Normal", sigma=bmb.Prior("HalfNormal", sigma=1))

    model.set_priors({"Intercept": prior, "d": prior})
    model.build()

    dims = model.backend.model.named_vars_to_dims
    assert dims["Intercept_sigma"] == ("c_dim_reduced",)
    assert dims["d_sigma"] == ("d_dim_reduced", "c_dim_reduced")


def test_auto_scaling_preserves_parameter_references(group_data):
    """Automatic scaling preserves references through a change to a hyperprior."""
    prior = bmb.Prior("Normal", sigma=bmb.Param("sigma"), auto_scale=True)
    priors = {
        "Intercept": prior,
        "x": prior,
        "sigma": bmb.Prior("HalfNormal", sigma=bmb.Param("tau"), auto_scale=True),
        "tau": bmb.Prior("HalfNormal", sigma=1),
    }
    model = bmb.Model("z ~ x", group_data, priors=priors)

    model.set_priors({"tau": bmb.Prior("HalfNormal", sigma=2)})

    nodes = model.parameter_graph.nodes
    for term in nodes["mu"].terms.values():
        assert term.prior.args["sigma"] is nodes["sigma"]
    assert nodes["sigma"].prior.args["sigma"] is nodes["tau"]
    assert nodes["tau"].prior.args["sigma"] == 2


def test_reused_prior_binds_to_each_model(group_data):
    """Updating one model leaves the other model and the original prior unchanged."""
    prior = bmb.Prior("Normal", sigma=bmb.Param("sigma"))
    first = bmb.Model("z ~ x", group_data, priors={"x": prior}, auto_scale=False)
    second = bmb.Model("z ~ x", group_data, priors={"x": prior})

    first.set_alias({"sigma": "scale"})
    sigma = first.parameters["sigma"]
    first.set_priors({"sigma": bmb.Prior("HalfNormal", sigma=2)})

    assert first.parameters["sigma"] is sigma
    assert prior.args["sigma"] == bmb.Param("sigma")
    for model, label in [(first, "scale"), (second, "sigma")]:
        scale = model.parameters["mu"].terms["x"].prior.args["sigma"]
        assert scale is model.parameters["sigma"]
        assert scale.label == label


def test_family_default_can_reference_hyperparameter(group_data):
    """A reference in a family default binds to the model without changing the default."""
    family = bmb.Family("custom", bmb.Likelihood("Normal"), "identity")
    default = bmb.Prior("HalfNormal", sigma=bmb.Param("tau"))
    family.set_default_priors({"sigma": default})
    priors = {"tau": bmb.Prior("HalfNormal", sigma=1)}

    model = bmb.Model("z ~ x", group_data, family=family, priors=priors)

    assert model.parameter_graph.dependencies["sigma"] == ("tau",)
    assert model.parameters["sigma"].prior.args["sigma"] is model.parameter_graph.nodes["tau"]
    assert default.args["sigma"] == bmb.Param("tau")


def test_nonlinear_coefficient_dependency(group_data):
    """A nonlinear coefficient can set the prior mean of another coefficient."""
    formula = bmb.Formula("z ~ a + b * x", nlpars=("a", "b"))
    priors = {"a": bmb.Prior("Normal", mu=bmb.Param("b"), sigma=1)}
    model = bmb.Model(formula, group_data, priors=priors)

    model.build()

    graph = model.backend.model
    assert graph["b"] in ancestors([graph["a"]])


@pytest.mark.parametrize(
    ("priors", "message"),
    [
        ({"x": bmb.Prior("Normal", sigma=bmb.Param("missing"))}, "Unknown parameter"),
        ({"x": bmb.Prior("Normal", sigma=bmb.Param("x"))}, "conflicts"),
        ({"x": 1.5, "sigma": 2}, "must be instance of Prior"),
        ({"x": bmb.Prior("Normal", sigma=2), "sigma": "invalid"}, "not a valid prior"),
    ],
)
def test_rejected_prior_update_preserves_built_model(group_data, priors, message):
    """Invalid prior values or references leave the built model and its priors unchanged."""
    model = bmb.Model("z ~ x", group_data)
    model.build()
    graph = model.parameter_graph
    slope = model.parameters["mu"].terms["x"].prior
    sigma = model.parameters["sigma"].prior

    with pytest.raises(ValueError, match=message):
        model.set_priors(priors)

    assert model.built
    assert model.parameters["mu"].terms["x"].prior is slope
    assert model.parameters["sigma"].prior is sigma
    assert model.parameter_graph is graph


def test_failed_scaling_preserves_built_model(group_data):
    """A failure scaling a varying slope leaves the earlier intercept scale unchanged."""
    data = group_data.assign(constant=2.0)
    prior = bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1))
    model = bmb.Model("z ~ x + (0 + constant|g)", data, priors={"constant|g": prior})
    model.build()
    graph = model.parameter_graph
    backend = model.backend.model
    mu = model.parameters["mu"]
    scale = float(mu.intercept_term.prior.args["sigma"])

    with (
        warnings.catch_warnings(action="error", category=RuntimeWarning),
        pytest.raises(RuntimeWarning, match="std=0"),
    ):
        model.set_priors({"x": bmb.Prior("Normal", sigma=2), "constant|g": None})

    assert model.built
    assert model.backend.model is backend
    assert model.parameter_graph is graph
    assert mu.intercept_term.prior.args["sigma"] == scale
    assert mu.terms["constant|g"].prior == prior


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
    """A smooth and an HSGP keep their shared scale when its prior changes."""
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

    model.set_priors({"tau": bmb.Prior("HalfNormal", sigma=2)})
    model.build()

    graph = model.backend.model
    for name in (smooth, f"{gp}_ell"):
        assert graph["tau"] in ancestors([graph[name]])


def test_nested_scales_depend_on_residual_scale(group_data):
    """Common and group-specific hyperpriors can both depend on the residual scale."""
    scale = bmb.Prior("HalfNormal", sigma=bmb.Param("sigma"))
    prior = bmb.Prior("Normal", mu=0, sigma=scale)
    priors = {"x": prior, "1|g": prior}
    model = bmb.Model("z ~ x + (1|g)", group_data, priors=priors)

    model.build()

    graph = model.backend.model
    for name in ("x_sigma", "1|g_sigma"):
        assert graph["sigma"] in ancestors([graph[name]])


@pytest.mark.parametrize("update", [False, True])
def test_block_in_auxiliary_parameter(group_data, normal, update):
    """A block on sigma leaves the corresponding terms in mu independent."""
    formula = bmb.Formula("z ~ x", "sigma ~ x + c")
    priors = {"sigma": {bmb.Block("common"): normal}}

    model = bmb.Model(formula, group_data, priors=None if update else priors)
    if update:
        model.set_priors(priors)
    model.build()

    graph = model.backend.model
    assert graph["(sigma_x, sigma_c)"] in ancestors([graph["sigma_x"]])
    assert graph["x"] in graph.free_RVs


def test_block_replacement_and_fallback(group_data, normal):
    """Replacing a block applies the common prior only to the remaining terms."""
    block = bmb.Block("common", exclude="c")
    model = bmb.Model("z ~ 0 + c + x + d", group_data, priors={block: normal})

    model.set_priors({"common": normal, bmb.Block("d", "x"): bmb.Prior("Normal", sigma=2)})
    model.build()

    graph = model.backend.model
    assert model.parameters["mu"].terms["c"].prior == normal
    assert graph["c"] in graph.free_RVs
    assert graph["(d, x)"] in ancestors([graph["d"]])


@pytest.mark.parametrize("keys", [("x",), (bmb.Block("common"), bmb.Block("c", "x"))])
def test_overlapping_update_preserves_block(group_data, normal, keys):
    """Conflicting prior updates leave the original block intact."""
    model = bmb.Model("z ~ x + c", group_data, priors={bmb.Block("common"): normal})
    model.build()

    with pytest.raises(ValueError, match="Overlapping.*x"):
        model.set_priors(dict.fromkeys(keys, normal))

    assert model.built
    assert model.parameters["mu"].blocked_terms == {"x", "c"}


@pytest.mark.parametrize("other", [bmb.Block("x"), "x"])
def test_overlapping_priors(group_data, normal, other):
    """A term cannot receive both a block prior and another prior."""
    priors = {bmb.Block("common"): normal, other: normal}

    with pytest.raises(ValueError, match="Overlapping.*x"):
        bmb.Model("z ~ x + c", group_data, priors=priors)


def test_invalid_block_shape(group_data):
    """The joint random variable must broadcast to all selected columns after categorical coding."""
    priors = {bmb.Block("common"): bmb.Prior("Normal", mu=np.zeros(2), sigma=1)}
    model = bmb.Model("z ~ x + c", group_data, priors=priors)

    with pytest.raises(ValueError, match=r"broadcastable to \(3,\)"):
        model.build()


def test_vector_hyperparameter_preserves_shape(group_data):
    """A vector hyperparameter supplies a separate prior mean for each block column."""
    priors = {
        bmb.Block("x", "c"): bmb.Prior("MvNormal", mu=bmb.Param("locations"), cov=np.eye(3)),
        "locations": bmb.Prior("Normal", mu=np.zeros(3), sigma=1),
    }
    model = bmb.Model("z ~ x + c", group_data, priors=priors)

    model.build()

    graph = model.backend.model
    assert graph["locations"].type.shape == (3,)
    assert graph["locations"] in ancestors([graph["(x, c)"]])


def test_block_name_includes_all_terms(group_data, normal):
    """The model summary and the joint variable use the same term labels."""
    block = bmb.Block("x", "c", "d", "g")
    model = bmb.Model("z ~ x + c + d + g", group_data, priors={block: normal})

    model.set_alias({"x": "age"})
    model.build()

    graph = model.backend.model
    assert graph["(age, c, d, g)"] in graph.free_RVs
    assert "(age, c, d, g) ~ Normal" in str(model)


def test_block_names_follow_selection_order(group_data, normal):
    """Reordering one block changes its name and column order without affecting others."""
    priors = {bmb.Block("x", "c"): normal, bmb.Block("d", "g"): normal}
    model = bmb.Model("z ~ x + c + d + g", group_data, priors=priors)

    model.set_priors({bmb.Block("c", "x"): bmb.Prior("Normal", mu=np.zeros(3), sigma=1)})
    model.build()

    graph = model.backend.model
    assert graph.coords["(c, x)_column"] == ("c[b]", "c[c]", "x")
    assert graph["(c, x)"] in ancestors([graph["x"]])
    assert graph["(d, g)"] in ancestors([graph["d"]])


def shared_scale(terms):
    priors = {"tau": bmb.Prior("HalfNormal", sigma=bmb.Param("sigma"))}
    for name in terms:
        priors[name] = bmb.Prior("Normal", mu=0, sigma=bmb.Param("tau"))
    return priors


@pytest.mark.parametrize("sparse", [False, True])
def test_mixed_block_shares_scale(group_data, monkeypatch, sparse):
    """Common and varying slopes share one scale while retaining their own dimensions."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse)
    block = bmb.Block("common", "group_specific", exclude="1|g")
    model = bmb.Model("z ~ x + (1 + x | g)", group_data, priors={block: shared_scale})

    model.set_priors(group_specific=bmb.Prior("Normal", mu=0, sigma=bmb.Param("sigma")))
    model.build()

    graph = model.backend.model
    assert graph["sigma"] in ancestors([graph["tau"]])
    assert graph["tau"] in ancestors([graph["x"]])
    assert graph["tau"] in ancestors([graph["x|g"]])
    assert graph["sigma"] in ancestors([graph["1|g"]])
    assert graph["tau"] not in ancestors([graph["1|g"]])
    assert graph["x"].ndim == 0
    assert graph["x|g"].ndim == 1


def test_replace_block_hierarchy(group_data, normal):
    """Replacing a hierarchy with a joint prior removes its unused hyperparameters."""
    block = bmb.Block("common")
    model = bmb.Model("z ~ x + d", group_data, priors={block: normal})
    model.set_priors({block: shared_scale})
    model.set_priors(common=normal)
    assert "tau" in model.parameter_graph.nodes

    model.set_priors({block: normal})
    model.build()

    graph = model.backend.model
    assert "tau" not in graph
    assert graph["(x, d)"] in graph.free_RVs


@pytest.mark.parametrize(
    "prior, message",
    [
        (bmb.Prior("Normal"), "only supports common terms"),
        (lambda terms: {}, "Missing priors"),
        (shared_scale, "Conflicting block hyperparameters.*tau"),
    ],
)
def test_invalid_mixed_block(group_data, prior, message):
    """Invalid block updates leave the existing parameter graph intact."""
    model = bmb.Model("z ~ x + (1|g)", group_data)
    original = model.parameter_graph
    block = bmb.Block("common", "group_specific")

    with pytest.raises(ValueError, match=message):
        model.set_priors({block: prior, "tau": bmb.Prior("HalfNormal", sigma=1)})

    assert model.parameter_graph is original


@pytest.mark.parametrize(
    ("noncentered", "center", "expected"),
    [(None, False, []), (False, False, []), (True, False, ["Intercept", "x"]), (True, True, ["x"])],
)
def test_noncentered_common_terms(group_data, noncentered, center, expected):
    """Common terms opt into offsets unless centering the predictors requires a shifted intercept."""
    prior = bmb.Prior("Normal", noncentered=noncentered, mu=0, sigma=bmb.Param("tau"))
    priors = {"Intercept": prior, "x": prior, "tau": bmb.Prior("HalfNormal", sigma=1)}
    model = bmb.Model("z ~ x", group_data, priors=priors, center_predictors=center)

    model.build()

    assert sorted(model.backend.model.__bambi_attrs__["offset_terms"]) == expected


@pytest.mark.parametrize(
    ("distribution", "kwargs", "ranks"),
    [
        ("Normal", {"sigma": 1}, [0, 0]),
        ("MvNormal", {"cov": np.eye(2)}, [1, 1]),
    ],
)
def test_centered_intercept_parameter_ranks(group_data, distribution, kwargs, ranks):
    """A shared vector of means is a batch for Normal and a support axis for MvNormal."""
    priors = {
        "Intercept": bmb.Prior(distribution, mu=bmb.Param("location"), **kwargs),
        "location": bmb.Prior("Normal", mu=np.zeros(2), sigma=1),
    }
    model = bmb.Model("c ~ x", group_data, family="categorical", priors=priors)

    model.build()

    intercept = model.backend.model["Intercept"]
    assert list(intercept.owner.op.ndims_params) == ranks
