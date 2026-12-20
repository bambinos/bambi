"""Construction of models with R2D2 and R2D2M2 priors."""

import numpy as np
import pymc as pm
import pytest
from pytensor.graph import ancestors

import bambi as bmb

COMMON = bmb.Block("common")
ALL = bmb.Block("common", "group_specific")

NORMAL = bmb.Family("gaussian", bmb.Likelihood("Normal", ["mu", "sigma"], "mu"), "identity")
NORMAL.set_default_priors({"sigma": bmb.Prior("HalfNormal", sigma=1)})


@pytest.mark.parametrize("update", [False, True])
@pytest.mark.parametrize(
    ("block", "prior"),
    [
        (COMMON, bmb.R2D2(mean_r2=0.3, prec_r2=5, a=1)),
        (COMMON, bmb.Prior("R2D2", alpha=1.5, beta=3.5, a=1)),
        (ALL, bmb.R2D2M2(alpha=1.5, beta=3.5, a=1)),
        (ALL, bmb.Prior("R2D2M2", mean_r2=0.3, prec_r2=5, a=1)),
    ],
)
def test_selected_terms_share_the_explained_variance(group_data, block, prior, update):
    """By name and by function, only the selected coefficients depend on R2, phi and sigma."""
    model = bmb.Model("z ~ x + c + (x|g)", group_data, priors=None if update else {block: prior})
    if update:
        model.set_priors({block: prior})

    model.build()

    graph = model.backend.model
    shared = {graph[name] for name in ("R2", "phi", "sigma")}
    if block == COMMON:
        selected = {"x", "c"}
        expected_columns = 3
    else:
        selected = {"x", "c", "1|g", "x|g"}
        expected_columns = 5

    for name in ("x", "c", "1|g", "x|g"):
        expected = shared if name in selected else set()
        assert shared & set(ancestors([graph[name]])) == expected
    assert set(model.parameter_graph.dependencies["mu"]) == {"sigma", "R2", "phi"}
    assert graph["phi"].type.shape == (expected_columns,)


@pytest.mark.parametrize(
    ("block", "prior", "noncentered", "expected"),
    [
        (ALL, bmb.R2D2M2(), True, ["x", "c", "1|g", "x|g"]),
        (ALL, bmb.R2D2M2(), False, ["x", "c", "1|g", "x|g"]),
        (ALL, bmb.Prior("R2D2M2"), False, ["x", "c", "1|g", "x|g"]),
        (ALL, bmb.R2D2M2(noncentered=True), False, ["x", "c", "1|g", "x|g"]),
        (ALL, bmb.R2D2M2(noncentered=False), True, []),
        (ALL, bmb.Prior("R2D2M2", noncentered=True), False, ["x", "c", "1|g", "x|g"]),
        (ALL, bmb.Prior("R2D2M2", noncentered=False), True, []),
        (COMMON, bmb.R2D2(), False, ["x", "c"]),
        (COMMON, bmb.Prior("R2D2"), False, ["x", "c"]),
        (COMMON, bmb.R2D2(noncentered=False), True, ["1|g", "x|g"]),
        (bmb.Block("x", "x|g"), bmb.R2D2M2(), False, ["x", "x|g"]),
    ],
)
def test_parameterization(group_data, block, prior, noncentered, expected):
    """The model setting applies only to group-specific terms outside the block."""
    priors = {block: prior}
    model = bmb.Model("z ~ x + c + (x|g)", group_data, priors=priors, noncentered=noncentered)

    model.build()

    assert sorted(model.backend.model.__bambi_attrs__["offset_terms"]) == sorted(expected)


def test_concentrations_follow_block_order(group_data):
    """Each concentration and its weight follow the block order even when the formula differs."""
    data = group_data.assign(y=group_data.x**2)
    priors = {bmb.Block("z", "x"): bmb.R2D2(a=[1, 10], scale=False)}
    model = bmb.Model("y ~ x + z", data, priors=priors)

    model.build()

    graph = model.backend.model
    np.testing.assert_array_equal(graph["phi"].owner.inputs[-1].eval(), [1, 10])
    givens = {graph["phi"]: np.array([0.2, 0.8]), graph["R2"]: 0.5, graph["sigma"]: 1.0}
    np.testing.assert_allclose(graph["z_scale"].eval(givens), np.sqrt(0.2))
    np.testing.assert_allclose(graph["x_scale"].eval(givens), np.sqrt(0.8))


def test_replace_r2d2_with_joint_prior(group_data):
    """Switching between R2D2 and a joint prior removes the previous block's variables."""
    model = bmb.Model("z ~ x + d", group_data, priors={COMMON: bmb.R2D2()})
    model.build()

    model.set_priors({COMMON: bmb.Prior("Normal", mu=0, sigma=1)})
    model.build()

    graph = model.backend.model
    assert graph["(x, d)"] in graph.free_RVs
    assert {"R2", "phi"}.isdisjoint(model.parameter_graph.nodes)
    assert {"R2", "phi", "x_scale", "d_scale"}.isdisjoint(graph.named_vars)

    model.set_priors({COMMON: bmb.R2D2()})
    model.build()

    graph = model.backend.model
    assert "(x, d)" not in graph
    assert set(model.parameter_graph.dependencies["mu"]) == {"sigma", "R2", "phi"}
    assert {"R2", "phi", "x_scale", "d_scale"} <= graph.named_vars.keys()


@pytest.mark.parametrize("update", [False, True])
@pytest.mark.parametrize(
    ("key", "prior", "selected", "columns"),
    [
        ("sensors", bmb.R2D2(), {"sensors"}, 2),
        ("sensors", bmb.Prior("R2D2"), {"sensors"}, 2),
        ("common", bmb.R2D2(), {"sensors", "d"}, 3),
        ("group_specific", bmb.Prior("R2D2M2"), {"1|g", "x|g"}, 2),
    ],
)
def test_block_prior_by_name(group_data, key, prior, selected, columns, update):
    """A term name or selector gives the selected coefficients one shared allocation."""
    data = group_data.assign(y=group_data.x**2)
    formula = bmb.Formula("y ~ sensors + d + (x | g)", terms={"sensors": ["x", "z"]})
    priors = {key: prior}
    model = bmb.Model(formula, data, priors=None if update else priors)
    if update:
        model.set_priors(priors)

    model.build()

    graph = model.backend.model
    assert graph["phi"].type.shape == (columns,)
    for name in ("sensors", "d", "1|g", "x|g"):
        assert (graph["phi"] in set(ancestors([graph[name]]))) == (name in selected)


def test_duplicate_block_prior(group_data):
    """An explicit block and its shorthand cannot silently overwrite each other."""
    priors = {"x": bmb.R2D2(), bmb.Block("x"): bmb.R2D2()}

    with pytest.raises(ValueError, match="Overlapping priors for 'x'"):
        bmb.Model("z ~ x", group_data, priors=priors)


def test_matrix_term_scales(group_data):
    """Each matrix column gets separate common and varying scales shared across groups."""
    data = group_data.assign(y=group_data.x**2)
    formula = bmb.Formula("y ~ sensors + (0 + sensors | c)", terms={"sensors": ["x", "z"]})
    model = bmb.Model(formula, data, priors={ALL: bmb.R2D2M2()})

    model.build()

    graph = model.backend.model
    assert graph["phi"].type.shape == (4,)
    assert graph.coords["sensors_dim"] == ("x", "z")
    assert graph.named_vars_to_dims["sensors"] == ("sensors_dim",)
    assert graph.named_vars_to_dims["sensors|c"] == ("c_dim", "sensors_dim")
    assert graph.named_vars_to_dims["sensors_scale"] == ("sensors_dim",)
    assert graph.named_vars_to_dims["sensors|c_scale"] == ("sensors_dim",)
    phi = np.array([0.1, 0.2, 0.3, 0.4])
    givens = {graph["phi"]: phi, graph["R2"]: 0.5, graph["sigma"]: 1.0}
    std = data[["x", "z"]].to_numpy().std(axis=0)
    np.testing.assert_allclose(graph["sensors_scale"].eval(givens), np.sqrt(phi[:2]) / std)
    np.testing.assert_allclose(graph["sensors|c_scale"].eval(givens), np.sqrt(phi[2:]) / std)


def test_separate_grouping_factors(group_data):
    """Two grouping factors share one allocation with one weight per slope or intercept."""
    priors = {ALL: bmb.Prior("R2D2M2", scale=False)}
    model = bmb.Model("z ~ x + (x | g) + (1 | c)", group_data, priors=priors)

    model.build()

    graph = model.backend.model
    assert graph["phi"].type.shape == (4,)
    assert graph.named_vars_to_dims["1|g"] == ("g_dim",)
    assert graph.named_vars_to_dims["x|g"] == ("g_dim",)
    assert graph.named_vars_to_dims["1|c"] == ("c_dim",)
    phi = np.array([0.1, 0.2, 0.3, 0.4])
    givens = {graph["phi"]: phi, graph["R2"]: 0.5, graph["sigma"]: 1.0}
    for i, name in enumerate(("x", "1|g", "x|g", "1|c")):
        np.testing.assert_allclose(graph[f"{name}_scale"].eval(givens), np.sqrt(phi[i]))


def test_excluded_group_intercept(group_data):
    """An excluded varying intercept keeps its own hyperprior and receives no weight."""
    block = bmb.Block("common", "group_specific", exclude="1|g")
    model = bmb.Model("z ~ x + (x | g)", group_data, priors={block: bmb.R2D2M2()})

    model.build()

    graph = model.backend.model
    assert graph["phi"].type.shape == (2,)
    assert graph["phi"] in ancestors([graph["x"]])
    assert graph["phi"] in ancestors([graph["x|g"]])
    intercept_inputs = set(ancestors([graph["1|g"]]))
    assert graph["1|g_sigma"] in intercept_inputs
    assert {graph["phi"], graph["R2"]}.isdisjoint(intercept_inputs)


def test_fixed_sigma(group_data):
    """A fixed residual standard deviation sets the coefficient scale directly."""
    priors = {COMMON: bmb.R2D2(), "sigma": 3.0}
    model = bmb.Model("z ~ x", group_data, priors=priors, auto_scale=False)

    factors = model.parameters["mu"].blocks[COMMON].prior.scale_factors
    np.testing.assert_allclose(factors["x"], 1 / np.std(group_data.x))
    assert not priors[COMMON].scale_factors

    model.build()

    graph = model.backend.model
    assert graph["sigma"] not in graph.free_RVs
    expected = 3.0 / np.std(group_data.x)
    np.testing.assert_allclose(graph["x_scale"].eval({graph["R2"]: 0.5}), expected)


def test_custom_sigma_prior(group_data):
    """R2D2 uses the residual scale from the user-supplied prior."""
    priors = {COMMON: bmb.R2D2(), "sigma": bmb.Prior("Exponential", lam=1)}
    model = bmb.Model("z ~ x", group_data, priors=priors)

    model.build()

    graph = model.backend.model
    assert isinstance(graph["sigma"].owner.op, pm.Exponential)
    givens = {graph["R2"]: 0.5, graph["sigma"]: 3.0}
    np.testing.assert_allclose(graph["x_scale"].eval(givens), 3.0 / np.std(group_data.x))


def test_single_coefficient(group_data):
    """A single coefficient gets all the explained variance, so there is no phi."""
    model = bmb.Model("z ~ x", group_data, priors={COMMON: bmb.R2D2()})

    model.build()

    graph = model.backend.model
    assert "phi" not in graph
    givens = {graph["R2"]: 0.5, graph["sigma"]: 2.0}
    np.testing.assert_allclose(graph["x_scale"].eval(givens), 2 / np.std(group_data.x))


@pytest.mark.parametrize(
    ("formula", "block", "name", "start"),
    [
        ("z ~ 0 + c:d + x", ALL, "c:d", 0),
        ("z ~ x + (0 + c:d | g)", ALL, "c:d|g", 1),
        ("z ~ x + (0 + c:d | g)", bmb.Block("c:d|g", "x"), "c:d|g", 0),
    ],
)
def test_interaction_scales_follow_the_design_columns(group_data, formula, block, name, start):
    """Block order selects the weights and design order assigns them to interaction levels."""
    phi = np.arange(1, 8) / 28
    # Leave the last interaction cell empty and make the first one more frequent.
    data = group_data.copy()
    data.loc[(data.c == "c") & (data.d == "v"), ["c", "d"]] = ["a", "u"]
    with pytest.warns(RuntimeWarning, match=r"1 column\(s\) with std=0"):
        model = bmb.Model(formula, data, priors={block: bmb.R2D2M2()})
    model.set_alias({"phi": "allocation"})

    model.build()

    graph = model.backend.model
    scale = graph[f"{name}_scale"]
    assert graph.named_vars_to_dims[scale.name] == ("c_dim", "d_dim")
    assert scale.name not in model.parameter_graph.nodes
    values = scale.eval({graph["allocation"]: phi, graph["R2"]: 0.5, graph["sigma"]: 2.0})
    expected = 2 * np.sqrt(phi[start : start + 6]).reshape(3, 2)
    p = np.array([[4, 2], [2, 2], [2, 0]]) / len(data)
    std = np.sqrt(p * (1 - p))
    std[2, 1] = 1
    np.testing.assert_allclose(values, expected / std)


def test_single_column_keeps_its_coordinate(group_data):
    """A binary predictor has one scale with a level label even without phi."""
    model = bmb.Model("z ~ d", group_data, priors={COMMON: bmb.R2D2()})
    model.set_alias({"d": "contrast", "R2": "explained", "sigma": "residual"})

    model.build()

    graph = model.backend.model
    assert "phi" not in graph
    assert set(model.parameter_graph.dependencies["mu"]) == {"sigma", "R2"}
    assert graph.named_vars_to_dims["contrast_scale"] == ("d_dim_reduced",)
    assert graph.coords["d_dim_reduced"] == ("v",)
    values = graph["contrast_scale"].eval({graph["explained"]: 0.5, graph["residual"]: 2.0})
    np.testing.assert_array_equal(values, [2.0 / np.std(group_data.d == "v")])


def test_block_summary_uses_term_aliases(group_data):
    """The model reports the shared block once with the current coefficient names."""
    model = bmb.Model("z ~ x + (1|g)", group_data, priors={ALL: bmb.R2D2M2()})
    model.set_alias({"x": "slope", "1|g": "baseline"})

    summary = str(model)

    assert "(slope, baseline) ~ R2D2M2(" in summary
    assert "slope ~ None" not in summary
    assert "baseline ~ None" not in summary


def test_scale_name_conflict(group_data):
    """A deterministic scale cannot reuse another term's name."""
    data = group_data.assign(x_scale=group_data.z**2)

    model = bmb.Model("z ~ x + x_scale", data, priors={COMMON: bmb.R2D2()})

    with pytest.raises(ValueError, match="x_scale"):
        model.build()


@pytest.mark.parametrize(
    ("formula", "kwargs"),
    [
        ("z ~ x + c", {"family": "t"}),
        ("z ~ x + c", {"family": NORMAL}),
        ("z ~ x + c", {"link": "log"}),
        ("risks(z, status, cause) ~ x + c", {}),
        ("d ~ x + z", {"family": "bernoulli"}),
        (bmb.Formula("z ~ a", "a ~ x + c", nlpars=("a",)), {}),
        (bmb.Formula("z ~ x", "sigma ~ x + c"), {}),
    ],
)
@pytest.mark.parametrize("prior", [bmb.R2D2(), bmb.R2D2M2()], ids=repr)
def test_unsupported_models(group_data, formula, kwargs, prior):
    """The priors are rejected outside the single mean of a built-in Gaussian model."""
    data = group_data.assign(status="event", cause=group_data["d"])
    priors = {COMMON: prior}
    if isinstance(formula, bmb.Formula):
        priors = {formula.additionals_lhs[0]: priors}

    with pytest.raises(ValueError, match="only available for the mean of a model"):
        bmb.Model(formula, data, priors=priors, **kwargs)


def test_sigma_with_a_formula(group_data):
    """The residual scale must be the same for all observations."""
    formula = bmb.Formula("z ~ x + c", "sigma ~ x")

    with pytest.raises(ValueError, match="sigma.*marginal"):
        bmb.Model(formula, group_data, priors={COMMON: bmb.R2D2()})


@pytest.mark.parametrize("prior", [bmb.R2D2(), bmb.Prior("R2D2")], ids=repr)
def test_r2d2_rejects_group_specific_terms(group_data, prior):
    """Group-specific terms need the R2D2M2 prior, and a rejected update changes nothing."""
    model = bmb.Model("z ~ x + (1|g)", group_data)
    original = model.parameter_graph

    with pytest.raises(ValueError, match=r"The R2D2 prior does not support the term '1\|g'"):
        model.set_priors({ALL: prior})

    assert model.parameter_graph is original


def test_one_explained_variance_per_model(group_data):
    """Two R2D2 priors in one model are rejected because R2 describes the whole mean."""
    priors = {bmb.Block("x"): bmb.R2D2(), bmb.Block("c"): bmb.R2D2()}

    with pytest.raises(ValueError, match="Conflicting block hyperparameters.*R2"):
        bmb.Model("z ~ x + c", group_data, priors=priors)


def test_prior_with_its_own_distribution(group_data):
    """A joint prior that is called R2D2 but has its own distribution is used as it is."""
    prior = bmb.Prior("R2D2", dist=pm.Normal, mu=0, sigma=1)
    model = bmb.Model("z ~ x + c", group_data, priors={COMMON: prior})

    model.build()

    assert "(x, c)" in model.backend.model
    assert "R2" not in model.backend.model
