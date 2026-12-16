"""Joint priors and prediction with shared parameters."""

import numpy as np
import pymc as pm
import pytest
import xarray as xr
from scipy.stats import multivariate_normal, norm

import bambi as bmb


def test_shared_scalar_hyperparameter(group_data):
    """Both slopes use the same scalar scale in each draw of the log prior."""
    scale = bmb.Param("tau")
    priors = {
        "tau": bmb.Prior("HalfNormal", sigma=1),
        "x": bmb.Prior("Normal", mu=0, sigma=scale),
        "z": bmb.Prior("Normal", mu=0, sigma=scale),
    }
    data = group_data.assign(y=group_data.x + group_data.z)
    model = bmb.Model("y ~ 0 + x + z", data, priors=priors)
    model.build()
    draws = model.prior_predictive(draws=10, random_seed=42)["prior"].dataset
    idata = xr.DataTree.from_dict({"posterior": draws})

    model.compute_log_prior(idata)

    assert draws.tau.dims == ("chain", "draw")
    for name in ("x", "z"):
        expected = norm.logpdf(draws[name], scale=draws.tau)
        np.testing.assert_allclose(idata["log_prior"][name], expected)


def test_vector_hyperparameter_coordinates(group_data):
    """The hyperparameter and the categorical term retain their own coordinates."""
    priors = {
        "locations": bmb.Prior("Normal", mu=[0, 0.1, 0.2], sigma=1),
        "c": bmb.Prior("Normal", mu=bmb.Param("locations"), sigma=1),
    }
    model = bmb.Model("z ~ 0 + c", group_data, priors=priors)
    model.build()

    draws = model.prior_predictive(draws=5, random_seed=42)["prior"].dataset

    assert draws.locations.dims == ("chain", "draw", "locations_dim")
    assert draws.c.dims == ("chain", "draw", "c_dim")
    np.testing.assert_array_equal(draws.locations_dim, [0, 1, 2])
    np.testing.assert_array_equal(draws.c_dim, ["a", "b", "c"])


@pytest.mark.parametrize("sparse", [False, True])
def test_parameter_for_new_groups(group_data, monkeypatch, sparse):
    """Doubling the shared scale doubles the predicted effects for new groups."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse)
    priors = {
        "1|g": bmb.Prior("Normal", mu=0, sigma=bmb.Param("tau")),
        "tau": bmb.Prior("HalfNormal", sigma=1),
    }
    model = bmb.Model("z ~ 0 + (1|g)", group_data, priors=priors)
    model.set_alias({"tau": "scale"})
    model.build()
    draws = model.prior_predictive(draws=8, random_seed=42)["prior"].dataset
    idata = xr.DataTree.from_dict({"posterior": draws})
    new = group_data.iloc[:2].assign(g="new")

    first = model.predict(idata, data=new, random_seed=42, inplace=False)
    idata["posterior"]["scale"] *= 2
    second = model.predict(idata, data=new, random_seed=42, inplace=False)

    np.testing.assert_allclose(second["predictions"]["mu"], first["predictions"]["mu"] * 2)


def test_shared_slope_and_log_prior(group_data):
    """Two terms sharing a scalar parameter contribute its log density only once."""
    priors = {
        bmb.Block("x", "z"): bmb.Prior("Normal", mu=0, sigma=bmb.Param("tau")),
        "tau": bmb.Prior("HalfNormal", sigma=1),
    }
    data = group_data.assign(y=group_data.x + group_data.z)
    model = bmb.Model("y ~ 0 + x + z", data, priors=priors)
    model.build()
    draws = model.prior_predictive(draws=10, random_seed=42)["prior"].dataset
    idata = xr.DataTree.from_dict({"posterior": draws})

    model.compute_log_prior(idata)

    np.testing.assert_array_equal(draws.x, draws.z)
    np.testing.assert_allclose(draws.mu, draws.x.values[..., None] * data.y.to_numpy())
    assert "x" not in idata["log_prior"] and "z" not in idata["log_prior"]
    expected = norm.logpdf(draws.x, scale=draws.tau)
    np.testing.assert_allclose(idata["log_prior"]["(x, z)"], expected)


def test_multivariate_block_order_and_prediction(group_data):
    """Coefficients in a block follow selection order while predictions follow the design matrix."""
    mu = np.array([1.0, 2.0, 3.0])
    cov = np.eye(3) + 0.2
    priors = {bmb.Block("c", "x"): bmb.Prior("MvNormal", mu=mu, cov=cov)}
    model = bmb.Model("z ~ x + c", group_data, priors=priors)
    model.build()
    draws = model.prior_predictive(draws=8, random_seed=42)["prior"].dataset
    idata = xr.DataTree.from_dict({"posterior": draws})
    new = group_data.iloc[[0, 4, 8]]

    model.compute_log_prior(idata)
    model.predict(idata, data=new)

    joint = draws["(c, x)"].values
    np.testing.assert_array_equal(draws.c, joint[..., :2])
    np.testing.assert_array_equal(draws.x, joint[..., 2])
    expected = multivariate_normal.logpdf(joint[0], mean=mu, cov=cov)
    np.testing.assert_allclose(idata["log_prior"]["(c, x)"][0], expected)

    mean = draws.Intercept.values[..., None] + draws.x.values[..., None] * new.x.to_numpy()
    mean[..., 1:] += draws.c.values
    np.testing.assert_allclose(idata["predictions"]["mu"], mean)


@pytest.mark.parametrize("shape", [(), (2,), (1, 2), (2, 1), (2, 2)])
def test_block_shares_parameters_across_columns_or_logits(group_data, shape):
    """The shape of the random variable determines which coefficients are shared."""
    priors = {bmb.Block("common"): bmb.Prior("Normal", mu=np.zeros(shape), sigma=1)}
    model = bmb.Model("c ~ x + z", group_data, family="categorical", priors=priors)
    model.build()

    draws = model.prior_predictive(draws=4, random_seed=42)["prior"].dataset

    assert draws.x.dims == ("chain", "draw", "c_dim_reduced")
    joint = draws["(x, z)"].values
    assert joint.shape == (1, 4, *shape)
    for i in range(4):
        expected = np.broadcast_to(joint[0, i], (2, 2))
        np.testing.assert_array_equal(draws.x[0, i], expected[0])
        np.testing.assert_array_equal(draws.z[0, i], expected[1])


@pytest.mark.real_sampling
def test_pymc_retains_joint_prior_coordinates(group_data):
    """PyMC retains the joint column labels in the posterior."""
    prior = bmb.Prior("MvNormal", mu=np.zeros(3), cov=np.eye(3))
    model = bmb.Model("z ~ x + c", group_data, priors={bmb.Block("common"): prior})

    draws = model.fit(
        inference_method="pymc", chains=1, draws=20, tune=20, random_seed=42, progressbar=False
    )

    joint = draws.posterior["(x, c)"]
    np.testing.assert_array_equal(joint.sel({"(x, c)_column": "x"}), draws.posterior["x"])


def test_matrix_term_block_predictions(group_data):
    """A joint prior keeps matrix columns in selection order when predicting."""
    data = group_data.assign(y=group_data.x**2)
    formula = bmb.Formula("y ~ 0 + sensors + g", terms={"sensors": ["z", "x"]})
    priors = {bmb.Block("sensors", "g"): bmb.Prior("MvNormal", mu=np.zeros(4), cov=np.eye(4))}
    model = bmb.Model(formula, data, priors=priors)
    model.build()
    draws = model.prior_predictive(draws=5, random_seed=67)["prior"].dataset
    new = data[["x", "g", "z"]].iloc[[3, 0, 6]].assign(extra=1)
    idata = xr.DataTree.from_dict({"posterior": draws})

    model.predict(idata, data=new)

    assert draws.coords["(sensors, g)_column"].values.tolist() == ["z", "x", "g[a]", "g[b]"]
    np.testing.assert_array_equal(draws["(sensors, g)"].values[..., :2], draws.sensors)
    expected = draws.sensors.values @ new[["z", "x"]].to_numpy().T + draws.g.values[..., [1, 0, 0]]
    np.testing.assert_allclose(idata.predictions["mu"], expected)


def test_block_allocates_variance_by_predictor(group_data):
    """Each varying slope has one variance component shared by all groups."""

    def scale(name, weights, start, stop, dims):
        return pm.Deterministic(name, pm.math.sqrt(weights[int(start) : int(stop)]), dims=dims)

    def hierarchy(terms):
        priors = {}
        start = 0

        # Allocate one weight per predictor column, regardless of the number of groups.
        for name, term in terms.items():
            stop = start + term.predictor.shape[1]
            scale_name = f"{name}_scale"
            priors[scale_name] = bmb.Prior(
                "Scale", dist=scale, weights=bmb.Param("phi"), start=start, stop=stop
            )
            priors[name] = bmb.Prior("Normal", mu=0, sigma=bmb.Param(scale_name))
            start = stop

        priors["phi"] = bmb.Prior("Dirichlet", a=np.ones(start))
        return priors

    formula = bmb.Formula("y ~ sensors + (0 + sensors | c)", terms={"sensors": ["x", "z"]})
    data = group_data.assign(y=group_data.x**2)
    priors = {bmb.Block("common", "group_specific"): hierarchy}
    model = bmb.Model(formula, data, priors=priors)
    model.build()

    samples = model.prior_predictive(draws=5, random_seed=42)["prior"].dataset

    assert samples.phi.shape[-1] == 4
    assert samples["sensors|c"].shape[-2:] == (3, 2)
    np.testing.assert_allclose(samples.sensors_scale**2, samples.phi.values[..., :2])
    np.testing.assert_allclose(samples["sensors|c_scale"] ** 2, samples.phi.values[..., 2:])
