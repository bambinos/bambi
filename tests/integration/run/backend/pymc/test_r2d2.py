"""Draws and predictions of models with R2D2 and R2D2M2 priors."""

import numpy as np
import pytest
import xarray as xr
from scipy.stats import beta, dirichlet, norm

import bambi as bmb

DIMS = ("chain", "draw")
PRIORS = {bmb.Block("common", "group_specific"): bmb.R2D2M2(mean_r2=0.3, prec_r2=5)}


def draw_from_prior(data):
    model = bmb.Model("z ~ x + c + (x|g)", data, priors=PRIORS)
    model.build()
    draws = model.prior_predictive(draws=8, random_seed=42)["prior"].dataset
    return model, xr.DataTree.from_dict({"posterior": draws})


def test_scales_allocate_the_explained_variance(group_data):
    """Each coefficient gets its share of the explained variance, relative to sigma."""
    _, idata = draw_from_prior(group_data)
    draws = idata["posterior"].dataset
    variance = draws.phi * draws.R2 / (1 - draws.R2)
    expected = (draws.sigma * np.sqrt(variance)).transpose(*DIMS, ...)

    # The categorical predictor contributes two consecutive columns.
    scales = [draws[f"{name}_scale"] for name in ("x", "c", "1|g", "x|g")]
    actual = np.dstack(scales)

    x_std = np.std(group_data.x)
    std = [x_std, np.std(group_data.c == "b"), np.std(group_data.c == "c"), 1, x_std]
    np.testing.assert_allclose(actual * std, expected)


def test_log_prior(group_data):
    """The log prior follows the distributions in the documentation."""
    model, idata = draw_from_prior(group_data)
    draws = idata["posterior"].dataset

    model.compute_log_prior(idata)

    log_prior = idata["log_prior"].dataset
    phi = draws.phi.to_numpy().reshape(-1, 5)
    expected = {
        "R2": beta.logpdf(draws.R2, 1.5, 3.5),
        "phi": dirichlet.logpdf(phi.T / phi.sum(axis=1), np.full(5, 0.5)).reshape(1, 8),
        "x": norm.logpdf(draws.x, scale=draws.x_scale),
        "c": norm.logpdf(draws.c, scale=draws.c_scale),
        "1|g": norm.logpdf(draws["1|g"], scale=draws["1|g_scale"].to_numpy()[..., None]),
        "x|g": norm.logpdf(draws["x|g"], scale=draws["x|g_scale"].to_numpy()[..., None]),
    }
    for name, values in expected.items():
        np.testing.assert_allclose(log_prior[name], values)


@pytest.mark.parametrize("sparse", [False, True])
def test_new_groups_use_the_shared_scales(group_data, monkeypatch, sparse):
    """The effects of a new group follow the scales of the varying coefficients."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse)
    model, idata = draw_from_prior(group_data)
    new = group_data.iloc[:2].assign(g="new")
    for name in ("Intercept", "x", "c"):
        idata["posterior"][name] *= 0

    first = model.predict(idata, data=new, random_seed=42, inplace=False)
    for name in ("1|g_scale", "x|g_scale"):
        idata["posterior"][name] *= 2
    second = model.predict(idata, data=new, random_seed=42, inplace=False)

    assert (first["predictions"]["mu"] != 0).all()
    np.testing.assert_allclose(second["predictions"]["mu"], 2 * first["predictions"]["mu"])


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("factor", ["g", "g:h", "g:h:t"])
def test_new_groups_use_interaction_scales(group_data, monkeypatch, sparse, factor):
    """New groups reuse the scale at each combination of predictor levels."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse)
    data = group_data.assign(h=group_data.d, t=group_data.c)
    model = bmb.Model(
        f"z ~ 0 + (0 + c:d | {factor})", data, priors={bmb.Block("group_specific"): bmb.R2D2M2()}
    )
    model.set_alias({f"c:d|{factor}": "interaction"})
    model.build()
    draws = model.prior_predictive(draws=3, random_seed=42)["prior"].dataset
    idata = xr.DataTree.from_dict({"posterior": draws})
    new = data.assign(g="new", h="u", t="a")

    first = model.predict(idata, data=new, random_seed=42, inplace=False)
    idata["posterior"]["interaction_scale"].loc[{"c_dim": "b", "d_dim": "u"}] *= 2
    second = model.predict(idata, data=new, random_seed=42, inplace=False)

    multiplier = np.where((new.c == "b") & (new.d == "u"), 2, 1)
    np.testing.assert_allclose(second["predictions"]["mu"], first["predictions"]["mu"] * multiplier)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("factor", ["g:h", "g:h:t"])
def test_new_crossed_group_intercepts(group_data, monkeypatch, sparse, factor):
    """Each new combination gets one intercept, shared by repeated observations."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse)
    data = group_data.assign(h=group_data.d, t=group_data.c)
    model = bmb.Model(
        f"z ~ 0 + (1|{factor})", data, priors={bmb.Block("group_specific"): bmb.R2D2M2()}
    )
    model.build()
    draws = model.prior_predictive(draws=8, random_seed=12)["prior"].dataset
    idata = xr.DataTree.from_dict({"posterior": draws})
    new = data.iloc[:4].assign(g=["a", "new", "new", "new"], h=["u", "u", "u", "v"])

    pred = model.predict(idata, data=new, random_seed=45, inplace=False).predictions["mu"]

    known = draws[f"1|{factor}"].sel(g_dim="a", h_dim="u")
    if factor == "g:h:t":
        known = known.sel(t_dim="a")
    np.testing.assert_allclose(pred.values[..., 0], known)
    np.testing.assert_array_equal(pred.values[..., 1], pred.values[..., 2])
    assert not np.allclose(pred.values[..., 1], pred.values[..., 3])


@pytest.mark.real_sampling
@pytest.mark.parametrize("center", [False, True])
def test_fit(group_data, center):
    """The posterior keeps aliased scales and omits standardized offsets."""
    model = bmb.Model("z ~ x + c + (x|g)", group_data, priors=PRIORS, center_predictors=center)
    model.set_alias({"x": "slope", "x|g": "varying_slope"})

    idata = model.fit(
        inference_method="pymc", chains=1, draws=20, tune=20, random_seed=42, progressbar=False
    )

    posterior = idata["posterior"].dataset
    assert {"slope_scale", "varying_slope_scale"} <= set(posterior)
    assert posterior.phi.sizes == {"chain": 1, "draw": 20, "phi_dim": 5}
    np.testing.assert_allclose(posterior.phi.sum("phi_dim"), 1)
    assert not [name for name in posterior if name.endswith("_offset")]
    model.predict(idata, data=group_data.iloc[:2].assign(g=["a", "new"]))
    assert np.isfinite(idata["predictions"]["mu"]).all()
