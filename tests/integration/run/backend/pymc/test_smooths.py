"""Integration tests for spline priors, bases, and predictions."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from formulae.transforms import CyclicCubicSpline, NaturalCubicSpline, ThinPlateRegressionSpline

import bambi as bmb


@pytest.fixture
def one_group_smooth_data(grouped_smooth_data):
    data = grouped_smooth_data.loc[grouped_smooth_data["group"] == "b"].copy()
    data["group"] = data["group"].cat.remove_unused_categories()
    return data


def spline_priors(center):
    priors = {
        "linear": bmb.Prior("Normal", mu=0, sigma=1),
        "curvature": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1)),
    }
    if not center:
        priors["constant"] = bmb.Prior("Normal", mu=0, sigma=1)
    return priors


def assert_student_t_prior(model, name, nu=4):
    """Test a spline component uses a Student-t prior with the expected degrees of freedom."""
    variable = model.backend.model.named_vars[name]

    # The component must use a Student-t random variable.
    assert variable.owner.op.name == "t"

    # Degrees of freedom may be broadcast across grouped spline components.
    np.testing.assert_allclose(variable.owner.inputs[-3].eval(), nu)


@pytest.mark.parametrize("center", [False, True])
def test_cubic_spline_custom_linear_prior(smooth_data, center):
    """Test cubic splines accept a custom Student-t linear prior."""
    name = f"cr(x, df=6, center={center})"
    priors = spline_priors(center)
    priors["linear"] = bmb.Prior("StudentT", nu=4, mu=0, sigma=1)
    if center:
        formula = f"y ~ {name}"
    else:
        formula = f"y ~ 0 + {name}"

    model = bmb.Model(formula, smooth_data, priors={name: priors})
    model.build()
    prior = model.prior_predictive(draws=10, random_seed=42)["prior"]

    # A custom component prior reaches the underlying PyMC random variable.
    assert_student_t_prior(model, f"{name}_linear")
    assert prior[name].shape == (1, 10, 6)
    assert prior[f"{name}_linear"].shape == (1, 10)


@pytest.mark.parametrize("center", [False, True])
def test_cubic_spline_fixed_curvature(smooth_data, center):
    """Test fixed cubic-spline curvature produces zero curvature coefficients."""
    name = f"cr(x, df=6, center={center})"
    priors = spline_priors(center)
    priors["curvature"] = 0
    if center:
        formula = f"y ~ {name}"
        curvature_start = 1
    else:
        formula = f"y ~ 0 + {name}"
        curvature_start = 2

    with pytest.warns(UserWarning, match="curvature.*usually modeled"):
        model = bmb.Model(formula, smooth_data, priors={name: priors})
    model.build()
    prior = model.prior_predictive(draws=10, random_seed=42)["prior"]

    # Fixed curvature is identically zero for every prior draw.
    assert prior[name].shape == (1, 10, 6)
    np.testing.assert_array_equal(prior[name].values[..., curvature_start:], 0)


@pytest.mark.parametrize("basis", ["cr", "tp"])
@pytest.mark.parametrize(
    ("center", "component"),
    [
        (False, "constant"),
        (False, "linear"),
        (False, "curvature"),
        (True, "linear"),
        (True, "curvature"),
    ],
)
def test_grouped_spline_custom_component_prior(grouped_smooth_data, basis, center, component):
    """Test grouped spline components accept custom Student-t priors."""
    name = f"{basis}(x, df=6, by=group, center={center}, shared=False)"
    priors = spline_priors(center)
    priors[component] = bmb.Prior("StudentT", nu=4, mu=0, sigma=1)
    if center:
        formula = f"y ~ group + {name}"
        curvature_size = 5
    else:
        formula = f"y ~ 0 + group + {name}"
        curvature_size = 4
    if component == "curvature":
        expected_component_size = curvature_size
    else:
        expected_component_size = 3

    model = bmb.Model(formula, grouped_smooth_data, priors={name: priors})
    model.build()
    prior = model.prior_predictive(draws=10, random_seed=42)["prior"]

    # The configured prior is used for the selected grouped component.
    assert_student_t_prior(model, f"{name}_{component}")
    component_draws = prior[f"{name}_{component}"]
    assert component_draws.shape[:2] == (1, 10)
    assert component_draws.shape[-1] == expected_component_size


@pytest.mark.parametrize("basis", ["cr", "tp"])
@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_grouped_spline_fixed_curvature(grouped_smooth_data, basis, center, shared):
    """Test grouped spline curvature can be fixed with shared or separate priors."""
    name = f"{basis}(x, df=6, by=group, center={center}, shared={shared})"
    priors = spline_priors(center)
    priors["curvature"] = 0
    if center:
        curvature_start = 1
    else:
        curvature_start = 2

    with pytest.warns(UserWarning, match="curvature.*usually modeled"):
        model = bmb.Model(f"y ~ 0 + {name}", grouped_smooth_data, priors={name: priors})
    model.build()
    prior = model.prior_predictive(draws=10, random_seed=42)["prior"]

    # Each group's curvature coefficients are zero across every draw.
    np.testing.assert_array_equal(prior[name].values[..., curvature_start:], 0)


@pytest.mark.parametrize("basis", ["cr", "tp"])
@pytest.mark.parametrize("shared", [False, True])
def test_grouped_spline_hyperprior_with_one_group(one_group_smooth_data, basis, shared):
    """Test grouped spline curvature hyperpriors work with a single group."""
    name = f"{basis}(x, df=6, by=group, center=True, shared={shared})"
    priors = {
        "linear": bmb.Prior("Normal", mu=2, sigma=1),
        "curvature": bmb.Prior("StudentT", nu=4, mu=0, sigma=bmb.Prior("HalfNormal", sigma=1)),
    }
    if shared:
        expected_scale_shape = (1, 10)
    else:
        expected_scale_shape = (1, 10, 1)

    model = bmb.Model(f"y ~ group + {name}", one_group_smooth_data, priors={name: priors})
    model.build()
    prior = model.prior_predictive(draws=10, random_seed=42)["prior"]
    scale = prior[f"{name}_curvature_sigma"]

    # Student-t curvature retains its hierarchical scale prior.
    assert_student_t_prior(model, f"{name}_curvature")
    assert prior[name].shape == (1, 10, 1, 6)
    assert scale.shape == expected_scale_shape
    assert (scale > 0).all()


@pytest.mark.parametrize(
    ("basis", "spline_class"),
    [("cr", NaturalCubicSpline), ("tp", ThinPlateRegressionSpline)],
    ids=["cubic", "thin-plate"],
)
@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("out_of_sample", [False, True])
def test_spline_prediction_uses_training_basis(
    smooth_data, basis, spline_class, center, out_of_sample
):
    """Test spline predictions use the basis fitted on the training data."""
    term = f"{basis}(x, df=6, center={center})"
    if center:
        formula = f"y ~ {term}"
    else:
        formula = f"y ~ 0 + {term}"

    model = bmb.Model(formula, smooth_data)
    model.set_alias({term: "curve"})
    model.build()
    posterior = model.prior_predictive(draws=10, random_seed=42)["prior"].dataset
    idata = xr.DataTree.from_dict({"posterior": posterior})

    spline = spline_class()
    spline(smooth_data["x"], df=6, center=center)
    if out_of_sample:
        new_data = pd.DataFrame({"x": [-0.2, 0.1, 0.8, 1.2]})
        prediction_x = new_data["x"]
        result = model.predict(idata, data=new_data, inplace=False)
        predictions = result["predictions"]
    else:
        prediction_x = smooth_data["x"]
        result = model.predict(idata, inplace=False)
        predictions = result["posterior"]

    spline_basis = spline.to_random(spline.eval(prediction_x))
    expected = posterior["curve"].values @ spline_basis.T
    if center:
        expected += posterior["Intercept"].values[..., None]

    # Predictions reuse the fitted transformation rather than refitting on new data.
    assert predictions["mu"].dims == ("chain", "draw", "__obs__")
    np.testing.assert_allclose(predictions["mu"], expected, atol=1e-10)


@pytest.mark.parametrize(
    ("basis", "spline_class"),
    [("cr", NaturalCubicSpline), ("tp", ThinPlateRegressionSpline)],
    ids=["cubic", "thin-plate"],
)
@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("out_of_sample", [False, True])
def test_grouped_spline_prediction_uses_group_bases(
    grouped_smooth_data, basis, spline_class, center, shared, out_of_sample
):
    """Test grouped spline predictions reuse each group's fitted basis."""
    data = grouped_smooth_data
    term = f"{basis}(x, df=6, by=group, center={center}, shared={shared})"
    model = bmb.Model(f"y ~ 0 + {term}", data, family="gaussian", link="identity")
    model.set_alias({term: "curve"})
    model.build()
    prior = model.prior_predictive(draws=10, random_seed=42)
    posterior = prior["prior"].to_dataset()
    idata = xr.DataTree.from_dict({"posterior": posterior})
    coefficients = posterior["curve"].values

    if out_of_sample:
        new_data = data.groupby("group", observed=True).head(1).iloc[::-1]
        new_data = new_data.assign(x=new_data["x"] + 0.02)[["x", "group"]]
        result = model.predict(idata, data=new_data, inplace=False)
        prediction_data = new_data
        predictions = result["predictions"]
    else:
        result = model.predict(idata, inplace=False)
        prediction_data = data
        predictions = result["posterior"]

    expected = np.empty((*coefficients.shape[:2], len(prediction_data)))
    for index, level in enumerate(data["group"].cat.categories):
        spline = spline_class()
        spline(data.loc[data["group"] == level, "x"], df=6, center=center)
        rows = (prediction_data["group"] == level).to_numpy()
        basis_values = spline.to_random(spline.eval(prediction_data.loc[rows, "x"]))
        expected[..., rows] = coefficients[..., index, :] @ basis_values.T

    # Each group uses the appropriate training basis even when observations are reordered.
    assert predictions["mu"].dims == ("chain", "draw", "__obs__")
    np.testing.assert_allclose(predictions["mu"], expected, atol=1e-10)


def test_cyclic_smooth_prediction_respects_period(smooth_data):
    """Test cyclic spline predictions repeat across one full period."""
    term = "cc(x, period=5, df=6)"
    model = bmb.Model(f"y ~ 0 + {term}", smooth_data)
    model.build()
    prior = model.prior_predictive(draws=10, random_seed=42)
    idata = xr.DataTree.from_dict({"posterior": prior["prior"].to_dataset()})
    new_data = pd.DataFrame({"x": [0.5, 1.2, 5.5]})

    spline = CyclicCubicSpline()
    spline(smooth_data["x"], period=5, df=6)
    basis = spline.to_random(spline.eval(new_data["x"]))
    expected = idata["posterior"][term].values @ basis.T

    result = model.predict(idata, data=new_data, inplace=False)
    actual = result["predictions"]["mu"]

    # The fitted cyclic basis is used, and x and x + period give identical values.
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(actual.isel(__obs__=0), actual.isel(__obs__=2))
