"""Spline coefficient draws and fixed-draw predictions without model fitting."""

import pytest
import numpy as np
import bambi as bmb

import pandas as pd
from formulae.transforms import NaturalCubicSpline, ThinPlateRegressionSpline
from xarray import DataTree

RANDOM_SEED = sum(map(ord, "Test smooths"))


@pytest.fixture
def prediction_data(grouped_smooth_data):
    return {
        "smooth": pd.DataFrame({"x": [-0.2, 0.1, 0.8, 1.2]}),
        "grouped": grouped_smooth_data.iloc[[10, 30, 70]],
    }


def posterior_draws(prior):
    return DataTree.from_dict({"posterior": prior["prior"].to_dataset()})


def direct_grouped_prediction(training, new_data, coefficients, center, kind):
    expected = np.zeros((*coefficients.shape[:2], len(new_data)))
    for i, level in enumerate(training.group.cat.categories):
        spline = {"cr": NaturalCubicSpline, "tp": ThinPlateRegressionSpline}[kind]()
        spline(training.loc[training.group == level, "x"], df=6, center=center)
        rows = np.asarray(new_data.group == level)
        basis = spline.to_random(spline.eval(new_data.loc[rows, "x"]))
        expected[..., rows] = coefficients[..., i, :] @ basis.T
    return expected


class TestCr:
    @staticmethod
    def name(center):
        return f"cr(x, df=6, center={center})"

    @staticmethod
    def formula(name, center):
        return f"y ~ {name}" if center else f"y ~ 0 + {name}"

    @pytest.mark.parametrize("center", [False, True])
    def test_predict(self, smooth_data, prediction_data, center):
        name = self.name(center)
        model = bmb.Model(self.formula(name, center), smooth_data)
        model.set_alias({name: "curve"})
        model.build()
        prior = model.prior_predictive(draws=3, random_seed=RANDOM_SEED)
        draws = posterior_draws(prior)
        for data in (None, prediction_data["smooth"]):
            result = model.predict(draws, data=data, inplace=False)
            basis = (
                model.parameters["mu"]
                .terms[name]
                .term.eval_new_data(smooth_data if data is None else data)
            )
            expected = result["posterior"]["curve"].values @ basis.T
            if center:
                expected += result["posterior"]["Intercept"].values[..., None]
            group = "posterior" if data is None else "predictions"
            np.testing.assert_allclose(result[group]["mu"].values, expected, atol=1e-10)

    @pytest.mark.parametrize("center", [False, True])
    def test_custom_prior_mixed(self, smooth_data, center):
        name = self.name(center)
        priors = default_priors(center)
        priors["linear"] = bmb.Prior("StudentT", nu=4, mu=0, sigma=1)

        model = bmb.Model(self.formula(name, center), smooth_data, priors={name: priors})
        model.build()
        prior = model.prior_predictive(draws=2, random_seed=RANDOM_SEED)["prior"]

        assert prior[name].shape == (1, 2, 6)
        assert prior[f"{name}_linear"].shape == (1, 2)

    @pytest.mark.parametrize("center", [False, True])
    def test_fixed_curvature(self, smooth_data, center):
        name = self.name(center)
        priors = default_priors(center)
        priors["curvature"] = 0

        with pytest.warns(UserWarning, match="curvature.*usually modeled"):
            model = bmb.Model(self.formula(name, center), smooth_data, priors={name: priors})
        model.build()
        prior = model.prior_predictive(draws=2, random_seed=RANDOM_SEED)["prior"]

        curvature_start = 1 if center else 2
        np.testing.assert_array_equal(prior[name].values[..., curvature_start:], 0)


class TestCrTpBy:
    @pytest.fixture(autouse=True, params=["cr", "tp"])
    def set_basis(self, request):
        self.basis = request.param

    def name(self, center, shared):
        return f"{self.basis}(x, df=6, by=group, center={center}, shared={shared})"

    @staticmethod
    def formula(name, center):
        return f"y ~ group + {name}" if center else f"y ~ 0 + group + {name}"

    @pytest.mark.parametrize("center", [False, True])
    @pytest.mark.parametrize("shared", [False, True])
    def test_predict(self, grouped_smooth_data, prediction_data, center, shared):
        name = self.name(center, shared)
        model = bmb.Model(f"y ~ 0 + {name}", grouped_smooth_data)
        model.set_alias({name: "curve"})
        model.build()
        prior = model.prior_predictive(draws=3, random_seed=RANDOM_SEED)
        draws = posterior_draws(prior)
        for data in (None, prediction_data["grouped"]):
            prediction = model.predict(draws, data=data, inplace=False)
            expected_data = grouped_smooth_data if data is None else data
            expected = direct_grouped_prediction(
                grouped_smooth_data,
                expected_data,
                prior["prior"]["curve"].values,
                center,
                self.basis,
            )

            group = "posterior" if data is None else "predictions"
            np.testing.assert_allclose(prediction[group]["mu"].values, expected, atol=1e-10)

    @pytest.mark.parametrize("center", [False, True])
    @pytest.mark.parametrize("component", ["constant", "linear", "curvature"])
    def test_custom_prior_mixed(self, grouped_smooth_data, center, component):
        if center and component == "constant":
            pytest.skip("Centered smooths do not have a constant component.")

        name = self.name(center, shared=False)
        priors = default_priors(center)
        priors[component] = bmb.Prior("StudentT", nu=4, mu=0, sigma=1)

        model = bmb.Model(self.formula(name, center), grouped_smooth_data, priors={name: priors})
        model.build()
        prior = model.prior_predictive(draws=2, random_seed=RANDOM_SEED)["prior"]

        expected_size = 5 if center else 4
        assert prior[f"{name}_{component}"].shape[-1] == (
            expected_size if component == "curvature" else 3
        )

    @pytest.mark.parametrize("center", [False, True])
    @pytest.mark.parametrize("shared", [False, True])
    def test_fixed_curvature(self, grouped_smooth_data, center, shared):
        name = self.name(center, shared)
        priors = default_priors(center)
        priors["curvature"] = 0

        with pytest.warns(UserWarning, match="curvature.*usually modeled"):
            model = bmb.Model(f"y ~ 0 + {name}", grouped_smooth_data, priors={name: priors})
        model.build()
        prior = model.prior_predictive(draws=2, random_seed=RANDOM_SEED)["prior"]

        curvature_start = 1 if center else 2
        np.testing.assert_array_equal(prior[name].values[..., curvature_start:], 0)

    @pytest.mark.parametrize("distribution", ["Normal", "StudentT"])
    def test_incompatible_arr_rejected(self, grouped_smooth_data, distribution):
        name = self.name(center=True, shared=False)
        kwargs = {"nu": 4} if distribution == "StudentT" else {}
        priors = {
            "linear": bmb.Prior("Normal", mu=0, sigma=1),
            "curvature": bmb.Prior(distribution, mu=[0, 1], sigma=1, **kwargs),
        }
        model = bmb.Model(f"y ~ {name}", grouped_smooth_data, priors={name: priors})

        with pytest.raises(ValueError):
            model.build()
            model.prior_predictive(draws=1, random_seed=RANDOM_SEED)

    @pytest.mark.parametrize("shared", [False, True])
    def test_hyperpriors_one_level(self, one_group_smooth_data, shared):
        name = self.name(center=True, shared=shared)
        priors = {
            "linear": bmb.Prior("Normal", mu=2, sigma=1),
            "curvature": bmb.Prior(
                "StudentT",
                nu=4,
                mu=0,
                sigma=bmb.Prior("HalfNormal", sigma=1),
            ),
        }
        model = bmb.Model(
            self.formula(name, center=True), one_group_smooth_data, priors={name: priors}
        )
        model.build()
        prior = model.prior_predictive(draws=2, random_seed=RANDOM_SEED)["prior"]

        assert prior[name].shape == (1, 2, 1, 6)


class TestTp:
    @staticmethod
    def name(center):
        return f"tp(x, df=6, center={center})"

    @pytest.mark.parametrize("center", [False, True])
    def test_predict(self, smooth_data, prediction_data, center):
        name = self.name(center)
        formula = f"y ~ 0 + {name}" if not center else f"y ~ {name}"
        model = bmb.Model(formula, smooth_data)
        model.set_alias({name: "surface"})
        model.build()
        prior = model.prior_predictive(draws=3, random_seed=RANDOM_SEED)
        draws = posterior_draws(prior)
        for data in (None, prediction_data["smooth"]):
            result = model.predict(draws, data=data, inplace=False)
            basis = (
                model.parameters["mu"]
                .terms[name]
                .term.eval_new_data(smooth_data if data is None else data)
            )
            expected = result["posterior"]["surface"].values @ basis.T
            if center:
                expected += result["posterior"]["Intercept"].values[..., None]
            group = "posterior" if data is None else "predictions"
            np.testing.assert_allclose(result[group]["mu"].values, expected, atol=1e-10)


@pytest.fixture
def one_group_smooth_data(grouped_smooth_data):
    data = grouped_smooth_data.loc[grouped_smooth_data.group == "b"].copy()
    data["group"] = data.group.cat.remove_unused_categories()
    return data


def default_priors(center):
    priors = {
        "linear": bmb.Prior("Normal", mu=0, sigma=1),
        "curvature": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1)),
    }
    if not center:
        priors["constant"] = bmb.Prior("Normal", mu=0, sigma=1)
    return priors
