import pytest
import numpy as np
import pandas as pd
from formulae.transforms import NaturalCubicSpline, ThinPlateRegressionSpline
from xarray import DataTree
import bambi as bmb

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
    @pytest.mark.parametrize("new_data", [False, True])
    def test_predict(self, smooth_data, prediction_data, center, new_data):
        name = self.name(center)
        model = bmb.Model(self.formula(name, center), smooth_data)
        model.set_alias({name: "curve"})
        model.build()
        prior = model.prior_predictive(draws=3, random_seed=RANDOM_SEED)
        draws = posterior_draws(prior)
        data = prediction_data["smooth"] if new_data else None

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
    @pytest.mark.parametrize("new_data", [False, True])
    def test_predict(self, grouped_smooth_data, prediction_data, center, shared, new_data):
        name = self.name(center, shared)
        model = bmb.Model(f"y ~ 0 + {name}", grouped_smooth_data)
        model.set_alias({name: "curve"})
        model.build()
        prior = model.prior_predictive(draws=3, random_seed=RANDOM_SEED)
        draws = posterior_draws(prior)
        data = prediction_data["grouped"] if new_data else None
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


class TestTp:
    @staticmethod
    def name(center):
        return f"tp(x, df=6, center={center})"

    @pytest.mark.parametrize("center", [False, True])
    @pytest.mark.parametrize("new_data", [False, True])
    def test_predict(self, smooth_data, prediction_data, center, new_data):
        name = self.name(center)
        formula = f"y ~ 0 + {name}" if not center else f"y ~ {name}"
        model = bmb.Model(formula, smooth_data)
        model.set_alias({name: "surface"})
        model.build()
        prior = model.prior_predictive(draws=3, random_seed=RANDOM_SEED)
        draws = posterior_draws(prior)
        data = prediction_data["smooth"] if new_data else None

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
