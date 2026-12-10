import numpy as np
import pandas as pd
import pymc as pm
import pytest
import pytensor.tensor as pt
from pymc.pytensorf import constant_fold
from pytensor.graph.replace import clone_replace

import bambi as bmb
from bambi.backend.pymc.utils import make_competing_risks_distribution
from tests.integration.build.backend.pymc.helpers import ModelComparison, assert_models_equivalent


@pytest.fixture
def mgus_competing_risks_data():
    return pd.DataFrame(
        {
            "time": [0.5, 1.25, 3.0, 2.0, 4.5, 5.0],
            "status": ["event", "event", "right", "event", "event", "right"],
            "cause": ["progression", "death", "none", "death", "progression", "none"],
            "age_decades": [-1.5, 0.5, -0.5, 1.5, 0.0, 1.0],
        }
    )


def assert_competing_risks_model(actual, expected, **parameter_values):
    # Compare the model structures and check how Bambi connects the observed data.
    (response,) = actual.observed_RVs
    observed = actual.rvs_to_values[response]

    assert actual.coords == expected.coords
    assert actual.named_vars_to_dims == expected.named_vars_to_dims
    assert response.ndim == 1
    assert observed is actual["time_data"]
    assert response.owner.inputs[-3] is actual["status_data"]
    assert response.owner.inputs[-2] is actual["cause_data"]
    assert_models_equivalent(actual, expected)

    # Build both log-likelihood graphs and substitute fixed data and parameter values.
    actual_logp = pm.logp(response, observed, warn_rvs=False)
    expected_response = expected["time"]
    expected_logp = pm.logp(
        expected_response, expected.rvs_to_values[expected_response], warn_rvs=False
    )
    row_logps = []
    for model, logp in ((actual, actual_logp), (expected, expected_logp)):
        values = {variable: pt.constant(variable.get_value()) for variable in model.data_vars}
        values.update({model[name]: pt.constant(value) for name, value in parameter_values.items()})
        row_logps.append(clone_replace(logp, replace=values))

    # Evaluate and compare one log-likelihood contribution per observation.
    actual_rows, expected_rows = constant_fold(row_logps)
    assert actual_rows.shape == (len(actual.coords["__obs__"]),)
    np.testing.assert_allclose(actual_rows, expected_rows)


class TestExponential(ModelComparison):
    data_fixture = "competing_risks_data"

    def test_bambi_matches_pymc(self, request):
        """The exponential reference uses one hazard per cause."""
        data = request.getfixturevalue(self.data_fixture)
        model = self.make_bambi_model(data)
        expected = self.make_pymc_model(data)
        model.build()
        actual = model.backend.model
        mu = np.column_stack((1 + data["time"], 2 + data["time"] ** 2))
        assert_competing_risks_model(actual, expected, mu=mu)

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("risks(time, status, cause) ~ x", data, family="exponential")

    @staticmethod
    def make_pymc_model(data):
        time = data["time"].to_numpy()
        status = data["status"].map({"event": 0, "right": 1}).to_numpy(dtype=int)
        cause = data["cause"].map({"none": 0, "cause_a": 1, "cause_b": 2}).to_numpy(dtype=int)
        x = data["x"].to_numpy()
        x_mean = x.mean()
        slope_scale = 2.5 * (1 / x.std())
        intercept_scale = np.sqrt(2.5**2 + (slope_scale * x_mean) ** 2)
        coords = {"__obs__": range(len(time)), "cause_dim": ("cause_a", "cause_b")}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("time_data", time, dims="__obs__")
            status_data = pm.Data("status_data", status, dims="__obs__")
            cause_data = pm.Data("cause_data", cause, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")

            slope = pm.Normal("x", np.zeros(2), np.full(2, slope_scale), dims="cause_dim")
            intercept = pm.Normal(
                "Intercept_centered", np.zeros(2), np.full(2, intercept_scale), dims="cause_dim"
            )
            pm.Deterministic("Intercept", intercept - x_mean * slope, dims="cause_dim")
            centered_x = x_data[:, None] - np.array([x_mean])
            predictor = intercept + pt.dot(centered_x, slope[None, :])
            predictor = pt.broadcast_to(
                predictor, (model.dim_lengths["__obs__"], model.dim_lengths["cause_dim"])
            )
            mu = pm.Deterministic("mu", pt.exp(predictor), dims=("__obs__", "cause_dim"))

            lam = 1 / mu
            competing_exponential = make_competing_risks_distribution(pm.Exponential)
            competing_exponential(
                "time",
                lam=lam,
                status=status_data,
                cause=cause_data,
                observed=observed,
                dims="__obs__",
            )

        return model


class TestNonlinearPredictor(ModelComparison):
    data_fixture = "competing_risks_data"

    @pytest.mark.parametrize("family", ["exponential", "weibull_ph"])
    def test_bambi_matches_pymc(self, request, family):
        """The nonlinear rate predictor broadcasts over competing causes."""
        data = request.getfixturevalue(self.data_fixture)
        model = self.make_bambi_model(data, family)
        expected = self.make_pymc_model(data, family)

        model.build()

        assert_models_equivalent(model.backend.model, expected)

    @staticmethod
    def make_bambi_model(data, family):
        formula = bmb.Formula(
            "risks(time, status, cause) ~ rate * x",
            "rate ~ 1 + z",
            nlpars=("rate",),
        )
        return bmb.Model(formula, data, family=family)

    @staticmethod
    def make_pymc_model(data, family):
        time = data["time"].to_numpy()
        status = data["status"].map({"event": 0, "right": 1}).to_numpy(dtype=int)
        cause = data["cause"].map({"none": 0, "cause_a": 1, "cause_b": 2}).to_numpy(dtype=int)
        x = data["x"].to_numpy()
        z = data["z"].to_numpy()
        z_mean = np.array([z.mean()])
        coords = {"__obs__": range(len(time)), "cause_dim": ("cause_a", "cause_b")}
        model = pm.Model(coords=coords)

        with model:
            z_data = pm.Data("rate_z_data", z, dims="__obs__")
            x_name = "mu__x_data" if family == "exponential" else "lam__x_data"
            x_data = pm.Data(x_name, x, dims="__obs__")
            observed = pm.Data("time_data", time, dims="__obs__")
            status_data = pm.Data("status_data", status, dims="__obs__")
            cause_data = pm.Data("cause_data", cause, dims="__obs__")

            rate_slope = pm.Normal("rate_z", np.float64(0), np.float64(1), shape=())
            rate_intercept = pm.Normal(
                "rate_Intercept_centered", np.float64(0), np.float64(1), shape=()
            )
            intercept_adjustment = pt.sum(z_mean * rate_slope[None])
            pm.Deterministic("rate_Intercept", rate_intercept - intercept_adjustment)
            centered_z = z_data[:, None] - z_mean
            rate_value = rate_intercept + pt.dot(centered_z, rate_slope[None])
            rate = pm.Deterministic("rate", rate_value, dims="__obs__")
            predictor = rate * x_data
            shape = (model.dim_lengths["__obs__"], model.dim_lengths["cause_dim"])
            predictor = pt.broadcast_to(predictor[:, None], shape)

            if family == "exponential":
                mu = pm.Deterministic("mu", pt.exp(predictor), dims=("__obs__", "cause_dim"))
                distribution = make_competing_risks_distribution(pm.Exponential)
                distribution(
                    "time",
                    lam=1 / mu,
                    status=status_data,
                    cause=cause_data,
                    observed=observed,
                    dims="__obs__",
                )
            else:
                alpha = pm.HalfCauchy("alpha", beta=np.float64(1), dims="cause_dim")
                lam = pm.Deterministic("lam", pt.exp(predictor), dims=("__obs__", "cause_dim"))
                distribution = make_competing_risks_distribution(pm.Weibull)
                distribution(
                    "time",
                    alpha=alpha,
                    beta=lam ** (-1 / alpha),
                    status=status_data,
                    cause=cause_data,
                    observed=observed,
                    dims="__obs__",
                )

        return model


class TestWeibull(ModelComparison):
    def test_bambi_matches_pymc(self):
        """The Weibull reference preserves cause-specific mean and shape."""
        data = pd.DataFrame(
            {
                "time": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
                "status": ["event", "event", "right", "event", "event", "right"],
                "cause": ["cv_death", "noncv_death", "none", "cv_death", "noncv_death", "none"],
                "age_c": [-12.0, 7.0, -5.0, 18.0, 3.0, 10.0],
                "sex": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                "treatment": ["A", "B", "B", "B", "A", "A"],
            }
        )
        model = self.make_bambi_model(data)
        expected = self.make_pymc_model(data)
        model.build()

        mu = np.column_stack((4 + data["time"], 10 + data["time"]))
        assert_competing_risks_model(model.backend.model, expected, mu=mu, alpha=[1.5, 1.2])

    @staticmethod
    def make_bambi_model(data):
        # Match the competing-risks model in the continuous-time survival notebook.
        priors = {
            "Intercept": bmb.Prior("Normal", mu=2.5, sigma=2),
            "age_c": bmb.Prior("Normal", mu=0, sigma=0.5),
            "sex": bmb.Prior("Normal", mu=0, sigma=1),
            "treatment": bmb.Prior("Normal", mu=0, sigma=1),
            "alpha": bmb.Prior("LogNormal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            "risks(time, status, cause) ~ age_c + sex + treatment",
            data,
            family="weibull",
            link="log",
            priors=priors,
        )

    @staticmethod
    def make_pymc_model(data):
        time = data["time"].to_numpy()
        status = data["status"].map({"event": 0, "right": 1}).to_numpy(dtype=int)
        cause = data["cause"].map({"none": 0, "cv_death": 1, "noncv_death": 2}).to_numpy(dtype=int)
        age = data["age_c"].to_numpy()
        sex = data["sex"].to_numpy()
        treatment = data["treatment"].eq("B").to_numpy(dtype=float)
        means = np.column_stack((age, sex, treatment)).mean(axis=0)
        treatment_dim = "treatment_dim_reduced"
        coords = {
            "__obs__": range(len(time)),
            "cause_dim": ("cv_death", "noncv_death"),
            treatment_dim: ["B"],
        }
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("time_data", time, dims="__obs__")
            status_data = pm.Data("status_data", status, dims="__obs__")
            cause_data = pm.Data("cause_data", cause, dims="__obs__")
            age_data = pm.Data("age_c_data", age, dims="__obs__")
            sex_data = pm.Data("sex_data", sex, dims="__obs__")
            treatment_data = pm.Data(
                "treatment_data", treatment[:, None], dims=("__obs__", treatment_dim)
            )

            cause_dim = "cause_dim"
            zero = np.zeros(2)
            one = np.ones(2)
            intercept = pm.Normal(
                "Intercept_centered", np.full(2, 2.5), np.full(2, 2.0), dims=cause_dim
            )
            age_effect = pm.Normal("age_c", zero, np.full(2, 0.5), dims=cause_dim)
            sex_effect = pm.Normal("sex", zero, one, dims=cause_dim)
            treatment_effect = pm.Normal(
                "treatment", zero[None, :], one[None, :], dims=(treatment_dim, cause_dim)
            )
            alpha = pm.LogNormal("alpha", np.array([0.0]), np.array([0.5]), dims=cause_dim)

            design = pt.concatenate([age_data[:, None], sex_data[:, None], treatment_data], axis=1)
            coefficients = pt.concatenate(
                [age_effect[None, :], sex_effect[None, :], treatment_effect.reshape((-1, 2))],
                axis=0,
            )
            pm.Deterministic("Intercept", intercept - pt.dot(means, coefficients), dims=cause_dim)
            predictor = intercept + pt.dot(design - means, coefficients)
            dims = ("__obs__", cause_dim)
            shape = tuple(model.dim_lengths[dim] for dim in dims)
            mu = pm.Deterministic("mu", pt.exp(pt.broadcast_to(predictor, shape)), dims=dims)

            competing_weibull = make_competing_risks_distribution(pm.Weibull)
            competing_weibull(
                "time",
                alpha=alpha,
                beta=mu / pt.gamma(1 + 1 / alpha),
                status=status_data,
                cause=cause_data,
                observed=observed,
                dims="__obs__",
            )

        return model


class TestWeibullPH(ModelComparison):
    data_fixture = "mgus_competing_risks_data"

    def test_bambi_matches_pymc(self, request):
        """The proportional hazards reference preserves the cause-specific hazards."""
        data = request.getfixturevalue(self.data_fixture)
        model = self.make_bambi_model(data)
        expected = self.make_pymc_model(data)
        model.build()
        actual = model.backend.model
        log_lam = np.array([-2.0, -3.5]) + data["age_decades"].to_numpy()[:, None] * [0.4, 0.1]
        lam = np.exp(log_lam)
        alpha = np.broadcast_to([1.4, 0.8], lam.shape)
        assert_competing_risks_model(actual, expected, lam=lam, alpha=alpha)

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("risks(time, status, cause) ~ age_decades", "alpha ~ 1")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=-2, sigma=1),
            "age_decades": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": {"Intercept": bmb.Prior("Normal", mu=0, sigma=0.5)},
        }
        return bmb.Model(formula, data, family="weibull_ph", priors=priors, center_predictors=False)

    @staticmethod
    def make_pymc_model(data):
        time = data["time"].to_numpy()
        status = data["status"].map({"event": 0, "right": 1}).to_numpy(dtype=int)
        cause = data["cause"].map({"none": 0, "death": 1, "progression": 2}).to_numpy(dtype=int)
        age = data["age_decades"].to_numpy()
        coords = {"__obs__": range(len(time)), "cause_dim": ("death", "progression")}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("time_data", time, dims="__obs__")
            status_data = pm.Data("status_data", status, dims="__obs__")
            cause_data = pm.Data("cause_data", cause, dims="__obs__")
            age_data = pm.Data("age_decades_data", age, dims="__obs__")

            slope = pm.Normal("age_decades", np.zeros(2), np.full(2, 0.5), dims="cause_dim")
            intercept = pm.Normal("Intercept", np.full(2, -2.0), np.ones(2), dims="cause_dim")
            shape_intercept = pm.Normal(
                "alpha_Intercept", np.zeros(2), np.full(2, 0.5), dims="cause_dim"
            )
            dims = ("__obs__", "cause_dim")
            shape = tuple(model.dim_lengths[dim] for dim in dims)
            predictor = intercept + pt.dot(age_data[:, None], slope[None, :])
            lam = pm.Deterministic("lam", pt.exp(pt.broadcast_to(predictor, shape)), dims=dims)
            shape_predictor = pt.broadcast_to(shape_intercept[None, :], shape)
            alpha = pm.Deterministic("alpha", pt.exp(shape_predictor), dims=dims)

            beta = lam ** (-1 / alpha)
            competing_weibull = make_competing_risks_distribution(pm.Weibull)
            competing_weibull(
                "time",
                alpha=alpha,
                beta=beta,
                status=status_data,
                cause=cause_data,
                observed=observed,
                dims="__obs__",
            )

        return model
