import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb

from tests.integration.build.backend.pymc.helpers import ModelComparison


class TestFixedParameters(ModelComparison):
    # Fixed degrees of freedom and scale
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y1 ~ 1", data, family="t", priors={"nu": 7, "sigma": 0.5})

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        response_mean = y.mean()
        response_scale = y.std()
        intercept_scale = 2.5 * response_scale
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)
        n_obs = model.dim_lengths["__obs__"]

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            intercept = pm.Normal("Intercept", response_mean, intercept_scale, shape=())
            nu = pm.Data("nu", 7)
            sigma = pm.Data("sigma", 0.5)
            mean = pt.broadcast_to(intercept[None], (n_obs,))
            mu = pm.Deterministic("mu", mean, dims="__obs__")
            pm.StudentT("y1", nu=nu, mu=mu, sigma=sigma, observed=observed, dims="__obs__")

        return model


class TestPriors(ModelComparison):
    # Default priors for degrees of freedom, scale and intercept
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y1 ~ 1", data, family="t")

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        response_mean = y.mean()
        response_scale = y.std()
        intercept_scale = 2.5 * response_scale
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)
        n_obs = model.dim_lengths["__obs__"]

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            intercept = pm.Normal("Intercept", response_mean, intercept_scale, shape=())
            nu = pm.Gamma("nu", alpha=np.float64(2), beta=np.float64(0.1), shape=())
            sigma = pm.HalfStudentT("sigma", nu=np.float64(4), sigma=response_scale, shape=())
            mean = pt.broadcast_to(intercept[None], (n_obs,))
            mu = pm.Deterministic("mu", mean, dims="__obs__")
            pm.StudentT("y1", nu=nu, mu=mu, sigma=sigma, observed=observed, dims="__obs__")

        return model


class TestModeledScale(ModelComparison):
    # Log links for modeled auxiliary parameters
    # Modeled scale with fixed degrees of freedom
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y1 ~ y2", "sigma ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=2),
            "y2": bmb.Prior("Normal", mu=0, sigma=1),
            "sigma": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
            "nu": 7,
        }
        model = bmb.Model(formula, data, family="t", priors=priors)
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        z = data["y3"].to_numpy()
        x_mean = np.array([x.mean()])
        z_mean = np.array([z.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            x_data = pm.Data("y2_data", x, dims="__obs__")
            sigma_data = pm.Data("sigma_y3_data", z, dims="__obs__")
            observed = pm.Data("y1_data", y, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(2), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(1), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            mean = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mu = pm.Deterministic("mu", mean, dims="__obs__")

            nu = pm.Data("nu", 7)
            sigma_intercept = pm.Normal(
                "sigma_Intercept_centered", np.float64(0), np.float64(0.5), shape=()
            )
            sigma_slope = pm.Normal("sigma_y3", np.float64(0), np.float64(0.25), shape=())
            pm.Deterministic(
                "sigma_Intercept", sigma_intercept - pt.sum(z_mean * sigma_slope[None])
            )
            sigma_predictor = sigma_intercept + pt.dot(
                sigma_data[:, None] - z_mean, sigma_slope[None]
            )
            sigma_value = pt.exp(sigma_predictor)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")
            pm.StudentT("y1", nu=nu, mu=mu, sigma=sigma, observed=observed, dims="__obs__")

        return model


class TestModeledNu(ModelComparison):
    # Log links for modeled auxiliary parameters
    # Modeled degrees of freedom with fixed scale
    data_fixture = "data_n100"
    link = {"mu": "identity", "sigma": "log", "nu": "log"}
    inverse_link = staticmethod(pt.exp)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("y1 ~ y2", "nu ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=2),
            "y2": bmb.Prior("Normal", mu=0, sigma=1),
            "nu": {
                "Intercept": bmb.Prior("Normal", mu=2, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
            "sigma": 0.5,
        }
        model = bmb.Model(formula, data, family="t", link=cls.link, priors=priors)
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        z = data["y3"].to_numpy()
        x_mean = np.array([x.mean()])
        z_mean = np.array([z.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            x_data = pm.Data("y2_data", x, dims="__obs__")
            nu_data = pm.Data("nu_y3_data", z, dims="__obs__")
            observed = pm.Data("y1_data", y, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(2), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(1), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            mean = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mu = pm.Deterministic("mu", mean, dims="__obs__")

            sigma = pm.Data("sigma", 0.5)
            nu_intercept = pm.Normal(
                "nu_Intercept_centered", np.float64(2), np.float64(0.5), shape=()
            )
            nu_slope = pm.Normal("nu_y3", np.float64(0), np.float64(0.25), shape=())
            pm.Deterministic("nu_Intercept", nu_intercept - pt.sum(z_mean * nu_slope[None]))
            nu_predictor = nu_intercept + pt.dot(nu_data[:, None] - z_mean, nu_slope[None])
            nu_value = cls.inverse_link(nu_predictor)
            nu = pm.Deterministic("nu", nu_value, dims="__obs__")
            pm.StudentT("y1", nu=nu, mu=mu, sigma=sigma, observed=observed, dims="__obs__")

        return model


class TestSoftplusLink(TestModeledNu):
    link = {"mu": "identity", "sigma": "log", "nu": "logexpm1"}
    inverse_link = staticmethod(pt.softplus)


class TestModeledParameters(ModelComparison):
    # Log links for modeled auxiliary parameters
    # Separate formulas for degrees of freedom and scale
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y1 ~ y2", "sigma ~ y3", "nu ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=2),
            "y2": bmb.Prior("Normal", mu=0, sigma=1),
            "sigma": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
            "nu": {
                "Intercept": bmb.Prior("Normal", mu=2, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        return bmb.Model(formula, data, family="t", priors=priors, center_predictors=False)

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        z = data["y3"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            x_data = pm.Data("y2_data", x, dims="__obs__")
            sigma_data = pm.Data("sigma_y3_data", z, dims="__obs__")
            nu_data = pm.Data("nu_y3_data", z, dims="__obs__")
            observed = pm.Data("y1_data", y, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(2), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(1), shape=())
            mean = intercept + x_data * slope
            mu = pm.Deterministic("mu", mean, dims="__obs__")

            sigma_intercept = pm.Normal("sigma_Intercept", np.float64(0), np.float64(0.5), shape=())
            sigma_slope = pm.Normal("sigma_y3", np.float64(0), np.float64(0.25), shape=())
            sigma_predictor = sigma_intercept + sigma_data * sigma_slope
            sigma_value = pt.exp(sigma_predictor)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")
            nu_intercept = pm.Normal("nu_Intercept", np.float64(2), np.float64(0.5), shape=())
            nu_slope = pm.Normal("nu_y3", np.float64(0), np.float64(0.25), shape=())
            nu_predictor = nu_intercept + nu_data * nu_slope
            nu_value = pt.exp(nu_predictor)
            nu = pm.Deterministic("nu", nu_value, dims="__obs__")
            pm.StudentT("y1", nu=nu, mu=mu, sigma=sigma, observed=observed, dims="__obs__")

        return model
