import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb

from tests.integration.build.backend.pymc.helpers import ModelComparison


class TestPriors(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(formula, data, family="exgaussian", priors=priors)
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            sigma = pm.HalfNormal("sigma", sigma=np.float64(1), shape=())
            nu = pm.HalfNormal("nu", sigma=np.float64(1), shape=())

            pm.ExGaussian("y1", mu=mu, sigma=sigma, nu=nu, observed=observed, dims="__obs__")

        return model


class TestModeledExponentialMean(ModelComparison):
    data_fixture = "data_n100"
    link = {"mu": "identity", "sigma": "log", "nu": "log"}
    inverse_link = staticmethod(pt.exp)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("y1 ~ y2", "nu ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "sigma": 0.7,
            "nu": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        model = bmb.Model(formula, data, family="exgaussian", link=cls.link, priors=priors)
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
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            z_data = pm.Data("nu_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            sigma = pm.Data("sigma", 0.7)

            nu_intercept = pm.Normal(
                "nu_Intercept_centered", np.float64(0), np.float64(0.5), shape=()
            )
            nu_slope = pm.Normal("nu_y3", np.float64(0), np.float64(0.25), shape=())
            pm.Deterministic("nu_Intercept", nu_intercept - pt.sum(z_mean * nu_slope[None]))
            nu_predictor = nu_intercept + pt.dot(z_data[:, None] - z_mean, nu_slope[None])
            nu_value = cls.inverse_link(nu_predictor)
            nu = pm.Deterministic("nu", nu_value, dims="__obs__")

            pm.ExGaussian("y1", mu=mu, sigma=sigma, nu=nu, observed=observed, dims="__obs__")

        return model


class TestSoftplusLink(TestModeledExponentialMean):
    link = {"mu": "identity", "sigma": "log", "nu": "logexpm1"}
    inverse_link = staticmethod(pt.softplus)


class TestModeledNormalScale(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y1 ~ y2", "sigma ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "sigma": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
            "nu": 1.5,
        }
        return bmb.Model(formula, data, family="exgaussian", priors=priors, center_predictors=False)

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        z = data["y3"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            z_data = pm.Data("sigma_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            sigma_intercept = pm.Normal("sigma_Intercept", np.float64(0), np.float64(0.5), shape=())
            sigma_slope = pm.Normal("sigma_y3", np.float64(0), np.float64(0.25), shape=())
            sigma_predictor = sigma_intercept + z_data * sigma_slope
            sigma_value = pt.exp(sigma_predictor)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")
            nu = pm.Data("nu", 1.5)

            pm.ExGaussian("y1", mu=mu, sigma=sigma, nu=nu, observed=observed, dims="__obs__")

        return model
