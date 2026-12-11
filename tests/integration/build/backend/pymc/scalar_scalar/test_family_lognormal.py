import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb
from bambi.backend.pymc.links import identity

from tests.integration.build.backend.pymc.helpers import ModelComparison, centered_linear_predictor


class TestScalePrior(ModelComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(formula, data, family="lognormal", priors=priors)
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

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            intercept = intercept + pt.sum(x_mean * slope[None])
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            sigma = pm.HalfNormal("sigma", sigma=np.float64(1), shape=())

            pm.LogNormal("y1", mu=mu, sigma=sigma, observed=observed, dims="__obs__")

        return model


class TestFixedScale(ModelComparison):
    data_fixture = "positive_response"
    link = "identity"
    inverse_link = staticmethod(identity)

    @classmethod
    def make_bambi_model(cls, data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "sigma": 0.7,
        }
        model = bmb.Model(formula, data, family="lognormal", link=cls.link, priors=priors)
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            intercept = intercept + pt.sum(x_mean * slope[None])
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mu = pm.Deterministic("mu", cls.inverse_link(predictor), dims="__obs__")

            sigma = pm.Data("sigma", 0.7)

            pm.LogNormal("y1", mu=mu, sigma=sigma, observed=observed, dims="__obs__")

        return model


class TestLogLink(TestFixedScale):
    link = "log"
    inverse_link = staticmethod(pt.exp)


class TestModeledScale(ModelComparison):
    data_fixture = "positive_response"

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
        }
        return bmb.Model(formula, data, family="lognormal", priors=priors)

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
            predictor = centered_linear_predictor(intercept, x_data, slope, x.mean())
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            sigma_intercept = pm.Normal("sigma_Intercept", np.float64(0), np.float64(0.5), shape=())
            sigma_slope = pm.Normal("sigma_y3", np.float64(0), np.float64(0.25), shape=())
            sigma_predictor = centered_linear_predictor(
                sigma_intercept, z_data, sigma_slope, z.mean()
            )
            sigma_value = pt.exp(sigma_predictor)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

            pm.LogNormal("y1", mu=mu, sigma=sigma, observed=observed, dims="__obs__")

        return model
