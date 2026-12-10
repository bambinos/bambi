import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb

from tests.integration.build.backend.pymc.helpers import ModelComparison


class TestInverseLink(ModelComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ n1"
        priors = {
            "Intercept": bmb.Prior("HalfNormal", sigma=1),
            "n1": bmb.Prior("HalfNormal", sigma=0.5),
        }
        return bmb.Model(formula, data, family="gamma", priors=priors, center_predictors=False)

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["n1"].to_numpy(dtype=float)
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("n1_data", x, dims="__obs__")

            intercept = pm.HalfNormal("Intercept", sigma=np.float64(1), shape=())
            slope = pm.HalfNormal("n1", sigma=np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu_value = pt.reciprocal(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            alpha = pm.HalfCauchy("alpha", beta=np.float64(1), shape=())

            sigma = mu / alpha**0.5

            pm.Gamma("y1", mu=mu, sigma=sigma, observed=observed, dims="__obs__")

        return model


class TestFixedShape(ModelComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": 2.5,
        }
        model = bmb.Model(formula, data, family="gamma", link="log", priors=priors)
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
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            alpha = pm.Data("alpha", 2.5)

            sigma = mu / alpha**0.5

            pm.Gamma("y1", mu=mu, sigma=sigma, observed=observed, dims="__obs__")

        return model


class TestModeledShape(ModelComparison):
    data_fixture = "positive_response"
    link = {"mu": "log", "alpha": "log"}
    inverse_link = staticmethod(pt.exp)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("y1 ~ y2", "alpha ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        model = bmb.Model(
            formula,
            data,
            family="gamma",
            link=cls.link,
            priors=priors,
        )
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
            z_data = pm.Data("alpha_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            alpha_intercept = pm.Normal(
                "alpha_Intercept_centered", np.float64(0), np.float64(0.5), shape=()
            )
            alpha_slope = pm.Normal("alpha_y3", np.float64(0), np.float64(0.25), shape=())
            pm.Deterministic(
                "alpha_Intercept", alpha_intercept - pt.sum(z_mean * alpha_slope[None])
            )
            alpha_predictor = alpha_intercept + pt.dot(z_data[:, None] - z_mean, alpha_slope[None])
            alpha_value = cls.inverse_link(alpha_predictor)
            alpha = pm.Deterministic("alpha", alpha_value, dims="__obs__")

            sigma = mu / alpha**0.5

            pm.Gamma("y1", mu=mu, sigma=sigma, observed=observed, dims="__obs__")

        return model


class TestSoftplusLink(TestModeledShape):
    link = {"mu": "log", "alpha": "logexpm1"}
    inverse_link = staticmethod(pt.softplus)
