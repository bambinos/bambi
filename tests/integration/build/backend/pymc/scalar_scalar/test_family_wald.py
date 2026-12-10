import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb
from bambi.backend.pymc.links import inverse_squared

from tests.integration.build.backend.pymc.helpers import ModelComparison


class TestInverseSquaredLink(ModelComparison):
    data_fixture = "positive_response"
    link = "inverse_squared"
    inverse_link = staticmethod(inverse_squared)

    @classmethod
    def make_bambi_model(cls, data):
        formula = "y1 ~ n1"
        priors = {
            "Intercept": bmb.Prior("HalfNormal", sigma=1),
            "n1": bmb.Prior("HalfNormal", sigma=0.5),
        }
        model = bmb.Model(
            formula, data, family="wald", link=cls.link, priors=priors, center_predictors=False
        )
        return model

    @classmethod
    def make_pymc_model(cls, data):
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
            mu_value = cls.inverse_link(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            lam = pm.HalfCauchy("lam", beta=np.float64(1), shape=())

            pm.Wald("y1", mu=mu, lam=lam, observed=observed, dims="__obs__")

        return model


class TestInverseLink(TestInverseSquaredLink):
    link = "inverse"
    inverse_link = staticmethod(pt.reciprocal)


class TestFixedShape(ModelComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "lam": 2.5,
        }
        model = bmb.Model(formula, data, family="wald", link="log", priors=priors)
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

            lam = pm.Data("lam", 2.5)

            pm.Wald("y1", mu=mu, lam=lam, observed=observed, dims="__obs__")

        return model


class TestModeledShape(ModelComparison):
    data_fixture = "positive_response"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y1 ~ y2", "lam ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "lam": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        model = bmb.Model(
            formula,
            data,
            family="wald",
            link={"mu": "log", "lam": "log"},
            priors=priors,
        )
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
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            z_data = pm.Data("lam_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mu_value = pt.exp(predictor)
            mu = pm.Deterministic("mu", mu_value, dims="__obs__")

            lam_intercept = pm.Normal(
                "lam_Intercept_centered", np.float64(0), np.float64(0.5), shape=()
            )
            lam_slope = pm.Normal("lam_y3", np.float64(0), np.float64(0.25), shape=())
            pm.Deterministic("lam_Intercept", lam_intercept - pt.sum(z_mean * lam_slope[None]))
            lam_predictor = lam_intercept + pt.dot(z_data[:, None] - z_mean, lam_slope[None])
            lam_value = pt.exp(lam_predictor)
            lam = pm.Deterministic("lam", lam_value, dims="__obs__")

            pm.Wald("y1", mu=mu, lam=lam, observed=observed, dims="__obs__")

        return model
