import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb
from bambi.backend.pymc.links import cloglog, logit, probit

from tests.integration.build.backend.pymc.helpers import ModelComparison, centered_linear_predictor


class TestPrecisionPrior(ModelComparison):
    data_fixture = "proportion_response"
    link = "logit"
    inverse_link = staticmethod(logit)

    @classmethod
    def make_bambi_model(cls, data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(formula, data, family="beta", link=cls.link, priors=priors)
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
            probability = cls.inverse_link(predictor)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            kappa = pm.HalfCauchy("kappa", beta=np.float64(1), shape=())

            alpha = mu * kappa
            beta = (1 - mu) * kappa

            pm.Beta("y1", alpha=alpha, beta=beta, observed=observed, dims="__obs__")

        return model


class TestCloglogLink(TestPrecisionPrior):
    link = "cloglog"
    inverse_link = staticmethod(cloglog)


class TestProbitLink(ModelComparison):
    data_fixture = "proportion_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "kappa": 5,
        }
        model = bmb.Model(formula, data, family="beta", link="probit", priors=priors)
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
            probability = probit(predictor)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            kappa = pm.Data("kappa", 5)

            alpha = mu * kappa
            beta = (1 - mu) * kappa

            pm.Beta("y1", alpha=alpha, beta=beta, observed=observed, dims="__obs__")

        return model


class TestSoftplusPrecision(ModelComparison):
    data_fixture = "proportion_response"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y1 ~ y2", "kappa ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "kappa": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        return bmb.Model(
            formula,
            data,
            family="beta",
            link={"mu": "logit", "kappa": "logexpm1"},
            priors=priors,
        )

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
            z_data = pm.Data("kappa_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = centered_linear_predictor(intercept, x_data, slope, x.mean())
            probability = logit(predictor)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            kappa_intercept = pm.Normal("kappa_Intercept", np.float64(0), np.float64(0.5), shape=())
            kappa_slope = pm.Normal("kappa_y3", np.float64(0), np.float64(0.25), shape=())
            kappa_predictor = centered_linear_predictor(
                kappa_intercept, z_data, kappa_slope, z.mean()
            )
            kappa_value = pt.softplus(kappa_predictor)
            kappa = pm.Deterministic("kappa", kappa_value, dims="__obs__")

            alpha = mu * kappa
            beta = (1 - mu) * kappa

            pm.Beta("y1", alpha=alpha, beta=beta, observed=observed, dims="__obs__")

        return model
