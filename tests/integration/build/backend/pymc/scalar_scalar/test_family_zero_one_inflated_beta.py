import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb
from bambi.backend.pymc.links import cloglog, logit
from bambi.backend.pymc.utils import ZeroOneInflatedBeta

from tests.integration.build.backend.pymc.helpers import ModelComparison


class TestPriors(ModelComparison):
    data_fixture = "zero_one_data"

    @staticmethod
    def make_bambi_model(data):
        formula = "y ~ x"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(formula, data, family="zero_one_inflated_beta", priors=priors)
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        x = data["x"].to_numpy()
        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            probability = logit(predictor)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            kappa = pm.HalfCauchy("kappa", beta=np.float64(1), shape=())
            zoi = pm.Beta("zoi", alpha=np.float64(1), beta=np.float64(1), shape=())
            coi = pm.Beta("coi", alpha=np.float64(1), beta=np.float64(1), shape=())

            ZeroOneInflatedBeta("y", mu, kappa, zoi, coi, observed=observed, dims="__obs__")

        return model


class TestModeledInflation(ModelComparison):
    data_fixture = "bounded_beta_data"
    link = {"mu": "logit", "kappa": "log", "zoi": "logit", "coi": "logit"}
    inverse_link = staticmethod(logit)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("y ~ x", "zoi ~ z", "coi ~ z")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=0.5),
            "kappa": 4.0,
            "zoi": {
                "Intercept": bmb.Prior("Normal", mu=-0.5, sigma=1),
                "z": bmb.Prior("Normal", mu=0, sigma=0.5),
            },
            "coi": {
                "Intercept": bmb.Prior("Normal", mu=0.25, sigma=0.75),
                "z": bmb.Prior("Normal", mu=0, sigma=0.35),
            },
        }
        model = bmb.Model(
            formula, data, family="zero_one_inflated_beta", link=cls.link, priors=priors
        )
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["y"].to_numpy()
        x = data["x"].to_numpy()
        z = data["z"].to_numpy()
        x_mean = np.array([x.mean()])
        z_mean = np.array([z.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")
            zoi_data = pm.Data("zoi_z_data", z, dims="__obs__")
            coi_data = pm.Data("coi_z_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            probability = logit(predictor)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            kappa = pm.Data("kappa", 4.0)

            zoi_intercept = pm.Normal(
                "zoi_Intercept_centered", np.float64(-0.5), np.float64(1), shape=()
            )
            zoi_slope = pm.Normal("zoi_z", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("zoi_Intercept", zoi_intercept - pt.sum(z_mean * zoi_slope[None]))
            zoi_predictor = zoi_intercept + pt.dot(zoi_data[:, None] - z_mean, zoi_slope[None])
            zoi_value = cls.inverse_link(zoi_predictor)
            zoi = pm.Deterministic("zoi", zoi_value, dims="__obs__")

            coi_intercept = pm.Normal(
                "coi_Intercept_centered", np.float64(0.25), np.float64(0.75), shape=()
            )
            coi_slope = pm.Normal("coi_z", np.float64(0), np.float64(0.35), shape=())
            pm.Deterministic("coi_Intercept", coi_intercept - pt.sum(z_mean * coi_slope[None]))
            coi_predictor = coi_intercept + pt.dot(coi_data[:, None] - z_mean, coi_slope[None])
            coi_value = logit(coi_predictor)
            coi = pm.Deterministic("coi", coi_value, dims="__obs__")

            ZeroOneInflatedBeta("y", mu, kappa, zoi, coi, observed=observed, dims="__obs__")

        return model


class TestCloglogLink(TestModeledInflation):
    link = {"mu": "logit", "kappa": "log", "zoi": "cloglog", "coi": "logit"}
    inverse_link = staticmethod(cloglog)


class TestModeledPrecision(ModelComparison):
    data_fixture = "bounded_beta_data"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ x", "kappa ~ z")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=0.5),
            "zoi": 0.4,
            "coi": 0.65,
            "kappa": {
                "Intercept": bmb.Prior("Normal", mu=0.25, sigma=0.5),
                "z": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        return bmb.Model(
            formula, data, family="zero_one_inflated_beta", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        x = data["x"].to_numpy()
        z = data["z"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")
            kappa_data = pm.Data("kappa_z_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            probability = logit(predictor)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            zoi = pm.Data("zoi", 0.4)
            coi = pm.Data("coi", 0.65)

            kappa_intercept = pm.Normal(
                "kappa_Intercept", np.float64(0.25), np.float64(0.5), shape=()
            )
            kappa_slope = pm.Normal("kappa_z", np.float64(0), np.float64(0.25), shape=())
            kappa_predictor = kappa_intercept + kappa_data * kappa_slope
            kappa_value = pt.exp(kappa_predictor)
            kappa = pm.Deterministic("kappa", kappa_value, dims="__obs__")

            ZeroOneInflatedBeta("y", mu, kappa, zoi, coi, observed=observed, dims="__obs__")

        return model
