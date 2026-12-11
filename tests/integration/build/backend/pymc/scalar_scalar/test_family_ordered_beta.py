import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb
from bambi.backend.pymc.links import logit
from bambi.backend.pymc.utils import OrderedBeta, make_weighted_distribution

from tests.integration.build.backend.pymc.helpers import ModelComparison, centered_linear_predictor


class TestPriors(ModelComparison):
    data_fixture = "zero_one_data"

    @staticmethod
    def make_bambi_model(data):
        formula = "y ~ x"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(formula, data, family="ordered_beta", priors=priors)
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

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            intercept = intercept + pt.sum(x_mean * slope[None])
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            probability = logit(predictor)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            kappa = pm.HalfCauchy("kappa", beta=np.float64(1), shape=())
            cut0 = pm.Normal("cut0", np.float64(-1), np.float64(1.5), shape=())
            logdelta = pm.Normal("logdelta", np.float64(0.3), np.float64(1.1), shape=())

            lower_cut = cut0
            upper_cut = lower_cut + pt.exp(logdelta)

            OrderedBeta("y", mu, kappa, lower_cut, upper_cut, observed=observed, dims="__obs__")

        return model


class TestWeightedLikelihood(ModelComparison):
    data_fixture = "bounded_beta_data"
    link = {"mu": "logit", "kappa": "log", "cut0": "identity", "logdelta": "identity"}
    inverse_link = staticmethod(pt.exp)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("weighted(y, w) ~ x", "kappa ~ z")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=0.5),
            "cut0": -0.7,
            "logdelta": 0.3,
            "kappa": {
                "Intercept": bmb.Prior("Normal", mu=0.25, sigma=0.5),
                "z": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        model = bmb.Model(formula, data, family="ordered_beta", link=cls.link, priors=priors)
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["y"].to_numpy()
        x = data["x"].to_numpy()
        w = data["w"].to_numpy()
        z = data["z"].to_numpy()
        x_mean = np.array([x.mean()])
        z_mean = np.array([z.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")
            weights = pm.Data("w_data", w, dims="__obs__")
            kappa_data = pm.Data("kappa_z_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            intercept = intercept + pt.sum(x_mean * slope[None])
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            probability = logit(predictor)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            cut0 = pm.Data("cut0", -0.7)
            logdelta = pm.Data("logdelta", 0.3)

            kappa_intercept = pm.Normal(
                "kappa_Intercept", np.float64(0.25), np.float64(0.5), shape=()
            )
            kappa_slope = pm.Normal("kappa_z", np.float64(0), np.float64(0.25), shape=())
            kappa_intercept = kappa_intercept + pt.sum(z_mean * kappa_slope[None])
            kappa_predictor = kappa_intercept + pt.dot(
                kappa_data[:, None] - z_mean, kappa_slope[None]
            )
            kappa_value = cls.inverse_link(kappa_predictor)
            kappa = pm.Deterministic("kappa", kappa_value, dims="__obs__")

            lower_cut = cut0
            upper_cut = lower_cut + pt.exp(logdelta)

            weighted_beta = make_weighted_distribution(OrderedBeta)
            weighted_beta(
                "y",
                weights=weights,
                mu=mu,
                kappa=kappa,
                c0=lower_cut,
                c1=upper_cut,
                observed=observed,
                dims="__obs__",
            )

        return model


class TestSoftplusLink(TestWeightedLikelihood):
    link = {"mu": "logit", "kappa": "logexpm1", "cut0": "identity", "logdelta": "identity"}
    inverse_link = staticmethod(pt.softplus)


class TestModeledCutpoints(ModelComparison):
    data_fixture = "bounded_beta_data"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ x", "cut0 ~ z", "logdelta ~ z")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=0.5),
            "kappa": 4.0,
            "cut0": {
                "Intercept": bmb.Prior("Normal", mu=-1, sigma=0.75),
                "z": bmb.Prior("Normal", mu=0, sigma=0.5),
            },
            "logdelta": {
                "Intercept": bmb.Prior("Normal", mu=0.3, sigma=0.5),
                "z": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        return bmb.Model(formula, data, family="ordered_beta", priors=priors)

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
            cut0_data = pm.Data("cut0_z_data", z, dims="__obs__")
            logdelta_data = pm.Data("logdelta_z_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            predictor = centered_linear_predictor(intercept, x_data, slope, x.mean())
            probability = logit(predictor)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            kappa = pm.Data("kappa", 4.0)

            cut0_intercept = pm.Normal("cut0_Intercept", np.float64(-1), np.float64(0.75), shape=())
            cut0_slope = pm.Normal("cut0_z", np.float64(0), np.float64(0.5), shape=())
            cut0_predictor = centered_linear_predictor(
                cut0_intercept, cut0_data, cut0_slope, z.mean()
            )
            cut0 = pm.Deterministic("cut0", cut0_predictor, dims="__obs__")

            logdelta_intercept = pm.Normal(
                "logdelta_Intercept", np.float64(0.3), np.float64(0.5), shape=()
            )
            logdelta_slope = pm.Normal("logdelta_z", np.float64(0), np.float64(0.25), shape=())
            logdelta_predictor = centered_linear_predictor(
                logdelta_intercept, logdelta_data, logdelta_slope, z.mean()
            )
            logdelta = pm.Deterministic("logdelta", logdelta_predictor, dims="__obs__")

            lower_cut = cut0
            upper_cut = lower_cut + pt.exp(logdelta)

            OrderedBeta("y", mu, kappa, lower_cut, upper_cut, observed=observed, dims="__obs__")

        return model
