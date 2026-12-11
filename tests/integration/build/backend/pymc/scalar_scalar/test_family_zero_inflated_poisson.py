import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb
from bambi.backend.pymc.links import logit, probit

from tests.integration.build.backend.pymc.helpers import ModelComparison, centered_linear_predictor


def test_probability_slopes_are_scaled_jointly_with_an_explicit_prior():
    data = pd.DataFrame({"y": [1, 0, 2, 3], "x": [9, 9, 11, 11], "z": [1, 5, 1, 5]})
    formula = bmb.Formula("y ~ x", "psi ~ x + z")
    model = bmb.Model(formula, data, family="zero_inflated_poisson")
    terms = model.parameters["psi"].common_terms
    factor = 1 / np.sqrt(1 + 10**2 + (3 / 2) ** 2)
    np.testing.assert_allclose(terms["x"].prior.args["sigma"], factor)
    np.testing.assert_allclose(terms["z"].prior.args["sigma"], factor / 2)

    priors = {"psi": {"x": bmb.Prior("Normal", mu=0, sigma=2)}}
    model = bmb.Model(formula, data, family="zero_inflated_poisson", priors=priors)
    terms = model.parameters["psi"].common_terms
    np.testing.assert_allclose(terms["x"].prior.args["sigma"], 2)
    np.testing.assert_allclose(terms["z"].prior.args["sigma"], 1 / np.sqrt(2**2 + 3**2))


class TestMixturePrior(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        formula = "n1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(formula, data, family="zero_inflated_poisson", priors=priors)
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["n1"].to_numpy()
        x = data["y2"].to_numpy()
        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("n1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            intercept = intercept + pt.sum(x_mean * slope[None])
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mean = pt.exp(predictor)
            mu = pm.Deterministic("mu", mean, dims="__obs__")

            psi = pm.Beta("psi", alpha=np.float64(2), beta=np.float64(2), shape=())

            pm.ZeroInflatedPoisson("n1", psi=psi, mu=mu, observed=observed, dims="__obs__")

        return model


class TestModeledMixture(ModelComparison):
    data_fixture = "data_n100"
    link = {"mu": "log", "psi": "logit"}
    inverse_link = staticmethod(logit)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("n1 ~ y2", "psi ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "psi": {
                "Intercept": bmb.Prior("Normal", mu=0.25, sigma=1),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.75),
            },
        }
        model = bmb.Model(
            formula, data, family="zero_inflated_poisson", link=cls.link, priors=priors
        )
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["n1"].to_numpy()
        x = data["y2"].to_numpy()
        z = data["y3"].to_numpy()
        x_mean = np.array([x.mean()])
        z_mean = np.array([z.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("n1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            psi_data = pm.Data("psi_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            intercept = intercept + pt.sum(x_mean * slope[None])
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mean = pt.exp(predictor)
            mu = pm.Deterministic("mu", mean, dims="__obs__")

            psi_intercept = pm.Normal("psi_Intercept", np.float64(0.25), np.float64(1), shape=())
            psi_slope = pm.Normal("psi_y3", np.float64(0), np.float64(0.75), shape=())
            psi_intercept = psi_intercept + pt.sum(z_mean * psi_slope[None])
            psi_predictor = psi_intercept + pt.dot(psi_data[:, None] - z_mean, psi_slope[None])
            mixture_probability = cls.inverse_link(psi_predictor)
            psi = pm.Deterministic("psi", mixture_probability, dims="__obs__")

            pm.ZeroInflatedPoisson("n1", psi=psi, mu=mu, observed=observed, dims="__obs__")

        return model


class TestProbitLink(TestModeledMixture):
    link = {"mu": "log", "psi": "probit"}
    inverse_link = staticmethod(probit)


class TestFixedMixture(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        formula = "n1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "psi": 0.65,
        }
        return bmb.Model(formula, data, family="zero_inflated_poisson", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        y = data["n1"].to_numpy()
        x = data["y2"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("n1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = centered_linear_predictor(intercept, x_data, slope, x.mean())
            mean = pt.exp(predictor)
            mu = pm.Deterministic("mu", mean, dims="__obs__")

            psi = pm.Data("psi", 0.65)

            pm.ZeroInflatedPoisson("n1", psi=psi, mu=mu, observed=observed, dims="__obs__")

        return model
