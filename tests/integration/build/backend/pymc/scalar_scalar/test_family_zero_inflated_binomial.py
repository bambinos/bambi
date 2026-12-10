import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb
from bambi.backend.pymc.links import logit, probit

from tests.integration.build.backend.pymc.helpers import ModelComparison


class TestVaryingTrials(ModelComparison):
    data_fixture = "binomial_counts"

    @staticmethod
    def make_bambi_model(data):
        formula = "prop(successes, trials) ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(formula, data, family="zero_inflated_binomial", priors=priors)
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["successes"].to_numpy()
        x = data["y2"].to_numpy()
        trials = data["trials"].to_numpy()
        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("successes_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            n = pm.Data("trials_data", trials, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            probability = logit(predictor)
            p = pm.Deterministic("p", probability, dims="__obs__")

            psi = pm.Beta("psi", alpha=np.float64(2), beta=np.float64(2), shape=())

            pm.ZeroInflatedBinomial(
                "successes", psi=psi, n=n, p=p, observed=observed, dims="__obs__"
            )

        return model


class TestModeledProbabilities(ModelComparison):
    data_fixture = "binomial_counts"
    link = {"p": "logit", "psi": "logit"}
    inverse_link = staticmethod(logit)

    @classmethod
    def make_bambi_model(cls, data):
        formula = bmb.Formula("prop(successes, trials) ~ y2", "psi ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "psi": {
                "Intercept": bmb.Prior("Normal", mu=0.25, sigma=1),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.75),
            },
        }
        model = bmb.Model(
            formula, data, family="zero_inflated_binomial", link=cls.link, priors=priors
        )
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["successes"].to_numpy()
        x = data["y2"].to_numpy()
        trials = data["trials"].to_numpy()
        z = data["y3"].to_numpy()
        x_mean = np.array([x.mean()])
        z_mean = np.array([z.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("successes_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            n = pm.Data("trials_data", trials, dims="__obs__")
            psi_data = pm.Data("psi_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            probability = cls.inverse_link(predictor)
            p = pm.Deterministic("p", probability, dims="__obs__")

            psi_intercept = pm.Normal(
                "psi_Intercept_centered", np.float64(0.25), np.float64(1), shape=()
            )
            psi_slope = pm.Normal("psi_y3", np.float64(0), np.float64(0.75), shape=())
            pm.Deterministic("psi_Intercept", psi_intercept - pt.sum(z_mean * psi_slope[None]))
            psi_predictor = psi_intercept + pt.dot(psi_data[:, None] - z_mean, psi_slope[None])
            mixture_probability = logit(psi_predictor)
            psi = pm.Deterministic("psi", mixture_probability, dims="__obs__")

            pm.ZeroInflatedBinomial(
                "successes", psi=psi, n=n, p=p, observed=observed, dims="__obs__"
            )

        return model


class TestProbitLink(TestModeledProbabilities):
    link = {"p": "probit", "psi": "logit"}
    inverse_link = staticmethod(probit)


class TestLiteralTrials(ModelComparison):
    data_fixture = "binomial_counts"

    @staticmethod
    def make_bambi_model(data):
        formula = "prop(successes, 10) ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "psi": 0.65,
        }
        return bmb.Model(
            formula, data, family="zero_inflated_binomial", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["successes"].to_numpy()
        x = data["y2"].to_numpy()
        trials = 10
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("successes_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            probability = logit(predictor)
            p = pm.Deterministic("p", probability, dims="__obs__")

            psi = pm.Data("psi", 0.65)

            pm.ZeroInflatedBinomial(
                "successes", psi=psi, n=trials, p=p, observed=observed, dims="__obs__"
            )

        return model
