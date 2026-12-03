from sys import float_info

import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison


class TestDefaultPrecisionPrior(ModelComparison):
    data_fixture = "binomial_counts"

    @staticmethod
    def make_bambi_model(data):
        formula = "prop(successes, trials) ~ y2"

        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            formula, data, family="beta_binomial", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["successes"].to_numpy()
        x = data["y2"].to_numpy()
        trials = data["trials"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("successes_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            n = pm.Data("trials_data", trials, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)

            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            mu = pm.Deterministic("mu", probability, dims="__obs__")
            kappa = pm.HalfCauchy("kappa", beta=np.float64(1), shape=())
            alpha = mu * kappa
            beta = (1 - mu) * kappa
            pm.BetaBinomial(
                "successes", n=n, alpha=alpha, beta=beta, observed=observed, dims="__obs__"
            )

        return model


class TestFixedPrecision(ModelComparison):
    data_fixture = "binomial_counts"

    @staticmethod
    def make_bambi_model(data):
        formula = "prop(successes, trials) ~ y2"

        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "kappa": 5,
        }
        return bmb.Model(
            formula, data, family="beta_binomial", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["successes"].to_numpy()
        x = data["y2"].to_numpy()
        trials = data["trials"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("successes_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            n = pm.Data("trials_data", trials, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)

            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            mu = pm.Deterministic("mu", probability, dims="__obs__")
            kappa = pm.Data("kappa", 5)
            alpha = mu * kappa
            beta = (1 - mu) * kappa
            pm.BetaBinomial(
                "successes", n=n, alpha=alpha, beta=beta, observed=observed, dims="__obs__"
            )

        return model


class TestModeledPrecision(ModelComparison):
    data_fixture = "binomial_counts"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("prop(successes, trials) ~ y2", "kappa ~ y3")

        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "kappa": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        return bmb.Model(
            formula, data, family="beta_binomial", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["successes"].to_numpy()
        x = data["y2"].to_numpy()
        trials = data["trials"].to_numpy()
        z = data["y3"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("successes_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            n = pm.Data("trials_data", trials, dims="__obs__")
            z_data = pm.Data("kappa_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)

            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            mu = pm.Deterministic("mu", probability, dims="__obs__")
            kappa_intercept = pm.Normal("kappa_Intercept", np.float64(0), np.float64(0.5), shape=())
            kappa_slope = pm.Normal("kappa_y3", np.float64(0), np.float64(0.25), shape=())
            kappa_predictor = kappa_intercept + z_data * kappa_slope
            kappa_value = pt.exp(kappa_predictor)
            kappa = pm.Deterministic("kappa", kappa_value, dims="__obs__")

            alpha = mu * kappa
            beta = (1 - mu) * kappa
            pm.BetaBinomial(
                "successes", n=n, alpha=alpha, beta=beta, observed=observed, dims="__obs__"
            )

        return model
