from sys import float_info

import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison


class TestVaryingTrialsWithDefaultMixturePrior(ModelComparison):
    data_fixture = "binomial_counts"

    @staticmethod
    def make_bambi_model(data):
        formula = "prop(successes, trials) ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            formula, data, family="zero_inflated_binomial", priors=priors, center_predictors=False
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
            p = pm.Deterministic("p", probability, dims="__obs__")

            psi = pm.Beta("psi", alpha=np.float64(2), beta=np.float64(2), shape=())

            pm.ZeroInflatedBinomial(
                "successes", psi=psi, n=n, p=p, observed=observed, dims="__obs__"
            )

        return model


class TestModeledSuccessAndMixtureProbabilities(ModelComparison):
    data_fixture = "binomial_counts"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("prop(successes, trials) ~ y2", "psi ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "psi": {
                "Intercept": bmb.Prior("Normal", mu=0.25, sigma=1),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.75),
            },
        }
        return bmb.Model(
            formula, data, family="zero_inflated_binomial", priors=priors, center_predictors=False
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
            psi_data = pm.Data("psi_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)
            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            p = pm.Deterministic("p", probability, dims="__obs__")

            psi_intercept = pm.Normal("psi_Intercept", np.float64(0.25), np.float64(1), shape=())
            psi_slope = pm.Normal("psi_y3", np.float64(0), np.float64(0.75), shape=())
            psi_predictor = psi_intercept + psi_data * psi_slope
            mixture_probability = pt.sigmoid(psi_predictor)
            mixture_probability = pt.switch(pt.eq(mixture_probability, 0), eps, mixture_probability)
            mixture_probability = pt.switch(
                pt.eq(mixture_probability, 1), 1 - eps, mixture_probability
            )
            psi = pm.Deterministic("psi", mixture_probability, dims="__obs__")

            pm.ZeroInflatedBinomial(
                "successes", psi=psi, n=n, p=p, observed=observed, dims="__obs__"
            )

        return model


class TestLiteralTrialsWithFixedMixtureProbability(ModelComparison):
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
            probability = pt.sigmoid(predictor)
            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            p = pm.Deterministic("p", probability, dims="__obs__")

            psi = pm.Data("psi", 0.65)

            pm.ZeroInflatedBinomial(
                "successes", psi=psi, n=trials, p=p, observed=observed, dims="__obs__"
            )

        return model
