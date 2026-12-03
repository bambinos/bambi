from sys import float_info

import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison


class TestDefaultDispersionAndMixturePriors(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        formula = "n1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            formula,
            data,
            family="zero_inflated_negativebinomial",
            priors=priors,
            center_predictors=False,
        )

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
            predictor = intercept + x_data * slope
            mean = pt.exp(predictor)
            mu = pm.Deterministic("mu", mean, dims="__obs__")

            alpha = pm.HalfCauchy("alpha", beta=np.float64(1), shape=())

            psi = pm.Beta("psi", alpha=np.float64(2), beta=np.float64(2), shape=())

            pm.ZeroInflatedNegativeBinomial(
                "n1", psi=psi, mu=mu, alpha=alpha, observed=observed, dims="__obs__"
            )

        return model


class TestModeledDispersionAndMixtureProbability(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("n1 ~ y2", "alpha ~ y3", "psi ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
            "psi": {
                "Intercept": bmb.Prior("Normal", mu=0.25, sigma=1),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.75),
            },
        }
        return bmb.Model(
            formula,
            data,
            family="zero_inflated_negativebinomial",
            priors=priors,
            center_predictors=False,
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["n1"].to_numpy()
        x = data["y2"].to_numpy()
        z = data["y3"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("n1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            alpha_data = pm.Data("alpha_y3_data", z, dims="__obs__")
            psi_data = pm.Data("psi_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mean = pt.exp(predictor)
            mu = pm.Deterministic("mu", mean, dims="__obs__")

            alpha_intercept = pm.Normal("alpha_Intercept", np.float64(0), np.float64(0.5), shape=())
            alpha_slope = pm.Normal("alpha_y3", np.float64(0), np.float64(0.25), shape=())
            alpha_predictor = alpha_intercept + alpha_data * alpha_slope
            alpha_value = pt.exp(alpha_predictor)
            alpha = pm.Deterministic("alpha", alpha_value, dims="__obs__")

            psi_intercept = pm.Normal("psi_Intercept", np.float64(0.25), np.float64(1), shape=())
            psi_slope = pm.Normal("psi_y3", np.float64(0), np.float64(0.75), shape=())
            psi_predictor = psi_intercept + psi_data * psi_slope
            mixture_probability = pt.sigmoid(psi_predictor)
            eps = float_info.epsilon
            mixture_probability = pt.switch(pt.eq(mixture_probability, 0), eps, mixture_probability)
            mixture_probability = pt.switch(
                pt.eq(mixture_probability, 1), 1 - eps, mixture_probability
            )
            psi = pm.Deterministic("psi", mixture_probability, dims="__obs__")

            pm.ZeroInflatedNegativeBinomial(
                "n1", psi=psi, mu=mu, alpha=alpha, observed=observed, dims="__obs__"
            )

        return model


class TestFixedDispersionAndMixtureProbability(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        formula = "n1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "alpha": 2.5,
            "psi": 0.65,
        }
        return bmb.Model(
            formula,
            data,
            family="zero_inflated_negativebinomial",
            priors=priors,
            center_predictors=False,
        )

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
            predictor = intercept + x_data * slope
            mean = pt.exp(predictor)
            mu = pm.Deterministic("mu", mean, dims="__obs__")

            alpha = pm.Data("alpha", 2.5)

            psi = pm.Data("psi", 0.65)

            pm.ZeroInflatedNegativeBinomial(
                "n1", psi=psi, mu=mu, alpha=alpha, observed=observed, dims="__obs__"
            )

        return model
