from sys import float_info

import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison


class TestDefaultLogScaleAndHurdlePriors(ModelComparison):
    data_fixture = "nonnegative_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            formula, data, family="hurdle_lognormal", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            sigma = pm.HalfNormal("sigma", sigma=np.float64(1), shape=())

            psi = pm.Beta("psi", alpha=np.float64(2), beta=np.float64(2), shape=())

            pm.HurdleLogNormal("y1", psi=psi, mu=mu, sigma=sigma, observed=observed, dims="__obs__")

        return model


class TestModeledLogScaleAndHurdleProbability(ModelComparison):
    data_fixture = "nonnegative_response"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y1 ~ y2", "sigma ~ y3", "psi ~ y3")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "sigma": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=0.5),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
            "psi": {
                "Intercept": bmb.Prior("Normal", mu=0.25, sigma=1),
                "y3": bmb.Prior("Normal", mu=0, sigma=0.75),
            },
        }
        return bmb.Model(
            formula, data, family="hurdle_lognormal", priors=priors, center_predictors=False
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
            sigma_data = pm.Data("sigma_y3_data", z, dims="__obs__")
            psi_data = pm.Data("psi_y3_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            sigma_intercept = pm.Normal("sigma_Intercept", np.float64(0), np.float64(0.5), shape=())
            sigma_slope = pm.Normal("sigma_y3", np.float64(0), np.float64(0.25), shape=())
            sigma_predictor = sigma_intercept + sigma_data * sigma_slope
            sigma_value = pt.exp(sigma_predictor)
            sigma = pm.Deterministic("sigma", sigma_value, dims="__obs__")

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

            pm.HurdleLogNormal("y1", psi=psi, mu=mu, sigma=sigma, observed=observed, dims="__obs__")

        return model


class TestFixedLogScaleAndHurdleProbability(ModelComparison):
    data_fixture = "nonnegative_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "sigma": 0.7,
            "psi": 0.65,
        }
        return bmb.Model(
            formula, data, family="hurdle_lognormal", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y1"].to_numpy()
        x = data["y2"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            mu = pm.Deterministic("mu", predictor, dims="__obs__")

            sigma = pm.Data("sigma", 0.7)

            psi = pm.Data("psi", 0.65)

            pm.HurdleLogNormal("y1", psi=psi, mu=mu, sigma=sigma, observed=observed, dims="__obs__")

        return model
