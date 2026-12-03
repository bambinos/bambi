from sys import float_info

import numpy as np
import pymc as pm
import pytest
import pytensor.tensor as pt

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison


@pytest.fixture
def proportion_response(data_n100):
    y = 1 / (1 + np.exp(-data_n100["y1"]))
    return data_n100.assign(y1=y)


class TestDefaultPrecisionPrior(ModelComparison):
    data_fixture = "proportion_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(formula, data, family="beta", priors=priors, center_predictors=False)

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
            probability = pt.sigmoid(predictor)

            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            kappa = pm.HalfCauchy("kappa", beta=np.float64(1), shape=())

            alpha = mu * kappa
            beta = (1 - mu) * kappa

            pm.Beta("y1", alpha=alpha, beta=beta, observed=observed, dims="__obs__")

        return model


class TestProbitWithFixedPrecision(ModelComparison):
    data_fixture = "proportion_response"

    @staticmethod
    def make_bambi_model(data):
        formula = "y1 ~ y2"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
            "kappa": 5,
        }
        return bmb.Model(
            formula, data, family="beta", link="probit", priors=priors, center_predictors=False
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
            probability = 0.5 + 0.5 * pt.erf(predictor / pt.sqrt(2))

            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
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
            center_predictors=False,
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
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)

            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            kappa_intercept = pm.Normal("kappa_Intercept", np.float64(0), np.float64(0.5), shape=())
            kappa_slope = pm.Normal("kappa_y3", np.float64(0), np.float64(0.25), shape=())
            kappa_predictor = kappa_intercept + z_data * kappa_slope
            kappa_value = pt.softplus(kappa_predictor)
            kappa = pm.Deterministic("kappa", kappa_value, dims="__obs__")

            alpha = mu * kappa
            beta = (1 - mu) * kappa

            pm.Beta("y1", alpha=alpha, beta=beta, observed=observed, dims="__obs__")

        return model
