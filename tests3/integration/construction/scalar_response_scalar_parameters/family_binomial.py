from sys import float_info

import numpy as np
import pymc as pm
import pytensor.tensor as pt

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison


class TestTrialsVaryByObservation(ModelComparison):
    data_fixture = "binomial_counts"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model(
            "prop(successes, trials) ~ y2", data, family="binomial", center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["successes"].to_numpy()
        x = data["y2"].to_numpy()
        trials = data["trials"].to_numpy()
        slope_scale = 1 / x.std()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("successes_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            n = pm.Data("trials_data", trials, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1.5), shape=())
            slope = pm.Normal("y2", np.float64(0), slope_scale, shape=())
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)

            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            p = pm.Deterministic("p", probability, dims="__obs__")

            pm.Binomial("successes", n=n, p=p, observed=observed, dims="__obs__")

        return model


class TestLiteralTrialTotalWithCloglog(ModelComparison):
    data_fixture = "binomial_counts"

    @staticmethod
    def make_bambi_model(data):
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            "prop(successes, 10) ~ y2",
            data,
            family="binomial",
            link="cloglog",
            priors=priors,
            center_predictors=False,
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
            probability = 1 - pt.exp(-pt.exp(predictor))

            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            p = pm.Deterministic("p", probability, dims="__obs__")

            pm.Binomial("successes", n=trials, p=p, observed=observed, dims="__obs__")

        return model
