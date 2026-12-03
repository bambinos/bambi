from sys import float_info

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import pytensor.tensor as pt

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison


class TestNumericResponseWithAutomaticPriors(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("b1 ~ y2", data, family="bernoulli", center_predictors=False)

    @staticmethod
    def make_pymc_model(data):
        y = data["b1"].to_numpy()
        x = data["y2"].to_numpy()
        slope_scale = 1 / x.std()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("b1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1.5), shape=())
            slope = pm.Normal("y2", np.float64(0), slope_scale, shape=())
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)

            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            p = pm.Deterministic("p", probability, dims="__obs__")

            pm.Bernoulli("b1", p=p, observed=observed, dims="__obs__")

        return model


class TestExplicitCategoricalSuccess(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("cat2[b] ~ y2", data, family="bernoulli", center_predictors=False)

    @staticmethod
    def make_pymc_model(data):
        y = data["cat2"].eq("b").to_numpy(dtype=int)
        x = data["y2"].to_numpy()
        slope_scale = 1 / x.std()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("cat2_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1.5), shape=())
            slope = pm.Normal("y2", np.float64(0), slope_scale, shape=())
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)

            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            p = pm.Deterministic("p", probability, dims="__obs__")

            pm.Bernoulli("cat2", p=p, observed=observed, dims="__obs__")

        return model


class TestDefaultCategoricalSuccessRespectsLevelOrder(ModelComparison):
    data_fixture = "ordered_binary_response"

    @pytest.fixture
    def ordered_binary_response(self, data_n100):
        levels = ["b", "a"]
        response = pd.Categorical(data_n100["cat2"], categories=levels, ordered=True)
        return data_n100.assign(cat2=response)

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("cat2 ~ y2", data, family="bernoulli", center_predictors=False)

    @staticmethod
    def make_pymc_model(data):
        y = data["cat2"].eq("b").to_numpy(dtype=int)
        x = data["y2"].to_numpy()
        slope_scale = 1 / x.std()
        coords = {
            "__obs__": range(len(y)),
            "cat2_dim": ["b", "a"],
            "cat2_dim_reduced": ["a"],
        }
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("cat2_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1.5), shape=())
            slope = pm.Normal("y2", np.float64(0), slope_scale, shape=())
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)

            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            p = pm.Deterministic("p", probability, dims="__obs__")

            pm.Bernoulli("cat2", p=p, observed=observed, dims="__obs__")

        return model


class TestProbitWithoutIntercept(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("b1 ~ 0 + y2", data, family="bernoulli", link="probit")

    @staticmethod
    def make_pymc_model(data):
        y = data["b1"].to_numpy()
        x = data["y2"].to_numpy()
        slope_scale = 1 / x.std()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("b1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            slope = pm.Normal("y2", np.float64(0), slope_scale, shape=())
            predictor = x_data * slope
            probability = 0.5 + 0.5 * pt.erf(predictor / pt.sqrt(2))

            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            p = pm.Deterministic("p", probability, dims="__obs__")

            pm.Bernoulli("b1", p=p, observed=observed, dims="__obs__")

        return model
