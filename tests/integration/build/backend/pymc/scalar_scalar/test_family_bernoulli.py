import numpy as np
import pandas as pd
import pymc as pm
import pytest
import pytensor.tensor as pt

import bambi as bmb
from bambi.backend.pymc.links import cloglog, logit, probit

from tests.integration.build.backend.pymc.helpers import ModelComparison, centered_linear_predictor


class TestNumericResponse(ModelComparison):
    data_fixture = "data_n100"
    link = "logit"
    inverse_link = staticmethod(logit)

    @classmethod
    def make_bambi_model(cls, data):
        model = bmb.Model("b1 ~ y2", data, family="bernoulli", link=cls.link)
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["b1"].to_numpy()
        x = data["y2"].to_numpy()
        slope_scale = 1 / x.std()
        x_mean = np.array([x.mean()])
        intercept_scale = np.float64(1.5)
        if cls.link == "cloglog":
            slope_scale *= 2.5
            intercept_scale = (2.5**2 + np.dot(np.array([slope_scale]) ** 2, x_mean**2)) ** 0.5
        else:
            slope_scale = 1 / np.hypot(x.std(), x.mean())
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("b1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), intercept_scale, shape=())
            slope = pm.Normal("y2", np.float64(0), slope_scale, shape=())
            intercept = intercept + pt.sum(x_mean * slope[None])
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            probability = cls.inverse_link(predictor)
            p = pm.Deterministic("p", probability, dims="__obs__")

            pm.Bernoulli("b1", p=p, observed=observed, dims="__obs__")

        return model


class TestCloglogLink(TestNumericResponse):
    link = "cloglog"
    inverse_link = staticmethod(cloglog)


class TestCategoricalSuccess(ModelComparison):
    data_fixture = "data_n100"

    @staticmethod
    def make_bambi_model(data):
        model = bmb.Model("cat2[b] ~ y2", data, family="bernoulli")
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["cat2"].eq("b").to_numpy(dtype=int)
        x = data["y2"].to_numpy()
        slope_scale = 1 / np.hypot(x.std(), x.mean())
        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("cat2_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1.5), shape=())
            slope = pm.Normal("y2", np.float64(0), slope_scale, shape=())
            intercept = intercept + pt.sum(x_mean * slope[None])
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            probability = logit(predictor)
            p = pm.Deterministic("p", probability, dims="__obs__")

            pm.Bernoulli("cat2", p=p, observed=observed, dims="__obs__")

        return model


class TestSuccessLevelOrder(ModelComparison):
    data_fixture = "ordered_binary_response"

    @pytest.fixture
    def ordered_binary_response(self, data_n100):
        levels = ["b", "a"]
        response = pd.Categorical(data_n100["cat2"], categories=levels, ordered=True)
        return data_n100.assign(cat2=response)

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("cat2 ~ y2", data, family="bernoulli")

    @staticmethod
    def make_pymc_model(data):
        y = data["cat2"].eq("b").to_numpy(dtype=int)
        x = data["y2"].to_numpy()
        slope_scale = 1 / np.hypot(x.std(), x.mean())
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
            predictor = centered_linear_predictor(intercept, x_data, slope, x.mean())
            probability = logit(predictor)
            p = pm.Deterministic("p", probability, dims="__obs__")

            pm.Bernoulli("cat2", p=p, observed=observed, dims="__obs__")

        return model


class TestProbitNoIntercept(ModelComparison):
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
            probability = probit(predictor)
            p = pm.Deterministic("p", probability, dims="__obs__")

            pm.Bernoulli("b1", p=p, observed=observed, dims="__obs__")

        return model
