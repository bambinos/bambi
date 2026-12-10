import numpy as np
import pymc as pm
import pytest
import pytensor.tensor as pt

import bambi as bmb

from tests.integration.build.backend.pymc.helpers import ModelComparison


class TestLogLink(ModelComparison):
    data_fixture = "data_n100"
    link = "log"
    inverse_link = staticmethod(pt.exp)

    @classmethod
    def make_bambi_model(cls, data):
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model("n1 ~ y2", data, family="poisson", link=cls.link, priors=priors)
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["n1"].to_numpy()
        x = data["y2"].to_numpy()

        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("n1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            mean = cls.inverse_link(predictor)
            mu = pm.Deterministic("mu", mean, dims="__obs__")

            pm.Poisson("n1", mu=mu, observed=observed, dims="__obs__")

        return model


class TestSoftplusLink(TestLogLink):
    link = "logexpm1"
    inverse_link = staticmethod(pt.softplus)


class TestExposureOffset(ModelComparison):
    data_fixture = "counts_with_exposure"

    @pytest.fixture
    def counts_with_exposure(self, data_n100):
        return data_n100.assign(exposure=data_n100["n2"] + 1)

    @staticmethod
    def make_bambi_model(data):
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(
            "n1 ~ y2 + offset(log(exposure))",
            data,
            family="poisson",
            priors=priors,
        )
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["n1"].to_numpy()
        x = data["y2"].to_numpy()
        log_exposure = np.log(data["exposure"].to_numpy())
        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("n1_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            offset_data = pm.Data("offset(log(exposure))_data", log_exposure, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            log_mean = predictor + offset_data
            mean = pt.exp(log_mean)
            mu = pm.Deterministic("mu", mean, dims="__obs__")

            pm.Poisson("n1", mu=mu, observed=observed, dims="__obs__")

        return model


class TestIdentityLink(ModelComparison):
    data_fixture = "counts_with_positive_predictor"

    @pytest.fixture
    def counts_with_positive_predictor(self, data_n100):
        return data_n100.assign(y2=np.exp(data_n100["y2"]))

    @staticmethod
    def make_bambi_model(data):
        priors = {
            "Intercept": bmb.Prior("HalfNormal", sigma=2),
            "y2": bmb.Prior("HalfNormal", sigma=0.5),
        }
        return bmb.Model(
            "n1 ~ y2",
            data,
            family="poisson",
            link="identity",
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

            intercept = pm.HalfNormal("Intercept", sigma=np.float64(2), shape=())
            slope = pm.HalfNormal("y2", sigma=np.float64(0.5), shape=())
            mean = intercept + x_data * slope
            mu = pm.Deterministic("mu", mean, dims="__obs__")

            pm.Poisson("n1", mu=mu, observed=observed, dims="__obs__")

        return model
