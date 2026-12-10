import numpy as np
import pymc as pm
import pytensor.tensor as pt
from scipy.stats import norm

import bambi as bmb
from bambi.backend.pymc.links import cloglog, logit, probit

from tests.integration.build.backend.pymc.helpers import ModelComparison


def test_binomial_dose_by_site_prior_is_standard_normal_in_pymc(binomial_dose_by_site):
    """Each site-specific dose slope has a standard normal prior."""
    model = bmb.Model(
        "prop(successes, trials) ~ 0 + dose:site", binomial_dose_by_site, family="binomial"
    )
    model.build()
    coefficient = model.backend.model["dose:site"]
    slopes = np.array([-0.5, 1.0])

    np.testing.assert_allclose(pm.logp(coefficient, slopes).eval(), norm.logpdf(slopes))


class TestVaryingTrials(ModelComparison):
    data_fixture = "binomial_counts"
    link = "logit"
    inverse_link = staticmethod(logit)

    @classmethod
    def make_bambi_model(cls, data):
        model = bmb.Model("prop(successes, trials) ~ y2", data, family="binomial", link=cls.link)
        return model

    @classmethod
    def make_pymc_model(cls, data):
        y = data["successes"].to_numpy()
        x = data["y2"].to_numpy()
        trials = data["trials"].to_numpy()
        slope_scale = 1 / x.std()
        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("successes_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")
            n = pm.Data("trials_data", trials, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1.5), shape=())
            slope = pm.Normal("y2", np.float64(0), slope_scale, shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            probability = cls.inverse_link(predictor)
            p = pm.Deterministic("p", probability, dims="__obs__")

            pm.Binomial("successes", n=n, p=p, observed=observed, dims="__obs__")

        return model


class TestProbitLink(TestVaryingTrials):
    link = "probit"
    inverse_link = staticmethod(probit)


class TestCloglogLink(ModelComparison):
    data_fixture = "binomial_counts"

    @staticmethod
    def make_bambi_model(data):
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "y2": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        model = bmb.Model(
            "prop(successes, 10) ~ y2",
            data,
            family="binomial",
            link="cloglog",
            priors=priors,
        )
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["successes"].to_numpy()
        x = data["y2"].to_numpy()
        trials = 10
        x_mean = np.array([x.mean()])
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("successes_data", y, dims="__obs__")
            x_data = pm.Data("y2_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept_centered", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("y2", np.float64(0), np.float64(0.5), shape=())
            pm.Deterministic("Intercept", intercept - pt.sum(x_mean * slope[None]))
            predictor = intercept + pt.dot(x_data[:, None] - x_mean, slope[None])
            probability = cloglog(predictor)
            p = pm.Deterministic("p", probability, dims="__obs__")

            pm.Binomial("successes", n=trials, p=p, observed=observed, dims="__obs__")

        return model
