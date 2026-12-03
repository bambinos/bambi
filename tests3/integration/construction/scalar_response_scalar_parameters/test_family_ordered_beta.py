from sys import float_info

import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pymc.distributions.dist_math import check_parameters
from pymc.model.fgraph import fgraph_from_model, model_from_fgraph
from pymc.testing import assert_equivalent_model
from pytensor.graph.rewriting.utils import rewrite_graph

import bambi as bmb

from tests3.integration.construction.helpers import ModelComparison, canonical_model


def ordered_beta_reference_logp(y, mu, kappa, lower_cut, upper_cut):
    eta = pt.log(mu) - pt.log1p(-mu)
    lower_mass = pt.sigmoid(lower_cut - eta)
    upper_mass = pt.sigmoid(eta - upper_cut)
    interior_mass = pt.sigmoid(eta - lower_cut) - upper_mass

    beta_value = pt.where((y > 0) & (y < 1), y, 0.5)
    alpha = mu * kappa
    beta = (1 - mu) * kappa
    interior_logp = pt.log(interior_mass) + pm.logp(
        pm.Beta.dist(alpha=alpha, beta=beta), beta_value
    )
    logp = pt.switch(
        pt.eq(y, 0), pt.log(lower_mass), pt.switch(pt.eq(y, 1), pt.log(upper_mass), interior_logp)
    )
    logp = pt.switch((y >= 0) & (y <= 1), logp, -np.inf)
    return check_parameters(logp, kappa > 0, lower_cut < upper_cut, msg="kappa > 0, c0 < c1")


class TestDefaultPrecisionAndCutpointPriors(ModelComparison):
    data_fixture = "zero_one_data"

    @staticmethod
    def make_bambi_model(data):
        formula = "y ~ x"
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=0.5),
        }
        return bmb.Model(
            formula, data, family="ordered_beta", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        x = data["x"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)
            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            kappa = pm.HalfCauchy("kappa", beta=np.float64(1), shape=())
            cut0 = pm.Normal("cut0", np.float64(-1), np.float64(1.5), shape=())
            logdelta = pm.Normal("logdelta", np.float64(0.3), np.float64(1.1), shape=())

            lower_cut = cut0
            upper_cut = lower_cut + pt.exp(logdelta)

            logp = ordered_beta_reference_logp(observed, mu, kappa, lower_cut, upper_cut)
            pm.Potential("y", logp, dims="__obs__")

        return model


class TestWeightedLikelihoodWithFixedCutpoints(ModelComparison):
    data_fixture = "bounded_beta_data"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("weighted(y, w) ~ x", "kappa ~ z")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=0.5),
            "cut0": -0.7,
            "logdelta": 0.3,
            "kappa": {
                "Intercept": bmb.Prior("Normal", mu=0.25, sigma=0.5),
                "z": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        return bmb.Model(
            formula, data, family="ordered_beta", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        x = data["x"].to_numpy()
        w = data["w"].to_numpy()
        z = data["z"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")
            weights = pm.Data("w_data", w, dims="__obs__")
            kappa_data = pm.Data("kappa_z_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)
            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            cut0 = pm.Data("cut0", -0.7)
            logdelta = pm.Data("logdelta", 0.3)

            kappa_intercept = pm.Normal(
                "kappa_Intercept", np.float64(0.25), np.float64(0.5), shape=()
            )
            kappa_slope = pm.Normal("kappa_z", np.float64(0), np.float64(0.25), shape=())
            kappa_predictor = kappa_intercept + kappa_data * kappa_slope
            kappa_value = pt.exp(kappa_predictor)
            kappa = pm.Deterministic("kappa", kappa_value, dims="__obs__")

            lower_cut = cut0
            upper_cut = lower_cut + pt.exp(logdelta)

            logp = ordered_beta_reference_logp(observed, mu, kappa, lower_cut, upper_cut)
            logp = weights * logp
            pm.Potential("y", logp, dims="__obs__")

        return model


class TestModeledCutpointsWithFixedPrecision(ModelComparison):
    data_fixture = "bounded_beta_data"

    def test_bambi_matches_pymc(self, request):
        data = request.getfixturevalue(self.data_fixture)
        model = self.make_bambi_model(data)
        expected = self.make_pymc_model(data)
        model.build()
        actual = model.backend.model

        # Normalize the cutpoint predictors before they enter the symbolic logp.
        models = []
        for pymc_model in (actual, expected):
            graph, _ = fgraph_from_model(pymc_model)
            rewrite_graph(graph, include=("canonicalize",))
            models.append(canonical_model(model_from_fgraph(graph)))

        assert_equivalent_model(*models)
        assert actual.coords == expected.coords

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ x", "cut0 ~ z", "logdelta ~ z")
        priors = {
            "Intercept": bmb.Prior("Normal", mu=0, sigma=1),
            "x": bmb.Prior("Normal", mu=0, sigma=0.5),
            "kappa": 4.0,
            "cut0": {
                "Intercept": bmb.Prior("Normal", mu=-1, sigma=0.75),
                "z": bmb.Prior("Normal", mu=0, sigma=0.5),
            },
            "logdelta": {
                "Intercept": bmb.Prior("Normal", mu=0.3, sigma=0.5),
                "z": bmb.Prior("Normal", mu=0, sigma=0.25),
            },
        }
        return bmb.Model(
            formula, data, family="ordered_beta", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].to_numpy()
        x = data["x"].to_numpy()
        z = data["z"].to_numpy()
        coords = {"__obs__": range(len(y))}
        model = pm.Model(coords=coords)

        def ordered_draw(mu, kappa, lower_cut, upper_cut, size):
            eta = pt.log(mu) - pt.log1p(-mu)
            zero_mass = pt.sigmoid(lower_cut - eta)
            one_mass = pt.sigmoid(eta - upper_cut)
            gate = pm.Uniform.dist(size=size)
            interior = pm.Beta.dist(alpha=mu * kappa, beta=(1 - mu) * kappa, size=size)
            return pt.switch(gate < zero_mass, 0.0, pt.switch(gate > 1 - one_mass, 1.0, interior))

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")
            cut0_data = pm.Data("cut0_z_data", z, dims="__obs__")
            logdelta_data = pm.Data("logdelta_z_data", z, dims="__obs__")

            intercept = pm.Normal("Intercept", np.float64(0), np.float64(1), shape=())
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            predictor = intercept + x_data * slope
            probability = pt.sigmoid(predictor)
            eps = float_info.epsilon
            probability = pt.switch(pt.eq(probability, 0), eps, probability)
            probability = pt.switch(pt.eq(probability, 1), 1 - eps, probability)
            mu = pm.Deterministic("mu", probability, dims="__obs__")

            kappa = pm.Data("kappa", 4.0)

            cut0_intercept = pm.Normal("cut0_Intercept", np.float64(-1), np.float64(0.75), shape=())
            cut0_slope = pm.Normal("cut0_z", np.float64(0), np.float64(0.5), shape=())
            cut0_predictor = cut0_intercept + cut0_data * cut0_slope
            cut0 = pm.Deterministic("cut0", cut0_predictor, dims="__obs__")

            logdelta_intercept = pm.Normal(
                "logdelta_Intercept", np.float64(0.3), np.float64(0.5), shape=()
            )
            logdelta_slope = pm.Normal("logdelta_z", np.float64(0), np.float64(0.25), shape=())
            logdelta_predictor = logdelta_intercept + logdelta_data * logdelta_slope
            logdelta = pm.Deterministic("logdelta", logdelta_predictor, dims="__obs__")

            lower_cut = cut0
            upper_cut = lower_cut + pt.exp(logdelta)

            pm.CustomDist(
                "y",
                mu,
                kappa,
                lower_cut,
                upper_cut,
                dist=ordered_draw,
                logp=ordered_beta_reference_logp,
                signature="(),(),(),()->()",
                observed=observed,
                dims="__obs__",
            )

        return model
