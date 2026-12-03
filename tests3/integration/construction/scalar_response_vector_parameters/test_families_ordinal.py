from sys import float_info

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import pytensor.tensor as pt
from pymc.testing import assert_equivalent_model

import bambi as bmb
from bambi.transformations import CRSpline
from tests3.integration.construction.helpers import ModelComparison, canonical_model


@pytest.fixture
def ordinal_data(data_n100):
    y = pd.Categorical(data_n100["cat4"], categories=["P", "M", "O", "N"], ordered=True)
    return pd.DataFrame(
        {
            "y": y,
            "x": data_n100["y2"],
            "z": data_n100["y3"],
            "g": pd.Categorical(np.arange(len(y)) % 4),
            "site": data_n100["cat5"],
        }
    )


def ordinal_coords(data, response, parameter):
    levels = [str(level) for level in data[response].cat.categories]
    cuts = [f"{left}->{right}" for left, right in zip(levels[:-1], levels[1:], strict=True)]
    return {
        "__obs__": range(len(data)),
        f"{response}_dim": levels,
        f"{response}_dim_reduced": levels[1:],
        f"{parameter}_dim": cuts,
        f"{parameter}_dim_reduced": cuts[1:],
    }


def bounded_logistic(value):
    probability = pt.sigmoid(value)
    probability = pt.switch(pt.eq(probability, 0), float_info.epsilon, probability)
    return pt.switch(pt.eq(probability, 1), 1 - float_info.epsilon, probability)


def bounded_probit(value):
    probability = 0.5 + 0.5 * pt.erf(value / pt.sqrt(2))
    probability = pt.switch(pt.eq(probability, 0), float_info.epsilon, probability)
    return pt.switch(pt.eq(probability, 1), 1 - float_info.epsilon, probability)


def bounded_cloglog(value):
    probability = 1 - pt.exp(-pt.exp(value))
    probability = pt.switch(pt.eq(probability, 0), float_info.epsilon, probability)
    return pt.switch(pt.eq(probability, 1), 1 - float_info.epsilon, probability)


def observed_categorical(data, probability):
    p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
    observed = pm.Data("y_data", data["y"].cat.codes.to_numpy(), dims="__obs__")
    pm.Categorical("y", p=p, observed=observed, dims="__obs__")


def modeled_threshold(data, model):
    z = pm.Data("threshold_z_data", data["z"].to_numpy(), dims="__obs__")
    slope = pm.Normal("threshold_z", np.zeros(3), np.ones(3), dims="threshold_dim")
    values = pt.dot(z[:, None], slope[None, :])
    values = pt.broadcast_to(
        values, (model.dim_lengths["__obs__"], model.dim_lengths["threshold_dim"])
    )
    return pm.Deterministic("threshold", values, dims=("__obs__", "threshold_dim"))


def numeric_predictor(data):
    x = data["x"].to_numpy()
    x_data = pm.Data("x_data", x, dims="__obs__")
    slope = pm.Normal("x", np.float64(0), 2.5 * (1 / x.std()), shape=())
    return x_data * slope


def cumulative_probability(threshold, eta):
    cumulative = bounded_logistic(threshold - eta[:, None])
    return pt.concatenate(
        [
            cumulative[:, 0, None],
            cumulative[:, 1:] - cumulative[:, :-1],
            (1 - cumulative[:, -1])[:, None],
        ],
        axis=-1,
    )


def basic_reference(data, family, response="y", predictor="x"):
    y = data[response].cat.codes.to_numpy()
    x = data[predictor].to_numpy()
    parameter = "delta" if family == "osm" else "threshold"
    coords = ordinal_coords(data, response, parameter)
    model = pm.Model(coords=coords)
    with model:
        if family == "osm":
            alpha = pm.Normal(
                "alpha", mu=np.float64(0), sigma=np.float64(1), dims=f"{response}_dim_reduced"
            )
            delta = pm.Dirichlet("delta", a=pt.broadcast_to(np.float64(1), (3,)), dims="delta_dim")
        elif family == "cumulative":
            threshold = pm.Normal(
                "threshold",
                mu=np.array([-2.0, 0.0, 2.0]),
                sigma=np.float64(1),
                transform=pm.distributions.transforms.ordered,
                dims="threshold_dim",
            )
        else:
            threshold = pm.Normal(
                "threshold", mu=np.float64(0), sigma=np.float64(1), dims="threshold_dim"
            )

        x_data = pm.Data(f"{predictor}_data", x, dims="__obs__")
        slope = pm.Normal(predictor, mu=np.float64(0), sigma=2.5 * (1 / x.std()), shape=())
        eta = x_data * slope

        if family == "cumulative":
            probability = cumulative_probability(threshold, eta)
        elif family == "acat":
            log_odds = eta[:, None] - threshold
            weights = pt.concatenate(
                [pt.zeros_like(log_odds[:, :1]), pt.cumsum(log_odds, axis=-1)], axis=-1
            )
            probability = pt.special.softmax(weights, axis=-1)
        elif family == "cratio":
            continuation = bounded_logistic(eta[:, None] - threshold)
            stopping = 1 - continuation
            survival = pt.cumprod(continuation, axis=-1)
            probability = pt.concatenate(
                [stopping[:, :1], stopping[:, 1:] * survival[:, :-1], survival[:, -1:]], axis=-1
            )
        elif family == "sratio":
            stopping = bounded_logistic(threshold - eta[:, None])
            survival = pt.cumprod(1 - stopping, axis=-1)
            probability = pt.concatenate(
                [stopping[:, :1], stopping[:, 1:] * survival[:, :-1], survival[:, -1:]], axis=-1
            )
        else:
            phi = pt.concatenate(
                [pt.zeros_like(delta[:1]), pt.cumsum(delta[:-1]), pt.ones_like(delta[:1])]
            )
            intercept = pt.concatenate([pt.zeros_like(alpha[:1]), alpha])
            probability = pt.special.softmax(intercept + phi * eta[:, None], axis=-1)

        p = pm.Deterministic("p", probability, dims=("__obs__", f"{response}_dim"))
        observed = pm.Data(f"{response}_data", y, dims="__obs__")
        pm.Categorical(response, p=p, observed=observed, dims="__obs__")
    return model


class BasicOrdinalComparison(ModelComparison):
    response = "y"
    predictor = "x"
    data_fixture = "ordinal_data"

    def make_bambi_model(self, data):
        return bmb.Model(f"{self.response} ~ 0 + {self.predictor}", data, family=self.family)

    def make_pymc_model(self, data):
        return basic_reference(data, self.family, self.response, self.predictor)

    def test_intercept_is_omitted(self, request):
        data = request.getfixturevalue(self.data_fixture)
        with pytest.warns(UserWarning, match="The intercept is omitted in ordinal families"):
            model = bmb.Model(f"{self.response} ~ 1 + {self.predictor}", data, family=self.family)
        model.build()
        expected = self.make_pymc_model(data)
        assert "Intercept" not in model.parameters["p"].terms
        assert_equivalent_model(canonical_model(model.backend.model), canonical_model(expected))
        assert model.backend.model.coords == expected.coords

    def test_intercept_omission_preserves_factor_contrasts(self, ordinal_data):
        with pytest.warns(UserWarning, match="The intercept is omitted in ordinal families"):
            with_intercept = bmb.Model("y ~ 1 + g", ordinal_data, family=self.family)
        without_intercept = bmb.Model("y ~ 0 + g", ordinal_data, family=self.family)
        with_intercept.build()
        without_intercept.build()
        actual = with_intercept.backend.model
        expected = without_intercept.backend.model
        assert "Intercept" not in with_intercept.parameters["p"].terms
        assert actual.coords["g_dim_reduced"] == ("1", "2", "3")
        contrasts = (ordinal_data["g"].to_numpy()[:, None] == np.array([1, 2, 3])).astype(float)
        np.testing.assert_array_equal(actual["g_data"].get_value(), contrasts)
        assert_equivalent_model(canonical_model(actual), canonical_model(expected))
        assert actual.coords == expected.coords


class TestCumulativeBasic(BasicOrdinalComparison):
    family = "cumulative"
    response = "rating"
    predictor = "period"
    data_fixture = "data_inhaler"


class TestAdjacentCategoryBasic(BasicOrdinalComparison):
    family = "acat"


class TestContinuationRatioBasic(BasicOrdinalComparison):
    family = "cratio"


class TestStoppingRatioBasic(BasicOrdinalComparison):
    family = "sratio"


class TestOrderedStereotypeBasic(BasicOrdinalComparison):
    family = "osm"


class TestCumulativeBinaryProbit(ModelComparison):
    data_fixture = "binary_ordinal_data"

    @pytest.fixture
    def binary_ordinal_data(self, ordinal_data):
        data = ordinal_data.loc[ordinal_data["y"].isin(["P", "M"])].copy()
        return data.assign(y=data["y"].cat.remove_unused_categories())

    @staticmethod
    def make_bambi_model(data):
        threshold = bmb.Prior("Normal", mu=0, sigma=1, transform="ordered")
        return bmb.Model(
            "y ~ 0", data, family="cumulative", link="probit", priors={"threshold": threshold}
        )

    @staticmethod
    def make_pymc_model(data):
        model = pm.Model(coords=ordinal_coords(data, "y", "threshold"))
        with model:
            threshold = pm.Normal(
                "threshold",
                np.float64(0),
                np.float64(1),
                dims="threshold_dim",
                transform=pm.distributions.transforms.ordered,
            )
            cumulative = bounded_probit(threshold)
            probability = pt.concatenate(
                [
                    cumulative[0][None],
                    cumulative[1:] - cumulative[:-1],
                    (1 - cumulative[-1])[None],
                ]
            )
            probability = pt.broadcast_to(
                probability, (model.dim_lengths["__obs__"], model.dim_lengths["y_dim"])
            )
            observed_categorical(data, probability)
        return model


class TestAdjacentCategoryModeledThresholdProbit(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ 0 + x", "threshold ~ 0 + z")
        return bmb.Model(formula, data, family="acat", link="probit")

    @staticmethod
    def make_pymc_model(data):
        model = pm.Model(coords=ordinal_coords(data, "y", "threshold"))
        with model:
            threshold = modeled_threshold(data, model)
            eta = numeric_predictor(data)
            q = bounded_probit(eta[:, None] - threshold)
            log_odds = pt.log(q) - pt.log1p(-q)
            weights = pt.concatenate(
                [pt.zeros_like(log_odds[:, :1]), pt.cumsum(log_odds, axis=-1)], axis=-1
            )
            observed_categorical(data, pt.special.softmax(weights, axis=-1))
        return model


class TestContinuationRatioModeledThresholdCloglog(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ 0", "threshold ~ 0 + z")
        return bmb.Model(formula, data, family="cratio", link="cloglog")

    @staticmethod
    def make_pymc_model(data):
        model = pm.Model(coords=ordinal_coords(data, "y", "threshold"))
        with model:
            threshold = modeled_threshold(data, model)
            continuation = bounded_cloglog(-threshold)
            stopping = 1 - continuation
            survival = pt.cumprod(continuation, axis=-1)
            probability = pt.concatenate(
                [stopping[:, :1], stopping[:, 1:] * survival[:, :-1], survival[:, -1:]], axis=-1
            )
            observed_categorical(data, probability)
        return model


class TestStoppingRatioProbitWithDistinctCutpointMeans(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        prior = bmb.Prior("Normal", mu=[-1.0, 0.4, 1.3], sigma=1)
        return bmb.Model(
            "y ~ 0 + x", data, family="sratio", link="probit", priors={"threshold": prior}
        )

    @staticmethod
    def make_pymc_model(data):
        model = pm.Model(coords=ordinal_coords(data, "y", "threshold"))
        with model:
            threshold = pm.Normal(
                "threshold", [-1.0, 0.4, 1.3], np.float64(1), dims="threshold_dim"
            )
            eta = numeric_predictor(data)
            stopping = bounded_probit(threshold - eta[:, None])
            survival = pt.cumprod(1 - stopping, axis=-1)
            probability = pt.concatenate(
                [stopping[:, :1], stopping[:, 1:] * survival[:, :-1], survival[:, -1:]], axis=-1
            )
            observed_categorical(data, probability)
        return model


class TestOrderedStereotypeNoPredictor(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        priors = {
            "alpha": bmb.Prior("Normal", mu=[-1.0, 0.4, 1.3], sigma=1),
            "delta": bmb.Prior("Dirichlet", a=[1.0, 2.0, 3.0]),
        }
        return bmb.Model("y ~ 0", data, family="osm", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        model = pm.Model(coords=ordinal_coords(data, "y", "delta"))
        with model:
            alpha = pm.Normal("alpha", [-1.0, 0.4, 1.3], np.float64(1), dims="y_dim_reduced")
            pm.Dirichlet(
                "delta", pt.broadcast_to(np.array([1.0, 2.0, 3.0]), (3,)), dims="delta_dim"
            )
            weights = pt.concatenate([pt.zeros_like(alpha[:1]), alpha])
            probability = pt.special.softmax(weights, axis=-1)
            probability = pt.broadcast_to(
                probability, (model.dim_lengths["__obs__"], model.dim_lengths["y_dim"])
            )
            observed_categorical(data, probability)
        return model


class TestCumulativeGroupedThresholdWithMissingData(ModelComparison):
    data_fixture = "ordinal_data_with_missing_z"

    @pytest.fixture
    def ordinal_data_with_missing_z(self, ordinal_data):
        data = ordinal_data.copy()
        data.loc[data.index[3], "z"] = np.nan
        return data

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ 0 + x", "threshold ~ 0 + z + (1 | site)")
        return bmb.Model(formula, data, family="cumulative", dropna=True)

    @staticmethod
    def make_pymc_model(data):
        data = data.dropna(subset=["y", "x", "z", "site"])
        levels, codes = np.unique(data["site"], return_inverse=True)
        coords = ordinal_coords(data, "y", "threshold") | {"site_dim": levels.astype(str)}
        model = pm.Model(coords=coords)
        with model:
            z = pm.Data("threshold_z_data", data["z"].to_numpy(), dims="__obs__")
            slope = pm.Normal("threshold_z", np.zeros(3), np.ones(3), dims="threshold_dim")
            indices = pm.Data("site__idx", codes.astype("int32"), dims="__obs__")
            sigma = pm.HalfNormal("threshold_1|site_sigma", np.ones(3), dims="threshold_dim")
            offset = pm.Normal("threshold_1|site_offset", 0, 1, dims=("site_dim", "threshold_dim"))
            effects = pm.Deterministic(
                "threshold_1|site", offset * sigma, dims=("site_dim", "threshold_dim")
            )
            values = pt.dot(z[:, None], slope[None, :]) + effects[indices]
            values = pt.broadcast_to(
                values, (model.dim_lengths["__obs__"], model.dim_lengths["threshold_dim"])
            )
            increments = pt.concatenate([values[:, :1], pt.softplus(values[:, 1:])], axis=-1)
            threshold = pm.Deterministic(
                "threshold", pt.cumsum(increments, axis=-1), dims=("__obs__", "threshold_dim")
            )
            eta = numeric_predictor(data)
            observed_categorical(data, cumulative_probability(threshold, eta))
        return model


class TestOrderedStereotypeModeledAlphaAndDelta(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ 0 + x", "alpha ~ 1 + z", "delta ~ 0 + z")
        return bmb.Model(formula, data, family="osm")

    @staticmethod
    def make_pymc_model(data):
        model = pm.Model(coords=ordinal_coords(data, "y", "delta"))
        with model:
            z = data["z"].to_numpy()
            alpha_z_data = pm.Data("alpha_z_data", z, dims="__obs__")
            alpha_slope = pm.Normal("alpha_z", np.zeros(3), np.ones(3), dims="y_dim_reduced")
            alpha_intercept = pm.Normal(
                "alpha_Intercept_centered", np.zeros(3), np.ones(3), dims="y_dim_reduced"
            )
            adjustment = pt.dot(np.array([z.mean()]), alpha_slope[None, :])
            pm.Deterministic("alpha_Intercept", alpha_intercept - adjustment, dims="y_dim_reduced")
            centered = alpha_z_data[:, None] - np.array([z.mean()])
            alpha_values = alpha_intercept[None, :] + pt.dot(centered, alpha_slope[None, :])
            alpha_values = pt.broadcast_to(
                alpha_values, (model.dim_lengths["__obs__"], model.dim_lengths["y_dim_reduced"])
            )
            alpha = pm.Deterministic("alpha", alpha_values, dims=("__obs__", "y_dim_reduced"))

            delta_z_data = pm.Data("delta_z_data", z, dims="__obs__")
            delta_slope = pm.Normal("delta_z", np.zeros(2), np.ones(2), dims="delta_dim_reduced")
            delta_logits = pt.dot(delta_z_data[:, None], delta_slope[None, :])
            delta_logits = pt.broadcast_to(
                delta_logits, (model.dim_lengths["__obs__"], model.dim_lengths["delta_dim_reduced"])
            )
            weights = pt.concatenate([pt.zeros((delta_logits.shape[0], 1)), delta_logits], axis=-1)
            delta = pm.Deterministic(
                "delta", pt.special.softmax(weights, axis=-1), dims=("__obs__", "delta_dim")
            )

            eta = numeric_predictor(data)
            phi = pt.concatenate(
                [
                    pt.zeros_like(delta[:, :1]),
                    pt.cumsum(delta[:, :-1], axis=-1),
                    pt.ones_like(delta[:, :1]),
                ],
                axis=-1,
            )
            intercept = pt.concatenate([pt.zeros_like(alpha[:, :1]), alpha], axis=-1)
            probability = pt.special.softmax(intercept + phi * eta[:, None], axis=-1)
            observed_categorical(data, probability)
        return model


class TestCumulativeGroupedCubicSmooth(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y ~ 0 + g + cr(x, df=5, by=g)", data, family="cumulative")

    @staticmethod
    def make_pymc_model(data):
        groups = data["g"].cat.categories
        contrasts = (data["g"].to_numpy()[:, None] == groups[1:].to_numpy()).astype(float)
        scales = np.array([2.5 * (1 / column.std()) for column in contrasts.T])
        basis = CRSpline()(data["x"].to_numpy(), df=5, by=data["g"])
        basis = basis.reshape((len(data), len(groups), 5))
        linear_scales = np.empty(len(groups))
        for i, group in enumerate(groups):
            rows = (data["g"] == group).to_numpy()
            linear_scales[i] = 2.5 * (1 / basis[rows, i, 0].std())
        term = "cr(x, df=5, by=g)"
        dim = f"{term}_dim"
        coords = ordinal_coords(data, "y", "threshold") | {
            "g_dim_reduced": [str(group) for group in groups[1:]],
            "g_dim": groups,
            dim: range(5),
        }
        model = pm.Model(coords=coords)
        with model:
            threshold = pm.Normal(
                "threshold",
                np.array([-2.0, 0.0, 2.0]),
                np.float64(1),
                dims="threshold_dim",
                transform=pm.distributions.transforms.ordered,
            )
            factor_data = pm.Data("g_data", contrasts, dims=("__obs__", "g_dim_reduced"))
            factor = pm.Normal("g", np.zeros(3), scales, dims="g_dim_reduced")
            design = pm.Data(f"{term}_data", basis, dims=("__obs__", "g_dim", dim))
            sigma = pm.HalfNormal(f"{term}_sigma", pt.broadcast_to(np.float64(1), (4,)), shape=4)
            means = pt.concatenate(
                [
                    pt.broadcast_to(np.float64(0), (4,))[:, None],
                    pt.broadcast_to(np.float64(0), (4, 4)),
                ],
                axis=1,
            )
            deviations = pt.concatenate(
                [
                    pt.broadcast_to(linear_scales, (4,))[:, None],
                    pt.broadcast_to(sigma[:, None], (4, 4)),
                ],
                axis=1,
            )
            coefficients = pm.Normal(term, means, deviations, dims=("g_dim", dim))
            eta = pt.dot(factor_data, factor) + pt.dot(
                design.reshape((design.shape[0], -1)), coefficients.flatten()
            )
            observed_categorical(data, cumulative_probability(threshold, eta))
        return model
