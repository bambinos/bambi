import numpy as np
import pymc as pm
import pytest
import pytensor.tensor as pt

import bambi as bmb
from bambi.backend.pymc.links import cloglog, logit, probit
from bambi.transformations import CRSpline
from tests.integration.build.backend.pymc.helpers import ModelComparison, assert_models_equivalent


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


def cumulative_probability(threshold, eta):
    cumulative = logit(threshold - eta[:, None])
    return pt.concatenate(
        [
            cumulative[:, 0, None],
            cumulative[:, 1:] - cumulative[:, :-1],
            (1 - cumulative[:, -1])[:, None],
        ],
        axis=-1,
    )


def stereotype_probability(alpha, delta, eta):
    scores = pt.concatenate(
        [pt.zeros_like(delta[:1]), pt.cumsum(delta[:-1]), pt.ones_like(delta[:1])]
    )
    intercept = pt.concatenate([pt.zeros_like(alpha[:1]), alpha])
    return pt.special.softmax(intercept + scores * eta[:, None], axis=-1)


class TestCumulative(ModelComparison):
    data_fixture = "data_inhaler"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("rating ~ 0 + period", data, family="cumulative", link="logit")

    @staticmethod
    def make_pymc_model(data):
        period = data["period"].to_numpy()
        model = pm.Model(coords=ordinal_coords(data, "rating", "threshold"))

        with model:
            threshold = pm.Normal(
                "threshold",
                np.array([-2.0, 0.0, 2.0]),
                np.float64(1),
                dims="threshold_dim",
                transform=pm.distributions.transforms.ordered,
            )
            period_data = pm.Data("period_data", period, dims="__obs__")
            slope = pm.Normal("period", np.float64(0), 2.5 * (1 / period.std()), shape=())
            eta = period_data * slope
            probability = cumulative_probability(threshold, eta)
            p = pm.Deterministic("p", probability, dims=("__obs__", "rating_dim"))
            observed = pm.Data("rating_data", data["rating"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("rating", p=p, observed=observed, dims="__obs__")

        return model


class TestCumulativeSubjectIntercepts(ModelComparison):
    data_fixture = "data_inhaler"

    @staticmethod
    def make_bambi_model(data):
        priors = {
            "threshold": bmb.Prior("Normal", mu=[-0.5, 0, 0.5], sigma=1.5, transform="ordered"),
            "1|subject": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1)),
        }
        return bmb.Model(
            "rating ~ 0 + period + C(treat) + (1 | subject)",
            data,
            family="cumulative",
            link="logit",
            priors=priors,
        )

    @staticmethod
    def make_pymc_model(data):
        period = data["period"].to_numpy()
        treatment = data["treat"].eq(0.5).to_numpy(dtype=float)
        scales = 2.5 * (1 / np.column_stack([period, treatment]).std(axis=0))
        subjects, codes = np.unique(data["subject"], return_inverse=True)
        term = "C(treat)"
        factor_dim = f"{term}_dim_reduced"
        coords = ordinal_coords(data, "rating", "threshold") | {
            factor_dim: ["0.5"],
            "subject_dim": subjects.astype(str),
        }
        model = pm.Model(coords=coords)

        with model:
            threshold = pm.Normal(
                "threshold",
                np.array([-0.5, 0.0, 0.5]),
                np.float64(1.5),
                dims="threshold_dim",
                transform=pm.distributions.transforms.ordered,
            )
            period_data = pm.Data("period_data", period, dims="__obs__")
            treatment_data = pm.Data(
                f"{term}_data", treatment[:, None], dims=("__obs__", factor_dim)
            )
            period_effect = pm.Normal("period", np.float64(0), scales[0], shape=())
            treatment_effect = pm.Normal(term, np.zeros(1), scales[1:2], dims=factor_dim)
            subject = pm.Data("subject__idx", codes.astype("int32"), dims="__obs__")
            sigma = pm.HalfNormal("1|subject_sigma", np.float64(1), shape=())
            offsets = pm.Normal("1|subject_offset", 0, 1, dims="subject_dim")
            intercepts = pm.Deterministic("1|subject", offsets * sigma, dims="subject_dim")

            design = pt.concatenate([period_data[:, None], treatment_data], axis=1)
            coefficients = pt.concatenate([period_effect[None], treatment_effect])
            eta = pt.dot(design, coefficients) + intercepts[subject]
            probability = cumulative_probability(threshold, eta)
            p = pm.Deterministic("p", probability, dims=("__obs__", "rating_dim"))
            observed = pm.Data("rating_data", data["rating"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("rating", p=p, observed=observed, dims="__obs__")
        return model


class TestAdjacentCategory(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y ~ 0 + x", data, family="acat", link="logit")

    @staticmethod
    def make_pymc_model(data):
        x = data["x"].to_numpy()
        model = pm.Model(coords=ordinal_coords(data, "y", "threshold"))

        with model:
            threshold = pm.Normal("threshold", np.float64(0), np.float64(1), dims="threshold_dim")
            x_data = pm.Data("x_data", x, dims="__obs__")
            slope = pm.Normal("x", np.float64(0), 2.5 * (1 / x.std()), shape=())
            eta = x_data * slope
            log_odds = eta[:, None] - threshold
            weights = pt.concatenate(
                [pt.zeros_like(log_odds[:, :1]), pt.cumsum(log_odds, axis=-1)], axis=-1
            )
            probability = pt.special.softmax(weights, axis=-1)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            observed = pm.Data("y_data", data["y"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")

        return model


class TestContinuationRatio(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y ~ 0 + x", data, family="cratio", link="logit")

    @staticmethod
    def make_pymc_model(data):
        x = data["x"].to_numpy()
        model = pm.Model(coords=ordinal_coords(data, "y", "threshold"))

        with model:
            threshold = pm.Normal("threshold", np.float64(0), np.float64(1), dims="threshold_dim")
            x_data = pm.Data("x_data", x, dims="__obs__")
            slope = pm.Normal("x", np.float64(0), 2.5 * (1 / x.std()), shape=())
            eta = x_data * slope
            continuation = logit(eta[:, None] - threshold)
            stopping = 1 - continuation
            survival = pt.cumprod(continuation, axis=-1)
            probability = pt.concatenate(
                [stopping[:, :1], stopping[:, 1:] * survival[:, :-1], survival[:, -1:]], axis=-1
            )
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            observed = pm.Data("y_data", data["y"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")

        return model


class TestStoppingRatio(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y ~ 0 + x", data, family="sratio", link="logit")

    @staticmethod
    def make_pymc_model(data):
        x = data["x"].to_numpy()
        model = pm.Model(coords=ordinal_coords(data, "y", "threshold"))

        with model:
            threshold = pm.Normal("threshold", np.float64(0), np.float64(1), dims="threshold_dim")
            x_data = pm.Data("x_data", x, dims="__obs__")
            slope = pm.Normal("x", np.float64(0), 2.5 * (1 / x.std()), shape=())
            eta = x_data * slope
            stopping = logit(threshold - eta[:, None])
            survival = pt.cumprod(1 - stopping, axis=-1)
            probability = pt.concatenate(
                [stopping[:, :1], stopping[:, 1:] * survival[:, :-1], survival[:, -1:]], axis=-1
            )
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            observed = pm.Data("y_data", data["y"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")

        return model


class TestOrderedStereotype(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y ~ 0 + x", data, family="osm", link="logit")

    @staticmethod
    def make_pymc_model(data):
        x = data["x"].to_numpy()
        model = pm.Model(coords=ordinal_coords(data, "y", "delta"))

        with model:
            alpha = pm.Normal("alpha", np.float64(0), np.float64(1), dims="y_dim_reduced")
            delta = pm.Dirichlet("delta", a=pt.broadcast_to(np.float64(1), (3,)), dims="delta_dim")
            x_data = pm.Data("x_data", x, dims="__obs__")
            slope = pm.Normal("x", np.float64(0), 2.5 * (1 / x.std()), shape=())
            eta = x_data * slope
            probability = stereotype_probability(alpha, delta, eta)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            observed = pm.Data("y_data", data["y"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")

        return model


class TestStereotypeNonlinearPredictor(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ 0 + x + nl(exp(-decay * z**2))", nlpars=("decay",))
        priors = {
            "p": {"x": bmb.Prior("Normal", mu=0, sigma=0.5)},
            "decay": bmb.Prior("HalfNormal", sigma=1),
        }
        return bmb.Model(formula, data, family="osm", link="logit", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        model = pm.Model(coords=ordinal_coords(data, "y", "delta"))
        with model:
            alpha = pm.Normal("alpha", np.float64(0), np.float64(1), dims="y_dim_reduced")
            delta = pm.Dirichlet("delta", a=pt.broadcast_to(np.float64(1), (3,)), dims="delta_dim")
            decay = pm.HalfNormal("decay", np.float64(1), shape=())
            x = pm.Data("x_data", data["x"].to_numpy(), dims="__obs__")
            z = pm.Data("p__z_data", data["z"].to_numpy(), dims="__obs__")
            slope = pm.Normal("x", np.float64(0), np.float64(0.5), shape=())
            eta = x * slope + pt.exp(-decay * z**2)
            probability = stereotype_probability(alpha, delta, eta)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            observed = pm.Data("y_data", data["y"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")
        return model


class TestCumulativeProbit(ModelComparison):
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
            cumulative = probit(threshold)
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
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            observed = pm.Data("y_data", data["y"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")
        return model


class TestAdjacentCategoryProbit(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ 0 + x", "threshold ~ 0 + z")
        return bmb.Model(
            formula, data, family="acat", link={"p": "probit", "threshold": "identity"}
        )

    @staticmethod
    def make_pymc_model(data):
        model = pm.Model(coords=ordinal_coords(data, "y", "threshold"))
        with model:
            z_data = pm.Data("threshold_z_data", data["z"].to_numpy(), dims="__obs__")
            threshold_slope = pm.Normal(
                "threshold_z", np.zeros(3), np.ones(3), dims="threshold_dim"
            )
            threshold_values = pt.dot(z_data[:, None], threshold_slope[None, :])
            threshold_values = pt.broadcast_to(
                threshold_values, (model.dim_lengths["__obs__"], model.dim_lengths["threshold_dim"])
            )
            threshold = pm.Deterministic(
                "threshold", threshold_values, dims=("__obs__", "threshold_dim")
            )

            x = data["x"].to_numpy()
            x_data = pm.Data("x_data", x, dims="__obs__")
            x_slope = pm.Normal("x", np.float64(0), 2.5 * (1 / x.std()), shape=())
            eta = x_data * x_slope
            q = probit(eta[:, None] - threshold)
            log_odds = pt.log(q) - pt.log1p(-q)
            weights = pt.concatenate(
                [pt.zeros_like(log_odds[:, :1]), pt.cumsum(log_odds, axis=-1)], axis=-1
            )
            probability = pt.special.softmax(weights, axis=-1)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            observed = pm.Data("y_data", data["y"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")
        return model


class TestContinuationRatioCloglog(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ 0", "threshold ~ 0 + z")
        return bmb.Model(
            formula, data, family="cratio", link={"p": "cloglog", "threshold": "identity"}
        )

    @staticmethod
    def make_pymc_model(data):
        model = pm.Model(coords=ordinal_coords(data, "y", "threshold"))
        with model:
            z_data = pm.Data("threshold_z_data", data["z"].to_numpy(), dims="__obs__")
            threshold_slope = pm.Normal(
                "threshold_z", np.zeros(3), np.ones(3), dims="threshold_dim"
            )
            threshold_values = pt.dot(z_data[:, None], threshold_slope[None, :])
            threshold_values = pt.broadcast_to(
                threshold_values, (model.dim_lengths["__obs__"], model.dim_lengths["threshold_dim"])
            )
            threshold = pm.Deterministic(
                "threshold", threshold_values, dims=("__obs__", "threshold_dim")
            )

            continuation = cloglog(-threshold)
            stopping = 1 - continuation
            survival = pt.cumprod(continuation, axis=-1)
            probability = pt.concatenate(
                [stopping[:, :1], stopping[:, 1:] * survival[:, :-1], survival[:, -1:]], axis=-1
            )
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            observed = pm.Data("y_data", data["y"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")
        return model


class TestStoppingRatioProbit(ModelComparison):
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
            x = data["x"].to_numpy()
            x_data = pm.Data("x_data", x, dims="__obs__")
            x_slope = pm.Normal("x", np.float64(0), 2.5 * (1 / x.std()), shape=())
            eta = x_data * x_slope
            stopping = probit(threshold - eta[:, None])
            survival = pt.cumprod(1 - stopping, axis=-1)
            probability = pt.concatenate(
                [stopping[:, :1], stopping[:, 1:] * survival[:, :-1], survival[:, -1:]], axis=-1
            )
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            observed = pm.Data("y_data", data["y"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")
        return model


class TestStereotypeNoPredictor(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        priors = {
            "alpha": bmb.Prior("Normal", mu=[-1.0, 0.4, 1.3], sigma=1),
            "delta": bmb.Prior("Dirichlet", a=[1.0, 2.0, 3.0]),
        }
        return bmb.Model("y ~ 0", data, family="osm", link="logit", priors=priors)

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
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            observed = pm.Data("y_data", data["y"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")
        return model


class TestCumulativeGroupedThreshold(ModelComparison):
    data_fixture = "ordinal_data_with_missing_z"

    @pytest.fixture
    def ordinal_data_with_missing_z(self, ordinal_data):
        data = ordinal_data.copy()
        data.loc[data.index[3], "z"] = np.nan
        return data

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ 0 + x", "threshold ~ 0 + z + (1 | site)")
        return bmb.Model(
            formula,
            data,
            family="cumulative",
            link={"p": "logit", "threshold": "identity"},
            dropna=True,
        )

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
            x = data["x"].to_numpy()
            x_data = pm.Data("x_data", x, dims="__obs__")
            x_slope = pm.Normal("x", np.float64(0), 2.5 * (1 / x.std()), shape=())
            eta = x_data * x_slope
            probability = cumulative_probability(threshold, eta)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            observed = pm.Data("y_data", data["y"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")
        return model


class TestStereotypeParameters(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula("y ~ 0 + x", "alpha ~ 1 + z", "delta ~ 0 + z")
        return bmb.Model(
            formula,
            data,
            family="osm",
            link={"p": "logit", "alpha": "identity", "delta": "softmax"},
        )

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

            x = data["x"].to_numpy()
            x_data = pm.Data("x_data", x, dims="__obs__")
            x_slope = pm.Normal("x", np.float64(0), 2.5 * (1 / x.std()), shape=())
            eta = x_data * x_slope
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
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            observed = pm.Data("y_data", data["y"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")
        return model


class TestCumulativeSmooth(ModelComparison):
    data_fixture = "ordinal_data"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y ~ 0 + g + cr(x, df=5, by=g)", data, family="cumulative", link="logit")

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
            probability = cumulative_probability(threshold, eta)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            observed = pm.Data("y_data", data["y"].cat.codes.to_numpy(), dims="__obs__")
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")
        return model


@pytest.mark.parametrize(
    "comparison, formula, family",
    [
        pytest.param(TestCumulative, "rating ~ 1 + period", "cumulative", id="cumulative"),
        pytest.param(TestAdjacentCategory, "y ~ 1 + x", "acat", id="acat"),
        pytest.param(TestContinuationRatio, "y ~ 1 + x", "cratio", id="cratio"),
        pytest.param(TestStoppingRatio, "y ~ 1 + x", "sratio", id="sratio"),
        pytest.param(TestOrderedStereotype, "y ~ 1 + x", "osm", id="osm"),
    ],
)
def test_intercept_is_omitted(request, comparison, formula, family):
    """Ordinal models warn about the intercept and omit it from the predictor."""
    data = request.getfixturevalue(comparison.data_fixture)
    with pytest.warns(UserWarning, match="The intercept is omitted in ordinal families"):
        model = bmb.Model(formula, data, family=family, link="logit")
    model.build()
    assert "Intercept" not in model.parameters["p"].terms
    assert_models_equivalent(model.backend.model, comparison.make_pymc_model(data))


@pytest.mark.parametrize("family", ["cumulative", "acat", "cratio", "sratio", "osm"])
def test_intercept_omission_preserves_factor_contrasts(ordinal_data, family):
    """Ordinal predictors retain treatment contrasts when the intercept is removed."""
    with pytest.warns(UserWarning, match="The intercept is omitted in ordinal families"):
        with_intercept = bmb.Model("y ~ 1 + g", ordinal_data, family=family, link="logit")
    without_intercept = bmb.Model("y ~ 0 + g", ordinal_data, family=family, link="logit")
    with_intercept.build()
    without_intercept.build()
    actual = with_intercept.backend.model
    expected = without_intercept.backend.model
    assert "Intercept" not in with_intercept.parameters["p"].terms
    assert actual.coords["g_dim_reduced"] == ("1", "2", "3")
    contrasts = (ordinal_data["g"].to_numpy()[:, None] == np.array([1, 2, 3])).astype(float)
    np.testing.assert_array_equal(actual["g_data"].get_value(), contrasts)
    assert_models_equivalent(actual, expected)
