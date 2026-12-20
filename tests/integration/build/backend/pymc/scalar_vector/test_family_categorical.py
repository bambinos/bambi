import numpy as np
import pandas as pd
import pymc as pm
import pytest
import pytensor.sparse as ps
import pytensor.tensor as pt
from formulae.categorical import Sum
from formulae.transforms import Polynomial
from scipy.sparse import csr_matrix

import bambi as bmb
from bambi.transformations import HSGP

from tests.integration.build.backend.pymc.helpers import ModelComparison, noncentered_normal


def categorical_coords(data):
    levels = data["y"].cat.categories
    return {"__obs__": range(len(data)), "y_dim": levels, "y_dim_reduced": levels[1:]}


def categorical_probabilities(logits, model):
    n_obs = model.dim_lengths["__obs__"]
    n_contrasts = model.dim_lengths["y_dim_reduced"]
    logits = pt.broadcast_to(logits, (n_obs, n_contrasts))
    reference = pt.zeros((logits.shape[0], 1))
    return pt.special.softmax(pt.concatenate([reference, logits], axis=-1), axis=-1)


def categorical_prior_scales(*columns):
    means = np.column_stack(columns).mean(axis=0)
    scales = np.array([2.5 * (1 / column.std()) for column in columns])
    intercept_scale = (2.5**2 + np.dot(scales**2, means**2)) ** 0.5
    return means, intercept_scale, scales


def group_codes(values):
    levels, codes = np.unique(values, return_inverse=True)
    return levels.astype(str), codes.astype("int32")


class TestOrderedLevels(ModelComparison):
    data_fixture = "categorical_data"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y ~ 1", data, family="categorical")

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].cat.codes.to_numpy()
        coords = categorical_coords(data)
        n_contrasts = len(coords["y_dim_reduced"])
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            intercept = pm.Normal(
                "Intercept", np.zeros(n_contrasts), np.full(n_contrasts, 2.5), dims="y_dim_reduced"
            )
            probability = categorical_probabilities(intercept[None, :], model)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")

        return model


class TestUniformProbabilities(ModelComparison):
    data_fixture = "two_level_response"

    @pytest.fixture
    def two_level_response(self, categorical_data):
        data = categorical_data.loc[categorical_data["y"].isin(["P", "M"])].copy()
        return data.assign(y=data["y"].cat.remove_unused_categories())

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y ~ 0", data, family="categorical")

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].cat.codes.to_numpy()
        model = pm.Model(coords=categorical_coords(data))

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            probability = categorical_probabilities(pt.as_tensor_variable(0), model)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")

        return model


class TestTreatmentInteraction(ModelComparison):
    data_fixture = "categorical_data"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y ~ x * T(f, ref=1) + z", data, family="categorical", categorical="f")

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].cat.codes.to_numpy()
        x = data["x"].to_numpy()
        z = data["z"].to_numpy()
        treatment = data["f"].eq(0).to_numpy(dtype=float)
        interaction = x * treatment
        means, intercept_scale, scales = categorical_prior_scales(x, treatment, interaction, z)
        term = "T(f, ref=1)"
        factor_dim = f"{term}_dim_reduced"
        coords = categorical_coords(data) | {factor_dim: ["0"]}
        model = pm.Model(coords=coords)
        contrast = "y_dim_reduced"
        n_contrasts = len(coords[contrast])
        zero = np.zeros(n_contrasts)
        term_dims = (factor_dim, contrast)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")
            treatment_data = pm.Data(
                f"{term}_data", treatment[:, None], dims=("__obs__", factor_dim)
            )
            z_data = pm.Data("z_data", z, dims="__obs__")
            interaction_data = pm.Data(
                f"x:{term}_data", interaction[:, None], dims=("__obs__", factor_dim)
            )

            x_slope = pm.Normal("x", zero, np.full(n_contrasts, scales[0]), dims=contrast)
            factor_effect = pm.Normal(
                term, zero[None, :], np.full((1, n_contrasts), scales[1]), dims=term_dims
            )
            interaction_effect = pm.Normal(
                f"x:{term}", zero[None, :], np.full((1, n_contrasts), scales[2]), dims=term_dims
            )
            z_slope = pm.Normal("z", zero, np.full(n_contrasts, scales[3]), dims=contrast)

            design = pt.concatenate(
                [x_data[:, None], treatment_data, interaction_data, z_data[:, None]], axis=1
            )
            factor_coefficients = factor_effect.reshape((-1, n_contrasts))
            interaction_coefficients = interaction_effect.reshape((-1, n_contrasts))
            coefficients = pt.concatenate(
                [x_slope[None, :], factor_coefficients, interaction_coefficients, z_slope[None, :]],
                axis=0,
            )
            intercept = pm.Normal(
                "Intercept", zero, np.full(n_contrasts, intercept_scale), dims=contrast
            )

            centered_design = design - means
            effect = pt.dot(centered_design, coefficients)
            logits = intercept[None, :] + effect
            probability = categorical_probabilities(logits, model)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")

        return model


@pytest.mark.parametrize("categories", [3, 7])
def test_interaction_prior_scales(categories):
    """Common and group-specific scales follow interaction columns across contrasts."""
    # Unequal counts distinguish predictor axes even when there are six contrasts.
    counts = np.arange(2, 8).reshape(3, 2)
    data = pd.DataFrame(
        {
            "c": np.repeat(["a", "b", "c"], counts.sum(axis=1)),
            "d": np.repeat(["u", "v"] * 3, counts.ravel()),
            "g": np.resize(["A", "B"], counts.sum()),
            "y": pd.Categorical(np.arange(counts.sum()) % categories),
        }
    )
    model = bmb.Model("y ~ 0 + c:d + (0 + c:d|g)", data, family="categorical")
    proportions = counts / counts.sum()
    scales = 2.5 / np.sqrt(proportions * (1 - proportions))
    expected = np.broadcast_to(scales[..., None], (3, 2, categories - 1))

    model.build()

    graph = model.backend.model
    for label in ("c:d", "c:d|g_sigma"):
        assert graph.named_vars_to_dims[label] == ("c_dim", "d_dim", "y_dim_reduced")
        assert tuple(graph[label].shape.eval()) == expected.shape
        actual = graph[label].owner.inputs[-1].eval()
        np.testing.assert_allclose(np.broadcast_to(actual, expected.shape), expected)


@pytest.mark.parametrize(
    "location", [np.arange(2.0)[:, None, None], np.arange(3.0)[:, None], np.arange(4.0)]
)
def test_group_prior_location_axes(group_data, location):
    """Group, predictor and contrast locations align with their respective axes."""
    data = group_data.assign(y=pd.Categorical(np.arange(len(group_data)) % 5))
    prior = bmb.Prior("Normal", mu=location, sigma=bmb.Prior("HalfNormal", sigma=1))
    model = bmb.Model("y ~ 0 + (0 + c|g)", data, family="categorical", priors={"c|g": prior})

    model.build()

    graph = model.backend.model
    assert graph.named_vars_to_dims["c|g"] == ("g_dim", "c_dim", "y_dim_reduced")
    assert graph.named_vars_to_dims["c|g_sigma"] == ("c_dim", "y_dim_reduced")
    assert tuple(graph["c|g"].shape.eval()) == (2, 3, 4)
    assert tuple(graph["c|g_sigma"].shape.eval()) == (3, 4)
    actual = graph["c|g"].owner.inputs[-2].eval()
    np.testing.assert_array_equal(
        np.broadcast_to(actual, (2, 3, 4)), np.broadcast_to(location, (2, 3, 4))
    )


def test_explicit_interaction_scales_by_contrast(group_data):
    """Explicit scales can vary by contrast even when the interaction has six columns."""
    data = group_data.assign(y=pd.Categorical(np.arange(len(group_data)) % 7))
    scales = np.arange(1.0, 7.0)
    prior = bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=scales))
    model = bmb.Model("y ~ 0 + (0 + c:d|g)", data, family="categorical", priors={"c:d|g": prior})

    model.build()

    rv = model.backend.model["c:d|g_sigma"]
    assert tuple(rv.shape.eval()) == (3, 2, 6)
    np.testing.assert_allclose(rv.owner.inputs[-1].eval(), scales[None, None, :])


class TestTensorPrior(ModelComparison):
    data_fixture = "categorical_data"

    @staticmethod
    def make_bambi_model(data):
        scales = np.linspace(0.5, 1.5, 24).reshape((2, 4, 3))
        prior = bmb.Prior("Normal", mu=0, sigma=scales)
        return bmb.Model(
            "y ~ 0 + S(f):S(g)",
            data,
            family="categorical",
            categorical="f",
            priors={"S(f):S(g)": prior},
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].cat.codes.to_numpy()
        f = pd.Categorical(data["f"])
        g = data["g"].array
        f_contrast = Sum().code_with_intercept([str(level) for level in f.categories])
        g_contrast = Sum().code_with_intercept([str(level) for level in g.categories])
        f_columns = f_contrast.matrix[f.codes].astype(float)
        g_columns = g_contrast.matrix[g.codes].astype(float)
        design = f_columns[:, :, None] * g_columns[:, None, :]
        scales = np.linspace(0.5, 1.5, 24).reshape((2, 4, 3))
        f_dim, g_dim = "S(f)_dim", "S(g)_dim"
        coords = categorical_coords(data) | {f_dim: f_contrast.labels, g_dim: g_contrast.labels}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            interactions = pm.Data("S(f):S(g)_data", design, dims=("__obs__", f_dim, g_dim))
            coefficients = pm.Normal(
                "S(f):S(g)", np.zeros((2, 4, 3)), scales, dims=(f_dim, g_dim, "y_dim_reduced")
            )
            flat_design = interactions.reshape((interactions.shape[0], -1))
            flat_coefficients = coefficients.reshape((-1, 3))
            logits = pt.dot(flat_design, flat_coefficients)
            probability = categorical_probabilities(logits, model)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")

        return model


class TestPolynomialAliases(ModelComparison):
    data_fixture = "categorical_data"

    @staticmethod
    def make_bambi_model(data):
        model = bmb.Model("y ~ 0 + poly(x, 2)", data, family="categorical")
        model.set_alias({"y": "choice", "p": "probability", "poly(x, 2)": "curve"})
        return model

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].cat.codes.to_numpy()
        basis = Polynomial()(data["x"], degree=2)
        scales = np.array([2.5 * (1 / col.std()) for col in basis.T])
        basis_dim = "poly(x, 2)_dim"
        coords = categorical_coords(data) | {basis_dim: [0, 1]}
        n_contrasts = len(coords["y_dim_reduced"])
        prior_shape = (2, n_contrasts)
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("choice_data", y, dims="__obs__")
            basis_data = pm.Data("curve_data", basis, dims=("__obs__", basis_dim))
            coefficients = pm.Normal(
                "curve",
                np.zeros(prior_shape),
                np.broadcast_to(scales[:, None], prior_shape),
                dims=(basis_dim, "y_dim_reduced"),
            )
            flat_basis = basis_data.reshape((basis_data.shape[0], -1))
            flat_coefficients = coefficients.reshape((-1, n_contrasts))
            logits = pt.dot(flat_basis, flat_coefficients)
            probability = categorical_probabilities(logits, model)
            p = pm.Deterministic("probability", probability, dims=("__obs__", "y_dim"))
            pm.Categorical("choice", p=p, observed=observed, dims="__obs__")

        return model


class TestCommonGroupSlopes(ModelComparison):
    data_fixture = "categorical_data"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model(
            "y ~ x + (1 + x | site)", data, family="categorical", center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].cat.codes.to_numpy()
        x = data["x"].to_numpy()
        _, intercept_scale, (slope_scale,) = categorical_prior_scales(x)
        sites, site_codes = group_codes(data["site"])
        coords = categorical_coords(data) | {"site_dim": sites}
        contrast = "y_dim_reduced"
        n_contrasts = len(coords[contrast])
        zero = np.zeros(n_contrasts)
        site_dims = ("site_dim", contrast)
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")
            site = pm.Data("site__idx", site_codes, dims="__obs__")

            slope = pm.Normal("x", zero, np.full(n_contrasts, slope_scale), dims=contrast)
            intercept = pm.Normal(
                "Intercept", zero, np.full(n_contrasts, intercept_scale), dims=contrast
            )

            site_intercept_sd = pm.HalfNormal("1|site_sigma", intercept_scale, dims=contrast)
            site_slope_sd = pm.HalfNormal("x|site_sigma", slope_scale, dims=contrast)
            site_intercepts = noncentered_normal("1|site", site_intercept_sd, dims=site_dims)
            site_slopes = noncentered_normal("x|site", site_slope_sd, dims=site_dims)

            covariate = x_data[:, None]
            common_effect = intercept[None, :] + pt.dot(covariate, slope[None, :])
            group_effect = site_intercepts[site] + site_slopes[site] * covariate
            logits = common_effect + group_effect
            probability = categorical_probabilities(logits, model)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")

        return model


@pytest.mark.usefixtures("enable_sparse_dot")
class TestCrossedSparseGroups(ModelComparison):
    data_fixture = "categorical_data"

    @pytest.fixture
    def enable_sparse_dot(self, monkeypatch):
        monkeypatch.setattr(bmb.config, "SPARSE_DOT", True)

    @staticmethod
    def make_bambi_model(data):
        priors = {
            "C(f)": bmb.Prior("Normal", mu=0, sigma=1),
            "C(f)|site": bmb.Prior(
                "Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=1), noncentered=False
            ),
            "1|item": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.7)),
        }
        formula = "y ~ 0 + C(f) + (0 + C(f) | site) + (1 | item)"
        return bmb.Model(formula, data, family="categorical", categorical="f", priors=priors)

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].cat.codes.to_numpy()
        sites, site_codes = group_codes(data["site"])
        items, item_codes = group_codes(data["item"])
        levels, factor_codes = group_codes(data["f"])
        factor = np.eye(len(levels))[factor_codes]

        n_factor = len(levels)
        n_site_columns = len(sites) * n_factor
        site_columns = site_codes[:, None] * n_factor + np.arange(n_factor)
        item_columns = n_site_columns + item_codes
        columns = np.column_stack([site_columns, item_columns])
        entries = np.column_stack([factor, np.ones(len(y))])
        row_pointers = np.arange(len(y) + 1) * entries.shape[1]
        sparse_design = csr_matrix(
            (entries.ravel(), columns.ravel(), row_pointers),
            shape=(len(y), n_site_columns + len(items)),
        )
        entry_dim = "p__group_specific_entry"
        indptr_dim = "p__group_specific_indptr_dim"
        factor_dim = "C(f)_dim"
        coords = categorical_coords(data) | {
            factor_dim: levels,
            "site_dim": sites,
            "item_dim": items,
        }
        contrast = "y_dim_reduced"
        n_contrasts = len(coords[contrast])
        factor_dims = (factor_dim, contrast)
        factor_shape = (n_factor, n_contrasts)
        site_dims = ("site_dim", *factor_dims)
        item_dims = ("item_dim", contrast)
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            factor_data = pm.Data("C(f)_data", factor, dims=("__obs__", factor_dim))
            values = pm.Data("p__group_specific_data", sparse_design.data, dims=entry_dim)
            indices = pm.Data("p__group_specific_indices", sparse_design.indices, dims=entry_dim)
            indptr = pm.Data("p__group_specific_indptr", sparse_design.indptr, dims=indptr_dim)
            n_columns = pm.Data("p__group_specific_ncols", np.asarray(sparse_design.shape[1]))

            common = pm.Normal(
                "C(f)", np.zeros(factor_shape), np.ones(factor_shape), dims=factor_dims
            )
            site_sigma = pm.HalfNormal("C(f)|site_sigma", np.float64(1), dims=factor_dims)
            site_effects = pm.Normal("C(f)|site", np.float64(0), site_sigma, dims=site_dims)
            item_sigma = pm.HalfNormal("1|item_sigma", np.float64(0.7), dims=contrast)
            item_effects = noncentered_normal("1|item", item_sigma, dims=item_dims)

            sparse_shape = pt.stack([model.dim_lengths["__obs__"], n_columns])
            group_design = ps.CSR(values, indices, indptr, sparse_shape)
            site_block = site_effects.reshape((-1, site_effects.shape[-1]))
            item_block = item_effects.reshape((-1, item_effects.shape[-1]))
            group_coefficients = pt.concatenate([site_block, item_block], axis=0)
            group_effect = ps.structured_dot(group_design, group_coefficients)

            flat_factor = factor_data.reshape((factor_data.shape[0], -1))
            common_coefficients = common.reshape((-1, n_contrasts))
            common_effect = pt.dot(flat_factor, common_coefficients)
            logits = common_effect + group_effect
            probability = categorical_probabilities(logits, model)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")

        return model


class TestNestedIntercepts(ModelComparison):
    data_fixture = "categorical_data"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model(
            "y ~ x + (1 | site) + (1 | site:item)",
            data,
            family="categorical",
            center_predictors=False,
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].cat.codes.to_numpy()
        x = data["x"].to_numpy()
        _, intercept_scale, (slope_scale,) = categorical_prior_scales(x)
        sites, site_codes = group_codes(data["site"])
        items, item_codes = group_codes(data["item"])
        site_item_codes = site_codes * len(items) + item_codes
        coords = categorical_coords(data) | {"site_dim": sites, "item_dim": items}
        contrast = "y_dim_reduced"
        n_contrasts = len(coords[contrast])
        zero = np.zeros(n_contrasts)
        intercept_scales = np.full(n_contrasts, intercept_scale)
        site_dims = ("site_dim", contrast)
        item_dims = ("site_dim", "item_dim", contrast)
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")
            site = pm.Data("site__idx", site_codes, dims="__obs__")
            site_item = pm.Data("site:item__idx", site_item_codes, dims="__obs__")

            slope = pm.Normal("x", zero, np.full(n_contrasts, slope_scale), dims=contrast)
            intercept = pm.Normal("Intercept", zero, intercept_scales, dims=contrast)
            site_sigma = pm.HalfNormal("1|site_sigma", intercept_scale, dims=contrast)
            item_sigma = pm.HalfNormal("1|site:item_sigma", intercept_scale, dims=contrast)
            site_intercepts = noncentered_normal("1|site", site_sigma, dims=site_dims)
            item_intercepts = noncentered_normal("1|site:item", item_sigma, dims=item_dims)

            flat_items = item_intercepts.reshape((-1, item_intercepts.shape[-1]))
            group_effect = site_intercepts[site] + flat_items[site_item]
            common_effect = intercept[None, :] + pt.dot(x_data[:, None], slope[None, :])
            logits = common_effect + group_effect
            probability = categorical_probabilities(logits, model)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")

        return model


class TestGroupedHSGP(ModelComparison):
    data_fixture = "categorical_data"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y ~ 0 + hsgp(x, by=g, m=5, c=1.5)", data, family="categorical")

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].cat.codes.to_numpy()
        inputs = HSGP()
        grouped = inputs(data["x"], by=data["g"], m=5, c=1.5)
        x = grouped[:, :1]
        groups = grouped[:, 1].astype("int32")
        centered = x - inputs.mean[groups]
        boundaries = [
            1.5 * np.max(np.abs(centered[groups == i]), axis=0)
            for i in range(len(inputs.by_levels))
        ]
        training = centered / inputs.maximum_distance
        term = "hsgp(x, by=g, m=5, c=1.5)"
        basis_dim, by_dim = f"{term}_weights_dim", f"{term}_by"
        weight_dims = (basis_dim, by_dim, "y_dim_reduced")
        curve_dims = ("__obs__", "y_dim_reduced")
        coords = categorical_coords(data) | {basis_dim: range(5), by_dim: inputs.by_levels}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data(f"{term}_data", x)
            group_data = pm.Data(f"{term}_by_idx", groups, dims="__obs__")

            amplitude = pm.Exponential(f"{term}_sigma", lam=np.float64(1), shape=())
            lengthscale = pm.InverseGamma(
                f"{term}_ell", alpha=np.float64(3), beta=np.float64(2), shape=()
            )
            standard_weights = pm.Normal(f"{term}_weights_raw", dims=weight_dims)
            covariance = amplitude**2 * pm.gp.cov.ExpQuad(1, ls=lengthscale)
            centered_x = x_data - pt.as_tensor_variable(inputs.mean)[group_data]
            scaled_x = centered_x / inputs.maximum_distance

            bases, weight_sds = [], []
            for i, boundary in enumerate(boundaries):
                approximation = pm.gp.HSGP(m=[5], L=list(boundary), cov_func=covariance)
                _, weight_sd = approximation.prior_linearized(training[groups == i])
                basis, _ = approximation.prior_linearized(scaled_x)
                bases.append(basis)
                weight_sds.append(weight_sd)

            spectral_scale = pt.stack(weight_sds, axis=1)
            scaled_weights = standard_weights * spectral_scale[..., None]
            weights = pm.Deterministic(f"{term}_weights", scaled_weights, dims=weight_dims)
            contributions = [pt.dot(basis, weights[:, i]) for i, basis in enumerate(bases)]
            group_curves = pt.stack(contributions, axis=1)
            selected_curve = group_curves[pt.arange(scaled_x.shape[0]), group_data]
            curve = pm.Deterministic(term, selected_curve, dims=curve_dims)

            probability = categorical_probabilities(curve, model)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")

        return model


class TestNonlinearOffset(ModelComparison):
    data_fixture = "categorical_data"

    @staticmethod
    def make_bambi_model(data):
        formula = bmb.Formula(
            "y ~ z + offset(x) + curve", "curve ~ 0 + x + (1 | site)", nlpars=("curve",)
        )
        priors = {
            "p": {
                "Intercept": bmb.Prior("Normal", mu=0, sigma=1.2),
                "z": bmb.Prior("Normal", mu=0, sigma=0.6),
            },
            "curve": {
                "x": bmb.Prior("Normal", mu=0, sigma=0.5),
                "1|site": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=0.7)),
            },
        }
        return bmb.Model(
            formula, data, family="categorical", priors=priors, center_predictors=False
        )

    @staticmethod
    def make_pymc_model(data):
        y = data["y"].cat.codes.to_numpy()
        x = data["x"].to_numpy()
        z = data["z"].to_numpy()
        sites, site_codes = group_codes(data["site"])
        coords = categorical_coords(data) | {"site_dim": sites}
        contrast = "y_dim_reduced"
        n_contrasts = len(coords[contrast])
        zero = np.zeros(n_contrasts)
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("curve_x_data", x, dims="__obs__")
            site = pm.Data("site__idx", site_codes, dims="__obs__")
            z_data = pm.Data("z_data", z, dims="__obs__")
            offset = pm.Data("offset(x)_data", x, dims="__obs__")

            curve_slope = pm.Normal("curve_x", np.float64(0), np.float64(0.5), shape=())
            site_sigma = pm.HalfNormal("curve_1|site_sigma", np.float64(0.7), shape=())
            site_intercepts = noncentered_normal("curve_1|site", site_sigma, dims="site_dim")
            fixed_curve = pt.dot(x_data[:, None], curve_slope[None])
            curve = pm.Deterministic("curve", fixed_curve + site_intercepts[site], dims="__obs__")

            z_slope = pm.Normal("z", zero, np.full(n_contrasts, 0.6), dims=contrast)
            intercept = pm.Normal("Intercept", zero, np.full(n_contrasts, 1.2), dims=contrast)
            common_effect = intercept[None, :] + pt.dot(z_data[:, None], z_slope[None, :])
            additive_predictor = common_effect + offset[:, None]
            n_obs = model.dim_lengths["__obs__"]
            n_logits = model.dim_lengths[contrast]
            nonlinear_predictor = pt.broadcast_to(curve[:, None], (n_obs, n_logits))
            logits = additive_predictor + nonlinear_predictor
            probability = categorical_probabilities(logits, model)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")

        return model


class TestMissingData(ModelComparison):
    data_fixture = "categorical_with_missing_rows"

    @pytest.fixture
    def categorical_with_missing_rows(self, categorical_data):
        data = categorical_data.copy()
        data.loc[0, "y"] = pd.NA
        data.loc[1, "z"] = np.nan
        return data

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("y ~ x + z", data, family="categorical", dropna=True)

    @staticmethod
    def make_pymc_model(data):
        complete = data.dropna(subset=["y", "x", "z"])
        y = complete["y"].cat.codes.to_numpy()
        x = complete["x"].to_numpy()
        z = complete["z"].to_numpy()
        means, intercept_scale, (x_scale, z_scale) = categorical_prior_scales(x, z)
        coords = categorical_coords(complete)
        contrast = "y_dim_reduced"
        n_contrasts = len(coords[contrast])
        zero = np.zeros(n_contrasts)
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y_data", y, dims="__obs__")
            x_data = pm.Data("x_data", x, dims="__obs__")
            z_data = pm.Data("z_data", z, dims="__obs__")

            x_slope = pm.Normal("x", zero, np.full(n_contrasts, x_scale), dims=contrast)
            z_slope = pm.Normal("z", zero, np.full(n_contrasts, z_scale), dims=contrast)
            intercept = pm.Normal(
                "Intercept", zero, np.full(n_contrasts, intercept_scale), dims=contrast
            )
            coefficients = pt.stack([x_slope, z_slope], axis=0)

            design = pt.stack([x_data, z_data], axis=1)
            centered_design = design - means
            logits = intercept[None, :] + pt.dot(centered_design, coefficients)
            probability = categorical_probabilities(logits, model)
            p = pm.Deterministic("p", probability, dims=("__obs__", "y_dim"))
            pm.Categorical("y", p=p, observed=observed, dims="__obs__")

        return model
