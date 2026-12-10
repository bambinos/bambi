import numpy as np
import pandas as pd
import pymc as pm
import pytest
import pytensor.tensor as pt

import bambi as bmb
from bambi.transformations import HSGP
from tests.integration.build.backend.pymc.helpers import ModelComparison


@pytest.fixture
def subject_counts(data_inhaler):
    low = data_inhaler["rating"].isin([1, 2])
    grouped = low.groupby(data_inhaler["subject"])
    low_counts = grouped.sum()
    return pd.DataFrame({"y_low": low_counts, "y_high": grouped.size() - low_counts})


@pytest.fixture
def state_counts():
    data = pd.DataFrame(
        {
            "state": ["A", "B", "C"],
            "y1": [35298, 1885, 5775],
            "y2": [167328, 20731, 21564],
            "y3": [212682, 37716, 20222],
            "y4": [37966, 5196, 3277],
        }
    )
    return data.assign(n=data[["y1", "y2", "y3", "y4"]].sum(axis=1))


def multinomial_coords(n_obs, columns):
    dim = f"{'_'.join(columns)}_dim"
    return {"__obs__": range(n_obs), dim: columns, f"{dim}_reduced": columns[1:]}


def multinomial_logits(logits, model, dim):
    n_obs = model.dim_lengths["__obs__"]
    n_contrasts = model.dim_lengths[f"{dim}_reduced"]
    logits = pt.broadcast_to(logits, (n_obs, n_contrasts))
    reference = pt.zeros((logits.shape[0], 1))
    return pt.concatenate([reference, logits], axis=-1)


def test_no_predictors_have_uniform_probabilities():
    """A multinomial model with zero logits assigns equal probability to each category."""
    data = pd.DataFrame({"a": [1, 2], "b": [2, 1], "c": [1, 1]})
    model = bmb.Model("counts(a, b, c) ~ 0", data, family="multinomial")
    model.build()

    probability = model.backend.model["p"]
    assert model.backend.model.named_vars_to_dims["p"] == ("__obs__", "a_b_c_dim")
    np.testing.assert_allclose(probability.eval(), np.full((2, 3), 1 / 3))


class TestInhaler(ModelComparison):
    data_fixture = "data_multinomial"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("counts(y3, y1, y4, y2) ~ treat + carry", data, family="multinomial")

    @staticmethod
    def make_pymc_model(data):
        columns = ["y3", "y1", "y4", "y2"]
        counts = data[columns].to_numpy()
        treatment = data["treat"].to_numpy(dtype=float)
        carry = data["carry"].to_numpy(dtype=float)
        design = np.column_stack([treatment, carry])
        means = design.mean(axis=0)
        scales = 2.5 * (1 / design.std(axis=0))
        intercept_scale = (2.5**2 + np.dot(scales**2, means**2)) ** 0.5
        dim = "y3_y1_y4_y2_dim"
        contrast = f"{dim}_reduced"
        response_dims = ("__obs__", dim)
        model = pm.Model(coords=multinomial_coords(len(data), columns))

        with model:
            observed = pm.Data("y3_y1_y4_y2_data", counts, dims=response_dims)
            treat_data = pm.Data("treat_data", treatment, dims="__obs__")
            carry_data = pm.Data("carry_data", carry, dims="__obs__")
            treat_slope = pm.Normal("treat", np.zeros(3), np.full(3, scales[0]), dims=contrast)
            carry_slope = pm.Normal("carry", np.zeros(3), np.full(3, scales[1]), dims=contrast)
            intercept = pm.Normal(
                "Intercept_centered", np.zeros(3), np.full(3, intercept_scale), dims=contrast
            )
            coefficients = pt.stack([treat_slope, carry_slope], axis=0)
            pm.Deterministic("Intercept", intercept - pt.dot(means, coefficients), dims=contrast)

            design_data = pt.concatenate([treat_data[:, None], carry_data[:, None]], axis=1)
            logits = intercept + pt.dot(design_data - means, coefficients)
            probability = pt.special.softmax(multinomial_logits(logits, model, dim), axis=-1)
            p = pm.Deterministic("p", probability, dims=response_dims)
            totals = observed.sum(axis=1)
            pm.Multinomial("y3_y1_y4_y2", n=totals, p=p, observed=observed, dims=response_dims)

        return model


class TestLiteralTotal(ModelComparison):
    data_fixture = "subject_counts"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("counts(y_low, y_high, n=2) ~ 1", data, family="multinomial")

    @staticmethod
    def make_pymc_model(data):
        columns = ["y_low", "y_high"]
        counts = data[columns].to_numpy()
        dim = "y_low_y_high_dim"
        response_dims = ("__obs__", dim)
        model = pm.Model(coords=multinomial_coords(len(data), columns))

        with model:
            observed = pm.Data("y_low_y_high_data", counts, dims=response_dims)
            intercept = pm.Normal("Intercept", np.zeros(1), np.full(1, 2.5), dims=f"{dim}_reduced")
            logits = multinomial_logits(intercept[None, :], model, dim)
            probability = pt.special.softmax(logits, axis=-1)
            p = pm.Deterministic("p", probability, dims=response_dims)
            pm.Multinomial("y_low_y_high", n=2, p=p, observed=observed, dims=response_dims)

        return model


class TestRegisteredTotals(ModelComparison):
    data_fixture = "state_counts"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model(
            "counts(y1, y2, y3, y4, n=n) ~ 1 + (1 | state)",
            data,
            family="multinomial",
            noncentered=False,
        )

    @staticmethod
    def make_pymc_model(data):
        columns = ["y1", "y2", "y3", "y4"]
        counts = data[columns].to_numpy()
        states, codes = np.unique(data["state"], return_inverse=True)
        dim = "y1_y2_y3_y4_dim"
        contrast = f"{dim}_reduced"
        response_dims = ("__obs__", dim)
        coords = multinomial_coords(len(data), columns) | {"state_dim": states}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("y1_y2_y3_y4_data", counts, dims=response_dims)
            totals = pm.Data("n_data", data["n"].to_numpy(), dims="__obs__")
            state = pm.Data("state__idx", codes.astype("int32"), dims="__obs__")
            intercept = pm.Normal("Intercept", np.zeros(3), np.full(3, 2.5), dims=contrast)
            state_scale = pm.HalfNormal("1|state_sigma", np.full(3, 2.5), dims=contrast)
            state_intercepts = pm.Normal(
                "1|state", np.zeros((len(states), 3)), state_scale, dims=("state_dim", contrast)
            )
            logits = intercept + state_intercepts[state]
            probability = pt.special.softmax(multinomial_logits(logits, model, dim), axis=-1)
            p = pm.Deterministic("p", probability, dims=response_dims)
            pm.Multinomial("y1_y2_y3_y4", n=totals, p=p, observed=observed, dims=response_dims)

        return model


class TestNumericInteraction(ModelComparison):
    data_fixture = "interaction_counts"

    @pytest.fixture
    def interaction_counts(self, vector_counts):
        group = pd.Categorical(["g", "h", "j"] * 2, categories=["h", "j", "g"], ordered=True)
        return vector_counts.assign(group=group)

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("counts(c1, c2, c3) ~ x * group", data, family="multinomial")

    @staticmethod
    def make_pymc_model(data):
        columns = ["c1", "c2", "c3"]
        counts = data[columns].to_numpy()
        x = data["x"].to_numpy()
        levels = ["j", "g"]
        group = np.column_stack([data["group"].eq(level) for level in levels]).astype(float)
        interaction = x[:, None] * group
        design = np.column_stack([x, group, interaction])
        means = design.mean(axis=0)
        scales = 2.5 * (1 / design.std(axis=0))
        intercept_scale = (2.5**2 + np.dot(scales**2, means**2)) ** 0.5
        dim = "c1_c2_c3_dim"
        contrast = f"{dim}_reduced"
        group_dim = "group_dim_reduced"
        coefficient_dims = (group_dim, contrast)
        response_dims = ("__obs__", dim)
        coords = multinomial_coords(len(data), columns) | {group_dim: levels}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("c1_c2_c3_data", counts, dims=response_dims)
            x_data = pm.Data("x_data", x, dims="__obs__")
            group_data = pm.Data("group_data", group, dims=("__obs__", group_dim))
            interaction_data = pm.Data("x:group_data", interaction, dims=("__obs__", group_dim))
            slope = pm.Normal("x", np.zeros(2), np.full(2, scales[0]), dims=contrast)
            group_effect = pm.Normal(
                "group",
                np.zeros((2, 2)),
                np.repeat(scales[1:3, None], 2, axis=1),
                dims=coefficient_dims,
            )
            interaction_effect = pm.Normal(
                "x:group",
                np.zeros((2, 2)),
                np.repeat(scales[3:, None], 2, axis=1),
                dims=coefficient_dims,
            )
            intercept = pm.Normal(
                "Intercept_centered", np.zeros(2), np.full(2, intercept_scale), dims=contrast
            )
            group_coefficients = group_effect.reshape((-1, 2))
            interaction_coefficients = interaction_effect.reshape((-1, 2))
            coefficients = pt.concatenate(
                [slope[None, :], group_coefficients, interaction_coefficients]
            )
            pm.Deterministic("Intercept", intercept - pt.dot(means, coefficients), dims=contrast)

            group_design = group_data.reshape((group_data.shape[0], -1))
            interaction_design = interaction_data.reshape((interaction_data.shape[0], -1))
            design_data = pt.concatenate(
                [x_data[:, None], group_design, interaction_design], axis=1
            )
            logits = intercept + pt.dot(design_data - means, coefficients)
            probability = pt.special.softmax(multinomial_logits(logits, model, dim), axis=-1)
            p = pm.Deterministic("p", probability, dims=response_dims)
            totals = observed.sum(axis=1)
            pm.Multinomial("c1_c2_c3", n=totals, p=p, observed=observed, dims=response_dims)

        return model


class TestCategoryHSGP(ModelComparison):
    data_fixture = "vector_counts"

    @staticmethod
    def make_bambi_model(data):
        return bmb.Model("counts(c1, c2, c3) ~ 0 + hsgp(x, m=4, c=1.5)", data, family="multinomial")

    @staticmethod
    def make_pymc_model(data):
        columns = ["c1", "c2", "c3"]
        counts = data[columns].to_numpy()
        inputs = HSGP()
        x = inputs(data["x"], m=4, c=1.5)
        boundary = 1.5 * np.max(np.abs(x - inputs.mean), axis=0)
        term = "hsgp(x, m=4, c=1.5)"
        basis_dim = f"{term}_weights_dim"
        dim = "c1_c2_c3_dim"
        contrast = f"{dim}_reduced"
        weight_dims = (basis_dim, contrast)
        response_dims = ("__obs__", dim)
        coords = multinomial_coords(len(data), columns) | {basis_dim: range(4)}
        model = pm.Model(coords=coords)

        with model:
            observed = pm.Data("c1_c2_c3_data", counts, dims=response_dims)
            x_data = pm.Data(f"{term}_data", x)
            amplitude = pm.Exponential(f"{term}_sigma", lam=np.float64(1), shape=())
            lengthscale = pm.InverseGamma(
                f"{term}_ell", alpha=np.float64(3), beta=np.float64(2), shape=()
            )
            standard_weights = pm.Normal(f"{term}_weights_raw", dims=weight_dims)
            covariance = amplitude**2 * pm.gp.cov.ExpQuad(1, ls=lengthscale)
            scaled_x = (x_data - inputs.mean) / inputs.maximum_distance
            approximation = pm.gp.HSGP(m=[4], L=list(boundary), cov_func=covariance)
            basis, weight_sd = approximation.prior_linearized(scaled_x)

            weights = pm.Deterministic(
                f"{term}_weights", standard_weights * weight_sd[:, None], dims=weight_dims
            )
            logits = pm.Deterministic(term, pt.dot(basis, weights), dims=("__obs__", contrast))
            probability = pt.special.softmax(multinomial_logits(logits, model, dim), axis=-1)
            p = pm.Deterministic("p", probability, dims=response_dims)
            totals = observed.sum(axis=1)
            pm.Multinomial("c1_c2_c3", n=totals, p=p, observed=observed, dims=response_dims)

        return model


class TestSoftplusLink(ModelComparison):
    data_fixture = "vector_counts"

    @staticmethod
    def make_bambi_model(data):
        def inverse_link(logits):
            weights = pt.softplus(logits)
            return weights / weights.sum(axis=-1, keepdims=True)

        link = bmb.Link("normalized_softplus", inverse_link=inverse_link)
        return bmb.Model("counts(c1, c2, c3) ~ 0 + x", data, family="multinomial", link={"p": link})

    @staticmethod
    def make_pymc_model(data):
        columns = ["c1", "c2", "c3"]
        counts = data[columns].to_numpy()
        x = data["x"].to_numpy()
        slope_scale = 2.5 * (1 / x.std())
        dim = "c1_c2_c3_dim"
        response_dims = ("__obs__", dim)
        model = pm.Model(coords=multinomial_coords(len(data), columns))

        with model:
            observed = pm.Data("c1_c2_c3_data", counts, dims=response_dims)
            x_data = pm.Data("x_data", x, dims="__obs__")
            slope = pm.Normal("x", np.zeros(2), np.full(2, slope_scale), dims=f"{dim}_reduced")
            predictor = pt.dot(x_data[:, None], slope[None, :])
            logits = multinomial_logits(predictor, model, dim)
            weights = pt.softplus(logits)
            probability = weights / weights.sum(axis=1, keepdims=True)
            p = pm.Deterministic("p", probability, dims=response_dims)
            totals = observed.sum(axis=1)
            pm.Multinomial("c1_c2_c3", n=totals, p=p, observed=observed, dims=response_dims)

        return model
