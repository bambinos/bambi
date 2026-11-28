import numpy as np
import pandas as pd
import pytest
import bambi as bmb
from bambi.backend.pymc.parameters import remove_group_specific_contributions
from tests.helpers import assert_ip_dlogp


@pytest.mark.parametrize("sparse_dot", [False, True], ids=["dense", "sparse"])
class TestNewGroupConditioning:
    # Check that dense/sparse new-group predictions condition on posterior hyperparameters
    # by shifting location or adjusting scale while keeping the prediction seed fixed.
    # See https://github.com/bambinos/bambi/issues/1068
    @pytest.fixture(autouse=True)
    def configure_sparse_dot(self, monkeypatch, sparse_dot):
        monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)

    @pytest.fixture
    def data(self):
        return pd.DataFrame(
            {
                "y": np.arange(9, dtype=float),
                "x": np.tile([1.0, 2.0, 3.0], 3),
                "g": np.repeat(["a", "b", "c"], 3),
            }
        )

    @pytest.fixture
    def new_data(self):
        return pd.DataFrame({"g": ["a", "new_a", "new_a", "new_b"], "x": [1.0, 2.0, 3.0, 4.0]})

    def test_location(self, data, new_data, mock_pymc_sample):
        prior = bmb.Prior(
            "Normal",
            mu=bmb.Prior("Normal", mu=2, sigma=1),
            sigma=bmb.Prior("HalfNormal", sigma=1),
        )
        model = bmb.Model("y ~ 0 + (1|g)", data, noncentered=False, priors={"1|g": prior})
        idata = model.fit(draws=4, chains=2, random_seed=12)
        before = model.predict(idata, data=new_data, random_seed=1, inplace=False)
        changed = idata.copy(deep=True)
        changed.posterior["1|g"] += 3
        changed.posterior["1|g_mu"] += 3
        after = model.predict(changed, data=new_data, random_seed=1, inplace=False)

        before_mu = before.predictions["mu"].values
        after_mu = after.predictions["mu"].values
        assert before_mu.shape == after_mu.shape == (2, 4, 4)
        np.testing.assert_allclose(after_mu - before_mu, 3, atol=1e-8, rtol=0)

    def test_scale(self, data, new_data, mock_pymc_sample):
        prior = bmb.Prior(
            "Normal",
            mu=bmb.Prior("Normal", mu=2, sigma=1),
            sigma=bmb.Prior("HalfNormal", sigma=1),
        )
        model = bmb.Model("y ~ 0 + (1|g)", data, noncentered=False, priors={"1|g": prior})
        idata = model.fit(draws=4, chains=2, random_seed=12)
        before = model.predict(idata, data=new_data, random_seed=3, inplace=False)
        changed = idata.copy(deep=True)
        changed.posterior["1|g_sigma"] *= 2
        after = model.predict(changed, data=new_data, random_seed=3, inplace=False)

        before_mu = before.predictions["mu"].values
        after_mu = after.predictions["mu"].values
        assert before_mu.shape == after_mu.shape == (2, 4, 4)
        np.testing.assert_allclose(after_mu[..., 0], before_mu[..., 0], atol=1e-8, rtol=0)
        mu = idata.posterior["1|g_mu"].values[..., None]
        np.testing.assert_allclose(
            after_mu[..., 1:] - mu, 2 * (before_mu[..., 1:] - mu), atol=1e-8, rtol=0
        )

    def test_slope_with_repeated_new_labels(self, data, new_data, mock_pymc_sample):
        prior = bmb.Prior(
            "Normal",
            mu=bmb.Prior("Normal", mu=2, sigma=1),
            sigma=bmb.Prior("HalfNormal", sigma=1),
        )
        model = bmb.Model("y ~ 0 + (0 + x|g)", data, noncentered=False, priors={"x|g": prior})
        idata = model.fit(draws=4, chains=2, random_seed=12)
        before = model.predict(idata, data=new_data, random_seed=5, inplace=False)
        changed = idata.copy(deep=True)
        changed.posterior["x|g"] += 3
        changed.posterior["x|g_mu"] += 3
        after = model.predict(changed, data=new_data, random_seed=5, inplace=False)

        before_mu = before.predictions["mu"].values
        after_mu = after.predictions["mu"].values
        assert before_mu.shape == after_mu.shape == (2, 4, 4)
        expected = 3 * new_data["x"].values
        np.testing.assert_allclose(
            after_mu - before_mu, np.broadcast_to(expected, before_mu.shape), atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(before_mu[..., 1] / 2, before_mu[..., 2] / 3, atol=1e-8, rtol=0)

    def test_alias(self, data, new_data, mock_pymc_sample):
        prior = bmb.Prior(
            "Normal",
            mu=bmb.Prior("Normal", mu=2, sigma=1),
            sigma=bmb.Prior("HalfNormal", sigma=1),
        )
        model = bmb.Model("y ~ 0 + (1|g)", data, noncentered=False, priors={"1|g": prior})
        model.set_alias({"1|g": "group_effect", "sigma": "group_sd"})
        idata = model.fit(draws=4, chains=2, random_seed=12)
        before = model.predict(idata, data=new_data, random_seed=7, inplace=False)
        changed = idata.copy(deep=True)
        changed.posterior["group_effect"] += 3
        changed.posterior["group_effect_mu"] += 3
        after = model.predict(changed, data=new_data, random_seed=7, inplace=False)

        before_mu = before.predictions["mu"].values
        after_mu = after.predictions["mu"].values
        assert before_mu.shape == after_mu.shape == (2, 4, 4)
        np.testing.assert_allclose(after_mu - before_mu, 3, atol=1e-8, rtol=0)

    def test_categorical_log_odds(self, data, new_data, mock_pymc_sample):
        prior = bmb.Prior(
            "Normal",
            mu=bmb.Prior("Normal", mu=2, sigma=1),
            sigma=bmb.Prior("HalfNormal", sigma=1),
        )
        data = data.assign(y=pd.Categorical(["a", "b", "c"] * 3))
        model = bmb.Model(
            "y ~ 0 + (1|g)", data, family="categorical", noncentered=False, priors={"1|g": prior}
        )
        idata = model.fit(draws=4, chains=2, random_seed=12)
        before = model.predict(idata, data=new_data, random_seed=9, inplace=False)
        changed = idata.copy(deep=True)
        changed.posterior["1|g"] += 3
        changed.posterior["1|g_mu"] += 3
        after = model.predict(changed, data=new_data, random_seed=9, inplace=False)

        before_p = before.predictions["p"].values
        after_p = after.predictions["p"].values
        assert before_p.shape == after_p.shape == (2, 4, 4, 3)
        delta = np.log(after_p[..., 1:] / after_p[..., :1]) - np.log(
            before_p[..., 1:] / before_p[..., :1]
        )
        np.testing.assert_allclose(delta, 3, atol=1e-8, rtol=0)


@pytest.mark.parametrize("noncentered", [True, False])
@pytest.mark.parametrize("sparse_dot", [False, True])
def test_predict_without_group_specific_effect(
    mock_pymc_sample, monkeypatch, noncentered, sparse_dot
):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    data = pd.DataFrame(
        {
            "y": [0.1, -0.1, 0.2, -0.2],
            "group": ["a", "b", "a", "b"],
        }
    )
    model = bmb.Model("y ~ 1 + (1|group)", data, noncentered=noncentered)
    idata = model.fit(draws=4, chains=2)
    coefficients = idata.posterior["1|group"].copy(deep=True)
    reduced_model = remove_group_specific_contributions(
        model.backend._group_specific_state,
        model.backend.model,
    )

    assert "1|group" in model.backend.model.named_vars
    assert "1|group" not in reduced_model.named_vars
    if sparse_dot:
        assert "1|group_data" not in reduced_model.named_vars
    else:
        assert "group__idx" not in reduced_model.named_vars

    included = model.predict(idata, data=data, inplace=False)
    excluded = model.predict(idata, data=data, include_group_specific=False, inplace=False)
    excluded_in_sample = model.predict(idata, include_group_specific=False, inplace=False)

    model.predict(idata, data=data, include_group_specific=False)
    model.predict(idata, include_group_specific=False)

    assert not np.allclose(
        included.predictions["mu"].values, included.predictions["mu"].values[..., :1]
    )
    np.testing.assert_allclose(
        excluded.predictions["mu"].values - excluded.predictions["mu"].values[..., :1], 0
    )
    np.testing.assert_allclose(
        excluded_in_sample.posterior["mu"].values
        - excluded_in_sample.posterior["mu"].values[..., :1],
        0,
    )
    assert idata.posterior["1|group"].identical(coefficients)


@pytest.mark.parametrize(
    "formula",
    [
        "y ~ 1 + (1|group) + (1|site)",
        "y ~ x + (1 + x|group)",
        "y ~ C(condition) + (C(condition)|group)",
        "y ~ 1 + hsgp(x, c=2, m=5) + (1|group)",
    ],
)
def test_predict_without_group_specific_effect_complex(mock_pymc_sample, monkeypatch, formula):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", False)
    data = pd.DataFrame(
        {
            "y": [0.1, -0.1, 0.2, -0.2, 0.3, -0.3],
            "x": [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
            "condition": ["a", "b", "a", "b", "a", "b"],
            "group": ["a", "b", "a", "b", "a", "b"],
            "site": ["u", "u", "v", "v", "u", "v"],
        }
    )
    prediction_data = pd.DataFrame(
        {
            "y": [0.0] * 4,
            "x": [0.0] * 4,
            "condition": ["a"] * 4,
            "group": ["a", "b", "a", "b"],
            "site": ["u", "u", "v", "v"],
        }
    )
    model = bmb.Model(formula, data)
    idata = model.fit(draws=4, chains=2)

    included = model.predict(idata, data=prediction_data, inplace=False)
    excluded = model.predict(
        idata, data=prediction_data, include_group_specific=False, inplace=False
    )

    assert not np.allclose(
        included.predictions["mu"].values, included.predictions["mu"].values[..., :1]
    )
    np.testing.assert_allclose(
        excluded.predictions["mu"].values - excluded.predictions["mu"].values[..., :1], 0
    )


@pytest.mark.parametrize("sparse_dot", [False, True])
def test_predict_without_group_specific_effect_multivariate(
    mock_pymc_sample, monkeypatch, sparse_dot
):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    data = pd.DataFrame(
        {
            "rating": pd.Categorical(["low", "medium", "high", "low", "medium", "high"]),
            "group": ["a", "b", "a", "b", "a", "b"],
        }
    )
    prediction_data = pd.DataFrame(
        {
            "rating": pd.Categorical(["low"] * 4, categories=data["rating"].cat.categories),
            "group": ["a", "b", "a", "b"],
        }
    )
    model = bmb.Model("rating ~ 1 + (1|group)", data, family="categorical")
    idata = model.fit(draws=4, chains=2)

    included = model.predict(idata, data=prediction_data, inplace=False)
    excluded = model.predict(
        idata, data=prediction_data, include_group_specific=False, inplace=False
    )

    assert not np.allclose(
        included.predictions["p"].values, included.predictions["p"].values[..., :1, :]
    )
    np.testing.assert_allclose(
        excluded.predictions["p"].values - excluded.predictions["p"].values[..., :1, :],
        0,
        atol=1e-15,
    )


def test_predict_include_group_specific(data_random_n100, mock_pymc_sample):
    model = bmb.Model("binary_num ~ 1 + (1|continuous1)", data_random_n100, family="bernoulli")
    model.build()
    assert_ip_dlogp(model)
    idata = model.fit(chains=2)
    idata_1 = model.predict(
        idata, data=data_random_n100, inplace=False, include_group_specific=True
    )
    idata_2 = model.predict(
        idata, data=data_random_n100, inplace=False, include_group_specific=False
    )

    assert not np.isclose(idata_1.predictions["p"].values, idata_2.predictions["p"].values).all()

    # Since it's an intercept-only model, predictions are the same for all observations if
    # we drop group-specific terms.
    assert (idata_2.predictions["p"] == idata_2.predictions["p"][:, :, 0]).all()

    # When we include group-specific terms, these predictions are different
    assert not (idata_1.predictions["p"] == idata_1.predictions["p"][:, :, 0]).all()


def test_group_specific_offsets_predictions_and_log_likelihood(mock_pymc_sample):
    rng = np.random.default_rng(121195)
    data = pd.DataFrame(
        {
            "y": rng.poisson(20, size=100),
            "x": rng.normal(size=100),
            "group": np.tile(np.arange(10), 10),
        }
    )
    data["time"] = data["y"] - rng.normal(loc=1, size=100)

    model = bmb.Model("y ~ offset(np.log(time)) + x + (1 | group)", data, family="poisson")
    idata = model.fit(chains=2)

    # In-sample prediction
    model.predict(idata)
    assert "mu" in idata.posterior

    # Out-of-sample prediction with the same group levels must use the fitted group effects.
    idata_oos = model.predict(idata, data=data, inplace=False)
    np.testing.assert_allclose(idata.posterior["mu"], idata_oos.predictions["mu"])

    # In-sample and out-of-sample log-likelihood
    model.compute_log_likelihood(idata)
    assert idata.log_likelihood["y"].shape == (2, 1000, len(data))

    idata_oos = model.compute_log_likelihood(idata, data=data, inplace=False)
    assert idata_oos.log_likelihood["y"].shape == (2, 1000, len(data))
    assert (idata.log_likelihood["y"] == idata_oos.log_likelihood["y"]).all()


@pytest.mark.parametrize("sparse_dot", [False, True])
def test_predict_new_groups_is_automatic(
    data_sleepstudy, mock_pymc_sample, monkeypatch, sparse_dot
):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    model = bmb.Model("Reaction ~ 1 + Days + (1 + Days | Subject)", data_sleepstudy)
    idata = model.fit(chains=2)
    model.build()
    assert_ip_dlogp(model)

    df_new = data_sleepstudy.head(10).reset_index(drop=True)
    df_new["Subject"] = "xxx"
    result = model.predict(idata, data=df_new, inplace=False)
    assert result.predictions["mu"].shape == (
        idata.posterior.sizes["chain"],
        idata.posterior.sizes["draw"],
        len(df_new),
    )


@pytest.mark.parametrize(
    "data,formula,family,df_new",
    [
        (
            "data_sleepstudy",
            "Reaction ~ 1 + Days + (1 + Days | Subject)",
            "gaussian",
            pd.DataFrame({"Days": [1, 2, 3], "Subject": ["x", "y", "z"]}),
        ),
        (
            "data_inhaler",
            "rating ~ 1 + period + treat + (1 + treat|subject)",
            "categorical",
            pd.DataFrame(
                {
                    "subject": [1, 999],
                    "rating": [1, 1],
                    "treat": [0.5, 0.5],
                    "period": [0.5, 0.5],
                    "carry": [0, 0],
                }
            ),
        ),
        (
            "data_crossed",
            "Y ~ 0 + threecats + (0 + threecats | subj)",
            "gaussian",
            pd.DataFrame({"threecats": ["a", "a"], "subj": ["0", "11"]}),
        ),
    ],
)
@pytest.mark.parametrize("sparse_dot", [False, True])
def test_predict_new_groups(
    data, formula, family, df_new, request, mock_pymc_sample, monkeypatch, sparse_dot
):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    data = request.getfixturevalue(data)
    model = bmb.Model(formula, data, family=family)
    model.build()
    assert_ip_dlogp(model)
    idata = model.fit(chains=2)
    model.predict(idata, data=df_new)


@pytest.mark.parametrize(
    "data,formula,family,df_new",
    [
        (
            "data_sleepstudy",
            "Reaction ~ 1 + Days + (1 + Days | Subject)",
            "gaussian",
            pd.DataFrame({"Days": [1, 2, 3], "Subject": ["x", "y", "z"]}),
        ),
        (
            "data_inhaler",
            "rating ~ 1 + period + treat + (1 + treat|subject)",
            "categorical",
            pd.DataFrame(
                {
                    "subject": [1, 999],
                    "rating": [1, 1],
                    "treat": [0.5, 0.5],
                    "period": [0.5, 0.5],
                    "carry": [0, 0],
                }
            ),
        ),
        (
            "data_crossed",
            "Y ~ 0 + threecats + (0 + threecats | subj)",
            "gaussian",
            pd.DataFrame({"threecats": ["a", "a"], "subj": ["0", "11"]}),
        ),
    ],
)
def test_predict_new_groups_deterministic(data, formula, family, df_new, request, mock_pymc_sample):
    data = request.getfixturevalue(data)
    model = bmb.Model(formula, data, family=family)
    model.build()
    assert_ip_dlogp(model)
    idata = model.fit(chains=2)

    pred1 = model.predict(idata, data=df_new, random_seed=42, inplace=False)
    pred2 = model.predict(idata, data=df_new, random_seed=42, inplace=False)
    pred3 = model.predict(idata, data=df_new, random_seed=123, inplace=False)

    param_name, parameter = next(iter(model.conditional_parameters.items()))
    if parameter.alias:
        param_name = parameter.alias

    # Extract the parameter values
    param1 = pred1.predictions[param_name].values
    param2 = pred2.predictions[param_name].values
    param3 = pred3.predictions[param_name].values

    assert np.allclose(param1, param2), "Predictions with same random_seed should be identical"
    assert not np.allclose(
        param1, param3
    ), "Predictions with different random_seed should be different"


@pytest.mark.parametrize("sparse_dot", [False, True])
def test_predict_new_groups_mixed_known_and_unseen_levels(
    data_sleepstudy, mock_pymc_sample, monkeypatch, sparse_dot
):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    model = bmb.Model("Reaction ~ 1 + Days + (1 + Days | Subject)", data_sleepstudy)
    idata = model.fit(draws=4, chains=2)

    known_data = data_sleepstudy.head(2).reset_index(drop=True)
    mixed_data = pd.concat([known_data, known_data.assign(Subject="unseen")], ignore_index=True)

    known_predictions = model.predict(idata, data=known_data, inplace=False)
    mixed_predictions = model.predict(idata, data=mixed_data, random_seed=42, inplace=False)

    np.testing.assert_allclose(
        known_predictions.predictions["mu"],
        mixed_predictions.predictions["mu"].isel(__obs__=[0, 1]),
    )
    assert mixed_predictions.predictions["mu"].shape == (2, 4, 4)

    # Group effects are omitted entirely, so unseen levels need not be sampled or rejected.
    no_group_predictions = model.predict(
        idata, data=mixed_data, include_group_specific=False, inplace=False
    )
    assert no_group_predictions.predictions["mu"].shape == (2, 4, 4)


@pytest.mark.parametrize("sparse_dot", [False, True])
def test_predict_unknown_groups(data_sleepstudy, mock_pymc_sample, monkeypatch, sparse_dot):
    """Missing factor values donate a fitted group without changing known rows."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    model = bmb.Model("Reaction ~ 1 + Days + (1 + Days | Subject)", data_sleepstudy)
    idata = model.fit(draws=4, chains=2)

    known_data = data_sleepstudy.head(1).reset_index(drop=True)
    prediction_data = pd.concat(
        [known_data, known_data.assign(Subject=None), known_data.assign(Subject=None)],
        ignore_index=True,
    )

    known = model.predict(idata, data=known_data, random_seed=42, inplace=False)
    prediction_1 = model.predict(idata, data=prediction_data, random_seed=42, inplace=False)
    prediction_2 = model.predict(idata, data=prediction_data, random_seed=42, inplace=False)

    np.testing.assert_allclose(
        known.predictions["mu"], prediction_1.predictions["mu"].isel(__obs__=[0])
    )
    np.testing.assert_allclose(prediction_1.predictions["mu"], prediction_2.predictions["mu"])
    if not sparse_dot:
        np.testing.assert_array_equal(
            prediction_1.predictions_constant_data["Subject__idx"], [0, -1, -1]
        )


@pytest.mark.parametrize("sparse_dot", [False, True])
def test_predict_identified_groups_share_effects(
    data_sleepstudy, mock_pymc_sample, monkeypatch, sparse_dot
):
    """Repeated new labels use one population draw per term and factor."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    model = bmb.Model("Reaction ~ 1 + Days + (1 + Days | Subject)", data_sleepstudy)
    idata = model.fit(draws=4, chains=2)
    data = pd.DataFrame(
        {
            "Days": [2, 2, 2, 2],
            "Subject": ["new_a", "new_a", "new_b", "new_b"],
        }
    )

    result = model.predict(idata, data=data, random_seed=42, inplace=False)
    mu = result.predictions["mu"]

    np.testing.assert_allclose(mu.isel(__obs__=[0]), mu.isel(__obs__=[1]))
    np.testing.assert_allclose(mu.isel(__obs__=[2]), mu.isel(__obs__=[3]))
    assert not np.allclose(mu.isel(__obs__=[0]), mu.isel(__obs__=[2]))


@pytest.mark.parametrize("sparse_dot", [False, True])
def test_predict_factor_interaction_groups(mock_pymc_sample, monkeypatch, sparse_dot):
    """Missing and new components use the unknown and identified joint-factor rules."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)
    data = pd.DataFrame(
        {
            "y": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            "a": ["a", "a", "a", "a", "b", "b", "b", "b"],
            "c": ["one", "one", "two", "two", "one", "one", "two", "two"],
        }
    )
    model = bmb.Model("y ~ 1 + (1|a:c)", data)
    idata = model.fit(draws=4, chains=2)
    prediction_data = pd.DataFrame(
        {
            "a": [None, "a", "a", "new_a", "new_a"],
            "c": ["one", None, "new_c", "one", "one"],
        }
    )

    term = next(iter(model.backend.spec.conditional_parameters["mu"].group_specific_terms.values()))
    group_index, _ = term.term.eval_new_data_group_index(prediction_data)
    assert np.all(group_index[:2] == -1)
    assert group_index[2] != group_index[3]
    assert group_index[3] == group_index[4]

    result = model.predict(idata, data=prediction_data, random_seed=42, inplace=False)

    assert result.predictions["mu"].shape == (2, 4, len(prediction_data))
    np.testing.assert_allclose(
        result.predictions["mu"].isel(__obs__=[3]),
        result.predictions["mu"].isel(__obs__=[4]),
    )


def test_predict_new_group_dense_single_term(mock_pymc_sample, monkeypatch):
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", False)
    data = pd.DataFrame({"y": [0.0, 1.0, 2.0, 3.0], "group": ["a", "a", "b", "b"]})
    model = bmb.Model("y ~ 1 + (1 | group)", data)
    idata = model.fit(draws=4, chains=2)

    result = model.predict(idata, data=pd.DataFrame({"group": ["unseen"]}), inplace=False)

    assert result.predictions["mu"].shape == (2, 4, 1)
