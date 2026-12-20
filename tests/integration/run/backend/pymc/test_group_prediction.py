"""Integration tests for predictions in models with group-specific effects."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.special import softmax

import bambi as bmb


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

    @pytest.mark.parametrize(
        ("aliases", "term"),
        [({}, "1|g"), ({"1|g": "group_effect", "sigma": "group_sd"}, "group_effect")],
    )
    def test_location(self, data, new_data, mock_pymc_sample, aliases, term):
        """Predictions follow shifts in the posterior location, including aliased terms."""
        prior = bmb.Prior(
            "Normal",
            mu=bmb.Prior("Normal", mu=2, sigma=1),
            sigma=bmb.Prior("HalfNormal", sigma=1),
        )
        model = bmb.Model("y ~ 0 + (1|g)", data, noncentered=False, priors={"1|g": prior})
        if aliases:
            model.set_alias(aliases)
        idata = model.fit(draws=10, chains=2, random_seed=12)
        changed = idata.copy(deep=True)
        changed.posterior[term] += 3
        changed.posterior[f"{term}_mu"] += 3

        before = model.predict(idata, data=new_data, random_seed=1, inplace=False)
        after = model.predict(changed, data=new_data, random_seed=1, inplace=False)

        before_mu = before.predictions["mu"].values
        after_mu = after.predictions["mu"].values

        assert before_mu.shape == after_mu.shape == (2, 10, 4)
        np.testing.assert_allclose(after_mu - before_mu, 3, atol=1e-8, rtol=0)

    @pytest.mark.parametrize(
        ("location", "noncentered"),
        [
            (bmb.Prior("Normal", mu=2, sigma=1), False),
            (np.array([-10.0, 0.0, 10.0]), False),
            (np.array([-10.0, 0.0, 10.0]), True),
        ],
        ids=["shared", "by-group", "by-group-noncentered"],
    )
    def test_scale(self, data, mock_pymc_sample, location, noncentered):
        """New groups scale around the shared posterior mean or zero for group-specific means."""
        prior = bmb.Prior("Normal", mu=location, sigma=bmb.Prior("HalfNormal", sigma=1))
        model = bmb.Model("y ~ 0 + (1|g)", data, noncentered=noncentered, priors={"1|g": prior})
        idata = model.fit(draws=10, chains=2, random_seed=12)
        # Three new groups match the fitted group count, so a wrong mean could broadcast silently.
        new = pd.DataFrame({"g": ["a", "d", "e", "f", "d"]})
        mu = idata.posterior["1|g_mu"].values[..., None] if isinstance(location, bmb.Prior) else 0
        changed = idata.copy(deep=True)
        changed.posterior["1|g_sigma"] *= 2

        before = (
            model.predict(idata, data=new, random_seed=3, inplace=False).predictions["mu"].values
        )
        after = (
            model.predict(changed, data=new, random_seed=3, inplace=False).predictions["mu"].values
        )

        assert before.shape == after.shape == (2, 10, 5)
        np.testing.assert_allclose(before[..., 0], idata.posterior["1|g"].sel(g_dim="a"))
        np.testing.assert_allclose(after[..., 0], before[..., 0], atol=1e-8, rtol=0)
        np.testing.assert_allclose(
            after[..., 1:] - mu, 2 * (before[..., 1:] - mu), atol=1e-8, rtol=0
        )
        np.testing.assert_array_equal(before[..., 1], before[..., -1])
        assert not np.allclose(before[..., 1], before[..., 2])

    def test_scale_by_predictor_level(self, group_data, mock_pymc_sample):
        """New groups use the posterior HalfStudentT scale for each predictor level."""
        prior = bmb.Prior("HalfStudentT", nu=4, sigma=bmb.Prior("HalfNormal", sigma=1))
        model = bmb.Model("z ~ 0 + (0 + d|g)", group_data, priors={"d|g": prior}, noncentered=False)
        idata = model.fit(draws=8, chains=2, random_seed=12)
        changed = idata.copy(deep=True)
        changed.posterior["d|g_sigma"] *= [2, 3]
        new = pd.DataFrame({"g": ["new", "new"], "d": ["u", "v"]})

        before = model.predict(idata, data=new, random_seed=3, inplace=False)
        after = model.predict(changed, data=new, random_seed=3, inplace=False)

        np.testing.assert_allclose(after.predictions["mu"], before.predictions["mu"] * [2, 3])

    def test_slope_with_repeated_new_labels(self, data, new_data, mock_pymc_sample):
        """Test new-group slopes respect predictor values and share draws for repeated labels."""
        prior = bmb.Prior(
            "Normal",
            mu=bmb.Prior("Normal", mu=2, sigma=1),
            sigma=bmb.Prior("HalfNormal", sigma=1),
        )
        model = bmb.Model("y ~ 0 + (0 + x|g)", data, noncentered=False, priors={"x|g": prior})
        idata = model.fit(draws=10, chains=2, random_seed=12)
        changed = idata.copy(deep=True)
        changed.posterior["x|g"] += 3
        changed.posterior["x|g_mu"] += 3

        before = model.predict(idata, data=new_data, random_seed=5, inplace=False)
        after = model.predict(changed, data=new_data, random_seed=5, inplace=False)

        before_mu = before.predictions["mu"].values
        after_mu = after.predictions["mu"].values
        expected = 3 * new_data["x"].values

        assert before_mu.shape == after_mu.shape == (2, 10, 4)
        np.testing.assert_allclose(
            after_mu - before_mu, np.broadcast_to(expected, before_mu.shape), atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(before_mu[..., 1] / 2, before_mu[..., 2] / 3, atol=1e-8, rtol=0)

    def test_fixed_scales_by_group(self, data, mock_pymc_sample):
        """A scale for each fitted group supplies no scale for new groups."""
        prior = bmb.Prior(
            "Normal", mu=bmb.Prior("Normal", mu=0, sigma=1), sigma=np.array([1.0, 2.0, 3.0])
        )
        model = bmb.Model("y ~ 0 + (1|g)", data, priors={"1|g": prior})
        idata = model.fit(draws=8, chains=1, random_seed=12)
        new = pd.DataFrame({"g": ["d", "e", "f"]})

        with pytest.raises(ValueError, match=r"1\|g.*varies by group"):
            model.predict(idata, data=new, random_seed=45, inplace=False)

    @pytest.mark.parametrize(
        "mu, expected",
        [
            ([2, -4], [2, -4, -4, 2]),
            ([[2, -4]], [2, -4, -4, 2]),
            ([[2], [-4]], [0, 0, 0, 0]),
        ],
    )
    def test_location_by_level_or_group(self, group_data, mock_pymc_sample, mu, expected):
        """New groups retain locations by predictor level and replace group locations with zero."""
        prior = bmb.Prior("Normal", mu=np.array(mu), sigma=bmb.Prior("HalfNormal", sigma=1))
        model = bmb.Model("z ~ 0 + (0 + d|g)", group_data, priors={"d|g": prior})
        idata = model.fit(draws=8, chains=1, random_seed=12)
        new = pd.DataFrame({"g": ["x", "x", "y", "z"], "d": ["u", "v", "v", "u"]})
        changed = idata.copy(deep=True)
        changed.posterior["d|g_sigma"] *= 2

        first = model.predict(idata, data=new, random_seed=45, inplace=False).predictions["mu"]
        second = model.predict(changed, data=new, random_seed=45, inplace=False).predictions["mu"]

        np.testing.assert_allclose(second - expected, 2 * (first - expected))

    def test_crossed_group_locations_by_contrast(self, group_data, mock_pymc_sample):
        """Resizing crossed factors keeps locations on logits when predictor levels tie."""
        data = group_data.assign(y=pd.Categorical(["a", "b", "c"] * 4))
        location = np.array([2.0, -4.0])
        prior = bmb.Prior("Normal", mu=location, sigma=bmb.Prior("HalfNormal", sigma=1))
        model = bmb.Model(
            "y ~ 0 + (0 + d|c:g)", data, family="categorical", priors={"d|c:g": prior}
        )
        idata = model.fit(draws=8, chains=1, random_seed=12)
        new = data.iloc[:4].assign(c="new")
        changed = idata.copy(deep=True)
        changed.posterior["d|c:g_sigma"] *= 2

        first = model.predict(idata, data=new, random_seed=45, inplace=False).predictions["p"]
        second = model.predict(changed, data=new, random_seed=45, inplace=False).predictions["p"]

        before = np.log(first.values[..., 1:] / first.values[..., :1])
        after = np.log(second.values[..., 1:] / second.values[..., :1])
        np.testing.assert_allclose(after - location, 2 * (before - location))

    def test_categorical_log_odds(self, data, new_data, mock_pymc_sample):
        """Test categorical new-group log odds shift with posterior group-level location."""
        prior = bmb.Prior(
            "Normal",
            mu=bmb.Prior("Normal", mu=2, sigma=1),
            sigma=bmb.Prior("HalfNormal", sigma=1),
        )
        data = data.assign(y=pd.Categorical(["a", "b", "c"] * 3))
        model = bmb.Model(
            "y ~ 0 + (1|g)", data, family="categorical", noncentered=False, priors={"1|g": prior}
        )
        idata = model.fit(draws=10, chains=2, random_seed=12)
        changed = idata.copy(deep=True)
        changed.posterior["1|g"] += 3
        changed.posterior["1|g_mu"] += 3

        before = model.predict(idata, data=new_data, random_seed=9, inplace=False)
        after = model.predict(changed, data=new_data, random_seed=9, inplace=False)

        before_p = before.predictions["p"].values
        after_p = after.predictions["p"].values
        delta = np.log(after_p[..., 1:] / after_p[..., :1]) - np.log(
            before_p[..., 1:] / before_p[..., :1]
        )

        assert before_p.shape == after_p.shape == (2, 10, 4, 3)
        np.testing.assert_allclose(delta, 3, atol=1e-8, rtol=0)


@pytest.mark.parametrize("noncentered", [True, False])
@pytest.mark.parametrize("sparse_dot", [False, True])
def test_predict_without_group_specific_effects(
    mock_pymc_sample, monkeypatch, noncentered, sparse_dot
):
    """Test excluding group-specific effects produces constant predictions."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)

    data = pd.DataFrame(
        {
            "y": [0.1, -0.1, 0.2, -0.2],
            "group": ["a", "b", "a", "b"],
        }
    )
    model = bmb.Model("y ~ 1 + (1|group)", data, noncentered=noncentered)
    idata = model.fit(draws=21, chains=2)

    coefficients = idata.posterior["1|group"].copy(deep=True)

    included = model.predict(idata, data=data, inplace=False)
    excluded = model.predict(idata, data=data, include_group_specific=False, inplace=False)
    excluded_in_sample = model.predict(idata, include_group_specific=False, inplace=False)

    included_mu = included.predictions["mu"].values
    excluded_mu = excluded.predictions["mu"].values
    excluded_in_sample_mu = excluded_in_sample.posterior["mu"].values

    # Group-specific effects produce different predictions across groups.
    assert not np.allclose(included_mu, included_mu[..., :1])

    # Excluding group-specific effects produces constant predictions.
    np.testing.assert_allclose(excluded_mu - excluded_mu[..., :1], 0)
    np.testing.assert_allclose(excluded_in_sample_mu - excluded_in_sample_mu[..., :1], 0)

    # Inplace out-of-sample predictions match their non-inplace counterpart.
    model.predict(idata, data=data, include_group_specific=False)
    xr.testing.assert_equal(idata.predictions["mu"], excluded.predictions["mu"])

    # Predictions do not modify the original group-specific coefficients.
    xr.testing.assert_equal(idata.posterior["1|group"], coefficients)


def test_in_sample_prediction_replaces_existing_predictions():
    """Test repeated in-sample predictions replace mu without modifying coefficients."""
    data = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0],
            "group": ["a", "b", "a", "b"],
        }
    )
    model = bmb.Model(
        "y ~ 1 + (1 | group)",
        data,
        noncentered=False,
        priors={"sigma": 1},
    )
    model.build()

    posterior = xr.Dataset(
        {
            "Intercept": (("chain", "draw"), [[2.0]]),
            "1|group_sigma": (("chain", "draw"), [[1.0]]),
            "1|group": (("chain", "draw", "group_dim"), [[[3.0, -1.0]]]),
        },
        coords={"chain": [0], "draw": [1], "group_dim": ["a", "b"]},
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})

    # Predictions include the group-specific intercepts.
    model.predict(idata)
    np.testing.assert_allclose(idata.posterior["mu"], [[[5.0, 1.0, 5.0, 1.0]]])

    # Non-inplace predictions exclude group-specific effects and preserve idata.
    population = model.predict(idata, include_group_specific=False, inplace=False)
    np.testing.assert_allclose(population.posterior["mu"], [[[2.0, 2.0, 2.0, 2.0]]])
    np.testing.assert_allclose(idata.posterior["mu"], [[[5.0, 1.0, 5.0, 1.0]]])

    # Inplace predictions replace the existing mu.
    model.predict(idata, include_group_specific=False)
    xr.testing.assert_identical(idata.posterior["mu"], population.posterior["mu"])

    # Group-specific effects can be included again without modifying coefficients.
    model.predict(idata)
    np.testing.assert_allclose(idata.posterior["mu"], [[[5.0, 1.0, 5.0, 1.0]]])
    xr.testing.assert_identical(idata.posterior["1|group"], posterior["1|group"])


@pytest.mark.parametrize("sparse_dot", [False, True])
def test_predict_new_groups_mixed_known_and_unseen_levels(
    sleepstudy, mock_pymc_sample, monkeypatch, sparse_dot
):
    """Test predictions handle mixed known and unseen groups consistently."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)

    model = bmb.Model("Reaction ~ 1 + Days + (1 + Days | Subject)", sleepstudy)
    idata = model.fit(draws=7, chains=2)

    # Select observations from two different known subjects.
    known_data = sleepstudy.groupby("Subject", observed=True).head(1).head(2).reset_index(drop=True)
    mixed_data = pd.concat(
        [known_data, known_data.assign(Subject="unseen")],
        ignore_index=True,
    )

    known_predictions = model.predict(idata, data=known_data, inplace=False)
    mixed_predictions = model.predict(idata, data=mixed_data, random_seed=123, inplace=False)
    repeated = model.predict(idata, data=mixed_data, random_seed=123, inplace=False)

    # Predictions for unseen groups are reproducible with a fixed seed.
    xr.testing.assert_identical(repeated.predictions["mu"], mixed_predictions.predictions["mu"])

    # Predictions for known groups are unaffected by the presence of unseen groups.
    np.testing.assert_allclose(
        known_predictions.predictions["mu"],
        mixed_predictions.predictions["mu"].isel(__obs__=[0, 1]),
    )

    assert mixed_predictions.predictions["mu"].shape == (2, 7, 4)

    # Unseen groups do not require sampling when group-specific effects are excluded.
    no_group_predictions = model.predict(
        idata,
        data=mixed_data,
        include_group_specific=False,
        inplace=False,
    )
    assert no_group_predictions.predictions["mu"].shape == (2, 7, 4)


@pytest.mark.parametrize("sparse_dot", [False, True])
def test_predict_factor_interaction_groups(mock_pymc_sample, monkeypatch, sparse_dot):
    """Test predictions handle missing and unseen levels in group-factor interactions."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse_dot)

    data = pd.DataFrame(
        {
            "y": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            "a": ["a", "a", "a", "a", "b", "b", "b", "b"],
            "c": ["one", "one", "two", "two", "one", "one", "two", "two"],
        }
    )
    model = bmb.Model("y ~ 1 + (1|a:c)", data)
    idata = model.fit(draws=7, chains=2)

    prediction_data = pd.DataFrame(
        {
            "a": [None, "a", "a", "new_a", "new_a"],
            "c": ["one", None, "new_c", "one", "one"],
        }
    )

    term = next(iter(model.backend.spec.conditional_parameters["mu"].group_specific_terms.values()))
    group_index, _ = term.term.eval_new_data_group_index(prediction_data)
    result = model.predict(idata, data=prediction_data, random_seed=53, inplace=False)

    # Missing components map to unknown groups.
    np.testing.assert_array_equal(group_index[:2], [-1, -1])

    # Distinct unseen combinations receive different group indices.
    assert group_index[2] != group_index[3]

    # Repeated unseen combinations share the same group index.
    assert group_index[3] == group_index[4]

    # Predictions have the expected dimensions.
    assert result.predictions["mu"].shape == (2, 7, len(prediction_data))

    # Repeated unseen combinations share the same sampled group effect.
    np.testing.assert_allclose(
        result.predictions["mu"].isel(__obs__=[3]),
        result.predictions["mu"].isel(__obs__=[4]),
    )


def test_dense_and_sparse_groups_agree_out_of_sample(sleepstudy, monkeypatch):
    """Test dense and sparse group-specific designs produce identical predictions."""
    formula = "Reaction ~ Days + (1 + Days | Subject)"

    monkeypatch.setattr(bmb.config, "SPARSE_DOT", False)
    dense = bmb.Model(formula, sleepstudy, center_predictors=False)
    dense.build()

    prior = dense.prior_predictive(draws=4, random_seed=42)
    idata = xr.DataTree.from_dict({"posterior": prior["prior"].dataset})

    monkeypatch.setattr(bmb.config, "SPARSE_DOT", True)
    sparse = bmb.Model(formula, sleepstudy, center_predictors=False)
    sparse.build()

    # Predict on multiple observations from every subject.
    new_data = sleepstudy.query("Days >= 5").copy()
    new_data["Reaction"] += 10

    # Compute predictions and log-likelihoods using dense matrices.
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", False)
    dense_prediction = dense.predict(idata, data=new_data, inplace=False)
    dense_logp = dense.compute_log_likelihood(idata, data=new_data, inplace=False)

    # Compute predictions and log-likelihoods using sparse matrices.
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", True)
    sparse_prediction = sparse.predict(idata, data=new_data, inplace=False)
    sparse_logp = sparse.compute_log_likelihood(idata, data=new_data, inplace=False)

    # Dense and sparse representations produce equivalent predictions.
    np.testing.assert_allclose(
        dense_prediction.predictions["mu"],
        sparse_prediction.predictions["mu"],
    )

    # Dense and sparse representations produce equivalent log-likelihoods.
    np.testing.assert_allclose(
        dense_logp.log_likelihood["Reaction"],
        sparse_logp.log_likelihood["Reaction"],
    )


def test_sparse_categorical_prediction_uses_fitted_donors_for_missing_groups(monkeypatch):
    """Test missing groups reuse fitted categorical effects in sparse predictions."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", True)

    groups = ["first", "second", "third", "fourth"]
    data = pd.DataFrame(
        {
            "y": ["a", "b", "c"] * 8,
            "g": pd.Categorical(np.repeat(groups, 6), categories=groups, ordered=True),
        }
    )

    model = bmb.Model("y ~ 0 + (1 | g)", data, family="categorical", noncentered=False)
    model.build()

    effects = np.array(
        [
            [0.7, -0.3],
            [-0.4, 1.2],
            [1.5, 0.2],
            [-1.0, 0.8],
        ]
    )

    posterior = xr.Dataset(
        {
            "1|g": (("chain", "draw", "g_dim", "y_dim_reduced"), [[effects]]),
            "1|g_sigma": (("chain", "draw", "y_dim_reduced"), [[[1.0, 1.0]]]),
        },
        coords={
            "g_dim": groups,
            "y_dim_reduced": ["b", "c"],
        },
    )
    idata = xr.DataTree.from_dict({"posterior": posterior})

    new_data = pd.DataFrame({"g": ["second", None, "first", "fourth", "third"]})

    result = model.predict(idata, data=new_data, inplace=False, random_seed=42)

    expected = softmax(np.column_stack([np.zeros(len(groups)), effects]), axis=-1)
    probabilities = result.predictions["p"].isel(chain=0, draw=0).to_numpy()

    # Known groups retain their fitted category probabilities.
    np.testing.assert_allclose(
        probabilities[[0, 2, 3, 4]],
        expected[[1, 0, 3, 2]],
    )

    # Missing groups reuse the effects of one of the fitted groups.
    assert np.isclose(probabilities[1], expected).all(axis=1).any()


@pytest.mark.parametrize("factor", ["g", "g:h"])
@pytest.mark.parametrize("use_block", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
def test_missing_groups_with_interaction(group_data, monkeypatch, factor, use_block, sparse):
    """Missing groups use the donor's coefficient for the observed interaction levels."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse)
    data = group_data.assign(h=group_data.d)
    priors = {bmb.Block("group_specific"): bmb.R2D2M2()} if use_block else None
    model = bmb.Model(f"z ~ 0 + (0 + c:d|{factor})", data, priors=priors)
    model.build()
    draws = model.prior_predictive(draws=8, random_seed=12)["prior"].dataset
    # Give every possible donor the same distinct value for each interaction cell.
    draws[f"c:d|{factor}"].values[:] = [[1, 2], [3, 4], [5, 6]]
    idata = xr.DataTree.from_dict({"posterior": draws})
    new = data.iloc[::2].assign(g=[None, None, "a", None, "new", None])

    pred = model.predict(idata, data=new, random_seed=45, inplace=False).predictions["mu"]

    expected = np.broadcast_to([1, 2, 3, 4, 6], (1, 8, 5))
    np.testing.assert_allclose(pred.values[..., [0, 1, 2, 3, 5]], expected)
    assert np.isfinite(pred.values[..., 4]).all()


@pytest.mark.parametrize("sparse", [False, True])
def test_missing_groups_with_interaction_and_categorical_response(group_data, monkeypatch, sparse):
    """Summing over interaction levels preserves the category logits for each donor."""
    monkeypatch.setattr(bmb.config, "SPARSE_DOT", sparse)
    data = group_data.assign(y=["a", "b", "c"] * 4)
    model = bmb.Model("y ~ 0 + (0 + c:d|g)", data, family="categorical")
    model.build()
    draws = model.prior_predictive(draws=4, random_seed=12)["prior"].dataset
    logits = np.arange(12).reshape(6, 2) / 4
    draws["c:d|g"].values[:] = logits.reshape(3, 2, 2)
    idata = xr.DataTree.from_dict({"posterior": draws})
    new = data.iloc[::2].assign(g=None)

    pred = model.predict(idata, data=new, random_seed=45, inplace=False).predictions["p"]

    expected = softmax(np.column_stack([np.zeros(6), logits]), axis=-1)
    np.testing.assert_allclose(pred.values, np.broadcast_to(expected, (1, 4, 6, 3)))
