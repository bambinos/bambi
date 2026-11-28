from tests.integration.execution.interpret.helpers import summarize_draws
import matplotlib
import numpy as np
import pandas as pd
import pytest
import bambi as bmb
from bambi.interpret.effects import comparisons, predictions, slopes

matplotlib.use("Agg")


class TestNonlinearModels:

    @pytest.mark.parametrize(
        "function, kwargs",
        [
            (predictions, {"conditional": {"x": [0.0, 1.0], "z": [-1.0, 1.0]}}),
            (comparisons, {"contrast": {"x": [0.0, 1.0]}, "conditional": "z"}),
            (slopes, {"wrt": {"x": 1.0}, "conditional": "z", "eps": 1e-6}),
        ],
    )
    def test_effects(self, nonlinear_interpret_fixture, function, kwargs):
        model, idata = nonlinear_interpret_fixture
        posterior = idata.posterior.to_dataset().copy(deep=True)
        for name, value in {"a_Intercept": 1.0, "a_z": 0.4, "b": 2.0}.items():
            posterior[name] = posterior[name] * 0 + value
        idata["posterior"] = posterior

        summary = function(model, idata, **kwargs).summary
        if function is predictions:
            expected = 1.0 + 0.4 * summary.z + 2.0 * np.exp(-summary.x)
            assert len(summary) == 4
        elif function is comparisons:
            expected = 2.0 * (np.exp(-1.0) - 1.0)
        else:
            expected = -2.0 * np.exp(-1.0)
        np.testing.assert_allclose(summary.estimate, expected, rtol=1e-6)
        for column in summary.filter(regex="^(lower_|upper_)"):
            np.testing.assert_allclose(summary[column], expected, rtol=1e-6)

    def test_predictions_with_proportion_response(self, mock_pymc_sample):
        size = 4
        data = pd.DataFrame(
            {
                "distance": [2.0, 3.0, 4.0, 5.0],
                "attempts": [1443, 694, 455, 353],
                "successes": [1346, 577, 337, 208],
                "ball_radius": np.repeat((1.68 / 2) / 12, size),
                "hole_radius": np.repeat((4.25 / 2) / 12, size),
            }
        )
        formula = bmb.Formula(
            "prop(successes, attempts) ~ "
            "2 * normal_cdf("
            "asin((hole_radius - ball_radius) / distance) / sigma_angle"
            ") - 1",
            nlpars=("sigma_angle",),
        )
        model = bmb.Model(
            formula,
            data,
            family="binomial",
            link="identity",
            priors={
                "sigma_angle": bmb.Prior("HalfNormal", sigma=0.5),
            },
        )
        idata = model.fit(draws=4, chains=2)

        result = predictions(model, idata, conditional={"distance": [2.0, 5.0, 10.0]})

        assert result.summary["distance"].tolist() == [2.0, 5.0, 10.0]
        assert result.summary["estimate"].is_monotonic_decreasing


class TestPredictions:
    """
    Tests the 'plot_predictions' function for different combinations of main, group,
    and panel variables.
    """

    def test_binomial_predictions_keep_literal_trials(self, data_beetle, mock_pymc_sample):
        model = bmb.Model("p(y, 62) ~ x", data_beetle, family="binomial")
        idata = model.fit(chains=2)

        result = predictions(model, idata, conditional="x")
        assert "n" not in result.summary

    @pytest.mark.parametrize("average_by", ["am", ["am", "drat"], "all"])
    def test_average_by_summarizes_averaged_draws(self, mtcars_fixture, average_by):
        # The bounds must be computed from the draws averaged within each group,
        # not by averaging the bounds of each row
        # See https://github.com/bambinos/bambi/issues/1004
        model, idata = mtcars_fixture
        conditional = {"hp": [100, 150, 200], "am": [0, 1], "drat": [3, 4]}
        unit = predictions(model, idata, conditional, prob=0.9)
        result = predictions(model, idata, conditional, average_by=average_by, prob=0.9)

        mu = unit.draws.predictions["mu"]
        by = [] if average_by == "all" else np.atleast_1d(average_by).tolist()
        for _, row in result.summary.iterrows():
            mask = (unit.summary[by] == row[by]).all(axis=1)
            expected = summarize_draws(mu.isel(__obs__=np.flatnonzero(mask)).mean("__obs__"), 0.9)
            observed = row[["estimate", "lower_5.0%", "upper_95.0%"]].astype(float)
            np.testing.assert_allclose(observed, expected)

    def test_categorical_response_summary_keeps_all_categories(self, food_choice):
        model, idata = food_choice

        result = predictions(model, idata, conditional={"length": [30.0, 50.0, 70.0]})
        summary = result.summary

        assert len(summary) == 9
        assert (summary.groupby("length")["choice_dim"].nunique() == 3).all()
        np.testing.assert_allclose(summary.groupby("length")["estimate"].sum(), 1)
