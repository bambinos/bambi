import numpy as np
import pytest
from matplotlib.figure import Figure

from bambi.interpret import comparisons, plot_comparisons, predictions
from tests.subpackages.interpret.integration.helpers import summarize_draws


class TestComparisons:

    def test_empirical_data_weights_and_estimate_draws(self, mtcars_fixture):
        """Expose weighted empirical contrast draws alongside their summary."""
        model, idata = mtcars_fixture
        data = model.data.iloc[:8].copy()
        weights = np.arange(1, 9)

        result = comparisons(
            model,
            idata,
            {"am": [0, 1]},
            data=data,
            average_by="all",
            weights=weights,
        )

        estimates = result.draws["estimates"]["estimate"]
        assert estimates.sizes["comparison"] == 1
        assert estimates.sizes["__obs__"] == 1
        np.testing.assert_allclose(
            result.summary["estimate"], estimates.mean(("chain", "draw")).values.ravel()
        )

    def test_weights_reject_conditional_grid(self, mtcars_fixture):
        """Reject empirical weights when comparisons use a conditional grid."""
        model, idata = mtcars_fixture

        with pytest.raises(
            ValueError, match=r"weights can only be used when conditional is None\."
        ):
            comparisons(
                model,
                idata,
                contrast={"hp": [100, 150]},
                conditional={"am": [0, 1]},
                average_by="all",
                weights=np.ones(len(model.data)),
            )

    def test_categorical_response_multiple_comparison_summary(self, food_choice):
        """Keep all three response categories for every pairwise contrast and sex."""
        model, idata = food_choice

        result = comparisons(
            model,
            idata,
            contrast={"length": [30.0, 50.0, 70.0]},
            conditional={"sex": ["male", "female"]},
        )
        summary = result.summary

        assert len(summary) == 18
        assert (summary.groupby(["sex", "value"])["choice_dim"].size() == 3).all()
        assert (summary.groupby(["sex", "value"])["choice_dim"].nunique() == 3).all()

    def test_average_by_summarizes_averaged_draws(self, mtcars_fixture):
        """Compute group means and intervals from draw-level contrasts."""
        model, idata = mtcars_fixture
        conditional = {"am": [0, 1], "drat": [3, 4]}
        low = predictions(model, idata, {"hp": [100], **conditional})
        high = predictions(model, idata, {"hp": [150], **conditional})
        diff = high.draws.predictions["mu"] - low.draws.predictions["mu"]

        result = comparisons(
            model, idata, {"hp": [100, 150]}, conditional, average_by="am", prob=0.9
        )
        assert len(result.summary) == 2
        for _, row in result.summary.iterrows():
            mask = low.summary["am"] == row["am"]
            expected = summarize_draws(diff.isel(__obs__=np.flatnonzero(mask)).mean("__obs__"), 0.9)
            observed = row[["estimate", "lower_5.0%", "upper_95.0%"]].astype(float)
            np.testing.assert_allclose(observed, expected)


class TestPlotComparisons:

    @pytest.mark.parametrize(
        "contrast, conditional",
        [("hp", "am"), ("am", "hp")],  # numeric & categorical  # categorical & numeric
    )
    def test_basic(self, mtcars_fixture, contrast, conditional):
        """Render contrasts with either a numeric or categorical conditioning variable."""
        model, idata = mtcars_fixture
        result = plot_comparisons(model, idata, contrast, conditional)
        assert isinstance(result, Figure)

    @pytest.mark.parametrize(
        "contrast, conditional",
        [
            ("hp", ["am", "drat"]),  # numeric & [categorical, numeric]
            ("hp", ["drat", "am"]),  # numeric & [numeric, categorical]
        ],
    )
    def test_with_groups(self, mtcars_fixture, contrast, conditional):
        """Use the first covariate on the axis and the second for grouping."""
        model, idata = mtcars_fixture
        result = plot_comparisons(model, idata, contrast, conditional)
        assert result.axes[0].get_xlabel() == conditional[0]
        assert result.legends[0].get_title().get_text() == conditional[1]

    @pytest.mark.parametrize(
        "conditional",
        [["am", "drat", "gear"], ["drat", "am", "gear"], ["drat", "gear", "am"]],
    )
    def test_with_group_and_panel(self, mtcars_fixture, conditional):
        """Render groups within a separate panel for each value of the third covariate."""
        model, idata = mtcars_fixture
        result = plot_comparisons(model, idata, "hp", conditional)
        assert result.axes[0].get_xlabel() == conditional[0]
        assert result.legends[0].get_title().get_text() == conditional[1]
        assert len(result.axes) == model.data[conditional[2]].nunique()

    @pytest.mark.parametrize(
        "contrast, conditional",
        [
            ({"hp": [110, 175]}, ["am", "drat"]),  # user provided values
            (
                {"hp": [110, 175]},
                {"am": [0, 1], "drat": [3, 4, 5]},
            ),  # user provided values
        ],
    )
    def test_with_user_values(self, mtcars_fixture, contrast, conditional):
        """Accept an explicit grid of covariate values."""
        model, idata = mtcars_fixture
        result = plot_comparisons(model, idata, contrast, conditional)
        assert isinstance(result, Figure)

    @pytest.mark.parametrize(
        "contrast, conditional, subplot_kwargs",
        [("drat", ["hp", "am"], {"main": "hp", "group": "am", "panel": "am"})],
    )
    def test_subplot_kwargs(self, mtcars_fixture, contrast, conditional, subplot_kwargs):
        """Allow explicit assignment of position, group, and panel variables."""
        model, idata = mtcars_fixture
        result = plot_comparisons(
            model, idata, contrast, conditional, subplot_kwargs=subplot_kwargs
        )
        assert isinstance(result, Figure)

    @pytest.mark.parametrize(
        "contrast, conditional, transforms",
        [
            ("drat", ["hp", "am"], {"hp": np.log}),  # transform main numeric
            ("drat", ["hp", "am"], {"mpg": np.log}),  # transform response
        ],
    )
    def test_transforms(self, mtcars_fixture, contrast, conditional, transforms):
        """Render effects with transformations of the predictor or response."""
        model, idata = mtcars_fixture
        result = plot_comparisons(model, idata, contrast, conditional, transforms=transforms)
        assert isinstance(result, Figure)

    @pytest.mark.parametrize("average_by", ["am", "drat", ["am", "drat"]])
    def test_average_by(self, mtcars_fixture, average_by):
        """Plot grouped averages over observed rows or over a prediction grid."""
        model, idata = mtcars_fixture

        # grid of values with average_by
        result = plot_comparisons(model, idata, "hp", ["am", "drat"], average_by)
        assert isinstance(result, Figure)

        # unit level with average by
        result = plot_comparisons(model, idata, "hp", None, average_by)
        assert isinstance(result, Figure)

    def test_group_effects(self, sleep_study):
        """Render group-specific effects from a hierarchical model."""
        model, idata = sleep_study

        result = plot_comparisons(model, idata, "Days", "Subject")
        assert isinstance(result, Figure)
        # user passed values seen in observed data
        result = plot_comparisons(
            model,
            idata,
            contrast={"Days": [2, 4]},
            conditional={"Subject": [308, 335, 352, 372]},
        )
        assert isinstance(result, Figure)

    @pytest.mark.parametrize(
        "contrast, conditional",
        [
            ("sex", "length"),
            ("length", "sex"),
        ],  # Categorical & numeric  # Numeric & categorical
    )
    def test_categorical_response(self, food_choice, contrast, conditional):
        """Render category-specific effects for a categorical response."""
        model, idata = food_choice
        result = plot_comparisons(model, idata, contrast, conditional)
        assert isinstance(result, Figure)

    @pytest.mark.parametrize(
        "comparison, expected",
        [
            ("ratio", [1.4, 1.5]),
            ("lift", [0.4, 0.5]),
            (lambda reference, contrast: contrast - 2 * reference, [-3.0, -2.0]),
        ],
        ids=["ratio", "lift", "callable"],
    )
    def test_comparison_types(self, nonlinear_interpret_fixture, comparison, expected):
        """Plot the requested contrast at each point of the prediction grid."""
        model, idata = nonlinear_interpret_fixture
        x = [0.0, np.log(2.0)]

        figure = plot_comparisons(
            model, idata, {"z": [5.0, 10.0]}, {"x": x}, comparison=comparison, prob=None
        )

        # The reference means are 5 and 4, and both increase by 2 at z=10.
        (line,) = figure.axes[0].lines
        np.testing.assert_allclose(line.get_xdata(), x)
        np.testing.assert_allclose(line.get_ydata(), expected)

    def test_target_response(self, mtcars_fixture):
        """Render effects for posterior predictive response draws."""
        model, idata = mtcars_fixture
        result = plot_comparisons(model, idata, "hp", "am", target="mpg")
        assert isinstance(result, Figure)

    def test_integer_contrast(self, integer_data_fixture):
        """Construct the default contrast for an integer predictor."""
        model, idata = integer_data_fixture
        result = plot_comparisons(model, idata, "x_int", "x_float")
        assert isinstance(result, Figure)
