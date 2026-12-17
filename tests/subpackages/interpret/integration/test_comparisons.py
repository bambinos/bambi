import numpy as np
import pytest
from matplotlib.figure import Figure

from bambi.interpret import comparisons, plot_comparisons, predictions
from tests.subpackages.interpret.integration.helpers import summarize_draws


@pytest.mark.parametrize("function", [comparisons, plot_comparisons])
def test_deprecated_contrast(function, mtcars_fixture):
    """Accept the former keyword with one warning and require an unambiguous variable."""
    model, idata = mtcars_fixture

    with pytest.warns(FutureWarning, match="contrast.*wrt") as caught:
        function(model, idata, contrast="hp", conditional="am")
    assert len(caught) == 1
    assert caught[0].filename == __file__
    with pytest.raises(TypeError, match="both"):
        function(model, idata, wrt="hp", contrast="hp")
    with pytest.raises(TypeError, match="required argument 'wrt'"):
        function(model, idata)


class TestComparisons:

    @pytest.mark.parametrize(
        "operation, mean_comparison, comparison_of_means",
        [
            ("diff", 0.3, 0.3),
            ("ratio", 2.05, 13 / 7),
            ("lift", 1.05, 6 / 7),
            ("odds_ratio", 4, 169 / 49),
            (lambda a, b: (b / (1 - b)) / (a / (1 - a)), 4, 169 / 49),
        ],
        ids=["diff", "ratio", "lift", "odds_ratio", "custom"],
    )
    def test_average_first(
        self, cancellation_model, operation, mean_comparison, comparison_of_means
    ):
        """Compare the two orders on the same customers under each plan."""
        model, idata = cancellation_model
        kwargs = dict(wrt={"plan": ["A", "B"]}, comparison=operation, average_by="all")

        default = comparisons(model, idata, **kwargs)
        first = comparisons(model, idata, **kwargs, average_first=True)

        assert default.summary.estimate.item() == pytest.approx(mean_comparison)
        assert first.summary.estimate.item() == pytest.approx(comparison_of_means)

    @pytest.mark.parametrize("operation", ["ratio", "odds_ratio"])
    def test_reverse_reference(self, cancellation_model, operation):
        """Reverse the ratio of averages while keeping cancellation as the event."""
        model, idata = cancellation_model
        kwargs = dict(comparison=operation, average_by="all", average_first=True)

        forward = comparisons(model, idata, {"plan": ["A", "B"]}, **kwargs)
        reverse = comparisons(model, idata, {"plan": ["B", "A"]}, **kwargs)

        assert reverse.summary.estimate.item() == pytest.approx(1 / forward.summary.estimate.item())

    def test_link_requires_average_first(self, cancellation_model):
        """Keep the parameter link from being applied to individual comparisons."""
        model, idata = cancellation_model

        with pytest.raises(ValueError, match="average_first=True"):
            comparisons(model, idata, "plan", target="p", average_by="all", average_scale="link")

    def test_link_requires_parameter(self, cancellation_model):
        """Reject a link on the response mean when comparing averages."""
        model, idata = cancellation_model

        with pytest.raises(ValueError, match="parameter with a link"):
            comparisons(
                model, idata, "plan", average_by="all", average_first=True, average_scale="link"
            )

    def test_average_first_requires_groups(self, mtcars_fixture):
        """Require the user to choose the rows to average."""
        model, idata = mtcars_fixture

        with pytest.raises(ValueError, match='average_by="all"'):
            comparisons(model, idata, "hp", average_first=True)

    def test_transform_comparison(self, cancellation_model):
        """Apply the log to individual ratios or to the ratio of the means."""
        model, idata = cancellation_model
        kwargs = dict(
            wrt="plan", comparison="ratio", average_by="all", transforms={"cancel": np.log}
        )

        default = comparisons(model, idata, **kwargs)
        first = comparisons(model, idata, **kwargs, average_first=True)

        assert default.summary.estimate.iloc[0] == pytest.approx(np.log(2))
        assert first.summary.estimate.iloc[0] == pytest.approx(np.log(13 / 7))

    @pytest.mark.parametrize("average_first", [False, True])
    def test_grouped_pairs(self, cancellation_model, average_first):
        """Pair interleaved customers by position and summarize each region within draws."""
        model, idata = cancellation_model
        idata.posterior["region"].values[...] = 0.5
        idata.posterior["x"].values[...] = np.linspace(-1, 2, 20).reshape(2, 10)
        wrt = {"plan": ["C", "A", "B"]}

        result = comparisons(
            model,
            idata,
            wrt,
            comparison="ratio",
            average_by="region",
            average_first=average_first,
            prob=0.9,
        )

        assert result.summary.value.tolist() == ["C_vs_A"] * 2 + ["C_vs_B"] * 2 + ["A_vs_B"] * 2
        assert result.summary.region.tolist() == ["north", "south"] * 3
        draws = result.draws.moments["mean"]
        for _, row in result.summary.iterrows():
            reference, alternative = row.value.split("_vs_")
            region = result.draws.data["region"] == row.region
            plan = result.draws.data["plan"]
            a = draws.isel(__obs__=region & (plan == reference)).assign_coords(__obs__=[0, 1])
            b = draws.isel(__obs__=region & (plan == alternative)).assign_coords(__obs__=[0, 1])
            if average_first:
                ratio = b.mean("__obs__") / a.mean("__obs__")
            else:
                ratio = (b / a).mean("__obs__")
            expected = summarize_draws(ratio, 0.9)
            observed = row[["estimate", "lower_5.0%", "upper_95.0%"]].astype(float)
            np.testing.assert_allclose(observed, expected)

    @pytest.mark.parametrize("average_first", [False, True])
    def test_categorical_response_grouped_pairs(self, food_choice, average_first):
        """Keep the response dimension and grouping columns for each averaged pair."""
        model, idata = food_choice

        summary = comparisons(
            model,
            idata,
            {"length": [30, 50, 70]},
            target="p",
            average_by="sex",
            average_first=average_first,
            prob=None,
        ).summary

        assert summary.columns.tolist() == [
            "term",
            "estimate_type",
            "value",
            "choice_dim",
            "sex",
            "estimate",
        ]
        assert len(summary) == 18
        assert (summary.groupby(["value", "sex"])["choice_dim"].nunique() == 3).all()

    def test_categorical_response_multiple_comparison_summary(self, food_choice):
        """Keep all three response categories for every pairwise contrast and sex."""
        model, idata = food_choice

        result = comparisons(
            model,
            idata,
            wrt={"length": [30.0, 50.0, 70.0]},
            conditional={"sex": ["male", "female"]},
            target="p",
        )
        summary = result.summary

        assert len(summary) == 18
        assert (summary.groupby(["sex", "value"])["choice_dim"].size() == 3).all()
        assert (summary.groupby(["sex", "value"])["choice_dim"].nunique() == 3).all()

    def test_boolean_contrast(self, boolean_data_fixture):
        """Compare False and True by default for a boolean predictor."""
        model, idata = boolean_data_fixture

        result = comparisons(model, idata, contrast="treated")

        np.testing.assert_allclose(result.summary["estimate"].astype(float), 1.5)

    def test_average_by_summarizes_averaged_draws(self, mtcars_fixture):
        """Compute group means and intervals from draw-level contrasts."""
        model, idata = mtcars_fixture
        conditional = {"am": [0, 1], "drat": [3, 4]}
        low = predictions(model, idata, {"hp": [100], **conditional})
        high = predictions(model, idata, {"hp": [150], **conditional})
        diff = high.draws.moments["mean"] - low.draws.moments["mean"]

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

    def test_compare_link_averages(self, cancellation_model):
        """Compare probabilities after applying the inverse link in each region."""
        model, idata = cancellation_model
        kwargs = dict(
            wrt={"plan": ["A", "B"]},
            target="p",
            average_by="region",
            comparison="ratio",
            average_first=True,
            average_scale="link",
            prob=None,
        )

        summary = comparisons(model, idata, **kwargs).summary
        figure = plot_comparisons(model, idata, **kwargs)

        np.testing.assert_allclose(summary.estimate, [2, 2])
        np.testing.assert_allclose(
            figure.axes[0].collections[0].get_offsets()[:, 1], summary.estimate
        )

    def test_plot_comparison_of_means(self, cancellation_model):
        """Plot the ratio of means across all customers for each pair."""
        model, idata = cancellation_model

        expected = comparisons(model, idata, "plan", None, "all", True, comparison="ratio").summary
        figure = plot_comparisons(
            model, idata, "plan", None, "all", True, comparison="ratio", prob=None
        )

        axis = figure.axes[0]
        assert [label.get_text() for label in axis.get_xticklabels()] == [
            "A vs B",
            "A vs C",
            "B vs C",
        ]
        np.testing.assert_allclose(axis.collections[0].get_offsets()[:, 1], expected.estimate)

    def test_direction(self, mtcars_fixture):
        """Show the reference first in the summary and the plot."""
        model, idata = mtcars_fixture
        wrt = {"hp": [150, 100]}

        summary = comparisons(model, idata, wrt=wrt, conditional="am").summary
        figure = plot_comparisons(model, idata, wrt=wrt, conditional="am")

        assert (summary.value == "150_vs_100").all()
        assert figure.axes[0].get_ylabel() == "diff (150 vs 100)"

    def test_pairs_with_three_covariates(self, mtcars_fixture):
        """Keep pairs separate when all three plot variables are in use."""
        model, idata = mtcars_fixture

        figure = plot_comparisons(
            model, idata, {"hp": [100, 125, 150]}, {"am": [0, 1], "drat": [3, 4], "gear": [3, 4]}
        )

        assert len(figure.axes) == 6

    def test_pair_labels(self, mtcars_fixture):
        """Distinguish all pairs in the legend in the requested order."""
        model, idata = mtcars_fixture

        figure = plot_comparisons(model, idata, {"hp": [150, 100, 125]}, "am")

        assert [text.get_text() for text in figure.legends[0].get_texts()] == [
            "150 vs 100",
            "150 vs 125",
            "100 vs 125",
        ]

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
            wrt={"Days": [2, 4]},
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
        result = plot_comparisons(model, idata, contrast, conditional, target="p")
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
