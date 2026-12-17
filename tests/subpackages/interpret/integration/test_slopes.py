import numpy as np
import pytest
from matplotlib.figure import Figure

from bambi.interpret import plot_slopes, slopes
from tests.subpackages.interpret.integration.helpers import summarize_draws


class TestSlopes:

    def test_average_by_summarizes_averaged_draws(self, mtcars_fixture):
        """Compute group means and intervals from draw-level slopes."""
        model, idata = mtcars_fixture
        eps = 1e-4
        conditional = {"am": [0, 1], "drat": [3, 4]}
        result = slopes(model, idata, {"hp": 150}, conditional, average_by="am", eps=eps, prob=0.9)

        # Rebuild the slope draws of each grid row from the predictions on the grid
        grid = result.draws["data"].to_dataset().to_dataframe()
        mu = result.draws.predictions["mu"]
        at_x = np.flatnonzero(grid["hp"] == 150)
        at_x_eps = np.flatnonzero(grid["hp"] != 150)
        dydx = (mu.isel(__obs__=at_x_eps).values - mu.isel(__obs__=at_x).values) / eps
        dydx = mu.isel(__obs__=at_x).copy(data=dydx)

        assert len(result.summary) == 2
        for _, row in result.summary.iterrows():
            mask = grid["am"].iloc[at_x] == row["am"]
            expected = summarize_draws(dydx.isel(__obs__=np.flatnonzero(mask)).mean("__obs__"), 0.9)
            observed = row[["estimate", "lower_5.0%", "upper_95.0%"]].astype(float)
            np.testing.assert_allclose(observed, expected)


class TestPlotSlopes:

    def test_basic(self, mtcars_fixture):
        """Render slopes of a numeric predictor across categories."""
        model, idata = mtcars_fixture
        # numeric wrt & categorical conditional
        result = plot_slopes(model, idata, "hp", "am")
        assert isinstance(result, Figure)

    @pytest.mark.parametrize(
        "wrt, conditional",
        [
            ("hp", ["am", "drat"]),  # numeric & [categorical, numeric]
            ("hp", ["drat", "am"]),  # numeric & [numeric, categorical]
        ],
    )
    def test_with_groups(self, mtcars_fixture, wrt, conditional):
        """Use the first covariate on the axis and the second for grouping."""
        model, idata = mtcars_fixture
        result = plot_slopes(model, idata, wrt, conditional)
        assert result.axes[0].get_xlabel() == conditional[0]
        assert result.legends[0].get_title().get_text() == conditional[1]

    @pytest.mark.parametrize(
        "conditional",
        [["am", "drat", "gear"], ["drat", "am", "gear"], ["drat", "gear", "am"]],
    )
    def test_with_group_and_panel(self, mtcars_fixture, conditional):
        """Render groups within a separate panel for each value of the third covariate."""
        model, idata = mtcars_fixture
        result = plot_slopes(model, idata, "hp", conditional)
        assert result.axes[0].get_xlabel() == conditional[0]
        assert result.legends[0].get_title().get_text() == conditional[1]
        assert len(result.axes) == model.data[conditional[2]].nunique()

    @pytest.mark.parametrize(
        "wrt, conditional",
        [
            ({"hp": 150}, ["am", "drat"]),  # single 'wrt' value
            ({"hp": 150}, {"am": [0, 1], "drat": [3, 4, 5]}),  # single 'wrt' value
        ],
    )
    def test_with_user_values(self, mtcars_fixture, wrt, conditional):
        """Accept an explicit grid of covariate values."""
        model, idata = mtcars_fixture
        result = plot_slopes(model, idata, wrt, conditional)
        assert isinstance(result, Figure)

    @pytest.mark.parametrize(
        "slope, expected",
        [
            ("dydx", [0.4, 0.4]),
            ("dyex", [2.0, 2.0]),
            ("eyex", [0.4, 0.5]),
            ("eydx", [0.08, 0.1]),
            (lambda derivative, x, y: 2 * derivative, [0.8, 0.8]),
        ],
        ids=["dydx", "dyex", "eyex", "eydx", "callable"],
    )
    def test_elasticity(self, nonlinear_interpret_fixture, slope, expected):
        """Plot the derivative on the scale requested by the caller."""
        model, idata = nonlinear_interpret_fixture
        x = [0.0, np.log(2.0)]

        figure = plot_slopes(model, idata, {"z": 5.0}, {"x": x}, slope=slope, prob=None)

        # At z=5 the derivative is 0.4 and the two response means are 5 and 4.
        (line,) = figure.axes[0].lines
        np.testing.assert_allclose(line.get_xdata(), x)
        np.testing.assert_allclose(line.get_ydata(), expected)

    @pytest.mark.parametrize(
        "wrt, conditional, subplot_kwargs",
        [("drat", ["hp", "am"], {"main": "hp", "group": "am", "panel": "am"})],
    )
    def test_subplot_kwargs(self, mtcars_fixture, wrt, conditional, subplot_kwargs):
        """Allow explicit assignment of position, group, and panel variables."""
        model, idata = mtcars_fixture
        result = plot_slopes(model, idata, wrt, conditional, subplot_kwargs=subplot_kwargs)
        assert isinstance(result, Figure)

    @pytest.mark.parametrize(
        "wrt, conditional, transforms",
        [
            ("drat", ["hp", "am"], {"hp": np.log}),  # transform main numeric
            ("drat", ["hp", "am"], {"mpg": np.log}),  # transform response
        ],
    )
    def test_transforms(self, mtcars_fixture, wrt, conditional, transforms):
        """Render effects with transformations of the predictor or response."""
        model, idata = mtcars_fixture
        result = plot_slopes(model, idata, wrt, conditional, transforms=transforms)
        assert isinstance(result, Figure)

    @pytest.mark.parametrize("average_by", ["am", "drat", ["am", "drat"]])
    def test_average_by(self, mtcars_fixture, average_by):
        """Plot grouped averages over observed rows or over a prediction grid."""
        model, idata = mtcars_fixture

        # grid of values with average_by
        result = plot_slopes(model, idata, "hp", ["am", "drat"], average_by)
        assert isinstance(result, Figure)

        # unit level with average by
        result = plot_slopes(model, idata, "hp", None, average_by)
        assert isinstance(result, Figure)

    def test_group_effects(self, sleep_study):
        """Render group-specific effects from a hierarchical model."""
        model, idata = sleep_study

        result = plot_slopes(model, idata, "Days", "Subject")
        assert isinstance(result, Figure)
        # user passed values seen in observed data
        result = plot_slopes(model, idata, wrt={"Days": 2}, conditional={"Subject": [308]})
        assert isinstance(result, Figure)

    def test_categorical_response(self, food_choice):
        """Render category-specific effects for a categorical response."""
        model, idata = food_choice
        # Only numeric wrt is supported
        result = plot_slopes(model, idata, "length", "sex", target="p")
        assert isinstance(result, Figure)

    def test_target_response(self, mtcars_fixture):
        """Render effects for posterior predictive response draws."""
        model, idata = mtcars_fixture
        result = plot_slopes(model, idata, "hp", "am", target="mpg")
        assert isinstance(result, Figure)

    def test_integer_wrt(self, integer_data_fixture):
        """Allow a fractional derivative step for an integer predictor."""
        model, idata = integer_data_fixture
        result = plot_slopes(model, idata, "x_int", "x_float")
        assert isinstance(result, Figure)
