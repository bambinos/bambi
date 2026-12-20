import numpy as np
import matplotlib
import pytest
from matplotlib.figure import Figure

from bambi.interpret import (
    comparisons,
    plot_comparisons,
    plot_predictions,
    plot_slopes,
    predictions,
    slopes,
)


class TestPlotOptions:

    @pytest.mark.parametrize(
        "plot_effect, kwargs, expected",
        [
            (plot_predictions, {}, [3.1**2, 2.1**2]),
            (plot_comparisons, {"wrt": {"z": [5.0, 10.0]}}, [4.0, 4.0]),
            (plot_slopes, {"wrt": {"z": 5.0}}, [4.0, 3.2]),
        ],
    )
    def test_transforms(self, nonlinear_interpret_fixture, plot_effect, kwargs, expected):
        """Transform predictions, differences, or the response used for finite differences."""
        model, idata = nonlinear_interpret_fixture
        x = [0.0, np.log(2.0)]

        figure = plot_effect(
            model, idata, conditional={"x": x}, transforms={"y": np.square}, prob=None, **kwargs
        )

        # Predictions use mean z = 0.25. At z = 5, the means are 5 and 4 with slope 0.4.
        (line,) = figure.axes[0].lines
        np.testing.assert_allclose(line.get_xdata(), x)
        np.testing.assert_allclose(line.get_ydata(), expected, atol=2e-5)

    def test_use_hdi(self, mtcars_fixture):
        """Render each effect with equal-tailed credible intervals."""
        model, idata = mtcars_fixture
        result = plot_comparisons(model, idata, "hp", "am", use_hdi=False)
        assert isinstance(result, Figure)
        result = plot_predictions(model, idata, ["hp", "cyl", "gear"], use_hdi=False)
        assert isinstance(result, Figure)
        result = plot_slopes(model, idata, "hp", "am", use_hdi=False)
        assert isinstance(result, Figure)

    @pytest.mark.parametrize(
        "plot_effect, args",
        [
            (plot_predictions, (["hp", "cyl", "gear"],)),
            (plot_comparisons, ("am", "hp")),
            (plot_slopes, ("hp", "am")),
        ],
    )
    def test_hdi_prob(self, mtcars_fixture, plot_effect, args):
        """Accept a valid interval probability and reject values outside the unit interval."""
        model, idata = mtcars_fixture

        figure = plot_effect(model, idata, *args, prob=0.8)

        assert isinstance(figure, Figure)
        for invalid in [-0.1, 1.1]:
            with pytest.raises(ValueError) as exc_info:
                plot_effect(model, idata, *args, prob=invalid)
            assert (
                str(exc_info.value)
                == f"'prob' values must be between 0 and 1 (exclusive). Got {invalid}."
            )

    def test_multiple_prob(self, mtcars_fixture):
        """Render multiple credible intervals for lines and categorical points."""
        model, idata = mtcars_fixture
        # Numeric main (uses Band) and categorical main (uses Range)
        result = plot_predictions(model, idata, "hp", prob=[0.5, 0.94])
        assert isinstance(result, Figure)
        result = plot_predictions(model, idata, "gear", prob=[0.5, 0.94])
        assert isinstance(result, Figure)
        result = plot_comparisons(model, idata, "hp", "am", prob=[0.5, 0.94])
        assert isinstance(result, Figure)
        result = plot_slopes(model, idata, "hp", "am", prob=[0.5, 0.94])
        assert isinstance(result, Figure)

    def test_none_prob_omits_credible_intervals(self, mtcars_fixture):
        """Omit interval columns when drawing point estimates alone."""
        model, idata = mtcars_fixture

        for effect, args in (
            (predictions, ("hp",)),
            (comparisons, ("hp", "am")),
            (slopes, ("hp", "am")),
        ):
            summary = effect(model, idata, *args, prob=None).summary
            assert list(summary.filter(regex="^(lower|upper)_").columns) == []

        for plot_effect, args in (
            (plot_predictions, ("hp",)),
            (plot_comparisons, ("hp", "am")),
            (plot_slopes, ("hp", "am")),
        ):
            figure = plot_effect(model, idata, *args, prob=None)
            assert isinstance(figure, Figure)

    def test_plot_accepts_matplotlib_targets(self, mtcars_fixture):
        """Draw in the supplied axes, figure, or subfigure."""
        model, idata = mtcars_fixture

        axes_figure = Figure()
        axes = axes_figure.subplots(1, 2, sharey=True)
        assert plot_predictions(model, idata, "hp", on=axes[0]) is axes_figure
        assert axes[0].get_xlabel() == "hp"
        assert axes[1].get_xlabel() == ""

        figure = Figure()
        assert plot_predictions(model, idata, "hp", on=figure) is figure
        assert figure.axes

        parent_figure = Figure()
        subfigure = parent_figure.subfigures()
        assert plot_predictions(model, idata, "hp", on=subfigure) is parent_figure
        assert subfigure.axes

    def test_plot_uses_active_matplotlib_style(self, mtcars_fixture):
        """Inherit the active Matplotlib axes color."""
        model, idata = mtcars_fixture

        with matplotlib.rc_context({"axes.facecolor": "#123456"}):
            figure = plot_predictions(model, idata, "hp")

        assert figure.axes[0].get_facecolor() == matplotlib.colors.to_rgba("#123456")
