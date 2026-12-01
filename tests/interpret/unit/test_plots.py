import matplotlib
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle
from bambi.interpret.plots import PlottingConfig, plot

matplotlib.use("Agg")


class TestCommon:
    """
    Tests arguments that are common to both 'plot_predictions', 'plot_comparisons',
    and 'plot_slopes' such as figure object and uncertainty arguments.
    """

    def test_group_legend_stays_within_figure(self):
        """Figure-targeted seaborn legends are explicitly repositioned."""
        data = pd.DataFrame(
            {
                "x": [0.0, 1.0, 0.0, 1.0],
                "group": ["a", "a", "b", "b"],
                "estimate": [0.0, 1.0, 0.2, 1.2],
                "lower_94%": [-0.1, 0.9, 0.1, 1.1],
                "upper_94%": [0.1, 1.1, 0.3, 1.3],
            }
        )

        config = PlottingConfig.from_params(
            ["x", "group"], fig_kwargs={"theme": {"figure.figsize": (12, 4)}}
        )
        figure = plot(data, config)
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        legend_bbox = figure.legends[0].get_window_extent(canvas.get_renderer())

        assert tuple(figure.get_size_inches()) == (12.0, 4.0)
        assert 0.8 * figure.bbox.width <= legend_bbox.x0
        assert legend_bbox.x1 <= figure.bbox.x1
        assert figure.bbox.y0 <= legend_bbox.y0
        assert legend_bbox.y1 <= figure.bbox.y1
        interval_patches = figure.legends[0].findobj(
            match=lambda artist: isinstance(artist, Rectangle)
        )
        assert len(interval_patches) == 2

    def test_legend_can_be_disabled_with_fig_kwargs(self):
        data = pd.DataFrame(
            {
                "x": [0.0, 1.0, 0.0, 1.0],
                "group": ["a", "a", "b", "b"],
                "estimate": [0.0, 1.0, 0.2, 1.2],
                "lower_94%": [-0.1, 0.9, 0.1, 1.1],
                "upper_94%": [0.1, 1.1, 0.3, 1.3],
            }
        )
        config = PlottingConfig.from_params(["x", "group"], fig_kwargs={"legend": False})

        figure = plot(data, config)

        assert not figure.legends

    def test_panel_order_follows_data_order(self):
        pigs = [4602, 8437, 4817]
        data = pd.DataFrame(
            {
                "Time": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
                "Pig": pigs * 2,
                "estimate": [1.0, 2.0, 3.0, 1.5, 2.5, 3.5],
                "lower_94%": [0.9, 1.9, 2.9, 1.4, 2.4, 3.4],
                "upper_94%": [1.1, 2.1, 3.1, 1.6, 2.6, 3.6],
            }
        )
        config = PlottingConfig.from_params(
            ["Time", "Pig"], subplot_kwargs={"main": "Time", "panel": "Pig"}
        )

        figure = plot(data, config)

        assert [ax.get_title() for ax in figure.axes] == [str(pig) for pig in pigs]
