from tests.integration.execution.interpret.helpers import summarize_draws
import matplotlib
import numpy as np
from bambi.interpret.effects import slopes

matplotlib.use("Agg")


class TestSlopes:
    """
    Tests the 'plot_slopes' function for different combinations, elasticity,
    and effect types (unit and average slopes) of 'wrt' and 'conditional'
    variables.
    """

    def test_average_by_summarizes_averaged_draws(self, mtcars_fixture):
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
