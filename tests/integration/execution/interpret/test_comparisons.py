from tests.integration.execution.interpret.helpers import summarize_draws
import matplotlib
import numpy as np
from bambi.interpret.effects import comparisons, predictions

matplotlib.use("Agg")


class TestComparisons:
    """
    Tests the plot_comparisons function for different combinations of
    contrast and conditional variables, and user inputs.
    """

    def test_categorical_response_multiple_comparison_summary(self, food_choice):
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
