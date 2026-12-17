import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

import bambi as bmb
from bambi.interpret import plot_predictions, predictions
from tests.subpackages.interpret.integration.helpers import summarize_draws


@pytest.fixture
def formulae_transform(mock_pymc_sample):
    """Model with a formula-level transformation (np.exp)"""
    rng = np.random.default_rng(121195)
    n = 100
    data = pd.DataFrame(
        {
            "x1": rng.choice(["a", "b", "c"], size=n),
            "x2": rng.normal(size=n),
            "y": rng.normal(size=n),
        }
    )
    model = bmb.Model("y ~ np.exp(x2) + x1", data)
    idata = model.fit(draws=16, chains=2, random_seed=1234)
    return model, idata


@pytest.fixture
def nonformulae_transform(mock_pymc_sample):
    """Model with a pre-transformed predictor column"""
    rng = np.random.default_rng(121195)
    n = 100
    raw = rng.uniform(0.1, 10, size=n)
    data = pd.DataFrame(
        {
            "x1": np.log(raw),
            "y": rng.normal(size=n),
        }
    )
    model = bmb.Model("y ~ x1", data)
    idata = model.fit(draws=16, chains=2, random_seed=1234)
    return model, idata


@pytest.fixture
def distributional_fixture(mock_pymc_sample):
    """Distributional model (gamma family with alpha submodel)"""
    rng = np.random.default_rng(121195)
    n = 200
    x = rng.uniform(-1.5, 1.5, n)
    shape = np.exp(0.3 + x * 0.5 + rng.normal(scale=0.1, size=n))
    y = rng.gamma(shape, np.exp(0.5 + 1.1 * x) / shape, n)
    data = pd.DataFrame({"x": x, "y": y})
    formula = bmb.Formula("y ~ x", "alpha ~ x")
    model = bmb.Model(formula, data, family="gamma")
    idata = model.fit(draws=16, chains=2, random_seed=1234)
    return model, idata


class TestPredictions:

    def test_average_scale(self, cancellation_model):
        """Average probabilities or logits and return both results as probabilities."""
        model, idata = cancellation_model
        grid = {"plan": ["A"], "x": [0, 1]}
        kwargs = dict(conditional=grid, target="p", average_by="all")

        response = predictions(model, idata, **kwargs)
        link = predictions(model, idata, **kwargs, average_scale="link")
        transformed = predictions(
            model, idata, **kwargs, average_scale="link", transforms={"cancel": np.square}
        )

        assert response.summary.estimate.item() == pytest.approx(0.35)
        assert link.summary.estimate.item() == pytest.approx(1 / 3)
        assert transformed.summary.estimate.item() == pytest.approx(1 / 9)
        np.testing.assert_allclose(link.draws.predictions["p"], response.draws.predictions["p"])

    @pytest.mark.parametrize("target", ["mean", "variance", "cancel"])
    def test_link_requires_parameter(self, cancellation_model, target):
        """Require a named parameter for link averaging even when p equals the mean."""
        model, idata = cancellation_model

        with pytest.raises(ValueError, match="parameter with a link"):
            predictions(model, idata, target=target, average_by="all", average_scale="link")

    def test_link_requires_average_by(self, cancellation_model):
        """Require a population for averaging on the link scale."""
        model, idata = cancellation_model

        with pytest.raises(ValueError, match="average_by"):
            predictions(model, idata, target="p", average_scale="link")

    def test_unsupported_average_scale(self, cancellation_model):
        """Identify the supported averaging scales."""
        model, idata = cancellation_model

        with pytest.raises(ValueError, match="response.*link"):
            predictions(model, idata, target="p", average_by="all", average_scale="log")

    def test_unavailable_forward_link(self, food_choice):
        """Let the family report that softmax has no forward link."""
        model, idata = food_choice

        with pytest.raises(NotImplementedError, match="link not implemented"):
            predictions(model, idata, target="p", average_by="all", average_scale="link")

    def test_regional_profiles_and_observed_averages(self, mock_pymc_sample):
        """Distinguish predictions at the overall mean from averages over observed rows."""
        data = pd.DataFrame(
            {
                "region": pd.Categorical(
                    ["south", "north", "south", "north", "south"],
                    categories=["south", "north"],
                    ordered=True,
                ),
                "x": [1.0, 8.0, 4.0, 6.0, 1.0],
                "y": [1.0, 3.0, 2.0, 4.0, 5.0],
            },
            index=[10, 6, 10, 10, 6],
        )
        model = bmb.Model("y ~ 0 + region + center(x)", data)
        idata = model.fit(chains=2, draws=10, random_seed=42).copy(deep=True)
        idata.posterior["region"].values[...] = [10, 30]
        idata.posterior["center(x)"].values[...] = 1

        rows = predictions(model, idata).summary
        profiles = predictions(model, idata, conditional="region").summary
        averages = predictions(model, idata, average_by="region").summary

        pd.testing.assert_series_equal(rows.region, data.region.reset_index(drop=True))
        np.testing.assert_allclose(rows.estimate, [7, 34, 10, 32, 7])
        assert profiles.region.tolist() == averages.region.tolist() == ["south", "north"]
        np.testing.assert_allclose(profiles.x, 4)
        np.testing.assert_allclose(profiles.estimate, [10, 30])
        np.testing.assert_allclose(averages.estimate, [8, 33])

    def test_binomial_predictions_keep_literal_trials(self, data_beetle, mock_pymc_sample):
        """Keep a literal trial count out of the prediction grid."""
        model = bmb.Model("p(y, 62) ~ x", data_beetle, family="binomial")
        idata = model.fit(chains=2)

        result = predictions(model, idata, conditional="x")
        probability = predictions(model, idata, conditional="x", target="p")

        assert "n" not in result.summary
        np.testing.assert_allclose(result.summary.estimate, 62 * probability.summary.estimate)

    def test_boolean_covariate(self, boolean_data_fixture):
        """Hold a boolean covariate at its mode when it is not in the grid."""
        model, idata = boolean_data_fixture

        result = predictions(model, idata, conditional={"x": [0.0, 1.0]})

        # 'treated' is False in four of six rows, so its mode is False.
        assert not result.summary["treated"].any()
        np.testing.assert_allclose(result.summary["estimate"].astype(float), [1.0, 3.0])

    def test_equal_tailed_intervals(self, mtcars_fixture):
        """Compute each requested equal-tailed interval for each prediction."""
        model, idata = mtcars_fixture

        result = predictions(model, idata, {"hp": [100, 150]}, prob=[0.5, 0.9], use_hdi=False)

        # Each pair of endpoints leaves equal posterior mass in the two tails.
        mu = result.draws.moments["mean"].transpose("chain", "draw", "__obs__")
        expected = np.quantile(mu, [0.05, 0.25, 0.75, 0.95], axis=(0, 1))
        columns = ["lower_5.0%", "lower_25.0%", "upper_75.0%", "upper_95.0%"]
        np.testing.assert_allclose(result.summary[columns], expected.T)

    @pytest.mark.parametrize("average_by", ["am", ["am", "drat"], "all"])
    def test_average_by_summarizes_averaged_draws(self, mtcars_fixture, average_by):
        """Compute group means and intervals from draw-level predictions."""
        model, idata = mtcars_fixture
        conditional = {"hp": [100, 150, 200], "am": [0, 1], "drat": [3, 4]}
        unit = predictions(model, idata, conditional, prob=0.9)
        result = predictions(model, idata, conditional, average_by=average_by, prob=0.9)

        mu = unit.draws.moments["mean"]
        by = [] if average_by == "all" else np.atleast_1d(average_by).tolist()
        # Every group in the grid contributes one interval, including the pooled case.
        if by:
            groups = unit.summary[by].drop_duplicates()
            pd.testing.assert_frame_equal(
                result.summary[by].sort_values(by, ignore_index=True),
                groups.sort_values(by, ignore_index=True),
            )
        else:
            assert len(result.summary) == 1

        # Issue 1004: average draws within each group before computing its interval.
        for _, row in result.summary.iterrows():
            mask = (unit.summary[by] == row[by]).all(axis=1)
            expected = summarize_draws(mu.isel(__obs__=np.flatnonzero(mask)).mean("__obs__"), 0.9)
            observed = row[["estimate", "lower_5.0%", "upper_95.0%"]].astype(float)
            np.testing.assert_allclose(observed, expected)

    def test_categorical_response_summary_keeps_all_categories(self, food_choice):
        """Report normalized probabilities for all categories at every predictor value."""
        model, idata = food_choice

        result = predictions(model, idata, conditional={"length": [30.0, 50.0, 70.0]}, target="p")
        summary = result.summary

        assert len(summary) == 9
        assert (summary.groupby("length")["choice_dim"].nunique() == 3).all()
        np.testing.assert_allclose(summary.groupby("length")["estimate"].sum(), 1)

    def test_average_by_preserves_response_categories(self, mock_pymc_sample):
        """Keep all response categories and normalized probabilities after averaging."""
        # The names "flower_dim" and "upper_body" used to match statistic substrings.
        data = pd.DataFrame(
            {
                "flower": ["red", "blue", "white"] * 2,
                "upper_body": ["a", "a", "a", "b", "b", "b"],
            }
        )
        model = bmb.Model("flower ~ upper_body", data, family="categorical")
        idata = model.fit(draws=5, chains=2, random_seed=42)

        summary = predictions(model, idata, average_by="upper_body", target="p", prob=None).summary

        assert len(summary) == 6
        grouped = summary.groupby("upper_body", observed=True)
        assert grouped["flower_dim"].agg(set).to_dict() == {
            "a": {"red", "blue", "white"},
            "b": {"red", "blue", "white"},
        }
        np.testing.assert_allclose(grouped["estimate"].sum(), 1)


class TestPlotPredictions:

    def test_plot_link_averages(self, cancellation_model):
        """Show the inverse logit of each plan's mean logit."""
        model, idata = cancellation_model

        figure = plot_predictions(
            model,
            idata,
            conditional={"plan": ["A", "B"], "x": [0, 1]},
            average_by="plan",
            target="p",
            average_scale="link",
            prob=None,
        )

        np.testing.assert_allclose(
            figure.axes[0].collections[0].get_offsets()[:, 1], [1 / 3, 2 / 3]
        )

    @pytest.mark.parametrize(
        "covariates",
        (
            "hp",  # Main variable is numeric
            "gear",  # Main variable is categorical
            ["hp"],  # Using list
            ["gear"],  # Using list
        ),
    )
    def test_basic(self, mtcars_fixture, covariates):
        """Accept scalar and single-item list specifications of the horizontal axis."""
        model, idata = mtcars_fixture
        result = plot_predictions(model, idata, covariates)
        assert isinstance(result, Figure)

    @pytest.mark.parametrize("response", ["p(y, n)", "prop(y, trials=n)"])
    def test_binomial_predictions_use_one_trial(self, data_beetle, mock_pymc_sample, response):
        """Use a single trial for a binomial response with a trial-count column."""
        model = bmb.Model(f"{response} ~ x", data_beetle, family="binomial")
        idata = model.fit(chains=2)

        result = predictions(model, idata, conditional="x")
        assert (result.summary["n"] == 1).all()
        assert isinstance(plot_predictions(model, idata, conditional="x"), Figure)

    @pytest.mark.parametrize(
        "covariates",
        (
            ["hp", "wt"],  # Main: numeric. Group: numeric
            ["hp", "cyl"],  # Main: numeric. Group: categorical
            ["gear", "wt"],  # Main: categorical. Group: numeric
            ["gear", "cyl"],  # Main: categorical. Group: categorical
        ),
    )
    def test_with_groups(self, mtcars_fixture, covariates):
        """Use the first covariate on the axis and the second for grouping."""
        model, idata = mtcars_fixture
        result = plot_predictions(model, idata, covariates)
        assert result.axes[0].get_xlabel() == covariates[0]
        assert result.legends[0].get_title().get_text() == covariates[1]

    @pytest.mark.parametrize(
        "covariates",
        (["hp", "cyl", "gear"], ["cyl", "hp", "gear"], ["cyl", "gear", "hp"]),
    )
    def test_with_group_and_panel(self, mtcars_fixture, covariates):
        """Render groups within a separate panel for each value of the third covariate."""
        model, idata = mtcars_fixture
        result = plot_predictions(model, idata, covariates)
        assert result.axes[0].get_xlabel() == covariates[0]
        assert result.legends[0].get_title().get_text() == covariates[1]
        assert len(result.axes) == model.data[covariates[2]].nunique()

    @pytest.mark.parametrize(
        "conditional",
        [
            ({"hp": [110, 175], "am": [0, 1], "drat": [3, 4, 5]}),
            ({"hp": [150], "am": [1], "drat": [3, 4, 5]}),
        ],
    )
    def test_with_user_values(self, mtcars_fixture, conditional):
        """Accept an explicit grid of covariate values."""
        model, idata = mtcars_fixture
        result = plot_predictions(model, idata, conditional=conditional)
        assert isinstance(result, Figure)

    @pytest.mark.parametrize("average_by", ["am", "drat", ["am", "drat"]])
    def test_average_by(self, mtcars_fixture, average_by):
        """Plot grouped averages over observed rows or over a prediction grid."""
        model, idata = mtcars_fixture

        # grid of values with average_by
        result = plot_predictions(model, idata, ["hp", "am", "drat"], average_by)
        assert isinstance(result, Figure)

        # unit level with average by covariates
        result = plot_predictions(model, idata, None, average_by)
        assert isinstance(result, Figure)

    def test_fig_kwargs(self, mtcars_fixture):
        """Allow figure-wide styling and shared scales on a faceted plot."""
        model, idata = mtcars_fixture
        result = plot_predictions(
            model,
            idata,
            ["hp", "cyl", "gear"],
            fig_kwargs={"sharey": True, "theme": {"font.size": 12}},
        )
        # Every panel shares its vertical scale with the first.
        first, *other_axes = result.axes
        assert other_axes
        assert all(first.get_shared_y_axes().joined(first, ax) for ax in other_axes)

    def test_subplot_kwargs(self, mtcars_fixture):
        """Allow explicit assignment of position, group, and panel variables."""
        model, idata = mtcars_fixture
        result = plot_predictions(
            model,
            idata,
            ["hp", "drat"],
            subplot_kwargs={"main": "hp", "group": "drat", "panel": "drat"},
        )
        assert isinstance(result, Figure)

    @pytest.mark.parametrize(
        "transforms",
        (
            {"mpg": np.log},
            {"hp": np.log},
            {"mpg": np.log, "hp": np.log},
        ),
    )
    def test_transforms(self, mtcars_fixture, transforms):
        """Render effects with transformations of the predictor or response."""
        model, idata = mtcars_fixture
        result = plot_predictions(model, idata, ["hp"], transforms=transforms)
        assert isinstance(result, Figure)

    @pytest.mark.parametrize("target", ["mean", "y"])
    def test_multiple_outputs_with_alias(self, target, mock_pymc_sample):
        """Render primary and auxiliary targets before and after aliasing the auxiliary parameter."""
        rng = np.random.default_rng(121195)
        N = 200
        a, b = 0.5, 1.1
        x = rng.uniform(-1.5, 1.5, N)
        shape = np.exp(0.3 + x * 0.5 + rng.normal(scale=0.1, size=N))
        y = rng.gamma(shape, np.exp(a + b * x) / shape, N)
        data_gamma = pd.DataFrame({"x": x, "y": y})

        formula = bmb.Formula("y ~ x", "alpha ~ x")
        # Log links keep simulated prior draws in the Gamma parameter domain.
        model = bmb.Model(formula, data_gamma, family="gamma", link={"mu": "log", "alpha": "log"})

        # Without alias
        idata = model.fit(draws=16, chains=2, random_seed=1234)
        # Test default target
        result = plot_predictions(model, idata, "x", target=target)
        assert isinstance(result, Figure)
        # Test user supplied target argument
        result = plot_predictions(model, idata, "x", target="alpha")
        assert isinstance(result, Figure)

        # With alias
        alias = {"alpha": {"Intercept": "sd_intercept", "x": "sd_x", "alpha": "sd_alpha"}}
        model.set_alias(alias)
        idata = model.fit(draws=16, chains=2, random_seed=1234)

        # Test user supplied target argument
        result = plot_predictions(model, idata, "x", target="alpha")
        assert isinstance(result, Figure)

    def test_group_effects(self, sleep_study):
        """Render group-specific effects from a hierarchical model."""
        model, idata = sleep_study

        result = plot_predictions(model, idata, ["Days", "Subject"])
        assert isinstance(result, Figure)

    @pytest.mark.parametrize(
        "covariates",
        (
            "length",  # Main variable is numeric
            "sex",  # Main variable is categorical
            ["length", "sex"],  # Using both covariates
        ),
    )
    def test_categorical_response(self, food_choice, covariates):
        """Render category-specific effects for a categorical response."""
        model, idata = food_choice
        result = plot_predictions(model, idata, covariates, target="p")
        assert isinstance(result, Figure)

    @pytest.mark.parametrize(
        "group, label", [(None, "choice"), ("choice", "choice"), ("choice_dim", "choice_dim")]
    )
    def test_categorical_response_uses_response_name_in_plot(self, food_choice, group, label):
        """Label the legend with the requested category dimension."""
        model, idata = food_choice
        subplot_kwargs = None
        if group is not None:
            subplot_kwargs = {"main": "length", "group": group}

        figure = plot_predictions(model, idata, "length", target="p", subplot_kwargs=subplot_kwargs)

        assert figure.legends[0].get_title().get_text() == label

    def test_term_transformations(self, formulae_transform, nonformulae_transform):
        """Render predictors transformed in the formula or in the input data."""
        model, idata = formulae_transform
        grid = np.array([-0.5, 0, 0.5])
        result = plot_predictions(model, idata, {"x2": grid, "x1": ["a"]})
        expected = idata.posterior["Intercept"].mean().item() + (
            idata.posterior["np.exp(x2)"].mean().item() * np.exp(grid)
        )
        line = result.axes[0].lines[0]
        np.testing.assert_allclose(line.get_xdata(), grid)
        np.testing.assert_allclose(line.get_ydata(), expected)

        model, idata = nonformulae_transform
        result = plot_predictions(model, idata, {"x1": grid})
        expected = (
            idata.posterior["Intercept"].mean().item() + idata.posterior["x1"].mean().item() * grid
        )
        line = result.axes[0].lines[0]
        np.testing.assert_allclose(line.get_xdata(), grid)
        np.testing.assert_allclose(line.get_ydata(), expected)

    def test_same_variable_conditional_and_group(self, mtcars_fixture):
        """Allow a categorical predictor to control both position and color."""
        model, idata = mtcars_fixture

        # Plot predictions where a categorical variable is passed to both
        # `conditional` and as the `group` variable
        result = plot_predictions(
            model=model,
            idata=idata,
            conditional="am",
            subplot_kwargs={"main": "am", "group": "am"},
        )
        assert isinstance(result, Figure)

    def test_distributional_target(self, distributional_fixture):
        """Render predictions for a modeled auxiliary parameter."""
        model, idata = distributional_fixture
        grid = np.array([-0.5, 0, 0.5])
        intercept = idata.posterior["alpha_Intercept"].to_numpy()[..., None]
        slope = idata.posterior["alpha_x"].to_numpy()[..., None]
        expected = np.exp(intercept + slope * grid).mean(axis=(0, 1))

        result = plot_predictions(model, idata, {"x": grid}, target="alpha")

        line = result.axes[0].lines[0]
        np.testing.assert_allclose(line.get_xdata(), grid)
        np.testing.assert_allclose(line.get_ydata(), expected)

    def test_boolean_predictor(self, boolean_data_fixture):
        """Render a prediction grid for a boolean covariate."""
        model, idata = boolean_data_fixture
        result = plot_predictions(model, idata, "treated")
        assert isinstance(result, Figure)

    def test_integer_predictor(self, integer_data_fixture):
        """Render a prediction grid for an integer covariate."""
        model, idata = integer_data_fixture
        result = plot_predictions(model, idata, "x_int")
        assert isinstance(result, Figure)


def test_plot_predictions_with_multiple_grouped_hsgps(data_1d_multiple_groups, mock_pymc_sample):
    """Render both default and explicit grids with two grouped HSGP terms."""
    rng = np.random.default_rng(1234)
    df = data_1d_multiple_groups.copy()
    df["fac2"] = rng.choice(["a", "b", "c"], size=df.shape[0])

    formula = "y ~ 1 + x0 + hsgp(x1, by=fac, m=10, c=2) + hsgp(x1, by=fac2, m=10, c=2)"
    model = bmb.Model(formula=formula, data=df, categorical=["fac"])
    idata = model.fit(draws=16, chains=2, random_seed=1234)

    default_figure = plot_predictions(
        model,
        idata,
        conditional="x1",
        subplot_kwargs={"main": "x1", "group": "fac2", "panel": "fac2"},
    )

    explicit_figure = plot_predictions(
        model,
        idata,
        conditional={"x1": np.linspace(0, 1, num=100), "fac2": ["a", "b", "c"]},
        subplot_kwargs={"main": "x1", "group": "fac2", "panel": "fac2"},
    )

    # Defaults use the modal group, while the explicit grid gets one panel per group.
    assert [ax.get_title() for ax in default_figure.axes] == [df["fac2"].mode().iloc[0]]
    assert [ax.get_title() for ax in explicit_figure.axes] == ["a", "b", "c"]
