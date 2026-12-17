import warnings
from functools import partial
from itertools import combinations
from typing import Any, Callable

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr

from matplotlib.axes import Axes
from matplotlib.figure import Figure, SubFigure
from pandas import DataFrame
from xarray import DataArray, DataTree

from bambi.families import Link
from bambi.interpret._typing import ConditionalValues
from bambi.interpret.ops import get_comparison_func, get_slope_func
from bambi.interpret.plots import PlottingConfig, plot
from bambi.interpret.types import (
    ComparisonVariable,
    ConditionalVariables,
    DefaultVariables,
    Result,
    SlopeVariable,
)
from bambi.interpret.utils import (
    TargetInfo,
    aggregate,
    create_datatree,
    identity,
    resolve_target,
)
from bambi.interpret.validate import validate_prob
from bambi.models import Model
from bambi.utils import as_dataset


def _warn_deprecated_sample_new_groups(sample_new_groups: bool | None) -> None:
    if sample_new_groups is not None:
        warnings.warn(
            "'sample_new_groups' is deprecated and has no effect. Bambi now automatically "
            "determines how to predict for new groups based on the type of group.",
            FutureWarning,
            stacklevel=3,
        )


def _determine_plot_vars(
    conditional: str | list[str] | dict[str, ConditionalValues] | None,
    average_by: str | list[str] | None,
    model_data: DataFrame,
) -> list[str]:
    """Determine which variables to plot based on conditional and average_by parameters.

    Parameters
    ----------
    conditional : str, list[str], dict[str, ConditionalValues], or None
        User-specified conditional variables.
    average_by : str, list, or None
        Variables to average over.
    model_data : DataFrame
        Model data used to parse conditional variables.

    Returns
    -------
    list[str]
        Variable names to use for plotting configuration.
    """
    cond = ConditionalVariables.from_param(model_data, conditional)
    provided_var_names = [var.name for var in cond.variables]

    match average_by:
        case None:
            return provided_var_names
        case "all":
            return []
        case str():
            return [average_by]
        case list():
            return list(average_by)


def _extract_dim_columns(summary_df: DataFrame, var_names: list[str]) -> list[str]:
    """Extract dimension columns from summary dataframe.

    These are additional columns (like class indices for Categorical models)
    that should be plotted but aren't part of the user-specified variables.

    Parameters
    ----------
    summary_df : DataFrame
        The summary dataframe from a Result object.
    var_names : list[str]
        Already-determined variable names from user input.

    Returns
    -------
    list[str]
        Dimension column names found in the summary.
    """
    metadata_cols = ["term", "estimate_type", "value"]

    dim_cols = [
        col
        for col in summary_df.columns
        if "_dim" in col.lower() and col not in metadata_cols and col not in var_names
    ]

    return dim_cols


def filter_draws(
    val: Any, idata: DataTree, group: str, target: str, variable: pd.Series
) -> DataArray:
    """Filter draws from a DataTree group based on variable values.

    Parameters
    ----------
    val : Any
        The value to filter by.
    idata : DataTree
        The DataTree object containing the draws.
    group : str
        The name of the group to filter from (e.g., 'posterior', 'predictions').
    target : str
        The target variable name within the group.
    variable : pd.Series
        The variable (pandas Series) to use for filtering.

    Returns
    -------
    DataArray
        An xarray DataArray containing the filtered draws.
    """
    coordinate_name = list(idata["data"].coords)[0]
    data_group = as_dataset(idata["data"])

    # Get indices where condition is true
    # np.logical_and.reduce is useful if there are multiple conditions (contrast values)
    idx = np.where(np.logical_and.reduce([data_group[variable.name] == val]))[0]
    draws = as_dataset(idata[group]).isel({coordinate_name: idx})[target]

    # In the case of main and or parent parameters (e.g., distributional models)
    if coordinate_name in draws.coords:
        new_coords = np.arange(len(idx))
        draws = draws.assign_coords({coordinate_name: new_coords})

    return draws


def compare(
    idata: DataTree,
    contrast: ComparisonVariable,
    target: str,
    group: str,
    comparison_fn: Callable,
    context_data: DataFrame | None = None,
    average_by: str | list[str] | None = None,
    link: Link | None = None,
) -> dict[str, DataArray]:
    """Compare samples in a DataTree group given a `ComparisonVariable`.

    Parameters
    ----------
    idata : DataTree
        The DataTree object containing the samples to compare.
    contrast : ComparisonVariable
        The ComparisonVariable specifying the variable to create contrasts for.
    target : str
        The target variable name to compare within the group.
    group : str
        The name of the group to compare (e.g., 'posterior', 'predictions').
    comparison_fn : Callable
        The comparison function to apply to pairs of draws (e.g., difference, ratio).
    context_data : DataFrame or None
        Rows shared by all values of the focal variable.
    average_by : str, list[str], or None
        Groups to average within before comparing predictions.
    link : Link or None
        Link to apply when averaging predictions.

    Returns
    -------
    dict[str, DataArray]
        A dictionary mapping comparison labels (e.g., "1_vs_2") to DataArrays
        containing the comparison results.
    """
    # Filter draws for each contrast value.
    filter_fn = partial(
        filter_draws,
        idata=idata,
        group=group,
        target=target,
        variable=contrast.variable,
    )
    filtered_draws = list(map(filter_fn, contrast.variable))

    # Average predictions for each value before forming pairs, if requested.
    if average_by is not None:
        for i, draws in enumerate(filtered_draws):
            filtered_draws[i], _ = _average_draws(draws, context_data, average_by, link)

    # Generate unique pairs in the order supplied by the user.
    paired_draws = combinations(enumerate(filtered_draws), r=2)

    # Apply the comparison function to each pair.
    res = {
        f"{contrast.variable[i]}_vs_{contrast.variable[j]}": comparison_fn(a, b)
        for (i, a), (j, b) in paired_draws
    }

    return res


def create_grid(variables: tuple[pd.Series, ...]) -> DataFrame:
    """Create a grid (cross-product) of data from `variables`.

    Takes multiple `variables` (Pandas Series) and creates a DataFrame containing all
    possible combinations of their values using Cartesian product.

    Parameters
    ----------
    variables : tuple[Series, ...]
        Tuple of pandas Series representing variables. Each Series should have a name
        that will be used as a column name in the resulting DataFrame.

    Returns
    -------
    DataFrame
        A DataFrame containing the Cartesian product of all variable values.
    """
    vals = [var.array for var in variables]
    names = [var.name for var in variables]
    product = pd.MultiIndex.from_product(vals, names=names)

    return product.to_frame(index=False)


def _compute_bounds(x: DataArray, prob: float, use_hdi: bool) -> DataFrame:
    """Compute lower/upper bounds for a single probability level.

    Parameters
    ----------
    x : DataArray
        The xarray DataArray containing posterior samples.
    prob : float
        Probability for the credible interval.
    use_hdi : bool
        Whether to use highest density interval.

    Returns
    -------
    DataFrame
        A DataFrame with lower and upper bound columns.
    """
    lower_bound = round((1 - prob) / 2, 4)
    upper_bound = 1 - lower_bound

    if use_hdi:
        hdi = az.hdi(x, prob=prob)
        bounds = (
            hdi.to_series()
            .unstack(level="ci_bound")
            .rename(
                columns={
                    "lower": f"lower_{lower_bound * 100}%",
                    "upper": f"upper_{upper_bound * 100}%",
                }
            )
        )
    else:
        bounds = (
            x.quantile(q=(lower_bound, upper_bound), dim=("chain", "draw"))
            .to_series()
            .unstack(level="quantile")
            .rename(
                columns={
                    lower_bound: f"lower_{lower_bound * 100}%",
                    upper_bound: f"upper_{upper_bound * 100}%",
                }
            )
        )

    return bounds


def get_summary_stats(
    x: DataArray, prob: float | list[float] | None, use_hdi: bool = True
) -> DataFrame:
    """Compute summary statistics (mean and uncertainty intervals) of an array.

    Parameters
    ----------
    x : DataArray
        The xarray DataArray containing posterior samples with 'chain' and 'draw' dimensions.
    prob : float or list[float] or None
        Probability or list of probabilities for credible intervals (each between 0 and 1).
        When a list is provided, multiple pairs of lower/upper columns are returned,
        sorted by interval width (widest first). Pass None to return point estimates only.
    use_hdi : bool
        Whether to compute highest density or equal-tailed intervals. Default is True.

    Returns
    -------
    DataFrame
        A DataFrame containing summary statistics with columns:
        - 'estimate': posterior mean
        - 'lower_X%' / 'upper_Y%': bounds for each probability level
    """
    if prob is None:
        prob = []
    elif isinstance(prob, (int, float)):
        prob = [prob]

    # Sort descending so widest interval columns come first
    prob = sorted(prob, reverse=True)

    mean = x.mean(dim=("chain", "draw")).to_series().rename("estimate").to_frame()

    bounds_list = [_compute_bounds(x, p, use_hdi) for p in prob]
    if bounds_list:
        mean = mean.join(pd.concat(bounds_list, axis=1))

    stats = mean.reset_index().drop("__obs__", axis=1)

    return stats


def _average_draws(
    x: DataArray, data: DataFrame, by: str | list[str], link: Link | None = None
) -> tuple[DataArray, DataFrame]:
    """Average draws over the rows of `data` that share the same values of `by`.

    The average is computed within each posterior draw so the uncertainty intervals computed
    afterwards describe the averaged quantity.

    Parameters
    ----------
    x : DataArray
        The xarray DataArray containing posterior samples with an `__obs__` dimension
        aligned with the rows of `data`.
    data : DataFrame
        The data used to compute the draws, one row per `__obs__` entry.
    by : str or list[str]
        Column name(s) to group by. `"all"` averages over all the rows.
    link : Link or None
        If provided, average on the link scale and apply the inverse link to each mean.

    Returns
    -------
    tuple[DataArray, DataFrame]
        The averaged draws, with one `__obs__` entry per group, and a DataFrame with the values
        of `by` for each group.
    """
    match by:
        case "all":
            groups = np.zeros(len(data), dtype=int)
            groups_data = pd.DataFrame(index=[0])
        case _:
            by = [by] if isinstance(by, str) else list(by)
            grouped = data.groupby(by, observed=True)
            groups = grouped.ngroup().to_numpy()
            groups_data = grouped.size().index.to_frame(index=False)

    if link is not None:
        # Some links adjust boundary values in place. Keep the original draws intact.
        x = xr.apply_ufunc(link.link, x.copy())
    averaged = (
        x.groupby(xr.DataArray(groups, dims="__obs__", name="__group__"))
        .mean()
        .rename({"__group__": "__obs__"})
        .transpose(*x.dims)
    )
    if link is not None:
        averaged = xr.apply_ufunc(link.inverse_link, averaged)
    return averaged, groups_data


def _join_prediction_data(preds_data: DataFrame, stats_data: DataFrame) -> DataFrame:
    """Attach output statistics to each row in a prediction grid.

    A multivariate response has one row of summary statistics per output level,
    while the prediction grid has one row per observation.
    Repeat each grid row for its output levels before joining by position.
    """
    n_levels, remainder = divmod(len(stats_data), len(preds_data))
    if remainder:
        raise ValueError(
            "The number of prediction statistics must be a multiple of the prediction grid size."
        )

    indexes = np.repeat(np.arange(len(preds_data)), n_levels)
    expanded_data = preds_data.iloc[indexes].reset_index(drop=True)
    return expanded_data.join(stats_data.reset_index(drop=True))


def _predict(
    model: Model, idata: DataTree, data: DataFrame, target: str, group: str
) -> tuple[DataTree, TargetInfo]:
    if group not in ("posterior", "prior"):
        raise ValueError("'group' must be either 'posterior' or 'prior'.")
    if group not in idata:
        raise ValueError(f"'idata' does not contain a '{group}' group.")

    info = resolve_target(model, target)
    result = idata.copy()
    if info.predict_kind == "response_params" and target in model.marginal_parameters:
        # Marginal parameters have the same value at every prediction row.
        parameter = model.parameters[target]
        if isinstance(parameter.prior, (int, float)):
            draws = xr.DataArray(parameter.prior).expand_dims(
                chain=idata[group]["chain"], draw=idata[group]["draw"]
            )
        else:
            draws = idata[group][parameter.label]
        result["predictions"] = draws.expand_dims(__obs__=len(data), axis=2).to_dataset(
            name=parameter.label
        )
        return result, info

    if group == "prior":
        # Model.predict reads parameter draws from the posterior group.
        result["posterior"] = idata["prior"].dataset

    if info.group == "moments":
        mean, variance = model.moments(result, data=data)
        # A shared variance may be scalar or have only chain and draw dimensions.
        result["moments"] = xr.Dataset({"mean": mean, "variance": variance.broadcast_like(mean)})
    else:
        model.predict(result, data=data, kind=info.predict_kind)

    if group == "prior":
        if "posterior" in idata:
            result["posterior"] = idata["posterior"]
        else:
            del result["posterior"]
    return result, info


def _build_predictions(
    model: Model,
    idata: DataTree,
    focal_variable: pd.Series,
    conditional: str | list[str] | dict[str, ConditionalValues] | None,
    target: str,
    transforms: dict | None,
    group: str,
) -> tuple[DataTree, DataFrame, list[str], str, str, Callable]:
    """Shared prediction pipeline for comparisons and slopes.

    Resolves variables, builds the data grid, runs model predictions,
    and creates inference data for downstream contrast/slope computation.

    Parameters
    ----------
    model : Model
        The Bambi model.
    idata : DataTree
        DataTree object containing prior or posterior samples.
    focal_variable : Series
        The focal variable values (contrast values for comparisons,
        [x, x+eps] pairs for slopes).
    conditional : str, list, dict, or None
        Variables to condition on.
    target : str
        Which quantity to extract. `"mean"` or `"variance"` for the conditional mean
        or variance of the response. Pass the response variable name (e.g. `"mpg"`) for
        predictive samples. Pass a distributional component name (e.g. `"sigma"`) for
        draws of that component.
    transforms : dict or None
        Dictionary of transformations.
    group : {"posterior", "prior"}
        Group in `idata` containing the parameter draws.

    Returns
    -------
    tuple
        (compare_idata, preds_data, context_columns, var_name, group, response_transform)
    """
    transforms = transforms or {}

    cond = ConditionalVariables.from_param(model.data, conditional)
    covariates = model.get_covariates().tolist()
    defaults = DefaultVariables.from_model(
        model.data, covariates, cond.names | {focal_variable.name}
    )

    # Unit level: copy observed data with focal variable substituted
    if not cond.variables:
        focal_name = focal_variable.name
        empirical_data = model.data[covariates].copy()
        preds_data = pd.concat(
            [empirical_data.assign(**{focal_name: val}) for val in focal_variable],
            ignore_index=True,
        )
        context_columns = [c for c in covariates if c != focal_name]
    # Grid level: Cartesian product
    else:
        all_vars = (focal_variable, *cond.variables, *defaults.variables)
        preds_data = create_grid(all_vars)
        context_columns = [var.name for var in (*cond.variables, *defaults.variables)]

    if model.response_term.is_binomial:
        # If response is binomial, trials is not a literal, and it's not passed as conditional,
        # set trials to 1 for predictions.
        trials_name = model.response_term.component.get_argument("trials").variable_name
        if trials_name is not None and trials_name not in preds_data:
            preds_data[trials_name] = 1

    preds_idata, target_info = _predict(model, idata, preds_data, target, group)
    response_transform = transforms.get(target_info.response_name, identity)
    compare_idata = create_datatree(preds_idata, preds_data)

    return (
        compare_idata,
        preds_data,
        context_columns,
        target_info.var_name,
        target_info.group,
        response_transform,
    )


def predictions(
    model: Model,
    idata: DataTree,
    conditional: str | list[str] | dict[str, ConditionalValues] | None = None,
    average_by: str | list[str] | None = None,
    average_scale: str = "response",
    target: str = "mean",
    use_hdi: bool = True,
    prob: float | list[float] | None = az.rcParams["stats.ci_prob"],
    transforms: dict | None = None,
    sample_new_groups: bool | None = None,
    group: str = "posterior",
) -> Result:
    """Compute conditional adjusted predictions.

    Parameters
    ----------
    model : Model
        The Bambi model.
    idata : DataTree
        DataTree object containing prior or posterior samples.
    conditional : str, list[str], dict[str, ConditionalValues], or None
        Variables to condition on for predictions.
    average_by : str, list or None
        Pass one or more column names to average predictions by group, or `"all"` to average
        across all rows. If `conditional` is omitted, Bambi averages predictions over the observed
        data. Otherwise, it averages predictions over the grid defined by `conditional`.
        For `target="variance"`, this averages the conditional variances within each draw.
    average_scale : {"response", "link"}
        By default, average predictions on the response scale. With `"link"`, apply
        the link before averaging and the inverse link afterwards. This requires
        `average_by` and a parameter with a link, such as `target="p"`.
    target : str
        Which quantity to extract. `"mean"` (default) or `"variance"` for the conditional mean
        or variance of the response. Pass the response variable name (e.g. `"mpg"`) for
        predictive samples. Pass a distributional component name (e.g. `"sigma"`) for
        draws of that component.
    use_hdi : bool
        Whether to use highest density interval. Default is True.
    prob : float or list[float] or None
        Probability or list of probabilities for credible intervals. Default is from
        arviz rcParams. When a list is provided, multiple nested intervals are computed.
        Pass None to omit credible intervals.
    transforms : dict or None
        Transform predictions before averaging on the response scale.
        With `average_scale="link"`, transform the result after applying the inverse link.
    sample_new_groups : bool or None
        Deprecated and has no effect. Bambi automatically determines how to predict for new
        groups based on the type of group. Default is None.
    group : {"posterior", "prior"}
        Group in `idata` containing the parameter draws. Default is "posterior".

    Returns
    -------
    Result
        A named tuple with `.summary` (DataFrame of summary statistics) and
        `.draws` (DataTree of raw draws).
        For either moment, `.draws.moments["mean"]` and `.draws.moments["variance"]`
        contain both moments for each prediction row before further calculations.

    Raises
    ------
    NotImplementedError
        If the requested moment is unavailable for this response or family.
    ValueError
        If any prob value is not between 0 and 1.

    Notes
    -----
    Earlier versions used `"mean"` for the main likelihood parameter.
    To reproduce those results, pass its name explicitly.
    For example, use `target="p"` for category probabilities.
    The names `"mean"` and `"variance"` take precedence over response names.
    If your response has either name, give it an alias with `Model.set_alias()`
    to request predictive samples.

    Examples
    --------
    For a lognormal response, `target="mu"` gives the mean of the log response.
    The default gives the mean on the original scale, which also depends on `sigma`.

    >>> result = bmb.interpret.predictions(model, idata, conditional="x")
    >>> variance = result.draws.moments["variance"]

    Use the column name `x` in `conditional` even when `x` appears in several terms.
    For example, suppose `x` and `z` are numeric columns.

    ```python
    model = bmb.Model("y ~ bs(x, df=4) + z + x:z", data)
    idata = model.fit()
    result = bmb.interpret.predictions(model, idata, conditional="x")
    ```

    Bambi varies `x` while holding `z` fixed. Each prediction uses the full model,
    including both the spline and the interaction.
    """
    _warn_deprecated_sample_new_groups(sample_new_groups)

    prob = validate_prob(prob)

    if average_scale == "response":
        link = None
    elif average_scale == "link":
        if average_by is None:
            raise ValueError('With average_scale="link", set average_by="all" or specify a column.')
        link = model.family.link.get(target)
        if (
            link is None
            or link.link is None
            or resolve_target(model, target).predict_kind != "response_params"
        ):
            raise ValueError(
                'With average_scale="link", specify a parameter with a link, e.g. target="p".'
            )
    else:
        raise ValueError("'average_scale' must be either 'response' or 'link'.")

    transforms = transforms or {}

    cond = ConditionalVariables.from_param(model.data, conditional)
    covariates = model.get_covariates().tolist()
    defaults = DefaultVariables.from_model(model.data, covariates, cond.names)

    # Unit level predictions
    if not cond.variables:
        preds_data = model.data[covariates].copy()
    # Data grid predictions
    else:
        all_vars = cond.variables + defaults.variables
        preds_data = create_grid(all_vars)

    if model.response_term.is_binomial:
        # If response is binomial, trials is not a literal, and it's not passed as conditional,
        # set trials to 1 for predictions.
        trials_name = model.response_term.component.get_argument("trials").variable_name
        if trials_name is not None and trials_name not in preds_data:
            preds_data[trials_name] = 1

    idata, target_info = _predict(model, idata, preds_data, target, group)
    response_transform = transforms.get(target_info.response_name, identity)
    y_hat = as_dataset(idata[target_info.group])[target_info.var_name]

    if link is not None:
        y_hat, preds_data = _average_draws(y_hat, preds_data, average_by, link)
    y_hat = response_transform(y_hat)
    if average_by is not None and link is None:
        y_hat, preds_data = _average_draws(y_hat, preds_data, average_by)
    stats_data = get_summary_stats(y_hat, prob, use_hdi)
    summary_df = aggregate(
        data=_join_prediction_data(preds_data, stats_data),
        by=average_by,
        preserve=_extract_dim_columns(stats_data, []),
    )

    return Result(summary=summary_df, draws=idata)


def plot_predictions(
    model: Model,
    idata: DataTree,
    conditional: str | list[str] | dict[str, ConditionalValues] | None = None,
    average_by: str | list[str] | None = None,
    average_scale: str = "response",
    target: str = "mean",
    use_hdi: bool = True,
    prob: float | list[float] | None = az.rcParams["stats.ci_prob"],
    transforms: dict | None = None,
    sample_new_groups: bool | None = None,
    fig_kwargs: dict[str, Any] | None = None,
    subplot_kwargs: dict[str, str] | None = None,
    on: Axes | Figure | SubFigure | None = None,
    group: str = "posterior",
) -> Figure:
    """Plot conditional adjusted predictions.

    Parameters
    ----------
    model : Model
        The Bambi model.
    idata : DataTree
        DataTree object containing prior or posterior samples.
    conditional : str, list[str], dict[str, ConditionalValues], or None
        Variables to condition on for predictions.
    average_by : str, list[str], or None
        Pass one or more column names to average predictions by group, or `"all"` to average
        across all rows. If `conditional` is omitted, Bambi averages predictions over the observed
        data. Otherwise, it averages predictions over the grid defined by `conditional`.
        For `target="variance"`, this averages the conditional variances within each draw.
    average_scale : {"response", "link"}
        By default, average predictions on the response scale.
        With `"link"`, apply the link before averaging and the inverse link afterwards.
        This requires `average_by` and a parameter with a link, such as `target="p"`.
    target : str
        Which quantity to extract. `"mean"` (default) or `"variance"` for the conditional mean
        or variance of the response. Pass the response variable name (e.g. `"mpg"`) for
        predictive samples. Pass a distributional component name (e.g. `"sigma"`) for
        draws of that component.
    use_hdi : bool
        Whether to use highest density interval. Default is True.
    prob : float or list[float] or None
        Probability or list of probabilities for credible intervals. Default is from
        arviz rcParams. When a list is provided, nested bands with decreasing opacity
        are drawn. Pass None to omit bands.
    transforms : dict or None
        Transform predictions before averaging on the response scale.
        With `average_scale="link"`, transform the result after applying the inverse link.
    sample_new_groups : bool or None
        Deprecated and has no effect. Bambi automatically determines how to predict for new
        groups based on the type of group. Default is None.
    fig_kwargs : dict or None
        Additional keyword arguments for figure customization.
        Use the 'theme' key to pass a dictionary of matplotlib rc parameters.
    subplot_kwargs : dict or None
        Overrides default plotting sequence (main, group, panel).
    on : Axes, Figure, SubFigure, or None
        Matplotlib target on which to draw the plot. If None, a new figure is created.
    group : {"posterior", "prior"}
        Group in `idata` containing the parameter draws. Default is "posterior".

    Returns
    -------
    Figure
        A Matplotlib Figure. In Jupyter notebooks, the figure automatically displays.
        In scripts, call `.show()` to display it. The returned Figure can be customized
        through its axes (e.g., `figure.axes[0].set_title(...)`).

    Raises
    ------
    ValueError
        If more than 3 conditional variables are provided without averaging.

    Examples
    --------
    >>> bmb.interpret.plot_predictions(model, idata, conditional="x", target="variance")
    """
    _warn_deprecated_sample_new_groups(sample_new_groups)

    var_names = _determine_plot_vars(conditional, average_by, model.data)

    result = predictions(
        model=model,
        idata=idata,
        conditional=conditional,
        average_by=average_by,
        average_scale=average_scale,
        target=target,
        use_hdi=use_hdi,
        prob=prob,
        transforms=transforms,
        group=group,
    )

    df_plot = result.summary
    dim_columns = _extract_dim_columns(df_plot, var_names)

    # Extract original variable names from dimension columns for plotting without `dim` suffix.
    for column in dim_columns:
        new_column = column.replace("_dim", "")
        var_names.append(new_column)
        df_plot[new_column] = df_plot[column]

    plot_config = PlottingConfig.from_params(var_names, subplot_kwargs, fig_kwargs)

    return plot(df_plot, plot_config, on=on)


def comparisons(
    model: Model,
    idata: DataTree,
    wrt: str | dict[str, ConditionalValues] | None = None,
    conditional: str | list[str] | dict[str, ConditionalValues] | None = None,
    average_by: str | list[str] | None = None,
    average_first: bool = False,
    average_scale: str = "response",
    target: str = "mean",
    comparison: Callable[[DataArray, DataArray], DataArray] | str = "diff",
    use_hdi: bool = True,
    prob: float | list[float] | None = az.rcParams["stats.ci_prob"],
    transforms: dict | None = None,
    sample_new_groups: bool | None = None,
    group: str = "posterior",
    *,
    contrast: str | dict[str, ConditionalValues] | None = None,
) -> Result:
    """Compute conditional adjusted comparisons.

    Parameters
    ----------
    model : Model
        The Bambi model.
    idata : DataTree
        DataTree object containing prior or posterior samples.
    wrt : str or dict[str, ConditionalValues]
        Variable to compare. Pass a dictionary to specify values in order.
        For `wrt={"plan": ["A", "B"]}`, A is the reference and B is the alternative.
        With more than two values, Bambi compares all pairs in the given order.
    conditional : str, list[str], dict[str, ConditionalValues], or None
        Variables to condition on for comparisons.
    average_by : str, list[str], or None
        Variables to average comparisons over.
    average_first : bool
        If `False` (default), compare individual predictions across values of
        `wrt` and then average the comparisons.
        If `True`, average the predictions for each value of `wrt` and then compare the averages.
        In both cases, averaging is performed within each draw over the observations specified
        by `average_by`. Setting `average_first=True` requires `average_by`.
    average_scale : {"response", "link"}
        By default, average on the response scale.
        With `"link"`, apply the link before averaging and the inverse link before comparing.
        This requires `average_first=True` and a parameter with a link, such as `target="p"`.
    target : str
        Which quantity to extract. `"mean"` (default) or `"variance"` for the conditional mean
        or variance of the response. Pass the response variable name (e.g. `"mpg"`) for
        predictive samples. Pass a distributional component name (e.g. `"sigma"`) for
        draws of that component.
    comparison : Callable[[DataArray, DataArray], DataArray] or str
        Comparison function or string name. Built-in options: "diff" (difference),
        "ratio" (ratio), "lift" (relative difference), "odds_ratio" (ratio of odds).
        Default is "diff". Both "ratio" and "lift" require a nonzero reference.
        Use "odds_ratio" with probabilities strictly between 0 and 1.
        Custom functions should accept (reference, contrast) DataArrays and return a DataArray.
    use_hdi : bool
        Whether to use highest density interval. Default is True.
    prob : float or list[float] or None
        Probability or list of probabilities for credible intervals. Default is from
        arviz rcParams. When a list is provided, multiple nested intervals are computed.
        Pass None to omit credible intervals.
    transforms : dict or None
        Transform each comparison before averaging it.
        With `average_first=True`, transform the comparison of the averages.
    sample_new_groups : bool or None
        Deprecated and has no effect. Bambi automatically determines how to predict for new
        groups based on the type of group. Default is None.
    group : {"posterior", "prior"}
        Group in `idata` containing the parameter draws. Default is "posterior".
    contrast : str or dict[str, ConditionalValues]
        Deprecated alias for `wrt`.

    Returns
    -------
    Result
        A named tuple with `.summary` (DataFrame of summary statistics) and
        `.draws` (DataTree of raw draws).
        For either moment, `.draws.moments["mean"]` and `.draws.moments["variance"]`
        contain both moments for each prediction row before further calculations.

    Raises
    ------
    NotImplementedError
        If the requested moment is unavailable for this response or family.
    ValueError
        If any prob value is not between 0 and 1.
    TypeError
        If comparison is not a callable or valid string.

    Examples
    --------
    >>> bmb.interpret.comparisons(model, idata, wrt={"x": [0, 1]}, target="variance")
    """
    _warn_deprecated_sample_new_groups(sample_new_groups)

    if contrast is not None:
        if wrt is not None:
            raise TypeError("Pass only 'wrt', not both 'wrt' and 'contrast'.")
        warnings.warn("'contrast' is deprecated. Use 'wrt' instead.", FutureWarning, stacklevel=2)
        wrt = contrast
    elif wrt is None:
        raise TypeError("Missing required argument 'wrt'.")

    prob = validate_prob(prob)

    if average_first and average_by is None:
        raise ValueError('With average_first=True, set average_by="all" or specify a column.')

    if average_scale == "response":
        link = None
    elif average_scale == "link":
        if not average_first:
            raise ValueError('With average_scale="link", set average_first=True.')
        link = model.family.link.get(target)
        if (
            link is None
            or link.link is None
            or resolve_target(model, target).predict_kind != "response_params"
        ):
            raise ValueError(
                'With average_scale="link", specify a parameter with a link, e.g. target="p".'
            )
    else:
        raise ValueError("'average_scale' must be either 'response' or 'link'.")

    comparison_fn = get_comparison_func(comparison)
    con = ComparisonVariable.from_param(model.data, wrt)

    compare_idata, preds_data, context_columns, var, pred_group, response_transform = (
        _build_predictions(
            model,
            idata,
            con.variable,
            conditional,
            target,
            transforms,
            group,
        )
    )

    # Every value of `wrt` uses the same rows of the other covariates.
    context_rows = preds_data[con.variable.name] == con.variable.iloc[0]
    context_data = preds_data.loc[context_rows, context_columns]

    compared_draws = compare(
        compare_idata,
        con,
        var,
        pred_group,
        comparison_fn,
        context_data=context_data,
        average_by=average_by if average_first else None,
        link=link,
    )

    summary_data = context_data
    if average_first:
        # Match the group order used by `_average_draws` inside `compare`.
        if average_by == "all":
            summary_data = pd.DataFrame(index=[0])
        else:
            grouped = context_data.groupby(average_by, observed=True)
            summary_data = grouped.size().index.to_frame(index=False)

    summaries = []
    for pair, draws in compared_draws.items():
        # Transform the comparison before averaging it across rows, if still needed.
        draws = response_transform(draws)
        if average_by is not None and not average_first:
            draws, summary_data = _average_draws(draws, context_data, average_by)

        stats = get_summary_stats(draws, prob, use_hdi)
        summary = _join_prediction_data(summary_data, stats)

        # In grouped summaries, show the pair and response dimensions before the group columns.
        if average_by is not None:
            for column in reversed(_extract_dim_columns(stats, [])):
                summary.insert(0, column, summary.pop(column))
            summary.insert(0, "value", pair)
        else:
            summary.insert(len(context_columns), "value", pair)
        summaries.append(summary)

    summary_df = pd.concat(summaries)
    if average_by is None:
        # Keep each row's comparisons together in the order the pairs were generated.
        summary_df = summary_df.sort_index(kind="stable")
    summary_df = summary_df.reset_index(drop=True)

    # Add summary metadata
    estimate_type = comparison if isinstance(comparison, str) else comparison.__name__
    summary_df.insert(0, "term", con.variable.name)
    summary_df.insert(1, "estimate_type", estimate_type)

    return Result(summary=summary_df, draws=compare_idata)


def plot_comparisons(
    model: Model,
    idata: DataTree,
    wrt: str | dict[str, ConditionalValues] | None = None,
    conditional: str | list[str] | dict[str, ConditionalValues] | None = None,
    average_by: str | list | None = None,
    average_first: bool = False,
    average_scale: str = "response",
    target: str = "mean",
    comparison: Callable[[DataArray, DataArray], DataArray] | str = "diff",
    use_hdi: bool = True,
    prob: float | list[float] | None = az.rcParams["stats.ci_prob"],
    transforms: dict | None = None,
    sample_new_groups: bool | None = None,
    fig_kwargs: dict[str, Any] | None = None,
    subplot_kwargs: dict[str, str] | None = None,
    on: Axes | Figure | SubFigure | None = None,
    group: str = "posterior",
    *,
    contrast: str | dict[str, ConditionalValues] | None = None,
) -> Figure:
    """Plot conditional adjusted comparisons.

    Parameters
    ----------
    model : Model
        The Bambi model.
    idata : DataTree
        DataTree object containing prior or posterior samples.
    wrt : str or dict[str, ConditionalValues]
        Variable to compare. Pass a dictionary to specify values in order.
        For `wrt={"plan": ["A", "B"]}`, A is the reference and B is the alternative.
        With more than two values, Bambi compares all pairs in the given order.
    conditional : str, list[str], dict[str, ConditionalValues], or None
        Variables to condition on for comparisons.
    average_by : str or list or None
        Variables to average comparisons over.
    average_first : bool
        If `False` (default), compare individual predictions across values of
        `wrt` and then average the comparisons.
        If `True`, average the predictions for each value of `wrt` and then compare the averages.
        In both cases, averaging is performed within each draw over the observations specified
        by `average_by`. Setting `average_first=True` requires `average_by`.
    average_scale : {"response", "link"}
        By default, average on the response scale.
        With `"link"`, apply the link before averaging and the inverse link before comparing.
        This requires `average_first=True` and a parameter with a link, such as `target="p"`.
    target : str
        Which quantity to extract. `"mean"` (default) or `"variance"` for the conditional mean
        or variance of the response. Pass the response variable name (e.g. `"mpg"`) for
        predictive samples. Pass a distributional component name (e.g. `"sigma"`) for
        draws of that component.
    comparison : Callable[[DataArray, DataArray], DataArray] or str
        Comparison function or string name. Built-in options: "diff" (difference),
        "ratio" (ratio), "lift" (relative difference), "odds_ratio" (ratio of odds).
        Default is "diff". Both "ratio" and "lift" require a nonzero reference.
        Use "odds_ratio" with probabilities strictly between 0 and 1.
    use_hdi : bool
        Whether to use highest density interval. Default is True.
    prob : float or list[float] or None
        Probability or list of probabilities for credible intervals. Default is from
        arviz rcParams. When a list is provided, nested bands with decreasing opacity
        are drawn. Pass None to omit bands.
    transforms : dict or None
        Transform each comparison before averaging it.
        With `average_first=True`, transform the comparison of the averages.
    sample_new_groups : bool or None
        Deprecated and has no effect. Bambi automatically determines how to predict for new
        groups based on the type of group. Default is None.
    fig_kwargs : dict or None
        Additional keyword arguments for figure customization.
        Use the 'theme' key to pass a dictionary of matplotlib rc parameters.
    subplot_kwargs : dict[str, str] or None
        Overrides default plotting sequence (main, group, panel).
    on : Axes, Figure, SubFigure, or None
        Matplotlib target on which to draw the plot. If None, a new figure is created.
    group : {"posterior", "prior"}
        Group in `idata` containing the parameter draws. Default is "posterior".
    contrast : str or dict[str, ConditionalValues]
        Deprecated alias for `wrt`.

    Returns
    -------
    Figure
        A Matplotlib Figure. In Jupyter notebooks, the figure automatically displays.
        In scripts, call `.show()` to display it. The returned Figure can be customized
        through its axes (e.g., `figure.axes[0].set_title(...)`).

    Raises
    ------
    ValueError
        If more than 3 conditional variables are provided without averaging.

    Examples
    --------
    >>> bmb.interpret.plot_comparisons(model, idata, "x", "z", target="variance")
    """
    _warn_deprecated_sample_new_groups(sample_new_groups)

    if contrast is not None:
        if wrt is not None:
            raise TypeError("Pass only 'wrt', not both 'wrt' and 'contrast'.")
        warnings.warn("'contrast' is deprecated. Use 'wrt' instead.", FutureWarning, stacklevel=2)
        wrt = contrast
    elif wrt is None:
        raise TypeError("Missing required argument 'wrt'.")

    var_names = _determine_plot_vars(conditional, average_by, model.data)

    result = comparisons(
        model=model,
        idata=idata,
        wrt=wrt,
        conditional=conditional,
        average_by=average_by,
        average_first=average_first,
        average_scale=average_scale,
        target=target,
        comparison=comparison,
        use_hdi=use_hdi,
        prob=prob,
        transforms=transforms,
        group=group,
    )

    df_plot = result.summary
    dim_columns = _extract_dim_columns(df_plot, var_names)

    # Extract original variable names from dimension columns for plotting without `dim` suffix.
    for column in dim_columns:
        new_column = column.replace("_dim", "")
        var_names.append(new_column)
        df_plot[new_column] = df_plot[column]

    pair_labels = df_plot["value"].str.replace("_vs_", " vs ", regex=False)
    pair_order = pair_labels.unique()
    df_plot["value"] = pd.Categorical(pair_labels, categories=pair_order)
    ylabel = df_plot["estimate_type"].iat[0]

    if len(pair_order) == 1 and average_by != "all":
        # When the same pair is compared at every x value, label it once on the y-axis.
        ylabel = f"{ylabel} ({pair_order[0]})"
    elif len(var_names) == 3 and subplot_kwargs is None:
        # The x-axis, color and panel are already in use. Split each panel by pair.
        panel = var_names[-1]
        df_plot[panel] = df_plot[panel].astype(str) + " (" + pair_labels + ")"
    else:
        # Use the next available position. With `average_by="all"`, this is the x-axis.
        var_names.append("value")

    fig_kwargs = {"ylabel": ylabel, **(fig_kwargs or {})}
    plot_config = PlottingConfig.from_params(var_names, subplot_kwargs, fig_kwargs)

    return plot(df_plot, plot_config, on=on)


def slopes(
    model: Model,
    idata: DataTree,
    wrt: str | dict[str, float | int],
    conditional: str | list[str] | dict[str, ConditionalValues] | None = None,
    average_by: str | list[str] | None = None,
    eps: float = 1e-4,
    slope: str | Callable[[DataArray, DataArray, DataArray], DataArray] = "dydx",
    target: str = "mean",
    use_hdi: bool = True,
    prob: float | list[float] | None = az.rcParams["stats.ci_prob"],
    transforms: dict | None = None,
    sample_new_groups: bool | None = None,
    group: str = "posterior",
) -> Result:
    """Compute conditional adjusted slopes.

    Slopes are computed using finite differences. The wrt variable is evaluated at
    [x, x + eps] and the slope is approximated as (f(x + eps) - f(x)) / eps.

    Parameters
    ----------
    model : Model
        The Bambi model.
    idata : DataTree
        DataTree object containing prior or posterior samples.
    wrt : str or dict
        The predictor variable to compute the slope with respect to. Either a variable
        name (uses mean/mode as evaluation point) or a single-entry dict mapping
        variable name to a specific evaluation point.
    conditional : str, list[str], dict[str, ConditionalValues], or None
        Variables to condition on for slopes.
    average_by : str, list or None
        Variables to average slopes over.
    eps : float
        Perturbation size for finite differencing. Default is 1e-4.
    slope : str or Callable[[DataArray, DataArray, DataArray], DataArray]
        Slope function or string name. Built-in options: "dydx" (unit/unit),
        "eyex" (percent/percent), "eydx" (percent/unit), "dyex" (unit/percent).
        Default is "dydx". Custom functions should accept (derivative, x, y) DataArrays
        and return a DataArray.
    target : str
        Which quantity to extract. `"mean"` (default) or `"variance"` for the conditional mean
        or variance of the response. Pass the response variable name (e.g. `"mpg"`) for
        predictive samples. Pass a distributional component name (e.g. `"sigma"`) for
        draws of that component.
    use_hdi : bool
        Whether to use highest density interval. Default is True.
    prob : float or list[float] or None
        Probability or list of probabilities for credible intervals. Default is from
        arviz rcParams. When a list is provided, multiple nested intervals are computed.
        Pass None to omit credible intervals.
    transforms : dict or None
        Dictionary of transformations to apply to predictions before differencing.
    sample_new_groups : bool or None
        Deprecated and has no effect. Bambi automatically determines how to predict for new
        groups based on the type of group. Default is None.
    group : {"posterior", "prior"}
        Group in `idata` containing the parameter draws. Default is "posterior".

    Returns
    -------
    Result
        A named tuple with `.summary` (DataFrame of summary statistics) and
        `.draws` (DataTree of raw draws).
        For either moment, `.draws.moments["mean"]` and `.draws.moments["variance"]`
        contain both moments for each prediction row before further calculations.

    Raises
    ------
    NotImplementedError
        If the requested moment is unavailable for this response or family.
    ValueError
        If any prob value is not between 0 and 1.
    TypeError
        If slope is not a callable or valid string.

    Examples
    --------
    >>> bmb.interpret.slopes(model, idata, wrt="x", target="variance")
    """
    _warn_deprecated_sample_new_groups(sample_new_groups)

    prob = validate_prob(prob)

    slope_fn = get_slope_func(slope)
    wrt_var = SlopeVariable.from_param(model.data, wrt, eps)

    compare_idata, preds_data, context_columns, var, pred_group, response_transform = (
        _build_predictions(
            model,
            idata,
            wrt_var.variable,
            conditional,
            target,
            transforms,
            group,
        )
    )

    # Compute finite-differences
    x_val = wrt_var.variable.iloc[0]
    x_eps_val = wrt_var.variable.iloc[1]

    y_at_x = filter_draws(x_val, compare_idata, pred_group, var, wrt_var.variable)
    y_at_x_eps = filter_draws(x_eps_val, compare_idata, pred_group, var, wrt_var.variable)

    # Apply response transform before differencing
    y_at_x = response_transform(y_at_x)
    y_at_x_eps = response_transform(y_at_x_eps)

    dydx = (y_at_x_eps - y_at_x) / eps

    # Apply slope type scaling
    x_draws = xr.full_like(y_at_x, x_val)
    scaled_draws = slope_fn(dydx, x_draws, y_at_x)

    # Average within each draw (if requested), then compute summary statistics
    context_rows = preds_data[wrt_var.variable.name] == x_val
    summary_data = preds_data.loc[context_rows, context_columns]
    if average_by is not None:
        scaled_draws, summary_data = _average_draws(scaled_draws, summary_data, average_by)
    stats = get_summary_stats(scaled_draws, prob, use_hdi)

    estimate_type = slope if isinstance(slope, str) else slope.__name__

    summary_df = aggregate(
        data=_join_prediction_data(summary_data, stats),
        by=average_by,
        preserve=_extract_dim_columns(stats, []),
    )

    # Add summary metadata
    summary_df.insert(0, "term", wrt_var.variable.name)
    summary_df.insert(1, "estimate_type", estimate_type)
    summary_df.insert(2, "value", wrt_var.variable.iloc[0])

    return Result(summary=summary_df, draws=compare_idata)


def plot_slopes(
    model: Model,
    idata: DataTree,
    wrt: str | dict[str, float | int],
    conditional: str | list[str] | dict[str, ConditionalValues] | None = None,
    average_by: str | list[str] | None = None,
    eps: float = 1e-4,
    slope: str | Callable[[DataArray, DataArray, DataArray], DataArray] = "dydx",
    target: str = "mean",
    use_hdi: bool = True,
    prob: float | list[float] | None = az.rcParams["stats.ci_prob"],
    transforms: dict | None = None,
    sample_new_groups: bool | None = None,
    fig_kwargs: dict[str, Any] | None = None,
    subplot_kwargs: dict[str, str] | None = None,
    on: Axes | Figure | SubFigure | None = None,
    group: str = "posterior",
) -> Figure:
    """Plot conditional adjusted slopes.

    Parameters
    ----------
    model : Model
        The Bambi model.
    idata : DataTree
        DataTree object containing prior or posterior samples.
    wrt : str or dict
        The predictor variable to compute the slope with respect to.
    conditional : str, list[str], dict[str, ConditionalValues], or None
        Variables to condition on for slopes.
    average_by : str or list[str] or None
        Variables to average slopes over.
    eps : float
        Perturbation size for finite differencing. Default is 1e-4.
    slope : Callable[[DataArray, DataArray, DataArray], DataArray] or str
        Slope function or string name. Built-in options: "dydx" (unit/unit),
        "eyex" (percent/percent), "eydx" (percent/unit), "dyex" (unit/percent).
        Default is "dydx".
    target : str
        Which quantity to extract. `"mean"` (default) or `"variance"` for the conditional mean
        or variance of the response. Pass the response variable name (e.g. `"mpg"`) for
        predictive samples. Pass a distributional component name (e.g. `"sigma"`) for
        draws of that component.
    use_hdi : bool
        Whether to use highest density interval. Default is True.
    prob : float or list[float] or None
        Probability or list of probabilities for credible intervals. Default is from
        arviz rcParams. When a list is provided, nested bands with decreasing opacity
        are drawn. Pass None to omit bands.
    transforms : dict or None
        Dictionary of transformations to apply to predictions before differencing.
    sample_new_groups : bool or None
        Deprecated and has no effect. Bambi automatically determines how to predict for new
        groups based on the type of group. Default is None.
    fig_kwargs : dict or None
        Additional keyword arguments for figure customization.
        Use the 'theme' key to pass a dictionary of matplotlib rc parameters.
    subplot_kwargs : dict[str, str] or None
        Overrides default plotting sequence (main, group, panel).
    on : Axes, Figure, SubFigure, or None
        Matplotlib target on which to draw the plot. If None, a new figure is created.
    group : {"posterior", "prior"}
        Group in `idata` containing the parameter draws. Default is "posterior".

    Returns
    -------
    Figure
        A Matplotlib Figure. In Jupyter notebooks, the figure automatically displays.
        In scripts, call `.show()` to display it. The returned Figure can be customized
        through its axes (e.g., `figure.axes[0].set_title(...)`).

    Raises
    ------
    ValueError
        If more than 3 conditional variables are provided without averaging.

    Examples
    --------
    >>> bmb.interpret.plot_slopes(model, idata, wrt="x", conditional="z", target="variance")
    """
    _warn_deprecated_sample_new_groups(sample_new_groups)

    var_names = _determine_plot_vars(conditional, average_by, model.data)

    result = slopes(
        model=model,
        idata=idata,
        wrt=wrt,
        conditional=conditional,
        average_by=average_by,
        eps=eps,
        slope=slope,
        target=target,
        use_hdi=use_hdi,
        prob=prob,
        transforms=transforms,
        group=group,
    )

    df_plot = result.summary
    dim_columns = _extract_dim_columns(df_plot, var_names)

    # Extract original variable names from dimension columns for plotting without `dim` suffix.
    for column in dim_columns:
        new_column = column.replace("_dim", "")
        var_names.append(new_column)
        df_plot[new_column] = df_plot[column]

    plot_config = PlottingConfig.from_params(var_names, subplot_kwargs, fig_kwargs)

    return plot(df_plot, plot_config, on=on)
