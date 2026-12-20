from typing import Any, NamedTuple

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr
from pandas import DataFrame
from xarray import DataArray

from bambi.models import Model


class TargetInfo(NamedTuple):
    """Information regarding which type of prediction is required based on a `target`.

    `interpret` allows users to plot target quantities such as posterior parameters
    or posterior predictive samples.

    Parameters
    ----------
    response_name : str
        Key for transforms dict lookup
    var_name : str
        Variable name to extract from idata[group]
    group : str
        `predictions` or `moments`
    predict_kind : str or None
        `response_params` or `response` — passed to model.predict()
        `None` for the conditional mean or variance of the response.
    """

    response_name: str
    var_name: str
    group: str
    predict_kind: str | None


def create_datatree(preds_idata: xr.DataTree, preds_data: DataFrame) -> xr.DataTree:
    """Create a new DataTree object by replacing the observed_data group with the
    `preds_data`.

    Parameters
    ----------
    preds_idata : DataTree
        The DataTree object containing prior or posterior samples.
    preds_data : DataFrame
        The DataFrame to use as the new observed_data group.

    Returns
    -------
    DataTree
        A new DataTree object with the observed_data group replaced by preds_data.

    Raises
    ------
    ValueError
        If the DataTree object does not contain a 'data', 'observed_data', or 'prior' group.
    NotImplementedError
        If the DataTree object has more than one coordinate.
    """
    new_grid_idata = preds_idata.copy()
    xr_df = xr.Dataset.from_dataframe(preds_data)

    if "data" in new_grid_idata.children:
        coordinate_name = list(new_grid_idata["data"].coords)
        # Delete the pandas-based data group and add the preds xr.Dataset
        del new_grid_idata["data"]
        new_grid_idata["data"] = xr_df
    elif "observed_data" in new_grid_idata.children:
        coordinate_name = list(new_grid_idata["observed_data"].coords)
        # Delete the pandas-based observed_data group and add the preds xr.Dataset
        del new_grid_idata["observed_data"]
        new_grid_idata["observed_data"] = xr_df
        new_grid_idata["data"] = new_grid_idata["observed_data"].dataset
    elif "prior" in new_grid_idata.children:
        # A prior-only DataTree has no observed response to supply the observation dimension.
        new_grid_idata["data"] = xr_df.rename({"index": "__obs__"})
        return new_grid_idata
    else:
        raise ValueError("DataTree object does not contain a 'data' or 'observed_data' group.")

    if len(coordinate_name) > 1:
        raise NotImplementedError("Only one coordinate is currently supported.")
    coordinate_name = coordinate_name[0]

    # Rename index to match coordinate name in other DataTree groups.
    data_group = new_grid_idata["data"].dataset
    if "index" in data_group.dims and coordinate_name != "index":
        new_grid_idata["data"] = data_group.rename({"index": coordinate_name})
        if "observed_data" in new_grid_idata.children:
            new_grid_idata["observed_data"] = new_grid_idata["data"].dataset

    return new_grid_idata


def resolve_target(model: Model, target: str) -> TargetInfo:
    """Resolve the target parameter into the arguments required to pass to the predict
    or moments method of a Bambi model.

    Parameters
    ----------
    model : Model
        The fitted Bambi model.
    target : str
        Which quantity to extract. `"mean"` or `"variance"` for the conditional mean
        or variance of the response. Pass the response variable name (e.g. `"mpg"`) for
        predictive samples. Pass a distributional component name (e.g. `"sigma"`) for
        draws of that component.

    Returns
    -------
    TargetInfo
        A named tuple with `response_name`, `var_name`, `group`, and `predict_kind`.
    """
    response_name = model.response_term.label
    match target:
        case "mean" | "variance":
            return TargetInfo(response_name, target, "moments", None)
        case t if t == response_name:
            return TargetInfo(response_name, response_name, "predictions", "response")
        case _:
            parameter = model.parameters[target]
            return TargetInfo(
                parameter.label if parameter.alias else response_name,
                parameter.label,
                "predictions",
                "response_params",
            )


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


def summarize_draws(
    draws: DataArray,
    data: DataFrame,
    prob: list[float],
    use_hdi: bool,
    average_by: str | list[str] | None = None,
) -> tuple[DataFrame, DataArray]:
    """Return the summary and the draws underlying each row.

    Each observation contributes one row per response level. Grouped predictions
    and slopes list all groups within each response level.
    """
    draws = draws.transpose("chain", "draw", "__obs__", ...)
    response_dims = list(draws.dims[3:])
    if average_by is not None and response_dims:
        # Put groups last so they stay together within each response level when stacked.
        draws = draws.sortby(response_dims).transpose("chain", "draw", ..., "__obs__")

    # Use row positions because the original data may have repeated index labels.
    draws = draws.assign_coords(__obs__=np.arange(len(data)))
    estimates = draws.stack(row=draws.dims[2:], create_index=False)
    # The stacked observation coordinates identify the profile for each summary row.
    profiles = data.iloc[estimates["__obs__"].values].reset_index(drop=True)

    stats = get_summary_stats(draws, prob, use_hdi)
    if average_by is not None and response_dims:
        # Keep response labels ahead of group columns in the summary.
        profiles = pd.concat([stats[response_dims], profiles], axis=1)
        stats = stats.drop(columns=response_dims)

    return profiles.join(stats), estimates.reset_coords(drop=True)


def identity(x: Any) -> Any:
    """Identity function that returns its input unchanged.

    Parameters
    ----------
    x : Any
        Input value.

    Returns
    -------
    Any
        The same value as the input.
    """
    return x
