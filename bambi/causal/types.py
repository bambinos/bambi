from typing import NamedTuple

import pandas as pd
import xarray as xr


class CausalResult(NamedTuple):
    """Results of a causal analysis.

    Attributes
    ----------
    summary : pandas.DataFrame
        One row per reported intervention and stratum, with the posterior mean,
        credible intervals, reference population size and sum of weights.
    draws : xarray.DataTree
        Position `i` along `"__obs__"` in `draws["effects"]["estimate"]` contains
        the draws for `summary.iloc[i]`. The `"intervention"` and `"stratum"`
        dimensions of `draws["standardized"]["mean"]` identify the population
        means used in each comparison, including the reference mean.
        Both arrays retain the `"chain"` and `"draw"` dimensions.
    metadata : dict
        Estimand, method, treatment, outcome, intervention values, comparison
        and whether group-specific effects were included. For `ate()`, the
        `"estimand"` key is `"ate"` by default and `"gate"` when `by` is supplied.

    Examples
    --------
    >>> from bambi import causal
    >>> result = causal.ate(model, idata, "treatment")
    >>> result.summary.iloc[0]
    >>> result.draws["effects"]["estimate"].isel(__obs__=0)
    """

    summary: pd.DataFrame
    draws: xr.DataTree
    metadata: dict
