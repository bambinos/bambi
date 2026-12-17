from itertools import combinations, pairwise
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr

from bambi.interpret.types import Result
from bambi.interpret.utils import summarize_draws
from bambi.interpret.validate import validate_prob
from bambi.utils import listify


def contrast(
    result: Result,
    method: str | dict[str, dict[Any, float]],
    wrt: str | None = None,
    by: str | list[str] | None = None,
    prob: float | list[float] | None = az.rcParams["stats.ci_prob"],
    use_hdi: bool = True,
) -> Result:
    """Compute linear contrasts of predictions, comparisons, or slopes.

    Each contrast uses the joint draws behind the rows of `result.summary`.
    Bambi computes the contrast within each draw before summarizing it.

    Parameters
    ----------
    result : Result
        Output of `predictions()`, `comparisons()`, or `slopes()`.
    method : {"pairwise", "reference", "consecutive"} or dict
        Compare all pairs, each level with the first, or each level with the preceding one.
        Bambi subtracts the earlier level from the later one in the order they first appear in
        `result.summary`.

        For custom contrasts, map each contrast name to a dictionary of coefficients by level.
        Bambi computes the weighted sum of the estimates within each draw.
        Coefficients must sum to zero for each contrast. Omitted levels have weight zero.
        For example, `{"A": -0.5, "B": -0.5, "C": 1}` subtracts the average of A and B from C.
    wrt : str or None
        Column whose levels to contrast. Omit it when only one column varies within groups,
        apart from the estimates and interval bounds.
    by : str, list[str], or None
        Compute contrasts separately for each combination of these columns.
        Each group must have one row per level of `wrt`.
    prob : float, list[float], or None
        Probability or probabilities for credible intervals. Pass `None` to omit them.
    use_hdi : bool
        Use highest density intervals by default or `False` for equal-tailed intervals.

    Returns
    -------
    Result
        `summary` gives the contrast labels, estimates and requested intervals.
        `draws.estimates["estimate"].isel(row=i)` contains the draws for `summary.iloc[i]`.

    Examples
    --------
    Compare the predicted probability of cancellation across plans in each region.

    >>> preds = bmb.interpret.predictions(model, idata, conditional=["plan", "region"])
    >>> bmb.interpret.contrast(preds, method="pairwise", wrt="plan", by="region")

    Compare plan C with the average of plans A and B in each region.

    >>> method = {"C vs average of A and B": {"A": -0.5, "B": -0.5, "C": 1}}
    >>> bmb.interpret.contrast(preds, method=method, wrt="plan", by="region")

    Compare the slope with respect to age across education levels.

    >>> slopes = bmb.interpret.slopes(model, idata, wrt="age", conditional="education")
    >>> bmb.interpret.contrast(slopes, method="reference")

    Compute the change in the difference between plans from one period to the next.

    >>> changes = bmb.interpret.comparisons(
    ...     model, idata, wrt={"plan": ["A", "B"]}, conditional={"period": [0, 1]}
    ... )
    >>> bmb.interpret.contrast(changes, method="consecutive")

    See Also
    --------
    comparisons : Compare predictions at different values of a covariate.
    """
    prob = validate_prob(prob)
    summary = result.summary
    estimates = result.draws.estimates["estimate"]

    by = listify(by)
    if by:
        groups = summary.groupby(by, observed=True, sort=False, dropna=False)
    else:
        # Treat the entire summary as a single group.
        groups = [(None, summary)]

    if wrt is None:
        # Only columns that vary within a group can distinguish its profiles.
        counts = groups.nunique().max() if by else summary.nunique()
        candidates = []
        for col in counts[counts > 1].index:
            if col == "estimate":
                continue
            if col.startswith(("lower_", "upper_")) and col.endswith("%"):
                continue
            candidates.append(col)

        if len(candidates) != 1:
            raise ValueError("Specify 'wrt' to identify the levels to contrast.")
        wrt = candidates[0]

    levels = summary[wrt].unique()
    if len(levels) < 2:
        raise ValueError(f"At least two levels of '{wrt}' are required.")

    if isinstance(method, dict):
        contrasts = method
        if not contrasts:
            raise ValueError("Provide at least one contrast.")

        known_levels = set(levels)
        for name, weights in contrasts.items():
            if not isinstance(weights, dict) or not weights:
                raise ValueError(f"Specify coefficients by level for '{name}'.")
            unknown = weights.keys() - known_levels
            if unknown:
                raise ValueError(f"Unknown levels of '{wrt}' in '{name}': {unknown}")
            if not np.isclose(sum(weights.values()), 0):
                raise ValueError(f"Coefficients for '{name}' must sum to zero.")
    else:
        # The order of first appearance determines which level is subtracted.
        match method:
            case "pairwise":
                pairs = combinations(levels, 2)
            case "reference":
                pairs = [(levels[0], level) for level in levels[1:]]
            case "consecutive":
                pairs = pairwise(levels)
            case _:
                raise ValueError(
                    "Choose 'pairwise', 'reference', 'consecutive', or a dictionary for 'method'."
                )
        # Express each difference as a linear contrast, just like a custom contrast.
        contrasts = {}
        for ref, alt in pairs:
            contrasts[f"{alt} - {ref}"] = {ref: -1, alt: 1}

    rows = []
    contrast_draws = []
    for _, group in groups:
        if len(group) != len(levels) or not group[wrt].is_unique:
            raise ValueError(f"Expected one row per level of '{wrt}' in each group. Check 'by'.")

        # Levels can appear in a different order in each group.
        draws_by_level = {}
        for row, level in group[wrt].items():
            draws_by_level[level] = estimates.data[..., row]

        labels = group[by].iloc[0].to_dict()
        for name, weights in contrasts.items():
            weighted_sum = 0
            for level, weight in weights.items():
                weighted_sum = weighted_sum + weight * draws_by_level[level]

            rows.append({**labels, "contrast": name})
            contrast_draws.append(weighted_sum)

    values = xr.DataArray(
        np.stack(contrast_draws, axis=-1),
        dims=("chain", "draw", "__obs__"),
        coords={"chain": estimates.chain, "draw": estimates.draw},
    )
    summary, contrast_estimates = summarize_draws(values, pd.DataFrame(rows), prob, use_hdi)

    # Share the original predictions while keeping the input result's estimates intact.
    draws = result.draws.copy(deep=False)
    draws["estimates"] = contrast_estimates.to_dataset(name="estimate")
    return Result(summary=summary, draws=draws)
