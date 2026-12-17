from itertools import combinations, pairwise

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr

from bambi.interpret.effects import get_summary_stats
from bambi.interpret.types import Result
from bambi.interpret.validate import validate_prob
from bambi.utils import listify


def contrast(
    result: Result,
    method: str,
    wrt: str | None = None,
    by: str | list[str] | None = None,
    prob: float | list[float] | None = az.rcParams["stats.ci_prob"],
    use_hdi: bool = True,
) -> Result:
    """Compute linear contrasts of predictions, comparisons, or slopes.

    Each contrast uses the joint draws behind the rows of `result.summary`.
    Bambi computes the difference within each draw before summarizing it.

    Parameters
    ----------
    result : Result
        Output of `predictions()`, `comparisons()`, or `slopes()`.
    method : {"pairwise", "reference", "consecutive"}
        Compare all pairs, each level with the first, or each level with the
        preceding one. Bambi subtracts the earlier level from the later one
        in the order they first appear in `result.summary`.
    wrt : str or None
        Column whose levels to contrast. Omit it when only one column varies
        within groups, apart from the estimates and interval bounds.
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

    # The order of first appearance determines which level is subtracted.
    levels = summary[wrt].unique()
    if len(levels) < 2:
        raise ValueError(f"At least two levels of '{wrt}' are required.")

    match method:
        case "pairwise":
            pairs = combinations(levels, 2)
        case "reference":
            pairs = [(levels[0], level) for level in levels[1:]]
        case "consecutive":
            pairs = pairwise(levels)
        case _:
            raise ValueError("Choose 'pairwise', 'reference', or 'consecutive' for 'method'.")

    # Use the same direction for every group, even if their rows are ordered differently.
    pairs = list(pairs)
    rows = []
    differences = []
    for _, group in groups:
        if len(group) != len(levels) or not group[wrt].is_unique:
            raise ValueError(f"Expected one row per level of '{wrt}' in each group. Check 'by'.")

        # Group indices still point to the original rows in the joint draws.
        positions = dict(zip(group[wrt], group.index))
        labels = group[by].iloc[0].to_dict()
        for ref, alt in pairs:
            rows.append({**labels, "contrast": f"{alt} - {ref}"})
            ref_draws = estimates.data[..., positions[ref]]
            alt_draws = estimates.data[..., positions[alt]]
            differences.append(alt_draws - ref_draws)

    values = xr.DataArray(
        np.stack(differences, axis=-1),
        dims=("chain", "draw", "__obs__"),
        coords={"chain": estimates.chain, "draw": estimates.draw},
    )
    # Summarize after subtraction to preserve the dependence between estimates.
    stats = get_summary_stats(values, prob, use_hdi)

    # Share the original predictions while keeping the input result's estimates intact.
    draws = result.draws.copy(deep=False)
    draws["estimates"] = values.rename(__obs__="row").to_dataset(name="estimate")
    return Result(summary=pd.DataFrame(rows).join(stats), draws=draws)
