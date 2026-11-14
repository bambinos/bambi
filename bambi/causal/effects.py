from collections.abc import Mapping
from itertools import product

import numpy as np
import pandas as pd
import xarray as xr

from bambi.causal.types import CausalResult
from bambi.families.types import ResponseType
from bambi.interpret.ops import diff, odds_ratio, ratio
from bambi.interpret.utils import get_summary_stats
from bambi.interpret.validate import validate_prob
from bambi.terms.utils import is_call_component


def _standardize(mean, groups, weights):
    """Average each intervention over the same rows within a stratum.

    Normalize weights within each stratum and keep chains and draws separate.
    The accompanying table records the row count and original weight sum per stratum.
    """
    averages = []
    rows = []

    for indices, _ in groups:
        group_weights = weights[indices]
        total = group_weights.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Each stratum must have positive finite total weight.")

        # Normalize first to avoid overflow when the weights are large.
        normalized = xr.DataArray(group_weights / total, dims="unit")
        weighted = mean.isel(unit=indices) * normalized
        averages.append(weighted.sum("unit", skipna=False))
        rows.append({"n_reference": len(indices), "weight_sum": total})

    stratum = pd.RangeIndex(len(rows), name="stratum")
    standardized = xr.concat(averages, dim=stratum)
    standardized = standardized.transpose("chain", "draw", "intervention", "stratum")

    # Some families return NaN for draws where the outcome mean is undefined.
    if not np.isfinite(standardized).all():
        raise ValueError("Standardization requires finite outcome means.")

    strata = pd.DataFrame([labels for _, labels in groups])
    return standardized, strata.join(pd.DataFrame(rows))


def _g_computation(
    model,
    idata,
    treatment,
    estimand,
    *,
    data,
    values,
    weights,
    include_group_specific,
    prob,
    use_hdi,
    comparison="difference",
    by=None,
    membership=None,
    reference_value=None,
):
    """Predict all interventions together and contrast their standardized means.

    Pair interventions within each posterior draw. For example, a marginal risk
    ratio divides the two population risks after averaging over the reference rows.
    """
    covariates = model.get_covariates()
    if treatment not in covariates:
        raise ValueError("treatment must be a model covariate.")

    population_effect = estimand not in ("standardized_mean", "dose_response")
    if values is None:
        # Infer levels from the fit even when standardizing over new data.
        values = model.data[treatment].dropna().drop_duplicates().sort_values().tolist()
        if len(values) != 2:
            raise ValueError("Specify values unless the treatment has exactly two observed levels.")
    else:
        values = list(values)
        if not values or not pd.Index(values).is_unique:
            raise ValueError("Specify distinct intervention values.")
        if population_effect and len(values) != 2:
            raise ValueError("Population effects require two ordered values.")

    interventions = values
    output_values = values
    if population_effect:
        reference_value = values[0]
        output_values = values[1:]
    elif reference_value is not None and reference_value not in values:
        # Predict an off-grid reference without adding it to the reported doses.
        interventions = [*values, reference_value]

    family = model.family
    response = model.response_term
    if response.is_binomial:
        covariates = np.union1d(covariates, response.argument_variables.get("trials", ()))
    elif is_call_component(response.component):
        raise ValueError("Causal effects require an untransformed response.")

    if (
        family.CIRCULAR
        or family.RESPONSE_NDIM
        or family.DATA_TYPE in (ResponseType.CATEGORICAL, ResponseType.ORDINAL)
    ):
        raise ValueError("Causal effects require a scalar, noncircular outcome.")

    if comparison != "difference" and family.DATA_TYPE != ResponseType.BINARY:
        raise ValueError("Risk and odds ratios require a binary outcome.")

    probabilities = validate_prob(0.94 if prob is None else prob)

    if data is None:
        data = model.data

    if by is not None:
        by_columns = [by] if isinstance(by, str) else list(by)

        if treatment in by_columns or response.name in by_columns:
            raise ValueError("The treatment and outcome cannot define strata.")

        missing = [column for column in by_columns if column not in data.columns]
        if missing:
            raise ValueError(f"Columns specified in by are missing from data: {missing}")

        if data[by_columns].isna().any().any():
            raise ValueError("Columns specified in by cannot contain missing values.")

    if weights is None:
        weights = np.ones(len(data))
    else:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (len(data),) or (weights < 0).any() or not np.isfinite(weights).all():
            raise ValueError("weights must be finite, nonnegative and match the reference rows.")

    # Select cohorts before replacing the observed treatment in the reference rows.
    if estimand in ("att", "atu"):
        observed = data[treatment]
        binary = set(model.data[treatment].dropna()) == set(values)
        cohort_value = values[1] if estimand == "att" else values[0]
        cohort = observed.to_numpy() == cohort_value

        if membership is None:
            if not binary:
                raise ValueError("Provide membership for a nonbinary treatment.")
            membership = cohort
        else:
            # For binary treatments a mask can narrow the cohort, but not redefine it.
            membership = np.asarray(membership)
            if membership.dtype != bool or membership.shape != (len(data),):
                raise ValueError("membership must be a boolean mask matching the reference rows.")
            if binary and (membership & ~cohort).any():
                raise ValueError("membership must select rows from the requested cohort.")

        groups = [(np.flatnonzero(membership), {})]

    elif isinstance(by, Mapping):
        groups = []
        columns = data[by_columns]

        # Select observed rows for each combination so the other covariates stay paired.
        for labels in product(*by.values()):
            selected = dict(zip(by_columns, labels))
            mask = (columns == pd.Series(selected)).all(axis=1)
            if not mask.any():
                raise ValueError(f"No reference rows match the requested stratum {selected}.")
            groups.append((np.flatnonzero(mask), selected))

    elif by is not None:
        # Use row positions for the weights even when the original index repeats.
        reference = data.reset_index(drop=True)
        groups = []
        for labels, rows in reference.groupby(by_columns, sort=False, observed=True):
            groups.append((rows.index.to_numpy(), dict(zip(by_columns, labels))))

    else:
        groups = [(np.arange(len(data)), {})]

    predictors = data[covariates]
    stacked = pd.concat(
        [predictors.assign(**{treatment: value}) for value in interventions], ignore_index=True
    )
    mean, _ = model.moments(idata, data=stacked, include_group_specific=include_group_specific)

    # Each block contains the same reference rows under one intervention.
    mean = mean.coarsen(__obs__=len(data)).construct(__obs__=("intervention", "unit"))
    mean = mean.assign_coords(intervention=interventions)
    standardized, strata = _standardize(mean, groups, weights)

    effects = standardized.sel(intervention=output_values)
    if reference_value is None:
        comparison = "mean"
    else:
        # Marginal ratios compare population risks after averaging within each draw.
        operations = {"difference": diff, "risk_ratio": ratio, "odds_ratio": odds_ratio}
        if comparison not in operations:
            raise ValueError(f"Unknown comparison: {comparison}")

        baseline = standardized.sel(intervention=reference_value, drop=True)
        effects = operations[comparison](baseline, effects)

        if not np.isfinite(effects).all():
            raise ValueError(f"Undefined {comparison} for the standardized risks.")

    # The summary lists all strata for one intervention before moving to the next.
    effects = effects.stack(__obs__=("intervention", "stratum"))
    effects = effects.reset_index("__obs__", drop=True)
    effects = effects.assign_coords(__obs__=np.arange(effects.sizes["__obs__"]))

    summary = pd.DataFrame(
        {
            "term": treatment,
            "estimand": estimand,
            "comparison": comparison,
            "reference": reference_value,
            "value": output_values,
        }
    )
    summary = summary.merge(strata, how="cross", suffixes=(False, False))
    stats = get_summary_stats(effects, probabilities, use_hdi)
    summary = summary.join(stats)

    draws = xr.DataTree.from_dict(
        {
            "effects": effects.to_dataset(name="estimate"),
            "standardized": standardized.to_dataset(name="mean"),
        }
    )

    metadata = {
        "method": "g_computation",
        "estimand": estimand,
        "treatment": treatment,
        "outcome": model.response_term.name,
        "values": values,
        "comparison": comparison,
        "include_group_specific": include_group_specific,
    }

    return CausalResult(summary, draws, metadata)


def ate(
    model,
    idata,
    treatment,
    *,
    data=None,
    values=None,
    by=None,
    comparison="difference",
    weights=None,
    include_group_specific=True,
    prob=None,
    use_hdi=True,
):
    """Estimate the average treatment effect (ATE) in a reference population.

    Each intervention sets the treatment for every row while preserving the other
    covariates. Use `by` to estimate a group average treatment effect (GATE)
    within each group of the reference population. For a binomial response
    such as `p(y, n)`, the effect is a difference in expected counts of successes.

    Parameters
    ----------
    model : bambi.Model
        Fitted model with an untransformed response.
    idata : xarray.DataTree
        Posterior samples from the fitted model.
    treatment : str
        Name of the treatment covariate.
    data : pandas.DataFrame, optional
        Reference rows with all model covariates and any columns used for the
        number of trials in a binomial response. The outcome column is optional.
        Defaults to the data used to fit the model.
    values : sequence, optional
        Two distinct treatment values, with the reference first. If omitted, the
        training data must contain exactly two observed levels. Bambi uses category
        order for categorical treatments and ascending order for numeric treatments.
    by : str, sequence of str, or mapping of str to sequences, optional
        Pass a column name or a sequence of names to report all observed groups in
        order of appearance. To select groups, map each column name to a sequence
        of values. Bambi reports every combination in the supplied order. Each
        combination must occur in the reference population. The treatment and
        outcome cannot define groups. Grouping columns cannot contain missing
        values.
    comparison : str, optional
        The default, `"difference"`, subtracts the mean under the first treatment
        value from the mean under the second. For binary outcomes, Bambi averages
        the predicted probabilities within each draw before computing the ratio
        of risks (`"risk_ratio"`) or odds (`"odds_ratio"`), with the first
        treatment value as the reference.
    weights : array-like, optional
        One nonnegative weight per row of `data`, in row order. Weights are normalized
        separately within each stratum. Omit for equal weights.
    include_group_specific : bool, optional
        Include group-specific effects as in `Model.predict()`. Set to `False` to use
        only common effects.
    prob : float or sequence of float, optional
        One or more credible interval probabilities. The default is `0.94`.
    use_hdi : bool, optional
        Use highest-density intervals by default. Set to `False` for equal-tailed intervals.

    Returns
    -------
    CausalResult
        Summaries, posterior draws and estimation details. Intervals are
        conditional on the supplied reference population.

    Examples
    --------
    >>> from bambi import causal
    >>> result = causal.ate(model, idata, "treatment", values=[0, 1], by="site")
    >>> result.summary[["site", "n_reference", "estimate"]]

    Select two sites and retain the observed covariate distribution within each.

    >>> causal.ate(model, idata, "treatment", by={"site": ["A", "B"]})
    """
    estimand = "gate" if by is not None else "ate"

    return _g_computation(
        model,
        idata,
        treatment,
        estimand,
        data=data,
        values=values,
        comparison=comparison,
        weights=weights,
        include_group_specific=include_group_specific,
        prob=prob,
        use_hdi=use_hdi,
        by=by,
    )


def att(
    model,
    idata,
    treatment,
    *,
    data=None,
    values=None,
    membership=None,
    comparison="difference",
    weights=None,
    include_group_specific=True,
    prob=None,
    use_hdi=True,
):
    """Estimate the average treatment effect on the treated (ATT).

    For a binary treatment, Bambi averages both sets of predictions over the
    rows that originally received the second value in `values`. With `values=[0, 1]`,
    the default effect is the mean under `1` minus the mean under `0` among those
    who received `1`.

    Parameters
    ----------
    model : bambi.Model
        Fitted model with an untransformed response.
    idata : xarray.DataTree
        Posterior samples from the fitted model.
    treatment : str
        Name of the treatment covariate.
    data : pandas.DataFrame, optional
        Reference rows with all model covariates and any columns used for the
        number of trials in a binomial response. The outcome column is optional.
        Defaults to the data used to fit the model.
    values : sequence, optional
        Two distinct treatment values, with the reference first. If omitted, the
        training data must contain exactly two observed levels. Bambi uses category
        order for categorical treatments and ascending order for numeric treatments.
    membership : array-like of bool, optional
        One boolean per row of `data`, in row order. For a binary treatment, the
        mask can select a subset of the treated rows. For a nonbinary treatment,
        a mask is required to define the target population.
    comparison : str, optional
        The default, `"difference"`, subtracts the mean under the first treatment
        value from the mean under the second. For binary outcomes, Bambi averages
        the predicted probabilities within each draw before computing the ratio
        of risks (`"risk_ratio"`) or odds (`"odds_ratio"`), with the first
        treatment value as the reference.
    weights : array-like, optional
        One nonnegative weight per row of `data`, in row order. Weights are normalized
        after selecting the population. Omit for equal weights.
    include_group_specific : bool, optional
        Include group-specific effects as in `Model.predict()`. Set to `False` to use
        only common effects.
    prob : float or sequence of float, optional
        One or more credible interval probabilities. The default is `0.94`.
    use_hdi : bool, optional
        Use highest-density intervals by default. Set to `False` for equal-tailed intervals.

    Returns
    -------
    CausalResult
        Summaries, posterior draws and estimation details. Intervals are
        conditional on the supplied reference population.

    Examples
    --------
    >>> from bambi import causal
    >>> result = causal.att(model, idata, "treatment", values=[0, 1])
    >>> result.summary
    """
    return _g_computation(
        model,
        idata,
        treatment,
        "att",
        data=data,
        values=values,
        membership=membership,
        comparison=comparison,
        weights=weights,
        include_group_specific=include_group_specific,
        prob=prob,
        use_hdi=use_hdi,
    )


def atu(
    model,
    idata,
    treatment,
    *,
    data=None,
    values=None,
    membership=None,
    comparison="difference",
    weights=None,
    include_group_specific=True,
    prob=None,
    use_hdi=True,
):
    """Estimate the average treatment effect on the untreated (ATU).

    For a binary treatment, Bambi averages both sets of predictions over the
    rows that originally received the first value in `values`. With `values=[0, 1]`,
    the default effect is the mean under `1` minus the mean under `0` among those
    who received `0`.

    Parameters
    ----------
    model : bambi.Model
        Fitted model with an untransformed response.
    idata : xarray.DataTree
        Posterior samples from the fitted model.
    treatment : str
        Name of the treatment covariate.
    data : pandas.DataFrame, optional
        Reference rows with all model covariates and any columns used for the
        number of trials in a binomial response. The outcome column is optional.
        Defaults to the data used to fit the model.
    values : sequence, optional
        Two distinct treatment values, with the reference first. If omitted, the
        training data must contain exactly two observed levels. Bambi uses category
        order for categorical treatments and ascending order for numeric treatments.
    membership : array-like of bool, optional
        One boolean per row of `data`, in row order. For a binary treatment, the
        mask can select a subset of the untreated rows. For a nonbinary treatment,
        a mask is required to define the target population.
    comparison : str, optional
        The default, `"difference"`, subtracts the mean under the first treatment
        value from the mean under the second. For binary outcomes, Bambi averages
        the predicted probabilities within each draw before computing the ratio
        of risks (`"risk_ratio"`) or odds (`"odds_ratio"`), with the first
        treatment value as the reference.
    weights : array-like, optional
        One nonnegative weight per row of `data`, in row order. Weights are normalized
        after selecting the population. Omit for equal weights.
    include_group_specific : bool, optional
        Include group-specific effects as in `Model.predict()`. Set to `False` to use
        only common effects.
    prob : float or sequence of float, optional
        One or more credible interval probabilities. The default is `0.94`.
    use_hdi : bool, optional
        Use highest-density intervals by default. Set to `False` for equal-tailed intervals.

    Returns
    -------
    CausalResult
        Summaries, posterior draws and estimation details. Intervals are
        conditional on the supplied reference population.

    Examples
    --------
    >>> from bambi import causal
    >>> result = causal.atu(model, idata, "treatment", values=[0, 1])
    >>> result.summary
    """
    return _g_computation(
        model,
        idata,
        treatment,
        "atu",
        data=data,
        values=values,
        membership=membership,
        comparison=comparison,
        weights=weights,
        include_group_specific=include_group_specific,
        prob=prob,
        use_hdi=use_hdi,
    )


def dose_response(
    model,
    idata,
    treatment,
    *,
    values,
    data=None,
    reference_value=None,
    comparison="difference",
    weights=None,
    include_group_specific=True,
    prob=None,
    use_hdi=True,
):
    """Estimate a dose-response curve for a reference population.

    By default, each point is the mean predicted outcome if everyone received
    that dose. Supply `reference_value` to compare each dose with a common baseline.

    Parameters
    ----------
    model : bambi.Model
        Fitted model with an untransformed response.
    idata : xarray.DataTree
        Posterior samples from the fitted model.
    treatment : str
        Name of a numeric treatment covariate.
    values : sequence
        At least two distinct doses, in the order to report them.
    data : pandas.DataFrame, optional
        Reference rows with all model covariates and any columns used for the
        number of trials in a binomial response. The outcome column is optional.
        Defaults to the data used to fit the model.
    reference_value : float, optional
        Finite baseline dose for all contrasts. It can lie outside the supplied grid.
        Omit to return the standardized means.
    comparison : str, optional
        When `reference_value` is supplied, `"difference"` (the default) subtracts
        the mean at the reference dose from the mean at each dose. For binary
        outcomes, `"risk_ratio"` and `"odds_ratio"` compare each dose with the
        reference after averaging the predicted probabilities within each draw.
    weights : array-like, optional
        One nonnegative weight per row of `data`, in row order. Weights are normalized
        after selecting the population. Omit for equal weights.
    include_group_specific : bool, optional
        Include group-specific effects as in `Model.predict()`. Set to `False` to use
        only common effects.
    prob : float or sequence of float, optional
        One or more credible interval probabilities. The default is `0.94`.
    use_hdi : bool, optional
        Use highest-density intervals by default. Set to `False` for equal-tailed intervals.

    Returns
    -------
    CausalResult
        Summaries, posterior draws and estimation details. Intervals are
        conditional on the supplied reference population.

    Examples
    --------
    >>> from bambi import causal
    >>> curve = causal.dose_response(model, idata, "dose", values=[0.5, 1], reference_value=0)
    >>> curve.summary[["value", "reference", "estimate"]]
    """
    if not pd.api.types.is_numeric_dtype(model.data[treatment]) or len(values) < 2:
        raise ValueError("A dose response requires a numeric treatment and at least two doses.")
    if not np.isfinite(values).all():
        raise ValueError("Doses must be finite.")
    if reference_value is not None and not np.isfinite(reference_value):
        raise ValueError("reference_value must be finite.")
    if reference_value is None and comparison != "difference":
        raise ValueError("A ratio requires a reference value.")

    return _g_computation(
        model,
        idata,
        treatment,
        "dose_response",
        data=data,
        values=values,
        comparison=comparison,
        weights=weights,
        include_group_specific=include_group_specific,
        prob=prob,
        use_hdi=use_hdi,
        reference_value=reference_value,
    )


def standardized_means(
    model,
    idata,
    treatment,
    *,
    values=None,
    data=None,
    weights=None,
    include_group_specific=True,
    prob=None,
    use_hdi=True,
):
    """Estimate the population mean outcome under each intervention.

    For a Bernoulli response, the means are probabilities of the event specified
    by the fitted model. For example, `y["yes"] ~ treatment` models the probability
    of `"yes"`.

    Parameters
    ----------
    model : bambi.Model
        Fitted model with an untransformed response.
    idata : xarray.DataTree
        Posterior samples from the fitted model.
    treatment : str
        Name of the treatment covariate.
    values : sequence, optional
        Distinct treatment values in the order to report them. If omitted, the
        training data must contain exactly two observed levels. Bambi uses category
        order for categorical treatments and ascending order for numeric treatments.
    data : pandas.DataFrame, optional
        Reference rows with all model covariates and any columns used for the
        number of trials in a binomial response. The outcome column is optional.
        Defaults to the data used to fit the model.
    weights : array-like, optional
        One nonnegative weight per row of `data`, in row order. Weights are normalized
        after selecting the population. Omit for equal weights.
    include_group_specific : bool, optional
        Include group-specific effects as in `Model.predict()`. Set to `False` to use
        only common effects.
    prob : float or sequence of float, optional
        One or more credible interval probabilities. The default is `0.94`.
    use_hdi : bool, optional
        Use highest-density intervals by default. Set to `False` for equal-tailed intervals.

    Returns
    -------
    CausalResult
        Summaries, posterior draws and estimation details. Intervals are
        conditional on the supplied reference population.

    Examples
    --------
    >>> from bambi import causal
    >>> result = causal.standardized_means(model, idata, "treatment", values=[0, 1])
    >>> result.summary[["value", "estimate"]]
    >>> result.draws["standardized"]["mean"].sel(intervention=1)
    """
    return _g_computation(
        model,
        idata,
        treatment,
        "standardized_mean",
        data=data,
        values=values,
        weights=weights,
        include_group_specific=include_group_specific,
        prob=prob,
        use_hdi=use_hdi,
    )
