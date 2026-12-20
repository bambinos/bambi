import pandas as pd

from bambi.interpret.plots import PlottingConfig, plot


def plot_effects(result, main, group=None, panel=None, fig_kwargs=None, reference_line=False):
    """Plot posterior estimates and credible intervals from a causal analysis.

    Parameters
    ----------
    result : CausalResult
        Output of a causal estimand function such as `ate()`.
    main : str
        Summary column used for the horizontal axis.
    group : str, optional
        Summary column whose values distinguish groups by color.
    panel : str, optional
        Summary column whose values define separate panels.
    fig_kwargs : dict, optional
        Figure options such as `"xlabel"`, `"ylabel"` and `"title"`.
    reference_line : bool, optional
        Set to `True` to draw a dashed line at zero for differences or one for ratios.
        Defaults to `False`. Has no effect on standardized means.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the requested panels.

    Examples
    --------
    >>> from bambi import causal
    >>> result = causal.ate(model, idata, "treatment", by="site")
    >>> causal.plot_effects(result, main="site", reference_line=True)
    """
    data = result.summary.copy()
    if not pd.api.types.is_numeric_dtype(data[main]):
        data[main] = pd.Categorical(data[main], categories=pd.unique(data[main]))

    layout = {"main": main, "group": group, "panel": panel}
    config = PlottingConfig.from_params(data.columns.tolist(), layout, fig_kwargs)
    figure = plot(data, config)

    comparison = result.metadata["comparison"]
    if reference_line and comparison != "mean":
        baseline = 0 if comparison == "difference" else 1
        for axis in figure.axes:
            axis.axhline(baseline, color="0.5", linestyle="--")

    return figure
