import textwrap

import pytensor
import numpy as np

from bambi.priors.selection import Param


class Prior:
    """Abstract specification of a term prior

    Parameters
    ----------
    name : str
        Name of prior distribution. Must be the name of a PyMC distribution
        (e.g., `"Normal"`, `"Bernoulli"`, etc.)
    auto_scale : bool, optional
        Whether to adjust the parameters of the prior or use them as passed. Defaults to `False`.
    dist : pymc.Distribution or callable or None, optional
        A callable that returns a valid PyMC distribution. The signature must contain `name`,
        `dims`, and `shape`, as well as its own keyworded arguments.
    noncentered : bool or None, optional
        Whether to use the non-centered parameterization for the coefficients of a term.
        By default (`None`), common terms use centered coefficients and group-specific terms
        inherit `Model.noncentered`. The `R2D2` and `R2D2M2` block priors default to `True`
        for all selected terms.
    kwargs : dict
        Optional keywords specifying the parameters of the named distribution.

    Notes
    -----
    For group-specific coefficients, the group axes come first, followed by the
    predictor axes and any response contrasts. NumPy arrays for these coefficients
    align from the right. Use singleton axes to share values across dimensions.

    Examples
    --------
    In a Gaussian model with two sites and two treatments, the coefficients have shape `(2, 2)`.
    A vector of prior means assigns `2` to treatment A and `-4` to treatment B at both sites.

    >>> import bambi as bmb
    >>> import numpy as np
    >>> import pandas as pd
    >>> data = pd.DataFrame({
    ...     "site": ["north", "north", "south", "south"] * 2,
    ...     "treatment": ["A", "B"] * 4,
    ...     "score": [1, -3, 2, -5, 3, -4, 1, -2],
    ... })
    >>> sigma = bmb.Prior("HalfNormal", sigma=1)
    >>> prior = bmb.Prior("Normal", mu=np.array([2, -4]), sigma=sigma)
    >>> model = bmb.Model(
    ...     "score ~ 0 + (0 + treatment|site)", data, priors={"treatment|site": prior}
    ... )

    With four response categories, the categorical model adds three contrasts.
    The coefficients now have shape `(2, 2, 3)`.
    To keep one prior mean per treatment, use a column of shape `(2, 1)`.
    The final axis of length one shares each treatment's mean across all three contrasts
    at both sites.

    >>> data["choice"] = ["a", "b", "c", "d", "d", "c", "b", "a"]
    >>> prior = bmb.Prior("Normal", mu=np.array([[2], [-4]]), sigma=sigma)
    >>> model = bmb.Model(
    ...     "choice ~ 0 + (0 + treatment|site)", data,
    ...     family="categorical", priors={"treatment|site": prior}
    ... )
    """

    def __init__(self, name, auto_scale=False, dist=None, noncentered=None, **kwargs):
        self.name = name
        self.auto_scale = auto_scale
        self.args = {}
        self.update(**kwargs)
        self.dist = dist
        self.noncentered = noncentered

    def update(self, **kwargs):
        """Update the arguments of the prior with additional arguments

        Parameters
        ----------
        kwargs : dict
            Optional keyword arguments to add to prior args.
        """
        # The backend expects numpy arrays, so make sure all numeric values are represented as such.
        kwargs_ = {}
        for key, value in kwargs.items():
            if isinstance(value, (int, float)):
                value = np.array(value, dtype=pytensor.config.floatX)
            elif isinstance(value, np.ndarray):
                value = value.astype(pytensor.config.floatX)
            kwargs_[key] = value
        self.args.update(kwargs_)

    def __eq__(self, other):
        if self is other:
            return True
        if not isinstance(other, type(self)):
            return False

        attributes = vars(self).copy()
        other_attributes = vars(other).copy()
        args = attributes.pop("args")
        other_args = other_attributes.pop("args")
        return (
            attributes == other_attributes
            and args.keys() == other_args.keys()
            and all(_args_equal(value, other_args[name]) for name, value in args.items())
        )

    def dist_repr(self, width=96):
        """Format the distribution within the available width.

        Arrays that cannot fit on a parameter line show their leading values and dimensions.
        """
        # Try inline first, if it fits return it
        inline = self._inline_repr(width)
        if len(inline) <= width:
            return inline

        # If inline does not fit, use multiline representation
        args = dict(self.args)
        if self.noncentered is not None:
            args["noncentered"] = self.noncentered

        lines = [textwrap.fill(self.name + "(", width=width, break_on_hyphens=False)]
        for index, (name, value) in enumerate(args.items()):
            comma = "," if index < len(args) - 1 else ""
            label = f"{name}: "
            argument_width = width - 4 - len(comma) - len(label)

            if isinstance(value, Prior):
                argument = value.dist_repr(width=argument_width)
            else:
                argument = format_prior_arg(value, argument_width, truncate=True)
                argument = textwrap.fill(argument, width=argument_width, break_on_hyphens=False)

            lines.append(textwrap.indent(label + argument, 4 * " "))
            lines[-1] += comma

        lines.append(")")
        return "\n".join(lines)

    def _inline_repr(self, width):
        # pylint: disable=protected-access
        args = []
        for key, value in self.args.items():
            argument = (
                value._inline_repr(width)
                if isinstance(value, Prior)
                else format_prior_arg(value, width)
            )
            args.append(f"{key}: {argument}")

        if self.noncentered is not None:
            args.append(f"noncentered: {self.noncentered}")
        return f"{self.name}({', '.join(args)})"

    def __str__(self):
        return self.dist_repr()

    def __repr__(self):
        args = [repr(self.name)]
        if self.auto_scale:
            args.append("auto_scale=True")

        if self.dist is not None:
            args.append(f"dist={getattr(self.dist, '__name__', repr(self.dist))}")

        if self.noncentered is not None:
            args.append(f"noncentered={self.noncentered!r}")

        for name, value in self.args.items():
            if isinstance(value, np.ndarray):
                if value.ndim == 0 or (value.ndim == 1 and value.size <= 5):
                    argument = repr(value.tolist())
                else:
                    argument = f"<array of shape {value.shape}>"
            else:
                argument = repr(value)
            args.append(f"{name}={argument}")

        return f"{type(self).__name__}({', '.join(args)})"


def _args_equal(value, other):
    if value is other:
        return True
    if isinstance(value, np.ndarray) or isinstance(other, np.ndarray):
        try:
            value_array = np.asarray(value)
            other_array = np.asarray(other)
        except (TypeError, ValueError):
            return False
        equal_nan = value_array.dtype.kind in "fc" and other_array.dtype.kind in "fc"
        return np.array_equal(value_array, other_array, equal_nan=equal_nan)
    if isinstance(value, (list, tuple)) or isinstance(other, (list, tuple)):
        return (
            type(value) is type(other)
            and len(value) == len(other)
            and all(_args_equal(item, other_item) for item, other_item in zip(value, other))
        )
    return bool(value == other)


def format_prior_arg(value, width=96, truncate=False):
    if isinstance(value, Param):
        return f"Param({value.name!r})"

    if isinstance(value, (np.ndarray, list, tuple)):
        array = np.asarray(value)

        if array.ndim == 0:
            return format_prior_arg(array.item(), width)

        if array.dtype.kind in "biufc":
            limit = min(array.size, max(width, 0) + 1)
            result = _format_array(array, limit)
            if truncate and (limit < array.size or len(result) > width):
                if array.ndim == 1:
                    shape = f"{array.size} values"
                else:
                    shape = " × ".join(map(str, array.shape))

                suffix = f" ({shape})"
                result = "[...]" + suffix

                for count in range(min(limit, array.size - 1), -1, -1):
                    candidate = _format_array(array, count) + suffix
                    if len(candidate) <= width:
                        result = candidate
                        break

            return result

    if isinstance(value, (float, complex, np.floating, np.complexfloating)):
        return format(value, ".3g")

    return str(getattr(value, "name", None) or value)


def _format_array(array, limit):
    if array.ndim == 1:
        values = [format_prior_arg(value) for value in array[:limit]]
        if limit < array.size:
            values.append("...")
    else:
        values = []
        for row in array:
            if limit <= 0 and row.size:
                values.append("...")
                break
            values.append(_format_array(row, limit))
            limit -= row.size

    return "[" + ", ".join(values) + "]"
