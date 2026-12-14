"""Named parameter references."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Param:
    """Use a marginal parameter as an argument of a prior.

    Parameters
    ----------
    name : str
        Original name of a parameter shared by all observations. This can be a likelihood
        parameter or nonlinear coefficient without a formula, or a hyperparameter
        declared in `priors`.

    Examples
    --------
    Scale a slope prior by the residual standard deviation.

    >>> import bambi as bmb
    >>> prior = bmb.Prior("Normal", mu=0, sigma=bmb.Param("sigma"))

    Share a scale between two slopes.

    >>> scale = bmb.Param("tau")
    >>> priors = {
    ...     "tau": bmb.Prior("HalfNormal", sigma=1),
    ...     "x": bmb.Prior("Normal", mu=0, sigma=scale),
    ...     "z": bmb.Prior("Normal", mu=0, sigma=scale),
    ... }
    """

    name: str
