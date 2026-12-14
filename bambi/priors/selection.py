"""Named parameter references and joint prior targets."""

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


@dataclass(frozen=True, init=False)
class Block:
    """Group the coefficients of common terms into a vector for a joint prior.

    Parameters
    ----------
    *terms : str
        Term names or "common" for all common terms except the intercept.
    exclude : str or sequence of str, optional
        Terms to remove, including all columns of each term.

    Notes
    -----
    The shape of the joint random variable determines which coefficients are shared.
    With P columns and K logits, shape (P, 1) gives each column a coefficient shared
    across logits. Shape (K,) gives each logit a coefficient shared across columns.
    Explicit names follow selection order and "common" follows design order.

    The joint random variable is named after the selected terms, for example `(x, z)` or
    `(sigma_x, sigma_z)`. Each term remains available as a deterministic variable.
    A matrix term defined with `Formula(..., terms=...)` contributes all its
    columns but appears only once in the name, as in `(sensors, z)`.

    Examples
    --------
    Two predictors can share a slope or have separate slopes.

    >>> import bambi as bmb
    >>> shared = {bmb.Block("x", "z"): bmb.Prior("Normal", mu=0, sigma=1)}
    >>> separate = {bmb.Block("x", "z"): bmb.Prior("Normal", mu=[0, 0], sigma=1)}
    """

    terms: tuple[str, ...]
    exclude: tuple[str, ...]

    def __init__(self, *terms, exclude=()):
        if isinstance(exclude, str):
            exclude = (exclude,)

        # Block is frozen so it can serve as a dictionary key.
        # Our custom __init__ must bypass the frozen dataclass's __setattr__.
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "exclude", tuple(exclude))

    def resolve(self, common_terms):
        """Return selected term names in selection order.

        Parameters
        ----------
        common_terms : dict
            Common terms in design order, keyed by their formula names.

        Returns
        -------
        tuple of str
            Selected terms before expansion into columns.

        Examples
        --------
        >>> Block("common", exclude="city").resolve({"city": 1, "x": 2})
        ('x',)
        """
        names = []
        for term in self.terms:
            if term == "common":
                names.extend(common_terms)
            elif term in common_terms:
                names.append(term)
            else:
                raise ValueError(f"Unknown common term '{term}' in {self}.")

        unknown = set(self.exclude) - set(names)
        if unknown:
            raise ValueError(f"Unknown exclusions {sorted(unknown)} in {self}.")

        selected = tuple(name for name in names if name not in self.exclude)
        if not selected:
            raise ValueError(f"Empty selection for {self}.")

        if len(set(selected)) != len(selected):
            raise ValueError(f"Repeated terms in {self}: {selected}.")

        return selected
