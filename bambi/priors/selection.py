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
    """Select common and group-specific terms for a joint prior.

    Parameters
    ----------
    *terms : str
        Term names, `"common"` for all common terms except the intercept, or
        `"group_specific"` for all group-specific terms. Both selectors expand
        in design order at their position in the list.
    exclude : str or sequence of str, optional
        Terms to remove, including all columns of each term.

    Notes
    -----
    A `Prior` on a block of common terms defines one joint random variable.
    Its shape determines which coefficients are shared.
    With P columns and K logits, shape (P, 1) gives each column a coefficient shared
    across logits. Shape (K,) gives each logit a coefficient shared across columns.

    The joint random variable is named after the selected terms, for example `(x, z)` or
    `(sigma_x, sigma_z)`. Each term remains available as a deterministic variable.
    A matrix term defined with `Formula(..., terms=...)` contributes all its
    columns but appears only once in the name, as in `(sensors, z)`.

    To share hyperparameters across common and group-specific terms, pass a
    callable. It receives a dictionary of terms in selection order, keyed by
    formula name. Each term's `predictor` contains its design
    columns before expansion by group. Return a dictionary with a prior for
    each term and any additional hyperparameters referenced through `Param`.
    The built-in `R2D2` and `R2D2M2` priors allocate explained variance across a block.

    Examples
    --------
    Two predictors can share a slope or have separate slopes.

    >>> import bambi as bmb
    >>> shared = {bmb.Block("x", "z"): bmb.Prior("Normal", mu=0, sigma=1)}
    >>> separate = {bmb.Block("x", "z"): bmb.Prior("Normal", mu=[0, 0], sigma=1)}

    Share a scale across slopes, including those that vary by group.

    >>> def shared_scale(terms):
    ...     priors = {"tau": bmb.Prior("HalfNormal", sigma=1)}
    ...     for name in terms:
    ...         priors[name] = bmb.Prior("Normal", mu=0, sigma=bmb.Param("tau"))
    ...     return priors
    >>> slopes = bmb.Block("common", "group_specific", exclude="1|g")
    >>> priors = {slopes: shared_scale}
    """

    terms: tuple[str, ...]
    exclude: tuple[str, ...]

    def __init__(self, *terms, exclude=()):
        if isinstance(exclude, str):
            exclude = (exclude,)

        # Block is frozen for use as a dictionary key, so __init__ must bypass __setattr__.
        object.__setattr__(self, "terms", terms)
        object.__setattr__(self, "exclude", tuple(exclude))

    def resolve(self, common_terms, group_specific_terms=None):
        """Return selected term names in selection order.

        Parameters
        ----------
        common_terms : dict
            Common terms in design order, keyed by their formula names.
        group_specific_terms : dict, optional
            Group-specific terms in design order, keyed by their formula names.

        Returns
        -------
        tuple of str
            Selected terms before expansion into columns.

        Examples
        --------
        >>> Block("common", exclude="city").resolve({"city": 1, "x": 2})
        ('x',)
        """
        group_specific_terms = group_specific_terms or {}
        names = []
        for term in self.terms:
            if term == "common":
                names.extend(common_terms)
            elif term == "group_specific":
                names.extend(group_specific_terms)
            elif term in common_terms or term in group_specific_terms:
                names.append(term)
            else:
                raise ValueError(f"Unknown term '{term}' in {self}.")

        unknown = set(self.exclude) - set(names)
        if unknown:
            raise ValueError(f"Unknown exclusions {sorted(unknown)} in {self}.")

        selected = tuple(name for name in names if name not in self.exclude)
        if not selected:
            raise ValueError(f"Empty selection for {self}.")

        if len(set(selected)) != len(selected):
            raise ValueError(f"Repeated terms in {self}: {selected}.")

        return selected
