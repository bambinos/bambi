"""Joint priors that allocate the explained variance among the terms of a block."""

import numpy as np

from bambi.families.builtin import Gaussian
from bambi.priors.prior import Prior
from bambi.terms import CommonTerm, GroupSpecificTerm


class R2D2:
    """R2D2 prior for one or more common terms in a Gaussian model.

    A Beta prior describes the proportion of variance explained by the block. A Dirichlet
    prior allocates that variance among the coefficients.

        R2      ~ Beta(alpha, beta)
        phi     ~ Dirichlet(a)
        beta[j] ~ Normal(0, sigma * sqrt(phi[j] * R2 / (1 - R2)) / s[j])

    Use a single block for the mean of a Gaussian model with the identity link and
    no formula for the residual standard deviation `sigma`. The common intercept
    keeps its own prior.

    Parameters
    ----------
    mean_r2 : float, optional
        Prior mean of `R2`. Defaults to 0.5.
    prec_r2 : float, optional
        Prior precision of `R2`, the sum of the two parameters of its Beta distribution.
        Defaults to 2, which with the default mean gives a uniform distribution.
    alpha, beta : float, optional
        Positive shape parameters of the Beta prior on `R2`.
        Supply both together or use `mean_r2` and `prec_r2`,
        which give `alpha = mean_r2 * prec_r2` and `beta = (1 - mean_r2) * prec_r2`.
    a : float or numpy.ndarray, optional
        Concentration of the Dirichlet distribution, either one value for all the design columns
        of the block or one value per column, in selection order. Smaller values concentrate the
        explained variance in fewer coefficients. Defaults to 0.5.
    scale : bool, optional
        By default (`True`), divide each slope's prior scale by the standard deviation
        `s[j]` of its design column, including dummy variables and interactions.
        Set `scale=False` to use `s[j] = 1` for all columns. This setting is independent
        of `Model.auto_scale`.
    noncentered : bool, optional
        Whether to use the non-centered parameterization for all coefficients in the block.
        Defaults to `True`.

    Notes
    -----
    Scaling adjusts the prior and leaves the predictors and coefficients in the units
    specified in the formula. Bambi computes each standard deviation from the training
    data with `ddof=0`. For a constant column, Bambi warns and uses `s[j] = 1`.
    With `scale=False`, use standardized predictors. The realized fraction of
    variance explained can differ from `R2`.

    The posterior includes `R2` and the scale of each term's coefficients. For a term named
    or aliased `x`, look for `x_scale`. Each scale has the dimensions of its predictor.
    The posterior also includes `phi` when the block has more than one design column.

    This is the prior of Zhang et al. (2022) with a normal kernel instead of a double exponential.

    Examples
    --------
    Use a term name to allocate variance across its columns or `"common"` to include all
    common terms except the intercept. These two specifications give the same prior on
    `R2` and the same allocation prior.

    >>> import bambi as bmb
    >>> by_name = {"common": bmb.Prior("R2D2", mean_r2=0.3, prec_r2=10, a=1)}
    >>> by_class = {"common": bmb.R2D2(alpha=3, beta=7, a=1)}

    References
    ----------
    Zhang, Y. D., Naughton, B. P., Bondell, H. D., & Reich, B. J. (2022).
    Bayesian regression using a prior on the model fit: The R2-D2 shrinkage prior.
    Journal of the American Statistical Association, 117(538), 862-874.
    [doi:10.1080/01621459.2020.1825449](https://doi.org/10.1080/01621459.2020.1825449)
    """

    supported_terms = (CommonTerm,)
    required_parameters = ("sigma",)

    def __init__(
        self,
        *,
        mean_r2=None,
        prec_r2=None,
        alpha=None,
        beta=None,
        a=0.5,
        scale=True,
        noncentered=True,
    ):
        if alpha is None and beta is None:
            mean_r2 = 0.5 if mean_r2 is None else mean_r2
            prec_r2 = 2 if prec_r2 is None else prec_r2

            if np.ndim(mean_r2) != 0 or not 0 < mean_r2 < 1:
                raise ValueError("'mean_r2' must be a scalar between 0 and 1.")
            if np.ndim(prec_r2) != 0 or not 0 < prec_r2 < np.inf:
                raise ValueError("'prec_r2' must be a positive finite scalar.")
        else:
            if mean_r2 is not None or prec_r2 is not None:
                raise ValueError("Use either 'alpha' and 'beta' or 'mean_r2' and 'prec_r2'.")

            if alpha is None or beta is None:
                raise ValueError("Specify 'alpha' and 'beta' together.")

            for name, value in (("alpha", alpha), ("beta", beta)):
                if np.ndim(value) != 0 or not 0 < value < np.inf:
                    raise ValueError(f"'{name}' must be a positive finite scalar.")

        if not np.all((np.asarray(a) > 0) & np.isfinite(a)):
            raise ValueError("'a' must be positive and finite.")

        self.mean_r2 = mean_r2
        self.prec_r2 = prec_r2
        self.alpha = alpha
        self.beta = beta
        self.a = a
        self._scale = bool(scale)
        self.scale_factors = {}
        self.noncentered = noncentered

    def __repr__(self):
        args = ", ".join(
            f"{name.removeprefix('_')}={value}"
            for name, value in vars(self).items()
            if value is not None and name != "scale_factors"
        )
        return f"{type(self).__name__}({args})"

    @property
    def scale(self):
        """Whether to scale slope priors by predictor standard deviations. Read-only."""
        return self._scale

    def validate(self, parameter, terms):
        """Check that the block is compatible with the model.

        Parameters
        ----------
        parameter : Conditional
            Model parameter to which the block applies.
        terms : dict
            Terms selected by the block, keyed by name.

        Raises
        ------
        ValueError
            If the model, parameter or terms are unsupported.
        """
        name = type(self).__name__
        family = parameter.spec.family
        parent = family.likelihood.parent
        if (
            not isinstance(family, Gaussian)
            or parameter.name != parent
            or family.link[parent].name != "identity"
            # With competing risks, even a marginal `sigma` has one value per cause.
            # R2D2 currently assumes a single residual scale.
            or family.get_param_spec(parent).coefs_dim is not None
        ):
            raise ValueError(
                f"The {name} prior is only available for the mean of a model with the 'gaussian' "
                "family, the 'identity' link, and no competing risks."
            )

        for term_name, term in terms.items():
            if not isinstance(term, self.supported_terms):
                raise ValueError(f"The {name} prior does not support the term '{term_name}'.")

    def get_hyperpriors(self, terms):
        """Return the hyperpriors shared by the selected terms.

        Parameters
        ----------
        terms : dict
            Terms keyed by name in block order.

        Returns
        -------
        dict
            The prior for `R2` and, for more than one design column, the prior for `phi`.
        """
        alpha, beta = self.alpha, self.beta
        if alpha is None:
            alpha = self.mean_r2 * self.prec_r2
            beta = (1 - self.mean_r2) * self.prec_r2

        priors = {"R2": Prior("Beta", alpha=alpha, beta=beta)}

        # Allocate one weight per design column, regardless of the number of groups.
        coefs_n = sum(term.predictor.size // len(term.predictor) for term in terms.values())
        concentration = np.broadcast_to(self.a, (coefs_n,))

        # For a single column, phi would always be 1.
        if coefs_n > 1:
            priors["phi"] = Prior("Dirichlet", a=concentration)

        return priors


class R2D2M2(R2D2):
    """R2D2M2 prior for common and group-specific terms in a Gaussian model.

    It extends the R2D2 prior to multilevel models. There is one proportion of explained
    variance `R2` for all the terms, and `phi` allocates it among the common coefficients, the
    varying intercepts and the varying slopes:

        R2        ~ Beta(alpha, beta)
        phi       ~ Dirichlet(a)
        beta[j]   ~ Normal(0, sigma * sqrt(phi[j] * R2 / (1 - R2)) / s[j])
        u[k, g]   ~ Normal(0, sigma * sqrt(phi[k] * R2 / (1 - R2)) / s[k])

    All the groups `g` of a varying coefficient `k` share one component of `phi`, so their number
    does not change the prior.

    The parameters are the same as in `R2D2`. The block's `noncentered` setting defaults
    to `True` and applies to all selected terms independently of `Model.noncentered`.

    Notes
    -----
    As in `R2D2`, `scale=True` by default. Each varying slope uses the standard deviation
    of its predictor across all observations, shared by all groups. Varying intercepts
    always use `s[k] = 1`.

    Examples
    --------
    In the sleep study, subjects can differ in their reaction times at the average
    number of days of sleep deprivation and in how quickly their reaction times
    change over the course of the study. The three weights in `phi`
    correspond to the common slope, the varying intercept and the varying slope,
    in that order. Every subject shares the same allocation.

    >>> import bambi as bmb
    >>> data = bmb.load_data("sleepstudy")
    >>> block = bmb.Block("common", "group_specific")
    >>> model = bmb.Model(
    ...     "Reaction ~ scale(Days) + (scale(Days) | Subject)",
    ...     data,
    ...     categorical="Subject",
    ...     priors={block: bmb.R2D2M2(alpha=3, beta=7)},
    ... )

    References
    ----------
    Aguilar, J. E., & Bürkner, P.-C. (2023). Intuitive joint priors for Bayesian linear multilevel
    models: The R2D2M2 prior. Electronic Journal of Statistics, 17(1), 1711-1767.
    [doi:10.1214/23-EJS2136](https://doi.org/10.1214/23-EJS2136)
    """

    supported_terms = (CommonTerm, GroupSpecificTerm)


BLOCK_PRIORS = {"R2D2": R2D2, "R2D2M2": R2D2M2}
