import inspect
import functools

import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pymc.distributions.dist_math import check_parameters, normal_lccdf
from pymc.distributions.distribution import support_point
from pymc.distributions.shape_utils import _change_dist_size, rv_size_is_none
from pymc.logprob.transforms import Transform
from pytensor.tensor.special import softmax

from bambi.backend.pymc.links import (
    cloglog,
    identity,
    inverse_squared,
    logit,
    probit,
)


class LocScaleTransform(Transform):
    """Map a coefficient to a standardized offset for sampling.

    The last two inputs to the random variable give its location and scale.
    The backward map returns the coefficient in its original units.
    """

    name = "locscale"
    ndim_supp = 0

    def forward(self, value, *inputs):
        location = inputs[-2]
        scale = inputs[-1]
        return (value - location) / scale

    def backward(self, value, *inputs):
        location = inputs[-2]
        scale = inputs[-1]
        return location + scale * value

    def log_jac_det(self, value, *inputs):
        scale = pt.broadcast_to(inputs[-1], value.shape)
        return pt.log(pt.abs(scale))


loc_scale_transform = LocScaleTransform()


def loglogistic_logp(value, mu, alpha):
    """Log-probability of the log-logistic distribution."""
    z = (pt.log(value) - mu) / alpha
    logp = z - pt.log(alpha) - pt.log(value) - 2 * pt.softplus(z)
    logp = pt.switch(pt.gt(value, 0), logp, -np.inf)
    return check_parameters(logp, alpha > 0, msg="alpha > 0")


def loglogistic_logcdf(value, mu, alpha):
    """Log-CDF of the log-logistic distribution."""
    z = (pt.log(value) - mu) / alpha
    logcdf = -pt.softplus(-z)
    logcdf = pt.switch(pt.gt(value, 0), logcdf, -np.inf)
    return check_parameters(logcdf, alpha > 0, msg="alpha > 0")


def loglogistic_random(mu, alpha, rng=None, size=None):
    """Draw log-logistic variates by exponentiating logistic variates."""
    return np.exp(rng.logistic(loc=mu, scale=alpha, size=size))


def loglogistic_support_point(_rv, size, mu, alpha):
    """Return the median, a finite point in the distribution support."""
    median = pt.exp(mu + pt.zeros_like(alpha))
    if not rv_size_is_none(size):
        median = pt.full(size, median)
    return median


class LogLogistic:
    """Log-logistic distribution parameterized by log-location and scale.

    Equivalently, the logarithm of a log-logistic random variable follows a
    logistic distribution with location ``mu`` and scale ``alpha``.
    """

    def __new__(cls, name, mu, alpha, **kwargs):
        return pm.CustomDist(
            name,
            mu,
            alpha,
            random=loglogistic_random,
            logp=loglogistic_logp,
            logcdf=loglogistic_logcdf,
            support_point=loglogistic_support_point,
            signature="(),()->()",
            class_name=cls.__name__,
            **kwargs,
        )

    @classmethod
    def dist(cls, mu, alpha, **kwargs):
        return pm.CustomDist.dist(
            mu,
            alpha,
            random=loglogistic_random,
            logp=loglogistic_logp,
            logcdf=loglogistic_logcdf,
            support_point=loglogistic_support_point,
            signature="(),()->()",
            class_name=cls.__name__,
            **kwargs,
        )


def _interior_beta_logp(value, mu, kappa):
    """Log-density of the interior Beta(mu * kappa, (1 - mu) * kappa) component.

    Boundary values are replaced by 0.5 so that neither the value nor the gradient are infinite
    or undefined. The caller must discard the result at the boundaries.
    """
    is_interior = pt.gt(value, 0) & pt.lt(value, 1)
    value = pt.switch(is_interior, value, 0.5)
    return pm.logp(pm.Beta.dist(alpha=mu * kappa, beta=(1 - mu) * kappa), value)


def _sigmoid_logit_shift(p, shift):
    """Compute sigmoid(logit(p) - shift) directly from p.

    The result is finite when p is 0 or 1.
    """
    # Working on the logit scale avoids overflow in exp(shift).
    # Endpoint gradients can be undefined, but this is only used for random draws.
    return pt.sigmoid(pt.log(p) - pt.log1p(-p) - shift)


def ordered_beta_logp(value, mu, kappa, c0, c1):
    """Log-probability of the ordered beta distribution."""
    eta = pt.log(mu) - pt.log1p(-mu)
    # P(Y = 0) = 1 - sigmoid(eta - c0) and P(Y = 1) = sigmoid(eta - c1)
    log_p0 = pt.log(pt.sigmoid(c0 - eta))
    log_p1 = pt.log(pt.sigmoid(eta - c1))
    log_interior = pt.log(pt.sigmoid(eta - c0) - pt.sigmoid(eta - c1))
    log_interior = log_interior + _interior_beta_logp(value, mu, kappa)
    logp = pt.switch(pt.eq(value, 0), log_p0, pt.switch(pt.eq(value, 1), log_p1, log_interior))
    logp = pt.switch((value >= 0) & (value <= 1), logp, -np.inf)
    return check_parameters(logp, kappa > 0, c0 < c1, msg="kappa > 0, c0 < c1")


def ordered_beta_dist(mu, kappa, c0, c1, size):
    """Build the ordered beta random graph."""
    if rv_size_is_none(size):
        size = pt.broadcast_shape(mu, kappa, c0, c1)
    p0 = 1 - _sigmoid_logit_shift(mu, c0)
    p1 = _sigmoid_logit_shift(mu, c1)
    interior = pm.Beta.dist(alpha=mu * kappa, beta=(1 - mu) * kappa, size=size)
    u = pm.Uniform.dist(size=size)
    return pt.switch(u < p0, 0.0, pt.switch(u > 1 - p1, 1.0, interior))


class OrderedBeta:
    """Ordered beta distribution parameterized by mean, sample size, and two cutpoints.

    `P(Y = 0) = 1 - sigmoid(logit(mu) - c0)`, `P(Y = 1) = sigmoid(logit(mu) - c1)`, and the
    remaining probability is spread on the interior as a Beta(mu * kappa, (1 - mu) * kappa).
    The cutpoints must satisfy `c0 < c1`.
    """

    def __new__(cls, name, mu, kappa, c0, c1, **kwargs):
        return pm.CustomDist(
            name,
            mu,
            kappa,
            c0,
            c1,
            dist=ordered_beta_dist,
            logp=ordered_beta_logp,
            signature="(),(),(),()->()",
            class_name=cls.__name__,
            **kwargs,
        )

    @classmethod
    def dist(cls, mu, kappa, c0, c1, **kwargs):
        return pm.CustomDist.dist(
            mu,
            kappa,
            c0,
            c1,
            dist=ordered_beta_dist,
            logp=ordered_beta_logp,
            signature="(),(),(),()->()",
            class_name=cls.__name__,
            **kwargs,
        )


def zero_one_inflated_beta_logp(value, mu, kappa, zoi, coi):
    """Log-probability of the zero-one-inflated beta distribution."""
    # P(Y = 0) = zoi * (1 - coi) and P(Y = 1) = zoi * coi
    log_p0 = pt.log(zoi) + pt.log1p(-coi)
    log_p1 = pt.log(zoi) + pt.log(coi)
    log_interior = pt.log1p(-zoi) + _interior_beta_logp(value, mu, kappa)
    logp = pt.switch(pt.eq(value, 0), log_p0, pt.switch(pt.eq(value, 1), log_p1, log_interior))
    logp = pt.switch((value >= 0) & (value <= 1), logp, -np.inf)
    return check_parameters(
        logp,
        kappa > 0,
        zoi >= 0,
        zoi <= 1,
        coi >= 0,
        coi <= 1,
        msg="kappa > 0, 0 <= zoi <= 1, 0 <= coi <= 1",
    )


def zero_one_inflated_beta_dist(mu, kappa, zoi, coi, size):
    """Build the zero-one-inflated beta random graph."""
    if rv_size_is_none(size):
        size = pt.broadcast_shape(mu, kappa, zoi, coi)
    interior = pm.Beta.dist(alpha=mu * kappa, beta=(1 - mu) * kappa, size=size)
    is_boundary = pm.Bernoulli.dist(p=zoi, size=size)
    is_one = pm.Bernoulli.dist(p=coi, size=size)
    return pt.switch(is_boundary, pt.switch(is_one, 1.0, 0.0), interior)


class ZeroOneInflatedBeta:
    """Zero-one-inflated beta distribution parameterized by mean, sample size, and inflation.

    `zoi` is the probability of a value at the boundaries and `coi` is the probability that such
    a value is 1. The remaining probability `1 - zoi` is spread on the interior as a
    Beta(mu * kappa, (1 - mu) * kappa).
    """

    def __new__(cls, name, mu, kappa, zoi, coi, **kwargs):
        return pm.CustomDist(
            name,
            mu,
            kappa,
            zoi,
            coi,
            dist=zero_one_inflated_beta_dist,
            logp=zero_one_inflated_beta_logp,
            signature="(),(),(),()->()",
            class_name=cls.__name__,
            **kwargs,
        )

    @classmethod
    def dist(cls, mu, kappa, zoi, coi, **kwargs):
        return pm.CustomDist.dist(
            mu,
            kappa,
            zoi,
            coi,
            dist=zero_one_inflated_beta_dist,
            logp=zero_one_inflated_beta_logp,
            signature="(),(),(),()->()",
            class_name=cls.__name__,
            **kwargs,
        )


def get_dist_args(dist: pm.Distribution) -> list[str]:
    """Get the argument names of a PyMC distribution

    The argument names are the names of the parameters of the distribution.

    Parameters
    ----------
    dist : pm.Distribution
        The PyMC distribution for which we want to extract the argument names.

    Returns
    -------
    list[str]
        The names of the arguments.
    """
    # Get all args but the first one which is usually 'cls', plus the keyword-only ones
    # (e.g. 'sigma' in `pm.StudentT` and 'nu' in `pm.ExGaussian`)
    spec = inspect.getfullargspec(dist.dist)
    return spec.args[1:] + spec.kwonlyargs


def make_cure_distribution(distribution):
    """Wrap a univariate event-time distribution with a cure probability.

    The base distribution must have scalar support, finite support points, and a log-CDF.
    Cured subjects have an infinite event time.

    Parameters
    ----------
    distribution : type
        Distribution exposing the PyMC constructor and dist interfaces.

    Returns
    -------
    type
        Distribution accepting the base parameters and a keyword-only cure probability.
    """
    dist_args = get_dist_args(distribution)

    def build(name, *args, cure, **kwargs):
        parameters = dict(zip(dist_args, args, strict=False))
        parameters.update({arg: kwargs.pop(arg) for arg in dist_args if arg in kwargs})
        parameter_names = tuple(parameters)

        def base_dist(params, **options):
            return distribution.dist(**dict(zip(parameter_names, params, strict=True)), **options)

        def logp(value, cure, *params):
            base = base_dist(params)
            # Evaluating the base at infinity can produce undefined gradients.
            finite_value = pt.switch(pt.isinf(value), support_point(base), value)
            result = pt.log1p(-cure) + pm.logp(base, finite_value)
            result = pt.switch(pt.eq(value, np.inf), pt.log(cure), result)
            result = pt.switch(pt.eq(value, -np.inf), -np.inf, result)
            return check_parameters(result, cure >= 0, cure <= 1)

        def logcdf(value, cure, *params):
            base = base_dist(params)
            finite_value = pt.switch(pt.isinf(value), support_point(base), value)
            base_logcdf = pm.logcdf(base, finite_value)
            result = pt.log1p(-cure) + base_logcdf
            result = pt.switch(pt.eq(value, np.inf), 0.0, result)
            result = pt.switch(pt.eq(value, -np.inf), -np.inf, result)
            return check_parameters(result, cure >= 0, cure <= 1)

        def dist(cure, *args):
            *params, size = args
            if rv_size_is_none(size):
                size = pt.broadcast_shape(cure, *params)
            times = base_dist(params, size=size)
            cured = pm.Bernoulli.dist(p=cure, size=size)
            return pt.switch(cured, np.inf, times)

        def finite_support_point(_rv, size, cure, *params):
            point = support_point(base_dist(params)) + pt.zeros_like(cure)
            if not rv_size_is_none(size):
                point = pt.full(size, point)
            return point

        constructor = pm.CustomDist.dist if name is None else functools.partial(pm.CustomDist, name)
        rv = constructor(
            cure,
            *parameters.values(),
            dist=dist,
            logp=logp,
            logcdf=logcdf,
            support_point=finite_support_point,
            signature=",".join("()" for _ in range(len(parameters) + 1)) + "->()",
            class_name=f"Cure{distribution.__name__}",
            **kwargs,
        )

        @_change_dist_size.register(type(rv.owner.op))
        def change_cure_size(_op, rv, new_size, expand):
            if expand:
                new_size = tuple(new_size) + tuple(rv.shape)
            # CustomDist's resize handler in PyMC 6.3.2 reuses the original parameters.
            # Read them from this RV so cloned models use their updated data.
            _, cure, *inputs = rv.owner.inputs
            params = dict(zip(parameter_names, inputs[: len(parameter_names)], strict=True))
            return build(None, cure=cure, **params, size=new_size)

        return rv

    class CureDistribution:
        def __new__(cls, name, *args, cure, **kwargs):
            return build(name, *args, cure=cure, **kwargs)

        @classmethod
        def dist(cls, *args, cure, **kwargs):
            return build(None, *args, cure=cure, **kwargs)

    return CureDistribution


CureExponential = make_cure_distribution(pm.Exponential)
CureGamma = make_cure_distribution(pm.Gamma)
CureLogNormal = make_cure_distribution(pm.LogNormal)
CureLogLogistic = make_cure_distribution(LogLogistic)
CureWeibull = make_cure_distribution(pm.Weibull)


def horseshoe(name, tau_nu=3, lam_nu=1, dims=None):
    """Define coefficients with a horseshoe prior.

    This is an internal helper that constructs the PyMC random variables
    corresponding to a horseshoe prior for regression coefficients.
    It is not intended to be called directly by users.

    Parameters
    ----------
    name : str
        Base name of the coefficient as registered in the PyMC model.
    tau_nu : int or float
        Degrees of freedom of the global scale parameter `tau`. Default is 3.
    lam_nu : int or float
        Degrees of freedom of the local scale parameter `lam`.
        Default is 1 (equivalent to a Half-Cauchy).
    dims : str or sequence of str, optional
        Dimensions passed to PyMC. Default is `None`.

    Returns
    -------
    pm.Deterministic
        Deterministic PyMC variable representing coefficients with a horseshoe prior.
    """
    tau = pm.HalfStudentT(f"{name}_tau", nu=tau_nu)
    lam = pm.HalfStudentT(f"{name}_lam", nu=lam_nu, dims=dims)
    beta_raw = pm.Normal(f"{name}_raw", 0, 1, dims=dims)
    beta = pm.Deterministic(name, beta_raw * tau * lam, dims=dims)
    return beta


def regularized_horseshoe(
    name, tau_nu=3, lam_nu=1, tau_sigma=1, slab_scale=2, slab_nu=4, dims=None
):
    """Define coefficients with a regularized horseshoe prior.

    This is an internal helper that constructs the PyMC random variables
    corresponding to the regularized horseshoe prior of Piironen and Vehtari (2017)
    for regression coefficients. It is not intended to be called directly by users.

    The slab bounds the scale of every coefficient by `c`, where
    `c ** 2 ~ InverseGamma(slab_nu / 2, slab_nu * slab_scale ** 2 / 2)`. Coefficients
    whose local scale is small are shrunk like in the horseshoe, and large ones are
    regularized as if they had a `Normal(0, c)` prior. As `slab_scale` grows, the
    prior approaches the horseshoe.

    Parameters
    ----------
    name : str
        Base name of the coefficient as registered in the PyMC model.
    tau_nu : int or float
        Degrees of freedom of the global scale parameter `tau`. Default is 3.
    lam_nu : int or float
        Degrees of freedom of the local scale parameter `lam`.
        Default is 1 (equivalent to a Half-Cauchy).
    tau_sigma : int or float
        Scale of the global scale parameter `tau`. Default is 1.
    slab_scale : int or float
        Scale of the slab. Default is 2.
    slab_nu : int or float
        Degrees of freedom of the slab. Default is 4.
    dims : str or sequence of str, optional
        Dimensions passed to PyMC. Default is `None`.

    Returns
    -------
    pm.Deterministic
        Deterministic PyMC variable representing coefficients with a regularized
        horseshoe prior.

    References
    ----------
    Piironen, J., & Vehtari, A. (2017). Sparsity information and regularization in the
    horseshoe and other shrinkage priors. Electronic Journal of Statistics, 11(2).
    """
    tau = pm.HalfStudentT(f"{name}_tau", nu=tau_nu, sigma=tau_sigma)
    lam = pm.HalfStudentT(f"{name}_lam", nu=lam_nu, dims=dims)
    c2_raw = pm.InverseGamma(f"{name}_c2_raw", alpha=slab_nu / 2, beta=slab_nu / 2)
    c2 = slab_scale**2 * c2_raw
    lam_tilde = pt.sqrt(c2 * lam**2 / (c2 + tau**2 * lam**2))
    beta_raw = pm.Normal(f"{name}_raw", 0, 1, dims=dims)
    beta = pm.Deterministic(name, beta_raw * tau * lam_tilde, dims=dims)
    return beta


MAPPING = {
    "AdjacentCategory": pm.Categorical,
    "ContinuationRatio": pm.Categorical,
    "Cumulative": pm.Categorical,
    "CureExponential": CureExponential,
    "CureGamma": CureGamma,
    "CureLogNormal": CureLogNormal,
    "CureLogLogistic": CureLogLogistic,
    "CureWeibull": CureWeibull,
    "Horseshoe": horseshoe,
    "LogLogistic": LogLogistic,
    "OrderedBeta": OrderedBeta,
    "OrderedStereotype": pm.Categorical,
    "RegularizedHorseshoe": regularized_horseshoe,
    "StoppingRatio": pm.Categorical,
    "ZeroOneInflatedBeta": ZeroOneInflatedBeta,
}

INVERSE_LINKS = {
    "cloglog": cloglog,
    "identity": identity,
    "inverse_squared": inverse_squared,
    "inverse": pt.reciprocal,
    "log": pt.exp,
    "logexpm1": pm.math.log1pexp,
    "logit": logit,
    "probit": probit,
    "softmax": functools.partial(softmax, axis=-1),
}


def get_distribution(dist):
    """Return a PyMC distribution."""
    if isinstance(dist, str):
        if dist in MAPPING:
            dist = MAPPING[dist]
        elif hasattr(pm, dist):
            dist = getattr(pm, dist)
        else:
            raise ValueError(f"The Distribution '{dist}' was not found in PyMC")
    return dist


def get_distribution_from_prior(prior):
    if prior.dist is not None:
        distribution = prior.dist
    else:
        distribution = get_distribution(prior.name)
    return distribution


def get_distribution_from_likelihood(likelihood):
    """
    It works because both `Prior` and `Likelihood` instances have a `name` and a `dist` argument.
    """
    return get_distribution_from_prior(likelihood)


def make_weighted_logp(dist: pm.Distribution, parameter_names: list[str]):
    """Create a function to compute a weighted logp

    Parameters
    ----------
    dist : pm.Distribution
        The PyMC distribution for which we want to get the weighted logp.
    parameter_names : list[str]
        The names of the distribution parameters, in the order they are passed.

    Returns
    -------
    A function that computes the weighted logp.
    """

    # NOTE: Should we weight the logp or weight the p? This does the first.
    def logp(value, *dist_params):
        *dist_params, weights = dist_params
        weights = pt.as_tensor_variable(weights)
        parameters = dict(zip(parameter_names, dist_params, strict=True))
        return weights * pm.logp(dist.dist(**parameters), value)

    return logp


def make_weighted_distribution(dist: pm.Distribution):
    dist_args = get_dist_args(dist)

    def make_cdist(parameter_names):
        def cdist(*params):
            *dist_params, _weights, size = params
            parameters = dict(zip(parameter_names, dist_params, strict=True))
            return dist.dist(**parameters, size=size)

        return cdist

    # Get distribution name in a safe way.
    rv_op = getattr(dist, "rv_op", None)
    print_name = getattr(rv_op, "_print_name", ())
    dist_name = print_name[0] if print_name else "Dist"
    class_name = f"Weighted{dist_name}"

    class WeightedDistribution:
        # We pass 'logp' to get the weighted logp, and we pass 'dist' to make sure
        # the random draws are generated using the correct parameter values.
        # Distribution.dist is the method that handles the parameters and with this approach
        # we are sure that we use it.
        def __new__(cls, name, weights, **kwargs):
            # Parameters are passed by position to `pm.CustomDist`, and by name to the
            # distribution, as they may not be its leading arguments (e.g. 'mu' and 'sigma' in
            # `pm.Gamma`).
            parameter_names = [arg for arg in dist_args if arg in kwargs]
            dist_params = [kwargs.pop(arg) for arg in parameter_names]
            return pm.CustomDist(
                name,
                *dist_params,
                weights,
                logp=make_weighted_logp(dist, parameter_names),
                dist=make_cdist(parameter_names),
                class_name=class_name,
                **kwargs,
            )

        @classmethod
        def dist(cls, **kwargs):
            parameter_names = [arg for arg in dist_args if arg in kwargs]
            dist_params = [kwargs.pop(arg) for arg in parameter_names]
            weights = 1 if "weights" not in kwargs else kwargs.pop("weights")
            return pm.CustomDist.dist(
                *dist_params,
                weights,
                logp=make_weighted_logp(dist, parameter_names),
                dist=make_cdist(parameter_names),
                class_name=class_name,
                **kwargs,
            )

    return WeightedDistribution


def make_competing_risks_logp(dist: pm.Distribution, parameter_names: list[str]):
    """Create a right-censored competing-risks log-likelihood from a PyMC distribution.

    For an event of cause k, p(y, J=k) = f_k(y) prod_{j != k} S_j(y).
    For right censoring, p(T > y) = prod_j S_j(y).

    The distribution parameters must have a final axis indexing causes.
    Each cause follows the same distributional family,
    with its own parameters and conditionally independent latent event time.
    """

    def logp(value, *dist_params, status, cause):
        parameters = dict(zip(parameter_names, dist_params, strict=True))
        base_dist = dist.dist(**parameters)  # (n, K)
        value = pt.shape_padright(value)  # (n, 1)
        log_density = pm.logp(base_dist, value)  # (n, K)

        log_survival_by_cause = _compute_logccdf(dist, base_dist, value, dist_params)

        log_survival = pt.sum(log_survival_by_cause, axis=-1)  # (n, )

        # Causes use one-based codes, while right-censored rows use zero.
        # Clipping makes zero a valid dummy index for the selections below.
        cause_index = pt.maximum(cause - 1, 0)
        rows = pt.arange(log_density.shape[0])

        # Gather the density indexed by `cause`: log f_k(y)
        selected_density = log_density[rows, cause_index]

        # P(T = y, J = k) = f_k(y) prod_{j != k} S_j(y).
        # Sum the other causes directly rather than subtracting log S_k(y) from the total.
        # The latter can produce NaN when log S_k(y) and the total both underflow to -inf.
        is_selected_cause = pt.eq(pt.arange(log_density.shape[-1]), cause_index[:, None])
        log_survival_other_causes = pt.sum(
            pt.where(is_selected_cause, 0, log_survival_by_cause), axis=-1
        )
        event_logp = selected_density + log_survival_other_causes

        # Exact events use their cause-specific density. Right censoring uses total survival.
        return pt.switch(pt.eq(status, 0), event_logp, log_survival)

    return logp


def _compute_logccdf(
    dist: pm.Distribution, base_dist: pt.TensorVariable, value: pt.TensorVariable, params: tuple
) -> pt.TensorVariable:
    """Compute stable log survival probabilities."""
    if dist is pm.Exponential:
        (lam,) = params
        return -lam * value

    if dist is pm.Weibull:
        alpha, beta = params
        return -((value / beta) ** alpha)

    if dist is pm.Gamma:
        mu, sigma = params
        alpha = (mu / sigma) ** 2
        beta = mu / sigma**2
        return _log_gamma_survival(alpha, beta * value)

    if dist is pm.Wald:
        mu, lam = params
        q = value / mu
        root = pt.sqrt(value / lam)
        log_first_term = normal_lccdf(0, 1, (q - 1.0) / root)
        log_second_term = 2.0 * lam / mu + pm.logcdf(pm.Normal.dist(0, 1), -(q + 1.0) / root)
        return pm.math.logdiffexp(log_first_term, log_second_term)

    return pm.logccdf(base_dist, value)


def _log_gamma_survival(alpha: pt.TensorVariable, value: pt.TensorVariable) -> pt.TensorVariable:
    """Compute log(Q(alpha, value)), including a stable upper-tail approximation."""
    direct = pt.log(pt.gammaincc(alpha, value))

    # `gammaincc` underflows in the extreme upper tail.
    # There the first two terms of its asymptotic expansion are accurate and stay on the log scale.
    # Keep the direct expression whenever it is representable.
    # It is more accurate around the body of the distribution, especially for large alpha.
    tail = (
        -value + (alpha - 1.0) * pt.log(value) - pt.gammaln(alpha) + pt.log1p((alpha - 1.0) / value)
    )
    return pt.switch(pt.isinf(direct), tail, direct)


def create_competing_risks_dist(dist: pm.Distribution, parameter_names: list[str]):
    """Create the distribution of the first event among the competing causes."""

    def fun(*params):
        *dist_params, _status, _cause, _size = params
        parameters = dict(zip(parameter_names, dist_params, strict=True))
        return pt.min(dist.dist(**parameters), axis=-1)

    return fun


def make_competing_risks_distribution(dist: pm.Distribution):
    """Wrap a PyMC distribution as a right-censored competing-risks likelihood."""
    dist_args = get_dist_args(dist)

    # Get distribution name in a safe way.
    rv_op = getattr(dist, "rv_op", None)
    print_name = getattr(rv_op, "_print_name", ())
    dist_name = print_name[0] if print_name else "Dist"
    class_name = f"CompetingRisks{dist_name}"

    class CompetingRisksDistribution:
        def __new__(cls, name, status, cause, **kwargs):
            parameter_names = [arg for arg in dist_args if arg in kwargs]
            dist_params = [kwargs.pop(arg) for arg in parameter_names]
            cr_logp = make_competing_risks_logp(dist, parameter_names)

            def logp(value, *inputs):
                *dist_params, status, cause = inputs
                return cr_logp(value, *dist_params, status=status, cause=cause)

            # The symbolic distribution derives random draws automatically.
            # logp is supplied separately.
            cr_dist = create_competing_risks_dist(dist, parameter_names)
            signature = ",".join(["(cause)"] * len(parameter_names) + ["()", "()"]) + "->()"
            return pm.CustomDist(
                name,
                *dist_params,
                status,
                cause,
                logp=logp,
                dist=cr_dist,
                class_name=class_name,
                signature=signature,
                **kwargs,
            )

    return CompetingRisksDistribution
