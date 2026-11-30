import textwrap

from collections.abc import Callable
from sys import float_info
from typing import Any, NamedTuple

import numpy as np

from scipy import special


def force_within_unit_interval(x):
    """Make sure data in unit interval is in (0, 1)."""
    eps = float_info.epsilon
    x[x == 0] = eps
    x[x == 1] = 1 - eps
    return x


def force_greater_than_zero(x):
    """Make sure data in positive reals is in (0, infty)."""
    eps = float_info.epsilon
    x[x == 0] = eps
    return x


def identity(x):
    return x


def cloglog(mu):
    """Cloglog function that ensures the input is greater than 0."""
    mu = force_greater_than_zero(mu)
    return np.log(-np.log(1 - mu))


def invcloglog(eta):
    """Inverse of the cloglog function that ensures result is in (0, 1)."""
    result = 1 - np.exp(-np.exp(eta))
    return force_within_unit_interval(result)


def probit(mu):
    """Probit function that ensures the input is in (0, 1)."""
    mu = force_within_unit_interval(mu)
    return 2**0.5 * special.erfinv(2 * mu - 1)  # pylint: disable=no-member


def invprobit(eta):
    """Inverse of the probit function that ensures result is in (0, 1)."""
    result = 0.5 + 0.5 * special.erf(eta / 2**0.5)  # pylint: disable=no-member
    return force_within_unit_interval(result)


def expit(eta):
    """Expit function that ensures result is in (0, 1)."""
    result = special.expit(eta)  # pylint: disable=no-member
    result = force_within_unit_interval(result)
    return result


def logit(mu):
    """Logit function that ensures the input is in (0, 1)."""
    mu = force_within_unit_interval(mu)
    return special.logit(mu)  # pylint: disable=no-member


def softmax(eta, axis=-1):
    result = special.softmax(eta, axis=axis)  # pylint: disable=no-member
    result = force_within_unit_interval(result)
    return result


def inverse_squared(mu):
    return 1 / mu**2


def inv_inverse_squared(eta):
    return 1 / np.sqrt(eta)


def inverse(mu):
    return 1 / mu


def inv_inverse(eta):
    return 1 / eta


def logexpm1(mu):
    """Inverse softplus, evaluated without overflow or cancellation."""
    mu = np.asarray(mu)
    return mu + np.log(-np.expm1(-mu))


def log1pexp(eta):
    """Softplus, evaluated without overflow."""
    return np.logaddexp(0, eta)


def link_not_implemented(*args, **kwargs):
    raise NotImplementedError("link not implemented")


# link: Known as g in the GLM literature. Maps the response to the linear predictor scale.
# linkinv: Known as g^(-1) in the GLM literature. Maps the linear predictor to the response scale.
class LinksContainer(NamedTuple):
    link: Callable[..., Any]
    inverse_link: Callable[..., Any]


LINKS = {
    "cloglog": LinksContainer(cloglog, invcloglog),
    "identity": LinksContainer(identity, identity),
    "inverse_squared": LinksContainer(inverse_squared, inv_inverse_squared),
    "inverse": LinksContainer(inverse, inv_inverse),
    "log": LinksContainer(np.log, np.exp),
    "logexpm1": LinksContainer(logexpm1, log1pexp),
    "logit": LinksContainer(logit, expit),
    "probit": LinksContainer(probit, invprobit),
    "softmax": LinksContainer(link_not_implemented, softmax),
}


class Link:
    """Representation of a link function

    This object contains two main functions. One is the link function itself, the function
    that maps values in the response scale to the linear predictor, and the other is the inverse
    of the link function, that maps values of the linear predictor to the response scale.

    The great majority of users will never interact with this class unless they want to create
    a custom `Family` with a custom `Link`. This is automatically handled for all the built-in
    families.

    Parameters
    ----------
    name : str
        The name of the link function. If it is a known name, it's not necessary to pass any
        other arguments because functions are already defined internally. If not known,
        `inverse_link` must be specified.
    link : function or None, optional
        A function that maps the response to the linear predictor. Known as the :math:`g` function
        in GLM jargon. It is optional for custom links because Bambi does not currently use it.
    inverse_link : function or None, optional
        A function that maps the linear predictor to the response. Known as the :math:`g^{-1}`
        function in GLM jargon. For custom links, it must be compatible with the active backend,
        which is currently PyMC.
    """

    def __init__(self, name, link=None, inverse_link=None):
        self.name = name
        self.link = link
        self.inverse_link = inverse_link

        if name in LINKS:
            self.link = LINKS[name].link
            self.inverse_link = LINKS[name].inverse_link
        else:
            if inverse_link is None:
                raise ValueError(
                    f"Link name '{name}' is not supported and 'inverse_link' is unspecified."
                )

    def __str__(self):
        args = [
            f"name: {self.name}",
            f"link: {self.link}",
            f"inverse_link: {self.inverse_link}",
        ]
        body = textwrap.indent(",\n".join(args), "    ")
        return f"{type(self).__name__}(\n{body}\n)"

    def __repr__(self):
        args = [repr(self.name)]
        if self.name not in LINKS:
            for name in ("link", "inverse_link"):
                function = getattr(self, name)
                if function is not None:
                    args.append(f"{name}={getattr(function, '__name__', repr(function))}")
        return f"{type(self).__name__}({', '.join(args)})"
