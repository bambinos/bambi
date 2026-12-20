from sys import float_info

import pytensor.tensor as pt

EPS = float_info.epsilon


def probit(x):
    """Probit function that ensures result is in (0, 1)."""
    result = 0.5 + 0.5 * pt.erf(x / pt.sqrt(2))
    result = pt.switch(pt.eq(result, 0), EPS, result)
    result = pt.switch(pt.eq(result, 1), 1 - EPS, result)

    return result


def cloglog(x):
    """Cloglog function that ensures result is in (0, 1)."""
    result = 1 - pt.exp(-pt.exp(x))
    result = pt.switch(pt.eq(result, 0), EPS, result)
    result = pt.switch(pt.eq(result, 1), 1 - EPS, result)

    return result


def logit(x):
    """Logit function that ensures result is in (0, 1)."""
    result = pt.sigmoid(x)
    result = pt.switch(pt.eq(result, 0), EPS, result)
    result = pt.switch(pt.eq(result, 1), 1 - EPS, result)
    return result


def identity(x):
    return x


def inverse_squared(x):
    return pt.reciprocal(pt.sqrt(x))
