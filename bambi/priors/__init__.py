"""Classes to represent prior distributions and methods to set automatic priors"""

from bambi.priors.prior import Prior
from bambi.priors.r2d2 import R2D2, R2D2M2
from bambi.priors.selection import Block, Param

__all__ = [
    "Block",
    "Param",
    "Prior",
    "R2D2",
    "R2D2M2",
]
