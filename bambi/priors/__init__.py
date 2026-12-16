"""Classes to represent prior distributions and methods to set automatic priors"""

from bambi.priors.prior import Prior
from bambi.priors.selection import Block, Param

__all__ = [
    "Block",
    "Param",
    "Prior",
]
