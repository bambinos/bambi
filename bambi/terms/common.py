import numpy as np

import formulae.terms

from bambi.terms.base import BaseTerm


class CommonTerm(BaseTerm):
    """A common model term."""

    def __init__(self, term, prior, prefix=None):
        self.term = term
        self.prior = prior
        self.data = term.data
        self.prefix = prefix

        if self.categorical and len(self.levels) == 1 and (self.data == self.data[0]).all():
            raise ValueError(f"The term '{self.name}' has only 1 category!")

        if not self.categorical and self.kind != "offset" and np.all(self.data == self.data[0]):
            raise ValueError(f"The term '{self.name}' is constant!")

    @property
    def term(self):
        return self._term

    @term.setter
    def term(self, value):
        assert isinstance(value, formulae.terms.terms.Term)
        self._term = value

    @property
    def predictor(self):
        # Unlike group-specific terms, common terms have no group expansion.
        return self.data

    @property
    def name(self):
        if self.prefix:
            return f"{self.prefix}_{self.term.name}"
        return self.term.name

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, value):
        self._data = value

    @property
    def kind(self):
        return self.term.kind

    @property
    def shape(self):
        return self.data.shape

    @property
    def categorical(self):
        # If the term has one component, it's categorical if the component is categorical.
        # If the term has more than one component (i.e. it is an interaction), it's categorical if
        # at least one of the components is categorical.
        if self.kind == "interaction":
            return any(component.kind == "categoric" for component in self.term.components)
        return self.kind == "categoric"

    @property
    def levels(self):
        return self.term.levels

    def dist_repr(self, width=96) -> str:
        label = f"{self.label} ~ "
        return label + self._prior_repr(self.prior, width=width - len(label))

    def __repr__(self):
        return (
            f"{type(self).__name__}(term={self.term!r}, "
            f"prior={self.prior!r}, prefix={self.prefix!r})"
        )
