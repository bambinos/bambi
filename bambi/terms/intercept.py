import formulae.terms

from bambi.terms.base import BaseTerm


class InterceptTerm(BaseTerm):
    """The intercept of an additive predictor."""

    kind = "intercept"
    categorical = False
    levels = None
    components = ()
    spans_intercept = True

    def __init__(self, term, prior, prefix=None):
        assert isinstance(term, formulae.terms.terms.Intercept)
        self._term = term
        self.prior = prior
        self.prefix = prefix

    @property
    def term(self):
        return self._term

    @property
    def name(self):
        if self.prefix:
            return f"{self.prefix}_{self.term.name}"
        return self.term.name

    @property
    def data(self):
        return self.term.data

    @property
    def shape(self):
        return self.data.shape

    def dist_repr(self, width=96) -> str:
        label = f"{self.label} ~ "
        return label + self._prior_repr(self.prior, width=width - len(label))

    def __repr__(self):
        return (
            f"{type(self).__name__}(term={self.term!r}, "
            f"prior={self.prior!r}, prefix={self.prefix!r})"
        )
