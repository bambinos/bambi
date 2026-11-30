import textwrap

from bambi.terms.common import CommonTerm


class OffsetTerm(CommonTerm):
    """Representation of a single offset term

    Parameters
    ----------
    term : formulae.terms.terms.Term
        A model term created in formulae.
    prefix : str
        A prefix used for the name of the term.
    """

    def __init__(self, term, prefix):
        super().__init__(term, 1, prefix)
        self.prior = 1

    @property
    def kind(self):
        return "offset"

    @property
    def categorical(self):
        return False

    @property
    def levels(self):
        return []

    def dist_repr(self, width=96) -> str:
        return textwrap.fill(f"{self.name} ~ 1", width=width, break_on_hyphens=False)

    def __repr__(self):
        return f"{type(self).__name__}(term={self.term!r}, prefix={self.prefix!r})"
