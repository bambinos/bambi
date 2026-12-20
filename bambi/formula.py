import keyword
from collections.abc import Iterable, Mapping, Set

import formulae as fm

from bambi.nonlinear import has_nl_wrapper


class Formula:
    """Model formula

    Allows to describe a model with multiple formulas. The first formula describes the response
    variable and its predictors. The following formulas describe predictors for other parameters
    of the response distribution, allowing distributional models.

    Parameters
    ----------
    formula : str
        A model description written using the formula syntax from the `formulae` library.
    *additionals : tuple of str
        Additional formulas that describe model parameters rather than a response variable.
    nlpars : list or tuple of str, optional
        Names of coefficients used in nonlinear expressions. Terms that reference modeled
        parameters use arithmetic syntax; other terms retain ordinary Formulae syntax.
        Use ``nl(expression)`` to add an arithmetic expression directly to the predictor,
        without an estimated multiplier. For example, ``y ~ nl(exp(b * x) + x) + treatment``
        estimates ``b`` and the usual intercept and treatment effects, but uses ``x`` directly
        inside the wrapper. Use ``0 + nl(expression)`` to omit the additive intercept.
        Parentheses outside ``nl`` retain ordinary formula grouping semantics.
        A formula consisting entirely of unwrapped arithmetic terms and numeric constants
        retains its expression-only interpretation, with no implicit intercept.
        An additional formula can describe how a nonlinear coefficient varies. Coefficients
        without an additional formula have a direct prior and are sampled under their own names.
        Coefficients with a formula use priors for its terms, including intercept-only formulas.
        Additional formulas can also describe ordinary auxiliary likelihood parameters,
        such as `sigma ~ z`.
        Each expression is on its parameter's link scale. The family's inverse link is applied
        once to the complete predictor, including auxiliary parameters. An additional formula
        that references a modeled parameter is evaluated after its dependencies, using their
        values on the response scale. For example, with the log link for Gaussian `sigma`,
        write ``sigma ~ 0 + nl(0.5 * log(variance))`` for a known variance column. The inverse
        link produces its square root.
        Separately modeled nonlinear coefficients use identity links.
    terms : mapping of str to sequences of str, optional
        Map a predictor name to an ordered collection of numeric data columns.
        Each name represents a single term with one coefficient per column.
        The same columns and order are used for prediction and in additional formulas.

    Notes
    -----
    Nonlinear coefficients are scalar by default and do not inherit dimensions from the
    likelihood parameters that use them. Additive coefficient formulas produce one value per
    observation, shared across response categories. Nonlinear coefficient expressions can
    reference vector-valued modeled parameters and retain those dimensions.

    Nonlinear formulas support categorical, count-vector, ordinal, and compatible custom
    numeric vector families. Weighted, censored, truncated, and constrained scalar responses
    are supported where the ordinary family supports the wrapper. New-data weighted predictions
    use unit weights unless a weight column is supplied. See the nonlinear expressions guide
    for supported dimensions, competing risks, and remaining restrictions.

    Examples
    --------
    Give two sensor readings one term name and keep their column labels:

    >>> formula = Formula("y ~ treatment * sensors", terms={"sensors": ["x1", "x2"]})
    >>> formula.terms["sensors"]
    ('x1', 'x2')

    Model an exponential decay with three separately modeled parameters:

    >>> Formula("y ~ a + b * exp(-k * x)", "a ~ 1 + z", nlpars=("a", "b", "k"))
    Formula('y ~ a + b * exp(-k * x)', 'a ~ 1 + z', nlpars=('a', 'b', 'k'))

    Combine a nonlinear contribution with ordinary additive effects:

    >>> Formula("y ~ nl(exp(b * x) + x) + treatment", nlpars=("b",))
    Formula('y ~ nl(exp(b * x) + x) + treatment', nlpars=('b',))
    """

    def __init__(
        self,
        formula: str,
        *additionals: str,
        nlpars: list[str] | tuple[str, ...] | None = None,
        terms: Mapping[str, Iterable[str]] | None = None,
    ):
        self.nlpars = self._check_nlpars(nlpars)
        self.terms = self._check_terms(terms)
        self.main = formula
        self.additionals = additionals
        self.additionals_lhs = [self.check_additional(additional) for additional in additionals]

        if self.is_nonlinear:
            duplicates = {
                name for name in self.additionals_lhs if self.additionals_lhs.count(name) > 1
            }
            if duplicates:
                raise ValueError(f"Duplicate parameter formula(s): {sorted(duplicates)}.")

    @property
    def is_nonlinear(self):
        """Whether the formulas declare nonlinear coefficients or explicit contributions."""
        return bool(self.nlpars) or any(has_nl_wrapper(f) for f in self.get_all_formulas())

    @staticmethod
    def _check_terms(terms):
        if terms is None:
            return {}

        if not isinstance(terms, Mapping):
            raise TypeError("'terms' must map names to ordered collections of column names.")

        # Freeze each selection so every formula sees the same columns and order.
        result = {}
        for name, columns in terms.items():
            if isinstance(columns, (str, bytes, Mapping, Set)) or not isinstance(columns, Iterable):
                raise TypeError(f"Expected an ordered collection of columns for term '{name}'.")

            result[name] = tuple(columns)

        return result

    @staticmethod
    def _check_nlpars(
        nlpars: list[str] | tuple[str, ...] | None,
    ) -> tuple[str, ...]:
        """Validate and normalize nonlinear parameter names."""
        if nlpars is None:
            return ()
        if not isinstance(nlpars, (list, tuple)):
            raise TypeError("'nlpars' must be a list or tuple of strings.")

        invalid = [
            name
            for name in nlpars
            if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name)
        ]
        if invalid:
            raise ValueError(f"'nlpars' entries must be valid Python identifiers: {invalid}.")

        duplicates = {name for name in nlpars if nlpars.count(name) > 1}
        if duplicates:
            raise ValueError(f"Duplicate nonlinear parameter name(s): {sorted(duplicates)}.")
        return tuple(nlpars)

    def check_additional(self, additional: str) -> str:
        """Check if an additional formula matches the expected format

        Parameters
        ----------
        additional : str
            A model formula that describes a model parameter.

        Returns
        -------
        str
            The parameter name on the left-hand side.

        Raises
        ------
        ValueError
            If the formula does not contain a response term.

        ValueError
            If the response term is not a plain name.
        """
        lhs, separator, _ = additional.partition("~")
        response_formula = f"{lhs} ~ 1" if self.is_nonlinear and separator else additional
        response = fm.model_description(response_formula, terms=self.terms).response

        if response is None:
            raise ValueError("Additional formulas must contain a response name.")

        # The response is a name, not a function call, for example
        if not isinstance(response.term.components[0], fm.terms.variable.Variable):
            raise ValueError("The response must be a name")

        return response.term.name

    def get_all_formulas(self):
        """Get all the model formulas

        Returns
        -------
        list of str
            All the formulas in the instance.
        """
        return [self.main] + list(self.additionals)

    def __str__(self):
        formulas = [self.main] + list(self.additionals)
        middle = ", ".join(formulas)
        if self.nlpars:
            middle += f", nlpars={self.nlpars!r}"
        return f"Formula({middle})"

    def _terms_repr(self):
        max_columns = 5
        terms = []

        for name, columns in self.terms.items():
            if len(columns) <= max_columns:
                labels = repr(columns)
            else:
                preview = ", ".join(repr(column) for column in columns[:max_columns])
                labels = f"({preview}, ... {len(columns) - max_columns} more)"

            terms.append(f"{name!r}: {labels}")

        return "{" + ", ".join(terms) + "}"

    def __repr__(self):
        formulas = [self.main] + list(self.additionals)
        middle = ", ".join([f"'{formula}'" for formula in formulas])

        if self.nlpars:
            middle += f", nlpars={self.nlpars!r}"

        if self.terms:
            middle += f", terms={self._terms_repr()}"

        return f"Formula({middle})"


def formula_has_intercept(formula: str) -> bool:
    """Determines if a model formula describes a model with an intercept."""
    description = fm.model_description(formula)
    return any(isinstance(term, fm.terms.Intercept) for term in description.terms)
