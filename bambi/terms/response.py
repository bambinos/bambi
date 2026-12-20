import textwrap

from formulae.terms import Call

from bambi.terms.base import BaseTerm
from bambi.terms.utils import is_call_of_kind, is_response_of_kind


class ResponseTerm(BaseTerm):
    def __init__(self, response):
        self.matrix = response
        self.component = response.component
        self.is_censored = is_response_of_kind(self.term, "censored")
        self.is_competing_risks = is_response_of_kind(self.term, "risks")
        self.is_constrained = is_response_of_kind(self.term, "constrained")
        self.is_truncated = is_response_of_kind(self.term, "truncated")
        self.is_weighted = is_response_of_kind(self.term, "weighted")
        self.is_counts = is_response_of_kind(self.term, "counts")

        names = ()
        if self.is_weighted:
            names = ("weights",)
        elif self.is_truncated or self.is_constrained:
            names = ("lb", "ub")
        elif self.is_binomial:
            names = ("trials",)
        elif self.is_counts:
            names = ("n",)

        self.scalar_mapping = {}
        self.argument_variables = {}
        for name in names:
            try:
                argument = self.component.get_argument(name)
            except KeyError:
                self.scalar_mapping[name] = None
                continue
            if argument.is_literal:
                self.scalar_mapping[name] = self.component.evaluate_argument(name, {})
            else:
                self.argument_variables[name] = tuple(
                    sorted(self.component.argument_data_names(name))
                )

    @property
    def term(self):
        return self.matrix.term.term

    @property
    def name(self):
        """Name used for the response random variable.

        Formulae names a call by its complete expression (for example, `censored(y, status)`).
        The response name usually comes from the first argument.
        For `c()` and `counts()` calls with column names as positional arguments,
        the name joins those columns with underscores.
        """
        component = self.component
        if self.is_binomial:
            return component.get_argument("successes").variable_name or self.term.name
        if isinstance(component, Call) and component.call.args:
            if self.is_counts or is_call_of_kind(component, "concatenate"):
                names = [argument.variable_name for argument in component.call.args]
                if all(names):
                    return "_".join(names)
            return component.get_argument(0).variable_name or self.term.name
        return self.term.name

    @property
    def full_name(self):
        """The response term name as written by formulae."""
        return self.term.name

    @property
    def data(self):
        return self.term.data

    @property
    def shape(self):
        return self.data.shape

    @property
    def is_binomial(self):
        return self.term.kind == "proportion"

    @property
    def categorical(self):
        return self.term.kind == "categoric"

    @property
    def levels(self):
        if self.is_competing_risks:
            return list(self.component.callee.cause_codes)
        return self.term.levels

    @property
    def reference(self):
        """The reference level of the term.

        It returns `None` when the concept of "reference level" does not apply.
        """
        if self.is_competing_risks or self.term.kind != "categoric":
            return None

        if self.term.levels is None:
            return self.component.reference

        return self.term.levels[0]

    def eval_new_data(self, data):
        """Evaluate response data on a new data frame."""
        return self.matrix.evaluate_response(data)

    def __str__(self):
        name = self.name
        if self.alias:
            name += f" (alias: {self.alias})"
        args = [
            f"name: {name}",
            "prior: " + self._prior_repr(self.prior, width=96 - 4 - len("prior: ")),
            f"shape: {self.shape}",
            f"categorical: {self.categorical}",
        ]
        if self.categorical:
            args.extend([f"levels: {self.levels}", f"reference: {self.reference}"])
        body = textwrap.indent(",\n".join(args), "    ")
        return f"{type(self).__name__}(\n{body}\n)"

    def __repr__(self):
        return f"{type(self).__name__}(response=<ResponseMatrix {self.full_name!r}>)"
