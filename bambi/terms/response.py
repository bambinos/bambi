import inspect
import textwrap

import formulae.terms
from formulae.terms.call_resolver import LazyOperator, LazyValue, get_function_from_module
from formulae.terms.call_utils import CallVarsExtractor
from formulae.utils import flatten_list

from bambi.terms.base import BaseTerm
from bambi.terms.utils import is_call_of_kind, is_response_of_kind


class ResponseTerm(BaseTerm):
    def __init__(self, response):
        self.term = response.term.term
        self.is_censored = is_response_of_kind(self.term, "censored")
        self.is_competing_risks = is_response_of_kind(self.term, "risks")
        self.is_constrained = is_response_of_kind(self.term, "constrained")
        self.is_truncated = is_response_of_kind(self.term, "truncated")
        self.is_weighted = is_response_of_kind(self.term, "weighted")
        self.is_counts = is_response_of_kind(self.term, "counts")
        self.is_binomial = self.term.kind == "proportion"  # NOTE: could update formulae pkg
        # Arguments of the response call that are scalars, such as ``lb=-1``, map to their value
        # and to ``None`` when they are omitted. Arguments that are expressions are not included.
        self.scalar_mapping = self._get_scalar_mapping()

    def call_arguments(self) -> dict:
        """Lazy arguments of the response call, keyed by the parameter names of its function."""
        component = self.components[0]
        function = get_function_from_module(component.call.callee, component.env)
        signature = inspect.signature(function)
        return signature.bind(*component.call.args, **component.call.kwargs).arguments

    def argument_variables(self) -> dict[str, tuple[str, ...]]:
        """Data variables used by the arguments that are expressions.

        Arguments that are scalars, see ``scalar_mapping``, are not included.
        """
        names = [name for name in self._argument_names() if name not in self.scalar_mapping]
        arguments = self.call_arguments() if names else {}
        variables = {}
        for name in names:
            argument = arguments[name]
            found = flatten_list([argument.accept(CallVarsExtractor(argument))])
            variables[name] = tuple(
                var for var in dict.fromkeys(found) if var and var in self.term.var_names
            )
        return variables

    def _argument_names(self) -> tuple[str, ...]:
        """Arguments of the response call that are either a scalar or an expression."""
        if self.is_weighted:
            return ("weights",)
        if self.is_truncated or self.is_constrained:
            return ("lb", "ub")
        if self.is_binomial:
            return ("trials",)
        if self.is_counts:
            return ("n",)
        return ()

    def _get_scalar_mapping(self) -> dict:
        arguments = self.call_arguments() if self._argument_names() else {}
        mapping = {}
        for name in self._argument_names():
            argument = arguments.get(name)
            if argument is None or (isinstance(argument, LazyValue) and argument.value is None):
                mapping[name] = None
            elif _is_scalar(argument):
                mapping[name] = argument.eval({}, self.components[0].env)
        return mapping

    @property
    def term(self):
        return self._term

    @term.setter
    def term(self, value):
        assert isinstance(value, formulae.terms.terms.Term)
        self._term = value

    @property
    def name(self):
        """Name used for the response random variable.

        Formulae names a call by its complete expression (for example, `censored(y, status)`).
        The response name usually comes from the first argument.
        For `c()` and `counts()` calls with column names as positional arguments,
        the name joins those columns with underscores.
        """
        if len(self.components) == 1:
            component = self.components[0]
            if hasattr(component, "call") and component.call.args:
                if self.is_counts or is_call_of_kind(component, "concatenate"):
                    names = [getattr(argument, "name", None) for argument in component.call.args]
                    if all(names):
                        return "_".join(names)
                response = component.call.args[0]
                response_name = getattr(response, "name", None)
                if response_name:
                    return response_name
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
    def categorical(self):
        return self.term.kind == "categoric"

    @property
    def levels(self):
        if self.is_competing_risks:
            transform = self.components[0].call.stateful_transform
            return list(transform.cause_codes)
        return self.term.levels

    @property
    def reference(self):
        """The reference level of the term.

        It returns `None` when the concept of "reference level" does not apply.
        """
        if self.is_competing_risks or self.term.kind != "categoric":
            return None

        if self.term.levels is None:
            return self.term.components[0].reference

        return self.term.levels[0]

    def eval_new_data(self, data):
        """Evaluate response data on a new data frame."""
        if len(self.components) != 1:
            return self.term.eval_new_data(data)

        component = self.components[0]
        if not hasattr(component, "call"):
            return self.term.eval_new_data(data)

        # Some transformations are stateful (e.g. risks)
        function = component.call.stateful_transform
        if function is None:
            function = get_function_from_module(component.call.callee, component.env)
        args = [
            arg.eval(data, component.env) if hasattr(arg, "eval") else arg
            for arg in component.call.args
        ]
        kwargs = {
            name: value.eval(data, component.env) if hasattr(value, "eval") else value
            for name, value in component.call.kwargs.items()
        }
        value = function(*args, **kwargs)
        if hasattr(value, "eval"):
            return value.eval()
        return value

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


def _is_scalar(argument) -> bool:
    """Whether a lazy argument is a literal, possibly with a sign such as in ``-5``."""
    if isinstance(argument, LazyValue):
        return argument.value is not None
    if isinstance(argument, LazyOperator) and argument.symbol in ("+", "-"):
        return len(argument.args) == 1 and _is_scalar(argument.args[0])
    return False
