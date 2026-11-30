from abc import ABC, abstractmethod
import textwrap

from bambi.priors.prior import Prior, format_prior_arg

VALID_PRIORS = (Prior, int, float, type(None))


class BaseTerm(ABC):
    _alias = None
    _prior = None

    @property
    @abstractmethod
    def term(self): ...

    @property
    @abstractmethod
    def data(self): ...

    @property
    @abstractmethod
    def name(self): ...

    @property
    @abstractmethod
    def shape(self): ...

    @property
    @abstractmethod
    def levels(self): ...

    @property
    @abstractmethod
    def categorical(self): ...

    @property
    def alias(self):
        return self._alias

    @alias.setter
    def alias(self, value):
        assert isinstance(value, str), "Alias must be a string"
        self._alias = value

    @property
    def label(self):
        return self.alias or self.name

    @property
    def prior(self):
        return self._prior

    @prior.setter
    def prior(self, value):
        assert isinstance(value, VALID_PRIORS), f"Prior must be one of {VALID_PRIORS}"
        self._prior = value

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def components(self):
        return self.term.components

    @property
    def spans_intercept(self):
        return self.term.spans_intercept

    def _prior_repr(self, prior, width):
        if isinstance(prior, Prior):
            return prior.dist_repr(width=width)

        if isinstance(prior, dict):
            blocks = [f"{key!r}: {self._prior_repr(value, width)}" for key, value in prior.items()]
            inline = "{" + ", ".join(blocks) + "}"

            if "\n" not in inline and len(inline) <= width:
                return inline

            lines = ["{"]
            for index, (name, value) in enumerate(prior.items()):
                comma = "," if index < len(prior) - 1 else ""
                label = f"{name!r}: "
                block = self._prior_repr(value, width=width - 4 - len(comma) - len(label))
                lines.append(textwrap.indent(label + block, 4 * " "))
                lines[-1] += comma

            return "\n".join([*lines, "}"])

        value = format_prior_arg(prior, width, truncate=True)
        return textwrap.fill(value, width=width, break_on_hyphens=False)

    def __str__(self):
        args = [
            f"name: {self.name}",
            "prior: " + self._prior_repr(self.prior, width=96 - 4 - len("prior: ")),
            f"shape: {self.shape}",
            f"categorical: {self.categorical}",
        ]

        if self.alias:
            args[0] = f"{args[0]} (alias: {self.alias})"

        if self.categorical:
            args += [f"levels: {self.levels}"]

        body = textwrap.indent(",\n".join(args), "    ")
        return f"{type(self).__name__}(\n{body}\n)"
