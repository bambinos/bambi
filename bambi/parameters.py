from abc import ABC, abstractmethod
from dataclasses import dataclass
import textwrap

from bambi.defaults import get_default_prior
from bambi.priors import Block, Param, Prior
from bambi.terms import (
    CommonTerm,
    GroupSpecificTerm,
    HSGPTerm,
    InterceptTerm,
    OffsetTerm,
    SmoothTerm,
)
from bambi.terms.utils import is_hsgp_term, is_smooth_term


class Marginal(ABC):
    """A modeled quantity with a direct prior and no covariate formula."""

    def __init__(self, name, prior, spec):
        self.alias = None
        self.name = name
        self.prior = prior
        self.spec = spec

    @property
    def label(self):
        return self.alias or self.name

    def update_priors(self, value):
        self.prior = value

    def dist_repr(self, width=96) -> str:
        label = f"{self.label} ~ "
        if isinstance(self.prior, Prior):
            return label + self.prior.dist_repr(width=width - len(label))

        value = str(self.prior)
        if isinstance(self.prior, float):
            value = format(self.prior, ".3g")

        return textwrap.fill(label + value, width=width, break_on_hyphens=False)

    @property
    @abstractmethod
    def default_prior(self):
        """Prior used when no explicit prior is supplied."""

    def build_priors(self):
        if isinstance(self.prior, (Prior, int, float)):
            # If a Prior, the backend knows how to build the r.v.
            # If a number, the backend knows how to create the constant value.
            return

        if self.prior is not None:
            raise ValueError(f"'{self.prior}' is not a valid prior.")

        self.prior = self.default_prior

        if self.prior is None:
            raise ValueError(f"The parameter '{self.name}' needs a prior.")

    @property
    def prior_references(self):
        return parameter_references(self.prior)


def parameter_references(value):
    """Return (args, key) pairs for parameter references, including those in nested priors."""
    references = []
    if isinstance(value, Prior):
        value = value.args
    if isinstance(value, dict):
        for key, arg in value.items():
            if isinstance(arg, (Param, Marginal)):
                references.append((value, key))
            elif isinstance(arg, (Prior, dict)):
                references.extend(parameter_references(arg))
    return references


class Hyperparameter(Marginal):
    """A parameter declared in `priors` and referenced by name."""

    @property
    def default_prior(self):
        return None


class MarginalParameter(Marginal):
    """An observational-model parameter with a direct prior."""

    @property
    def default_prior(self):
        return self.spec.family.default_priors.get(self.name)


class MarginalCoefficient(Marginal):
    """A scalar nonlinear coefficient with a direct prior."""

    @property
    def default_prior(self):
        kind = "common" if self.spec.auto_scale else "common_flat"
        return get_default_prior(kind)


@dataclass(frozen=True)
class JointPrior:
    """One prior and its design columns, grouped by term in selection order."""

    prior: Prior
    columns: dict[str, tuple[str, ...]]


class Conditional(ABC):
    """A quantity defined by additive terms, a nonlinear expression, or both.

    Predictor terms, priors, and coefficient ownership are shared by observational-model
    parameters and nonlinear coefficients. Only parameters can be the likelihood parent.

    Parameters
    ----------
    name : str
        Original quantity name.
    design : formulae.matrices.DesignMatrices or None
        Additive design matrices, or ``None`` when there are no additive terms.
    priors : dict
        Priors for terms in an additive design.
    spec : Model
        Model specification that owns the quantity.
    expression : NonlinearExpression or None, optional
        Arithmetic contribution to the predictor, or ``None`` for an additive design.
    data_names : Collection of str, optional
        Observed data columns referenced directly by the expression.
    nonlinear_coefficients : dict, optional
        Shared coefficient objects referenced directly by the expression.
    """

    @property
    @abstractmethod
    def prefix(self):
        """Prefix for the quantity's term names."""

    def __init__(
        self,
        name,
        design,
        priors,
        spec,
        expression=None,
        data_names=(),
        nonlinear_coefficients=None,
    ):
        self.terms = {}
        self.blocks = {}
        self.alias = None
        self.name = name
        self.design = design
        self.spec = spec
        self.expression = expression
        self.data_names = tuple(data_names)
        self.nonlinear_coefficients = nonlinear_coefficients or {}

        if design is None and expression is None:
            raise ValueError(
                "A conditional quantity must have an additive design or a nonlinear expression."
            )

        if self.design is not None and self.design.common:
            self.add_intercept(priors)
            self.add_common_terms(priors)
            self.add_hsgp_terms(priors)
            self.add_smooth_terms(priors)

        if self.design is not None and self.design.group:
            self.add_group_specific_terms(priors)

        self._update_blocks(priors)

    @property
    def is_nonlinear(self):
        """Whether this quantity includes a nonlinear expression."""
        return self.expression is not None

    @property
    def label(self):
        return self.alias or self.name

    @property
    def center_predictors(self):
        return self.spec.center_predictors

    def add_intercept(self, priors):
        term = self.design.common.terms.get("Intercept")
        if term is not None and term.kind == "intercept":
            prior = priors.get("Intercept")
            if isinstance(prior, Prior) and any(
                isinstance(arg, Prior) for arg in prior.args.values()
            ):
                raise ValueError(
                    f"Trying to set hyperprior on '{term.name}'. "
                    "Can't set a hyperprior on common effects or the intercept."
                )
            self.terms[term.name] = InterceptTerm(term, prior, self.prefix)

    def add_common_terms(self, priors):
        for name, term in self.design.common.terms.items():
            if term.kind == "intercept" or is_hsgp_term(term) or is_smooth_term(term):
                continue

            if term.kind == "offset":
                self.terms[name] = OffsetTerm(term, self.prefix)
            else:
                prior = priors.get(name, priors.get("common"))
                if isinstance(prior, Prior) and any(
                    isinstance(arg, Prior) for arg in prior.args.values()
                ):
                    raise ValueError(
                        f"Trying to set hyperprior on '{name}'. "
                        "Can't set a hyperprior on common effects or the intercept."
                    )
                self.terms[name] = CommonTerm(term, prior, self.prefix)

    def add_group_specific_terms(self, priors):
        if isinstance(self.spec.noncentered, dict):
            noncentered = self.spec.noncentered.get(self.name, True)
        else:
            noncentered = self.spec.noncentered

        for name, term in self.design.group.terms.items():
            if is_smooth_term(term.expr):
                raise NotImplementedError("Group-specific smooths are not supported yet.")
            prior = priors.get(name, priors.get("group_specific", None))
            self.terms[name] = GroupSpecificTerm(term, prior, self.prefix, noncentered)

    def add_hsgp_terms(self, priors):
        for name, term in self.design.common.terms.items():
            if is_hsgp_term(term):
                prior = priors.get(name, None)
                self.terms[name] = HSGPTerm(term, prior, self.prefix)

    def add_smooth_terms(self, priors):
        for name, term in self.design.common.terms.items():
            if is_smooth_term(term):
                prior = priors.get(name, None)
                term = SmoothTerm(term, prior, self.prefix)
                if term.has_intercept and self.intercept_term is not None:
                    raise ValueError("Use center=True for a smooth in a model with an intercept.")
                self.terms[name] = term

    def _update_blocks(self, priors):
        # Validate the full selection before changing any term priors.
        blocks = self.blocks.copy()

        for block, prior in priors.items():
            if not isinstance(block, Block):
                continue

            if not isinstance(prior, Prior):
                raise ValueError(f"Expected a Prior for {block}.")

            names = block.resolve(self.common_terms)
            columns = {name: tuple(self.terms[name].term.labels) for name in names}

            # Reordering the same terms replaces the old block in place.
            for other, joint in self.blocks.items():
                if other not in priors and joint.columns.keys() == columns.keys():
                    blocks = {
                        block if key == other else key: value for key, value in blocks.items()
                    }
                    break

            blocks[block] = JointPrior(prior, columns)

        # A term can have an individual prior or belong to a single block.
        owners = {}
        for block, joint in blocks.items():
            for name in joint.columns:
                if name in owners or name in priors:
                    other = owners.get(name, name)
                    raise ValueError(f"Overlapping priors for '{name}': {other} and {block}.")
                owners[name] = block

        self.blocks = blocks

        # The joint prior takes precedence over the common default.
        for name in owners:
            self.terms[name].prior = None

    @property
    def named_blocks(self):
        """Joint priors in declaration order, keyed by their sampling names."""
        blocks = {}
        # Use the current aliases when building the model or its summary.
        for joint in self.blocks.values():
            labels = ", ".join(self.terms[key].label for key in joint.columns)
            blocks[f"({labels})"] = joint

        return blocks

    @property
    def blocked_terms(self):
        return {name for joint in self.blocks.values() for name in joint.columns}

    @property
    def prior_references(self):
        references = []
        for term in self.terms.values():
            references.extend(parameter_references(term.prior))

        for joint in self.blocks.values():
            references.extend(parameter_references(joint.prior))

        return references

    def build_priors(self):
        blocked = self.blocked_terms
        for name, term in self.terms.items():
            if name in blocked or isinstance(term, OffsetTerm):
                continue

            if isinstance(term, SmoothTerm):
                if term.prior is None:
                    term.prior = get_default_prior(
                        "smooth", term=term, auto_scale=self.spec.auto_scale
                    )
                continue

            if isinstance(term, HSGPTerm):
                if term.prior is None:
                    term.prior = get_default_prior("hsgp", cov_func=term.cov)
                continue

            if isinstance(term, GroupSpecificTerm):
                kind = "group_specific"
            elif isinstance(term, InterceptTerm):
                kind = "intercept"
            else:
                kind = "common"

            if term.prior is None:
                kind += "" if self.spec.auto_scale else "_flat"
                term.prior = get_default_prior(kind)
            elif not isinstance(term.prior, Prior):
                raise ValueError("'prior' must be instance of Prior or `None`.")

    def update_priors(self, priors):
        self._update_blocks(priors)
        blocked = self.blocked_terms
        common_terms = self.common_terms
        common = priors.get("common")
        group_specific = priors.get("group_specific")

        for name, term in self.terms.items():
            if name in priors:
                term.prior = priors[name]
            elif isinstance(term, GroupSpecificTerm):
                if group_specific is not None:
                    term.prior = group_specific
            elif name not in blocked and name in common_terms:
                if common is not None:
                    term.prior = common

    @property
    def intercept_term(self):
        term = self.terms.get("Intercept")
        return term if isinstance(term, InterceptTerm) else None

    @property
    def common_terms(self):
        return {
            name: term
            for name, term in self.terms.items()
            if isinstance(term, CommonTerm) and not isinstance(term, OffsetTerm)
        }

    @property
    def group_specific_terms(self):
        return {
            name: term for name, term in self.terms.items() if isinstance(term, GroupSpecificTerm)
        }

    @property
    def offset_terms(self):
        return {name: term for name, term in self.terms.items() if isinstance(term, OffsetTerm)}

    @property
    def hsgp_terms(self):
        return {name: term for name, term in self.terms.items() if isinstance(term, HSGPTerm)}

    @property
    def smooth_terms(self):
        return {name: term for name, term in self.terms.items() if isinstance(term, SmoothTerm)}


class ConditionalParameter(Conditional):
    """An observational-model parameter defined by a formula."""

    def __init__(self, name, design, priors, spec, is_parent, **kwargs):
        self.is_parent = is_parent
        super().__init__(name, design, priors, spec, **kwargs)

    @property
    def prefix(self):
        return "" if self.is_parent else self.name


class ConditionalCoefficient(Conditional):
    """A nonlinear coefficient defined by covariates or other modeled quantities.

    Additive formulas produce one value per observation. Nonlinear expressions use the
    dimensions of the quantities they reference.
    """

    @property
    def prefix(self):
        return self.name
