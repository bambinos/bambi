from formulae import design_matrices
from bambi.terms import CommonTerm


def test_term_init(data_diabetes):
    design = design_matrices("BMI", data_diabetes)
    term = design.common.terms["BMI"]
    term = CommonTerm(term, prior=None)
    assert term.name == "BMI"
    assert not term.categorical
    assert term.levels is None
    assert term.data.shape == (442,)
