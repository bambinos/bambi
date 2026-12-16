import bambi as bmb


def test_explicit_auto_scale(group_data):
    prior = bmb.Prior("Normal", mu=0, sigma=7.5, auto_scale=True)
    model = bmb.Model("z ~ x", group_data, priors={"x": prior})
    expected = bmb.Model("z ~ x", group_data)
    assert model.parameters["mu"].terms["x"].prior == expected.parameters["mu"].terms["x"].prior
    assert prior.args["sigma"] == 7.5
