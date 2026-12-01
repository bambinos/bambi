import bambi as bmb


def test_link_repr():
    link = bmb.Link("log")

    assert repr(link) == "Link('log')"
    expected = "\n".join(
        [
            "Link(",
            "    name: log,",
            f"    link: {link.link},",
            f"    inverse_link: {link.inverse_link}",
            ")",
        ]
    )
    assert str(link) == expected
    reconstructed = eval(repr(link), {"Link": bmb.Link})
    assert reconstructed.link is link.link
    assert reconstructed.inverse_link is link.inverse_link


def test_custom_link_repr():
    def forward(x):
        return x

    def inverse(x):
        return x

    link = bmb.Link("custom", link=forward, inverse_link=inverse)

    assert repr(link) == "Link('custom', link=forward, inverse_link=inverse)"
    reconstructed = eval(repr(link), {"Link": bmb.Link, "forward": forward, "inverse": inverse})
    assert reconstructed.link is forward
    assert reconstructed.inverse_link is inverse

    link = bmb.Link("custom", inverse_link=inverse)
    assert repr(link) == "Link('custom', inverse_link=inverse)"


def test_link_repr_uses_subclass_name():
    class CustomLink(bmb.Link):
        pass

    link = CustomLink("identity")

    assert repr(link) == "CustomLink('identity')"
    reconstructed = eval(repr(link), {"CustomLink": CustomLink})
    assert type(reconstructed) is CustomLink
