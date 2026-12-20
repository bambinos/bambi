from pathlib import Path

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_ignore_collect(collection_path):
    # Pytest skips directories named build by default.
    if collection_path == Path(__file__).with_name("build"):
        return False
    return None
