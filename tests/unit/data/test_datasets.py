from hashlib import sha256

import pandas as pd
import pytest

import bambi as bmb
from bambi.data.datasets import DATASETS, FileMetadata


@pytest.fixture(autouse=True)
def data_home(monkeypatch, tmp_path):
    cache = tmp_path / "bambi_data"
    monkeypatch.setenv("BAMBI_DATA", str(cache))
    return cache


@pytest.fixture
def dataset_source(monkeypatch, tmp_path):
    contents = b"x,y\n0,1\n"
    source = tmp_path / "source.csv"
    source.write_bytes(contents)
    metadata = FileMetadata(
        filename="test_remote.csv",
        url=source.as_uri(),
        checksum=sha256(contents).hexdigest(),
        description="A dataset with one observation.",
    )
    monkeypatch.setitem(DATASETS, "test_remote", metadata)
    return source


def test_clear_data_home(data_home, dataset_source):
    """Test clearing the data cache does not remove the original dataset source."""
    bmb.load_data("test_remote")

    bmb.clear_data_home()

    assert not data_home.exists()
    assert dataset_source.is_file()


def test_load_data_downloads_and_reuses_cached_file(data_home, dataset_source):
    """Test datasets are cached locally and reused when the source is unavailable."""
    expected = pd.DataFrame({"x": [0], "y": [1]})

    pd.testing.assert_frame_equal(bmb.load_data("test_remote"), expected)
    assert (data_home / "test_remote.csv").is_file()

    # Removing the source verifies the second load uses the cached copy.
    dataset_source.unlink()

    pd.testing.assert_frame_equal(bmb.load_data("test_remote"), expected)


def test_bad_checksum(dataset_source):
    """Test downloaded datasets are rejected when their checksum does not match."""
    dataset_source.write_text("x,y\n0,2", encoding="utf-8")

    with pytest.raises(OSError, match="SHA256 checksum"):
        bmb.load_data("test_remote")


def test_missing_dataset():
    """Test requesting an unknown dataset raises an informative error."""
    with pytest.raises(ValueError, match="Dataset unknown_dataset not found"):
        bmb.load_data("unknown_dataset")


def test_list_datasets(dataset_source):
    """Test the dataset listing includes names, descriptions, and source URLs."""
    dataset_string = bmb.load_data()

    assert "my_data" in dataset_string
    assert "test_remote" in dataset_string
    assert "A dataset with one observation." in dataset_string
    assert dataset_source.as_uri() in dataset_string
