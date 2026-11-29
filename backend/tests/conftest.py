import os

import pytest

os.environ["MAYBEE_ENCODER"] = "mock"
os.environ["MAYBEE_ENV"] = "dev"



@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    directory = tmp_path / "data"
    monkeypatch.setenv("MAYBEE_DATA_DIR", str(directory))
    monkeypatch.setenv("MAYBEE_RETENTION_DAYS", "90")
    return directory
