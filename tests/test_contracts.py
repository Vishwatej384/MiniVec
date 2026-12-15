"""Regression checks for the public Python interface."""

import pytest

from minivec.engine import Engine


@pytest.fixture
def db(tmp_path):
    engine = Engine(tmp_path)
    engine.create("x", 2)
    return engine


def test_catalog(db, tmp_path):
    db.create("a", 1)
    assert Engine(tmp_path).names() == ["a", "x"]
