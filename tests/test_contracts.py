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


def test_drop_recreate(db, tmp_path):
    db.call("x", "put", [{"id": "old", "vector": [1, 0]}])
    db.call("x", "drop")
    db.create("x", 3)
    assert Engine(tmp_path).call("x", "stats")["count"] == 0


def test_batch_rollback(db, tmp_path):
    with pytest.raises(ValueError):
        db.call(
            "x",
            "put",
            [{"id": "first", "vector": [1, 0]}, {"id": "last", "vector": [0, 0]}],
        )
    assert Engine(tmp_path).call("x", "stats")["sequence"] == 0


def test_replace_replay(db, tmp_path):
    db.call("x", "put", [{"id": "a", "vector": [1, 0], "metadata": {"old": 1}}])
    db.call("x", "put", [{"id": "a", "vector": [0, 1]}], update=True)
    assert Engine(tmp_path).call("x", "get", "a") == {
        "id": "a",
        "vector": [0, 1],
        "metadata": {},
    }


def test_reinsert(db, tmp_path):
    db.call("x", "put", [{"id": "a", "vector": [1, 0]}])
    db.call("x", "delete", "a")
    db.call("x", "put", [{"id": "a", "vector": [0, 1]}])
    fresh = Engine(tmp_path)
    assert fresh.call("x", "stats")["tombstones"] == 0
    assert fresh.call("x", "get", "a")["vector"] == [0, 1]


def test_isolation(db, tmp_path):
    db.create("other", 2)
    for name in db.names():
        db.call(name, "put", [{"id": "same", "vector": [1, 2]}])
    db.call("x", "delete", "same")
    assert db.call("other", "get", "same")["vector"] == [1, 2]


def test_nested_copy(db, tmp_path):
    tags = ["blue"]
    db.call("x", "put", [{"id": "a", "vector": [1, 0], "metadata": {"tags": tags}}])
    tags.clear()
    hit = db.call("x", "search", [1, 0])[0]
    hit["metadata"]["tags"].append("red")
    assert db.call("x", "get", "a")["metadata"]["tags"] == ["blue"]


def test_missing_update(db, tmp_path):
    with pytest.raises(KeyError):
        db.call("x", "put", [{"id": "a", "vector": [1, 0]}], update=True)
    assert db.call("x", "stats")["sequence"] == 0


def test_dispatch(db, tmp_path):
    with pytest.raises(ValueError):
        db.call("x", "_commit", [], [])
    assert db.call("x", "stats")["sequence"] == 0


def test_dimension(db, tmp_path):
    for dimension in (0, -1, 65537, True, 1.5):
        with pytest.raises(ValueError):
            db.create("bad", dimension)


def test_id_type(db, tmp_path):
    for value in (None, 1, [], False, ""):
        with pytest.raises(ValueError):
            db.call("x", "put", [{"id": value, "vector": [1, 0]}])


def test_metadata_object(db, tmp_path):
    with pytest.raises(TypeError):
        db.call("x", "put", [{"id": "a", "vector": [1, 0], "metadata": ["bad"]}])


def test_bad_k(db, tmp_path):
    for value in (-1, 0, True, 1.5):
        with pytest.raises(ValueError):
            db.call("x", "search", [1, 0], value)


def test_bad_effort(db, tmp_path):
    for value in (-1, 0, False, 2.5):
        with pytest.raises(ValueError):
            db.call("x", "search", [1, 0], effort=value)


def test_filter_shape(db, tmp_path):
    with pytest.raises(TypeError):
        db.call("x", "search", [1, 0], where=["name"])
