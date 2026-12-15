import pytest
from fastapi.testclient import TestClient

from minivec.api.main import create_app


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as http:
        assert (
            http.post("/collections", json={"name": "x", "dim": 2}).status_code == 201
        )
        yield http


@pytest.mark.parametrize("name", ["../out", "a b", "", "x" * 65])
def test_names(client, name):
    assert client.post("/collections", json={"name": name, "dim": 2}).status_code == 422
    assert client.get("/collections").json() == ["x"]
