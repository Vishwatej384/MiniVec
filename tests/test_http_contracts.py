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


def test_extra(client):
    assert (
        client.post(
            "/collections/x/search", json={"vector": [1, 0], "efort": 2}
        ).status_code
        == 422
    )


def test_conflict(client):
    row = {"id": "a", "vector": [1, 0]}
    assert client.post("/collections/x/vectors", json=[row, row]).status_code == 409
    assert client.get("/collections/x/stats").json()["count"] == 0


@pytest.mark.parametrize(
    "params", [{"k": 0}, {"k": 10001}, {"effort": 0}, {"effort": 100001}]
)
def test_limits(client, params):
    assert (
        client.post(
            "/collections/x/search", json={"vector": [1, 0], **params}
        ).status_code
        == 422
    )


@pytest.mark.parametrize(
    ("method", "suffix"),
    [("get", "/stats"), ("delete", ""), ("post", "/compact"), ("get", "/vectors/id")],
)
def test_missing(client, method, suffix):
    response = client.request(method, "/collections/unknown" + suffix)
    assert response.status_code == 404
    assert "unknown" in response.json()["detail"]


@pytest.mark.parametrize("strategy", ["pre", "post"])
def test_filter(client, strategy):
    rows = [
        {"id": str(i), "vector": [1, i], "metadata": {"odd": i % 2, "group": i // 2}}
        for i in range(4)
    ]
    assert client.post("/collections/x/vectors", json=rows).is_success
    result = client.post(
        "/collections/x/search",
        json={"vector": [1, 0], "where": {"odd": 1, "group": 1}, "strategy": strategy},
    )
    assert [r["id"] for r in result.json()] == ["3"]


def test_null(client):
    client.post(
        "/collections/x/vectors",
        json=[
            {"id": "a", "vector": [1, 0]},
            {"id": "b", "vector": [0, 1], "metadata": {"key": None}},
        ],
    )
    results = client.post(
        "/collections/x/search", json={"vector": [1, 0], "where": {"key": None}}
    ).json()
    assert [r["id"] for r in results] == ["b"]


def test_dot(client):
    client.post("/collections", json={"name": "dot", "dim": 1, "metric": "dot"})
    client.post("/collections/dot/vectors", json={"id": "a", "vector": [4]})
    assert (
        client.post("/collections/dot/search", json={"vector": [3]}).json()[0][
            "distance"
        ]
        == -12
    )
