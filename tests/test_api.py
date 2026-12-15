from fastapi.testclient import TestClient

from minivec.api.main import create_app


def test_api(tmp_path):
    c = TestClient(create_app(tmp_path))
    assert c.get("/health").is_success
    base = "/collections"
    x = base + "/a"
    v = x + "/vectors"
    config = {"name": "a", "dim": 2}
    assert c.post(base, json=config).status_code == 201
    assert c.post(base, json=config).status_code == 409
    assert c.get(base).json() == ["a"]
    for bad in ([0, 0], [1], [1, 2, 3]):
        assert c.post(v, json={"id": "a", "vector": bad}).status_code == 422
    assert c.post(v, json={"id": "a", "vector": [0, 1]}).is_success
    assert c.post(v, json=[{"id": "b", "vector": [1, 0]}]).is_success
    assert c.put(v + "/a", json={"vector": [1, 2]}).is_success
    assert c.get(v + "/a").json()["vector"] == [1, 2]
    assert c.post(x + "/search", json={"vector": [1, 0]}).json()[0]["id"] == "b"
    assert c.delete(v + "/b").is_success
    assert c.get(v + "/b").status_code == 404
    assert c.get(x + "/stats").json()["count"] == 1
    assert c.post(x + "/compact").is_success
    assert c.delete(x).is_success
    assert c.get(x + "/stats").status_code == 404
