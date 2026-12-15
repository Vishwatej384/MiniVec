from minivec.engine import Engine


def test_selective(tmp_path):
    e = Engine(tmp_path)
    e.create("x", 1, "l2")
    e.call(
        "x",
        "put",
        [{"id": str(i), "vector": [i], "metadata": {"n": i}} for i in range(10)],
    )
    assert e.call("x", "search", [0], 1, {"n": 8})[0]["id"] == "8"
    assert not e.call("x", "search", [0], 1, {"n": 8}, "post")
    assert not e.call("x", "search", [0], 1, {"z": None})
